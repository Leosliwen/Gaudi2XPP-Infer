#!/usr/bin/env python3
"""Convert Qwen3.8-Flash-Next-FP8 (qwen4_exp) safetensors checkpoint into dual-card PP .g2w packs + Host PLE metadata.

Usage:
    python3 convert_flash_next.py <model_dir> <out_dir> [--split-layer 24] [--limit-layers 0] [--workers 16] [--prefix ""]

Outputs:
    <out_dir>/<prefix>stage0.g2w   (embed_tokens + layers [0, split_layer), including Layer 1 PLE dense weights)
    <out_dir>/<prefix>stage1.g2w   (layers [split_layer, num_layers) + hyper_connection_mixer + lm_head)
    <out_dir>/<prefix>ple_meta.json (zero-copy mmap offsets into ngram_embedding.shard_0..127.weight + hash metadata)
    <out_dir>/<prefix>mtp.g2w      (optional native draft weights, --stages mtp)

MoE routed experts (512 per layer) are dequantized from block-128 e4m3fn and requantized per output row into Gaudi2
fp8_143 (max=240.0) with F32 per-row scales, packed contiguously as:
    L{i}.moe.gu.w : F8  [512, 1280, 2560]  (gate_proj[640,2560] concat up_proj[640,2560] per expert)
    L{i}.moe.gu.s : F32 [512, 1280]
    L{i}.moe.dn.w : F8  [512, 2560, 640]
    L{i}.moe.dn.s : F32 [512, 2560]
All non-expert projections remain native BF16 (matching quantization_config.modules_to_not_convert).
"""
import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ALIGN = 4096
DATA_START = 4 << 20
FP8_MAX = 240.0


def bf16_round(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _e4m3fn_lut():
    lut = np.zeros(256, np.float32)
    for v in range(256):
        s, e, m = v >> 7, (v >> 3) & 15, v & 7
        if e == 15 and m == 7:
            x = np.nan
        elif e == 0:
            x = (m / 8.0) * 2.0 ** -6
        else:
            x = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        lut[v] = -x if s else x
    return lut


E4M3FN = _e4m3fn_lut()


def to_fp8_143(x):
    x = np.asarray(x, np.float32)
    sign = (np.signbit(x).astype(np.uint8) << np.uint8(7))
    a = np.minimum(np.abs(x), np.float32(FP8_MAX))
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFFF) + ((u >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
    exp = (r >> np.uint32(23)).astype(np.int32) - 127 + 7
    man = ((r >> np.uint32(20)) & np.uint32(7)).astype(np.int32)
    normal = np.clip(exp, 0, 15) * 8 + man
    sub = np.rint(a * np.float32(512.0)).astype(np.int32)
    code = np.where(a < np.float32(2.0 ** -6), sub, normal)
    code = np.minimum(code, 0x77).astype(np.uint8)
    return code | sign


def requant_rows(w_codes, block_scale, block=128):
    n, k = w_codes.shape
    w = E4M3FN[w_codes]
    s = np.repeat(np.repeat(block_scale, block, axis=0)[:n], block, axis=1)[:, :k]
    w = bf16_round(w * s)
    peak = np.abs(w).max(axis=1)
    scale = bf16_round(bf16_round(peak + np.float32(1e-8)) / np.float32(FP8_MAX))
    inv = bf16_round(np.float32(1.0) / scale)
    codes = to_fp8_143(w * inv[:, None])
    return codes, scale.astype(np.float32)


class IndexedCheckpoint:
    """Fast safetensors reader backed by model.safetensors.index.json; opens only needed shards."""
    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._headers = {}

    def shard_of(self, name):
        return self.weight_map[name]

    def has(self, name):
        return name in self.weight_map

    def _get_header(self, shard_name):
        if shard_name not in self._headers:
            path = os.path.join(self.root, shard_name)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            self._headers[shard_name] = (8 + n, h)
        return self._headers[shard_name]

    def get_raw(self, name):
        shard = self.weight_map[name]
        base, h = self._get_header(shard)
        info = h[name]
        s, e = info["data_offsets"]
        with open(os.path.join(self.root, shard), "rb") as fh:
            fh.seek(base + s)
            raw = fh.read(e - s)
        return info["dtype"], tuple(info["shape"]), raw

    def get_bf16_u16(self, name):
        dt, sh, raw = self.get_raw(name)
        assert dt == "BF16", f"{name}: expected BF16, got {dt}"
        return np.frombuffer(raw, dtype=np.uint16).reshape(sh).copy()

    def get_f32(self, name):
        dt, sh, raw = self.get_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return from_bf16_bits(u16)
        raise ValueError(f"{name}: unsupported dtype {dt}")

    def get_fp8_u8(self, name):
        dt, sh, raw = self.get_raw(name)
        assert dt == "F8_E4M3", f"{name}: expected F8_E4M3, got {dt}"
        return np.frombuffer(raw, dtype=np.uint8).reshape(sh).copy()

    def get_i64(self, name):
        dt, sh, raw = self.get_raw(name)
        assert dt == "I64", f"{name}: expected I64, got {dt}"
        return np.frombuffer(raw, dtype=np.int64).reshape(sh).copy()


def _requant_expert_chunk(args):
    """Worker function to requantize a slice of experts [e0, e1) for one layer."""
    root, pfx, e0, e1, block = args
    ck = IndexedCheckpoint(root)
    cnt = e1 - e0
    # Peek first expert shape
    _, sh_g, _ = ck.get_raw(f"{pfx}{e0}.gate_proj.weight")
    inter, hidden = sh_g  # 640, 2560
    gu_w = np.empty((cnt, 2 * inter, hidden), dtype=np.uint8)
    gu_s = np.empty((cnt, 2 * inter), dtype=np.float32)
    dn_w = np.empty((cnt, hidden, inter), dtype=np.uint8)
    dn_s = np.empty((cnt, hidden), dtype=np.float32)

    # Batch reads per shard for high disk throughput!
    for i, e in enumerate(range(e0, e1)):
        gw, gs = requant_rows(ck.get_fp8_u8(f"{pfx}{e}.gate_proj.weight"),
                              ck.get_f32(f"{pfx}{e}.gate_proj.weight_scale_inv"), block)
        uw, us = requant_rows(ck.get_fp8_u8(f"{pfx}{e}.up_proj.weight"),
                              ck.get_f32(f"{pfx}{e}.up_proj.weight_scale_inv"), block)
        dw, ds = requant_rows(ck.get_fp8_u8(f"{pfx}{e}.down_proj.weight"),
                              ck.get_f32(f"{pfx}{e}.down_proj.weight_scale_inv"), block)
        gu_w[i, :inter, :] = gw
        gu_w[i, inter:, :] = uw
        gu_s[i, :inter] = gs
        gu_s[i, inter:] = us
        dn_w[i] = dw
        dn_s[i] = ds
    return e0, e1, gu_w.tobytes(), gu_s.tobytes(), dn_w.tobytes(), dn_s.tobytes()


class PackWriter:
    def __init__(self, out_path, header_meta):
        self.out_path = out_path
        self.tmp_path = out_path + ".tmp"
        self.header_meta = dict(header_meta)
        self.entries = []
        self.offset = 0
        self.fh = open(self.tmp_path, "wb")
        self.fh.seek(DATA_START)

    def add(self, name, dtype_str, shape, data_bytes):
        pad = (-self.offset) & (ALIGN - 1)
        if pad:
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        nbytes = len(data_bytes)
        self.fh.write(data_bytes)
        self.entries.append({
            "name": name,
            "dtype": dtype_str,
            "shape": [int(x) for x in shape],
            "offset": int(self.offset),
            "bytes": int(nbytes),
        })
        self.offset += nbytes

    def add_streaming_begin(self, name, dtype_str, shape, total_bytes):
        pad = (-self.offset) & (ALIGN - 1)
        if pad:
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        start_off = self.offset
        self.entries.append({
            "name": name,
            "dtype": dtype_str,
            "shape": [int(x) for x in shape],
            "offset": int(start_off),
            "bytes": int(total_bytes),
        })
        return start_off

    def write_at(self, rel_offset, data_bytes):
        self.fh.seek(DATA_START + rel_offset)
        self.fh.write(data_bytes)

    def advance_to(self, end_rel_offset):
        self.offset = end_rel_offset
        self.fh.seek(DATA_START + self.offset)

    def finalize(self):
        # Pad final size to ALIGN
        pad = (-self.offset) & (ALIGN - 1)
        if pad:
            self.fh.seek(DATA_START + self.offset)
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        self.header_meta["data_start"] = int(DATA_START)
        self.header_meta["data_bytes"] = int(self.offset)
        self.header_meta["tensors"] = {e["name"]: {k: v for k, v in e.items() if k != "name"} for e in self.entries}
        hdr = json.dumps(self.header_meta).encode("utf-8")
        assert 16 + len(hdr) <= DATA_START, f"Header too big: {len(hdr)}"
        self.fh.seek(0)
        self.fh.write(b"G2EW0001")
        self.fh.write(struct.pack("<Q", len(hdr)))
        self.fh.write(hdr)
        self.fh.write(b"\x00" * (DATA_START - 16 - len(hdr)))
        self.fh.close()
        os.replace(self.tmp_path, self.out_path)
        print(f"Wrote {self.out_path}: {len(self.entries)} tensors, {self.offset/(1024**3):.2f} GiB", flush=True)


def write_ple_meta(model_dir, out_path, tc):
    model_dir = os.path.abspath(model_dir)
    ck = IndexedCheckpoint(model_dir)
    ple_layer_ids = tc.get("ple_layer_ids", [])
    if len(ple_layer_ids) != 1:
        raise ValueError("Expected exactly one configured PLE layer")
    layer = int(ple_layer_ids[0]) - 1  # Config uses one-based layer IDs.
    pfx = f"model.language_model.layers.{layer}.ple.ple_embedding."
    scale = float(ck.get_f32(pfx + "ngram_embedding.weight_scale")[0])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid PLE weight scale: {scale}")
    mults = [int(x) for x in ck.get_i64(pfx + "layer_multipliers")]
    vsizes = [int(x) for x in ck.get_i64(pfx + "ngram_heads_vocab_sizes")]
    offsets = [int(x) for x in ck.get_i64(pfx + "ngram_heads_offsets")]
    num_parts = int(tc.get("split_ngram_parts", 128))
    if num_parts <= 0:
        raise ValueError("Expected a positive PLE shard count")
    shards = []
    shard_shape = None
    for s in range(num_parts):
        k = f"{pfx}ngram_embedding.shard_{s}.weight"
        sh_file = ck.shard_of(k)
        full_path = os.path.join(model_dir, sh_file)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"Missing PLE shard {s}/{num_parts - 1}: {full_path}")
        base, h = ck._get_header(sh_file)
        info = h[k]
        s_off, e_off = info["data_offsets"]
        rows, dim = info["shape"]
        if (info["dtype"] != "F8_E4M3" or rows <= 0 or dim <= 0 or
                s_off < 0 or e_off - s_off != rows * dim or base + e_off > os.path.getsize(full_path)):
            raise ValueError(f"Invalid PLE shard {s} tensor extent in {full_path}")
        if shard_shape is not None and shard_shape != (rows, dim):
            raise ValueError(f"Unexpected PLE shard {s} shape {(rows, dim)}, expected {shard_shape}")
        shard_shape = (rows, dim)
        shards.append({
            "part": s,
            "path": full_path,
            "file_offset": base + s_off,
            "bytes": e_off - s_off,
            "rows": rows,
            "dim": dim,
            "present": True,
        })
    meta = {
        "model_dir": model_dir,
        "ple_layer_idx": layer,
        "ngram_size": int(tc["ngram_size"]),
        "heads_per_ngram": int(tc["heads_per_ngram"]),
        "eos_token_id": int(tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]),
        "weight_scale": scale,
        "layer_multipliers": mults,
        "ngram_heads_vocab_sizes": vsizes,
        "ngram_heads_offsets": offsets,
        "split_ngram_parts": num_parts,
        "present_parts": num_parts,
        "shards": shards,
    }
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(os.path.abspath(out_path)),
                                         delete=False) as f:
            temp_path = f.name
            json.dump(meta, f, indent=2)
        os.replace(temp_path, out_path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)
    print(f"Wrote {out_path}: {num_parts}/{num_parts} PLE shards present, weight_scale={scale}", flush=True)


def pack_layer(pw, ck, layer_idx, layer_type, tc, pool, workers, source_prefix=None):
    t0 = time.time()
    p = source_prefix or f"model.language_model.layers.{layer_idx}."
    L = f"L{layer_idx}."

    # 1. Optional PLE dense weights (Layer 1)
    if ck.has(p + "ple.key_proj.weight"):
        pw.add(L + "ple.key_proj", "bf16", [10240, 2560], ck.get_bf16_u16(p + "ple.key_proj.weight").tobytes())
        pw.add(L + "ple.value_proj", "bf16", [2560, 2560], ck.get_bf16_u16(p + "ple.value_proj.weight").tobytes())
        pw.add(L + "ple.norm_key", "bf16", [10240], ck.get_bf16_u16(p + "ple.norm_key.weight").tobytes())
        pw.add(L + "ple.norm_query", "bf16", [10240], ck.get_bf16_u16(p + "ple.norm_query.weight").tobytes())
        pw.add(L + "ple.norm_conv", "bf16", [10240], ck.get_bf16_u16(p + "ple.norm_conv.weight").tobytes())
        # conv1d.weight [10240, 1, 4] -> transpose to [4, 10240]
        cw = ck.get_bf16_u16(p + "ple.conv1d.weight").reshape(10240, 4).T.copy()
        pw.add(L + "ple.conv1d", "bf16", [4, 10240], cw.tobytes())

    # 2. Hyper-Connections (attn & mlp)
    for tag, sub in [("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")]:
        pw.add(L + f"{tag}.norm", "bf16", [10240], ck.get_bf16_u16(p + f"{sub}.hc_norm.weight").tobytes())
        pw.add(L + f"{tag}.down", "bf16", [320, 10240], ck.get_bf16_u16(p + f"{sub}.input_mix_weight_down.weight").tobytes())
        pw.add(L + f"{tag}.up", "bf16", [10240, 320], ck.get_bf16_u16(p + f"{sub}.input_mix_weight_up.weight").tobytes())
        pw.add(L + f"{tag}.inj", "bf16", [4, 10240], ck.get_bf16_u16(p + f"{sub}.block_inject_weight.weight").tobytes())

    # 3. Token mixer: GDN or QSA
    if layer_type == "linear_attention":
        qkv = ck.get_bf16_u16(p + "linear_attn.in_proj_qkv.weight")
        z = ck.get_bf16_u16(p + "linear_attn.in_proj_z.weight")
        qkvz = np.concatenate([qkv, z], axis=0)
        pw.add(L + "gdn.qkvz", "bf16", qkvz.shape, qkvz.tobytes())
        b = ck.get_bf16_u16(p + "linear_attn.in_proj_b.weight")
        a = ck.get_bf16_u16(p + "linear_attn.in_proj_a.weight")
        ba = np.concatenate([b, a], axis=0)
        pw.add(L + "gdn.ba", "bf16", ba.shape, ba.tobytes())
        cw = ck.get_bf16_u16(p + "linear_attn.conv1d.weight").reshape(-1, 4).T.copy()
        pw.add(L + "gdn.conv", "bf16", cw.shape, cw.tobytes())
        pw.add(L + "gdn.a_log", "f32", [48], ck.get_f32(p + "linear_attn.A_log").astype(np.float32).tobytes())
        pw.add(L + "gdn.dt_bias", "f32", [48], ck.get_f32(p + "linear_attn.dt_bias").astype(np.float32).tobytes())
        pw.add(L + "gdn.norm", "bf16", [128], ck.get_bf16_u16(p + "linear_attn.norm.weight").tobytes())
        pw.add(L + "gdn.out", "bf16", [2560, 6144], ck.get_bf16_u16(p + "linear_attn.out_proj.weight").tobytes())
    else:
        q = ck.get_bf16_u16(p + "self_attn.q_proj.weight")
        k = ck.get_bf16_u16(p + "self_attn.k_proj.weight")
        v = ck.get_bf16_u16(p + "self_attn.v_proj.weight")
        qkv = np.concatenate([q, k, v], axis=0)
        pw.add(L + "attn.qkv", "bf16", qkv.shape, qkv.tobytes())
        pw.add(L + "attn.o", "bf16", [2560, 6144], ck.get_bf16_u16(p + "self_attn.o_proj.weight").tobytes())
        pw.add(L + "attn.qn", "bf16", [256], ck.get_bf16_u16(p + "self_attn.q_norm.weight").tobytes())
        pw.add(L + "attn.kn", "bf16", [256], ck.get_bf16_u16(p + "self_attn.k_norm.weight").tobytes())
        pw.add(L + "idx.qk", "bf16", [640, 2560], ck.get_bf16_u16(p + "self_attn.indexer.index_qk_proj.weight").tobytes())
        pw.add(L + "idx.qn", "bf16", [128], ck.get_bf16_u16(p + "self_attn.indexer.q_layernorm.weight").tobytes())
        pw.add(L + "idx.kn", "bf16", [128], ck.get_bf16_u16(p + "self_attn.indexer.k_layernorm.weight").tobytes())

    # 4. Sparse MoE dense parts
    pw.add(L + "moe.gate", "bf16", [512, 2560], ck.get_bf16_u16(p + "mlp.gate.weight").tobytes())
    sh_g = ck.get_bf16_u16(p + "mlp.shared_expert.gate_proj.weight")
    sh_u = ck.get_bf16_u16(p + "mlp.shared_expert.up_proj.weight")
    sh_gu = np.concatenate([sh_g, sh_u], axis=0)
    pw.add(L + "moe.sh_gu", "bf16", sh_gu.shape, sh_gu.tobytes())
    pw.add(L + "moe.sh_dn", "bf16", [2560, 640], ck.get_bf16_u16(p + "mlp.shared_expert.down_proj.weight").tobytes())
    pw.add(L + "moe.sh_gate", "bf16", [1, 2560], ck.get_bf16_u16(p + "mlp.shared_expert_gate.weight").tobytes())

    # 5. Sparse MoE 512 routed FP8 experts (requantized per row in parallel)
    E = int(tc["num_experts"])
    inter = int(tc["moe_intermediate_size"])
    hidden = int(tc["hidden_size"])
    chunk = max(1, (E + workers - 1) // workers)
    expert_prefix = p + "mlp.experts."
    tasks = [(ck.root, expert_prefix, e0, min(E, e0 + chunk), 128) for e0 in range(0, E, chunk)]

    gu_w_off = pw.add_streaming_begin(L + "moe.gu.w", "f8", [E, 2 * inter, hidden], E * 2 * inter * hidden)
    pw.advance_to(gu_w_off + E * 2 * inter * hidden)
    gu_s_off = pw.add_streaming_begin(L + "moe.gu.s", "f32", [E, 2 * inter], E * 2 * inter * 4)
    pw.advance_to(gu_s_off + E * 2 * inter * 4)
    dn_w_off = pw.add_streaming_begin(L + "moe.dn.w", "f8", [E, hidden, inter], E * hidden * inter)
    pw.advance_to(dn_w_off + E * hidden * inter)
    dn_s_off = pw.add_streaming_begin(L + "moe.dn.s", "f32", [E, hidden], E * hidden * 4)
    pw.advance_to(dn_s_off + E * hidden * 4)
    end_off = pw.offset

    for e0, e1, gw_b, gs_b, dw_b, ds_b in pool.map(_requant_expert_chunk, tasks):
        pw.write_at(gu_w_off + e0 * (2 * inter * hidden), gw_b)
        pw.write_at(gu_s_off + e0 * (2 * inter * 4), gs_b)
        pw.write_at(dn_w_off + e0 * (hidden * inter), dw_b)
        pw.write_at(dn_s_off + e0 * (hidden * 4), ds_b)
    pw.advance_to(end_off)
    print(f"  packed layer {layer_idx:2d} ({layer_type:16s}) in {time.time()-t0:.1f}s", flush=True)


def pack_mtp(path, ck, tc, pool, workers):
    mtp = tc.get("mtp", {})
    if (tc.get("mtp_num_hidden_layers") != 1 or mtp.get("layer_types") != ["full_attention"]
            or tc.get("mtp_use_dedicated_embeddings") is not False
            or mtp.get("mtp_use_hidden_state_from_layer") is not None):
        raise ValueError("expected one Flash-Next MTP attention layer using the target embedding and final residual")
    hidden = tc["hidden_size"]
    hyper = hidden * tc["hc_count"]
    rank = tc["hc_lowrank"]
    meta = {
        "format": "g2e-weights-1",
        "kind": "flash-next-native-mtp",
        "config": tc,
    }
    # A separate draft pack lets rank 1 share its own target LM head. It
    # also keeps the large target PP packs reusable without reconversion.
    draft_weights = (
        ("embed_tokens", "model.language_model.embed_tokens.weight", (tc["vocab_size"], hidden)),
        ("mtp.norm_embedding", "mtp.pre_fc_norm_embedding.weight", (hidden,)),
        ("mtp.norm_hidden", "mtp.pre_fc_norm_hidden.weight", (hyper,)),
        ("mtp.fc_embedding", "mtp.fc_embedding.weight", (hidden, hidden)),
        ("mtp.fc_hidden", "mtp.fc_hidden.weight", (hidden, hidden)),
        ("hc_mixer.norm", "mtp.hyper_connection_mixer.hc_norm.weight", (hyper,)),
        ("hc_mixer.down", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", (rank, hyper)),
        ("hc_mixer.up", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", (hyper, rank)),
    )
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path), prefix=".mtp-") as staging:
        pw = PackWriter(os.path.join(staging, "mtp.g2w"), meta)
        try:
            for dst, src, shape in draft_weights:
                data = ck.get_bf16_u16(src)
                if data.shape != shape:
                    raise ValueError(f"{src}: expected {shape}, got {data.shape}")
                pw.add(dst, "bf16", shape, data.tobytes())
            pack_layer(pw, ck, 0, "full_attention", tc, pool, workers, source_prefix="mtp.layers.0.")
            pw.finalize()
        finally:
            pw.fh.close()
        os.replace(pw.out_path, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--split-layer", type=int, default=24)
    ap.add_argument("--limit-layers", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--prefix", type=str, default="")
    ap.add_argument("--stages", type=str, default="0,1", help="Comma-separated outputs (0, 1, ple, mtp)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    total_layers = args.limit_layers if args.limit_layers > 0 else int(tc["num_hidden_layers"])
    split = args.split_layer
    layer_types = tc["layer_types"][:total_layers]
    stages = set(args.stages.split(","))
    if stages & {"0", "1"}:
        assert 0 < split < total_layers, f"split_layer {split} must be in (0, {total_layers})"

    ck = IndexedCheckpoint(args.model_dir)

    if "ple" in stages or "0" in stages:
        write_ple_meta(args.model_dir, os.path.join(args.out_dir, args.prefix + "ple_meta.json"), tc)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if "0" in stages:
            meta0 = {
                "format": "g2e-weights-1",
                "stage": 0,
                "total_layers": total_layers,
                "layer_start": 0,
                "layer_end": split,
                "layer_types": layer_types,
                "config": tc,
            }
            pw0 = PackWriter(os.path.join(args.out_dir, args.prefix + "stage0.g2w"), meta0)
            pw0.add("embed_tokens", "bf16", [tc["vocab_size"], tc["hidden_size"]],
                    ck.get_bf16_u16("model.language_model.embed_tokens.weight").tobytes())
            for l in range(0, split):
                pack_layer(pw0, ck, l, layer_types[l], tc, pool, args.workers)
            pw0.finalize()

        if "1" in stages:
            meta1 = {
                "format": "g2e-weights-1",
                "stage": 1,
                "total_layers": total_layers,
                "layer_start": split,
                "layer_end": total_layers,
                "layer_types": layer_types,
                "config": tc,
            }
            pw1 = PackWriter(os.path.join(args.out_dir, args.prefix + "stage1.g2w"), meta1)
            for l in range(split, total_layers):
                pack_layer(pw1, ck, l, layer_types[l], tc, pool, args.workers)
            pw1.add("hc_mixer.norm", "bf16", [10240],
                    ck.get_bf16_u16("model.language_model.hyper_connection_mixer.hc_norm.weight").tobytes())
            pw1.add("hc_mixer.down", "bf16", [320, 10240],
                    ck.get_bf16_u16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").tobytes())
            pw1.add("hc_mixer.up", "bf16", [10240, 320],
                    ck.get_bf16_u16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").tobytes())
            pw1.add("lm_head", "bf16", [tc["vocab_size"], tc["hidden_size"]],
                    ck.get_bf16_u16("lm_head.weight").tobytes())
            pw1.finalize()

        if "mtp" in stages:
            pack_mtp(os.path.join(args.out_dir, args.prefix + "mtp.g2w"), ck, tc, pool, args.workers)

if __name__ == "__main__":
    main()
