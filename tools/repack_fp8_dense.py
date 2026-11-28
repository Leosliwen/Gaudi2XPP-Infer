#!/usr/bin/env python3
"""Fast offline repacker: converts existing .g2w pack BF16 dense linears + lm_head to FP8 E4M3
and fuses shared-input projections (ahc/mhc down+inj, gdn qkvz+ba, attn qkv+idx.qk).
Streams large 60GB MoE expert tensors verbatim with zero re-quantization!
"""
import argparse, json, os, shutil, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_flash_next import PackWriter, from_bf16_bits, to_fp8_143

FP8_MAX = np.float32(240.0)


def quantize_bf16_rows(w_u16):
    # Quantize [N, K] BF16 -> (F8 [N, K], F32 [N]) in chunks to keep RAM tiny
    n, k = w_u16.shape
    codes = np.empty((n, k), dtype=np.uint8)
    scales = np.empty((n,), dtype=np.float32)
    step = 8192
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        w = from_bf16_bits(w_u16[r0:r1])
        peak = np.abs(w).max(axis=1)
        sc = (peak + np.float32(1e-8)) / FP8_MAX
        codes[r0:r1] = to_fp8_143(w / sc[:, None])
        scales[r0:r1] = sc
    return codes, scales


def repack_file(src_path, dst_path):
    t0 = time.time()
    with open(src_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"G2EW0001", f"Unexpected magic {magic!r}"
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_start = int(hdr.get("data_offset", hdr.get("data_start", 4 << 20)))

        tensors = hdr["tensors"]
        by_name = tensors if isinstance(tensors, dict) else {t["name"]: t for t in tensors}

        def read_raw(name):
            info = by_name[name]
            f.seek(data_start + int(info["offset"]))
            return f.read(int(info["bytes"]))

        def read_bf16(name):
            info = by_name[name]
            assert info["dtype"] == "bf16", f"{name} is {info['dtype']}"
            return np.frombuffer(read_raw(name), dtype=np.uint16).reshape(info["shape"])

        meta = {k: v for k, v in hdr.items() if k not in ("tensors", "data_start", "data_offset", "data_bytes")}
        meta["dense_fp8"] = True
        pw = PackWriter(dst_path, meta)

        def add_fp8(base_name, w_u16):
            c, sc = quantize_bf16_rows(w_u16)
            pw.add(base_name + ".w", "f8", list(c.shape), c.tobytes())
            pw.add(base_name + ".s", "f32", list(sc.shape), sc.tobytes())

        def copy_verbatim(name):
            info = by_name[name]
            nbytes = int(info["bytes"])
            dst_off = pw.add_streaming_begin(name, info["dtype"], info["shape"], nbytes)
            f.seek(data_start + int(info["offset"]))
            rem = nbytes
            pos = dst_off
            buf_sz = 64 << 20
            while rem > 0:
                chunk = f.read(min(rem, buf_sz))
                pw.write_at(pos, chunk)
                pos += len(chunk)
                rem -= len(chunk)
            pw.advance_to(dst_off + nbytes)

        consumed = set()
        # Handle fused pairs & single FP8 dense tensors per layer
        l_start = int(hdr["layer_start"])
        l_end = int(hdr["layer_end"])
        is_qsa = [t != "linear_attention" for t in hdr["layer_types"]]

        if "embed_tokens" in by_name:
            copy_verbatim("embed_tokens")
            consumed.add("embed_tokens")

        for l in range(l_start, l_end):
            p = f"L{l}."
            # Fused ahc.down + ahc.inj -> ahc.down_inj (FP8)
            add_fp8(p + "ahc.down_inj", np.concatenate([read_bf16(p + "ahc.down"), read_bf16(p + "ahc.inj")], axis=0))
            add_fp8(p + "ahc.up", read_bf16(p + "ahc.up"))
            consumed.update([p + "ahc.down", p + "ahc.inj", p + "ahc.up"])

            # Fused mhc.down + mhc.inj -> mhc.down_inj (FP8)
            add_fp8(p + "mhc.down_inj", np.concatenate([read_bf16(p + "mhc.down"), read_bf16(p + "mhc.inj")], axis=0))
            add_fp8(p + "mhc.up", read_bf16(p + "mhc.up"))
            consumed.update([p + "mhc.down", p + "mhc.inj", p + "mhc.up"])

            if not is_qsa[l]:
                add_fp8(p + "gdn.qkvzba", np.concatenate([read_bf16(p + "gdn.qkvz"), read_bf16(p + "gdn.ba")], axis=0))
                add_fp8(p + "gdn.out", read_bf16(p + "gdn.out"))
                consumed.update([p + "gdn.qkvz", p + "gdn.ba", p + "gdn.out"])
            else:
                add_fp8(p + "attn.qkv_idx", np.concatenate([read_bf16(p + "attn.qkv"), read_bf16(p + "idx.qk")], axis=0))
                add_fp8(p + "attn.o", read_bf16(p + "attn.o"))
                consumed.update([p + "attn.qkv", p + "idx.qk", p + "attn.o"])

            add_fp8(p + "moe.sh_gu", read_bf16(p + "moe.sh_gu"))
            add_fp8(p + "moe.sh_dn", read_bf16(p + "moe.sh_dn"))
            consumed.update([p + "moe.sh_gu", p + "moe.sh_dn"])

            # Copy all remaining tensors of this layer verbatim (norms, conv, gate, sh_gate, ple, 512 FP8 experts)
            for nm in list(by_name.keys()):
                if nm.startswith(p) and nm not in consumed:
                    copy_verbatim(nm)
                    consumed.add(nm)

        # Stage 1 tail: hc_mixer + lm_head (FP8!)
        if "hc_mixer.norm" in by_name:
            copy_verbatim("hc_mixer.norm")
            consumed.add("hc_mixer.norm")
        if "hc_mixer.down" in by_name:
            add_fp8("hc_mixer.down", read_bf16("hc_mixer.down"))
            add_fp8("hc_mixer.up", read_bf16("hc_mixer.up"))
            consumed.update(["hc_mixer.down", "hc_mixer.up"])
        if "lm_head" in by_name:
            add_fp8("lm_head", read_bf16("lm_head"))
            consumed.add("lm_head")

        for nm in list(by_name.keys()):
            if nm not in consumed:
                copy_verbatim(nm)
                consumed.add(nm)

        pw.finalize()
    dt = time.time() - t0
    print(f"Repacked {src_path} -> {dst_path} ({os.path.getsize(dst_path)/1e9:.2f} GB) in {dt:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("dst_dir")
    args = ap.parse_args()
    os.makedirs(args.dst_dir, exist_ok=True)
    for st in ("stage0.g2w", "stage1.g2w"):
        repack_file(os.path.join(args.src_dir, st), os.path.join(args.dst_dir, st))
    ple_src = os.path.join(args.src_dir, "ple_meta.json")
    if os.path.exists(ple_src):
        shutil.copy2(ple_src, os.path.join(args.dst_dir, "ple_meta.json"))

if __name__ == "__main__":
    main()
