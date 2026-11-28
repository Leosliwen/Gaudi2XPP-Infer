#!/usr/bin/env python3
"""Repack .g2w pack into V8.3 Selective-FP8 format:
  - LARGE dense projections -> FP8 E4M3 per-row (.w + .s):
      L{i}.gdn.qkvzba (fused gdn.qkvz + gdn.ba), L{i}.gdn.out,
      L{i}.attn.qkv_idx (fused attn.qkv + idx.qk), L{i}.attn.o,
      lm_head
  - TINY dense projections -> BF16 (with fused ahc.down_inj & mhc.down_inj!):
      L{i}.ahc.down_inj, L{i}.ahc.up, L{i}.mhc.down_inj, L{i}.mhc.up,
      L{i}.moe.sh_gu, L{i}.moe.sh_dn, hc_mixer.down, hc_mixer.up
  - All other tensors (embed_tokens, norms, conv, gate, sh_gate, PLE, 512 FP8 MoE experts) copied verbatim!
"""
import json, os, shutil, struct, sys, time
import numpy as np

DTYPE_BYTES = {"bf16": 2, "f32": 4, "f8": 1, "i32": 4}
ALIGN = 128
FP8_MAX = 240.0

def bf16_to_f32(raw_bytes, shape):
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def f32_to_fp8_e4m3_rowwise(x_f32):
    # Per-row FP8 E4M3FN (max=240.0, exact IEEE-style E4M3FN encoding matching Gaudi2 fp8_143)
    amax = np.max(np.abs(x_f32), axis=1)
    scale = np.maximum(amax, 1e-8) / FP8_MAX
    scale = scale.astype(np.float32)
    inv_s = (1.0 / scale)[:, None]
    y = np.clip(x_f32 * inv_s, -FP8_MAX, FP8_MAX).astype(np.float32)

    u = y.view(np.uint32)
    sign = ((u >> 31) & 1).astype(np.uint8) << 7
    exp = ((u >> 23) & 0xFF).astype(np.int32)
    mant = (u & 0x7FFFFF).astype(np.uint32)

    # E4M3FN bias = 7 (FP32 bias = 127 -> diff = 120)
    e = exp - 120
    out = np.zeros(y.shape, dtype=np.uint8)

    # Normal numbers: e in [1, 15]
    norm_m = (e >= 1) & (e <= 15)
    if np.any(norm_m):
        # Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa (shift 20)
        m23 = mant[norm_m]
        en = e[norm_m]
        rem = m23 & 0xFFFFF
        q = (m23 >> 20)
        inc = (rem > 0x80000) | ((rem == 0x80000) & ((q & 1) == 1))
        q = q + inc.astype(np.uint32)
        carry = q >= 8
        q = np.where(carry, 0, q)
        en = np.where(carry, en + 1, en)
        # Clamp overflow to 0x7E (240.0 -> exp=15, mant=6? Wait: 15-7=8 -> 2^8*(1+6/8)=448; 240 is e=14,m=7 -> 2^7*(1+7/8)=240!)
        ovf = en > 15
        en = np.where(ovf, 15, en)
        q = np.where(ovf, 6, q)
        out[norm_m] = ((en.astype(np.uint8) << 3) | q.astype(np.uint8))

    # Subnormals: e <= 0 and e >= -3
    sub_m = (e <= 0) & (e >= -3) & (exp > 0)
    if np.any(sub_m):
        shift = (21 - e[sub_m]).astype(np.uint32)
        full_m = (mant[sub_m] | 0x800000)
        half = (np.uint32(1) << (shift - 1))
        mask = (np.uint32(1) << shift) - 1
        rem = full_m & mask
        q = full_m >> shift
        inc = (rem > half) | ((rem == half) & ((q & 1) == 1))
        q = q + inc.astype(np.uint32)
        out[sub_m] = np.minimum(q, 8).astype(np.uint8)  # 8 -> e=1, m=0 seamlessly!

    codes = sign | out
    return codes.tobytes(), scale.tobytes()

def repack_one(src_path, dst_path):
    t0 = time.time()
    with open(src_path, "rb") as fin:
        magic = fin.read(8)
        hlen = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hlen))
        data_start = int(hdr.get("data_offset", hdr.get("data_start", 4 << 20)))
        raw_t = hdr["tensors"]
        src_tensors = {t["name"]: t for t in raw_t} if isinstance(raw_t, list) else raw_t

        def read_raw(name):
            t = src_tensors[name]
            fin.seek(data_start + int(t["offset"]))
            return fin.read(int(t["bytes"]))

        new_tensors = {}
        chunks = []
        cur_off = 0

        def add_tensor(name, dtype, shape, raw_bytes):
            nonlocal cur_off
            pad = (-cur_off) % ALIGN
            if pad:
                chunks.append(b"\x00" * pad)
                cur_off += pad
            new_tensors[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "offset": cur_off,
                "bytes": len(raw_bytes),
            }
            chunks.append(raw_bytes)
            cur_off += len(raw_bytes)

        consumed = set()
        layer_start = int(hdr["layer_start"])
        layer_end = int(hdr["layer_end"])
        layer_types = hdr["layer_types"]

        for l in range(layer_start, layer_end):
            lp = f"L{l}."
            # 1. Fuse ahc.down + ahc.inj -> ahc.down_inj (BF16!)
            for hc in ("ahc", "mhc"):
                dn_k, ij_k = lp + f"{hc}.down", lp + f"{hc}.inj"
                if dn_k in src_tensors and ij_k in src_tensors:
                    consumed.add(dn_k); consumed.add(ij_k)
                    sh_d = src_tensors[dn_k]["shape"]
                    sh_i = src_tensors[ij_k]["shape"]
                    add_tensor(lp + f"{hc}.down_inj", "bf16", [sh_d[0] + sh_i[0], sh_d[1]],
                               read_raw(dn_k) + read_raw(ij_k))

            # 2. Large attention/GDN projections -> FP8 E4M3!
            if layer_types[l] == "linear_attention":
                k1, k2 = lp + "gdn.qkvz", lp + "gdn.ba"
                consumed.add(k1); consumed.add(k2)
                s1, s2 = src_tensors[k1]["shape"], src_tensors[k2]["shape"]
                f32 = np.concatenate([bf16_to_f32(read_raw(k1), s1), bf16_to_f32(read_raw(k2), s2)], axis=0)
                cb, sb = f32_to_fp8_e4m3_rowwise(f32)
                add_tensor(lp + "gdn.qkvzba.w", "f8", f32.shape, cb)
                add_tensor(lp + "gdn.qkvzba.s", "f32", [f32.shape[0]], sb)

                ko = lp + "gdn.out"
                consumed.add(ko)
                so = src_tensors[ko]["shape"]
                f32o = bf16_to_f32(read_raw(ko), so)
                cb, sb = f32_to_fp8_e4m3_rowwise(f32o)
                add_tensor(lp + "gdn.out.w", "f8", f32o.shape, cb)
                add_tensor(lp + "gdn.out.s", "f32", [f32o.shape[0]], sb)
            else:
                k1, k2 = lp + "attn.qkv", lp + "idx.qk"
                consumed.add(k1); consumed.add(k2)
                s1, s2 = src_tensors[k1]["shape"], src_tensors[k2]["shape"]
                f32 = np.concatenate([bf16_to_f32(read_raw(k1), s1), bf16_to_f32(read_raw(k2), s2)], axis=0)
                cb, sb = f32_to_fp8_e4m3_rowwise(f32)
                add_tensor(lp + "attn.qkv_idx.w", "f8", f32.shape, cb)
                add_tensor(lp + "attn.qkv_idx.s", "f32", [f32.shape[0]], sb)

                ko = lp + "attn.o"
                consumed.add(ko)
                so = src_tensors[ko]["shape"]
                f32o = bf16_to_f32(read_raw(ko), so)
                cb, sb = f32_to_fp8_e4m3_rowwise(f32o)
                add_tensor(lp + "attn.o.w", "f8", f32o.shape, cb)
                add_tensor(lp + "attn.o.s", "f32", [f32o.shape[0]], sb)

        # 3. Stage 1 lm_head -> FP8 E4M3! (hc_mixer stays BF16!)
        if "lm_head" in src_tensors:
            consumed.add("lm_head")
            sh = src_tensors["lm_head"]["shape"]
            f32 = bf16_to_f32(read_raw("lm_head"), sh)
            cb, sb = f32_to_fp8_e4m3_rowwise(f32)
            add_tensor("lm_head.w", "f8", f32.shape, cb)
            add_tensor("lm_head.s", "f32", [f32.shape[0]], sb)

        # Stream-write remaining tensors verbatim (so we don't buffer 60GB MoE experts in RAM!)
        passthrough = [k for k in src_tensors.keys() if k not in consumed]
        for k in passthrough:
            t = src_tensors[k]
            pad = (-cur_off) % ALIGN
            cur_off += pad
            new_tensors[k] = {
                "dtype": t["dtype"],
                "shape": t["shape"],
                "offset": cur_off,
                "bytes": int(t["bytes"]),
            }
            cur_off += int(t["bytes"])

        new_hdr = dict(hdr)
        new_hdr["dense_fp8"] = True
        new_hdr["dense_fp8_selective"] = True
        new_hdr["tensors"] = new_tensors
        new_hdr["data_bytes"] = cur_off
        hdr_bytes = json.dumps(new_hdr).encode("utf-8")
        out_data_start = 4 << 20
        assert 16 + len(hdr_bytes) <= out_data_start

        tmp = dst_path + ".tmp"
        with open(tmp, "wb") as fout:
            fout.write(magic)
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            fout.write(b"\x00" * (out_data_start - 16 - len(hdr_bytes)))
            written = 0
            for c in chunks:
                fout.write(c)
                written += len(c)
            for k in passthrough:
                t = src_tensors[k]
                nt = new_tensors[k]
                pad = nt["offset"] - written
                if pad:
                    fout.write(b"\x00" * pad)
                    written += pad
                fin.seek(data_start + int(t["offset"]))
                rem = int(t["bytes"])
                while rem > 0:
                    buf = fin.read(min(rem, 64 << 20))
                    fout.write(buf)
                    rem -= len(buf)
                    written += len(buf)
        os.replace(tmp, dst_path)
        print(f"Wrote {dst_path}: {len(new_tensors)} tensors, {cur_off/(1<<30):.2f} GiB in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    src_dir, dst_dir = sys.argv[1], sys.argv[2]
    os.makedirs(dst_dir, exist_ok=True)
    for fn in ("stage0.g2w", "stage1.g2w"):
        repack_one(os.path.join(src_dir, fn), os.path.join(dst_dir, fn))
    ple_src = os.path.join(src_dir, "ple_meta.json")
    if os.path.exists(ple_src):
        shutil.copy2(ple_src, os.path.join(dst_dir, "ple_meta.json"))
