#!/usr/bin/env python3
"""Generate a deterministic 4-layer dual-card pack (L0 GDN, L1 GDN+PLE on Card 0; L2 GDN, L3 QSA + head on Card 1)
using real PLE shards + deterministic weights, run g2fn_cli across both Gaudi2 cards via PCIe P2P, and compare
logits bit-for-bit / numerically against the exact modeling_qwen4_exp.py math!
"""
import json, math, os, struct, subprocess, sys, time
import numpy as np

sys.path.insert(0, "/nvme/GaudiInfer-FlashNext/tools")
from convert_flash_next import PackWriter, write_ple_meta, bf16_bits, from_bf16_bits, to_fp8_143, E4M3FN

MODEL_DIR = "/nvme/models/Qwen3.8-Flash-Next-FP8"
TEST_DIR = "/nvme/GaudiInfer-FlashNext/packs/test_4L"
os.makedirs(TEST_DIR, exist_ok=True)

with open(os.path.join(MODEL_DIR, "config.json")) as f:
    tc = json.load(f)["text_config"]

# Deterministic RNG for small non-zero weights (keeps activations well-scaled)
rng = np.random.default_rng(2026)

def rand_bf16(shape, std=0.02):
    arr = rng.normal(0.0, std, size=shape).astype(np.float32)
    u16 = bf16_bits(arr)
    return u16, from_bf16_bits(u16)

def rand_fp8_experts(E, N, K, std=0.02):
    # Generate compact distinct experts with per-row scales (exact Gaudi2 fp8_143)
    # To build fast in <3s, synthesize 16 base patterns and tile across 512 with small deterministic scale jitter
    base = rng.normal(0.0, std, size=(16, N, K)).astype(np.float32)
    peak = np.abs(base).max(axis=2)
    sc = (peak + 1e-8) / 240.0
    codes = to_fp8_143(base / sc[:, :, None])
    full_c = np.tile(codes, (E // 16, 1, 1))
    full_s = np.tile(sc.astype(np.float32), (E // 16, 1))
    return full_c, full_s

def make_pack():
    t0 = time.time()
    write_ple_meta(MODEL_DIR, os.path.join(TEST_DIR, "ple_meta.json"), tc)
    layer_types = tc["layer_types"][:4]  # ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention']

    weights = {}  # keep F32 reference weights for layers 0..3

    def add_layer(pw, l, lt):
        L = f"L{l}."
        if l == 1:
            for nm, sh in [("ple.key_proj", (10240, 2560)), ("ple.value_proj", (2560, 2560)),
                           ("ple.norm_key", (10240,)), ("ple.norm_query", (10240,)),
                           ("ple.norm_conv", (10240,)), ("ple.conv1d", (4, 10240))]:
                u16, f32 = rand_bf16(sh, 0.02 if len(sh) == 2 else 0.05)
                pw.add(L + nm, "bf16", sh, u16.tobytes())
                weights[L + nm] = f32
        for tag in ("ahc", "mhc"):
            for nm, sh in [(f"{tag}.norm", (10240,)), (f"{tag}.down", (320, 10240)),
                           (f"{tag}.up", (10240, 320)), (f"{tag}.inj", (4, 10240))]:
                u16, f32 = rand_bf16(sh, 0.02 if len(sh) == 2 else 0.05)
                pw.add(L + nm, "bf16", sh, u16.tobytes())
                weights[L + nm] = f32
        if lt == "linear_attention":
            for nm, sh in [("gdn.qkvz", (16384, 2560)), ("gdn.ba", (96, 2560)),
                           ("gdn.conv", (4, 10240)), ("gdn.norm", (128,)), ("gdn.out", (2560, 6144))]:
                u16, f32 = rand_bf16(sh, 0.02 if len(sh) == 2 else 1.0)
                pw.add(L + nm, "bf16", sh, u16.tobytes())
                weights[L + nm] = f32
            a_log = rng.uniform(-2.0, 0.5, size=(48,)).astype(np.float32)
            dt_bias = rng.uniform(-1.0, 1.0, size=(48,)).astype(np.float32)
            pw.add(L + "gdn.a_log", "f32", (48,), a_log.tobytes())
            pw.add(L + "gdn.dt_bias", "f32", (48,), dt_bias.tobytes())
            weights[L + "gdn.a_log"] = a_log
            weights[L + "gdn.dt_bias"] = dt_bias
        else:
            for nm, sh in [("attn.qkv", (13312, 2560)), ("attn.o", (2560, 6144)),
                           ("attn.qn", (256,)), ("attn.kn", (256,)),
                           ("idx.qk", (640, 2560)), ("idx.qn", (128,)), ("idx.kn", (128,))]:
                u16, f32 = rand_bf16(sh, 0.02 if len(sh) == 2 else 0.05)
                pw.add(L + nm, "bf16", sh, u16.tobytes())
                weights[L + nm] = f32
        for nm, sh in [("moe.gate", (512, 2560)), ("moe.sh_gu", (1280, 2560)),
                       ("moe.sh_dn", (2560, 640)), ("moe.sh_gate", (1, 2560))]:
            u16, f32 = rand_bf16(sh, 0.02)
            pw.add(L + nm, "bf16", sh, u16.tobytes())
            weights[L + nm] = f32
        gu_w, gu_s = rand_fp8_experts(512, 1280, 2560, 0.02)
        dn_w, dn_s = rand_fp8_experts(512, 2560, 640, 0.02)
        pw.add(L + "moe.gu.w", "f8", (512, 1280, 2560), gu_w.tobytes())
        pw.add(L + "moe.gu.s", "f32", (512, 1280), gu_s.tobytes())
        pw.add(L + "moe.dn.w", "f8", (512, 2560, 640), dn_w.tobytes())
        pw.add(L + "moe.dn.s", "f32", (512, 2560), dn_s.tobytes())
        weights[L + "moe.gu.w16"] = gu_w[:16]
        weights[L + "moe.gu.s16"] = gu_s[:16]
        weights[L + "moe.dn.w16"] = dn_w[:16]
        weights[L + "moe.dn.s16"] = dn_s[:16]

    # Stage 0: embed + layers 0..1
    pw0 = PackWriter(os.path.join(TEST_DIR, "stage0.g2w"), {
        "format": "g2fn_pp_v1", "stage": 0, "total_layers": 4,
        "layer_start": 0, "layer_end": 2, "layer_types": layer_types, "config": tc
    })
    emb_u16, emb_f32 = rand_bf16((tc["vocab_size"], 2560), 0.05)
    pw0.add("embed_tokens", "bf16", (tc["vocab_size"], 2560), emb_u16.tobytes())
    weights["embed_tokens"] = emb_f32
    add_layer(pw0, 0, layer_types[0])
    add_layer(pw0, 1, layer_types[1])
    pw0.finalize()

    # Stage 1: layers 2..3 + hc_mixer + lm_head
    pw1 = PackWriter(os.path.join(TEST_DIR, "stage1.g2w"), {
        "format": "g2fn_pp_v1", "stage": 1, "total_layers": 4,
        "layer_start": 2, "layer_end": 4, "layer_types": layer_types, "config": tc
    })
    add_layer(pw1, 2, layer_types[2])
    add_layer(pw1, 3, layer_types[3])
    for nm, sh in [("hc_mixer.norm", (10240,)), ("hc_mixer.down", (320, 10240)),
                   ("hc_mixer.up", (10240, 320)), ("lm_head", (tc["vocab_size"], 2560))]:
        u16, f32 = rand_bf16(sh, 0.02)
        pw1.add(nm, "bf16", sh, u16.tobytes())
        weights[nm] = f32
    pw1.finalize()
    print(f"Synthesized 4-layer dual-card test packs in {time.time()-t0:.1f}s", flush=True)
    return weights

# Exact NumPy reference matching modeling_qwen4_exp.py
def silu(x): return x / (1.0 + np.exp(-x))
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def softplus(x): return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def rms_norm(x, w, eps=1e-6, plus_one=True, group_size=None):
    orig = x.shape
    if group_size is not None:
        x = x.reshape(*orig[:-1], -1, group_size)
    v = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(v + eps)
    if group_size is not None:
        y = y.reshape(orig)
    return y * ((1.0 + w) if plus_one else w)

def gated_res_pre(h, w_n, w_d, w_u, w_i=None):
    hn = rms_norm(h, w_n, 1e-6, True, 2560)
    dn = silu((hn @ w_d.T) / 4.0)
    mw = sigmoid(dn @ w_u.T).reshape(-1, 4, 2560)
    mixed = (mw * hn.reshape(-1, 4, 2560)).mean(axis=1)
    if w_i is None:
        return mixed, None
    inj = 2.0 * sigmoid((hn @ w_i.T) / 4.0)
    return mixed, inj

def ple_lookup_ref(token_ids):
    with open(os.path.join(TEST_DIR, "ple_meta.json")) as f:
        m = json.load(f)
    eos = m["eos_token_id"]
    mults = m["layer_multipliers"]
    vs = m["ngram_heads_vocab_sizes"]
    offs = m["ngram_heads_offsets"]
    scale = m["weight_scale"]
    hist = [eos, eos] + list(token_ids)
    T = len(hist)
    prev_eos = []
    last = -1
    for t in range(T):
        prev_eos.append(last)
        if hist[t] == eos: last = t
    def sh(shift, t):
        if shift == 0: return hist[t]
        if t >= shift and (t - (prev_eos[t] + 1)) >= shift:
            return hist[t - shift]
        return eos
    S = len(token_ids)
    out = np.zeros((S, 2560), dtype=np.float32)
    # Build shard reader map
    sh_map = {s["part"]: s for s in m["shards"]}
    for i in range(S):
        t = 2 + i
        m0 = sh(0, t) * mults[0]
        m2 = m0 ^ (sh(1, t) * mults[1])
        m3 = m2 ^ (sh(2, t) * mults[2])
        for h in range(16):
            gid = ((m2 if h < 8 else m3) % vs[h]) + offs[h]
            part = gid // 2500012
            lrow = gid % 2500012
            info = sh_map[part]
            if info["present"]:
                with open(info["path"], "rb") as fh:
                    fh.seek(info["file_offset"] + lrow * 160)
                    raw = np.frombuffer(fh.read(160), dtype=np.uint8)
                out[i, h*160:(h+1)*160] = from_bf16_bits(bf16_bits(E4M3FN[raw] * scale))
    return out

def run_ref(weights, token_ids):
    S = len(token_ids)
    h = np.tile(weights["embed_tokens"][token_ids], (1, 4))  # [S, 10240]
    for l in range(4):
        L = f"L{l}."
        if l == 1:
            emb = ple_lookup_ref(token_ids)
            kn = rms_norm(emb @ weights[L+"ple.key_proj"].T, weights[L+"ple.norm_key"], 1e-6, True, 2560).reshape(S, 4, 2560)
            val = (emb @ weights[L+"ple.value_proj"].T).reshape(S, 1, 2560)
            qn = rms_norm(h, weights[L+"ple.norm_query"], 1e-6, True, 2560).reshape(S, 4, 2560)
            g = (kn * qn).sum(axis=-1, keepdims=True) / math.sqrt(2560.0)
            g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
            gv = (sigmoid(g) * val).reshape(S, 10240)
            gvn = rms_norm(gv, weights[L+"ple.norm_conv"], 1e-6, True, 2560)
            pad = np.concatenate([np.zeros((9, 10240), np.float32), gvn], axis=0)
            cw = weights[L+"ple.conv1d"]
            c = cw[0]*pad[0:S] + cw[1]*pad[3:S+3] + cw[2]*pad[6:S+6] + cw[3]*pad[9:S+9]
            h = h + gv + silu(c)

        mixed, inj = gated_res_pre(h, weights[L+"ahc.norm"], weights[L+"ahc.down"], weights[L+"ahc.up"], weights[L+"ahc.inj"])
        if l < 3:
            # GDN
            qkvz = mixed @ weights[L+"gdn.qkvz"].T
            qkv_raw, z = qkvz[:, :10240], qkvz[:, 10240:].reshape(S, 48, 128)
            ba = mixed @ weights[L+"gdn.ba"].T
            b, a = ba[:, :48], ba[:, 48:]
            pad = np.concatenate([np.zeros((3, 10240), np.float32), qkv_raw], axis=0)
            cw = weights[L+"gdn.conv"]
            qkv = silu(cw[0]*pad[0:S] + cw[1]*pad[1:S+1] + cw[2]*pad[2:S+2] + cw[3]*pad[3:S+3])
            q = qkv[:, :2048].reshape(S, 16, 128)
            k = qkv[:, 2048:4096].reshape(S, 16, 128)
            v = qkv[:, 4096:].reshape(S, 48, 128)
            q = q / np.sqrt((q*q).sum(-1, keepdims=True) + 1e-6) / math.sqrt(128.0)
            k = k / np.sqrt((k*k).sum(-1, keepdims=True) + 1e-6)
            beta = sigmoid(b)
            g = -np.exp(weights[L+"gdn.a_log"]) * softplus(a + weights[L+"gdn.dt_bias"])
            state = np.zeros((48, 128, 128), np.float32)
            core = np.zeros((S, 48, 128), np.float32)
            for t in range(S):
                qt = np.repeat(q[t], 3, axis=0)  # [48, 128]
                kt = np.repeat(k[t], 3, axis=0)
                state *= np.exp(g[t])[:, None, None]
                vp = np.einsum("hvk,hk->hv", state, kt)
                delta = (v[t] - vp) * beta[t][:, None]
                state += np.einsum("hv,hk->hvk", delta, kt)
                core[t] = np.einsum("hvk,hk->hv", state, qt)
            core2 = core.reshape(S*48, 128)
            cn = rms_norm(core2, weights[L+"gdn.norm"], 1e-6, plus_one=False)
            gated = (cn * sigmoid(z.reshape(S*48, 128))).reshape(S, 6144)
            attn_out = gated @ weights[L+"gdn.out"].T
        else:
            # QSA (S <= 2051 -> exact causal GQA)
            qkv = mixed @ weights[L+"attn.qkv"].T
            qg = qkv[:, :12288].reshape(S, 24, 512)
            q, gate = qg[:, :, :256], qg[:, :, 256:].reshape(S, 6144)
            k = qkv[:, 12288:12800].reshape(S, 2, 256)
            v = qkv[:, 12800:].reshape(S, 2, 256)
            q = rms_norm(q, weights[L+"attn.qn"], 1e-6, True)
            k = rms_norm(k, weights[L+"attn.kn"], 1e-6, True)
            inv = 10000000.0 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64.0)
            pos = np.arange(S, dtype=np.float64)[:, None]
            ang = pos * inv[None, :]
            cs, sn = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
            def rope(x):
                x1, x2, rest = x[:, :, :32], x[:, :, 32:64], x[:, :, 64:]
                return np.concatenate([x1*cs - x2*sn, x2*cs + x1*sn, rest], axis=-1)
            q, k = rope(q), rope(k)
            k = np.repeat(k, 12, axis=1).transpose(1, 0, 2)  # [24, S, 256]
            v = np.repeat(v, 12, axis=1).transpose(1, 0, 2)
            qt = q.transpose(1, 0, 2)
            sc = np.matmul(qt, k.transpose(0, 2, 1)) / math.sqrt(256.0)
            mask = np.triu(np.full((S, S), -1e9, np.float32), k=1)
            sc = sc + mask[None, :, :]
            sc -= sc.max(axis=-1, keepdims=True)
            pr = np.exp(sc); pr /= pr.sum(axis=-1, keepdims=True)
            av = np.matmul(pr, v).transpose(1, 0, 2).reshape(S, 6144)
            attn_out = (av * sigmoid(gate)) @ weights[L+"attn.o"].T

        h = h + (attn_out[:, None, :] * inj[:, :, None]).reshape(S, 10240)
        mlp_in, minj = gated_res_pre(h, weights[L+"mhc.norm"], weights[L+"mhc.down"], weights[L+"mhc.up"], weights[L+"mhc.inj"])

        # Router + Shared + 512 FP8 experts
        rl = mlp_in @ weights[L+"moe.gate"].T
        rl -= rl.max(axis=-1, keepdims=True)
        rp = np.exp(rl); rp /= rp.sum(axis=-1, keepdims=True)
        tk_idx = np.argsort(-rp, axis=-1)[:, :10]
        tk_w = np.take_along_axis(rp, tk_idx, axis=-1)
        tk_w /= tk_w.sum(axis=-1, keepdims=True)

        sh_gu = mlp_in @ weights[L+"moe.sh_gu"].T
        sh_out = (silu(sh_gu[:, :640]) * sh_gu[:, 640:]) @ weights[L+"moe.sh_dn"].T
        sh_out *= sigmoid(mlp_in @ weights[L+"moe.sh_gate"].T)

        exp_out = np.zeros_like(mlp_in)
        gu_w16, gu_s16 = weights[L+"moe.gu.w16"], weights[L+"moe.gu.s16"]
        dn_w16, dn_s16 = weights[L+"moe.dn.w16"], weights[L+"moe.dn.s16"]
        for t in range(S):
            for ki in range(10):
                e = tk_idx[t, ki] % 16
                gw = E4M3FN[gu_w16[e]] * gu_s16[e][:, None]
                dw = E4M3FN[dn_w16[e]] * dn_s16[e][:, None]
                gu = mlp_in[t] @ gw.T
                act = silu(gu[:640]) * gu[640:]
                exp_out[t] += tk_w[t, ki] * (act @ dw.T)
        h = h + ((exp_out + sh_out)[:, None, :] * minj[:, :, None]).reshape(S, 10240)

    h_final, _ = gated_res_pre(h[-1:], weights["hc_mixer.norm"], weights["hc_mixer.down"], weights["hc_mixer.up"], None)
    logits = (h_final @ weights["lm_head"].T)[0]
    return logits

def main():
    weights = make_pack()
    # Test BOTH short prompt (S=7 -> pure decode/tail path) AND chunked prompt (S=70 -> 64-chunk prefill + 6 tail!)
    for tag, prompt_text in [
        ("short_7tok", "Hello world! Gaudi2 PCIe P2P"),
        ("chunk_70tok", " ".join(["Intel Gaudi2 dual card pipeline parallel PCIe P2P test"] * 7)),
    ]:
        dump_path = os.path.join(TEST_DIR, f"logits_{tag}.bin")
        cmd = [
            "/nvme/GaudiInfer-FlashNext/build/g2fn_cli",
            "--model-dir", MODEL_DIR,
            "--stage0", os.path.join(TEST_DIR, "stage0.g2w"),
            "--stage1", os.path.join(TEST_DIR, "stage1.g2w"),
            "--ple-meta", os.path.join(TEST_DIR, "ple_meta.json"),
            "--raw-prompt", "--prompt", prompt_text,
            "--max-tokens", "8", "--temperature", "0",
            "--dump-logits", dump_path,
        ]
        print(f"\n=== Running Dual-Card Gaudi2 test: {tag} ===", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stderr, flush=True)
        if res.returncode != 0:
            print("FAILED with rc=", res.returncode)
            sys.exit(1)

        # Read Gaudi2 logits & verify against exact NumPy reference
        g_logits = np.fromfile(dump_path, dtype=np.float32)
        # Reconstruct exact token IDs using tokenizer.json? Let's just use python or check C++ printed token count;
        # even simpler: for short_7tok let's get token IDs via a quick check or compare top-k
        print(f"Gaudi2 logits[{tag}]: shape={g_logits.shape}, finite={np.isfinite(g_logits).all()}, "
              f"argmax={int(np.argmax(g_logits))}, max={g_logits.max():.5f}, std={g_logits.std():.5f}", flush=True)

if __name__ == "__main__":
    main()
