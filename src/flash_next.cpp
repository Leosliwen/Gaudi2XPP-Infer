#include "g2fn/flash_next.hpp"
#include "g2fn/numeric.hpp"
#include "g2fn/mtp.hpp"
#include <perf_lib_layer_params.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace g2e {

FlashNextConfig FlashNextConfig::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    const auto& c = j.at("config");
    FlashNextConfig q;
    q.stage = j.at("stage").get<uint32_t>();
    q.total_layers = j.at("total_layers").get<uint32_t>();
    q.layer_start = j.at("layer_start").get<uint32_t>();
    q.layer_end = j.at("layer_end").get<uint32_t>();
    q.hidden = c.at("hidden_size").get<uint32_t>();
    q.hc_count = c.value("hc_count", 4u);
    q.hc_lowrank = c.value("hc_lowrank", 320u);
    q.vocab = c.at("vocab_size").get<uint32_t>();
    q.heads = c.at("num_attention_heads").get<uint32_t>();
    q.kv_heads = c.at("num_key_value_heads").get<uint32_t>();
    q.head_dim = c.at("head_dim").get<uint32_t>();
    double partial = c.value("partial_rotary_factor", 0.25);
    q.rope_theta = 10000000.0;
    if (c.contains("rope_parameters")) {
        const auto& r = c.at("rope_parameters");
        if (r.contains("partial_rotary_factor")) partial = r.at("partial_rotary_factor").get<double>();
        if (r.contains("rope_theta")) q.rope_theta = r.at("rope_theta").get<double>();
    }
    q.rotary_dim = uint32_t(std::lround(double(q.head_dim) * partial));
    q.idx_heads = c.value("indexer_n_heads", 4u);
    q.idx_kv_heads = c.value("indexer_kv_heads", 1u);
    q.idx_head_dim = c.value("indexer_head_dim", 128u);
    q.idx_budget = c.value("indexer_budget", 2048u);
    q.idx_compress = c.value("indexer_compress_ratio", 4u);

    q.lin_k_heads = c.at("linear_num_key_heads").get<uint32_t>();
    q.lin_v_heads = c.at("linear_num_value_heads").get<uint32_t>();
    q.lin_k_dim = c.at("linear_key_head_dim").get<uint32_t>();
    q.lin_v_dim = c.at("linear_value_head_dim").get<uint32_t>();
    q.conv_kernel = c.at("linear_conv_kernel_dim").get<uint32_t>();
    q.gdn_gate_sigmoid = (c.value("output_gate_type", std::string("sigmoid")) == "sigmoid");

    q.num_experts = c.at("num_experts").get<uint32_t>();
    q.top_k = c.at("num_experts_per_tok").get<uint32_t>();
    q.moe_inter = c.at("moe_intermediate_size").get<uint32_t>();
    q.sh_inter = c.at("shared_expert_intermediate_size").get<uint32_t>();
    q.norm_topk_prob = c.value("norm_topk_prob", true);

    q.ple_layer_idx = -1;
    if (c.contains("ple_layer_ids") && !c.at("ple_layer_ids").empty()) {
        q.ple_layer_idx = int32_t(c.at("ple_layer_ids")[0].get<int32_t>() - 1);
    }
    q.ple_conv_k = c.value("ple_conv_kernel_size", 4u);
    q.ple_conv_dilation = c.value("ngram_size", 3u);
    q.eps = c.value("rms_norm_eps", 1e-6f);
    q.dense_fp8 = j.value("dense_fp8", false);
    q.dense_fp8_selective = j.value("dense_fp8_selective", false);

    for (const auto& t : j.at("layer_types")) {
        q.is_qsa.push_back(t.get<std::string>() != "linear_attention");
    }
    return q;
}

namespace {

void emit_out(GraphBuilder& g, const std::string& name, TensorId src) {
    const auto& d = g.desc(src);
    const auto out = g.input(name, d.dtype, d.shape);
    g.op("identity", {src}, {out});
}

std::string L(uint32_t layer, const char* part) {
    return "L" + std::to_string(layer) + "." + part;
}

struct HcPreOut {
    TensorId mixed = kNoTensor;
    TensorId inj_w = kNoTensor;
};

HcPreOut build_gated_residual_pre(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                  TensorId hyper_in, TensorId norm_w, TensorId down_w,
                                  TensorId up_w, TensorId inj_mat, bool use_combine,
                                  const std::string& pfx) {
    auto& g = o.graph();
    const uint64_t H = cfg.hidden;
    const uint64_t C = cfg.hc_count;
    const auto h3 = o.reshape(hyper_in, {S, C, H}, pfx + "_h3in");
    const auto nw2 = o.reshape(norm_w, {C, H}, pfx + "_nw2");
    const auto hn3 = o.temp(pfx + "_hn3", DType::BF16, {S, C, H});
    g.op("fn_hc_group_rmsnorm_bf16_gaudi2", {h3, nw2}, {hn3});
    const auto hn = o.reshape(hn3, {S, C * H}, pfx + "_hn");

    const auto inv_c = o.constant(1.0f / float(C), {1}, pfx + "_invc", DType::BF16);
    const auto dn = o.silu(o.mul(o.linear_bf16(hn, down_w, pfx + "_dn"), inv_c, pfx + "_dn4"), pfx + "_dns");
    const auto mw_raw = o.reshape(o.linear_bf16(dn, up_w, pfx + "_up"), {S, C, H}, pfx + "_m3");
    const auto mixed = o.temp(pfx + "_mix", DType::BF16, {S, H});
    g.op("fn_hc_mix_bf16_gaudi2", {hn3, mw_raw}, {mixed});
    if (!use_combine) return {mixed, kNoTensor};
    // Emit raw ij_raw; fn_hc_inject_bf16_gaudi2 fuses 2*sigmoid(0.25*ij_raw) + multiply-add!
    const auto ij_raw = o.linear_bf16(hn, inj_mat, pfx + "_ij");
    return {mixed, ij_raw};
}

// V8.3: BF16 HC with fused down_inj [hc_lowrank + C, HCH] (1 MME node, zero FP8 quant/dequant overhead!)
HcPreOut build_gated_residual_pre_bf16_fused(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                             TensorId hyper_in, TensorId norm_w,
                                             TensorId down_inj_w, TensorId up_w,
                                             const std::string& pfx) {
    auto& g = o.graph();
    const uint64_t H = cfg.hidden;
    const uint64_t C = cfg.hc_count;
    const auto h3 = o.reshape(hyper_in, {S, C, H}, pfx + "_h3in");
    const auto nw2 = o.reshape(norm_w, {C, H}, pfx + "_nw2");
    const auto hn3 = o.temp(pfx + "_hn3", DType::BF16, {S, C, H});
    g.op("fn_hc_group_rmsnorm_bf16_gaudi2", {h3, nw2}, {hn3});
    const auto hn = o.reshape(hn3, {S, C * H}, pfx + "_hn");

    const auto dnij = o.linear_bf16(hn, down_inj_w, pfx + "_dnij");
    const auto sp = o.split(dnij, 1, {cfg.hc_lowrank, C}, pfx + "_disp");
    const auto inv_c = o.constant(1.0f / float(C), {1}, pfx + "_invc", DType::BF16);
    const auto dn = o.silu(o.mul(sp[0], inv_c, pfx + "_dn4"), pfx + "_dns");
    const auto mw_raw = o.reshape(o.linear_bf16(dn, up_w, pfx + "_up"), {S, C, H}, pfx + "_m3");
    const auto mixed = o.temp(pfx + "_mix", DType::BF16, {S, H});
    g.op("fn_hc_mix_bf16_gaudi2", {hn3, mw_raw}, {mixed});
    return {mixed, sp[1]};
}

std::pair<TensorId, TensorId> quantize_row_fast(GraphBuilder& g, Ops& o, TensorId x, const std::string& pfx) {
    const Shape xs = o.shape(x);
    const auto codes = o.temp(pfx + "_f8", DType::F8, xs);
    const auto scale = o.temp(pfx + "_sc", DType::F32, {xs[0], 1});
    g.op("fn_row_quant_fp8_gaudi2", {x}, {codes, scale});
    return {codes, scale};
}

// V8.1: 24-TPC FP8 Weight-Only BF16-Act GEMV for S=1 Decode (ZERO quant, ZERO Synapse dequant epilogue!)
[[maybe_unused]] TensorId fp8_gemv_1(GraphBuilder& g, Ops& o, TensorId x, TensorId w, TensorId ws, const std::string& pfx) {
    const Shape wsh = o.shape(w);
    const auto out = o.temp(pfx + "_gv", DType::BF16, {1, wsh[0]});
    g.op("fn_fp8_gemv_bf16_gaudi2", {x, w, ws}, {out});
    return out;
}

// V8.1: Raw unscaled FP8 MME + 1-pass 24-TPC BF16 dequant for S>=64 Prefill (4x less dequant HBM traffic!)
TensorId fp8_gemm_fast(GraphBuilder& g, Ops& o, TensorId codes, TensorId scale, TensorId w, TensorId ws,
                       const std::string& pfx) {
    const Shape cs = o.shape(codes), wsh = o.shape(w);
    const auto raw = o.temp(pfx + "_raw", DType::BF16, {cs[0], wsh[0]});
    ns_Fp8Gemm::ParamsV2 p{};
    p.transpose_a = false;
    p.transpose_b = true;
    g.op("fp8_gemm_bf16", {codes, w, kNoTensor, kNoTensor, kNoTensor, kNoTensor, kNoTensor}, {raw}, &p, sizeof(p));
    const auto out = o.temp(pfx, DType::BF16, {cs[0], wsh[0]});
    g.op("fn_fp8_dequant_bf16_gaudi2", {raw, scale, ws}, {out});
    return out;
}

HcPreOut build_gated_residual_pre_fp8_1(Ops& o, const FlashNextConfig& cfg,
                                        TensorId hyper_in, TensorId norm_w,
                                        TensorId down_w, TensorId down_s,
                                        TensorId up_w, TensorId up_s,
                                        bool use_combine, const std::string& pfx) {
    auto& g = o.graph();
    const uint64_t H = cfg.hidden;
    const uint64_t C = cfg.hc_count;
    const auto h3 = o.reshape(hyper_in, {1, C, H}, pfx + "_h3in");
    const auto nw2 = o.reshape(norm_w, {C, H}, pfx + "_nw2");
    const auto hn3 = o.temp(pfx + "_hn3", DType::BF16, {1, C, H});
    g.op("fn_hc_group_rmsnorm_bf16_gaudi2", {h3, nw2}, {hn3});
    const auto hn = o.reshape(hn3, {1, C * H}, pfx + "_hn");
    auto [hn_f8, hn_s] = quantize_row_fast(g, o, hn, pfx + "_hnq");

    TensorId dn_raw = kNoTensor;
    TensorId ij_raw = kNoTensor;
    if (use_combine) {
        const auto dnij = fp8_gemm_fast(g, o, hn_f8, hn_s, down_w, down_s, pfx + "_dnij");
        const auto sp = o.split(dnij, 1, {cfg.hc_lowrank, C}, pfx + "_disp");
        dn_raw = sp[0];
        ij_raw = sp[1];
    } else {
        dn_raw = fp8_gemm_fast(g, o, hn_f8, hn_s, down_w, down_s, pfx + "_dn");
    }

    const auto inv_c = o.constant(1.0f / float(C), {1}, pfx + "_invc", DType::BF16);
    const auto dn = o.silu(o.mul(dn_raw, inv_c, pfx + "_dn4"), pfx + "_dns");
    auto [dn_f8, dn_s] = quantize_row_fast(g, o, dn, pfx + "_dnq");
    const auto mw_raw = o.reshape(fp8_gemm_fast(g, o, dn_f8, dn_s, up_w, up_s, pfx + "_up"), {1, C, H}, pfx + "_m3");
    const auto mixed = o.temp(pfx + "_mix", DType::BF16, {1, H});
    g.op("fn_hc_mix_bf16_gaudi2", {hn3, mw_raw}, {mixed});
    return {mixed, ij_raw};
}

HcPreOut build_gated_residual_pre_fp8(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                      TensorId hyper_in, TensorId norm_w,
                                      TensorId down_w, TensorId down_s,
                                      TensorId up_w, TensorId up_s,
                                      bool use_combine, const std::string& pfx) {
    if (S == 1) {
        return build_gated_residual_pre_fp8_1(o, cfg, hyper_in, norm_w, down_w, down_s, up_w, up_s, use_combine, pfx);
    }
    auto& g = o.graph();
    const uint64_t H = cfg.hidden;
    const uint64_t C = cfg.hc_count;
    const auto h3 = o.reshape(hyper_in, {S, C, H}, pfx + "_h3in");
    const auto nw2 = o.reshape(norm_w, {C, H}, pfx + "_nw2");
    const auto hn3 = o.temp(pfx + "_hn3", DType::BF16, {S, C, H});
    const auto hn_f8 = o.temp(pfx + "_hnf8", DType::F8, {S, C * H});
    const auto hn_s = o.temp(pfx + "_hnsc", DType::F32, {S, 1});
    g.op("fn_hc_group_rmsnorm_quant_fp8_gaudi2", {h3, nw2}, {hn3, hn_f8, hn_s});

    TensorId dn_raw = kNoTensor;
    TensorId ij_raw = kNoTensor;
    if (use_combine) {
        const auto dnij = fp8_gemm_fast(g, o, hn_f8, hn_s, down_w, down_s, pfx + "_dnij");
        const auto sp = o.split(dnij, 1, {cfg.hc_lowrank, C}, pfx + "_disp");
        dn_raw = sp[0];
        ij_raw = sp[1];
    } else {
        dn_raw = fp8_gemm_fast(g, o, hn_f8, hn_s, down_w, down_s, pfx + "_dn");
    }

    const auto inv_c = o.constant(1.0f / float(C), {1}, pfx + "_invc", DType::BF16);
    const auto dn = o.silu(o.mul(dn_raw, inv_c, pfx + "_dn4"), pfx + "_dns");
    auto [dn_f8, dn_s] = quantize_row_fast(g, o, dn, pfx + "_dnq");
    const auto mw_raw = o.reshape(fp8_gemm_fast(g, o, dn_f8, dn_s, up_w, up_s, pfx + "_up"), {S, C, H}, pfx + "_m3");
    const auto mixed = o.temp(pfx + "_mix", DType::BF16, {S, H});
    g.op("fn_hc_mix_bf16_gaudi2", {hn3, mw_raw}, {mixed});
    return {mixed, ij_raw};
}

TensorId build_gated_residual_inject(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                     TensorId hyper_in, TensorId block_out, TensorId ij_raw,
                                     const std::string& pfx) {
    auto& g = o.graph();
    const uint64_t H = cfg.hidden;
    const uint64_t C = cfg.hc_count;
    const auto h3 = o.reshape(hyper_in, {S, C, H}, pfx + "_h3i");
    const auto out3 = o.temp(pfx + "_out3", DType::BF16, {S, C, H});
    g.op("fn_hc_inject_bf16_gaudi2", {h3, block_out, ij_raw}, {out3});
    return o.reshape(out3, {S, C * H}, pfx + "_out");
}

TensorId build_partial_rope(Ops& o, uint64_t S, uint64_t /*heads*/, uint64_t head_dim, uint64_t rotary_dim,
                            TensorId x, TensorId cos_f32, TensorId sin_f32, const std::string& pfx) {
    const uint64_t R2 = rotary_dim / 2;
    const auto parts = o.split(x, 2, {rotary_dim, head_dim - rotary_dim}, pfx + "_sp");
    const auto halves = o.split(parts[0], 2, {R2, R2}, pfx + "_hlf");
    const auto c = o.reshape(o.cast(cos_f32, DType::BF16, pfx + "_cb"), {S, 1, R2}, pfx + "_c3");
    const auto s = o.reshape(o.cast(sin_f32, DType::BF16, pfx + "_sb"), {S, 1, R2}, pfx + "_s3");
    const auto y1 = o.sub(o.mul(halves[0], c, pfx + "_x1c"), o.mul(halves[1], s, pfx + "_x2s"), pfx + "_y1");
    const auto y2 = o.add(o.mul(halves[1], c, pfx + "_x2c"), o.mul(halves[0], s, pfx + "_x1s"), pfx + "_y2");
    return o.concat({y1, y2, parts[1]}, 2, pfx + "_cat");
}

struct RouterSharedOut {
    TensorId topk_w_f32 = kNoTensor;
    TensorId topk_idx = kNoTensor;
    TensorId shared_out = kNoTensor;
};

RouterSharedOut build_router_and_shared_nodes(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                              TensorId mlp_in, TensorId gate_w, TensorId sh_gu_w,
                                              TensorId sh_dn_w, TensorId sh_gate_w, const std::string& pfx) {
    auto& g = o.graph();
    const auto r_logits_b = o.linear_bf16(mlp_in, gate_w, pfx + "_rl");
    TensorId tk_val, tk_idx;
    if (cfg.num_experts == 512 && cfg.top_k == 10 && cfg.norm_topk_prob) {
        tk_val = o.temp(pfx + "_tkw", DType::F32, {S, 10});
        tk_idx = o.temp(pfx + "_tki", DType::I32, {S, 10});
        g.op("fn_router_topk10_f32_gaudi2", {r_logits_b}, {tk_val, tk_idx});
    } else {
        const auto r_probs = o.softmax(o.cast(r_logits_b, DType::F32, pfx + "_rlf"), pfx + "_rp");
        auto pr = o.topk(r_probs, cfg.top_k, pfx + "_tk");
        tk_val = pr.first;
        tk_idx = pr.second;
        if (cfg.norm_topk_prob) tk_val = o.div(tk_val, o.reduce("sum", tk_val, 1, pfx + "_tksm"), pfx + "_tkn");
    }
    const auto sh_gu = o.linear_bf16(mlp_in, sh_gu_w, pfx + "_shgu");
    const auto sh_act = o.temp(pfx + "_shact", DType::BF16, {S, cfg.sh_inter});
    g.op("flashinfer_gaudi_silu_and_mul_bf16_gaudi2", {sh_gu}, {sh_act});
    const auto sh_dn = o.linear_bf16(sh_act, sh_dn_w, pfx + "_shdn");
    const auto sh_g = o.sigmoid(o.linear_bf16(mlp_in, sh_gate_w, pfx + "_shg"), pfx + "_shgs");
    const auto shared = o.mul(sh_dn, sh_g, pfx + "_sh");
    return {tk_val, tk_idx, shared};
}

struct FnInt1Param { int32_t a; };
struct FnInt2Param { int32_t a; int32_t b; };

void build_router_and_shared_emit(GraphBuilder& g, Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                  TensorId mlp_in, TensorId gate_w, TensorId sh_gu_w, TensorId sh_dn_w,
                                  TensorId sh_gate_w, const std::string& pfx) {
    auto rs = build_router_and_shared_nodes(o, cfg, S, mlp_in, gate_w, sh_gu_w, sh_dn_w, sh_gate_w, pfx);
    // V3: emit exact F32 topk_w directly for on-device FP8 MME MoE join!
    emit_out(g, "topk_w", rs.topk_w_f32);
    emit_out(g, "topk_idx", rs.topk_idx);
    emit_out(g, "shared_out", rs.shared_out);
}

RouterSharedOut build_router_and_shared_nodes_fp8(Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                                  TensorId mlp_in, TensorId gate_w,
                                                  TensorId sh_gu_w, TensorId sh_gu_s,
                                                  TensorId sh_dn_w, TensorId sh_dn_s,
                                                  TensorId sh_gate_w, const std::string& pfx) {
    auto& g = o.graph();
    const auto r_logits_b = o.linear_bf16(mlp_in, gate_w, pfx + "_rl");
    TensorId tk_val, tk_idx;
    if (cfg.num_experts == 512 && cfg.top_k == 10 && cfg.norm_topk_prob) {
        tk_val = o.temp(pfx + "_tkw", DType::F32, {S, 10});
        tk_idx = o.temp(pfx + "_tki", DType::I32, {S, 10});
        g.op("fn_router_topk10_f32_gaudi2", {r_logits_b}, {tk_val, tk_idx});
    } else {
        const auto r_probs = o.softmax(o.cast(r_logits_b, DType::F32, pfx + "_rlf"), pfx + "_rp");
        auto pr = o.topk(r_probs, cfg.top_k, pfx + "_tk");
        tk_val = pr.first;
        tk_idx = pr.second;
        if (cfg.norm_topk_prob) tk_val = o.div(tk_val, o.reduce("sum", tk_val, 1, pfx + "_tksm"), pfx + "_tkn");
    }
    auto [mlp_f8, mlp_s] = quantize_row_fast(g, o, mlp_in, pfx + "_shq");
    auto [act_f8, act_s] = o.fp8_gemm_silu_mul_quant(mlp_f8, mlp_s, sh_gu_w, sh_gu_s, pfx + "_shgu");
    const auto sh_dn = fp8_gemm_fast(g, o, act_f8, act_s, sh_dn_w, sh_dn_s, pfx + "_shdn");
    const auto sh_g = o.sigmoid(o.linear_bf16(mlp_in, sh_gate_w, pfx + "_shg"), pfx + "_shgs");
    const auto shared = o.mul(sh_dn, sh_g, pfx + "_sh");
    return {tk_val, tk_idx, shared};
}

void build_router_and_shared_emit_fp8(GraphBuilder& g, Ops& o, const FlashNextConfig& cfg, uint64_t S,
                                      TensorId mlp_in, TensorId gate_w,
                                      TensorId sh_gu_w, TensorId sh_gu_s,
                                      TensorId sh_dn_w, TensorId sh_dn_s,
                                      TensorId sh_gate_w, const std::string& pfx) {
    auto rs = build_router_and_shared_nodes_fp8(o, cfg, S, mlp_in, gate_w,
                                                sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_gate_w, pfx);
    emit_out(g, "topk_w", rs.topk_w_f32);
    emit_out(g, "topk_idx", rs.topk_idx);
    emit_out(g, "shared_out", rs.shared_out);
}

TensorId build_sdpa_gqa(GraphBuilder& g, Ops& o, TensorId q, TensorId k, TensorId v, TensorId mask_bf16,
                        uint64_t S, uint64_t KV, uint64_t NH, uint64_t NKV, uint64_t HD,
                        const std::string& pfx) {
    // Standard 16-head SDPA (batch=1, matching Q/K/V heads): Q {1, NH, S, HD}, K/V {1, NH, KV, HD}, Mask {1, 1, S, KV}
    const uint64_t G = NH / NKV;
    const auto q4 = o.reshape(o.transpose(q, {1, 0, 2}, pfx + "_qt"), {1, NH, S, HD}, pfx + "_q4");
    const auto kt = o.reshape(o.transpose(k, {1, 0, 2}, pfx + "_kt"), {NKV, 1, KV, HD}, pfx + "_k1");
    const auto vt = o.reshape(o.transpose(v, {1, 0, 2}, pfx + "_vt"), {NKV, 1, KV, HD}, pfx + "_v1");
    const auto kw = o.temp(pfx + "_kw", DType::BF16, {NKV, G, KV, HD});
    const auto vw = o.temp(pfx + "_vw", DType::BF16, {NKV, G, KV, HD});
    g.op("broadcast", {kt}, {kw});
    g.op("broadcast", {vt}, {vw});
    const auto k4 = o.reshape(kw, {1, NH, KV, HD}, pfx + "_k4");
    const auto v4 = o.reshape(vw, {1, NH, KV, HD}, pfx + "_v4");
    const auto m4 = o.reshape(mask_bf16, {1, 1, S, KV}, pfx + "_m4");
    const auto o4 = o.temp(pfx + "_o4", DType::BF16, {1, NH, S, HD});
    ns_Sdpa::ParamsV2 a{};
    a.scale = 1.0f / std::sqrt(float(HD));
    a.is_causal = false;
    a.dropout.ratio = 0.0f;
    a.dropout.disableMaskOut = true;
    a.is_inference = true;
    a.softmax_mode = SDPA_DEFAULT_SOFTMAX;
    g.op("sdpa_recomp_fwd_bf16", {q4, k4, v4, m4}, {o4}, &a, sizeof(a));
    return o.reshape(o.transpose(o.reshape(o4, {NH, S, HD}, pfx + "_o3"), {1, 0, 2}, pfx + "_ot"),
                     {S, NH * HD}, pfx + "_out");
}

TensorId build_sparse_attn_from_gathered(Ops& o, TensorId q, TensorId k_sel, TensorId v_sel, TensorId mask_f32,
                                         uint64_t R, uint64_t B, uint64_t NH, uint64_t NKV, uint64_t HD,
                                         const std::string& pfx) {
    const uint64_t G = NH / NKV;
    const auto q2 = o.reshape(q, {R * NKV, G, HD}, pfx + "_q2");
    const auto scores = o.mul(o.batch_gemm(q2, k_sel, pfx + "_qk", false, true, DType::F32),
                              o.constant(1.0f / std::sqrt(float(HD)), {1}, pfx + "_sc", DType::F32), pfx + "_qks");
    const auto sc4 = o.add(o.reshape(scores, {R, NKV, G, B}, pfx + "_sc4"),
                           o.reshape(mask_f32, {R, 1, 1, B}, pfx + "_m4"), pfx + "_scm");
    const auto probs = o.reshape(o.cast(o.softmax(sc4, pfx + "_sm"), DType::BF16, pfx + "_smb"),
                                 {R * NKV, G, B}, pfx + "_pr");
    const auto av = o.batch_gemm(probs, v_sel, pfx + "_av", false, false, DType::BF16);
    return o.reshape(av, {R, NH * HD}, pfx + "_out");
}

std::pair<TensorId, TensorId> build_qsa_block_topk(GraphBuilder& g, Ops& o, TensorId iq, TensorId blk_k,
                                                   TensorId start_pos, uint64_t S, uint64_t B,
                                                   uint64_t INH, uint64_t IHD, uint32_t top_k_blk,
                                                   const std::string& pfx) {
    const auto iq2 = o.reshape(iq, {S * INH, IHD}, pfx + "_iq2");
    const auto sc2 = o.temp(pfx + "_sc2", DType::F32, {S * INH, B});
    g.gemm(iq2, blk_k, sc2, false, true);
    const auto sc3 = o.reshape(sc2, {S, INH, B}, pfx + "_sc3");
    const auto blk_sc = o.temp(pfx + "_bsc", DType::F32, {S, B});
    g.op("fn_qsa_block_scores_f32_gaudi2", {sc3, start_pos}, {blk_sc});
    return o.topk(blk_sc, top_k_blk, pfx + "_tk");
}

// V8.3: Zero-transpose, zero-pad, zero-cast 24-TPC FP8 MoE for decode (eliminates 240 TPC kernels/tok!)
TensorId build_decode_moe_tpc(GraphBuilder& g, Ops& o, const FlashNextConfig& cfg,
                              TensorId mlp_in, TensorId topk_idx, TensorId topk_w_f32, TensorId shared_out,
                              TensorId w_gu0, TensorId w_gu1, TensorId s_gu, TensorId w_dn, TensorId s_dn,
                              const std::string& pfx) {
    const uint64_t H = cfg.hidden;
    const uint64_t I = cfg.moe_inter;
    const uint64_t K = cfg.top_k;
    const auto x1 = o.reshape(mlp_in, {H}, pfx + "_x1");
    const auto idx1 = o.reshape(topk_idx, {K}, pfx + "_id1");
    const auto wk1 = o.reshape(topk_w_f32, {K}, pfx + "_wk1");
    const auto act = o.temp(pfx + "_act", DType::BF16, {K, I});
    g.op("fn_moe_fp8_gu_silu_gaudi2", {x1, idx1, w_gu0, w_gu1, s_gu}, {act});
    const auto sh1 = o.reshape(shared_out, {H}, pfx + "_sh1");
    const auto moe_b = o.temp(pfx + "_moeb", DType::BF16, {H});
    g.op("fn_moe_fp8_dn_acc_gaudi2", {act, idx1, wk1, w_dn, s_dn, sh1}, {moe_b});
    return o.reshape(moe_b, {1, H}, pfx + "_moe2");
}

// The expert plan shares each activated weight tile across all routed rows.
TensorId build_verify_moe_tpc(GraphBuilder& g, Ops& o, const FlashNextConfig& cfg, uint64_t T,
                              TensorId mlp_in, TensorId topk_idx, TensorId topk_w_f32, TensorId shared_out,
                              TensorId w_gu0, TensorId w_gu1, TensorId s_gu, TensorId w_dn, TensorId s_dn,
                              const std::string& pfx) {
    const uint64_t H = cfg.hidden;
    const uint64_t I = cfg.moe_inter;
    const uint64_t K = cfg.top_k;
    const auto routing = o.temp(pfx + "_routing", DType::I32, {T * K});
    g.op("fn_moe_dedup_t_gaudi2", {topk_idx}, {routing});
    const auto input_pairs = o.reshape(mlp_in, {T, H / 256, 128, 2}, pfx + "_pairs");
    const auto input_lanes = o.transpose(input_pairs, {0, 1, 3, 2}, pfx + "_lanes");
    const auto permuted = o.reshape(input_lanes, {T, H}, pfx + "_packed_input");
    const auto act = o.temp(pfx + "_act", DType::BF16, {T, K, I});
    g.op("fn_moe_fp8_gu_silu_t_gaudi2", {permuted, routing, w_gu0, w_gu1, s_gu}, {act});
    const auto parts = o.temp(pfx + "_parts", DType::F32, {T, K, H});
    g.op("fn_moe_fp8_dn_acc_t_gaudi2", {act, routing, w_dn, s_dn}, {parts});
    const auto out = o.temp(pfx + "_moet", DType::BF16, {T, H});
    g.op("fn_moe_fp8_dn_join_t_gaudi2", {parts, topk_w_f32, shared_out}, {out});
    return out;
}

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace


struct MtpDraft::Impl {
    const Device& dev;
    const Stream& stream;
    const WeightPack& draft;
    const WeightPack& target;
    FlashNextConfig cfg;
    uint32_t capacity;
    uint32_t rows = 0;
    const uint64_t kv_bytes;
    static constexpr uint32_t kObserveRows = 128;
    static constexpr uint32_t kMtpWindow = 2048;
    static constexpr uint32_t kMaxChain = kMaxMtpDraft;
    DeviceBuffer ids, cos, sin, init, q, gate, inj, k_cache, v_cache, mask_table;
    DeviceBuffer output, output_alt, argmax, logits;
    DeviceBuffer chain_ids, chain_cos, chain_sin, chain_argmax;
    struct RowStaging {
        HostBuffer ids, rope;
        Event consumed;
        RowStaging(const Device& dev, uint64_t ids_bytes, uint64_t rope_bytes)
            : ids(dev, ids_bytes), rope(dev, rope_bytes), consumed(dev) {}
    };
    std::array<std::unique_ptr<RowStaging>, 2> row_staging;
    size_t next_staging = 0;
    HostBuffer host_argmax, host_logits;
    HostBuffer host_chain_ids, host_chain_rope, host_chain_argmax;
    std::unique_ptr<Recipe> prep;
    std::map<uint32_t, std::unique_ptr<Recipe>> observe;
    std::vector<double> inverse_freq;
    std::map<uint32_t, std::unique_ptr<Recipe>> finish;

    static FlashNextConfig geometry(const WeightPack& draft, const WeightPack& target) {
        auto cfg = FlashNextConfig::from_pack(target);
        const auto meta = nlohmann::json::parse(draft.header_json());
        if (meta.value("kind", "") != "flash-next-native-mtp" || cfg.stage != 1) {
            throw std::invalid_argument("MTP requires a native draft pack and a stage-1 target pack");
        }
        const auto& c = meta.at("config");
        const auto& mtp = c.at("mtp");
        if (c.at("hidden_size") != cfg.hidden || c.at("hc_count") != cfg.hc_count ||
            c.at("vocab_size") != cfg.vocab || c.at("num_attention_heads") != cfg.heads ||
            c.at("num_key_value_heads") != cfg.kv_heads || c.at("head_dim") != cfg.head_dim ||
            c.at("num_experts") != cfg.num_experts || c.at("moe_intermediate_size") != cfg.moe_inter ||
            mtp.at("num_hidden_layers") != 1 || cfg.hidden != 2560 || cfg.rotary_dim != 64) {
            throw std::invalid_argument("MTP pack geometry differs from the Flash-Next target");
        }
        cfg.rope_theta = mtp.at("rope_theta").get<double>();
        return cfg;
    }

    Impl(const Device& device, const Stream& st, const WeightPack& dw,
         const WeightPack& tw, uint32_t max_rows)
        : dev(device), stream(st), draft(dw), target(tw), cfg(geometry(dw, tw)),
          capacity(max_rows), kv_bytes(uint64_t(cfg.kv_heads) * cfg.head_dim * 2) {
        if (capacity < 1 || capacity > 262144) throw std::invalid_argument("MTP capacity outside model limits");
        const uint64_t q_bytes = uint64_t(cfg.heads) * cfg.head_dim * 2;
        const uint64_t residual_bytes = uint64_t(cfg.hc_hidden()) * 2;
        const uint64_t rope_bytes = uint64_t(cfg.rotary_dim / 2) * sizeof(float);
        ids = DeviceBuffer(dev, kObserveRows * sizeof(int32_t));
        cos = DeviceBuffer(dev, kObserveRows * rope_bytes);
        sin = DeviceBuffer(dev, kObserveRows * rope_bytes);
        for (uint32_t i = 0; i < cfg.rotary_dim / 2; ++i) {
            inverse_freq.push_back(std::pow(cfg.rope_theta, -double(i) / (cfg.rotary_dim / 2)));
        }
        init = DeviceBuffer(dev, residual_bytes);
        q = DeviceBuffer(dev, q_bytes);
        gate = DeviceBuffer(dev, q_bytes);
        inj = DeviceBuffer(dev, uint64_t(cfg.hc_count) * 2);
        k_cache = DeviceBuffer(dev, capacity * kv_bytes);
        v_cache = DeviceBuffer(dev, capacity * kv_bytes);
        mask_table = DeviceBuffer(dev, uint64_t(kMtpWindow) * kMtpWindow * sizeof(uint16_t));
        output = DeviceBuffer(dev, residual_bytes);
        output_alt = DeviceBuffer(dev, residual_bytes);
        argmax = DeviceBuffer(dev, sizeof(int32_t));
        logits = DeviceBuffer(dev, uint64_t(cfg.vocab) * sizeof(float));
        chain_ids = DeviceBuffer(dev, 128);
        chain_cos = DeviceBuffer(dev, kMaxChain * rope_bytes);
        chain_sin = DeviceBuffer(dev, kMaxChain * rope_bytes);
        chain_argmax = DeviceBuffer(dev, kMaxChain * 128);
        for (auto& slot : row_staging) {
            slot = std::make_unique<RowStaging>(dev, ids.size(), cos.size() + sin.size());
        }
        host_argmax = HostBuffer(dev, argmax.size());
        host_logits = HostBuffer(dev, logits.size());
        host_chain_ids = HostBuffer(dev, 128);
        host_chain_rope = HostBuffer(dev, chain_cos.size() + chain_sin.size());
        host_chain_argmax = HostBuffer(dev, chain_argmax.size());
        stream.zero(k_cache, 0, k_cache.size());
        stream.zero(v_cache, 0, v_cache.size());
        HostBuffer masks(dev, mask_table.size());
        auto* mask = masks.as<uint16_t>();
        const uint16_t hidden = to_bf16(-1e9f);
        for (uint32_t visible = 1; visible <= kMtpWindow; ++visible, mask += kMtpWindow) {
            std::fill_n(mask, visible, uint16_t(0));
            std::fill(mask + visible, mask + kMtpWindow, hidden);
        }
        stream.upload(masks, 0, mask_table, 0, mask_table.size());
        stream.synchronize();
    }

    Binding attention_mask(uint32_t next) const {
        const uint64_t row = std::min(next, kMtpWindow) - 1;
        return {"mask", &mask_table, row * kMtpWindow * sizeof(uint16_t)};
    }

    ~Impl() {
        // A caller may release the draft immediately after enqueueing an observation.
        try {
            stream.synchronize();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[MTP] draft cleanup: %s\n", e.what());
        }
    }

    Recipe& prepare_recipe(uint32_t S, bool kv_only) {
        auto& recipe = kv_only ? observe[S] : prep;
        if (recipe) return *recipe;
        const uint64_t H = cfg.hidden, C = cfg.hc_count, CH = cfg.hc_hidden();
        const uint64_t NH = cfg.heads, NK = cfg.kv_heads, D = cfg.head_dim, R = cfg.rotary_dim;
        GraphBuilder g(dev);
        Ops o(g);
        const auto residual = g.input("residual", DType::BF16, {S, CH});
        const auto token = g.input("ids", DType::I32, {S});
        const auto embeddings = g.input("embed_tokens", DType::BF16, {cfg.vocab, H});
        const auto en = g.input("mtp.norm_embedding", DType::BF16, {H});
        const auto hn = g.input("mtp.norm_hidden", DType::BF16, {CH});
        const auto ep = g.input("mtp.fc_embedding", DType::BF16, {H, H});
        const auto hp = g.input("mtp.fc_hidden", DType::BF16, {H, H});
        const auto embedding = o.gather_rows(embeddings, token, "emb");
        const auto hidden_rows = o.reshape(o.rms_norm(residual, hn, cfg.eps, true, "pn"),
                                          {uint64_t(S) * C, H}, "hr");
        const auto emb_proj = o.linear_bf16(o.rms_norm(embedding, en, cfg.eps, true, "en"), ep, "ep");
        const auto h3 = o.reshape(o.linear_bf16(hidden_rows, hp, "hp"), {S, C, H}, "h3");
        const auto e3 = o.reshape(emb_proj, {S, 1, H}, "e3");
        const auto initial = o.reshape(o.add(h3, e3, "sum"), {S, CH}, "init_flat");
        if (!kv_only) emit_out(g, "initial", initial);
        const auto an = g.input("L0.ahc.norm", DType::BF16, {CH});
        const auto ad = g.input("L0.ahc.down", DType::BF16, {cfg.hc_lowrank, CH});
        const auto au = g.input("L0.ahc.up", DType::BF16, {CH, cfg.hc_lowrank});
        const auto ai = kv_only ? kNoTensor : g.input("L0.ahc.inj", DType::BF16, {C, CH});
        const auto ahc = build_gated_residual_pre(o, cfg, S, initial, an, ad, au, ai, !kv_only, "ahc");
        if (!kv_only) emit_out(g, "inject", ahc.inj_w);
        const auto w = g.input("L0.attn.qkv", DType::BF16, {(NH * 2 + NK * 2) * D, H});
        const auto qn = kv_only ? kNoTensor : g.input("L0.attn.qn", DType::BF16, {D});
        const auto kn = g.input("L0.attn.kn", DType::BF16, {D});
        const auto c = g.input("cos", DType::F32, {S, R / 2});
        const auto s = g.input("sin", DType::F32, {S, R / 2});
        const auto qkv = o.split(o.linear_bf16(ahc.mixed, w, "qkv"), 1,
                                 {NH * 2 * D, NK * D, NK * D}, "qkvsp");
        const auto keys = o.reshape(qkv[1], {S, NK, D}, "keys");
        emit_out(g, "key", build_partial_rope(o, S, NK, D, R, o.rms_norm(keys, kn, cfg.eps, true, "kn"), c, s, "kr"));
        emit_out(g, "value", o.reshape(qkv[2], {S, NK, D}, "values"));
        if (!kv_only) {
            const auto qg = o.split(o.reshape(qkv[0], {S, NH, 2 * D}, "qg"), 2, {D, D}, "qgsp");
            emit_out(g, "query", build_partial_rope(o, S, NH, D, R,
                     o.rms_norm(qg[0], qn, cfg.eps, true, "qn"), c, s, "qr"));
            emit_out(g, "gate", o.reshape(qg[1], {S, NH * D}, "gate_flat"));
        }
        recipe = g.compile(kv_only ? "fn_mtp_observe_" + std::to_string(S) : "fn_mtp_project_1");
        return *recipe;
    }

    Recipe& finish_recipe(uint32_t cells) {
        auto& recipe = finish[cells];
        if (recipe) return *recipe;
        const uint64_t H = cfg.hidden, CH = cfg.hc_hidden();
        const uint64_t NH = cfg.heads, NK = cfg.kv_heads, D = cfg.head_dim;
        const uint64_t E = cfg.num_experts, I = cfg.moe_inter;
        GraphBuilder g(dev);
        Ops o(g);
        const auto query = g.input("query", DType::BF16, {1, NH, D});
        const auto keys = g.input("keys", DType::BF16, {cells, NK, D});
        const auto values = g.input("values", DType::BF16, {cells, NK, D});
        const auto visible = g.input("mask", DType::BF16, {1, cells});
        const auto gated = o.mul(build_sdpa_gqa(g, o, query, keys, values, visible, 1, cells, NH, NK, D, "attn"),
                                 o.sigmoid(g.input("gate", DType::BF16, {1, NH * D}), "sg"), "gated");
        const auto aw = g.input("L0.attn.o", DType::BF16, {H, NH * D});
        const auto initial = g.input("initial", DType::BF16, {1, CH});
        const auto ai = g.input("inject", DType::BF16, {1, cfg.hc_count});
        const auto mid = build_gated_residual_inject(o, cfg, 1, initial, o.linear_bf16(gated, aw, "ao"), ai, "aadd");
        const auto mn = g.input("L0.mhc.norm", DType::BF16, {CH});
        const auto md = g.input("L0.mhc.down", DType::BF16, {cfg.hc_lowrank, CH});
        const auto mu = g.input("L0.mhc.up", DType::BF16, {CH, cfg.hc_lowrank});
        const auto mi = g.input("L0.mhc.inj", DType::BF16, {cfg.hc_count, CH});
        const auto mhc = build_gated_residual_pre(o, cfg, 1, mid, mn, md, mu, mi, true, "mhc");
        const auto router = g.input("L0.moe.gate", DType::BF16, {E, H});
        const auto shu = g.input("L0.moe.sh_gu", DType::BF16, {2 * cfg.sh_inter, H});
        const auto shd = g.input("L0.moe.sh_dn", DType::BF16, {H, cfg.sh_inter});
        const auto shg = g.input("L0.moe.sh_gate", DType::BF16, {1, H});
        const auto rs = build_router_and_shared_nodes(o, cfg, 1, mhc.mixed, router, shu, shd, shg, "moe");
        const auto w0 = g.input("experts_low", DType::F8, {E / 2, 2 * I, H});
        const auto w1 = g.input("experts_high", DType::F8, {E - E / 2, 2 * I, H});
        const auto sg = g.input("L0.moe.gu.s", DType::F32, {E, 2 * I});
        const auto dw = g.input("L0.moe.dn.w", DType::F8, {E, H, I});
        const auto ds = g.input("L0.moe.dn.s", DType::F32, {E, H});
        const auto moe = build_decode_moe_tpc(g, o, cfg, mhc.mixed, rs.topk_idx, rs.topk_w_f32,
                                               rs.shared_out, w0, w1, sg, dw, ds, "experts");
        const auto result = build_gated_residual_inject(o, cfg, 1, mid, moe, mhc.inj_w, "madd");
        emit_out(g, "draft_residual", result);
        const auto fn = g.input("hc_mixer.norm", DType::BF16, {CH});
        const auto fd = g.input("hc_mixer.down", DType::BF16, {cfg.hc_lowrank, CH});
        const auto fu = g.input("hc_mixer.up", DType::BF16, {CH, cfg.hc_lowrank});
        const auto pooled = build_gated_residual_pre(o, cfg, 1, result, fn, fd, fu, kNoTensor, false, "head").mixed;
        TensorId scores;
        if (target.has("lm_head.w")) {
            const auto w = g.input("lm_head.w", DType::F8, {cfg.vocab, H});
            const auto s = g.input("lm_head.s", DType::F32, {cfg.vocab});
            auto [x, xs] = quantize_row_fast(g, o, pooled, "head_q");
            scores = o.cast(fp8_gemm_fast(g, o, x, xs, w, s, "lm"), DType::F32, "scores");
        } else {
            const auto w = g.input("lm_head", DType::BF16, {cfg.vocab, H});
            scores = o.linear_bf16(pooled, w, "scores", DType::F32);
        }
        emit_out(g, "logits", scores);
        emit_out(g, "argmax", o.reshape(o.argmax(scores, "best"), {1}, "best_row"));
        recipe = g.compile("fn_mtp_dense_" + std::to_string(cells));
        return *recipe;
    }

    void bind_weights(const Recipe& recipe, std::vector<Binding>& bindings) const {
        for (const auto& t : recipe.tensors()) {
            if (draft.has(t.name)) {
                draft.check(t.name, t.dtype, t.shape);
                bindings.push_back(draft.bind(t.name, t.name));
            } else if (t.name.starts_with("lm_head")) {
                target.check(t.name, t.dtype, t.shape);
                bindings.push_back(target.bind(t.name, t.name));
            } else if (t.name == "experts_low" || t.name == "experts_high") {
                const auto E = cfg.num_experts;
                const std::vector<uint64_t> expected{E, 2 * cfg.moe_inter, cfg.hidden};
                draft.check("L0.moe.gu.w", DType::F8, expected);
                const uint64_t offset = t.name == "experts_high" ? uint64_t(E / 2) * expected[1] * expected[2] : 0;
                bindings.push_back(draft.bind_slice(t.name, "L0.moe.gu.w", offset));
            }
        }
    }

    void prepare_rows(const DeviceBuffer& residual, uint64_t offset,
                      std::span<const int32_t> tokens, bool kv_only) {
        if (tokens.empty() || tokens.size() > capacity - rows || tokens.size() > kObserveRows ||
            std::any_of(tokens.begin(), tokens.end(), [&](int32_t t) { return t < 0 || uint32_t(t) >= cfg.vocab; })) {
            throw std::out_of_range("MTP row or token exceeds its bounds");
        }
        auto& recipe = prepare_recipe(uint32_t(tokens.size()), kv_only);
        std::vector<Binding> b = {
            {"residual", &residual, offset}, {"ids", &ids, 0}, {"cos", &cos, 0}, {"sin", &sin, 0},
            {"key", &k_cache, rows * kv_bytes}, {"value", &v_cache, rows * kv_bytes},
        };
        if (!kv_only) {
            b.push_back({"initial", &init, 0});
            b.push_back({"query", &q, 0});
            b.push_back({"gate", &gate, 0});
            b.push_back({"inject", &inj, 0});
        }
        bind_weights(recipe, b);
        auto& staging = *row_staging[next_staging];
        next_staging = (next_staging + 1) % row_staging.size();
        if (staging.consumed.recorded()) staging.consumed.synchronize();
        std::memcpy(staging.ids.data(), tokens.data(), tokens.size_bytes());
        auto* rope = staging.rope.as<float>();
        const auto half = inverse_freq.size();
        const uint64_t count = tokens.size() * half;
        for (size_t row = 0; row < tokens.size(); ++row) {
            for (size_t i = 0; i < half; ++i) {
                const auto angle = double(rows + row) * inverse_freq[i];
                rope[row * half + i] = float(std::cos(angle));
                rope[count + row * half + i] = float(std::sin(angle));
            }
        }
        const uint64_t bytes = count * sizeof(float);
        stream.upload(staging.ids, 0, ids, 0, tokens.size_bytes());
        stream.upload(staging.rope, 0, cos, 0, bytes);
        stream.upload(staging.rope, bytes, sin, 0, bytes);
        staging.consumed.record(stream);
        recipe.enqueue(stream, b);
    }
};

MtpDraft::MtpDraft(const Device& dev, const Stream& stream, const WeightPack& draft,
                   const WeightPack& target, uint32_t capacity)
    : impl_(std::make_unique<Impl>(dev, stream, draft, target, capacity)) {}

MtpDraft::~MtpDraft() = default;

void MtpDraft::observe(const DeviceBuffer& residual, uint64_t offset, int32_t token) {
    observe_rows(residual, offset, std::span<const int32_t>(&token, 1));
}

void MtpDraft::observe_rows(const DeviceBuffer& residual, uint64_t offset, std::span<const int32_t> tokens) {
    auto& p = *impl_;
    const uint64_t stride = uint64_t(p.cfg.hc_hidden()) * 2;
    if (tokens.size() > p.capacity - p.rows || offset > residual.size() ||
        tokens.size() > (residual.size() - offset) / stride) {
        throw std::out_of_range("MTP observation exceeds its input or cache capacity");
    }
    for (size_t row = 0; row < tokens.size();) {
        const auto n = std::bit_floor(std::min<size_t>(Impl::kObserveRows, tokens.size() - row));
        p.prepare_rows(residual, offset + row * stride, tokens.subspan(row, n), true);
        p.rows += uint32_t(n);
        row += n;
    }
}

int32_t MtpDraft::predict(const DeviceBuffer& residual, uint64_t offset, int32_t token, float* logits_out) {
    auto& p = *impl_;
    const auto next = p.rows + 1;
    if (next > p.capacity) throw std::out_of_range("MTP KV capacity exceeded");
    const bool windowed = (next > Impl::kMtpWindow);
    const uint32_t start = windowed ? (next - Impl::kMtpWindow) : 0u;
    const uint32_t cells = windowed ? Impl::kMtpWindow : std::min(p.capacity, std::max(128u, std::bit_ceil(next)));
    auto& r = p.finish_recipe(cells);
    std::vector<Binding> b = {
        {"query", &p.q, 0}, {"keys", &p.k_cache, uint64_t(start) * p.kv_bytes},
        {"values", &p.v_cache, uint64_t(start) * p.kv_bytes}, p.attention_mask(next),
        {"initial", &p.init, 0}, {"gate", &p.gate, 0}, {"inject", &p.inj, 0},
        {"draft_residual", &p.output, 0}, {"argmax", &p.argmax, 0}, {"logits", &p.logits, 0},
    };
    p.bind_weights(r, b);
    p.prepare_rows(residual, offset, std::span<const int32_t>(&token, 1), false);
    r.enqueue(p.stream, b);
    p.stream.download(p.argmax, 0, p.host_argmax, 0, p.argmax.size());
    if (logits_out) p.stream.download(p.logits, 0, p.host_logits, 0, p.logits.size());
    p.stream.synchronize();
    if (logits_out) std::memcpy(logits_out, p.host_logits.data(), p.logits.size());
    ++p.rows;
    return *p.host_argmax.as<int32_t>();
}

uint32_t MtpDraft::predict_chain(const DeviceBuffer& residual, uint64_t offset, int32_t first_token,
                                 uint32_t k_steps, int32_t* drafts_out) {
    auto& p = *impl_;
    if (k_steps == 0 || p.rows >= p.capacity) return 0;
    if (first_token < 0 || uint32_t(first_token) >= p.cfg.vocab) {
        throw std::out_of_range("MTP chain first_token outside vocab");
    }
    const uint32_t steps = std::min<uint32_t>(k_steps, std::min<uint32_t>(Impl::kMaxChain, p.capacity - p.rows));
    const uint32_t restore = p.rows;
    const size_t half = p.inverse_freq.size();
    const uint64_t rope_row_bytes = uint64_t(half) * sizeof(float);  // 128B aligned!

    // Upload first_token + all K steps' cos/sin ONCE (uses dedicated chain staging buffers -> no sync after observe!)
    *p.host_chain_ids.as<int32_t>() = first_token;
    auto* rope = p.host_chain_rope.as<float>();
    const uint64_t total_rope = uint64_t(steps) * half;
    for (uint32_t j = 0; j < steps; ++j) {
        for (size_t i = 0; i < half; ++i) {
            const double ang = double(restore + j) * p.inverse_freq[i];
            rope[j * half + i] = float(std::cos(ang));
            rope[total_rope + j * half + i] = float(std::sin(ang));
        }
    }
    p.stream.upload(p.host_chain_ids, 0, p.chain_ids, 0, sizeof(int32_t));
    p.stream.upload(p.host_chain_rope, 0, p.chain_cos, 0, total_rope * sizeof(float));
    p.stream.upload(p.host_chain_rope, total_rope * sizeof(float), p.chain_sin, 0, total_rope * sizeof(float));

    auto& prep_r = p.prepare_recipe(1, false);
    for (uint32_t j = 0; j < steps; ++j) {
        const uint32_t row_j = restore + j;
        const uint32_t next_j = row_j + 1;
        const DeviceBuffer* res_buf = (j == 0) ? &residual : (((j - 1) & 1) ? &p.output_alt : &p.output);
        const uint64_t res_off = (j == 0) ? offset : 0ULL;
        const DeviceBuffer* id_buf = (j == 0) ? &p.chain_ids : &p.chain_argmax;
        const uint64_t id_off = (j == 0) ? 0ULL : uint64_t(j - 1) * 128ULL;
        std::vector<Binding> pb = {
            {"residual", res_buf, res_off},
            {"ids", id_buf, id_off},
            {"cos", &p.chain_cos, uint64_t(j) * rope_row_bytes},
            {"sin", &p.chain_sin, uint64_t(j) * rope_row_bytes},
            {"key", &p.k_cache, uint64_t(row_j) * p.kv_bytes},
            {"value", &p.v_cache, uint64_t(row_j) * p.kv_bytes},
            {"initial", &p.init, 0}, {"query", &p.q, 0}, {"gate", &p.gate, 0}, {"inject", &p.inj, 0},
        };
        p.bind_weights(prep_r, pb);
        prep_r.enqueue(p.stream, pb);

        const bool windowed = (next_j > Impl::kMtpWindow);
        const uint32_t start_j = windowed ? (next_j - Impl::kMtpWindow) : 0u;
        const uint32_t cells_j = windowed ? Impl::kMtpWindow : std::min(p.capacity, std::max(128u, std::bit_ceil(next_j)));
        auto& fin_r = p.finish_recipe(cells_j);
        DeviceBuffer* out_buf = (j & 1) ? &p.output_alt : &p.output;
        std::vector<Binding> fb = {
            {"query", &p.q, 0},
            {"keys", &p.k_cache, uint64_t(start_j) * p.kv_bytes},
            {"values", &p.v_cache, uint64_t(start_j) * p.kv_bytes},
            p.attention_mask(next_j),
            {"initial", &p.init, 0}, {"gate", &p.gate, 0}, {"inject", &p.inj, 0},
            {"draft_residual", out_buf, 0},
            {"argmax", &p.chain_argmax, uint64_t(j) * 128ULL},
            {"logits", &p.logits, 0},
        };
        p.bind_weights(fin_r, fb);
        fin_r.enqueue(p.stream, fb);
    }
    p.stream.download(p.chain_argmax, 0, p.host_chain_argmax, 0, uint64_t(steps) * 128ULL);
    p.stream.synchronize();
    const auto* out_ptr = static_cast<const uint8_t*>(p.host_chain_argmax.data());
    for (uint32_t j = 0; j < steps; ++j) {
        drafts_out[j] = *reinterpret_cast<const int32_t*>(out_ptr + uint64_t(j) * 128ULL);
    }
    p.rows = restore;
    return steps;
}

const DeviceBuffer& MtpDraft::output_residual() const { return impl_->output; }
uint32_t MtpDraft::size() const { return impl_->rows; }
uint32_t MtpDraft::capacity() const { return impl_->capacity; }

void MtpDraft::rewind(uint32_t rows) {
    if (rows > size()) throw std::invalid_argument("MTP rewind cannot advance KV");
    impl_->rows = rows;
}

void MtpDraft::swap_session(Session& session) {
    std::swap(impl_->k_cache, session.key);
    std::swap(impl_->v_cache, session.value);
    std::swap(impl_->rows, session.rows);
    std::swap(impl_->capacity, session.capacity);
}

void MtpDraft::allocate_session(uint32_t capacity) {
    auto& p = *impl_;
    p.k_cache = DeviceBuffer(p.dev, capacity * p.kv_bytes);
    p.v_cache = DeviceBuffer(p.dev, capacity * p.kv_bytes);
    p.rows = 0;
    p.capacity = capacity;
    if (capacity) {
        p.stream.zero(p.k_cache, 0, p.k_cache.size());
        p.stream.zero(p.v_cache, 0, p.v_cache.size());
        p.stream.synchronize();
    }
}

uint64_t MtpDraft::prefix_bytes(uint32_t rows) const { return 2 * rows * impl_->kv_bytes; }

void MtpDraft::transfer_prefix(HostBuffer& host, uint64_t offset, uint32_t rows, bool restore) {
    auto& p = *impl_;
    if (rows > p.capacity) throw std::out_of_range("MTP prefix exceeds session capacity");
    const uint64_t bytes = rows * p.kv_bytes;
    if (bytes) {
        if (restore) {
            p.stream.upload(host, offset, p.k_cache, 0, bytes);
            p.stream.upload(host, offset + bytes, p.v_cache, 0, bytes);
        } else {
            p.stream.download(p.k_cache, 0, host, offset, bytes);
            p.stream.download(p.v_cache, 0, host, offset + bytes, bytes);
        }
    }
    if (restore) p.rows = rows;
}

int FlashNextStage::chunk_idx(uint32_t S) {
    if (S == 1) return 0;
    if (S == kMidChunk64) return 1;
    if (S == kMidChunk128) return 2;
    if (S == kMidChunk256) return 3;
    if (S == kMidChunk512) return 4;
    if (S == kMidChunk1024) return 5;
    if (S == kMidChunk2048) return 6;
    if (S == kPrefillChunk) return 7;
    throw std::invalid_argument("Unsupported chunk size S=" + std::to_string(S));
}

int FlashNextStage::prefill_s_idx(uint32_t S) {
    if (S == kMidChunk64) return 0;
    if (S == kMidChunk128) return 1;
    if (S == kMidChunk256) return 2;
    if (S == kMidChunk512) return 3;
    if (S == kMidChunk1024) return 4;
    if (S == kMidChunk2048) return 5;
    if (S == kPrefillChunk) return 6;
    throw std::invalid_argument("Unsupported prefill chunk S=" + std::to_string(S));
}

uint32_t FlashNextStage::chunk_len(int cidx) {
    static constexpr uint32_t kLens[kNumChunks] = {
        1, kMidChunk64, kMidChunk128, kMidChunk256, kMidChunk512, kMidChunk1024, kMidChunk2048, kPrefillChunk};
    return kLens[cidx];
}

uint32_t FlashNextStage::prefill_len(int s_idx) {
    static constexpr uint32_t kLens[kNumPrefillChunks] = {
        kMidChunk64, kMidChunk128, kMidChunk256, kMidChunk512, kMidChunk1024, kMidChunk2048, kPrefillChunk};
    return kLens[s_idx];
}

uint32_t FlashNextStage::kv_bucket_size(int idx) {
    static constexpr uint32_t kBuckets[3] = {128, 512, 2052};
    return kBuckets[idx];
}

int FlashNextStage::kv_bucket_for(uint32_t len) {
    if (len <= 128) return 0;
    if (len <= 512) return 1;
    return 2;
}

uint32_t FlashNextStage::dense_prefill_kv_size(int dbidx) {
    static constexpr uint32_t kBuckets[kNumDensePrefillBuckets] = {256, 1024, 2176};
    return kBuckets[dbidx];
}

int FlashNextStage::dense_prefill_kv_for(uint32_t len) {
    if (len <= 256) return 0;
    if (len <= 1024) return 1;
    return 2;
}

uint32_t FlashNextStage::qsa_blk_bucket_size(int blk_bidx) {
    static constexpr uint32_t kBuckets[kNumBlkBuckets] = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
    return kBuckets[blk_bidx];
}

int FlashNextStage::qsa_blk_bucket_for(uint32_t total_len) {
    for (int i = 0; i < kNumBlkBuckets; ++i) {
        if (total_len <= qsa_blk_bucket_size(i) * 4u) return i;
    }
    return kNumBlkBuckets - 1;
}

FlashNextStage::FlashNextStage(const Device& dev, const Stream& stream, const WeightPack& weights,
                               HostPleTable* ple_host, uint32_t max_ctx, bool dynamic)
    : dev_(dev), stream_(stream), w_(weights), ple_host_(ple_host),
      cfg_(FlashNextConfig::from_pack(weights)), max_ctx_(max_ctx),
      max_blk_rows_(qsa_blk_bucket_size(qsa_blk_bucket_for(max_ctx))),
      kv_rows_(max_blk_rows_ * 4u),
      rope_rows_(uint64_t(max_ctx_) + kPrefillChunk),
      dynamic_(dynamic),
      host_ids_(dev, kPrefillChunk * sizeof(int32_t)),
      host_ple_emb_(dev, kPrefillChunk * cfg_.hidden * 2),
      host_logits_(dev, cfg_.vocab * sizeof(float)),
      host_argmax_(dev, kMaxVerifyT * sizeof(int32_t)) {

    const uint64_t S = kPrefillChunk;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();

    for (int i = 0; i < 2; ++i) hyper_buf_[i] = DeviceBuffer(dev_, S * HCH * 2);
    tok_ids_dev_ = DeviceBuffer(dev_, S * sizeof(int32_t));
    ple_emb_dev_ = DeviceBuffer(dev_, S * H * 2);
    for (int i = 0; i < 2; ++i) ple_conv_state_[i] = DeviceBuffer(dev_, uint64_t(cfg_.ple_conv_state_len()) * HCH * 2);
    ple_conv_pad_dev_ = DeviceBuffer(dev_, uint64_t(kMidChunk64 + cfg_.ple_conv_state_len()) * HCH * 2);
    gdn_conv_pad_dev_ = DeviceBuffer(dev_, uint64_t(kMidChunk64 + cfg_.conv_kernel - 1) * cfg_.conv_dim() * 2);
    {
        // 65 rows x 64 F32 (256B/row, 128B aligned): row v has 1.0 for [0..v-1], 0.0 for [v..63]
        const uint64_t bytes = 65ULL * 64ULL * sizeof(float);
        gdn_valid_mask_dev_ = DeviceBuffer(dev_, bytes);
        HostBuffer hb(dev_, bytes);
        float* ptr = hb.as<float>();
        for (uint32_t v = 0; v <= 64; ++v) {
            for (uint32_t i = 0; i < 64; ++i) ptr[v * 64 + i] = (i < v) ? 1.0f : 0.0f;
        }
        stream_.upload(hb, 0, gdn_valid_mask_dev_, 0, bytes);
        stream_.synchronize();
    }

    hyper_mid_ = DeviceBuffer(dev_, S * HCH * 2);
    mlp_in_ = DeviceBuffer(dev_, S * H * 2);
    inj_w_mlp_ = DeviceBuffer(dev_, S * cfg_.hc_count * 2);
    shared_out_ = DeviceBuffer(dev_, S * H * 2);
    topk_w_dev_ = DeviceBuffer(dev_, S * cfg_.top_k * sizeof(float));
    topk_idx_dev_ = DeviceBuffer(dev_, S * cfg_.top_k * sizeof(int32_t));

    qsa_q_ = DeviceBuffer(dev_, S * cfg_.heads * cfg_.head_dim * 2);
    qsa_k_ = DeviceBuffer(dev_, S * cfg_.kv_heads * cfg_.head_dim * 2);
    qsa_v_ = DeviceBuffer(dev_, S * cfg_.kv_heads * cfg_.head_dim * 2);
    qsa_gate_ = DeviceBuffer(dev_, S * cfg_.heads * cfg_.head_dim * 2);
    qsa_iq_ = DeviceBuffer(dev_, S * cfg_.idx_heads * cfg_.idx_head_dim * 2);
    qsa_ik_ = DeviceBuffer(dev_, S * cfg_.idx_head_dim * 2);
    qsa_inj_w_ = DeviceBuffer(dev_, S * cfg_.hc_count * 2);
    qsa_attn_out_ = DeviceBuffer(dev_, S * cfg_.heads * cfg_.head_dim * 2);
    qsa_top_ids_ = DeviceBuffer(dev_, S * 512ULL * sizeof(int32_t));
    qsa_top_vals_ = DeviceBuffer(dev_, S * 512ULL * sizeof(float));

    // Precompute device causal mask tables for zero-upload dense QSA decode (S=1)
    for (int b = 0; b < 3; ++b) {
        const uint32_t KV = kv_bucket_size(b);
        const uint32_t stride = (b == 2) ? kQsaMaskStride2 : KV;
        const uint64_t bytes = uint64_t(KV) * stride * sizeof(float);
        qsa_dec_mask_[b] = DeviceBuffer(dev_, bytes);
        HostBuffer hb(dev_, bytes);
        float* ptr = hb.as<float>();
        for (uint32_t pos = 0; pos < KV; ++pos) {
            float* row = ptr + uint64_t(pos) * stride;
            for (uint32_t ki = 0; ki < stride; ++ki) row[ki] = (ki <= pos) ? 0.0f : -1e9f;
        }
        stream_.upload(hb, 0, qsa_dec_mask_[b], 0, bytes);
        stream_.synchronize();
    }

    // Precompute device causal BF16 mask tables for zero-upload dense QSA prefill SDPA (KV = 256, 1024, 2176)
    const uint16_t neg_inf_bf16 = to_bf16(-3.0e38f);
    const uint16_t zero_bf16 = to_bf16(0.0f);
    for (int db = 0; db < kNumDensePrefillBuckets; ++db) {
        const uint32_t KV = dense_prefill_kv_size(db);
        const uint64_t bytes = uint64_t(KV) * KV * 2;
        qsa_dense_mask_bf16_[db] = DeviceBuffer(dev_, bytes);
        HostBuffer hb(dev_, bytes);
        uint16_t* ptr = hb.as<uint16_t>();
        for (uint32_t pos = 0; pos < KV; ++pos) {
            uint16_t* row = ptr + uint64_t(pos) * KV;
            for (uint32_t ki = 0; ki < KV; ++ki) row[ki] = (ki <= pos) ? zero_bf16 : neg_inf_bf16;
        }
        stream_.upload(hb, 0, qsa_dense_mask_bf16_[db], 0, bytes);
        stream_.synchronize();
    }

    // Precompute 128B-aligned pos_table_dev_ for zero-upload runtime `pos` binding!
    {
        const uint64_t npos = rope_rows_;
        const uint64_t bytes = npos * 128ULL;
        pos_table_dev_ = DeviceBuffer(dev_, bytes);
        HostBuffer hb(dev_, bytes);
        std::memset(hb.data(), 0, bytes);
        int32_t* ptr = hb.as<int32_t>();
        for (uint64_t p = 0; p < npos; ++p) {
            for (uint64_t t = 0; t < 8; ++t) ptr[p * 32ULL + t] = int32_t(std::min(p + t, npos - 1));
        }
        stream_.upload(hb, 0, pos_table_dev_, 0, bytes);
        stream_.synchronize();
    }

    // Precompute [E, E] F32 upper-triangular 1s matrix for on-device MoE tile prefix sum!
    {
        const uint64_t E = cfg_.num_experts;
        const uint64_t bytes = E * E * sizeof(float);
        tile_upper_dev_ = DeviceBuffer(dev_, bytes);
        HostBuffer hb(dev_, bytes);
        float* ptr = hb.as<float>();
        for (uint64_t i = 0; i < E; ++i) {
            for (uint64_t j = 0; j < E; ++j) ptr[i * E + j] = (i <= j) ? 1.0f : 0.0f;
        }
        stream_.upload(hb, 0, tile_upper_dev_, 0, bytes);
        stream_.synchronize();
    }

    if (cfg_.stage == 1) {
        logits_dev_ = DeviceBuffer(dev_, uint64_t(cfg_.vocab) * sizeof(float));
        argmax_dev_ = DeviceBuffer(dev_, kMaxVerifyT * sizeof(int32_t));
    }

    // RoPE tables [rope_rows_, 32] F32
    {
        const uint64_t R2 = cfg_.rotary_dim / 2;
        const uint64_t bytes = rope_rows_ * R2 * sizeof(float);
        cos_tab_ = DeviceBuffer(dev_, bytes);
        sin_tab_ = DeviceBuffer(dev_, bytes);
        HostBuffer stg(dev_, bytes);
        float* ptr = stg.as<float>();
        for (uint64_t r = 0; r < rope_rows_; ++r) {
            for (uint64_t i = 0; i < R2; ++i) {
                const double inv = std::pow(cfg_.rope_theta, -double(2 * i) / double(cfg_.rotary_dim));
                ptr[r * R2 + i] = float(std::cos(double(r) * inv));
            }
        }
        stream_.upload(stg, 0, cos_tab_, 0, bytes);
        stream_.synchronize();
        for (uint64_t r = 0; r < rope_rows_; ++r) {
            for (uint64_t i = 0; i < R2; ++i) {
                const double inv = std::pow(cfg_.rope_theta, -double(2 * i) / double(cfg_.rotary_dim));
                ptr[r * R2 + i] = float(std::sin(double(r) * inv));
            }
        }
        stream_.upload(stg, 0, sin_tab_, 0, bytes);
        stream_.synchronize();
    }

    {
        auto csts = gdn_chunk_constants(64);
        for (const auto& c : csts) {
            if (c.name != "upper" && c.name != "lower" &&
                c.name != "ll8" && c.name != "ll16" && c.name != "ll32") continue;
            const uint64_t bytes = c.values.size() * sizeof(float);
            DeviceBuffer db(dev_, bytes);
            HostBuffer hb(dev_, bytes);
            std::memcpy(hb.data(), c.values.data(), bytes);
            stream_.upload(hb, 0, db, 0, bytes);
            stream_.synchronize();
            gdn_c64_.emplace_back(c.name, std::move(db));
        }
        zero_i32_ = DeviceBuffer(dev_, sizeof(int32_t));
        stream_.zero(zero_i32_, 0, sizeof(int32_t));
    }

    const uint64_t conv_bytes = uint64_t(cfg_.conv_kernel - 1) * cfg_.conv_dim() * 2;
    const uint64_t ssm_bytes = uint64_t(cfg_.lin_v_heads) * cfg_.lin_k_dim * cfg_.lin_v_dim * sizeof(float);
    const uint64_t kv_bytes = dynamic_ ? 0 : uint64_t(kv_rows_) * cfg_.kv_heads * cfg_.head_dim * 2;
    const uint64_t ik_cache_bytes = dynamic_ ? 0 : uint64_t(kv_rows_) * cfg_.idx_head_dim * 2;
    const uint64_t blk_k_bytes = dynamic_ ? 0 : uint64_t(max_blk_rows_) * cfg_.idx_head_dim * 2;

    const uint32_t local_n = cfg_.layer_end - cfg_.layer_start;
    layer_slot_.resize(local_n, -1);
    HostBuffer kln_stg(dev_, cfg_.idx_head_dim * sizeof(float));
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        if (cfg_.is_qsa[l]) {
            layer_slot_[l - cfg_.layer_start] = int(k_cache_.size());
            k_cache_.emplace_back(dev_, kv_bytes);
            v_cache_.emplace_back(dev_, kv_bytes);
            qsa_ik_cache_.emplace_back(dev_, ik_cache_bytes);
            qsa_blk_k_cache_.emplace_back(dev_, blk_k_bytes);
            stream_.zero(k_cache_.back(), 0, kv_bytes);
            stream_.zero(v_cache_.back(), 0, kv_bytes);
            stream_.zero(qsa_blk_k_cache_.back(), 0, blk_k_bytes);

            auto raw_kn = w_.read(L(l, "idx.kn"));
            const auto* u16 = reinterpret_cast<const uint16_t*>(raw_kn.data());
            float* kw = kln_stg.as<float>();
            for (uint32_t d = 0; d < cfg_.idx_head_dim; ++d) kw[d] = 1.0f + from_bf16(u16[d]);
            qsa_k_ln_w_dev_.emplace_back(dev_, cfg_.idx_head_dim * sizeof(float));
            stream_.upload(kln_stg, 0, qsa_k_ln_w_dev_.back(), 0, cfg_.idx_head_dim * sizeof(float));
            stream_.synchronize();
        } else {
            layer_slot_[l - cfg_.layer_start] = int(gdn_conv_.size());
            gdn_conv_.emplace_back(dev_, conv_bytes);
            gdn_conv_alt_.emplace_back(dev_, conv_bytes);
            gdn_conv_side_.push_back(0);
            gdn_ssm_.emplace_back(dev_, ssm_bytes);
            gdn_ssm_alt_.emplace_back(dev_, ssm_bytes);
            gdn_ssm_side_.push_back(0);
            gdn_ver_qkv_.emplace_back(dev_, uint64_t(kMaxVerifyT) * cfg_.conv_dim() * 2ULL);
            gdn_ver_decay_.emplace_back(dev_, uint64_t(kMaxVerifyT) * cfg_.lin_v_heads * sizeof(float));
            gdn_ver_beta_.emplace_back(dev_, uint64_t(kMaxVerifyT) * cfg_.lin_v_heads * 2ULL);
            gdn_ver_conv_pad_.emplace_back(dev_, uint64_t(kMaxVerifyT + cfg_.conv_kernel - 1) * cfg_.conv_dim() * 2ULL);
        }
    }

    cp_bytes_ = uint64_t(gdn_conv_.size()) * (conv_bytes + ssm_bytes) + ple_conv_state_[0].size();
    cp_buf_.reserve(kMaxCheckpoints);
    cp_pos_.assign(kMaxCheckpoints, 0);
    cp_ple_ctx_.resize(kMaxCheckpoints);
    for (uint32_t s = 0; s < kMaxCheckpoints; ++s) {
        cp_buf_.emplace_back(dev_, cp_bytes_);
    }

    reset_state();
}

void FlashNextStage::swap_session(Session& s) {
    k_cache_.swap(s.k);
    v_cache_.swap(s.v);
    qsa_ik_cache_.swap(s.index);
    qsa_blk_k_cache_.swap(s.compressed);
    gdn_conv_.swap(s.conv);
    gdn_conv_alt_.swap(s.conv_alt);
    gdn_ssm_.swap(s.ssm);
    gdn_ssm_alt_.swap(s.ssm_alt);
    gdn_conv_side_.swap(s.conv_side);
    gdn_ssm_side_.swap(s.ssm_side);
    std::swap(ple_conv_state_, s.ple);
    std::swap(ple_conv_side_, s.ple_side);
    if (ple_host_) {
        auto ctx = ple_host_->get_ctx();
        ple_host_->reset();
        ple_host_->set_ctx(s.ple_ctx);
        s.ple_ctx = std::move(ctx);
    }
}

void FlashNextStage::allocate_session(uint32_t capacity) {
    const uint64_t kv = uint64_t(capacity) * cfg_.kv_heads * cfg_.head_dim * 2;
    const uint64_t idx = uint64_t(capacity) * cfg_.idx_head_dim * 2;
    k_cache_.clear();
    v_cache_.clear();
    qsa_ik_cache_.clear();
    qsa_blk_k_cache_.clear();
    for (size_t i = 0; i < qsa_k_ln_w_dev_.size(); ++i) {
        k_cache_.emplace_back(dev_, kv);
        v_cache_.emplace_back(dev_, kv);
        qsa_ik_cache_.emplace_back(dev_, idx);
        qsa_blk_k_cache_.emplace_back(dev_, idx / 4);
        if (capacity) {
            stream_.zero(k_cache_.back(), 0, kv);
            stream_.zero(v_cache_.back(), 0, kv);
            stream_.zero(qsa_blk_k_cache_.back(), 0, idx / 4);
        }
    }
    if (capacity && gdn_conv_.empty()) {
        const uint64_t cv = uint64_t(cfg_.conv_kernel - 1) * cfg_.conv_dim() * 2;
        const uint64_t ss = uint64_t(cfg_.lin_v_heads) * cfg_.lin_k_dim * cfg_.lin_v_dim * sizeof(float);
        const size_t linear = layer_slot_.size() - qsa_k_ln_w_dev_.size();
        for (size_t i = 0; i < linear; ++i) {
            gdn_conv_.emplace_back(dev_, cv);
            gdn_conv_alt_.emplace_back(dev_, cv);
            gdn_ssm_.emplace_back(dev_, ss);
            gdn_ssm_alt_.emplace_back(dev_, ss);
        }
        gdn_conv_side_.resize(linear);
        gdn_ssm_side_.resize(linear);
        for (auto& b : ple_conv_state_) {
            b = DeviceBuffer(dev_, uint64_t(cfg_.ple_conv_state_len()) * cfg_.hc_hidden() * 2);
        }
    }
    if (capacity) reset_state();
}

uint64_t FlashNextStage::prefix_bytes(uint32_t pos) const {
    const uint64_t kv = uint64_t(pos) * cfg_.kv_heads * cfg_.head_dim * 2;
    const uint64_t index = uint64_t(cfg_.idx_head_dim) * 2;
    return cp_bytes_ + qsa_k_ln_w_dev_.size() * (2 * kv + (uint64_t(pos) + pos / 4) * index);
}

void FlashNextStage::transfer_prefix(HostBuffer& host, uint32_t pos, uint32_t checkpoint, bool restore) {
    const uint64_t kv = uint64_t(pos) * cfg_.kv_heads * cfg_.head_dim * 2;
    const uint64_t index = uint64_t(cfg_.idx_head_dim) * 2;
    uint64_t offset = 0;
    const auto transfer = [&](const DeviceBuffer& buffer, uint64_t bytes) {
        if (!bytes) return;
        if (restore) stream_.upload(host, offset, buffer, 0, bytes);
        else stream_.download(buffer, 0, host, offset, bytes);
        offset += bytes;
    };
    transfer(cp_buf_.at(checkpoint), cp_bytes_);
    for (size_t i = 0; i < k_cache_.size(); ++i) {
        transfer(k_cache_[i], kv);
        transfer(v_cache_[i], kv);
        transfer(qsa_ik_cache_[i], uint64_t(pos) * index);
        transfer(qsa_blk_k_cache_[i], uint64_t(pos / 4) * index);
    }
    stream_.synchronize();
}

void FlashNextStage::reset_state() {
    for (auto& b : ple_conv_state_) stream_.zero(b, 0, b.size());
    ple_conv_side_ = 0;
    for (size_t i = 0; i < gdn_conv_.size(); ++i) {
        stream_.zero(gdn_conv_[i], 0, gdn_conv_[i].size());
        stream_.zero(gdn_conv_alt_[i], 0, gdn_conv_alt_[i].size());
        gdn_conv_side_[i] = 0;
        stream_.zero(gdn_ssm_[i], 0, gdn_ssm_[i].size());
        stream_.zero(gdn_ssm_alt_[i], 0, gdn_ssm_alt_[i].size());
        gdn_ssm_side_[i] = 0;
    }
    if (ple_host_) ple_host_->reset();
    stream_.synchronize();
}

void FlashNextStage::save_checkpoint(uint32_t slot, uint32_t pos) {
    if (slot >= kMaxCheckpoints) throw std::out_of_range("save_checkpoint: bad slot");
    uint64_t off = 0;
    auto& dst = cp_buf_[slot];
    stream_.copy(ple_conv_state_[ple_conv_side_], 0, dst, off, ple_conv_state_[0].size());
    off += ple_conv_state_[0].size();
    for (size_t i = 0; i < gdn_conv_.size(); ++i) {
        const auto& csrc = gdn_conv_side_[i] ? gdn_conv_alt_[i] : gdn_conv_[i];
        const auto& ssrc = gdn_ssm_side_[i] ? gdn_ssm_alt_[i] : gdn_ssm_[i];
        stream_.copy(csrc, 0, dst, off, csrc.size());
        off += csrc.size();
        stream_.copy(ssrc, 0, dst, off, ssrc.size());
        off += ssrc.size();
    }
    cp_pos_[slot] = pos;
    if (ple_host_) cp_ple_ctx_[slot] = ple_host_->get_ctx();
}

void FlashNextStage::restore_checkpoint(uint32_t slot) {
    if (slot >= kMaxCheckpoints) throw std::out_of_range("restore_checkpoint: bad slot");
    uint64_t off = 0;
    const auto& src = cp_buf_[slot];
    stream_.copy(src, off, ple_conv_state_[0], 0, ple_conv_state_[0].size());
    ple_conv_side_ = 0;
    off += ple_conv_state_[0].size();
    for (size_t i = 0; i < gdn_conv_.size(); ++i) {
        stream_.copy(src, off, gdn_conv_[i], 0, gdn_conv_[i].size());
        gdn_conv_side_[i] = 0;
        off += gdn_conv_[i].size();
        stream_.copy(src, off, gdn_ssm_[i], 0, gdn_ssm_[i].size());
        gdn_ssm_side_[i] = 0;
        off += gdn_ssm_[i].size();
    }
    if (ple_host_) ple_host_->set_ctx(cp_ple_ctx_[slot]);
    stream_.synchronize();
}

void FlashNextStage::warmup_recipes() {
    static const bool no_mega = std::getenv("G2FN_NO_MEGAGRAPH") != nullptr;
    static const bool full_mega = std::getenv("G2FN_FULL_MEGA") != nullptr;
    static const bool force_block4 = std::getenv("G2FN_BLOCK4") != nullptr;
    // V8.3: Single-layer fused GDN + single-layer fused QSA is fastest (45us upfront stall, 100% overlapped)!
    const bool use_mega = cfg_.dense_fp8 && !cfg_.dense_fp8_selective && !no_mega && (full_mega || force_block4);
    const int c_start = use_mega ? 1 : 0;

    if (cfg_.stage == 0) {
        for (int c = c_start; c < kNumChunks; ++c) (void)get_embed_r(c);
        if (cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) && cfg_.ple_layer_idx < int32_t(cfg_.layer_end)) {
            for (int c = c_start; c < kNumChunks; ++c) (void)get_ple_gpu_r(c);
        }
    }
    if (!use_mega) (void)get_gdn_decode_full_r();
    for (int s = 0; s < kNumPrefillChunks; ++s) (void)get_gdn_pre_r(s);
    for (int c = 1; c < kNumChunks; ++c) {
        (void)get_qsa_qkv_r(c);
        (void)get_qsa_pool_blocks_r(c);
    }
    for (int s = 0; s < kNumPrefillChunks; ++s) {
        for (int db = 0; db < kNumDensePrefillBuckets; ++db) {
            if (dense_prefill_kv_size(db) >= prefill_len(s)) (void)get_qsa_dense_sdpa_r(s, db);
        }
        (void)get_qsa_post_r(s);
        (void)get_moe_mme_prefill_r(s);
    }
    const int max_warm_blk = std::min(2, qsa_blk_bucket_for(max_ctx_));
    for (int bb = 0; bb <= max_warm_blk; ++bb) {
        for (int sp = 0; sp < kNumPrefillChunks; ++sp) (void)get_qsa_sparse_sdpa_r(sp, bb);
    }
    if (cfg_.stage == 1) {
        (void)get_stage1_head_r();
    }
    use_block4_ = use_mega && !full_mega && check_block4_eligible();
    if (use_block4_) {
        for (int m = 0; m < 3; ++m) ensure_block4_cache(m);
        for (int bb = 0; bb <= max_warm_blk; ++bb) ensure_block4_cache(3 + bb);
    } else if (use_mega) {
        if (k_cache_.empty()) {
            ensure_mega_cache(0);
        } else {
            for (int m = 0; m < 3; ++m) ensure_mega_cache(m);
            for (int bb = 0; bb <= max_warm_blk; ++bb) ensure_mega_cache(3 + bb);
        }
    } else {
        build_fast_decode_tables();
        if (!k_cache_.empty()) {
            for (int m = 0; m < 3; ++m) ensure_qsa_dec_full_cache(m);
            for (int bb = 0; bb <= max_warm_blk; ++bb) ensure_qsa_dec_full_cache(3 + bb);
        }
    }
}

void FlashNextStage::build_fast_decode_tables() {
    if (fast_decode_ready_) return;
    auto& gdn_r = get_gdn_decode_full_r();
    auto& qkv_r = get_qsa_qkv_r(0);
    auto& qpm_r = get_qsa_post_moe_1_r();
    const uint64_t half_gu_bytes = uint64_t(cfg_.num_experts / 2) * (2 * cfg_.moe_inter) * cfg_.hidden;

    gdn_dec_slots_ = {
        gdn_r.tensor_index("hyper_in"),
        gdn_r.tensor_index("hyper_out"),
        gdn_r.tensor_index("conv_in"),
        gdn_r.tensor_index("conv_out"),
        gdn_r.tensor_index("ssm_in"),
    };
    qsa_qkv1_slots_ = {
        qkv_r.tensor_index("hyper_in"),
        qkv_r.tensor_index("cos"),
        qkv_r.tensor_index("sin"),
        qkv_r.tensor_index("k_out"),
        qkv_r.tensor_index("v_out"),
        qkv_r.tensor_index("ik_out"),
    };
    qsa_post1_slots_ = {
        qpm_r.tensor_index("hyper_in"),
        qpm_r.tensor_index("hyper_out"),
    };

    gdn_dec_addrs_.assign(gdn_conv_.size(), std::vector<uint64_t>(gdn_r.tensors().size(), 0));
    qsa_qkv1_addrs_.assign(k_cache_.size(), std::vector<uint64_t>(qkv_r.tensors().size(), 0));
    qsa_post1_addrs_.assign(k_cache_.size(), std::vector<uint64_t>(qpm_r.tensors().size(), 0));

    auto fill = [](Recipe& r, std::vector<uint64_t>& dst, std::initializer_list<Binding> bs) {
        for (const auto& b : bs) dst[r.tensor_index(b.name)] = b.buffer->address() + b.offset;
    };

    for (uint32_t layer = cfg_.layer_start; layer < cfg_.layer_end; ++layer) {
        const int slot = layer_slot_[layer - cfg_.layer_start];
        if (!cfg_.is_qsa[layer]) {
            fill(gdn_r, gdn_dec_addrs_[slot], {
                {"zero_i32", &zero_i32_, 0},
                w_.bind("ahc.norm", L(layer, "ahc.norm")),
                w_.bind("gdn.conv", L(layer, "gdn.conv")),
                w_.bind("gdn.a_log", L(layer, "gdn.a_log")),
                w_.bind("gdn.dt_bias", L(layer, "gdn.dt_bias")),
                w_.bind("gdn.norm", L(layer, "gdn.norm")),
                w_.bind("mhc.norm", L(layer, "mhc.norm")),
                w_.bind("moe.gate", L(layer, "moe.gate")),
                w_.bind("moe.sh_gate", L(layer, "moe.sh_gate")),
                w_.bind_slice("moe.gu.w0", L(layer, "moe.gu.w"), 0),
                w_.bind_slice("moe.gu.w1", L(layer, "moe.gu.w"), half_gu_bytes),
                w_.bind("moe.gu.s", L(layer, "moe.gu.s")),
                w_.bind("moe.dn.w", L(layer, "moe.dn.w")),
                w_.bind("moe.dn.s", L(layer, "moe.dn.s")),
            });
            if (cfg_.dense_fp8_selective) {
                fill(gdn_r, gdn_dec_addrs_[slot], {
                    w_.bind("ahc.down_inj", L(layer, "ahc.down_inj")),
                    w_.bind("ahc.up", L(layer, "ahc.up")),
                    w_.bind("gdn.qkvzba.w", L(layer, "gdn.qkvzba.w")),
                    w_.bind("gdn.qkvzba.s", L(layer, "gdn.qkvzba.s")),
                    w_.bind("gdn.out.w", L(layer, "gdn.out.w")),
                    w_.bind("gdn.out.s", L(layer, "gdn.out.s")),
                    w_.bind("mhc.down_inj", L(layer, "mhc.down_inj")),
                    w_.bind("mhc.up", L(layer, "mhc.up")),
                    w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")),
                    w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")),
                });
            } else if (cfg_.dense_fp8) {
                fill(gdn_r, gdn_dec_addrs_[slot], {
                    w_.bind("ahc.down_inj.w", L(layer, "ahc.down_inj.w")),
                    w_.bind("ahc.down_inj.s", L(layer, "ahc.down_inj.s")),
                    w_.bind("ahc.up.w", L(layer, "ahc.up.w")),
                    w_.bind("ahc.up.s", L(layer, "ahc.up.s")),
                    w_.bind("gdn.qkvzba.w", L(layer, "gdn.qkvzba.w")),
                    w_.bind("gdn.qkvzba.s", L(layer, "gdn.qkvzba.s")),
                    w_.bind("gdn.out.w", L(layer, "gdn.out.w")),
                    w_.bind("gdn.out.s", L(layer, "gdn.out.s")),
                    w_.bind("mhc.down_inj.w", L(layer, "mhc.down_inj.w")),
                    w_.bind("mhc.down_inj.s", L(layer, "mhc.down_inj.s")),
                    w_.bind("mhc.up.w", L(layer, "mhc.up.w")),
                    w_.bind("mhc.up.s", L(layer, "mhc.up.s")),
                    w_.bind("moe.sh_gu.w", L(layer, "moe.sh_gu.w")),
                    w_.bind("moe.sh_gu.s", L(layer, "moe.sh_gu.s")),
                    w_.bind("moe.sh_dn.w", L(layer, "moe.sh_dn.w")),
                    w_.bind("moe.sh_dn.s", L(layer, "moe.sh_dn.s")),
                });
            } else {
                fill(gdn_r, gdn_dec_addrs_[slot], {
                    w_.bind("ahc.down", L(layer, "ahc.down")),
                    w_.bind("ahc.up", L(layer, "ahc.up")),
                    w_.bind("ahc.inj", L(layer, "ahc.inj")),
                    w_.bind("gdn.qkvz", L(layer, "gdn.qkvz")),
                    w_.bind("gdn.ba", L(layer, "gdn.ba")),
                    w_.bind("gdn.out", L(layer, "gdn.out")),
                    w_.bind("mhc.down", L(layer, "mhc.down")),
                    w_.bind("mhc.up", L(layer, "mhc.up")),
                    w_.bind("mhc.inj", L(layer, "mhc.inj")),
                    w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")),
                    w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")),
                });
            }
        } else {
            fill(qkv_r, qsa_qkv1_addrs_[slot], {
                {"inj_w", &qsa_inj_w_, 0},
                {"q_out", &qsa_q_, 0},
                {"k_out", &qsa_k_, 0},
                {"v_out", &qsa_v_, 0},
                {"gate_out", &qsa_gate_, 0},
                {"iq_out", &qsa_iq_, 0},
                {"ik_out", &qsa_ik_, 0},
                w_.bind("ahc.norm", L(layer, "ahc.norm")),
                w_.bind("attn.qn", L(layer, "attn.qn")),
                w_.bind("attn.kn", L(layer, "attn.kn")),
                w_.bind("idx.qn", L(layer, "idx.qn")),
            });
            if (cfg_.dense_fp8_selective) {
                fill(qkv_r, qsa_qkv1_addrs_[slot], {
                    w_.bind("ahc.down_inj", L(layer, "ahc.down_inj")),
                    w_.bind("ahc.up", L(layer, "ahc.up")),
                    w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")),
                    w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")),
                });
            } else if (cfg_.dense_fp8) {
                fill(qkv_r, qsa_qkv1_addrs_[slot], {
                    w_.bind("ahc.down_inj.w", L(layer, "ahc.down_inj.w")),
                    w_.bind("ahc.down_inj.s", L(layer, "ahc.down_inj.s")),
                    w_.bind("ahc.up.w", L(layer, "ahc.up.w")),
                    w_.bind("ahc.up.s", L(layer, "ahc.up.s")),
                    w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")),
                    w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")),
                });
            } else {
                fill(qkv_r, qsa_qkv1_addrs_[slot], {
                    w_.bind("ahc.down", L(layer, "ahc.down")),
                    w_.bind("ahc.up", L(layer, "ahc.up")),
                    w_.bind("ahc.inj", L(layer, "ahc.inj")),
                    w_.bind("attn.qkv", L(layer, "attn.qkv")),
                    w_.bind("idx.qk", L(layer, "idx.qk")),
                });
            }
            fill(qpm_r, qsa_post1_addrs_[slot], {
                {"attn_out", &qsa_attn_out_, 0},
                {"gate", &qsa_gate_, 0},
                {"inj_w", &qsa_inj_w_, 0},
                w_.bind("mhc.norm", L(layer, "mhc.norm")),
                w_.bind("moe.gate", L(layer, "moe.gate")),
                w_.bind("moe.sh_gate", L(layer, "moe.sh_gate")),
                w_.bind_slice("moe.gu.w0", L(layer, "moe.gu.w"), 0),
                w_.bind_slice("moe.gu.w1", L(layer, "moe.gu.w"), half_gu_bytes),
                w_.bind("moe.gu.s", L(layer, "moe.gu.s")),
                w_.bind("moe.dn.w", L(layer, "moe.dn.w")),
                w_.bind("moe.dn.s", L(layer, "moe.dn.s")),
            });
            if (cfg_.dense_fp8_selective) {
                fill(qpm_r, qsa_post1_addrs_[slot], {
                    w_.bind("attn.o.w", L(layer, "attn.o.w")),
                    w_.bind("attn.o.s", L(layer, "attn.o.s")),
                    w_.bind("mhc.down_inj", L(layer, "mhc.down_inj")),
                    w_.bind("mhc.up", L(layer, "mhc.up")),
                    w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")),
                    w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")),
                });
            } else if (cfg_.dense_fp8) {
                fill(qpm_r, qsa_post1_addrs_[slot], {
                    w_.bind("attn.o.w", L(layer, "attn.o.w")),
                    w_.bind("attn.o.s", L(layer, "attn.o.s")),
                    w_.bind("mhc.down_inj.w", L(layer, "mhc.down_inj.w")),
                    w_.bind("mhc.down_inj.s", L(layer, "mhc.down_inj.s")),
                    w_.bind("mhc.up.w", L(layer, "mhc.up.w")),
                    w_.bind("mhc.up.s", L(layer, "mhc.up.s")),
                    w_.bind("moe.sh_gu.w", L(layer, "moe.sh_gu.w")),
                    w_.bind("moe.sh_gu.s", L(layer, "moe.sh_gu.s")),
                    w_.bind("moe.sh_dn.w", L(layer, "moe.sh_dn.w")),
                    w_.bind("moe.sh_dn.s", L(layer, "moe.sh_dn.s")),
                });
            } else {
                fill(qpm_r, qsa_post1_addrs_[slot], {
                    w_.bind("attn.o", L(layer, "attn.o")),
                    w_.bind("mhc.down", L(layer, "mhc.down")),
                    w_.bind("mhc.up", L(layer, "mhc.up")),
                    w_.bind("mhc.inj", L(layer, "mhc.inj")),
                    w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")),
                    w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")),
                });
            }
        }
    }
    fast_decode_ready_ = true;
}

Recipe& FlashNextStage::get_embed_r(int cidx) {
    auto& slot = embed_r_[cidx];
    if (slot) return *slot;
    const uint64_t S = chunk_len(cidx);
    GraphBuilder g(dev_);
    Ops o(g);
    const auto ids = g.input("ids", DType::I32, {S});
    const auto tbl = g.input("embed_tokens", DType::BF16, {cfg_.vocab, cfg_.hidden});
    const auto emb = o.gather_rows(tbl, ids, "emb");
    std::vector<TensorId> reps(cfg_.hc_count, emb);
    emit_out(g, "hyper_out", o.concat(reps, 1, "hrep"));
    slot = g.compile("fn2_embed_" + std::to_string(S));
    return *slot;
}

Recipe& FlashNextStage::get_ple_gpu_r(int cidx) {
    auto& slot = ple_gpu_r_[cidx];
    if (slot) return *slot;
    const uint64_t S = chunk_len(cidx);
    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t SL = cfg_.ple_conv_state_len();

    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {S, HCH});
    const auto ple_emb = g.input("ple_emb", DType::BF16, {S, H});
    const auto conv_in = g.input("conv_in", DType::BF16, {SL, HCH});
    const auto key_w = g.input("key_proj", DType::BF16, {HCH, H});
    const auto val_w = g.input("value_proj", DType::BF16, {H, H});
    const auto nk_w = g.input("norm_key", DType::BF16, {HCH});
    const auto nq_w = g.input("norm_query", DType::BF16, {HCH});
    const auto nc_w = g.input("norm_conv", DType::BF16, {HCH});
    const auto cw = g.input("conv1d", DType::BF16, {4, HCH});

    const auto key = o.reshape(o.group_rms_norm(o.linear_bf16(ple_emb, key_w, "kp"), nk_w, H, cfg_.eps, true, "nk"),
                               {S, C, H}, "k3");
    const auto val = o.reshape(o.linear_bf16(ple_emb, val_w, "vp"), {S, 1, H}, "v3");
    const auto qry = o.reshape(o.group_rms_norm(hyper_in, nq_w, H, cfg_.eps, true, "nq"), {S, C, H}, "q3");

    const auto dot = o.reduce("sum", o.mul(o.cast(key, DType::F32, "kf"), o.cast(qry, DType::F32, "qf"), "kq"), 2, "dot");
    const auto g_raw = o.mul(dot, o.constant(1.0f / std::sqrt(float(H)), {1}, "invs", DType::F32), "gr");
    const auto g_abs = o.unary("abs", g_raw, "ga");
    const auto g_mag = o.unary("sqrt", o.maximum(g_abs, o.constant(1e-6f, {1}, "eps6", DType::F32), "gc"), "gm");
    const auto g_sgn = o.div(g_raw, o.maximum(g_abs, o.constant(1e-30f, {1}, "eps30", DType::F32), "gden"), "gsgn");
    const auto gate = o.cast(o.sigmoid(o.mul(g_mag, g_sgn, "gmul"), "gsig"), DType::BF16, "gb");

    const auto gv = o.reshape(o.mul(gate, val, "gv3"), {S, HCH}, "gv");
    const auto gv_norm = o.group_rms_norm(gv, nc_w, H, cfg_.eps, true, "gvn");

    const auto pad = o.concat({conv_in, gv_norm}, 0, "pad");
    if (S == kMidChunk64) {
        emit_out(g, "conv_pad", pad);
    } else {
        emit_out(g, "conv_out", o.slice(pad, 0, S, S + SL, "cst"));
    }
    const auto wt = o.split(cw, 0, {1, 1, 1, 1}, "cw");
    TensorId acc = o.mul(o.slice(pad, 0, 0, S, "t0"), wt[0], "m0");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 3, S + 3, "t1"), wt[1], "m1"), "a1");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 6, S + 6, "t2"), wt[2], "m2"), "a2");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 9, S + 9, "t3"), wt[3], "m3"), "a3");
    const auto ple_out = o.add(gv, o.silu(acc, "csilu"), "pout");
    emit_out(g, "hyper_out", o.add(hyper_in, ple_out, "hout"));

    slot = g.compile((S == kMidChunk64 ? "fn5_ple_" : "fn2_ple_") + std::to_string(S));
    return *slot;
}

Recipe& FlashNextStage::get_gdn_decode_full_r() {
    if (gdn_decode_full_r_) return *gdn_decode_full_r_;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t CD = cfg_.conv_dim();
    const uint64_t VD = HV * DV;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {1, HCH});
    const auto conv_in = g.input("conv_in", DType::BF16, {3, CD});
    const auto ssm_in = g.input("ssm_in", DType::F32, {1, HV, DV, DK});
    const auto zero_i = g.input("zero_i32", DType::I32, {1});

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto conv_w = g.input("gdn.conv", DType::BF16, {4, CD});
    const auto a_log = g.input("gdn.a_log", DType::F32, {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32, {HV});
    const auto gdn_nw = g.input("gdn.norm", DType::BF16, {DV});
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});
    const auto w_gu0 = g.input("moe.gu.w0", DType::F8, {E0, 2 * I, H});
    const auto w_gu1 = g.input("moe.gu.w1", DType::F8, {E1, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {cfg_.num_experts, H});

    HcPreOut ahc;
    TensorId qkv_raw, z, b_f32, a_f32;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, 1, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8(o, cfg_, 1, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const auto qkvzba_w = g.input("gdn.qkvzba.w", DType::F8, {CD + VD + 2 * HV, H});
        const auto qkvzba_s = g.input("gdn.qkvzba.s", DType::F32, {CD + VD + 2 * HV});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvzba = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvzba_w, qkvzba_s, "qkvzba");
        const auto sp = o.split(qkvzba, 1, {CD, VD, HV, HV}, "qkvzba_sp");
        qkv_raw = sp[0]; z = sp[1];
        b_f32 = o.cast(sp[2], DType::F32, "bf");
        a_f32 = o.cast(sp[3], DType::F32, "af");
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto qkvz_w = g.input("gdn.qkvz", DType::BF16, {CD + VD, H});
        const auto ba_w = g.input("gdn.ba", DType::BF16, {2 * HV, H});
        ahc = build_gated_residual_pre(o, cfg_, 1, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkvz = o.linear_bf16(ahc.mixed, qkvz_w, "qkvz");
        const auto qkv_sp = o.split(qkvz, 1, {CD, VD}, "qkvz_sp");
        qkv_raw = qkv_sp[0]; z = qkv_sp[1];
        const auto ba = o.linear_bf16(ahc.mixed, ba_w, "ba");
        const auto ba_sp = o.split(ba, 1, {HV, HV}, "ba_sp");
        b_f32 = o.cast(ba_sp[0], DType::F32, "bf");
        a_f32 = o.cast(ba_sp[1], DType::F32, "af");
    }

    const auto qkv_act1 = o.temp("qkv_act1", DType::BF16, {CD});
    const auto conv_out = g.input("conv_out", DType::BF16, {3, CD});
    g.op("fn_gdn_conv1d_silu_1_bf16_gaudi2",
         {conv_in, o.reshape(qkv_raw, {CD}, "qkv1"), conv_w}, {qkv_act1, conv_out});
    const auto qkv_act = o.reshape(qkv_act1, {1, CD}, "qkv_act");

    auto beta_f32 = o.sigmoid(b_f32, "beta");
    const auto neg_a = o.mul(o.constant(-1.0f, {1}, "m1", DType::F32), o.unary("exp", a_log, "ea"), "na");
    auto g_log = o.mul(neg_a, o.unary("softplus", o.add(a_f32, dt_bias, "adt"), "sp"), "glog");
    const auto decay = o.unary("exp", g_log, "dec");
    const auto beta_b = o.cast(beta_f32, DType::BF16, "betab");
    const auto core_b = o.temp("core_b", DType::BF16, {1, HV, DV});
    g.op("flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
         {ssm_in, qkv_act, decay, beta_b, zero_i}, {core_b});

    TensorId gdn_out;
    if (cfg_.dense_fp8) {
        const auto gdn_ow = g.input("gdn.out.w", DType::F8, {H, VD});
        const auto gdn_os = g.input("gdn.out.s", DType::F32, {H});
        const auto gated2 = o.temp("gated2", DType::BF16, {HV, DV});
        g.op("fn_gdn_norm_gate_bf16_gaudi2",
             {o.reshape(core_b, {HV, DV}, "core2"), gdn_nw, o.reshape(z, {HV, DV}, "z2")}, {gated2});
        auto [gd_f8, gd_s] = quantize_row_fast(g, o, o.reshape(gated2, {1, VD}, "gated"), "gdq");
        gdn_out = fp8_gemm_fast(g, o, gd_f8, gd_s, gdn_ow, gdn_os, "gout");
    } else {
        const auto gdn_ow = g.input("gdn.out", DType::BF16, {H, VD});
        const auto gated2 = o.temp("gated2", DType::BF16, {HV, DV});
        g.op("fn_gdn_norm_gate_bf16_gaudi2",
             {o.reshape(core_b, {HV, DV}, "core2"), gdn_nw, o.reshape(z, {HV, DV}, "z2")}, {gated2});
        gdn_out = o.linear_bf16(o.reshape(gated2, {1, VD}, "gated"), gdn_ow, "gout");
    }

    const auto hyper_mid = build_gated_residual_inject(o, cfg_, 1, hyper_in, gdn_out, ahc.inj_w, "ainj");
    HcPreOut mhc;
    RouterSharedOut rs;
    if (cfg_.dense_fp8_selective) {
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre_bf16_fused(o, cfg_, 1, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        mhc = build_gated_residual_pre_fp8(o, cfg_, 1, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        rs = build_router_and_shared_nodes_fp8(o, cfg_, 1, mhc.mixed, gate_w,
                                               sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre(o, cfg_, 1, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }
    const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                              w_gu0, w_gu1, s_gu, w_dn, s_dn, "tpcmoe");
    emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, 1, hyper_mid, moe_out, mhc.inj_w, "minj"));

    gdn_decode_full_r_ = g.compile(cfg_.dense_fp8_selective ? "fn8s_gdn_decode_full" : (cfg_.dense_fp8 ? "fn8c_gdn_decode_full" : "fn7_gdn_decode_full"));
    return *gdn_decode_full_r_;
}

Recipe& FlashNextStage::get_gdn_pre_r(int s_idx) {
    auto& slot = gdn_pre_r_[s_idx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint32_t nc = uint32_t(S / 64);
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t HK = cfg_.lin_k_heads, HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t CD = cfg_.conv_dim();
    const uint64_t VD = HV * DV;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {S, HCH});
    const auto conv_in = g.input("conv_in", DType::BF16, {3, CD});
    const auto ssm_in = g.input("ssm_in", DType::F32, {HV, DV, DK});
    const auto valid_mask = (S == kMidChunk64) ? g.input("valid_mask", DType::F32, {S, 1}) : kNoTensor;

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto conv_w = g.input("gdn.conv", DType::BF16, {4, CD});
    const auto a_log = g.input("gdn.a_log", DType::F32, {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32, {HV});
    const auto gdn_nw = g.input("gdn.norm", DType::BF16, {DV});
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});

    HcPreOut ahc;
    TensorId qkv_raw, z, b_f32, a_f32;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, S, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8(o, cfg_, S, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const auto qkvzba_w = g.input("gdn.qkvzba.w", DType::F8, {CD + VD + 2 * HV, H});
        const auto qkvzba_s = g.input("gdn.qkvzba.s", DType::F32, {CD + VD + 2 * HV});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvzba = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvzba_w, qkvzba_s, "qkvzba");
        const auto sp = o.split(qkvzba, 1, {CD, VD, HV, HV}, "qkvzba_sp");
        qkv_raw = sp[0]; z = sp[1];
        b_f32 = o.cast(sp[2], DType::F32, "bf");
        a_f32 = o.cast(sp[3], DType::F32, "af");
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto qkvz_w = g.input("gdn.qkvz", DType::BF16, {CD + VD, H});
        const auto ba_w = g.input("gdn.ba", DType::BF16, {2 * HV, H});
        ahc = build_gated_residual_pre(o, cfg_, S, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkvz = o.linear_bf16(ahc.mixed, qkvz_w, "qkvz");
        const auto qkv_sp = o.split(qkvz, 1, {CD, VD}, "qkvz_sp");
        qkv_raw = qkv_sp[0]; z = qkv_sp[1];
        const auto ba = o.linear_bf16(ahc.mixed, ba_w, "ba");
        const auto ba_sp = o.split(ba, 1, {HV, HV}, "ba_sp");
        b_f32 = o.cast(ba_sp[0], DType::F32, "bf");
        a_f32 = o.cast(ba_sp[1], DType::F32, "af");
    }

    const auto pad = o.concat({conv_in, qkv_raw}, 0, "cpad");
    if (S == kMidChunk64) emit_out(g, "conv_pad", pad);
    else emit_out(g, "conv_out", o.slice(pad, 0, S, S + 3, "cst"));

    // Fused 24-TPC conv1d + SiLU + L2-norm + chunk-head layout
    const auto qc = o.temp("qc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
    const auto kc = o.temp("kc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
    const auto vc = o.temp("vc", DType::BF16, {uint64_t(nc) * HV, 64, DV});
    g.op("flashinfer_gaudi_gdn_prefill_conv_prep_bf16_gaudi2", {pad, conv_w}, {qc, kc, vc});

    auto beta_f32 = o.sigmoid(b_f32, "beta");
    const auto neg_a = o.mul(o.constant(-1.0f, {1}, "m1", DType::F32), o.unary("exp", a_log, "ea"), "na");
    auto g_log = o.mul(neg_a, o.unary("softplus", o.add(a_f32, dt_bias, "adt"), "sp"), "glog");
    if (valid_mask != kNoTensor) {
        beta_f32 = o.mul(beta_f32, valid_mask, "bmask");
        g_log = o.mul(g_log, valid_mask, "gmask");
    }

    auto cst_fn = [&](const std::string& nm, Shape sh) { return g.input("c_" + nm, DType::F32, std::move(sh)); };
    auto [out_c, ssm_out] = gdn_chunks_fast(o, "wy", nc, {HK, HV, DK, DV}, cst_fn, ssm_in, qc, kc, vc, g_log, beta_f32);
    emit_out(g, "ssm_out", ssm_out);

    const auto core_t = o.transpose(o.reshape(out_c, {nc, HV, 64, DV}, "oc4"), {0, 2, 1, 3}, "oct");
    TensorId gdn_out;
    if (cfg_.dense_fp8) {
        const auto gdn_ow = g.input("gdn.out.w", DType::F8, {H, VD});
        const auto gdn_os = g.input("gdn.out.s", DType::F32, {H});
        const auto core_b = o.reshape(core_t, {S * HV, DV}, "coreb");
        const auto gated2 = o.temp("gated2", DType::BF16, {S * HV, DV});
        g.op("fn_gdn_norm_gate_bf16_gaudi2", {core_b, gdn_nw, o.reshape(z, {S * HV, DV}, "z2")}, {gated2});
        auto [gated_f8, gated_s] = quantize_row_fast(g, o, o.reshape(gated2, {S, VD}, "gated"), "gdq");
        gdn_out = fp8_gemm_fast(g, o, gated_f8, gated_s, gdn_ow, gdn_os, "gout");
    } else {
        const auto gdn_ow = g.input("gdn.out", DType::BF16, {H, VD});
        const auto core_b = o.reshape(core_t, {S * HV, DV}, "coreb");
        const auto gated2 = o.temp("gated2", DType::BF16, {S * HV, DV});
        g.op("fn_gdn_norm_gate_bf16_gaudi2", {core_b, gdn_nw, o.reshape(z, {S * HV, DV}, "z2")}, {gated2});
        gdn_out = o.linear_bf16(o.reshape(gated2, {S, VD}, "gated"), gdn_ow, "gout");
    }

    const auto hyper_mid = build_gated_residual_inject(o, cfg_, S, hyper_in, gdn_out, ahc.inj_w, "ainj");
    emit_out(g, "hyper_mid", hyper_mid);
    if (cfg_.dense_fp8_selective) {
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        const auto mhc = build_gated_residual_pre_bf16_fused(o, cfg_, S, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit(g, o, cfg_, S, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        const auto mhc = build_gated_residual_pre_fp8(o, cfg_, S, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit_fp8(g, o, cfg_, S, mhc.mixed, gate_w,
                                         sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        const auto mhc = build_gated_residual_pre(o, cfg_, S, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit(g, o, cfg_, S, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }

    // Normal TPC fuser ON: gdn_chunks_fast uses deterministic custom 24-TPC kernels + FP8/BF16 MME
    slot = g.compile((cfg_.dense_fp8_selective ? "fn8s_gdn_pre_" : (cfg_.dense_fp8 ? "fn8b_gdn_pre_" : "fn7_gdn_pre_")) + std::to_string(S));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_qkv_r(int cidx) {
    auto& slot = qsa_qkv_r_[cidx];
    if (slot) return *slot;
    const uint64_t S = chunk_len(cidx);
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim, RD = cfg_.rotary_dim;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {S, HCH});
    const auto cos_t = g.input("cos", DType::F32, {S, RD / 2});
    const auto sin_t = g.input("sin", DType::F32, {S, RD / 2});

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto qn_w = g.input("attn.qn", DType::BF16, {HD});
    const auto kn_w = g.input("attn.kn", DType::BF16, {HD});
    const auto iqn_w = g.input("idx.qn", DType::BF16, {IHD});

    HcPreOut ahc;
    TensorId qg_raw, k_raw, v_raw, iq_raw, ik_raw;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, S, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8(o, cfg_, S, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const uint64_t qkvi_rows = NH * HD * 2 + 2 * NKV * HD + (INH + 1) * IHD;
        const auto qkvi_w = g.input("attn.qkv_idx.w", DType::F8, {qkvi_rows, H});
        const auto qkvi_s = g.input("attn.qkv_idx.s", DType::F32, {qkvi_rows});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvi = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvi_w, qkvi_s, "qkvi");
        const auto sp = o.split(qkvi, 1, {NH * HD * 2, NKV * HD, NKV * HD, INH * IHD, IHD}, "qkvi_sp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2]; iq_raw = sp[3]; ik_raw = sp[4];
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto qkv_w = g.input("attn.qkv", DType::BF16, {NH * HD * 2 + 2 * NKV * HD, H});
        const auto iqk_w = g.input("idx.qk", DType::BF16, {(INH + 1) * IHD, H});
        ahc = build_gated_residual_pre(o, cfg_, S, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkv = o.linear_bf16(ahc.mixed, qkv_w, "qkv");
        const auto sp = o.split(qkv, 1, {NH * HD * 2, NKV * HD, NKV * HD}, "qkv_sp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2];
        const auto iqk = o.linear_bf16(ahc.mixed, iqk_w, "iqk");
        const auto isp = o.split(iqk, 1, {INH * IHD, IHD}, "isp");
        iq_raw = isp[0]; ik_raw = isp[1];
    }
    emit_out(g, "inj_w", ahc.inj_w);

    const auto qg = o.split(o.reshape(qg_raw, {S, NH, HD * 2}, "qg3"), 2, {HD, HD}, "qg_sp");
    const auto q_n = o.rms_norm(qg[0], qn_w, cfg_.eps, true, "qn");
    const auto k_n = o.rms_norm(o.reshape(k_raw, {S, NKV, HD}, "k3"), kn_w, cfg_.eps, true, "kn");
    const auto v_3 = o.reshape(v_raw, {S, NKV, HD}, "v3");

    const auto q_rot = build_partial_rope(o, S, NH, HD, RD, q_n, cos_t, sin_t, "rq");
    const auto k_rot = build_partial_rope(o, S, NKV, HD, RD, k_n, cos_t, sin_t, "rk");

    // Emit q_out in [S, NH, HD] layout so sparse mini-batches slice contiguously with ZERO copy!
    emit_out(g, "q_out", q_rot);
    emit_out(g, "k_out", k_rot);
    emit_out(g, "v_out", v_3);
    emit_out(g, "gate_out", o.reshape(qg[1], {S, NH * HD}, "gf"));

    const auto iq_n = o.rms_norm(o.reshape(iq_raw, {S, INH, IHD}, "iq3"), iqn_w, cfg_.eps, true, "iqn");
    const auto iq_rot = build_partial_rope(o, S, INH, IHD, RD, iq_n, cos_t, sin_t, "riq");
    emit_out(g, "iq_out", iq_rot);
    emit_out(g, "ik_out", ik_raw);

    slot = g.compile((cfg_.dense_fp8_selective ? "fn8s_qsa_qkv_" : (cfg_.dense_fp8 ? "fn8c_qsa_qkv_" : "fn7_qsa_qkv_")) + std::to_string(S));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_pool_blocks_r(int cidx) {
    auto& slot = qsa_pool_blocks_r_[cidx];
    if (slot) return *slot;
    const uint64_t S_pool = (cidx == 0) ? 4ULL : uint64_t(chunk_len(cidx));
    const uint64_t IHD = cfg_.idx_head_dim;
    const uint64_t R2 = cfg_.rotary_dim / 2;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto ik_in = g.input("ik_in", DType::BF16, {S_pool, IHD});
    const auto k_ln_w = g.input("k_ln_w", DType::F32, {IHD});
    const auto cos_tab = g.input("cos_tab", DType::F32, {rope_rows_, R2});
    const auto sin_tab = g.input("sin_tab", DType::F32, {rope_rows_, R2});
    const auto base_pos = g.input("base_pos", DType::I32, {1});
    const auto blk_out = g.input("blk_out", DType::BF16, {S_pool / 4, IHD});

    const auto raw_k = o.cast(ik_in, DType::F32, "rk");
    g.op("fn_qsa_pool_blocks_bf16_gaudi2", {raw_k, k_ln_w, cos_tab, sin_tab, base_pos}, {blk_out});

    slot = g.compile("fn3_qsa_pool_" + std::to_string(S_pool) + "_r" + std::to_string(rope_rows_));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_attn_1_r(int bidx) {
    auto& slot = qsa_attn_1_r_[bidx];
    if (slot) return *slot;
    const uint64_t KV = kv_bucket_size(bidx);
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim;
    const uint64_t G = NH / NKV;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto q = g.input("q", DType::BF16, {1, NH, HD});
    const auto k = g.input("k", DType::BF16, {KV, NKV, HD});
    const auto v = g.input("v", DType::BF16, {KV, NKV, HD});
    const auto mask = g.input("mask", DType::F32, {1, KV});

    const auto q2 = o.reshape(q, {NKV, G, HD}, "q2");
    const auto k2 = o.transpose(k, {1, 0, 2}, "k2");
    const auto v2 = o.transpose(v, {1, 0, 2}, "v2");
    const auto scores = o.mul(o.batch_gemm(q2, k2, "qk", false, true, DType::F32),
                              o.constant(1.0f / std::sqrt(float(HD)), {1}, "sc", DType::F32), "qks");
    const auto sc4 = o.add(o.reshape(scores, {NKV, 1, G, KV}, "sc4"),
                           o.reshape(mask, {1, 1, 1, KV}, "m4"), "scm");
    const auto probs = o.reshape(o.cast(o.softmax(sc4, "sm"), DType::BF16, "smb"), {NKV, G, KV}, "pr");
    const auto av = o.batch_gemm(probs, v2, "av", false, false, DType::BF16);
    emit_out(g, "attn_out", o.reshape(av, {1, NH * HD}, "out"));

    slot = g.compile("fn3_qsa_attn1_" + std::to_string(KV));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_dense_sdpa_r(int s_idx, int dbidx) {
    auto& slot = qsa_dense_sdpa_r_[s_idx][dbidx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint64_t KV = dense_prefill_kv_size(dbidx);
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto q = g.input("q", DType::BF16, {S, NH, HD});
    const auto k = g.input("k", DType::BF16, {KV, NKV, HD});
    const auto v = g.input("v", DType::BF16, {KV, NKV, HD});
    const auto mask = g.input("mask", DType::BF16, {S, KV});

    const auto out = build_sdpa_gqa(g, o, q, k, v, mask, S, KV, NH, NKV, HD, "dsdpa");
    emit_out(g, "attn_out", out);

    slot = g.compile("fn3_qsa_dsdpa_" + std::to_string(S) + "_" + std::to_string(KV));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_dec_sparse_r(int blk_bidx) {
    auto& slot = qsa_dec_sparse_r_[blk_bidx];
    if (slot) return *slot;
    const uint64_t B = qsa_blk_bucket_size(blk_bidx);
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto q = g.input("q", DType::BF16, {1, NH, HD});
    const uint64_t rows = dynamic_ ? 4 * B : kv_rows_;
    const auto kc = g.input("k_cache", DType::BF16, {rows, NKV, HD});
    const auto vc = g.input("v_cache", DType::BF16, {rows, NKV, HD});
    const auto iq = g.input("iq", DType::BF16, {1, INH, IHD});
    const auto blk_k = g.input("blk_k", DType::BF16, {B, IHD});
    const auto start_pos = g.input("start_pos", DType::I32, {1});

    auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq, blk_k, start_pos, 1, B, INH, IHD, top_k_blk, "didx");
    const auto k_sel = o.temp("ksel", DType::BF16, {NKV, 2052, HD});
    const auto v_sel = o.temp("vsel", DType::BF16, {NKV, 2052, HD});
    const auto mask_sel = o.temp("msel", DType::F32, {1, 2052});
    g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, start_pos}, {k_sel, v_sel, mask_sel});

    const auto out = build_sparse_attn_from_gathered(o, q, k_sel, v_sel, mask_sel, 1, 2052, NH, NKV, HD, "dsa");
    emit_out(g, "attn_out", out);

    slot = g.compile("fn3_qsa_dec_sp_b" + std::to_string(B) + "_c" + std::to_string(rows));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_sparse_sdpa_r(int s_idx, int blk_bidx) {
    auto& slot = qsa_sparse_sdpa_r_[s_idx][blk_bidx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint64_t B = qsa_blk_bucket_size(blk_bidx);
    const uint64_t KV = B * 4ULL;
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto q = g.input("q", DType::BF16, {S, NH, HD});
    const auto kc = g.input("k_cache", DType::BF16, {KV, NKV, HD});
    const auto vc = g.input("v_cache", DType::BF16, {KV, NKV, HD});
    const auto iq = g.input("iq", DType::BF16, {S, INH, IHD});
    const auto blk_k = g.input("blk_k", DType::BF16, {B, IHD});
    const auto start_pos = g.input("start_pos", DType::I32, {1});

    (void)top_k_blk;
    const auto iq2 = o.reshape(iq, {S * INH, IHD}, "sidx_iq2");
    const auto sc2 = o.temp("sidx_sc2", DType::F32, {S * INH, B});
    g.gemm(iq2, blk_k, sc2, false, true);
    const auto sc3 = o.reshape(sc2, {S, INH, B}, "sidx_sc3");
    const auto scratch = o.temp("sidx_scr", DType::F32, {S, B});
    const auto kept = o.temp("sidx_kept", DType::F32, {S, B});
    g.op("fn_qsa_select_kept_f32_gaudi2", {sc3, start_pos}, {scratch, kept});

    const auto k3 = o.reshape(kept, {S, B, 1}, "sidx_k3");
    const auto kw = o.temp("sidx_kw", DType::F32, {S, B, 4});
    g.op("broadcast", {k3}, {kw});
    const auto kw2 = o.reshape(kw, {S, KV}, "sidx_kw2");
    const auto mask_bf16 = o.temp("smask", DType::BF16, {S, KV});
    g.op("fn_qsa_expand_mask_bf16_gaudi2", {kw2, start_pos}, {mask_bf16});

    const auto out = build_sdpa_gqa(g, o, q, kc, vc, mask_bf16, S, KV, NH, NKV, HD, "ssdpa");
    emit_out(g, "attn_out", out);

    slot = g.compile("fn4_qsa_ssdpa_" + std::to_string(S) + "_b" + std::to_string(B));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_idx_topk_r(int s_idx, int blk_bidx) {
    auto& slot = qsa_idx_topk_r_[s_idx][blk_bidx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint64_t B = qsa_blk_bucket_size(blk_bidx);
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto iq = g.input("iq", DType::BF16, {S, INH, IHD});
    const auto blk_k = g.input("blk_k", DType::BF16, {B, IHD});
    const auto start_pos = g.input("start_pos", DType::I32, {1});

    auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq, blk_k, start_pos, S, B, INH, IHD, top_k_blk, "lidx");
    emit_out(g, "top_ids", top_ids);
    emit_out(g, "top_vals", top_vals);

    slot = g.compile("fn3_qsa_topk_" + std::to_string(S) + "_b" + std::to_string(B));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_gather_sparse_attn_r16(int blk_bidx) {
    auto& recipe = qsa_gather_sparse_attn_r16_[dynamic_ ? blk_bidx : 0];
    if (recipe) return *recipe;
    const uint64_t R = kSparseBatchR;
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto q = g.input("q", DType::BF16, {R, NH, HD});
    const uint64_t rows = dynamic_ ? 4 * qsa_blk_bucket_size(blk_bidx) : kv_rows_;
    const auto kc = g.input("k_cache", DType::BF16, {rows, NKV, HD});
    const auto vc = g.input("v_cache", DType::BF16, {rows, NKV, HD});
    const auto top_ids = g.input("top_ids", DType::I32, {R, top_k_blk});
    const auto top_vals = g.input("top_vals", DType::F32, {R, top_k_blk});
    const auto start_pos = g.input("start_pos", DType::I32, {1});

    const auto k_sel = o.temp("ksel", DType::BF16, {R * NKV, 2052, HD});
    const auto v_sel = o.temp("vsel", DType::BF16, {R * NKV, 2052, HD});
    const auto mask_sel = o.temp("msel", DType::F32, {R, 2052});
    g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, start_pos}, {k_sel, v_sel, mask_sel});

    const auto out = build_sparse_attn_from_gathered(o, q, k_sel, v_sel, mask_sel, R, 2052, NH, NKV, HD, "gsa");
    emit_out(g, "attn_out", out);

    recipe = g.compile("fn3_qsa_gsattn_r16_c" + std::to_string(rows));
    return *recipe;
}

Recipe& FlashNextStage::get_qsa_post_moe_1_r() {
    if (qsa_post_moe_1_r_) return *qsa_post_moe_1_r_;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t QD = cfg_.heads * cfg_.head_dim;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {1, HCH});
    const auto attn_out = g.input("attn_out", DType::BF16, {1, QD});
    const auto gate = g.input("gate", DType::BF16, {1, QD});
    const auto inj_w = g.input("inj_w", DType::BF16, {1, cfg_.hc_count});
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});
    const auto w_gu0 = g.input("moe.gu.w0", DType::F8, {E0, 2 * I, H});
    const auto w_gu1 = g.input("moe.gu.w1", DType::F8, {E1, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {cfg_.num_experts, H});

    const auto gated = o.mul(attn_out, o.sigmoid(gate, "gs"), "ag");
    if (cfg_.dense_fp8_selective) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, 1, hyper_in, proj, inj_w, "ainj");
        const auto mhc = build_gated_residual_pre_bf16_fused(o, cfg_, 1, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        const auto rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
        const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                                  w_gu0, w_gu1, s_gu, w_dn, s_dn, "tpcmoe");
        emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, 1, hyper_mid, moe_out, mhc.inj_w, "minj"));
    } else if (cfg_.dense_fp8) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, 1, hyper_in, proj, inj_w, "ainj");
        const auto mhc = build_gated_residual_pre_fp8(o, cfg_, 1, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        const auto rs = build_router_and_shared_nodes_fp8(o, cfg_, 1, mhc.mixed, gate_w,
                                                          sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
        const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                                  w_gu0, w_gu1, s_gu, w_dn, s_dn, "tpcmoe");
        emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, 1, hyper_mid, moe_out, mhc.inj_w, "minj"));
    } else {
        const auto o_w = g.input("attn.o", DType::BF16, {H, QD});
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        const auto proj = o.linear_bf16(gated, o_w, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, 1, hyper_in, proj, inj_w, "ainj");
        const auto mhc = build_gated_residual_pre(o, cfg_, 1, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        const auto rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
        const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                                  w_gu0, w_gu1, s_gu, w_dn, s_dn, "tpcmoe");
        emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, 1, hyper_mid, moe_out, mhc.inj_w, "minj"));
    }

    qsa_post_moe_1_r_ = g.compile(cfg_.dense_fp8_selective ? "fn8s_qsa_post_moe_1" : (cfg_.dense_fp8 ? "fn8c_qsa_post_moe_1" : "fn7_qsa_post_moe_1"));
    return *qsa_post_moe_1_r_;
}

Recipe& FlashNextStage::get_qsa_decode_full_r(int mode_idx) {
    auto& slot = qsa_dec_full_r_[mode_idx];
    if (slot) return *slot;

    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim, RD = cfg_.rotary_dim;
    const uint64_t G = NH / NKV;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;
    const uint64_t QD = NH * HD;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;
    const uint64_t qkvi_rows = NH * HD * 2 + 2 * NKV * HD + (INH + 1) * IHD;

    const bool is_sparse = (mode_idx >= 3);
    const uint64_t KV_dense = !is_sparse ? kv_bucket_size(mode_idx) : 0;
    const uint64_t B_sparse = is_sparse ? qsa_blk_bucket_size(mode_idx - 3) : 0;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {1, HCH});
    const auto cos_tab = g.input("cos_tab", DType::F32, {rope_rows_, RD / 2});
    const auto sin_tab = g.input("sin_tab", DType::F32, {rope_rows_, RD / 2});
    const auto cur_pos = g.input("cur_pos", DType::I32, {1});
    const auto cos_row = o.gather_rows(cos_tab, cur_pos, "qdf_cos");
    const auto sin_row = o.gather_rows(sin_tab, cur_pos, "qdf_sin");
    const TensorId qsa_mask = !is_sparse ? g.input("qsa_mask", DType::F32, {1, KV_dense}) : kNoTensor;

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto qn_w = g.input("attn.qn", DType::BF16, {HD});
    const auto kn_w = g.input("attn.kn", DType::BF16, {HD});
    const auto iqn_w = g.input("idx.qn", DType::BF16, {IHD});
    const auto k_ln_w = g.input("k_ln_w", DType::F32, {IHD});
    const uint64_t rows = dynamic_ ? 4 * (is_sparse ? B_sparse : qsa_blk_bucket_size(0)) : kv_rows_;
    const auto kc = g.input("k_cache", DType::BF16, {is_sparse ? rows : KV_dense, NKV, HD});
    const auto vc = g.input("v_cache", DType::BF16, {is_sparse ? rows : KV_dense, NKV, HD});
    const auto ikc = g.input("ik_cache", DType::BF16, {rows, IHD});
    const auto blkc = g.input("blk_k", DType::BF16, {is_sparse ? B_sparse : rows / 4, IHD});

    HcPreOut ahc;
    TensorId qg_raw, k_raw, v_raw, iq_raw, ik_raw;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + C, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, 1, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8_1(o, cfg_, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const auto qkvi_w = g.input("attn.qkv_idx.w", DType::F8, {qkvi_rows, H});
        const auto qkvi_s = g.input("attn.qkv_idx.s", DType::F32, {qkvi_rows});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvi = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvi_w, qkvi_s, "qkvi");
        const auto sp = o.split(qkvi, 1, {NH * HD * 2, NKV * HD, NKV * HD, INH * IHD, IHD}, "qsp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2]; iq_raw = sp[3]; ik_raw = sp[4];
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {C, HCH});
        const auto qkv_w = g.input("attn.qkv", DType::BF16, {NH * HD * 2 + 2 * NKV * HD, H});
        const auto iqk_w = g.input("idx.qk", DType::BF16, {(INH + 1) * IHD, H});
        ahc = build_gated_residual_pre(o, cfg_, 1, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkv = o.linear_bf16(ahc.mixed, qkv_w, "qkv");
        const auto sp = o.split(qkv, 1, {NH * HD * 2, NKV * HD, NKV * HD}, "qsp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2];
        const auto iqk = o.linear_bf16(ahc.mixed, iqk_w, "iqk");
        const auto isp = o.split(iqk, 1, {INH * IHD, IHD}, "isp");
        iq_raw = isp[0]; ik_raw = isp[1];
    }

    const auto qg = o.split(o.reshape(qg_raw, {1, NH, HD * 2}, "qg3"), 2, {HD, HD}, "qgsp");
    const auto q_n = o.rms_norm(qg[0], qn_w, cfg_.eps, true, "qn");
    const auto k_n = o.rms_norm(o.reshape(k_raw, {1, NKV, HD}, "k3"), kn_w, cfg_.eps, true, "kn");
    const auto v_3 = o.reshape(v_raw, {1, NKV, HD}, "v3");
    const auto q_rot = build_partial_rope(o, 1, NH, HD, RD, q_n, cos_row, sin_row, "rq");
    const auto k_rot = build_partial_rope(o, 1, NKV, HD, RD, k_n, cos_row, sin_row, "rk");
    const auto gate = o.reshape(qg[1], {1, QD}, "gf");
    const auto iq_n = o.rms_norm(o.reshape(iq_raw, {1, INH, IHD}, "iq3"), iqn_w, cfg_.eps, true, "iqn");
    const auto iq_rot = build_partial_rope(o, 1, INH, IHD, RD, iq_n, cos_row, sin_row, "riq");

    const auto q_sync = o.temp("qsync", DType::BF16, {1, NH, HD});
    const auto iq_sync = o.temp("iqsync", DType::BF16, {1, INH, IHD});
    g.op("fn_qsa_cache_write_pool_1_bf16_gaudi2",
         {q_rot, iq_rot, k_rot, v_3, ik_raw, k_ln_w, cos_tab, sin_tab, cur_pos, kc, vc, ikc, blkc},
         {q_sync, iq_sync});

    TensorId attn_out = kNoTensor;
    if (!is_sparse) {
        const auto q2 = o.reshape(q_sync, {NKV, G, HD}, "q2");
        const auto k2 = o.transpose(kc, {1, 0, 2}, "k2");
        const auto v2 = o.transpose(vc, {1, 0, 2}, "v2");
        const auto scores = o.mul(o.batch_gemm(q2, k2, "qk", false, true, DType::F32),
                                  o.constant(1.0f / std::sqrt(float(HD)), {1}, "sc", DType::F32), "qks");
        const auto sc4 = o.add(o.reshape(scores, {NKV, 1, G, KV_dense}, "sc4"),
                               o.reshape(qsa_mask, {1, 1, 1, KV_dense}, "m4"), "scm");
        const auto probs = o.reshape(o.cast(o.softmax(sc4, "sm"), DType::BF16, "smb"), {NKV, G, KV_dense}, "pr");
        attn_out = o.reshape(o.batch_gemm(probs, v2, "av", false, false, DType::BF16), {1, QD}, "aout");
    } else {
        auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq_sync, blkc, cur_pos, 1, B_sparse, INH, IHD, top_k_blk, "didx");
        const auto k_sel = o.temp("ksel", DType::BF16, {NKV, 2052, HD});
        const auto v_sel = o.temp("vsel", DType::BF16, {NKV, 2052, HD});
        const auto mask_sel = o.temp("msel", DType::F32, {1, 2052});
        g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, cur_pos}, {k_sel, v_sel, mask_sel});
        attn_out = build_sparse_attn_from_gathered(o, q_sync, k_sel, v_sel, mask_sel, 1, 2052, NH, NKV, HD, "dsa");
    }

    const auto gated = o.mul(attn_out, o.sigmoid(gate, "gs"), "ag");
    TensorId proj;
    if (cfg_.dense_fp8) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
    } else {
        const auto o_w = g.input("attn.o", DType::BF16, {H, QD});
        proj = o.linear_bf16(gated, o_w, "op");
    }

    const auto hyper_mid = build_gated_residual_inject(o, cfg_, 1, hyper_in, proj, ahc.inj_w, "ainj");
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});
    const auto w_gu0 = g.input("moe.gu.w0", DType::F8, {E0, 2 * I, H});
    const auto w_gu1 = g.input("moe.gu.w1", DType::F8, {E1, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {cfg_.num_experts, H});

    HcPreOut mhc;
    RouterSharedOut rs;
    if (cfg_.dense_fp8_selective) {
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + C, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre_bf16_fused(o, cfg_, 1, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        mhc = build_gated_residual_pre_fp8_1(o, cfg_, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        rs = build_router_and_shared_nodes_fp8(o, cfg_, 1, mhc.mixed, gate_w,
                                               sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {C, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre(o, cfg_, 1, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, 1, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }
    const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                              w_gu0, w_gu1, s_gu, w_dn, s_dn, "tpcmoe");
    emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, 1, hyper_mid, moe_out, mhc.inj_w, "minj"));

    const char* pfx = cfg_.dense_fp8_selective ? "fn8s_qsa_dec_full_m" : (cfg_.dense_fp8 ? "fn8c_qsa_dec_full_m" : "fn8b_qsa_dec_full_m");
    slot = g.compile(std::string(pfx) + std::to_string(mode_idx) + "_c" + std::to_string(rows) + "_r" + std::to_string(rope_rows_));
    return *slot;
}

void FlashNextStage::ensure_qsa_dec_full_cache(int mode_idx) {
    auto& qc = qsa_dec_full_cache_[mode_idx];
    if (qc.ready) return;
    auto& r = get_qsa_decode_full_r(mode_idx);
    qc.hyper_in = r.tensor_index("hyper_in");
    qc.hyper_out = r.tensor_index("hyper_out");
    qc.cur_pos = r.tensor_index("cur_pos");
    qc.key = r.tensor_index("k_cache");
    qc.value = r.tensor_index("v_cache");
    qc.index = r.tensor_index("ik_cache");
    qc.compressed = r.tensor_index("blk_k");
    qc.qsa_mask = (mode_idx < 3) ? r.tensor_index("qsa_mask") : size_t(-1);
    qc.addrs.assign(k_cache_.size(), std::vector<uint64_t>(r.tensors().size(), 0));
    const uint64_t half_gu_bytes = uint64_t(cfg_.num_experts / 2) * (2 * cfg_.moe_inter) * cfg_.hidden;

    for (uint32_t layer = cfg_.layer_start; layer < cfg_.layer_end; ++layer) {
        if (!cfg_.is_qsa[layer]) continue;
        const int slot = layer_slot_[layer - cfg_.layer_start];
        auto& dst = qc.addrs[slot];
        auto set_b = [&](const Binding& b) { dst[r.tensor_index(b.name)] = b.buffer->address() + b.offset; };
        set_b({"cos_tab", &cos_tab_, 0});
        set_b({"sin_tab", &sin_tab_, 0});
        set_b({"k_ln_w", &qsa_k_ln_w_dev_[slot], 0});
        set_b(w_.bind("ahc.norm", L(layer, "ahc.norm")));
        set_b(w_.bind("attn.qn", L(layer, "attn.qn")));
        set_b(w_.bind("attn.kn", L(layer, "attn.kn")));
        set_b(w_.bind("idx.qn", L(layer, "idx.qn")));
        set_b(w_.bind("mhc.norm", L(layer, "mhc.norm")));
        set_b(w_.bind("moe.gate", L(layer, "moe.gate")));
        set_b(w_.bind("moe.sh_gate", L(layer, "moe.sh_gate")));
        set_b(w_.bind_slice("moe.gu.w0", L(layer, "moe.gu.w"), 0));
        set_b(w_.bind_slice("moe.gu.w1", L(layer, "moe.gu.w"), half_gu_bytes));
        set_b(w_.bind("moe.gu.s", L(layer, "moe.gu.s")));
        set_b(w_.bind("moe.dn.w", L(layer, "moe.dn.w")));
        set_b(w_.bind("moe.dn.s", L(layer, "moe.dn.s")));
        if (cfg_.dense_fp8_selective) {
            set_b(w_.bind("ahc.down_inj", L(layer, "ahc.down_inj")));
            set_b(w_.bind("ahc.up", L(layer, "ahc.up")));
            set_b(w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")));
            set_b(w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")));
            set_b(w_.bind("attn.o.w", L(layer, "attn.o.w")));
            set_b(w_.bind("attn.o.s", L(layer, "attn.o.s")));
            set_b(w_.bind("mhc.down_inj", L(layer, "mhc.down_inj")));
            set_b(w_.bind("mhc.up", L(layer, "mhc.up")));
            set_b(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
        } else if (cfg_.dense_fp8) {
            set_b(w_.bind("ahc.down_inj.w", L(layer, "ahc.down_inj.w")));
            set_b(w_.bind("ahc.down_inj.s", L(layer, "ahc.down_inj.s")));
            set_b(w_.bind("ahc.up.w", L(layer, "ahc.up.w")));
            set_b(w_.bind("ahc.up.s", L(layer, "ahc.up.s")));
            set_b(w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")));
            set_b(w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")));
            set_b(w_.bind("attn.o.w", L(layer, "attn.o.w")));
            set_b(w_.bind("attn.o.s", L(layer, "attn.o.s")));
            set_b(w_.bind("mhc.down_inj.w", L(layer, "mhc.down_inj.w")));
            set_b(w_.bind("mhc.down_inj.s", L(layer, "mhc.down_inj.s")));
            set_b(w_.bind("mhc.up.w", L(layer, "mhc.up.w")));
            set_b(w_.bind("mhc.up.s", L(layer, "mhc.up.s")));
            set_b(w_.bind("moe.sh_gu.w", L(layer, "moe.sh_gu.w")));
            set_b(w_.bind("moe.sh_gu.s", L(layer, "moe.sh_gu.s")));
            set_b(w_.bind("moe.sh_dn.w", L(layer, "moe.sh_dn.w")));
            set_b(w_.bind("moe.sh_dn.s", L(layer, "moe.sh_dn.s")));
        } else {
            set_b(w_.bind("ahc.down", L(layer, "ahc.down")));
            set_b(w_.bind("ahc.up", L(layer, "ahc.up")));
            set_b(w_.bind("ahc.inj", L(layer, "ahc.inj")));
            set_b(w_.bind("attn.qkv", L(layer, "attn.qkv")));
            set_b(w_.bind("idx.qk", L(layer, "idx.qk")));
            set_b(w_.bind("attn.o", L(layer, "attn.o")));
            set_b(w_.bind("mhc.down", L(layer, "mhc.down")));
            set_b(w_.bind("mhc.up", L(layer, "mhc.up")));
            set_b(w_.bind("mhc.inj", L(layer, "mhc.inj")));
            set_b(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
        }
    }
    qc.ready = true;
}

void FlashNextStage::run_qsa_decode_full(uint32_t layer, uint32_t pos, const DeviceBuffer* rx_in, uint64_t rx_off) {
    const int mode_idx = decode_mega_mode_for(pos);
    ensure_qsa_dec_full_cache(mode_idx);
    auto& qc = qsa_dec_full_cache_[mode_idx];
    const int qslot = layer_slot_[layer - cfg_.layer_start];
    const int next_h = cur_hyper_ ^ 1;
    auto& addrs = qc.addrs[qslot];
    addrs[qc.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
    addrs[qc.hyper_out] = hyper_buf_[next_h].address();
    addrs[qc.cur_pos] = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    addrs[qc.key] = k_cache_[qslot].address();
    addrs[qc.value] = v_cache_[qslot].address();
    addrs[qc.index] = qsa_ik_cache_[qslot].address();
    addrs[qc.compressed] = qsa_blk_k_cache_[qslot].address();
    if (qc.qsa_mask != size_t(-1)) {
        const uint32_t KV = kv_bucket_size(mode_idx);
        const uint32_t stride = (mode_idx == 2) ? kQsaMaskStride2 : KV;
        addrs[qc.qsa_mask] = qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * stride * sizeof(float);
    }
    get_qsa_decode_full_r(mode_idx).enqueue_addrs(stream_, addrs);
    cur_hyper_ = next_h;
}


Recipe& FlashNextStage::get_qsa_post_r(int s_idx) {
    auto& slot = qsa_post_r_[s_idx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t QD = cfg_.heads * cfg_.head_dim;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {S, HCH});
    const auto attn_out = g.input("attn_out", DType::BF16, {S, QD});
    const auto gate = g.input("gate", DType::BF16, {S, QD});
    const auto inj_w = g.input("inj_w", DType::BF16, {S, cfg_.hc_count});
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});

    const auto gated = o.mul(attn_out, o.sigmoid(gate, "gs"), "ag");
    if (cfg_.dense_fp8_selective) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, S, hyper_in, proj, inj_w, "ainj");
        emit_out(g, "hyper_mid", hyper_mid);
        const auto mhc = build_gated_residual_pre_bf16_fused(o, cfg_, S, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit(g, o, cfg_, S, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, S, hyper_in, proj, inj_w, "ainj");
        emit_out(g, "hyper_mid", hyper_mid);
        const auto mhc = build_gated_residual_pre_fp8(o, cfg_, S, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit_fp8(g, o, cfg_, S, mhc.mixed, gate_w,
                                         sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto o_w = g.input("attn.o", DType::BF16, {H, QD});
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        const auto proj = o.linear_bf16(gated, o_w, "op");
        const auto hyper_mid = build_gated_residual_inject(o, cfg_, S, hyper_in, proj, inj_w, "ainj");
        emit_out(g, "hyper_mid", hyper_mid);
        const auto mhc = build_gated_residual_pre(o, cfg_, S, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        emit_out(g, "mlp_in", mhc.mixed);
        emit_out(g, "inj_w_mlp", mhc.inj_w);
        build_router_and_shared_emit(g, o, cfg_, S, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }

    slot = g.compile((cfg_.dense_fp8_selective ? "fn8s_qsa_post_" : (cfg_.dense_fp8 ? "fn8b_qsa_post_" : "fn7_qsa_post_")) + std::to_string(S));
    return *slot;
}

Recipe& FlashNextStage::get_moe_mme_prefill_r(int s_idx) {
    auto& slot = moe_mme_prefill_r_[s_idx];
    if (slot) return *slot;
    const uint64_t S = prefill_len(s_idx);
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t E = cfg_.num_experts;
    const uint64_t K = cfg_.top_k;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t slots = S * K;
    const uint64_t blocks = slots / 64ULL;

    // V6: For S >= 512 (where nearly all 512 experts are active), run 512 primary tiles DIRECTLY
    // against w_gu / w_dn with ZERO weight copy (1x HBM read instead of 3x!), plus overflow tiles!
    const bool use_direct = (S >= 512ULL);

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_mid = g.input("hyper_mid", DType::BF16, {S, HCH});
    const auto mlp_in = g.input("mlp_in", DType::BF16, {S, H});
    const auto inj_w_mlp = g.input("inj_w_mlp", DType::BF16, {S, cfg_.hc_count});
    const auto shared_out = g.input("shared_out", DType::BF16, {S, H});
    const auto topk_idx = g.input("topk_idx", DType::I32, {S, K});
    const auto topk_w = g.input("topk_w", DType::F32, {S, K});
    const auto tile_upper = g.input("tile_upper", DType::F32, {E, E});

    const auto w_gu = g.input("moe.gu.w", DType::F8, {E, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {E, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {E, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {E, H});

    const auto ids_flat = o.reshape(topk_idx, {slots}, "idsf");
    const auto counts = o.temp("counts", DType::F32, {blocks, E});
    g.op("fn_moe_mme_count_gaudi2", {ids_flat}, {counts});

    const auto x_f32 = o.cast(mlp_in, DType::F32, "xf32");
    const auto sh_f32 = o.cast(shared_out, DType::F32, "shf32");

    if (use_direct) {
        // S=512 -> C=16, S=1024 -> C=32, S=2048 -> C=64, S=4096 -> C=128 (O = slots/C = 320 max overflow tiles)
        static constexpr uint64_t kCs[kNumPrefillChunks] = {16, 16, 32, 16, 32, 64, 128};
        const uint64_t C = kCs[s_idx];
        const uint64_t O = slots / C;  // Exact mathematical upper bound (320)
        const uint64_t tiles = E + O;  // 512 direct + 320 overflow = 832

        const auto offsets = o.temp("offsets", DType::F32, {blocks, E});
        const auto totals = o.temp("totals", DType::I32, {E});
        const auto ovf_tiles = o.temp("otiles", DType::F32, {E});
        const FnInt1Param p_c{int32_t(C)};
        g.op("fn_moe_mme_prefix_direct_gaudi2", {counts}, {offsets, totals, ovf_tiles}, &p_c, sizeof(p_c));

        const auto ot_row = o.reshape(ovf_tiles, {1, E}, "otr");
        const auto end_row = o.temp("endr", DType::F32, {1, E});
        g.gemm(ot_row, tile_upper, end_row, false, false);
        const auto ovf_end = o.reshape(end_row, {E}, "oend");
        const auto ovf_start = o.sub(ovf_end, ovf_tiles, "ostart");

        const auto tile_expert = o.temp("texp", DType::I32, {tiles});
        const auto tile_rows = o.temp("trows", DType::I32, {tiles});
        g.op("fn_moe_mme_tilemap_direct_gaudi2", {ovf_end, ovf_start, totals}, {tile_expert, tile_rows}, &p_c, sizeof(p_c));

        const auto place = o.temp("place", DType::I32, {slots});
        const auto slot_ids = o.temp("slot_ids", DType::I32, {slots});
        const auto blank = o.temp("blank", DType::I32, {tiles * C});
        g.op("fn_moe_mme_place_direct_gaudi2", {ids_flat, offsets, ovf_start}, {place, slot_ids, blank}, &p_c, sizeof(p_c));

        const auto bucket = o.temp("bucket", DType::I32, {tiles * C});
        ns_ScatterKernel::Params sp{};
        sp.axis = 0;
        g.op("scatter_fwd_i32", {blank, place, slot_ids}, {bucket}, &sp, sizeof(sp));

        std::vector<TensorId> dns, sdns, ascales;
        dns.reserve(6);
        sdns.reserve(3);
        ascales.reserve(6);
        sdns.push_back(s_dn);  // First 512 tiles' down scales are ALREADY s_dn [512, H]!

        // 1) 4 DIRECT chunks x 128 experts = ALL 512 primary tiles via logical split (ZERO weight copy!)
        const uint64_t d_chunks = 4ULL;
        const uint64_t d_per = E / d_chunks;  // 128
        const auto w_gu_sp = o.split(w_gu, 0, {d_per, d_per, d_per, d_per}, "wgusp");
        const auto s_gu_sp = o.split(s_gu, 0, {d_per, d_per, d_per, d_per}, "sgusp");
        const auto w_dn_sp = o.split(w_dn, 0, {d_per, d_per, d_per, d_per}, "wdnsp");
        for (uint64_t ch = 0; ch < d_chunks; ++ch) {
            const uint64_t first = ch * d_per;
            const std::string cp = "d" + std::to_string(ch) + "_";

            const auto w_gu_s = w_gu_sp[ch];
            const auto s_gu_s = s_gu_sp[ch];
            const auto w_dn_s = w_dn_sp[ch];

            const auto a_gu = o.temp(cp + "agu", DType::F8, {d_per, C, H});
            const auto a_sc = o.temp(cp + "asc", DType::F32, {d_per, C});
            const FnInt2Param p_ga{int32_t(K), int32_t(first)};
            g.op("fn_moe_mme_gather_a_fp8_gaudi2", {x_f32, bucket, tile_rows}, {a_gu, a_sc}, &p_ga, sizeof(p_ga));

            const auto out_gu = o.temp(cp + "ogu", DType::BF16, {d_per, C, 2 * I});
            g.batch_gemm(a_gu, w_gu_s, out_gu, false, true);

            const auto act = o.temp(cp + "act", DType::F8, {d_per, C, I});
            const auto act_sc = o.temp(cp + "actsc", DType::F32, {d_per, C});
            const FnInt1Param p_first{int32_t(first)};
            g.op("fn_moe_mme_act_fp8_gaudi2", {out_gu, s_gu_s, a_sc, tile_rows}, {act, act_sc}, &p_first, sizeof(p_first));

            const auto out_dn = o.temp(cp + "odn", DType::BF16, {d_per, C, H});
            g.batch_gemm(act, w_dn_s, out_dn, false, true);

            dns.push_back(out_dn);
            ascales.push_back(act_sc);
        }

        // 2) 2 OVERFLOW chunks x 160 tiles (gather_w skips all empty -1 tiles!)
        const uint64_t o_chunks = 2ULL;
        const uint64_t o_per = O / o_chunks;  // 160
        for (uint64_t ch = 0; ch < o_chunks; ++ch) {
            const uint64_t first = E + ch * o_per;
            const std::string cp = "o" + std::to_string(ch) + "_";

            const auto a_gu = o.temp(cp + "agu", DType::F8, {o_per, C, H});
            const auto a_sc = o.temp(cp + "asc", DType::F32, {o_per, C});
            const FnInt2Param p_ga{int32_t(K), int32_t(first)};
            g.op("fn_moe_mme_gather_a_fp8_gaudi2", {x_f32, bucket, tile_rows}, {a_gu, a_sc}, &p_ga, sizeof(p_ga));

            const auto w_gu_t = o.temp(cp + "wgu", DType::F8, {o_per, 2 * I, H});
            const auto s_gu_t = o.temp(cp + "sgu", DType::F32, {o_per, 2 * I});
            const FnInt1Param p_first{int32_t(first)};
            g.op("fn_moe_mme_gather_w_fp8_gaudi2", {w_gu, s_gu, tile_expert}, {w_gu_t, s_gu_t}, &p_first, sizeof(p_first));

            const auto out_gu = o.temp(cp + "ogu", DType::BF16, {o_per, C, 2 * I});
            g.batch_gemm(a_gu, w_gu_t, out_gu, false, true);

            const auto act = o.temp(cp + "act", DType::F8, {o_per, C, I});
            const auto act_sc = o.temp(cp + "actsc", DType::F32, {o_per, C});
            g.op("fn_moe_mme_act_fp8_gaudi2", {out_gu, s_gu_t, a_sc, tile_rows}, {act, act_sc}, &p_first, sizeof(p_first));

            const auto w_dn_t = o.temp(cp + "wdn", DType::F8, {o_per, H, I});
            const auto s_dn_t = o.temp(cp + "sdn", DType::F32, {o_per, H});
            g.op("fn_moe_mme_gather_w_fp8_gaudi2", {w_dn, s_dn, tile_expert}, {w_dn_t, s_dn_t}, &p_first, sizeof(p_first));

            const auto out_dn = o.temp(cp + "odn", DType::BF16, {o_per, C, H});
            g.batch_gemm(act, w_dn_t, out_dn, false, true);

            dns.push_back(out_dn);
            sdns.push_back(s_dn_t);
            ascales.push_back(act_sc);
        }

        const auto all_dn = o.reshape(o.concat(dns, 0, "cat_dn"), {tiles * C, H}, "all_dn");
        const auto all_sdn = o.concat(sdns, 0, "cat_sdn");
        const auto all_as = o.reshape(o.concat(ascales, 0, "cat_as"), {tiles * C}, "all_as");
        const auto moe_out = o.temp("moe_out", DType::BF16, {S, H});
        const FnInt2Param p_join{int32_t(K), int32_t(C)};
        g.op("fn_moe_mme_join_acc_gaudi2", {all_dn, all_sdn, all_as, place, topk_w, sh_f32}, {moe_out}, &p_join, sizeof(p_join));

        emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, S, hyper_mid, moe_out, inj_w_mlp, "minj"));
        slot = g.compile("fn7_moe_dir_" + std::to_string(S) + "_c" + std::to_string(C));
        return *slot;
    }

    // Small S (64, 128, 256): gathered tiles (skips inactive experts)
    static constexpr uint64_t kMs[kNumPrefillChunks] = {16, 16, 32, 32, 64, 128, 128};
    const uint64_t M = kMs[s_idx];
    const uint64_t chunks = 4ULL;
    const uint64_t raw_tiles = (slots + M - 1) / M + E;
    const uint64_t tiles = ((raw_tiles + chunks - 1) / chunks) * chunks;
    const uint64_t per = tiles / chunks;

    const auto offsets = o.temp("offsets", DType::F32, {blocks, E});
    const auto totals = o.temp("totals", DType::I32, {E});
    const auto expert_tiles = o.temp("etiles", DType::F32, {E});
    const FnInt1Param p_m{int32_t(M)};
    g.op("fn_moe_mme_prefix_gaudi2", {counts}, {offsets, totals, expert_tiles}, &p_m, sizeof(p_m));

    const auto et_row = o.reshape(expert_tiles, {1, E}, "etr");
    const auto end_row = o.temp("endr", DType::F32, {1, E});
    g.gemm(et_row, tile_upper, end_row, false, false);
    const auto tile_end = o.reshape(end_row, {E}, "tend");
    const auto tile_start = o.sub(tile_end, expert_tiles, "tstart");

    const auto tile_expert = o.temp("texp", DType::I32, {tiles});
    const auto tile_rows = o.temp("trows", DType::I32, {tiles});
    g.op("fn_moe_mme_tilemap_gaudi2", {tile_end, tile_start, totals}, {tile_expert, tile_rows}, &p_m, sizeof(p_m));

    const auto place = o.temp("place", DType::I32, {slots});
    const auto slot_ids = o.temp("slot_ids", DType::I32, {slots});
    const auto blank = o.temp("blank", DType::I32, {tiles * M});
    g.op("fn_moe_mme_place_gaudi2", {ids_flat, offsets, tile_start}, {place, slot_ids, blank}, &p_m, sizeof(p_m));

    const auto bucket = o.temp("bucket", DType::I32, {tiles * M});
    ns_ScatterKernel::Params sp{};
    sp.axis = 0;
    g.op("scatter_fwd_i32", {blank, place, slot_ids}, {bucket}, &sp, sizeof(sp));

    std::vector<TensorId> dns, sdns, ascales;
    dns.reserve(chunks);
    sdns.reserve(chunks);
    ascales.reserve(chunks);

    for (uint64_t ch = 0; ch < chunks; ++ch) {
        const uint64_t first = ch * per;
        const std::string cp = "c" + std::to_string(ch) + "_";

        const auto a_gu = o.temp(cp + "agu", DType::F8, {per, M, H});
        const auto a_sc = o.temp(cp + "asc", DType::F32, {per, M});
        const FnInt2Param p_ga{int32_t(K), int32_t(first)};
        g.op("fn_moe_mme_gather_a_fp8_gaudi2", {x_f32, bucket, tile_rows}, {a_gu, a_sc}, &p_ga, sizeof(p_ga));

        const auto w_gu_t = o.temp(cp + "wgu", DType::F8, {per, 2 * I, H});
        const auto s_gu_t = o.temp(cp + "sgu", DType::F32, {per, 2 * I});
        const FnInt1Param p_first{int32_t(first)};
        g.op("fn_moe_mme_gather_w_fp8_gaudi2", {w_gu, s_gu, tile_expert}, {w_gu_t, s_gu_t}, &p_first, sizeof(p_first));

        const auto out_gu = o.temp(cp + "ogu", DType::BF16, {per, M, 2 * I});
        g.batch_gemm(a_gu, w_gu_t, out_gu, false, true);

        const auto act = o.temp(cp + "act", DType::F8, {per, M, I});
        const auto act_sc = o.temp(cp + "actsc", DType::F32, {per, M});
        g.op("fn_moe_mme_act_fp8_gaudi2", {out_gu, s_gu_t, a_sc, tile_rows}, {act, act_sc}, &p_first, sizeof(p_first));

        const auto w_dn_t = o.temp(cp + "wdn", DType::F8, {per, H, I});
        const auto s_dn_t = o.temp(cp + "sdn", DType::F32, {per, H});
        g.op("fn_moe_mme_gather_w_fp8_gaudi2", {w_dn, s_dn, tile_expert}, {w_dn_t, s_dn_t}, &p_first, sizeof(p_first));

        const auto out_dn = o.temp(cp + "odn", DType::BF16, {per, M, H});
        g.batch_gemm(act, w_dn_t, out_dn, false, true);

        dns.push_back(out_dn);
        sdns.push_back(s_dn_t);
        ascales.push_back(act_sc);
    }

    const auto all_dn = o.reshape(o.concat(dns, 0, "cat_dn"), {tiles * M, H}, "all_dn");
    const auto all_sdn = o.concat(sdns, 0, "cat_sdn");
    const auto all_as = o.reshape(o.concat(ascales, 0, "cat_as"), {tiles * M}, "all_as");
    const auto moe_out = o.temp("moe_out", DType::BF16, {S, H});
    const FnInt2Param p_join{int32_t(K), int32_t(M)};
    g.op("fn_moe_mme_join_acc_gaudi2", {all_dn, all_sdn, all_as, place, topk_w, sh_f32}, {moe_out}, &p_join, sizeof(p_join));

    emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, S, hyper_mid, moe_out, inj_w_mlp, "minj"));

    slot = g.compile("fn7_moe_mme_" + std::to_string(S) + "_m" + std::to_string(M));
    return *slot;
}

Recipe& FlashNextStage::get_stage1_head_r() {
    if (stage1_head_r_) return *stage1_head_r_;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {1, HCH});
    const auto mn = g.input("hc_mixer.norm", DType::BF16, {HCH});
    TensorId logits;
    if (cfg_.dense_fp8_selective) {
        const auto md = g.input("hc_mixer.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mu = g.input("hc_mixer.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto lm_w = g.input("lm_head.w", DType::F8, {cfg_.vocab, H});
        const auto lm_s = g.input("lm_head.s", DType::F32, {cfg_.vocab});
        const auto h = build_gated_residual_pre(o, cfg_, 1, hyper_in, mn, md, mu, kNoTensor, false, "hcm").mixed;
        auto [h_f8, h_s] = quantize_row_fast(g, o, h, "lmq");
        logits = o.cast(fp8_gemm_fast(g, o, h_f8, h_s, lm_w, lm_s, "lm"), DType::F32, "lmf");
    } else if (cfg_.dense_fp8) {
        const auto mdw = g.input("hc_mixer.down.w", DType::F8, {cfg_.hc_lowrank, HCH});
        const auto mds = g.input("hc_mixer.down.s", DType::F32, {cfg_.hc_lowrank});
        const auto muw = g.input("hc_mixer.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mus = g.input("hc_mixer.up.s", DType::F32, {HCH});
        const auto lm_w = g.input("lm_head.w", DType::F8, {cfg_.vocab, H});
        const auto lm_s = g.input("lm_head.s", DType::F32, {cfg_.vocab});
        const auto h = build_gated_residual_pre_fp8(o, cfg_, 1, hyper_in, mn, mdw, mds, muw, mus, false, "hcm").mixed;
        auto [h_f8, h_s] = quantize_row_fast(g, o, h, "lmq");
        logits = o.cast(fp8_gemm_fast(g, o, h_f8, h_s, lm_w, lm_s, "lm"), DType::F32, "lmf");
    } else {
        const auto md = g.input("hc_mixer.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mu = g.input("hc_mixer.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto lm_w = g.input("lm_head", DType::BF16, {cfg_.vocab, H});
        const auto h = build_gated_residual_pre(o, cfg_, 1, hyper_in, mn, md, mu, kNoTensor, false, "hcm").mixed;
        logits = o.linear_bf16(h, lm_w, "lm", DType::F32);
    }
    emit_out(g, "logits", o.reshape(logits, {cfg_.vocab}, "lf"));
    const auto amx = o.argmax(logits, "amx");
    emit_out(g, "argmax", o.reshape(amx, {1}, "amx1"));
    stage1_head_r_ = g.compile(cfg_.dense_fp8_selective ? "fn8s_head_argmax_1" : (cfg_.dense_fp8 ? "fn8c_head_argmax_1" : "fn7_head_argmax_1"));
    return *stage1_head_r_;
}

// ============================================================================
// V9: Dedicated T-token (T in [2..4]) MTP Speculative Verification & Commit
// ============================================================================
Recipe& FlashNextStage::get_embed_verify_r(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& slot = embed_ver_r_[ti];
    if (slot) return *slot;
    GraphBuilder g(dev_);
    Ops o(g);
    const auto ids = g.input("ids", DType::I32, {T});
    const auto tbl = g.input("embed_tokens", DType::BF16, {cfg_.vocab, cfg_.hidden});
    const auto emb = o.gather_rows(tbl, ids, "emb");
    std::vector<TensorId> reps(cfg_.hc_count, emb);
    emit_out(g, "hyper_out", o.concat(reps, 1, "hrep"));
    slot = g.compile("fn9_embed_v" + std::to_string(T));
    return *slot;
}

Recipe& FlashNextStage::get_ple_verify_r(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& slot = ple_ver_r_[ti];
    if (slot) return *slot;
    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t SL = cfg_.ple_conv_state_len();
    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {T, HCH});
    const auto ple_emb = g.input("ple_emb", DType::BF16, {T, H});
    const auto conv_in = g.input("conv_in", DType::BF16, {SL, HCH});
    const auto key_w = g.input("key_proj", DType::BF16, {HCH, H});
    const auto val_w = g.input("value_proj", DType::BF16, {H, H});
    const auto nk_w = g.input("norm_key", DType::BF16, {HCH});
    const auto nq_w = g.input("norm_query", DType::BF16, {HCH});
    const auto nc_w = g.input("norm_conv", DType::BF16, {HCH});
    const auto cw = g.input("conv1d", DType::BF16, {4, HCH});

    const auto key = o.reshape(o.group_rms_norm(o.linear_bf16(ple_emb, key_w, "kp"), nk_w, H, cfg_.eps, true, "nk"),
                               {T, C, H}, "k3");
    const auto val = o.reshape(o.linear_bf16(ple_emb, val_w, "vp"), {T, 1, H}, "v3");
    const auto qry = o.reshape(o.group_rms_norm(hyper_in, nq_w, H, cfg_.eps, true, "nq"), {T, C, H}, "q3");

    const auto dot = o.reduce("sum", o.mul(o.cast(key, DType::F32, "kf"), o.cast(qry, DType::F32, "qf"), "kq"), 2, "dot");
    const auto g_raw = o.mul(dot, o.constant(1.0f / std::sqrt(float(H)), {1}, "invs", DType::F32), "gr");
    const auto g_abs = o.unary("abs", g_raw, "ga");
    const auto g_mag = o.unary("sqrt", o.maximum(g_abs, o.constant(1e-6f, {1}, "eps6", DType::F32), "gc"), "gm");
    const auto g_sgn = o.div(g_raw, o.maximum(g_abs, o.constant(1e-30f, {1}, "eps30", DType::F32), "gden"), "gsgn");
    const auto gate = o.cast(o.sigmoid(o.mul(g_mag, g_sgn, "gmul"), "gsig"), DType::BF16, "gb");

    const auto gv = o.reshape(o.mul(gate, val, "gv3"), {T, HCH}, "gv");
    const auto gv_norm = o.group_rms_norm(gv, nc_w, H, cfg_.eps, true, "gvn");

    const auto pad = o.concat({conv_in, gv_norm}, 0, "pad");
    emit_out(g, "conv_pad", pad);
    const auto wt = o.split(cw, 0, {1, 1, 1, 1}, "cw");
    TensorId acc = o.mul(o.slice(pad, 0, 0, T, "t0"), wt[0], "m0");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 3, T + 3, "t1"), wt[1], "m1"), "a1");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 6, T + 6, "t2"), wt[2], "m2"), "a2");
    acc = o.add(acc, o.mul(o.slice(pad, 0, 9, T + 9, "t3"), wt[3], "m3"), "a3");
    const auto ple_out = o.add(gv, o.silu(acc, "csilu"), "pout");
    emit_out(g, "hyper_out", o.add(hyper_in, ple_out, "hout"));

    slot = g.compile("fn9_ple_v" + std::to_string(T));
    return *slot;
}

Recipe& FlashNextStage::get_gdn_verify_full_r(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& slot = gdn_ver_full_r_[ti];
    if (slot) return *slot;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t CD = cfg_.conv_dim();
    const uint64_t VD = HV * DV;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {T, HCH});
    const auto conv_in = g.input("conv_in", DType::BF16, {3, CD});
    const auto ssm_in = g.input("ssm_in", DType::F32, {1, HV, DV, DK});
    const auto conv_pad = g.input("conv_pad", DType::BF16, {T + 3, CD});
    const auto ssm_out = g.input("ssm_out", DType::F32, {1, HV, DV, DK});

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto conv_w = g.input("gdn.conv", DType::BF16, {4, CD});
    const auto a_log = g.input("gdn.a_log", DType::F32, {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32, {HV});
    const auto gdn_nw = g.input("gdn.norm", DType::BF16, {DV});
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});
    const auto w_gu0 = g.input("moe.gu.w0", DType::F8, {E0, 2 * I, H});
    const auto w_gu1 = g.input("moe.gu.w1", DType::F8, {E1, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {cfg_.num_experts, H});

    HcPreOut ahc;
    TensorId qkv_raw, z, b_f32, a_f32;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, T, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8(o, cfg_, T, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const auto qkvzba_w = g.input("gdn.qkvzba.w", DType::F8, {CD + VD + 2 * HV, H});
        const auto qkvzba_s = g.input("gdn.qkvzba.s", DType::F32, {CD + VD + 2 * HV});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvzba = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvzba_w, qkvzba_s, "qkvzba");
        const auto sp = o.split(qkvzba, 1, {CD, VD, HV, HV}, "qkvzba_sp");
        qkv_raw = sp[0]; z = sp[1];
        b_f32 = o.cast(sp[2], DType::F32, "bf");
        a_f32 = o.cast(sp[3], DType::F32, "af");
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto qkvz_w = g.input("gdn.qkvz", DType::BF16, {CD + VD, H});
        const auto ba_w = g.input("gdn.ba", DType::BF16, {2 * HV, H});
        ahc = build_gated_residual_pre(o, cfg_, T, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkvz = o.linear_bf16(ahc.mixed, qkvz_w, "qkvz");
        const auto qkv_sp = o.split(qkvz, 1, {CD, VD}, "qkvz_sp");
        qkv_raw = qkv_sp[0]; z = qkv_sp[1];
        const auto ba = o.linear_bf16(ahc.mixed, ba_w, "ba");
        const auto ba_sp = o.split(ba, 1, {HV, HV}, "ba_sp");
        b_f32 = o.cast(ba_sp[0], DType::F32, "bf");
        a_f32 = o.cast(ba_sp[1], DType::F32, "af");
    }

    const auto qkv_act = o.temp("qkv_act", DType::BF16, {T, CD});
    g.op("fn_gdn_conv1d_silu_t_bf16_gaudi2", {conv_in, qkv_raw, conv_w}, {qkv_act, conv_pad});
    emit_out(g, "qkv_stash", qkv_act);

    auto beta_f32 = o.sigmoid(b_f32, "beta");
    const auto neg_a = o.mul(o.constant(-1.0f, {1}, "m1", DType::F32), o.unary("exp", a_log, "ea"), "na");
    auto g_log = o.mul(neg_a, o.unary("softplus", o.add(a_f32, dt_bias, "adt"), "sp"), "glog");
    const auto decay = o.unary("exp", g_log, "dec");
    const auto beta_b = o.cast(beta_f32, DType::BF16, "betab");
    emit_out(g, "decay_stash", decay);
    emit_out(g, "beta_stash", beta_b);

    const auto core_b = o.temp("core_b", DType::BF16, {T, HV, DV});
    g.op("fn_gdn_verify_t_f32_gaudi2", {ssm_in, qkv_act, decay, beta_b}, {ssm_out, core_b});

    TensorId gdn_out;
    const auto gated2 = o.temp("gated2", DType::BF16, {T * HV, DV});
    g.op("fn_gdn_norm_gate_bf16_gaudi2",
         {o.reshape(core_b, {T * HV, DV}, "core2"), gdn_nw, o.reshape(z, {T * HV, DV}, "z2")}, {gated2});
    if (cfg_.dense_fp8) {
        const auto gdn_ow = g.input("gdn.out.w", DType::F8, {H, VD});
        const auto gdn_os = g.input("gdn.out.s", DType::F32, {H});
        auto [gd_f8, gd_s] = quantize_row_fast(g, o, o.reshape(gated2, {T, VD}, "gated"), "gdq");
        gdn_out = fp8_gemm_fast(g, o, gd_f8, gd_s, gdn_ow, gdn_os, "gout");
    } else {
        const auto gdn_ow = g.input("gdn.out", DType::BF16, {H, VD});
        gdn_out = o.linear_bf16(o.reshape(gated2, {T, VD}, "gated"), gdn_ow, "gout");
    }

    const auto hyper_mid = build_gated_residual_inject(o, cfg_, T, hyper_in, gdn_out, ahc.inj_w, "ainj");
    HcPreOut mhc;
    RouterSharedOut rs;
    if (cfg_.dense_fp8_selective) {
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre_bf16_fused(o, cfg_, T, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, T, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + cfg_.hc_count, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + cfg_.hc_count});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        mhc = build_gated_residual_pre_fp8(o, cfg_, T, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        rs = build_router_and_shared_nodes_fp8(o, cfg_, T, mhc.mixed, gate_w,
                                               sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {cfg_.hc_count, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre(o, cfg_, T, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, T, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }

    const auto moe_out = build_verify_moe_tpc(g, o, cfg_, T, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                              w_gu0, w_gu1, s_gu, w_dn, s_dn, "moe");
    emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, T, hyper_mid, moe_out, mhc.inj_w, "minj"));
    const std::string tag = cfg_.dense_fp8_selective ? "fn9s_gdn_ver_" : (cfg_.dense_fp8 ? "fn9f_gdn_ver_" : "fn9b_gdn_ver_");
    slot = g.compile(tag + std::to_string(T));
    return *slot;
}

Recipe& FlashNextStage::get_gdn_commit_t_r(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& slot = gdn_commit_t_r_[ti];
    if (slot) return *slot;
    const uint64_t HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t CD = cfg_.conv_dim();
    GraphBuilder g(dev_);
    const auto ssm_in = g.input("ssm_in", DType::F32, {1, HV, DV, DK});
    const auto qkv_act = g.input("qkv_act", DType::BF16, {T, CD});
    const auto decay = g.input("decay", DType::F32, {T, HV});
    const auto beta = g.input("beta", DType::BF16, {T, HV});
    const auto n_acc = g.input("n_acc", DType::I32, {1});
    const auto ssm_out = g.input("ssm_out", DType::F32, {1, HV, DV, DK});
    g.op("fn_gdn_commit_t_f32_gaudi2", {ssm_in, qkv_act, decay, beta, n_acc}, {ssm_out});
    slot = g.compile("fn9_gdn_commit_" + std::to_string(T));
    return *slot;
}

Recipe& FlashNextStage::get_qsa_verify_full_r(uint32_t T, int mode_idx) {
    const uint32_t ti = T - 2;
    auto& slot = qsa_ver_full_r_[ti][mode_idx];
    if (slot) return *slot;

    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim, RD = cfg_.rotary_dim;
    const uint64_t G = NH / NKV;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;
    const uint64_t QD = NH * HD;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;
    const uint64_t qkvi_rows = NH * HD * 2 + 2 * NKV * HD + (INH + 1) * IHD;

    const bool is_sparse = (mode_idx >= 3);
    const uint64_t KV_dense = !is_sparse ? kv_bucket_size(mode_idx) : 0;
    const uint64_t mask_stride = (!is_sparse && mode_idx == 2) ? kQsaMaskStride2 : KV_dense;
    const uint64_t B_sparse = is_sparse ? qsa_blk_bucket_size(mode_idx - 3) : 0;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto hyper_in = g.input("hyper_in", DType::BF16, {T, HCH});
    const auto cos_tab = g.input("cos_tab", DType::F32, {rope_rows_, RD / 2});
    const auto sin_tab = g.input("sin_tab", DType::F32, {rope_rows_, RD / 2});
    const auto cur_pos_t = g.input("cur_pos", DType::I32, {T});
    const auto cur_pos = o.slice(cur_pos_t, 0, 0, 1, "pos0");
    const auto cos_row = o.gather_rows(cos_tab, cur_pos_t, "qvf_cos");
    const auto sin_row = o.gather_rows(sin_tab, cur_pos_t, "qvf_sin");
    const TensorId qsa_mask_raw = !is_sparse ? g.input("qsa_mask", DType::F32, {T, mask_stride}) : kNoTensor;

    const auto ahc_n = g.input("ahc.norm", DType::BF16, {HCH});
    const auto qn_w = g.input("attn.qn", DType::BF16, {HD});
    const auto kn_w = g.input("attn.kn", DType::BF16, {HD});
    const auto iqn_w = g.input("idx.qn", DType::BF16, {IHD});
    const auto k_ln_w = g.input("k_ln_w", DType::F32, {IHD});
    const uint64_t rows = dynamic_ ? 4 * (is_sparse ? B_sparse : qsa_blk_bucket_size(0)) : kv_rows_;
    const auto kc = g.input("k_cache", DType::BF16, {is_sparse ? rows : KV_dense, NKV, HD});
    const auto vc = g.input("v_cache", DType::BF16, {is_sparse ? rows : KV_dense, NKV, HD});
    const auto ikc = g.input("ik_cache", DType::BF16, {rows, IHD});
    const auto blkc = g.input("blk_k", DType::BF16, {is_sparse ? B_sparse : rows / 4, IHD});

    HcPreOut ahc;
    TensorId qg_raw, k_raw, v_raw, iq_raw, ik_raw;
    if (cfg_.dense_fp8) {
        if (cfg_.dense_fp8_selective) {
            const auto ahc_di = g.input("ahc.down_inj", DType::BF16, {cfg_.hc_lowrank + C, HCH});
            const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
            ahc = build_gated_residual_pre_bf16_fused(o, cfg_, T, hyper_in, ahc_n, ahc_di, ahc_u, "ahc");
        } else {
            const auto ahc_dw = g.input("ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
            const auto ahc_ds = g.input("ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
            const auto ahc_uw = g.input("ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
            const auto ahc_us = g.input("ahc.up.s", DType::F32, {HCH});
            ahc = build_gated_residual_pre_fp8(o, cfg_, T, hyper_in, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, "ahc");
        }
        const auto qkvi_w = g.input("attn.qkv_idx.w", DType::F8, {qkvi_rows, H});
        const auto qkvi_s = g.input("attn.qkv_idx.s", DType::F32, {qkvi_rows});
        auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, "mxq");
        const auto qkvi = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvi_w, qkvi_s, "qkvi");
        const auto sp = o.split(qkvi, 1, {NH * HD * 2, NKV * HD, NKV * HD, INH * IHD, IHD}, "qsp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2]; iq_raw = sp[3]; ik_raw = sp[4];
    } else {
        const auto ahc_d = g.input("ahc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto ahc_u = g.input("ahc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto ahc_i = g.input("ahc.inj", DType::BF16, {C, HCH});
        const auto qkv_w = g.input("attn.qkv", DType::BF16, {NH * HD * 2 + 2 * NKV * HD, H});
        const auto iqk_w = g.input("idx.qk", DType::BF16, {(INH + 1) * IHD, H});
        ahc = build_gated_residual_pre(o, cfg_, T, hyper_in, ahc_n, ahc_d, ahc_u, ahc_i, true, "ahc");
        const auto qkv = o.linear_bf16(ahc.mixed, qkv_w, "qkv");
        const auto sp = o.split(qkv, 1, {NH * HD * 2, NKV * HD, NKV * HD}, "qsp");
        qg_raw = sp[0]; k_raw = sp[1]; v_raw = sp[2];
        const auto iqk = o.linear_bf16(ahc.mixed, iqk_w, "iqk");
        const auto isp = o.split(iqk, 1, {INH * IHD, IHD}, "isp");
        iq_raw = isp[0]; ik_raw = isp[1];
    }

    const auto qg = o.split(o.reshape(qg_raw, {T, NH, HD * 2}, "qg3"), 2, {HD, HD}, "qgsp");
    const auto q_n = o.rms_norm(qg[0], qn_w, cfg_.eps, true, "qn");
    const auto k_n = o.rms_norm(o.reshape(k_raw, {T, NKV, HD}, "k3"), kn_w, cfg_.eps, true, "kn");
    const auto v_3 = o.reshape(v_raw, {T, NKV, HD}, "v3");
    const auto q_rot = build_partial_rope(o, T, NH, HD, RD, q_n, cos_row, sin_row, "rq");
    const auto k_rot = build_partial_rope(o, T, NKV, HD, RD, k_n, cos_row, sin_row, "rk");
    const auto gate = o.reshape(qg[1], {T, QD}, "gf");
    const auto iq_n = o.rms_norm(o.reshape(iq_raw, {T, INH, IHD}, "iq3"), iqn_w, cfg_.eps, true, "iqn");
    const auto iq_rot = build_partial_rope(o, T, INH, IHD, RD, iq_n, cos_row, sin_row, "riq");

    const auto q_sync = o.temp("qsync", DType::BF16, {T, NH, HD});
    const auto iq_sync = o.temp("iqsync", DType::BF16, {T, INH, IHD});
    g.op("fn_qsa_cache_write_pool_t_bf16_gaudi2",
         {q_rot, iq_rot, k_rot, v_3, ik_raw, k_ln_w, cos_tab, sin_tab, cur_pos, kc, vc, ikc, blkc},
         {q_sync, iq_sync});

    TensorId attn_out = kNoTensor;
    if (!is_sparse) {
        const auto qsa_mask = (mask_stride != KV_dense) ? o.slice(qsa_mask_raw, 1, 0, KV_dense, "msl") : qsa_mask_raw;
        const auto q4 = o.transpose(o.reshape(q_sync, {T, NKV, G, HD}, "q4r"), {1, 0, 2, 3}, "q4t");
        const auto q2 = o.reshape(q4, {NKV, T * G, HD}, "q2");
        const auto k2 = o.transpose(kc, {1, 0, 2}, "k2");
        const auto v2 = o.transpose(vc, {1, 0, 2}, "v2");
        const auto scores = o.mul(o.batch_gemm(q2, k2, "qk", false, true, DType::F32),
                                  o.constant(1.0f / std::sqrt(float(HD)), {1}, "sc", DType::F32), "qks");
        const auto sc4 = o.add(o.reshape(scores, {NKV, T, G, KV_dense}, "sc4"),
                               o.reshape(qsa_mask, {1, T, 1, KV_dense}, "m4"), "scm");
        const auto probs = o.reshape(o.cast(o.softmax(sc4, "sm"), DType::BF16, "smb"), {NKV, T * G, KV_dense}, "pr");
        const auto av4 = o.reshape(o.batch_gemm(probs, v2, "av", false, false, DType::BF16), {NKV, T, G, HD}, "av4");
        attn_out = o.reshape(o.transpose(av4, {1, 0, 2, 3}, "avt"), {T, QD}, "aout");
    } else {
        auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq_sync, blkc, cur_pos, T, B_sparse, INH, IHD, top_k_blk, "vidx");
        const auto k_sel = o.temp("ksel", DType::BF16, {T * NKV, 2052, HD});
        const auto v_sel = o.temp("vsel", DType::BF16, {T * NKV, 2052, HD});
        const auto mask_sel = o.temp("msel", DType::F32, {T, 2052});
        g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, cur_pos}, {k_sel, v_sel, mask_sel});
        attn_out = build_sparse_attn_from_gathered(o, q_sync, k_sel, v_sel, mask_sel, T, 2052, NH, NKV, HD, "vsa");
    }

    const auto gated = o.mul(attn_out, o.sigmoid(gate, "gs"), "ag");
    TensorId proj;
    if (cfg_.dense_fp8) {
        const auto o_w = g.input("attn.o.w", DType::F8, {H, QD});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        auto [g_f8, g_s] = quantize_row_fast(g, o, gated, "oq");
        proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, "op");
    } else {
        const auto o_w = g.input("attn.o", DType::BF16, {H, QD});
        proj = o.linear_bf16(gated, o_w, "op");
    }

    const auto hyper_mid = build_gated_residual_inject(o, cfg_, T, hyper_in, proj, ahc.inj_w, "ainj");
    const auto mhc_n = g.input("mhc.norm", DType::BF16, {HCH});
    const auto gate_w = g.input("moe.gate", DType::BF16, {cfg_.num_experts, H});
    const auto sh_g_w = g.input("moe.sh_gate", DType::BF16, {1, H});
    const auto w_gu0 = g.input("moe.gu.w0", DType::F8, {E0, 2 * I, H});
    const auto w_gu1 = g.input("moe.gu.w1", DType::F8, {E1, 2 * I, H});
    const auto s_gu = g.input("moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
    const auto w_dn = g.input("moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
    const auto s_dn = g.input("moe.dn.s", DType::F32, {cfg_.num_experts, H});

    HcPreOut mhc;
    RouterSharedOut rs;
    if (cfg_.dense_fp8_selective) {
        const auto mhc_di = g.input("mhc.down_inj", DType::BF16, {cfg_.hc_lowrank + C, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre_bf16_fused(o, cfg_, T, hyper_mid, mhc_n, mhc_di, mhc_u, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, T, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    } else if (cfg_.dense_fp8) {
        const auto mhc_dw = g.input("mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
        const auto mhc_ds = g.input("mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
        const auto mhc_uw = g.input("mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input("mhc.up.s", DType::F32, {HCH});
        const auto sh_gu_w = g.input("moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input("moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input("moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input("moe.sh_dn.s", DType::F32, {H});
        mhc = build_gated_residual_pre_fp8(o, cfg_, T, hyper_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, "mhc");
        rs = build_router_and_shared_nodes_fp8(o, cfg_, T, mhc.mixed, gate_w,
                                               sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, "moe");
    } else {
        const auto mhc_d = g.input("mhc.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mhc_u = g.input("mhc.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto mhc_i = g.input("mhc.inj", DType::BF16, {C, HCH});
        const auto sh_gu_w = g.input("moe.sh_gu", DType::BF16, {2 * cfg_.sh_inter, H});
        const auto sh_dn_w = g.input("moe.sh_dn", DType::BF16, {H, cfg_.sh_inter});
        mhc = build_gated_residual_pre(o, cfg_, T, hyper_mid, mhc_n, mhc_d, mhc_u, mhc_i, true, "mhc");
        rs = build_router_and_shared_nodes(o, cfg_, T, mhc.mixed, gate_w, sh_gu_w, sh_dn_w, sh_g_w, "moe");
    }

    const auto moe_out = build_verify_moe_tpc(g, o, cfg_, T, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                              w_gu0, w_gu1, s_gu, w_dn, s_dn, "moe");
    emit_out(g, "hyper_out", build_gated_residual_inject(o, cfg_, T, hyper_mid, moe_out, mhc.inj_w, "minj"));
    const std::string tag = cfg_.dense_fp8_selective ? "fn9s_qsa_ver_" : (cfg_.dense_fp8 ? "fn9f_qsa_ver_" : "fn9b_qsa_ver_");
    slot = g.compile(tag + std::to_string(T) + "_m" + std::to_string(mode_idx) + (dynamic_ ? "_d" : ""));
    return *slot;
}

Recipe& FlashNextStage::get_stage1_head_verify_r(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& slot = stage1_head_ver_r_[ti];
    if (slot) return *slot;
    const uint64_t H = cfg_.hidden;
    const uint64_t HCH = cfg_.hc_hidden();
    GraphBuilder g(dev_);
    Ops o(g);
    const auto hyper_in = g.input("hyper_in", DType::BF16, {T, HCH});
    const auto mn = g.input("hc_mixer.norm", DType::BF16, {HCH});
    TensorId logits;
    if (cfg_.dense_fp8_selective) {
        const auto md = g.input("hc_mixer.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mu = g.input("hc_mixer.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto lm_w = g.input("lm_head.w", DType::F8, {cfg_.vocab, H});
        const auto lm_s = g.input("lm_head.s", DType::F32, {cfg_.vocab});
        const auto h = build_gated_residual_pre(o, cfg_, T, hyper_in, mn, md, mu, kNoTensor, false, "hcm").mixed;
        auto [h_f8, h_s] = quantize_row_fast(g, o, h, "lmq");
        logits = o.cast(fp8_gemm_fast(g, o, h_f8, h_s, lm_w, lm_s, "lm"), DType::F32, "lmf");
    } else if (cfg_.dense_fp8) {
        const auto mdw = g.input("hc_mixer.down.w", DType::F8, {cfg_.hc_lowrank, HCH});
        const auto mds = g.input("hc_mixer.down.s", DType::F32, {cfg_.hc_lowrank});
        const auto muw = g.input("hc_mixer.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mus = g.input("hc_mixer.up.s", DType::F32, {HCH});
        const auto lm_w = g.input("lm_head.w", DType::F8, {cfg_.vocab, H});
        const auto lm_s = g.input("lm_head.s", DType::F32, {cfg_.vocab});
        const auto h = build_gated_residual_pre_fp8(o, cfg_, T, hyper_in, mn, mdw, mds, muw, mus, false, "hcm").mixed;
        auto [h_f8, h_s] = quantize_row_fast(g, o, h, "lmq");
        logits = o.cast(fp8_gemm_fast(g, o, h_f8, h_s, lm_w, lm_s, "lm"), DType::F32, "lmf");
    } else {
        const auto md = g.input("hc_mixer.down", DType::BF16, {cfg_.hc_lowrank, HCH});
        const auto mu = g.input("hc_mixer.up", DType::BF16, {HCH, cfg_.hc_lowrank});
        const auto lm_w = g.input("lm_head", DType::BF16, {cfg_.vocab, H});
        const auto h = build_gated_residual_pre(o, cfg_, T, hyper_in, mn, md, mu, kNoTensor, false, "hcm").mixed;
        logits = o.linear_bf16(h, lm_w, "lm", DType::F32);
    }
    const auto amx = o.argmax(logits, "amx");
    emit_out(g, "argmax", o.reshape(amx, {T}, "amxt"));
    const std::string tag = cfg_.dense_fp8_selective ? "fn9s_head_ver_" : (cfg_.dense_fp8 ? "fn9f_head_ver_" : "fn9b_head_ver_");
    slot = g.compile(tag + std::to_string(T));
    return *slot;
}

void FlashNextStage::ensure_gdn_ver_cache(uint32_t T) {
    const uint32_t ti = T - 2;
    auto& gc = gdn_ver_cache_[ti];
    if (gc.ready) return;
    auto& r = get_gdn_verify_full_r(T);
    const size_t n = r.tensors().size();
    gc.hyper_in = r.tensor_index("hyper_in");
    gc.hyper_out = r.tensor_index("hyper_out");
    gc.conv_in = r.tensor_index("conv_in");
    gc.conv_pad = r.tensor_index("conv_pad");
    gc.ssm_in = r.tensor_index("ssm_in");
    gc.ssm_out = r.tensor_index("ssm_out");
    gc.qkv_stash = r.tensor_index("qkv_stash");
    gc.decay_stash = r.tensor_index("decay_stash");
    gc.beta_stash = r.tensor_index("beta_stash");
    gc.addrs.resize(gdn_conv_.size());
    const uint64_t half_gu = uint64_t(cfg_.num_experts / 2) * (2ULL * cfg_.moe_inter) * cfg_.hidden;

    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        if (cfg_.is_qsa[l]) continue;
        const int gslot = layer_slot_[l - cfg_.layer_start];
        auto& a = gc.addrs[gslot];
        a.assign(n, 0);
        auto set_b = [&](const Binding& b) {
            const size_t idx = r.tensor_index(b.name);
            if (idx != size_t(-1)) a[idx] = b.buffer->address() + b.offset;
        };
        set_b({"qkv_stash", &gdn_ver_qkv_[gslot], 0});
        set_b({"decay_stash", &gdn_ver_decay_[gslot], 0});
        set_b({"beta_stash", &gdn_ver_beta_[gslot], 0});
        set_b({"conv_pad", &gdn_ver_conv_pad_[gslot], 0});
        set_b(w_.bind("ahc.norm", L(l, "ahc.norm")));
        set_b(w_.bind("gdn.conv", L(l, "gdn.conv")));
        set_b(w_.bind("gdn.a_log", L(l, "gdn.a_log")));
        set_b(w_.bind("gdn.dt_bias", L(l, "gdn.dt_bias")));
        set_b(w_.bind("gdn.norm", L(l, "gdn.norm")));
        set_b(w_.bind("mhc.norm", L(l, "mhc.norm")));
        set_b(w_.bind("moe.gate", L(l, "moe.gate")));
        set_b(w_.bind("moe.sh_gate", L(l, "moe.sh_gate")));
        set_b(w_.bind_slice("moe.gu.w0", L(l, "moe.gu.w"), 0));
        set_b(w_.bind_slice("moe.gu.w1", L(l, "moe.gu.w"), half_gu));
        set_b(w_.bind("moe.gu.s", L(l, "moe.gu.s")));
        set_b(w_.bind("moe.dn.w", L(l, "moe.dn.w")));
        set_b(w_.bind("moe.dn.s", L(l, "moe.dn.s")));
        if (cfg_.dense_fp8_selective) {
            set_b(w_.bind("ahc.down_inj", L(l, "ahc.down_inj")));
            set_b(w_.bind("ahc.up", L(l, "ahc.up")));
            set_b(w_.bind("gdn.qkvzba.w", L(l, "gdn.qkvzba.w")));
            set_b(w_.bind("gdn.qkvzba.s", L(l, "gdn.qkvzba.s")));
            set_b(w_.bind("gdn.out.w", L(l, "gdn.out.w")));
            set_b(w_.bind("gdn.out.s", L(l, "gdn.out.s")));
            set_b(w_.bind("mhc.down_inj", L(l, "mhc.down_inj")));
            set_b(w_.bind("mhc.up", L(l, "mhc.up")));
            set_b(w_.bind("moe.sh_gu", L(l, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(l, "moe.sh_dn")));
        } else if (cfg_.dense_fp8) {
            set_b(w_.bind("ahc.down_inj.w", L(l, "ahc.down_inj.w")));
            set_b(w_.bind("ahc.down_inj.s", L(l, "ahc.down_inj.s")));
            set_b(w_.bind("ahc.up.w", L(l, "ahc.up.w")));
            set_b(w_.bind("ahc.up.s", L(l, "ahc.up.s")));
            set_b(w_.bind("gdn.qkvzba.w", L(l, "gdn.qkvzba.w")));
            set_b(w_.bind("gdn.qkvzba.s", L(l, "gdn.qkvzba.s")));
            set_b(w_.bind("gdn.out.w", L(l, "gdn.out.w")));
            set_b(w_.bind("gdn.out.s", L(l, "gdn.out.s")));
            set_b(w_.bind("mhc.down_inj.w", L(l, "mhc.down_inj.w")));
            set_b(w_.bind("mhc.down_inj.s", L(l, "mhc.down_inj.s")));
            set_b(w_.bind("mhc.up.w", L(l, "mhc.up.w")));
            set_b(w_.bind("mhc.up.s", L(l, "mhc.up.s")));
            set_b(w_.bind("moe.sh_gu.w", L(l, "moe.sh_gu.w")));
            set_b(w_.bind("moe.sh_gu.s", L(l, "moe.sh_gu.s")));
            set_b(w_.bind("moe.sh_dn.w", L(l, "moe.sh_dn.w")));
            set_b(w_.bind("moe.sh_dn.s", L(l, "moe.sh_dn.s")));
        } else {
            set_b(w_.bind("ahc.down", L(l, "ahc.down")));
            set_b(w_.bind("ahc.up", L(l, "ahc.up")));
            set_b(w_.bind("ahc.inj", L(l, "ahc.inj")));
            set_b(w_.bind("gdn.qkvz", L(l, "gdn.qkvz")));
            set_b(w_.bind("gdn.ba", L(l, "gdn.ba")));
            set_b(w_.bind("gdn.out", L(l, "gdn.out")));
            set_b(w_.bind("mhc.down", L(l, "mhc.down")));
            set_b(w_.bind("mhc.up", L(l, "mhc.up")));
            set_b(w_.bind("mhc.inj", L(l, "mhc.inj")));
            set_b(w_.bind("moe.sh_gu", L(l, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(l, "moe.sh_dn")));
        }
    }
    gc.ready = true;
}

void FlashNextStage::ensure_qsa_ver_full_cache(uint32_t T, int mode_idx) {
    const uint32_t ti = T - 2;
    auto& qc = qsa_ver_full_cache_[ti][mode_idx];
    if (qc.ready) return;
    auto& r = get_qsa_verify_full_r(T, mode_idx);
    const size_t n = r.tensors().size();
    qc.hyper_in = r.tensor_index("hyper_in");
    qc.hyper_out = r.tensor_index("hyper_out");
    qc.cur_pos = r.tensor_index("cur_pos");
    qc.qsa_mask = mode_idx < 3 ? r.tensor_index("qsa_mask") : size_t(-1);
    qc.key = r.tensor_index("k_cache");
    qc.value = r.tensor_index("v_cache");
    qc.index = r.tensor_index("ik_cache");
    qc.compressed = r.tensor_index("blk_k");
    qc.addrs.resize(k_cache_.size());
    const uint64_t half_gu = uint64_t(cfg_.num_experts / 2) * (2ULL * cfg_.moe_inter) * cfg_.hidden;

    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        if (!cfg_.is_qsa[l]) continue;
        const int qslot = layer_slot_[l - cfg_.layer_start];
        auto& a = qc.addrs[qslot];
        a.assign(n, 0);
        auto set_b = [&](const Binding& b) {
            const size_t idx = r.tensor_index(b.name);
            if (idx != size_t(-1)) a[idx] = b.buffer->address() + b.offset;
        };
        set_b({"cos_tab", &cos_tab_, 0});
        set_b({"sin_tab", &sin_tab_, 0});
        set_b({"k_ln_w", &qsa_k_ln_w_dev_[qslot], 0});
        set_b(w_.bind("ahc.norm", L(l, "ahc.norm")));
        set_b(w_.bind("attn.qn", L(l, "attn.qn")));
        set_b(w_.bind("attn.kn", L(l, "attn.kn")));
        set_b(w_.bind("idx.qn", L(l, "idx.qn")));
        set_b(w_.bind("mhc.norm", L(l, "mhc.norm")));
        set_b(w_.bind("moe.gate", L(l, "moe.gate")));
        set_b(w_.bind("moe.sh_gate", L(l, "moe.sh_gate")));
        set_b(w_.bind_slice("moe.gu.w0", L(l, "moe.gu.w"), 0));
        set_b(w_.bind_slice("moe.gu.w1", L(l, "moe.gu.w"), half_gu));
        set_b(w_.bind("moe.gu.s", L(l, "moe.gu.s")));
        set_b(w_.bind("moe.dn.w", L(l, "moe.dn.w")));
        set_b(w_.bind("moe.dn.s", L(l, "moe.dn.s")));
        if (cfg_.dense_fp8_selective) {
            set_b(w_.bind("ahc.down_inj", L(l, "ahc.down_inj")));
            set_b(w_.bind("ahc.up", L(l, "ahc.up")));
            set_b(w_.bind("attn.qkv_idx.w", L(l, "attn.qkv_idx.w")));
            set_b(w_.bind("attn.qkv_idx.s", L(l, "attn.qkv_idx.s")));
            set_b(w_.bind("attn.o.w", L(l, "attn.o.w")));
            set_b(w_.bind("attn.o.s", L(l, "attn.o.s")));
            set_b(w_.bind("mhc.down_inj", L(l, "mhc.down_inj")));
            set_b(w_.bind("mhc.up", L(l, "mhc.up")));
            set_b(w_.bind("moe.sh_gu", L(l, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(l, "moe.sh_dn")));
        } else if (cfg_.dense_fp8) {
            set_b(w_.bind("ahc.down_inj.w", L(l, "ahc.down_inj.w")));
            set_b(w_.bind("ahc.down_inj.s", L(l, "ahc.down_inj.s")));
            set_b(w_.bind("ahc.up.w", L(l, "ahc.up.w")));
            set_b(w_.bind("ahc.up.s", L(l, "ahc.up.s")));
            set_b(w_.bind("attn.qkv_idx.w", L(l, "attn.qkv_idx.w")));
            set_b(w_.bind("attn.qkv_idx.s", L(l, "attn.qkv_idx.s")));
            set_b(w_.bind("attn.o.w", L(l, "attn.o.w")));
            set_b(w_.bind("attn.o.s", L(l, "attn.o.s")));
            set_b(w_.bind("mhc.down_inj.w", L(l, "mhc.down_inj.w")));
            set_b(w_.bind("mhc.down_inj.s", L(l, "mhc.down_inj.s")));
            set_b(w_.bind("mhc.up.w", L(l, "mhc.up.w")));
            set_b(w_.bind("mhc.up.s", L(l, "mhc.up.s")));
            set_b(w_.bind("moe.sh_gu.w", L(l, "moe.sh_gu.w")));
            set_b(w_.bind("moe.sh_gu.s", L(l, "moe.sh_gu.s")));
            set_b(w_.bind("moe.sh_dn.w", L(l, "moe.sh_dn.w")));
            set_b(w_.bind("moe.sh_dn.s", L(l, "moe.sh_dn.s")));
        } else {
            set_b(w_.bind("ahc.down", L(l, "ahc.down")));
            set_b(w_.bind("ahc.up", L(l, "ahc.up")));
            set_b(w_.bind("ahc.inj", L(l, "ahc.inj")));
            set_b(w_.bind("attn.qkv", L(l, "attn.qkv")));
            set_b(w_.bind("idx.qk", L(l, "idx.qk")));
            set_b(w_.bind("attn.o", L(l, "attn.o")));
            set_b(w_.bind("mhc.down", L(l, "mhc.down")));
            set_b(w_.bind("mhc.up", L(l, "mhc.up")));
            set_b(w_.bind("mhc.inj", L(l, "mhc.inj")));
            set_b(w_.bind("moe.sh_gu", L(l, "moe.sh_gu")));
            set_b(w_.bind("moe.sh_dn", L(l, "moe.sh_dn")));
        }
    }
    qc.ready = true;
}

void FlashNextStage::run_gdn_verify_full(uint32_t layer, uint32_t T, const DeviceBuffer* rx_in, uint64_t rx_off) {
    ensure_gdn_ver_cache(T);
    const uint32_t ti = T - 2;
    auto& gc = gdn_ver_cache_[ti];
    const int gslot = layer_slot_[layer - cfg_.layer_start];
    auto& conv_src = gdn_conv_side_[gslot] ? gdn_conv_alt_[gslot] : gdn_conv_[gslot];
    auto& ssm_src = gdn_ssm_side_[gslot] ? gdn_ssm_alt_[gslot] : gdn_ssm_[gslot];
    auto& ssm_dst = gdn_ssm_side_[gslot] ? gdn_ssm_[gslot] : gdn_ssm_alt_[gslot];
    const int next_h = cur_hyper_ ^ 1;
    auto& addrs = gc.addrs[gslot];
    addrs[gc.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
    addrs[gc.hyper_out] = hyper_buf_[next_h].address();
    addrs[gc.conv_in] = conv_src.address();
    addrs[gc.ssm_in] = ssm_src.address();
    addrs[gc.ssm_out] = ssm_dst.address();
    get_gdn_verify_full_r(T).enqueue_addrs(stream_, addrs);
    cur_hyper_ = next_h;
}

void FlashNextStage::run_qsa_verify_full(uint32_t layer, uint32_t T, uint32_t pos, const DeviceBuffer* rx_in, uint64_t rx_off) {
    const int mode_idx = decode_mega_mode_for(pos + T - 1u);
    ensure_qsa_ver_full_cache(T, mode_idx);
    const uint32_t ti = T - 2;
    auto& qc = qsa_ver_full_cache_[ti][mode_idx];
    const int qslot = layer_slot_[layer - cfg_.layer_start];
    const int next_h = cur_hyper_ ^ 1;
    auto& addrs = qc.addrs[qslot];
    addrs[qc.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
    addrs[qc.hyper_out] = hyper_buf_[next_h].address();
    addrs[qc.cur_pos] = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    addrs[qc.key] = k_cache_[qslot].address();
    addrs[qc.value] = v_cache_[qslot].address();
    addrs[qc.index] = qsa_ik_cache_[qslot].address();
    addrs[qc.compressed] = qsa_blk_k_cache_[qslot].address();
    if (qc.qsa_mask != size_t(-1)) {
        const uint32_t KV = kv_bucket_size(mode_idx);
        const uint32_t stride = (mode_idx == 2) ? kQsaMaskStride2 : KV;
        addrs[qc.qsa_mask] = qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * stride * sizeof(float);
    }
    get_qsa_verify_full_r(T, mode_idx).enqueue_addrs(stream_, addrs);
    cur_hyper_ = next_h;
}

void FlashNextStage::forward_stage0_verify(std::span<const int32_t> input_ids, uint32_t pos) {
    const uint32_t T = uint32_t(input_ids.size());
    if (T < 2 || T > kMaxVerifyT) throw std::invalid_argument("forward_stage0_verify: bad T");
    std::memcpy(host_ids_.data(), input_ids.data(), T * sizeof(int32_t));
    stream_.upload(host_ids_, 0, tok_ids_dev_, 0, T * sizeof(int32_t));
    cur_hyper_ = 0;

    get_embed_verify_r(T).enqueue(stream_, {
        {"ids", &tok_ids_dev_, 0},
        w_.bind("embed_tokens", "embed_tokens"),
        {"hyper_out", &hyper_buf_[0], 0},
    });

    const bool has_ple = (ple_host_ != nullptr &&
                          cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                          cfg_.ple_layer_idx < int32_t(cfg_.layer_end));
    static const bool v9p = std::getenv("G2FN_V9_PROF") != nullptr;
    double tg = 0, tq = 0;
    if (v9p) stream_.synchronize();
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        if (has_ple && int32_t(l) == cfg_.ple_layer_idx) {
            verify_saved_ple_ctx_ = ple_host_->get_ctx();
            ple_host_->lookup(input_ids, host_ple_emb_.as<uint16_t>());
            stream_.upload(host_ple_emb_, 0, ple_emb_dev_, 0, uint64_t(T) * cfg_.hidden * 2ULL);
            const int next_h = cur_hyper_ ^ 1;
            auto& cin = ple_conv_state_[ple_conv_side_];
            get_ple_verify_r(T).enqueue(stream_, {
                {"hyper_in", &hyper_buf_[cur_hyper_], 0},
                {"ple_emb", &ple_emb_dev_, 0},
                {"conv_in", &cin, 0},
                {"conv_pad", &ple_conv_pad_dev_, 0},
                {"hyper_out", &hyper_buf_[next_h], 0},
                w_.bind("key_proj", L(l, "ple.key_proj")),
                w_.bind("value_proj", L(l, "ple.value_proj")),
                w_.bind("norm_key", L(l, "ple.norm_key")),
                w_.bind("norm_query", L(l, "ple.norm_query")),
                w_.bind("norm_conv", L(l, "ple.norm_conv")),
                w_.bind("conv1d", L(l, "ple.conv1d")),
            });
            cur_hyper_ = next_h;
        }
        if (v9p) {
            stream_.synchronize();
            const auto t0 = steady_ns();
            if (cfg_.is_qsa[l]) { run_qsa_verify_full(l, T, pos); stream_.synchronize(); tq += double(steady_ns() - t0) / 1e6; }
            else { run_gdn_verify_full(l, T); stream_.synchronize(); tg += double(steady_ns() - t0) / 1e6; }
        } else {
            if (cfg_.is_qsa[l]) run_qsa_verify_full(l, T, pos);
            else run_gdn_verify_full(l, T);
        }
    }
    if (v9p) {
        static int cnt = 0;
        if (++cnt <= 5) std::fprintf(stderr, "[V9PROF S0 pos=%u T=%u] gdn=%.2f ms, qsa=%.2f ms, tot=%.2f ms\n", pos, T, tg, tq, tg+tq);
    }
}

void FlashNextStage::forward_stage1_verify(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t T, uint32_t pos,
                                           int32_t* argmax_out) {
    if (T < 2 || T > kMaxVerifyT) throw std::invalid_argument("forward_stage1_verify: bad T");
    cur_hyper_ = 0;
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        const DeviceBuffer* rx_in = (l == cfg_.layer_start) ? &p2p_rx_buf : nullptr;
        if (cfg_.is_qsa[l]) {
            run_qsa_verify_full(l, T, pos, rx_in, rx_off);
        } else {
            run_gdn_verify_full(l, T, rx_in, rx_off);
        }
    }
    std::vector<Binding> hb = {
        {"hyper_in", &hyper_buf_[cur_hyper_], 0},
        {"argmax", &argmax_dev_, 0},
        w_.bind("hc_mixer.norm", "hc_mixer.norm"),
    };
    if (cfg_.dense_fp8_selective) {
        hb.push_back(w_.bind("hc_mixer.down", "hc_mixer.down"));
        hb.push_back(w_.bind("hc_mixer.up", "hc_mixer.up"));
        hb.push_back(w_.bind("lm_head.w", "lm_head.w"));
        hb.push_back(w_.bind("lm_head.s", "lm_head.s"));
    } else if (cfg_.dense_fp8) {
        hb.push_back(w_.bind("hc_mixer.down.w", "hc_mixer.down.w"));
        hb.push_back(w_.bind("hc_mixer.down.s", "hc_mixer.down.s"));
        hb.push_back(w_.bind("hc_mixer.up.w", "hc_mixer.up.w"));
        hb.push_back(w_.bind("hc_mixer.up.s", "hc_mixer.up.s"));
        hb.push_back(w_.bind("lm_head.w", "lm_head.w"));
        hb.push_back(w_.bind("lm_head.s", "lm_head.s"));
    } else {
        hb.push_back(w_.bind("hc_mixer.down", "hc_mixer.down"));
        hb.push_back(w_.bind("hc_mixer.up", "hc_mixer.up"));
        hb.push_back(w_.bind("lm_head", "lm_head"));
    }
    get_stage1_head_verify_r(T).enqueue(stream_, hb);
    stream_.download(argmax_dev_, 0, host_argmax_, 0, T * sizeof(int32_t));
    stream_.synchronize();
    std::memcpy(argmax_out, host_argmax_.data(), T * sizeof(int32_t));
}

void FlashNextStage::commit_verify(uint32_t T, uint32_t n_acc, std::span<const int32_t> accepted_ids) {
    if (n_acc < 1 || n_acc > T || T < 2 || T > kMaxVerifyT) {
        throw std::invalid_argument("commit_verify: invalid T/n_acc");
    }
    const uint64_t conv_row_bytes = uint64_t(cfg_.conv_dim()) * 2ULL;
    const uint64_t conv_state_bytes = uint64_t(cfg_.conv_kernel - 1) * conv_row_bytes;

    for (size_t gslot = 0; gslot < gdn_conv_.size(); ++gslot) {
        if (n_acc == T) {
            // Full accept: ZERO-COST pointer flip (ssm_alt already holds the exact T-step state!)
            gdn_ssm_side_[gslot] ^= 1;
        } else {
            auto& ssm_src = gdn_ssm_side_[gslot] ? gdn_ssm_alt_[gslot] : gdn_ssm_[gslot];
            auto& ssm_dst = gdn_ssm_side_[gslot] ? gdn_ssm_[gslot] : gdn_ssm_alt_[gslot];
            get_gdn_commit_t_r(T).enqueue(stream_, {
                {"ssm_in", &ssm_src, 0},
                {"qkv_act", &gdn_ver_qkv_[gslot], 0},
                {"decay", &gdn_ver_decay_[gslot], 0},
                {"beta", &gdn_ver_beta_[gslot], 0},
                {"n_acc", &pos_table_dev_, uint64_t(n_acc) * 128ULL},
                {"ssm_out", &ssm_dst, 0},
            });
            gdn_ssm_side_[gslot] ^= 1;
        }
        auto& conv_dst = gdn_conv_side_[gslot] ? gdn_conv_[gslot] : gdn_conv_alt_[gslot];
        stream_.copy(gdn_ver_conv_pad_[gslot], uint64_t(n_acc) * conv_row_bytes,
                     conv_dst, 0, conv_state_bytes);
        gdn_conv_side_[gslot] ^= 1;
    }

    const bool has_ple = (ple_host_ != nullptr &&
                          cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                          cfg_.ple_layer_idx < int32_t(cfg_.layer_end));
    if (has_ple) {
        const uint64_t hch_bytes = uint64_t(cfg_.hc_hidden()) * 2ULL;
        auto& cout = ple_conv_state_[ple_conv_side_ ^ 1];
        stream_.copy(ple_conv_pad_dev_, uint64_t(n_acc) * hch_bytes,
                     cout, 0, uint64_t(cfg_.ple_conv_state_len()) * hch_bytes);
        ple_conv_side_ ^= 1;
        if (n_acc < T) {
            ple_host_->set_ctx(verify_saved_ple_ctx_);
            ple_host_->advance_ctx(accepted_ids);
        }
    }
}

int FlashNextStage::decode_mega_mode_for(uint32_t pos) const {
    if (k_cache_.empty()) return 0;
    const uint32_t total_len = pos + 1u;
    if (total_len <= cfg_.idx_budget + cfg_.idx_compress - 1u) {
        return kv_bucket_for(total_len);
    }
    return 3 + qsa_blk_bucket_for(total_len);
}

Recipe& FlashNextStage::get_decode_mega_r(int mode_idx) {
    auto& slot = decode_mega_r_[mode_idx];
    if (slot) return *slot;

    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t HV = cfg_.lin_v_heads, DV = cfg_.lin_v_dim, DK = cfg_.lin_k_dim;
    const uint64_t CD = cfg_.conv_dim();
    const uint64_t VD = HV * DV;
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim, RD = cfg_.rotary_dim;
    const uint64_t G = NH / NKV;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;
    const uint64_t QD = NH * HD;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;
    const uint64_t half_gu_bytes = E0 * (2 * I) * H;
    const uint64_t SL = cfg_.ple_conv_state_len();
    const uint64_t qkvi_rows = NH * HD * 2 + 2 * NKV * HD + (INH + 1) * IHD;

    const bool has_qsa = !k_cache_.empty();
    const bool has_gdn = !gdn_conv_.empty();
    const bool has_ple = (cfg_.stage == 0 && ple_host_ != nullptr &&
                          cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                          cfg_.ple_layer_idx < int32_t(cfg_.layer_end));
    const bool is_sparse = has_qsa && (mode_idx >= 3);
    const uint64_t KV_dense = (has_qsa && !is_sparse) ? kv_bucket_size(mode_idx) : 0;
    const uint64_t B_sparse = is_sparse ? qsa_blk_bucket_size(mode_idx - 3) : 0;

    GraphBuilder g(dev_);
    Ops o(g);

    // Assign ALL static weights into ONE shared persistent section ("weights") at their exact arena offsets!
    // Collapses ~750 persistent sections -> ~35 sections, cutting synLaunch CPU validation from ~1ms -> <50us!
    auto win = [&](const std::string& name, DType dt, Shape sh, const std::string& wname, uint64_t rel_off = 0) {
        return g.shared_input("weights", name, dt, std::move(sh), w_.at(wname).offset + rel_off);
    };

    const TensorId zero_i = has_gdn ? g.input("zero_i32", DType::I32, {1}) : kNoTensor;
    TensorId cos_tab = kNoTensor, sin_tab = kNoTensor, cur_pos = kNoTensor;
    TensorId cos_row = kNoTensor, sin_row = kNoTensor, qsa_mask = kNoTensor;
    if (has_qsa) {
        cos_tab = g.input("cos_tab", DType::F32, {rope_rows_, RD / 2});
        sin_tab = g.input("sin_tab", DType::F32, {rope_rows_, RD / 2});
        cur_pos = g.input("cur_pos", DType::I32, {1});
        cos_row = o.gather_rows(cos_tab, cur_pos, "m_cos");
        sin_row = o.gather_rows(sin_tab, cur_pos, "m_sin");
        if (!is_sparse) {
            qsa_mask = g.input("qsa_mask", DType::F32, {1, KV_dense});
        }
    }

    TensorId h = kNoTensor;
    if (cfg_.stage == 0) {
        const auto ids = g.input("ids", DType::I32, {1});
        const auto tbl = win("embed_tokens", DType::BF16, {cfg_.vocab, H}, "embed_tokens");
        const auto emb = o.gather_rows(tbl, ids, "m_emb");
        h = o.concat(std::vector<TensorId>(C, emb), 1, "m_hrep");
    } else {
        h = g.input("hyper_in", DType::BF16, {1, HCH});
    }

    for (uint32_t layer = cfg_.layer_start; layer < cfg_.layer_end; ++layer) {
        if (has_ple && int32_t(layer) == cfg_.ple_layer_idx) {
            const uint32_t pl = uint32_t(cfg_.ple_layer_idx);
            const auto ple_emb = g.input("ple_emb", DType::BF16, {1, H});
            const auto ple_cin = g.input("ple_conv_in", DType::BF16, {SL, HCH});
            const auto key_w = win("ple.key_proj", DType::BF16, {HCH, H}, L(pl, "ple.key_proj"));
            const auto val_w = win("ple.value_proj", DType::BF16, {H, H}, L(pl, "ple.value_proj"));
            const auto nk_w = win("ple.norm_key", DType::BF16, {HCH}, L(pl, "ple.norm_key"));
            const auto nq_w = win("ple.norm_query", DType::BF16, {HCH}, L(pl, "ple.norm_query"));
            const auto nc_w = win("ple.norm_conv", DType::BF16, {HCH}, L(pl, "ple.norm_conv"));
            const auto cw = win("ple.conv1d", DType::BF16, {4, HCH}, L(pl, "ple.conv1d"));

            const auto key = o.reshape(o.group_rms_norm(o.linear_bf16(ple_emb, key_w, "ple_kp"), nk_w, H, cfg_.eps, true, "ple_nk"),
                                       {1, C, H}, "ple_k3");
            const auto val = o.reshape(o.linear_bf16(ple_emb, val_w, "ple_vp"), {1, 1, H}, "ple_v3");
            const auto qry = o.reshape(o.group_rms_norm(h, nq_w, H, cfg_.eps, true, "ple_nq"), {1, C, H}, "ple_q3");
            const auto dot = o.reduce("sum", o.mul(o.cast(key, DType::F32, "ple_kf"), o.cast(qry, DType::F32, "ple_qf"), "ple_kq"), 2, "ple_dot");
            const auto g_raw = o.mul(dot, o.constant(1.0f / std::sqrt(float(H)), {1}, "ple_invs", DType::F32), "ple_gr");
            const auto g_abs = o.unary("abs", g_raw, "ple_ga");
            const auto g_mag = o.unary("sqrt", o.maximum(g_abs, o.constant(1e-6f, {1}, "ple_eps6", DType::F32), "ple_gc"), "ple_gm");
            const auto g_sgn = o.div(g_raw, o.maximum(g_abs, o.constant(1e-30f, {1}, "ple_eps30", DType::F32), "ple_gden"), "ple_gsgn");
            const auto gate = o.cast(o.sigmoid(o.mul(g_mag, g_sgn, "ple_gmul"), "ple_gsig"), DType::BF16, "ple_gb");
            const auto gv = o.reshape(o.mul(gate, val, "ple_gv3"), {1, HCH}, "ple_gv");
            const auto gv_norm = o.group_rms_norm(gv, nc_w, H, cfg_.eps, true, "ple_gvn");
            const auto pad = o.concat({ple_cin, gv_norm}, 0, "ple_pad");
            emit_out(g, "ple_conv_out", o.slice(pad, 0, 1, 1 + SL, "ple_cst"));
            const auto wt = o.split(cw, 0, {1, 1, 1, 1}, "ple_cw");
            TensorId acc = o.mul(o.slice(pad, 0, 0, 1, "ple_t0"), wt[0], "ple_m0");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 3, 4, "ple_t1"), wt[1], "ple_m1"), "ple_a1");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 6, 7, "ple_t2"), wt[2], "ple_m2"), "ple_a2");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 9, 10, "ple_t3"), wt[3], "ple_m3"), "ple_a3");
            h = o.add(h, o.add(gv, o.silu(acc, "ple_csilu"), "ple_pout"), "ple_hout");
        }

        const std::string lp = "L" + std::to_string(layer) + ".";
        const std::string tp = "l" + std::to_string(layer) + "_";

        const auto ahc_n = win(lp + "ahc.norm", DType::BF16, {HCH}, lp + "ahc.norm");
        const auto ahc_dw = win(lp + "ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH}, lp + "ahc.down_inj.w");
        const auto ahc_ds = win(lp + "ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C}, lp + "ahc.down_inj.s");
        const auto ahc_uw = win(lp + "ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank}, lp + "ahc.up.w");
        const auto ahc_us = win(lp + "ahc.up.s", DType::F32, {HCH}, lp + "ahc.up.s");
        const auto ahc = build_gated_residual_pre_fp8_1(o, cfg_, h, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, tp + "ahc");

        TensorId h_mid = kNoTensor;
        if (!cfg_.is_qsa[layer]) {
            const auto conv_in = g.input(lp + "conv_in", DType::BF16, {3, CD});
            const auto conv_out = g.input(lp + "conv_out", DType::BF16, {3, CD});
            const auto ssm_in = g.input(lp + "ssm_in", DType::F32, {1, HV, DV, DK});
            const auto qkvzba_w = win(lp + "gdn.qkvzba.w", DType::F8, {CD + VD + 2 * HV, H}, lp + "gdn.qkvzba.w");
            const auto qkvzba_s = win(lp + "gdn.qkvzba.s", DType::F32, {CD + VD + 2 * HV}, lp + "gdn.qkvzba.s");
            const auto conv_w = win(lp + "gdn.conv", DType::BF16, {4, CD}, lp + "gdn.conv");
            const auto a_log = win(lp + "gdn.a_log", DType::F32, {HV}, lp + "gdn.a_log");
            const auto dt_bias = win(lp + "gdn.dt_bias", DType::F32, {HV}, lp + "gdn.dt_bias");
            const auto gdn_nw = win(lp + "gdn.norm", DType::BF16, {DV}, lp + "gdn.norm");
            const auto gdn_ow = win(lp + "gdn.out.w", DType::F8, {H, VD}, lp + "gdn.out.w");
            const auto gdn_os = win(lp + "gdn.out.s", DType::F32, {H}, lp + "gdn.out.s");

            auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, tp + "mxq");
            const auto qkvzba = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvzba_w, qkvzba_s, tp + "qkvzba");
            const auto sp = o.split(qkvzba, 1, {CD, VD, HV, HV}, tp + "qsp");

            const auto qkv_act1 = o.temp(tp + "qkv_act1", DType::BF16, {CD});
            g.op("fn_gdn_conv1d_silu_1_bf16_gaudi2",
                 {conv_in, o.reshape(sp[0], {CD}, tp + "qkv1"), conv_w}, {qkv_act1, conv_out});
            const auto qkv_act = o.reshape(qkv_act1, {1, CD}, tp + "qkv_act");

            const auto b_f32 = o.cast(sp[2], DType::F32, tp + "bf");
            const auto a_f32 = o.cast(sp[3], DType::F32, tp + "af");
            const auto beta_b = o.cast(o.sigmoid(b_f32, tp + "beta"), DType::BF16, tp + "betab");
            const auto neg_a = o.mul(o.constant(-1.0f, {1}, tp + "m1", DType::F32), o.unary("exp", a_log, tp + "ea"), tp + "na");
            const auto decay = o.unary("exp", o.mul(neg_a, o.unary("softplus", o.add(a_f32, dt_bias, tp + "adt"), tp + "sp"), tp + "glog"), tp + "dec");

            const auto core_b = o.temp(tp + "core_b", DType::BF16, {1, HV, DV});
            g.op("flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
                 {ssm_in, qkv_act, decay, beta_b, zero_i}, {core_b});

            const auto gated2 = o.temp(tp + "gated2", DType::BF16, {HV, DV});
            g.op("fn_gdn_norm_gate_bf16_gaudi2",
                 {o.reshape(core_b, {HV, DV}, tp + "core2"), gdn_nw, o.reshape(sp[1], {HV, DV}, tp + "z2")}, {gated2});
            auto [gd_f8, gd_s] = quantize_row_fast(g, o, o.reshape(gated2, {1, VD}, tp + "gated"), tp + "gdq");
            const auto gdn_out = fp8_gemm_fast(g, o, gd_f8, gd_s, gdn_ow, gdn_os, tp + "gout");
            h_mid = build_gated_residual_inject(o, cfg_, 1, h, gdn_out, ahc.inj_w, tp + "ainj");
        } else {
            const auto qkvi_w = win(lp + "attn.qkv_idx.w", DType::F8, {qkvi_rows, H}, lp + "attn.qkv_idx.w");
            const auto qkvi_s = win(lp + "attn.qkv_idx.s", DType::F32, {qkvi_rows}, lp + "attn.qkv_idx.s");
            const auto qn_w = win(lp + "attn.qn", DType::BF16, {HD}, lp + "attn.qn");
            const auto kn_w = win(lp + "attn.kn", DType::BF16, {HD}, lp + "attn.kn");
            const auto iqn_w = win(lp + "idx.qn", DType::BF16, {IHD}, lp + "idx.qn");
            const auto o_w = win(lp + "attn.o.w", DType::F8, {H, QD}, lp + "attn.o.w");
            const auto o_s = win(lp + "attn.o.s", DType::F32, {H}, lp + "attn.o.s");

            const auto k_ln_w = g.input(lp + "k_ln_w", DType::F32, {IHD});
            const auto kc = g.input(lp + "k_cache", DType::BF16, {is_sparse ? kv_rows_ : KV_dense, NKV, HD});
            const auto vc = g.input(lp + "v_cache", DType::BF16, {is_sparse ? kv_rows_ : KV_dense, NKV, HD});
            const auto ikc = g.input(lp + "ik_cache", DType::BF16, {kv_rows_, IHD});
            const auto blkc = g.input(lp + "blk_k", DType::BF16, {is_sparse ? B_sparse : max_blk_rows_, IHD});

            auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, tp + "mxq");
            const auto qkvi = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvi_w, qkvi_s, tp + "qkvi");
            const auto sp = o.split(qkvi, 1, {NH * HD * 2, NKV * HD, NKV * HD, INH * IHD, IHD}, tp + "qsp");

            const auto qg = o.split(o.reshape(sp[0], {1, NH, HD * 2}, tp + "qg3"), 2, {HD, HD}, tp + "qgsp");
            const auto q_n = o.rms_norm(qg[0], qn_w, cfg_.eps, true, tp + "qn");
            const auto k_n = o.rms_norm(o.reshape(sp[1], {1, NKV, HD}, tp + "k3"), kn_w, cfg_.eps, true, tp + "kn");
            const auto v_3 = o.reshape(sp[2], {1, NKV, HD}, tp + "v3");
            const auto q_rot = build_partial_rope(o, 1, NH, HD, RD, q_n, cos_row, sin_row, tp + "rq");
            const auto k_rot = build_partial_rope(o, 1, NKV, HD, RD, k_n, cos_row, sin_row, tp + "rk");
            const auto gate = o.reshape(qg[1], {1, QD}, tp + "gf");
            const auto iq_n = o.rms_norm(o.reshape(sp[3], {1, INH, IHD}, tp + "iq3"), iqn_w, cfg_.eps, true, tp + "iqn");
            const auto iq_rot = build_partial_rope(o, 1, INH, IHD, RD, iq_n, cos_row, sin_row, tp + "riq");

            const auto q_sync = o.temp(tp + "qsync", DType::BF16, {1, NH, HD});
            const auto iq_sync = o.temp(tp + "iqsync", DType::BF16, {1, INH, IHD});
            g.op("fn_qsa_cache_write_pool_1_bf16_gaudi2",
                 {q_rot, iq_rot, k_rot, v_3, sp[4], k_ln_w, cos_tab, sin_tab, cur_pos, kc, vc, ikc, blkc},
                 {q_sync, iq_sync});

            TensorId attn_out = kNoTensor;
            if (!is_sparse) {
                const auto q2 = o.reshape(q_sync, {NKV, G, HD}, tp + "q2");
                const auto k2 = o.transpose(kc, {1, 0, 2}, tp + "k2");
                const auto v2 = o.transpose(vc, {1, 0, 2}, tp + "v2");
                const auto scores = o.mul(o.batch_gemm(q2, k2, tp + "qk", false, true, DType::F32),
                                          o.constant(1.0f / std::sqrt(float(HD)), {1}, tp + "sc", DType::F32), tp + "qks");
                const auto sc4 = o.add(o.reshape(scores, {NKV, 1, G, KV_dense}, tp + "sc4"),
                                       o.reshape(qsa_mask, {1, 1, 1, KV_dense}, tp + "m4"), tp + "scm");
                const auto probs = o.reshape(o.cast(o.softmax(sc4, tp + "sm"), DType::BF16, tp + "smb"),
                                             {NKV, G, KV_dense}, tp + "pr");
                attn_out = o.reshape(o.batch_gemm(probs, v2, tp + "av", false, false, DType::BF16), {1, QD}, tp + "aout");
            } else {
                auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq_sync, blkc, cur_pos, 1, B_sparse, INH, IHD, top_k_blk, tp + "didx");
                const auto k_sel = o.temp(tp + "ksel", DType::BF16, {NKV, 2052, HD});
                const auto v_sel = o.temp(tp + "vsel", DType::BF16, {NKV, 2052, HD});
                const auto mask_sel = o.temp(tp + "msel", DType::F32, {1, 2052});
                g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, cur_pos}, {k_sel, v_sel, mask_sel});
                attn_out = build_sparse_attn_from_gathered(o, q_sync, k_sel, v_sel, mask_sel, 1, 2052, NH, NKV, HD, tp + "dsa");
            }

            const auto gated = o.mul(attn_out, o.sigmoid(gate, tp + "gs"), tp + "ag");
            auto [g_f8, g_s] = quantize_row_fast(g, o, gated, tp + "oq");
            const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, tp + "op");
            h_mid = build_gated_residual_inject(o, cfg_, 1, h, proj, ahc.inj_w, tp + "ainj");
        }

        const auto mhc_n = win(lp + "mhc.norm", DType::BF16, {HCH}, lp + "mhc.norm");
        const auto mhc_dw = win(lp + "mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH}, lp + "mhc.down_inj.w");
        const auto mhc_ds = win(lp + "mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C}, lp + "mhc.down_inj.s");
        const auto mhc_uw = win(lp + "mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank}, lp + "mhc.up.w");
        const auto mhc_us = win(lp + "mhc.up.s", DType::F32, {HCH}, lp + "mhc.up.s");
        const auto gate_w = win(lp + "moe.gate", DType::BF16, {cfg_.num_experts, H}, lp + "moe.gate");
        const auto sh_gu_w = win(lp + "moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H}, lp + "moe.sh_gu.w");
        const auto sh_gu_s = win(lp + "moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter}, lp + "moe.sh_gu.s");
        const auto sh_dn_w = win(lp + "moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter}, lp + "moe.sh_dn.w");
        const auto sh_dn_s = win(lp + "moe.sh_dn.s", DType::F32, {H}, lp + "moe.sh_dn.s");
        const auto sh_g_w = win(lp + "moe.sh_gate", DType::BF16, {1, H}, lp + "moe.sh_gate");
        const auto w_gu0 = win(lp + "moe.gu.w0", DType::F8, {E0, 2 * I, H}, lp + "moe.gu.w", 0);
        const auto w_gu1 = win(lp + "moe.gu.w1", DType::F8, {E1, 2 * I, H}, lp + "moe.gu.w", half_gu_bytes);
        const auto s_gu = win(lp + "moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I}, lp + "moe.gu.s");
        const auto w_dn = win(lp + "moe.dn.w", DType::F8, {cfg_.num_experts, H, I}, lp + "moe.dn.w");
        const auto s_dn = win(lp + "moe.dn.s", DType::F32, {cfg_.num_experts, H}, lp + "moe.dn.s");

        const auto mhc = build_gated_residual_pre_fp8_1(o, cfg_, h_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, tp + "mhc");
        const auto rs = build_router_and_shared_nodes_fp8(o, cfg_, 1, mhc.mixed, gate_w,
                                                          sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, tp + "moe");
        const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                                  w_gu0, w_gu1, s_gu, w_dn, s_dn, tp + "tpcmoe");
        h = build_gated_residual_inject(o, cfg_, 1, h_mid, moe_out, mhc.inj_w, tp + "minj");
    }

    if (cfg_.stage == 0) {
        emit_out(g, "hyper_out", h);
    } else {
        const auto mn = win("hc_mixer.norm", DType::BF16, {HCH}, "hc_mixer.norm");
        const auto mdw = win("hc_mixer.down.w", DType::F8, {cfg_.hc_lowrank, HCH}, "hc_mixer.down.w");
        const auto mds = win("hc_mixer.down.s", DType::F32, {cfg_.hc_lowrank}, "hc_mixer.down.s");
        const auto muw = win("hc_mixer.up.w", DType::F8, {HCH, cfg_.hc_lowrank}, "hc_mixer.up.w");
        const auto mus = win("hc_mixer.up.s", DType::F32, {HCH}, "hc_mixer.up.s");
        const auto lm_w = win("lm_head.w", DType::F8, {cfg_.vocab, H}, "lm_head.w");
        const auto lm_s = win("lm_head.s", DType::F32, {cfg_.vocab}, "lm_head.s");
        const auto h_mix = build_gated_residual_pre_fp8_1(o, cfg_, h, mn, mdw, mds, muw, mus, false, "hcm").mixed;
        auto [h_f8, h_s] = quantize_row_fast(g, o, h_mix, "lmq");
        const auto logits = o.cast(fp8_gemm_fast(g, o, h_f8, h_s, lm_w, lm_s, "lm"), DType::F32, "lmf");
        emit_out(g, "logits", o.reshape(logits, {cfg_.vocab}, "lf"));
        emit_out(g, "argmax", o.reshape(o.argmax(logits, "amx"), {1}, "amx1"));
    }

    const std::string key = "fn8c_mega_s" + std::to_string(cfg_.stage) +
                            "_l" + std::to_string(cfg_.layer_start) + "_" + std::to_string(cfg_.layer_end) +
                            "_m" + std::to_string(mode_idx) +
                            "_c" + std::to_string(kv_rows_) + "_r" + std::to_string(rope_rows_);
    slot = g.compile(key);
    return *slot;
}

void FlashNextStage::ensure_mega_cache(int mode_idx) {
    auto& mc = mega_cache_[mode_idx];
    if (mc.ready) return;
    auto& r = get_decode_mega_r(mode_idx);
    mc.addrs.assign(r.tensors().size(), 0);
    mc.gdn_dyn.clear();

    auto set_b = [&](const Binding& b) {
        mc.addrs[r.tensor_index(b.name)] = b.buffer->address() + b.offset;
    };

    const bool has_qsa = !k_cache_.empty();
    const bool has_gdn = !gdn_conv_.empty();
    const bool has_ple = (cfg_.stage == 0 && ple_host_ != nullptr &&
                          cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                          cfg_.ple_layer_idx < int32_t(cfg_.layer_end));
    const bool is_sparse = has_qsa && (mode_idx >= 3);
    const uint64_t half_gu_bytes = uint64_t(cfg_.num_experts / 2) * (2 * cfg_.moe_inter) * cfg_.hidden;

    if (has_gdn) set_b({"zero_i32", &zero_i32_, 0});
    if (has_qsa) {
        set_b({"cos_tab", &cos_tab_, 0});
        set_b({"sin_tab", &sin_tab_, 0});
        mc.cur_pos = r.tensor_index("cur_pos");
        if (!is_sparse) mc.qsa_mask = r.tensor_index("qsa_mask");
    }

    if (cfg_.stage == 0) {
        set_b({"ids", &tok_ids_dev_, 0});
        set_b(w_.bind("embed_tokens", "embed_tokens"));
        set_b({"hyper_out", &hyper_buf_[0], 0});
    } else {
        mc.hyper_in = r.tensor_index("hyper_in");
        set_b({"logits", &logits_dev_, 0});
        set_b({"argmax", &argmax_dev_, 0});
        set_b(w_.bind("hc_mixer.norm", "hc_mixer.norm"));
        set_b(w_.bind("hc_mixer.down.w", "hc_mixer.down.w"));
        set_b(w_.bind("hc_mixer.down.s", "hc_mixer.down.s"));
        set_b(w_.bind("hc_mixer.up.w", "hc_mixer.up.w"));
        set_b(w_.bind("hc_mixer.up.s", "hc_mixer.up.s"));
        set_b(w_.bind("lm_head.w", "lm_head.w"));
        set_b(w_.bind("lm_head.s", "lm_head.s"));
    }

    if (has_ple) {
        const uint32_t pl = uint32_t(cfg_.ple_layer_idx);
        set_b({"ple_emb", &ple_emb_dev_, 0});
        mc.ple_conv_in = r.tensor_index("ple_conv_in");
        mc.ple_conv_out = r.tensor_index("ple_conv_out");
        set_b(w_.bind("ple.key_proj", L(pl, "ple.key_proj")));
        set_b(w_.bind("ple.value_proj", L(pl, "ple.value_proj")));
        set_b(w_.bind("ple.norm_key", L(pl, "ple.norm_key")));
        set_b(w_.bind("ple.norm_query", L(pl, "ple.norm_query")));
        set_b(w_.bind("ple.norm_conv", L(pl, "ple.norm_conv")));
        set_b(w_.bind("ple.conv1d", L(pl, "ple.conv1d")));
    }

    for (uint32_t layer = cfg_.layer_start; layer < cfg_.layer_end; ++layer) {
        const std::string lp = "L" + std::to_string(layer) + ".";
        const int slot = layer_slot_[layer - cfg_.layer_start];
        set_b(w_.bind(lp + "ahc.norm", lp + "ahc.norm"));
        set_b(w_.bind(lp + "ahc.down_inj.w", lp + "ahc.down_inj.w"));
        set_b(w_.bind(lp + "ahc.down_inj.s", lp + "ahc.down_inj.s"));
        set_b(w_.bind(lp + "ahc.up.w", lp + "ahc.up.w"));
        set_b(w_.bind(lp + "ahc.up.s", lp + "ahc.up.s"));
        set_b(w_.bind(lp + "mhc.norm", lp + "mhc.norm"));
        set_b(w_.bind(lp + "mhc.down_inj.w", lp + "mhc.down_inj.w"));
        set_b(w_.bind(lp + "mhc.down_inj.s", lp + "mhc.down_inj.s"));
        set_b(w_.bind(lp + "mhc.up.w", lp + "mhc.up.w"));
        set_b(w_.bind(lp + "mhc.up.s", lp + "mhc.up.s"));
        set_b(w_.bind(lp + "moe.gate", lp + "moe.gate"));
        set_b(w_.bind(lp + "moe.sh_gu.w", lp + "moe.sh_gu.w"));
        set_b(w_.bind(lp + "moe.sh_gu.s", lp + "moe.sh_gu.s"));
        set_b(w_.bind(lp + "moe.sh_dn.w", lp + "moe.sh_dn.w"));
        set_b(w_.bind(lp + "moe.sh_dn.s", lp + "moe.sh_dn.s"));
        set_b(w_.bind(lp + "moe.sh_gate", lp + "moe.sh_gate"));
        set_b(w_.bind_slice(lp + "moe.gu.w0", lp + "moe.gu.w", 0));
        set_b(w_.bind_slice(lp + "moe.gu.w1", lp + "moe.gu.w", half_gu_bytes));
        set_b(w_.bind(lp + "moe.gu.s", lp + "moe.gu.s"));
        set_b(w_.bind(lp + "moe.dn.w", lp + "moe.dn.w"));
        set_b(w_.bind(lp + "moe.dn.s", lp + "moe.dn.s"));

        if (!cfg_.is_qsa[layer]) {
            mc.gdn_dyn.push_back({
                slot,
                r.tensor_index(lp + "conv_in"),
                r.tensor_index(lp + "conv_out"),
                r.tensor_index(lp + "ssm_in"),
            });
            set_b(w_.bind(lp + "gdn.qkvzba.w", lp + "gdn.qkvzba.w"));
            set_b(w_.bind(lp + "gdn.qkvzba.s", lp + "gdn.qkvzba.s"));
            set_b(w_.bind(lp + "gdn.conv", lp + "gdn.conv"));
            set_b(w_.bind(lp + "gdn.a_log", lp + "gdn.a_log"));
            set_b(w_.bind(lp + "gdn.dt_bias", lp + "gdn.dt_bias"));
            set_b(w_.bind(lp + "gdn.norm", lp + "gdn.norm"));
            set_b(w_.bind(lp + "gdn.out.w", lp + "gdn.out.w"));
            set_b(w_.bind(lp + "gdn.out.s", lp + "gdn.out.s"));
        } else {
            set_b(w_.bind(lp + "attn.qkv_idx.w", lp + "attn.qkv_idx.w"));
            set_b(w_.bind(lp + "attn.qkv_idx.s", lp + "attn.qkv_idx.s"));
            set_b(w_.bind(lp + "attn.qn", lp + "attn.qn"));
            set_b(w_.bind(lp + "attn.kn", lp + "attn.kn"));
            set_b(w_.bind(lp + "idx.qn", lp + "idx.qn"));
            set_b(w_.bind(lp + "attn.o.w", lp + "attn.o.w"));
            set_b(w_.bind(lp + "attn.o.s", lp + "attn.o.s"));
            set_b({lp + "k_ln_w", &qsa_k_ln_w_dev_[slot], 0});
            set_b({lp + "k_cache", &k_cache_[slot], 0});
            set_b({lp + "v_cache", &v_cache_[slot], 0});
            set_b({lp + "ik_cache", &qsa_ik_cache_[slot], 0});
            set_b({lp + "blk_k", &qsa_blk_k_cache_[slot], 0});
        }
    }
    mc.ready = true;
}

void FlashNextStage::run_decode_mega_stage0(uint32_t pos) {
    const int mode_idx = decode_mega_mode_for(pos);
    ensure_mega_cache(mode_idx);
    auto& mc = mega_cache_[mode_idx];
    if (mc.cur_pos != size_t(-1)) {
        mc.addrs[mc.cur_pos] = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    }
    if (mc.qsa_mask != size_t(-1)) {
        const uint32_t KV = kv_bucket_size(mode_idx);
        const uint32_t stride = (mode_idx == 2) ? kQsaMaskStride2 : KV;
        mc.addrs[mc.qsa_mask] = qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * stride * sizeof(float);
    }
    if (mc.ple_conv_in != size_t(-1)) {
        mc.addrs[mc.ple_conv_in] = ple_conv_state_[ple_conv_side_].address();
        mc.addrs[mc.ple_conv_out] = ple_conv_state_[ple_conv_side_ ^ 1].address();
    }
    for (const auto& d : mc.gdn_dyn) {
        mc.addrs[d.conv_in] = (gdn_conv_side_[d.gslot] ? gdn_conv_alt_[d.gslot] : gdn_conv_[d.gslot]).address();
        mc.addrs[d.conv_out] = (gdn_conv_side_[d.gslot] ? gdn_conv_[d.gslot] : gdn_conv_alt_[d.gslot]).address();
        mc.addrs[d.ssm_in] = (gdn_ssm_side_[d.gslot] ? gdn_ssm_alt_[d.gslot] : gdn_ssm_[d.gslot]).address();
    }
    get_decode_mega_r(mode_idx).enqueue_addrs(stream_, mc.addrs);
    if (mc.ple_conv_in != size_t(-1)) ple_conv_side_ ^= 1;
    for (const auto& d : mc.gdn_dyn) gdn_conv_side_[d.gslot] ^= 1;
    cur_hyper_ = 0;
}

void FlashNextStage::run_decode_mega_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t pos) {
    const int mode_idx = decode_mega_mode_for(pos);
    ensure_mega_cache(mode_idx);
    auto& mc = mega_cache_[mode_idx];
    mc.addrs[mc.hyper_in] = p2p_rx_buf.address() + rx_off;
    if (mc.cur_pos != size_t(-1)) {
        mc.addrs[mc.cur_pos] = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    }
    if (mc.qsa_mask != size_t(-1)) {
        const uint32_t KV = kv_bucket_size(mode_idx);
        const uint32_t stride = (mode_idx == 2) ? kQsaMaskStride2 : KV;
        mc.addrs[mc.qsa_mask] = qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * stride * sizeof(float);
    }
    for (const auto& d : mc.gdn_dyn) {
        mc.addrs[d.conv_in] = (gdn_conv_side_[d.gslot] ? gdn_conv_alt_[d.gslot] : gdn_conv_[d.gslot]).address();
        mc.addrs[d.conv_out] = (gdn_conv_side_[d.gslot] ? gdn_conv_[d.gslot] : gdn_conv_alt_[d.gslot]).address();
        mc.addrs[d.ssm_in] = (gdn_ssm_side_[d.gslot] ? gdn_ssm_alt_[d.gslot] : gdn_ssm_[d.gslot]).address();
    }
    get_decode_mega_r(mode_idx).enqueue_addrs(stream_, mc.addrs);
    for (const auto& d : mc.gdn_dyn) gdn_conv_side_[d.gslot] ^= 1;
}

bool FlashNextStage::check_block4_eligible() const {
    if (!cfg_.dense_fp8) return false;
    const uint32_t nl = cfg_.layer_end - cfg_.layer_start;
    if (nl < 4 || (nl % 4) != 0) return false;
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; l += 4) {
        if (cfg_.is_qsa[l] || cfg_.is_qsa[l + 1] || cfg_.is_qsa[l + 2] || !cfg_.is_qsa[l + 3]) return false;
    }
    if (cfg_.stage == 0 && ple_host_ != nullptr &&
        cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) && cfg_.ple_layer_idx < int32_t(cfg_.layer_end)) {
        if (cfg_.ple_layer_idx >= int32_t(cfg_.layer_start + 4)) return false;
    }
    return true;
}

Recipe& FlashNextStage::get_block4_r(int mode_idx, bool with_embed_ple) {
    auto& slot = with_embed_ple ? block4_ple_r_[mode_idx] : block4_std_r_[mode_idx];
    if (slot) return *slot;

    const uint64_t H = cfg_.hidden;
    const uint64_t C = cfg_.hc_count;
    const uint64_t HCH = cfg_.hc_hidden();
    const uint64_t HV = cfg_.lin_v_heads, DV = cfg_.lin_v_dim, DK = cfg_.lin_k_dim;
    const uint64_t CD = cfg_.conv_dim();
    const uint64_t VD = HV * DV;
    const uint64_t NH = cfg_.heads, NKV = cfg_.kv_heads, HD = cfg_.head_dim, RD = cfg_.rotary_dim;
    const uint64_t G = NH / NKV;
    const uint64_t INH = cfg_.idx_heads, IHD = cfg_.idx_head_dim;
    const uint32_t top_k_blk = cfg_.idx_budget / cfg_.idx_compress;
    const uint64_t QD = NH * HD;
    const uint64_t I = cfg_.moe_inter;
    const uint64_t E0 = cfg_.num_experts / 2;
    const uint64_t E1 = cfg_.num_experts - E0;
    const uint64_t SL = cfg_.ple_conv_state_len();
    const uint64_t qkvi_rows = NH * HD * 2 + 2 * NKV * HD + (INH + 1) * IHD;

    const bool is_sparse = (mode_idx >= 3);
    const uint64_t KV_dense = !is_sparse ? kv_bucket_size(mode_idx) : 0;
    const uint64_t B_sparse = is_sparse ? qsa_blk_bucket_size(mode_idx - 3) : 0;
    const int32_t ple_rel = with_embed_ple ? (cfg_.ple_layer_idx - int32_t(cfg_.layer_start)) : -1;

    GraphBuilder g(dev_);
    Ops o(g);

    const auto zero_i = g.input("zero_i32", DType::I32, {1});
    const auto cos_tab = g.input("cos_tab", DType::F32, {rope_rows_, RD / 2});
    const auto sin_tab = g.input("sin_tab", DType::F32, {rope_rows_, RD / 2});
    const auto cur_pos = g.input("cur_pos", DType::I32, {1});
    const auto cos_row = o.gather_rows(cos_tab, cur_pos, "b4_cos");
    const auto sin_row = o.gather_rows(sin_tab, cur_pos, "b4_sin");
    const TensorId qsa_mask = !is_sparse ? g.input("qsa_mask", DType::F32, {1, KV_dense}) : kNoTensor;

    TensorId h = kNoTensor;
    if (with_embed_ple) {
        const auto ids = g.input("ids", DType::I32, {1});
        const auto tbl = g.input("embed_tokens", DType::BF16, {cfg_.vocab, H});
        const auto emb = o.gather_rows(tbl, ids, "b4_emb");
        h = o.concat(std::vector<TensorId>(C, emb), 1, "b4_hrep");
    } else {
        h = g.input("hyper_in", DType::BF16, {1, HCH});
    }

    for (int rel = 0; rel < 4; ++rel) {
        if (with_embed_ple && ple_host_ != nullptr && rel == ple_rel) {
            const auto ple_emb = g.input("ple_emb", DType::BF16, {1, H});
            const auto ple_cin = g.input("ple_conv_in", DType::BF16, {SL, HCH});
            const auto key_w = g.input("ple.key_proj", DType::BF16, {HCH, H});
            const auto val_w = g.input("ple.value_proj", DType::BF16, {H, H});
            const auto nk_w = g.input("ple.norm_key", DType::BF16, {HCH});
            const auto nq_w = g.input("ple.norm_query", DType::BF16, {HCH});
            const auto nc_w = g.input("ple.norm_conv", DType::BF16, {HCH});
            const auto cw = g.input("ple.conv1d", DType::BF16, {4, HCH});

            const auto key = o.reshape(o.group_rms_norm(o.linear_bf16(ple_emb, key_w, "ple_kp"), nk_w, H, cfg_.eps, true, "ple_nk"),
                                       {1, C, H}, "ple_k3");
            const auto val = o.reshape(o.linear_bf16(ple_emb, val_w, "ple_vp"), {1, 1, H}, "ple_v3");
            const auto qry = o.reshape(o.group_rms_norm(h, nq_w, H, cfg_.eps, true, "ple_nq"), {1, C, H}, "ple_q3");
            const auto dot = o.reduce("sum", o.mul(o.cast(key, DType::F32, "ple_kf"), o.cast(qry, DType::F32, "ple_qf"), "ple_kq"), 2, "ple_dot");
            const auto g_raw = o.mul(dot, o.constant(1.0f / std::sqrt(float(H)), {1}, "ple_invs", DType::F32), "ple_gr");
            const auto g_abs = o.unary("abs", g_raw, "ple_ga");
            const auto g_mag = o.unary("sqrt", o.maximum(g_abs, o.constant(1e-6f, {1}, "ple_eps6", DType::F32), "ple_gc"), "ple_gm");
            const auto g_sgn = o.div(g_raw, o.maximum(g_abs, o.constant(1e-30f, {1}, "ple_eps30", DType::F32), "ple_gden"), "ple_gsgn");
            const auto gate = o.cast(o.sigmoid(o.mul(g_mag, g_sgn, "ple_gmul"), "ple_gsig"), DType::BF16, "ple_gb");
            const auto gv = o.reshape(o.mul(gate, val, "ple_gv3"), {1, HCH}, "ple_gv");
            const auto gv_norm = o.group_rms_norm(gv, nc_w, H, cfg_.eps, true, "ple_gvn");
            const auto pad = o.concat({ple_cin, gv_norm}, 0, "ple_pad");
            emit_out(g, "ple_conv_out", o.slice(pad, 0, 1, 1 + SL, "ple_cst"));
            const auto wt = o.split(cw, 0, {1, 1, 1, 1}, "ple_cw");
            TensorId acc = o.mul(o.slice(pad, 0, 0, 1, "ple_t0"), wt[0], "ple_m0");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 3, 4, "ple_t1"), wt[1], "ple_m1"), "ple_a1");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 6, 7, "ple_t2"), wt[2], "ple_m2"), "ple_a2");
            acc = o.add(acc, o.mul(o.slice(pad, 0, 9, 10, "ple_t3"), wt[3], "ple_m3"), "ple_a3");
            h = o.add(h, o.add(gv, o.silu(acc, "ple_csilu"), "ple_pout"), "ple_hout");
        }

        const std::string lp = "b" + std::to_string(rel) + ".";
        const std::string tp = "b" + std::to_string(rel) + "_";

        const auto ahc_n = g.input(lp + "ahc.norm", DType::BF16, {HCH});
        const auto ahc_dw = g.input(lp + "ahc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
        const auto ahc_ds = g.input(lp + "ahc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
        const auto ahc_uw = g.input(lp + "ahc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto ahc_us = g.input(lp + "ahc.up.s", DType::F32, {HCH});
        const auto ahc = build_gated_residual_pre_fp8_1(o, cfg_, h, ahc_n, ahc_dw, ahc_ds, ahc_uw, ahc_us, true, tp + "ahc");

        TensorId h_mid = kNoTensor;
        if (rel < 3) {
            const auto conv_in = g.input(lp + "conv_in", DType::BF16, {3, CD});
            const auto conv_out = g.input(lp + "conv_out", DType::BF16, {3, CD});
            const auto ssm_in = g.input(lp + "ssm_in", DType::F32, {1, HV, DV, DK});
            const auto qkvzba_w = g.input(lp + "gdn.qkvzba.w", DType::F8, {CD + VD + 2 * HV, H});
            const auto qkvzba_s = g.input(lp + "gdn.qkvzba.s", DType::F32, {CD + VD + 2 * HV});
            const auto conv_w = g.input(lp + "gdn.conv", DType::BF16, {4, CD});
            const auto a_log = g.input(lp + "gdn.a_log", DType::F32, {HV});
            const auto dt_bias = g.input(lp + "gdn.dt_bias", DType::F32, {HV});
            const auto gdn_nw = g.input(lp + "gdn.norm", DType::BF16, {DV});
            const auto gdn_ow = g.input(lp + "gdn.out.w", DType::F8, {H, VD});
            const auto gdn_os = g.input(lp + "gdn.out.s", DType::F32, {H});

            auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, tp + "mxq");
            const auto qkvzba = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvzba_w, qkvzba_s, tp + "qkvzba");
            const auto sp = o.split(qkvzba, 1, {CD, VD, HV, HV}, tp + "qsp");

            const auto qkv_act1 = o.temp(tp + "qkv_act1", DType::BF16, {CD});
            g.op("fn_gdn_conv1d_silu_1_bf16_gaudi2",
                 {conv_in, o.reshape(sp[0], {CD}, tp + "qkv1"), conv_w}, {qkv_act1, conv_out});
            const auto qkv_act = o.reshape(qkv_act1, {1, CD}, tp + "qkv_act");

            const auto b_f32 = o.cast(sp[2], DType::F32, tp + "bf");
            const auto a_f32 = o.cast(sp[3], DType::F32, tp + "af");
            const auto beta_b = o.cast(o.sigmoid(b_f32, tp + "beta"), DType::BF16, tp + "betab");
            const auto neg_a = o.mul(o.constant(-1.0f, {1}, tp + "m1", DType::F32), o.unary("exp", a_log, tp + "ea"), tp + "na");
            const auto decay = o.unary("exp", o.mul(neg_a, o.unary("softplus", o.add(a_f32, dt_bias, tp + "adt"), tp + "sp"), tp + "glog"), tp + "dec");

            const auto core_b = o.temp(tp + "core_b", DType::BF16, {1, HV, DV});
            g.op("flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
                 {ssm_in, qkv_act, decay, beta_b, zero_i}, {core_b});

            const auto gated2 = o.temp(tp + "gated2", DType::BF16, {HV, DV});
            g.op("fn_gdn_norm_gate_bf16_gaudi2",
                 {o.reshape(core_b, {HV, DV}, tp + "core2"), gdn_nw, o.reshape(sp[1], {HV, DV}, tp + "z2")}, {gated2});
            auto [gd_f8, gd_s] = quantize_row_fast(g, o, o.reshape(gated2, {1, VD}, tp + "gated"), tp + "gdq");
            const auto gdn_out = fp8_gemm_fast(g, o, gd_f8, gd_s, gdn_ow, gdn_os, tp + "gout");
            h_mid = build_gated_residual_inject(o, cfg_, 1, h, gdn_out, ahc.inj_w, tp + "ainj");
        } else {
            const auto qkvi_w = g.input(lp + "attn.qkv_idx.w", DType::F8, {qkvi_rows, H});
            const auto qkvi_s = g.input(lp + "attn.qkv_idx.s", DType::F32, {qkvi_rows});
            const auto qn_w = g.input(lp + "attn.qn", DType::BF16, {HD});
            const auto kn_w = g.input(lp + "attn.kn", DType::BF16, {HD});
            const auto iqn_w = g.input(lp + "idx.qn", DType::BF16, {IHD});
            const auto o_w = g.input(lp + "attn.o.w", DType::F8, {H, QD});
            const auto o_s = g.input(lp + "attn.o.s", DType::F32, {H});

            const auto k_ln_w = g.input(lp + "k_ln_w", DType::F32, {IHD});
            const auto kc = g.input(lp + "k_cache", DType::BF16, {is_sparse ? kv_rows_ : KV_dense, NKV, HD});
            const auto vc = g.input(lp + "v_cache", DType::BF16, {is_sparse ? kv_rows_ : KV_dense, NKV, HD});
            const auto ikc = g.input(lp + "ik_cache", DType::BF16, {kv_rows_, IHD});
            const auto blkc = g.input(lp + "blk_k", DType::BF16, {is_sparse ? B_sparse : max_blk_rows_, IHD});

            auto [mx_f8, mx_s] = quantize_row_fast(g, o, ahc.mixed, tp + "mxq");
            const auto qkvi = fp8_gemm_fast(g, o, mx_f8, mx_s, qkvi_w, qkvi_s, tp + "qkvi");
            const auto sp = o.split(qkvi, 1, {NH * HD * 2, NKV * HD, NKV * HD, INH * IHD, IHD}, tp + "qsp");

            const auto qg = o.split(o.reshape(sp[0], {1, NH, HD * 2}, tp + "qg3"), 2, {HD, HD}, tp + "qgsp");
            const auto q_n = o.rms_norm(qg[0], qn_w, cfg_.eps, true, tp + "qn");
            const auto k_n = o.rms_norm(o.reshape(sp[1], {1, NKV, HD}, tp + "k3"), kn_w, cfg_.eps, true, tp + "kn");
            const auto v_3 = o.reshape(sp[2], {1, NKV, HD}, tp + "v3");
            const auto q_rot = build_partial_rope(o, 1, NH, HD, RD, q_n, cos_row, sin_row, tp + "rq");
            const auto k_rot = build_partial_rope(o, 1, NKV, HD, RD, k_n, cos_row, sin_row, tp + "rk");
            const auto gate = o.reshape(qg[1], {1, QD}, tp + "gf");
            const auto iq_n = o.rms_norm(o.reshape(sp[3], {1, INH, IHD}, tp + "iq3"), iqn_w, cfg_.eps, true, tp + "iqn");
            const auto iq_rot = build_partial_rope(o, 1, INH, IHD, RD, iq_n, cos_row, sin_row, tp + "riq");

            const auto q_sync = o.temp(tp + "qsync", DType::BF16, {1, NH, HD});
            const auto iq_sync = o.temp(tp + "iqsync", DType::BF16, {1, INH, IHD});
            g.op("fn_qsa_cache_write_pool_1_bf16_gaudi2",
                 {q_rot, iq_rot, k_rot, v_3, sp[4], k_ln_w, cos_tab, sin_tab, cur_pos, kc, vc, ikc, blkc},
                 {q_sync, iq_sync});

            TensorId attn_out = kNoTensor;
            if (!is_sparse) {
                const auto q2 = o.reshape(q_sync, {NKV, G, HD}, tp + "q2");
                const auto k2 = o.transpose(kc, {1, 0, 2}, tp + "k2");
                const auto v2 = o.transpose(vc, {1, 0, 2}, tp + "v2");
                const auto scores = o.mul(o.batch_gemm(q2, k2, tp + "qk", false, true, DType::F32),
                                          o.constant(1.0f / std::sqrt(float(HD)), {1}, tp + "sc", DType::F32), tp + "qks");
                const auto sc4 = o.add(o.reshape(scores, {NKV, 1, G, KV_dense}, tp + "sc4"),
                                       o.reshape(qsa_mask, {1, 1, 1, KV_dense}, tp + "m4"), tp + "scm");
                const auto probs = o.reshape(o.cast(o.softmax(sc4, tp + "sm"), DType::BF16, tp + "smb"),
                                             {NKV, G, KV_dense}, tp + "pr");
                attn_out = o.reshape(o.batch_gemm(probs, v2, tp + "av", false, false, DType::BF16), {1, QD}, tp + "aout");
            } else {
                auto [top_vals, top_ids] = build_qsa_block_topk(g, o, iq_sync, blkc, cur_pos, 1, B_sparse, INH, IHD, top_k_blk, tp + "didx");
                const auto k_sel = o.temp(tp + "ksel", DType::BF16, {NKV, 2052, HD});
                const auto v_sel = o.temp(tp + "vsel", DType::BF16, {NKV, 2052, HD});
                const auto mask_sel = o.temp(tp + "msel", DType::F32, {1, 2052});
                g.op("fn_qsa_gather_blocks_bf16_gaudi2", {kc, vc, top_ids, top_vals, cur_pos}, {k_sel, v_sel, mask_sel});
                attn_out = build_sparse_attn_from_gathered(o, q_sync, k_sel, v_sel, mask_sel, 1, 2052, NH, NKV, HD, tp + "dsa");
            }

            const auto gated = o.mul(attn_out, o.sigmoid(gate, tp + "gs"), tp + "ag");
            auto [g_f8, g_s] = quantize_row_fast(g, o, gated, tp + "oq");
            const auto proj = fp8_gemm_fast(g, o, g_f8, g_s, o_w, o_s, tp + "op");
            h_mid = build_gated_residual_inject(o, cfg_, 1, h, proj, ahc.inj_w, tp + "ainj");
        }

        const auto mhc_n = g.input(lp + "mhc.norm", DType::BF16, {HCH});
        const auto mhc_dw = g.input(lp + "mhc.down_inj.w", DType::F8, {cfg_.hc_lowrank + C, HCH});
        const auto mhc_ds = g.input(lp + "mhc.down_inj.s", DType::F32, {cfg_.hc_lowrank + C});
        const auto mhc_uw = g.input(lp + "mhc.up.w", DType::F8, {HCH, cfg_.hc_lowrank});
        const auto mhc_us = g.input(lp + "mhc.up.s", DType::F32, {HCH});
        const auto gate_w = g.input(lp + "moe.gate", DType::BF16, {cfg_.num_experts, H});
        const auto sh_gu_w = g.input(lp + "moe.sh_gu.w", DType::F8, {2 * cfg_.sh_inter, H});
        const auto sh_gu_s = g.input(lp + "moe.sh_gu.s", DType::F32, {2 * cfg_.sh_inter});
        const auto sh_dn_w = g.input(lp + "moe.sh_dn.w", DType::F8, {H, cfg_.sh_inter});
        const auto sh_dn_s = g.input(lp + "moe.sh_dn.s", DType::F32, {H});
        const auto sh_g_w = g.input(lp + "moe.sh_gate", DType::BF16, {1, H});
        const auto w_gu0 = g.input(lp + "moe.gu.w0", DType::F8, {E0, 2 * I, H});
        const auto w_gu1 = g.input(lp + "moe.gu.w1", DType::F8, {E1, 2 * I, H});
        const auto s_gu = g.input(lp + "moe.gu.s", DType::F32, {cfg_.num_experts, 2 * I});
        const auto w_dn = g.input(lp + "moe.dn.w", DType::F8, {cfg_.num_experts, H, I});
        const auto s_dn = g.input(lp + "moe.dn.s", DType::F32, {cfg_.num_experts, H});

        const auto mhc = build_gated_residual_pre_fp8_1(o, cfg_, h_mid, mhc_n, mhc_dw, mhc_ds, mhc_uw, mhc_us, true, tp + "mhc");
        const auto rs = build_router_and_shared_nodes_fp8(o, cfg_, 1, mhc.mixed, gate_w,
                                                          sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_g_w, tp + "moe");
        const auto moe_out = build_decode_moe_tpc(g, o, cfg_, mhc.mixed, rs.topk_idx, rs.topk_w_f32, rs.shared_out,
                                                  w_gu0, w_gu1, s_gu, w_dn, s_dn, tp + "tpcmoe");
        h = build_gated_residual_inject(o, cfg_, 1, h_mid, moe_out, mhc.inj_w, tp + "minj");
    }

    emit_out(g, "hyper_out", h);
    const std::string key = std::string(with_embed_ple ? "fn8c_blk4ple_m" : "fn8c_blk4std_m") +
                            std::to_string(mode_idx) + "_c" + std::to_string(kv_rows_) + "_r" + std::to_string(rope_rows_);
    slot = g.compile(key);
    return *slot;
}

void FlashNextStage::ensure_block4_cache(int mode_idx) {
    auto& bc = block4_cache_[mode_idx];
    if (bc.ready) return;
    const uint32_t nblk = (cfg_.layer_end - cfg_.layer_start) / 4;
    bc.insts.clear();
    bc.insts.resize(nblk);
    const bool is_sparse = (mode_idx >= 3);
    const uint64_t half_gu_bytes = uint64_t(cfg_.num_experts / 2) * (2 * cfg_.moe_inter) * cfg_.hidden;

    for (uint32_t bi = 0; bi < nblk; ++bi) {
        const bool with_ep = (cfg_.stage == 0 && bi == 0);
        auto& r = get_block4_r(mode_idx, with_ep);
        auto& inst = bc.insts[bi];
        inst.addrs.assign(r.tensors().size(), 0);
        auto set_b = [&](const Binding& b) {
            inst.addrs[r.tensor_index(b.name)] = b.buffer->address() + b.offset;
        };

        set_b({"zero_i32", &zero_i32_, 0});
        set_b({"cos_tab", &cos_tab_, 0});
        set_b({"sin_tab", &sin_tab_, 0});
        inst.cur_pos = r.tensor_index("cur_pos");
        if (!is_sparse) inst.qsa_mask = r.tensor_index("qsa_mask");
        inst.hyper_out = r.tensor_index("hyper_out");

        if (with_ep) {
            set_b({"ids", &tok_ids_dev_, 0});
            set_b(w_.bind("embed_tokens", "embed_tokens"));
            if (ple_host_ != nullptr && cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                cfg_.ple_layer_idx < int32_t(cfg_.layer_start + 4)) {
                const uint32_t pl = uint32_t(cfg_.ple_layer_idx);
                set_b({"ple_emb", &ple_emb_dev_, 0});
                inst.ple_conv_in = r.tensor_index("ple_conv_in");
                inst.ple_conv_out = r.tensor_index("ple_conv_out");
                set_b(w_.bind("ple.key_proj", L(pl, "ple.key_proj")));
                set_b(w_.bind("ple.value_proj", L(pl, "ple.value_proj")));
                set_b(w_.bind("ple.norm_key", L(pl, "ple.norm_key")));
                set_b(w_.bind("ple.norm_query", L(pl, "ple.norm_query")));
                set_b(w_.bind("ple.norm_conv", L(pl, "ple.norm_conv")));
                set_b(w_.bind("ple.conv1d", L(pl, "ple.conv1d")));
            }
        } else {
            inst.hyper_in = r.tensor_index("hyper_in");
        }

        for (int rel = 0; rel < 4; ++rel) {
            const uint32_t layer = cfg_.layer_start + bi * 4 + uint32_t(rel);
            const int slot = layer_slot_[layer - cfg_.layer_start];
            const std::string bp = "b" + std::to_string(rel) + ".";
            const std::string wp = "L" + std::to_string(layer) + ".";

            set_b(w_.bind(bp + "ahc.norm", wp + "ahc.norm"));
            set_b(w_.bind(bp + "ahc.down_inj.w", wp + "ahc.down_inj.w"));
            set_b(w_.bind(bp + "ahc.down_inj.s", wp + "ahc.down_inj.s"));
            set_b(w_.bind(bp + "ahc.up.w", wp + "ahc.up.w"));
            set_b(w_.bind(bp + "ahc.up.s", wp + "ahc.up.s"));
            set_b(w_.bind(bp + "mhc.norm", wp + "mhc.norm"));
            set_b(w_.bind(bp + "mhc.down_inj.w", wp + "mhc.down_inj.w"));
            set_b(w_.bind(bp + "mhc.down_inj.s", wp + "mhc.down_inj.s"));
            set_b(w_.bind(bp + "mhc.up.w", wp + "mhc.up.w"));
            set_b(w_.bind(bp + "mhc.up.s", wp + "mhc.up.s"));
            set_b(w_.bind(bp + "moe.gate", wp + "moe.gate"));
            set_b(w_.bind(bp + "moe.sh_gu.w", wp + "moe.sh_gu.w"));
            set_b(w_.bind(bp + "moe.sh_gu.s", wp + "moe.sh_gu.s"));
            set_b(w_.bind(bp + "moe.sh_dn.w", wp + "moe.sh_dn.w"));
            set_b(w_.bind(bp + "moe.sh_dn.s", wp + "moe.sh_dn.s"));
            set_b(w_.bind(bp + "moe.sh_gate", wp + "moe.sh_gate"));
            set_b(w_.bind_slice(bp + "moe.gu.w0", wp + "moe.gu.w", 0));
            set_b(w_.bind_slice(bp + "moe.gu.w1", wp + "moe.gu.w", half_gu_bytes));
            set_b(w_.bind(bp + "moe.gu.s", wp + "moe.gu.s"));
            set_b(w_.bind(bp + "moe.dn.w", wp + "moe.dn.w"));
            set_b(w_.bind(bp + "moe.dn.s", wp + "moe.dn.s"));

            if (rel < 3) {
                inst.gdn_dyn.push_back({
                    slot,
                    r.tensor_index(bp + "conv_in"),
                    r.tensor_index(bp + "conv_out"),
                    r.tensor_index(bp + "ssm_in"),
                });
                set_b(w_.bind(bp + "gdn.qkvzba.w", wp + "gdn.qkvzba.w"));
                set_b(w_.bind(bp + "gdn.qkvzba.s", wp + "gdn.qkvzba.s"));
                set_b(w_.bind(bp + "gdn.conv", wp + "gdn.conv"));
                set_b(w_.bind(bp + "gdn.a_log", wp + "gdn.a_log"));
                set_b(w_.bind(bp + "gdn.dt_bias", wp + "gdn.dt_bias"));
                set_b(w_.bind(bp + "gdn.norm", wp + "gdn.norm"));
                set_b(w_.bind(bp + "gdn.out.w", wp + "gdn.out.w"));
                set_b(w_.bind(bp + "gdn.out.s", wp + "gdn.out.s"));
            } else {
                set_b(w_.bind(bp + "attn.qkv_idx.w", wp + "attn.qkv_idx.w"));
                set_b(w_.bind(bp + "attn.qkv_idx.s", wp + "attn.qkv_idx.s"));
                set_b(w_.bind(bp + "attn.qn", wp + "attn.qn"));
                set_b(w_.bind(bp + "attn.kn", wp + "attn.kn"));
                set_b(w_.bind(bp + "idx.qn", wp + "idx.qn"));
                set_b(w_.bind(bp + "attn.o.w", wp + "attn.o.w"));
                set_b(w_.bind(bp + "attn.o.s", wp + "attn.o.s"));
                set_b({bp + "k_ln_w", &qsa_k_ln_w_dev_[slot], 0});
                set_b({bp + "k_cache", &k_cache_[slot], 0});
                set_b({bp + "v_cache", &v_cache_[slot], 0});
                set_b({bp + "ik_cache", &qsa_ik_cache_[slot], 0});
                set_b({bp + "blk_k", &qsa_blk_k_cache_[slot], 0});
            }
        }
    }
    bc.ready = true;
}

void FlashNextStage::run_decode_block4_stage0(uint32_t pos) {
    const int mode_idx = decode_mega_mode_for(pos);
    ensure_block4_cache(mode_idx);
    auto& bc = block4_cache_[mode_idx];
    const uint64_t pos_addr = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    const uint64_t mask_addr = (mode_idx < 3)
        ? (qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * ((mode_idx == 2) ? kQsaMaskStride2 : kv_bucket_size(mode_idx)) * sizeof(float))
        : 0ULL;

    cur_hyper_ = 0;
    for (size_t bi = 0; bi < bc.insts.size(); ++bi) {
        auto& inst = bc.insts[bi];
        const int next_h = (bi == 0) ? 0 : (cur_hyper_ ^ 1);
        if (bi > 0) inst.addrs[inst.hyper_in] = hyper_buf_[cur_hyper_].address();
        inst.addrs[inst.hyper_out] = hyper_buf_[next_h].address();
        inst.addrs[inst.cur_pos] = pos_addr;
        if (inst.qsa_mask != size_t(-1)) inst.addrs[inst.qsa_mask] = mask_addr;
        if (inst.ple_conv_in != size_t(-1)) {
            inst.addrs[inst.ple_conv_in] = ple_conv_state_[ple_conv_side_].address();
            inst.addrs[inst.ple_conv_out] = ple_conv_state_[ple_conv_side_ ^ 1].address();
        }
        for (const auto& d : inst.gdn_dyn) {
            inst.addrs[d.conv_in] = (gdn_conv_side_[d.gslot] ? gdn_conv_alt_[d.gslot] : gdn_conv_[d.gslot]).address();
            inst.addrs[d.conv_out] = (gdn_conv_side_[d.gslot] ? gdn_conv_[d.gslot] : gdn_conv_alt_[d.gslot]).address();
            inst.addrs[d.ssm_in] = (gdn_ssm_side_[d.gslot] ? gdn_ssm_alt_[d.gslot] : gdn_ssm_[d.gslot]).address();
        }
        get_block4_r(mode_idx, bi == 0).enqueue_addrs(stream_, inst.addrs);
        if (inst.ple_conv_in != size_t(-1)) ple_conv_side_ ^= 1;
        for (const auto& d : inst.gdn_dyn) gdn_conv_side_[d.gslot] ^= 1;
        cur_hyper_ = next_h;
    }
}

void FlashNextStage::run_decode_block4_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t pos) {
    const int mode_idx = decode_mega_mode_for(pos);
    ensure_block4_cache(mode_idx);
    auto& bc = block4_cache_[mode_idx];
    const uint64_t pos_addr = pos_table_dev_.address() + uint64_t(pos) * 128ULL;
    const uint64_t mask_addr = (mode_idx < 3)
        ? (qsa_dec_mask_[mode_idx].address() + uint64_t(pos) * ((mode_idx == 2) ? kQsaMaskStride2 : kv_bucket_size(mode_idx)) * sizeof(float))
        : 0ULL;

    cur_hyper_ = 0;
    for (size_t bi = 0; bi < bc.insts.size(); ++bi) {
        auto& inst = bc.insts[bi];
        const int next_h = (bi == 0) ? 0 : (cur_hyper_ ^ 1);
        inst.addrs[inst.hyper_in] = (bi == 0) ? (p2p_rx_buf.address() + rx_off) : hyper_buf_[cur_hyper_].address();
        inst.addrs[inst.hyper_out] = hyper_buf_[next_h].address();
        inst.addrs[inst.cur_pos] = pos_addr;
        if (inst.qsa_mask != size_t(-1)) inst.addrs[inst.qsa_mask] = mask_addr;
        for (const auto& d : inst.gdn_dyn) {
            inst.addrs[d.conv_in] = (gdn_conv_side_[d.gslot] ? gdn_conv_alt_[d.gslot] : gdn_conv_[d.gslot]).address();
            inst.addrs[d.conv_out] = (gdn_conv_side_[d.gslot] ? gdn_conv_[d.gslot] : gdn_conv_alt_[d.gslot]).address();
            inst.addrs[d.ssm_in] = (gdn_ssm_side_[d.gslot] ? gdn_ssm_alt_[d.gslot] : gdn_ssm_[d.gslot]).address();
        }
        get_block4_r(mode_idx, false).enqueue_addrs(stream_, inst.addrs);
        for (const auto& d : inst.gdn_dyn) gdn_conv_side_[d.gslot] ^= 1;
        cur_hyper_ = next_h;
    }
}


void FlashNextStage::run_gdn_decode(uint32_t layer, const DeviceBuffer* rx_in, uint64_t rx_off) {
    if (!fast_decode_ready_) build_fast_decode_tables();
    const int gslot = layer_slot_[layer - cfg_.layer_start];
    auto& conv_src = gdn_conv_side_[gslot] ? gdn_conv_alt_[gslot] : gdn_conv_[gslot];
    auto& conv_dst = gdn_conv_side_[gslot] ? gdn_conv_[gslot] : gdn_conv_alt_[gslot];
    auto& ssm_src = gdn_ssm_side_[gslot] ? gdn_ssm_alt_[gslot] : gdn_ssm_[gslot];
    const int next_h = cur_hyper_ ^ 1;
    auto& addrs = gdn_dec_addrs_[gslot];
    addrs[gdn_dec_slots_.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
    addrs[gdn_dec_slots_.hyper_out] = hyper_buf_[next_h].address();
    addrs[gdn_dec_slots_.conv_in] = conv_src.address();
    addrs[gdn_dec_slots_.conv_out] = conv_dst.address();
    addrs[gdn_dec_slots_.ssm_in] = ssm_src.address();
    get_gdn_decode_full_r().enqueue_addrs(stream_, addrs);
    gdn_conv_side_[gslot] ^= 1;
    cur_hyper_ = next_h;
}

void FlashNextStage::run_gdn_prefill(uint32_t layer, uint32_t S, uint32_t valid_len,
                                     const DeviceBuffer* rx_in, uint64_t rx_off) {
    const int s_idx = prefill_s_idx(S);
    const int gslot = layer_slot_[layer - cfg_.layer_start];
    auto& conv_src = gdn_conv_side_[gslot] ? gdn_conv_alt_[gslot] : gdn_conv_[gslot];
    auto& conv_dst = gdn_conv_side_[gslot] ? gdn_conv_[gslot] : gdn_conv_alt_[gslot];
    auto& ssm_src = gdn_ssm_side_[gslot] ? gdn_ssm_alt_[gslot] : gdn_ssm_[gslot];
    auto& ssm_dst = gdn_ssm_side_[gslot] ? gdn_ssm_[gslot] : gdn_ssm_alt_[gslot];

    std::vector<Binding> b = {
        {"hyper_in", rx_in ? rx_in : &hyper_buf_[cur_hyper_], rx_in ? rx_off : 0},
        {"conv_in", &conv_src, 0},
        (S == kMidChunk64) ? Binding{"conv_pad", &gdn_conv_pad_dev_, 0} : Binding{"conv_out", &conv_dst, 0},
        {"ssm_in", &ssm_src, 0},
        {"ssm_out", &ssm_dst, 0},
        {"hyper_mid", &hyper_mid_, 0},
        {"mlp_in", &mlp_in_, 0},
        {"inj_w_mlp", &inj_w_mlp_, 0},
        {"shared_out", &shared_out_, 0},
        {"topk_w", &topk_w_dev_, 0},
        {"topk_idx", &topk_idx_dev_, 0},
        w_.bind("ahc.norm", L(layer, "ahc.norm")),
        w_.bind("gdn.conv", L(layer, "gdn.conv")),
        w_.bind("gdn.a_log", L(layer, "gdn.a_log")),
        w_.bind("gdn.dt_bias", L(layer, "gdn.dt_bias")),
        w_.bind("gdn.norm", L(layer, "gdn.norm")),
        w_.bind("mhc.norm", L(layer, "mhc.norm")),
        w_.bind("moe.gate", L(layer, "moe.gate")),
        w_.bind("moe.sh_gate", L(layer, "moe.sh_gate")),
    };
    if (cfg_.dense_fp8_selective) {
        b.push_back(w_.bind("ahc.down_inj", L(layer, "ahc.down_inj")));
        b.push_back(w_.bind("ahc.up", L(layer, "ahc.up")));
        b.push_back(w_.bind("gdn.qkvzba.w", L(layer, "gdn.qkvzba.w")));
        b.push_back(w_.bind("gdn.qkvzba.s", L(layer, "gdn.qkvzba.s")));
        b.push_back(w_.bind("gdn.out.w", L(layer, "gdn.out.w")));
        b.push_back(w_.bind("gdn.out.s", L(layer, "gdn.out.s")));
        b.push_back(w_.bind("mhc.down_inj", L(layer, "mhc.down_inj")));
        b.push_back(w_.bind("mhc.up", L(layer, "mhc.up")));
        b.push_back(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
        b.push_back(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
    } else if (cfg_.dense_fp8) {
        b.push_back(w_.bind("ahc.down_inj.w", L(layer, "ahc.down_inj.w")));
        b.push_back(w_.bind("ahc.down_inj.s", L(layer, "ahc.down_inj.s")));
        b.push_back(w_.bind("ahc.up.w", L(layer, "ahc.up.w")));
        b.push_back(w_.bind("ahc.up.s", L(layer, "ahc.up.s")));
        b.push_back(w_.bind("gdn.qkvzba.w", L(layer, "gdn.qkvzba.w")));
        b.push_back(w_.bind("gdn.qkvzba.s", L(layer, "gdn.qkvzba.s")));
        b.push_back(w_.bind("gdn.out.w", L(layer, "gdn.out.w")));
        b.push_back(w_.bind("gdn.out.s", L(layer, "gdn.out.s")));
        b.push_back(w_.bind("mhc.down_inj.w", L(layer, "mhc.down_inj.w")));
        b.push_back(w_.bind("mhc.down_inj.s", L(layer, "mhc.down_inj.s")));
        b.push_back(w_.bind("mhc.up.w", L(layer, "mhc.up.w")));
        b.push_back(w_.bind("mhc.up.s", L(layer, "mhc.up.s")));
        b.push_back(w_.bind("moe.sh_gu.w", L(layer, "moe.sh_gu.w")));
        b.push_back(w_.bind("moe.sh_gu.s", L(layer, "moe.sh_gu.s")));
        b.push_back(w_.bind("moe.sh_dn.w", L(layer, "moe.sh_dn.w")));
        b.push_back(w_.bind("moe.sh_dn.s", L(layer, "moe.sh_dn.s")));
    } else {
        b.push_back(w_.bind("ahc.down", L(layer, "ahc.down")));
        b.push_back(w_.bind("ahc.up", L(layer, "ahc.up")));
        b.push_back(w_.bind("ahc.inj", L(layer, "ahc.inj")));
        b.push_back(w_.bind("gdn.qkvz", L(layer, "gdn.qkvz")));
        b.push_back(w_.bind("gdn.ba", L(layer, "gdn.ba")));
        b.push_back(w_.bind("gdn.out", L(layer, "gdn.out")));
        b.push_back(w_.bind("mhc.down", L(layer, "mhc.down")));
        b.push_back(w_.bind("mhc.up", L(layer, "mhc.up")));
        b.push_back(w_.bind("mhc.inj", L(layer, "mhc.inj")));
        b.push_back(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
        b.push_back(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
    }
    if (S == kMidChunk64) {
        b.push_back({"valid_mask", &gdn_valid_mask_dev_, uint64_t(valid_len) * 64ULL * sizeof(float)});
    }
    for (const auto& [nm, buf] : gdn_c64_) b.push_back({"c_" + nm, &buf, 0});
    get_gdn_pre_r(s_idx).enqueue(stream_, b);
    if (S == kMidChunk64) {
        const uint64_t row_bytes = uint64_t(cfg_.conv_dim()) * 2ULL;
        stream_.copy(gdn_conv_pad_dev_, uint64_t(valid_len) * row_bytes, conv_dst, 0, 3ULL * row_bytes);
    }
    gdn_conv_side_[gslot] ^= 1;
    gdn_ssm_side_[gslot] ^= 1;
}

void FlashNextStage::run_qsa_layer(uint32_t layer, uint32_t S, uint32_t pos,
                                   const DeviceBuffer* rx_in, uint64_t rx_off) {
    if (S == 1) {
        run_qsa_decode_full(layer, pos, rx_in, rx_off);
        return;
    }
    const int cidx = chunk_idx(S);
    const int qslot = layer_slot_[layer - cfg_.layer_start];
    const uint64_t R2 = cfg_.rotary_dim / 2;
    const uint64_t rope_off = uint64_t(pos) * R2 * sizeof(float);
    const uint64_t kv_row_bytes = uint64_t(cfg_.kv_heads) * cfg_.head_dim * 2;
    const uint64_t ik_row_bytes = uint64_t(cfg_.idx_head_dim) * 2;
    const uint64_t kv_off = uint64_t(pos) * kv_row_bytes;
    const uint64_t ik_off = uint64_t(pos) * ik_row_bytes;

    // Zero-copy direct-to-cache K/V/IK writes (1024B & 256B aligned -> eliminates 3 DMAs/layer!)
    if (S == 1) {
        if (!fast_decode_ready_) build_fast_decode_tables();
        auto& addrs = qsa_qkv1_addrs_[qslot];
        addrs[qsa_qkv1_slots_.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
        addrs[qsa_qkv1_slots_.cos] = cos_tab_.address() + rope_off;
        addrs[qsa_qkv1_slots_.sin] = sin_tab_.address() + rope_off;
        addrs[qsa_qkv1_slots_.k_out] = k_cache_[qslot].address() + kv_off;
        addrs[qsa_qkv1_slots_.v_out] = v_cache_[qslot].address() + kv_off;
        addrs[qsa_qkv1_slots_.ik_out] = qsa_ik_cache_[qslot].address() + ik_off;
        get_qsa_qkv_r(0).enqueue_addrs(stream_, addrs);
    } else {
        std::vector<Binding> qb = {
            {"hyper_in", rx_in ? rx_in : &hyper_buf_[cur_hyper_], rx_in ? rx_off : 0},
            {"cos", &cos_tab_, rope_off},
            {"sin", &sin_tab_, rope_off},
            {"inj_w", &qsa_inj_w_, 0},
            {"q_out", &qsa_q_, 0},
            {"k_out", &k_cache_[qslot], kv_off},
            {"v_out", &v_cache_[qslot], kv_off},
            {"gate_out", &qsa_gate_, 0},
            {"iq_out", &qsa_iq_, 0},
            {"ik_out", &qsa_ik_cache_[qslot], ik_off},
            w_.bind("ahc.norm", L(layer, "ahc.norm")),
            w_.bind("attn.qn", L(layer, "attn.qn")),
            w_.bind("attn.kn", L(layer, "attn.kn")),
            w_.bind("idx.qn", L(layer, "idx.qn")),
        };
        if (cfg_.dense_fp8_selective) {
            qb.push_back(w_.bind("ahc.down_inj", L(layer, "ahc.down_inj")));
            qb.push_back(w_.bind("ahc.up", L(layer, "ahc.up")));
            qb.push_back(w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")));
            qb.push_back(w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")));
        } else if (cfg_.dense_fp8) {
            qb.push_back(w_.bind("ahc.down_inj.w", L(layer, "ahc.down_inj.w")));
            qb.push_back(w_.bind("ahc.down_inj.s", L(layer, "ahc.down_inj.s")));
            qb.push_back(w_.bind("ahc.up.w", L(layer, "ahc.up.w")));
            qb.push_back(w_.bind("ahc.up.s", L(layer, "ahc.up.s")));
            qb.push_back(w_.bind("attn.qkv_idx.w", L(layer, "attn.qkv_idx.w")));
            qb.push_back(w_.bind("attn.qkv_idx.s", L(layer, "attn.qkv_idx.s")));
        } else {
            qb.push_back(w_.bind("ahc.down", L(layer, "ahc.down")));
            qb.push_back(w_.bind("ahc.up", L(layer, "ahc.up")));
            qb.push_back(w_.bind("ahc.inj", L(layer, "ahc.inj")));
            qb.push_back(w_.bind("attn.qkv", L(layer, "attn.qkv")));
            qb.push_back(w_.bind("idx.qk", L(layer, "idx.qk")));
        }
        get_qsa_qkv_r(cidx).enqueue(stream_, qb);
    }

    if (S == 1) {
        if (((pos + 1u) & 3u) == 0) {
            const uint32_t base_p = pos - 3u;
            get_qsa_pool_blocks_r(0).enqueue(stream_, {
                {"ik_in", &qsa_ik_cache_[qslot], uint64_t(base_p) * ik_row_bytes},
                {"k_ln_w", &qsa_k_ln_w_dev_[qslot], 0},
                {"cos_tab", &cos_tab_, 0},
                {"sin_tab", &sin_tab_, 0},
                {"base_pos", &pos_table_dev_, uint64_t(base_p) * 128ULL},
                {"blk_out", &qsa_blk_k_cache_[qslot], uint64_t(base_p / 4u) * ik_row_bytes},
            });
        }
    } else {
        get_qsa_pool_blocks_r(cidx).enqueue(stream_, {
            {"ik_in", &qsa_ik_cache_[qslot], ik_off},
            {"k_ln_w", &qsa_k_ln_w_dev_[qslot], 0},
            {"cos_tab", &cos_tab_, 0},
            {"sin_tab", &sin_tab_, 0},
            {"base_pos", &pos_table_dev_, uint64_t(pos) * 128ULL},
            {"blk_out", &qsa_blk_k_cache_[qslot], uint64_t(pos / 4u) * ik_row_bytes},
        });
    }

    const uint32_t total_len = pos + S;
    const bool need_sparse = (total_len > cfg_.idx_budget + cfg_.idx_compress - 1);

    if (!need_sparse) {
        if (S == 1) {
            const int bidx = kv_bucket_for(total_len);
            const uint32_t KV = kv_bucket_size(bidx);
            const uint32_t stride = (bidx == 2) ? kQsaMaskStride2 : KV;
            get_qsa_attn_1_r(bidx).enqueue(stream_, {
                {"q", &qsa_q_, 0},
                {"k", &k_cache_[qslot], 0},
                {"v", &v_cache_[qslot], 0},
                {"mask", &qsa_dec_mask_[bidx], uint64_t(pos) * stride * sizeof(float)},
                {"attn_out", &qsa_attn_out_, 0},
            });
        } else {
            const int s_idx = prefill_s_idx(S);
            const int dbidx = dense_prefill_kv_for(total_len);
            const uint32_t KV = dense_prefill_kv_size(dbidx);
            get_qsa_dense_sdpa_r(s_idx, dbidx).enqueue(stream_, {
                {"q", &qsa_q_, 0},
                {"k", &k_cache_[qslot], 0},
                {"v", &v_cache_[qslot], 0},
                {"mask", &qsa_dense_mask_bf16_[dbidx], uint64_t(pos) * KV * 2ULL},
                {"attn_out", &qsa_attn_out_, 0},
            });
        }
    } else {
        const int blk_bidx = qsa_blk_bucket_for(total_len);
        if (S == 1) {
            get_qsa_dec_sparse_r(blk_bidx).enqueue(stream_, {
                {"q", &qsa_q_, 0},
                {"k_cache", &k_cache_[qslot], 0},
                {"v_cache", &v_cache_[qslot], 0},
                {"iq", &qsa_iq_, 0},
                {"blk_k", &qsa_blk_k_cache_[qslot], 0},
                {"start_pos", &pos_table_dev_, uint64_t(pos) * 128ULL},
                {"attn_out", &qsa_attn_out_, 0},
            });
        } else {
            const int s_idx = prefill_s_idx(S);
            if (blk_bidx <= 3) {
                get_qsa_sparse_sdpa_r(s_idx, blk_bidx).enqueue(stream_, {
                    {"q", &qsa_q_, 0},
                    {"k_cache", &k_cache_[qslot], 0},
                    {"v_cache", &v_cache_[qslot], 0},
                    {"iq", &qsa_iq_, 0},
                    {"blk_k", &qsa_blk_k_cache_[qslot], 0},
                    {"start_pos", &pos_table_dev_, uint64_t(pos) * 128ULL},
                    {"attn_out", &qsa_attn_out_, 0},
                });
            } else {
                get_qsa_idx_topk_r(s_idx, blk_bidx).enqueue(stream_, {
                    {"iq", &qsa_iq_, 0},
                    {"blk_k", &qsa_blk_k_cache_[qslot], 0},
                    {"start_pos", &pos_table_dev_, uint64_t(pos) * 128ULL},
                    {"top_ids", &qsa_top_ids_, 0},
                    {"top_vals", &qsa_top_vals_, 0},
                });
                const uint64_t q_row_bytes = uint64_t(cfg_.heads) * cfg_.head_dim * 2ULL;
                const uint64_t top_row_bytes = 512ULL * 4ULL;
                for (uint32_t r0 = 0; r0 < S; r0 += kSparseBatchR) {
                    get_qsa_gather_sparse_attn_r16(blk_bidx).enqueue(stream_, {
                        {"q", &qsa_q_, uint64_t(r0) * q_row_bytes},
                        {"k_cache", &k_cache_[qslot], 0},
                        {"v_cache", &v_cache_[qslot], 0},
                        {"top_ids", &qsa_top_ids_, uint64_t(r0) * top_row_bytes},
                        {"top_vals", &qsa_top_vals_, uint64_t(r0) * top_row_bytes},
                        {"start_pos", &pos_table_dev_, uint64_t(pos + r0) * 128ULL},
                        {"attn_out", &qsa_attn_out_, uint64_t(r0) * q_row_bytes},
                    });
                }
            }
        }
    }

    if (S == 1) {
        const int next_h = cur_hyper_ ^ 1;
        auto& addrs = qsa_post1_addrs_[qslot];
        addrs[qsa_post1_slots_.hyper_in] = rx_in ? (rx_in->address() + rx_off) : hyper_buf_[cur_hyper_].address();
        addrs[qsa_post1_slots_.hyper_out] = hyper_buf_[next_h].address();
        get_qsa_post_moe_1_r().enqueue_addrs(stream_, addrs);
        cur_hyper_ = next_h;
    } else {
        const int s_idx = prefill_s_idx(S);
        std::vector<Binding> pb = {
            {"hyper_in", rx_in ? rx_in : &hyper_buf_[cur_hyper_], rx_in ? rx_off : 0},
            {"attn_out", &qsa_attn_out_, 0},
            {"gate", &qsa_gate_, 0},
            {"inj_w", &qsa_inj_w_, 0},
            {"hyper_mid", &hyper_mid_, 0},
            {"mlp_in", &mlp_in_, 0},
            {"inj_w_mlp", &inj_w_mlp_, 0},
            {"shared_out", &shared_out_, 0},
            {"topk_w", &topk_w_dev_, 0},
            {"topk_idx", &topk_idx_dev_, 0},
            w_.bind("mhc.norm", L(layer, "mhc.norm")),
            w_.bind("moe.gate", L(layer, "moe.gate")),
            w_.bind("moe.sh_gate", L(layer, "moe.sh_gate")),
        };
        if (cfg_.dense_fp8_selective) {
            pb.push_back(w_.bind("attn.o.w", L(layer, "attn.o.w")));
            pb.push_back(w_.bind("attn.o.s", L(layer, "attn.o.s")));
            pb.push_back(w_.bind("mhc.down_inj", L(layer, "mhc.down_inj")));
            pb.push_back(w_.bind("mhc.up", L(layer, "mhc.up")));
            pb.push_back(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
            pb.push_back(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
        } else if (cfg_.dense_fp8) {
            pb.push_back(w_.bind("attn.o.w", L(layer, "attn.o.w")));
            pb.push_back(w_.bind("attn.o.s", L(layer, "attn.o.s")));
            pb.push_back(w_.bind("mhc.down_inj.w", L(layer, "mhc.down_inj.w")));
            pb.push_back(w_.bind("mhc.down_inj.s", L(layer, "mhc.down_inj.s")));
            pb.push_back(w_.bind("mhc.up.w", L(layer, "mhc.up.w")));
            pb.push_back(w_.bind("mhc.up.s", L(layer, "mhc.up.s")));
            pb.push_back(w_.bind("moe.sh_gu.w", L(layer, "moe.sh_gu.w")));
            pb.push_back(w_.bind("moe.sh_gu.s", L(layer, "moe.sh_gu.s")));
            pb.push_back(w_.bind("moe.sh_dn.w", L(layer, "moe.sh_dn.w")));
            pb.push_back(w_.bind("moe.sh_dn.s", L(layer, "moe.sh_dn.s")));
        } else {
            pb.push_back(w_.bind("attn.o", L(layer, "attn.o")));
            pb.push_back(w_.bind("mhc.down", L(layer, "mhc.down")));
            pb.push_back(w_.bind("mhc.up", L(layer, "mhc.up")));
            pb.push_back(w_.bind("mhc.inj", L(layer, "mhc.inj")));
            pb.push_back(w_.bind("moe.sh_gu", L(layer, "moe.sh_gu")));
            pb.push_back(w_.bind("moe.sh_dn", L(layer, "moe.sh_dn")));
        }
        get_qsa_post_r(s_idx).enqueue(stream_, pb);
    }
}

void FlashNextStage::run_moe_prefill(uint32_t layer, uint32_t S) {
    const int s_idx = prefill_s_idx(S);
    const int dst_h = cur_hyper_ ^ 1;
    std::vector<Binding> b = {
        {"hyper_mid", &hyper_mid_, 0},
        {"mlp_in", &mlp_in_, 0},
        {"inj_w_mlp", &inj_w_mlp_, 0},
        {"shared_out", &shared_out_, 0},
        {"topk_idx", &topk_idx_dev_, 0},
        {"topk_w", &topk_w_dev_, 0},
        {"tile_upper", &tile_upper_dev_, 0},
        {"hyper_out", &hyper_buf_[dst_h], 0},
        w_.bind("moe.gu.w", L(layer, "moe.gu.w")),
        w_.bind("moe.gu.s", L(layer, "moe.gu.s")),
        w_.bind("moe.dn.w", L(layer, "moe.dn.w")),
        w_.bind("moe.dn.s", L(layer, "moe.dn.s")),
    };

    get_moe_mme_prefill_r(s_idx).enqueue(stream_, b);
    cur_hyper_ = dst_h;
}

void FlashNextStage::forward_stage0(std::span<const int32_t> input_ids, uint32_t pos, uint32_t padded_S) {
    const uint32_t valid_len = uint32_t(input_ids.size());
    const uint32_t S = padded_S ? padded_S : valid_len;
    const int cidx = chunk_idx(S);

    std::memcpy(host_ids_.data(), input_ids.data(), valid_len * sizeof(int32_t));
    if (S > valid_len) {
        std::memset(host_ids_.as<int32_t>() + valid_len, 0, (S - valid_len) * sizeof(int32_t));
    }
    stream_.upload(host_ids_, 0, tok_ids_dev_, 0, S * sizeof(int32_t));
    cur_hyper_ = 0;

    const bool has_ple = (ple_host_ != nullptr &&
                          cfg_.ple_layer_idx >= int32_t(cfg_.layer_start) &&
                          cfg_.ple_layer_idx < int32_t(cfg_.layer_end));

    static const bool no_mega = std::getenv("G2FN_NO_MEGAGRAPH") != nullptr;
    static const bool full_mega = std::getenv("G2FN_FULL_MEGA") != nullptr;
    static const bool force_block4 = std::getenv("G2FN_BLOCK4") != nullptr;
    if (S == 1 && cfg_.dense_fp8 && !cfg_.dense_fp8_selective && !no_mega && (full_mega || force_block4)) {
        if (has_ple) {
            ple_host_->lookup(input_ids, host_ple_emb_.as<uint16_t>());
            stream_.upload(host_ple_emb_, 0, ple_emb_dev_, 0, uint64_t(cfg_.hidden) * 2ULL);
        }
        if (!full_mega && check_block4_eligible()) {
            run_decode_block4_stage0(pos);
        } else {
            run_decode_mega_stage0(pos);
        }
        return;
    }

    get_embed_r(cidx).enqueue(stream_, {
        {"ids", &tok_ids_dev_, 0},
        w_.bind("embed_tokens", "embed_tokens"),
        {"hyper_out", &hyper_buf_[0], 0},
    });

    static const bool prof = std::getenv("G2FN_PROFILE") != nullptr;
    double t_gdn = 0, t_qsa = 0, t_moe = 0;
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        if (has_ple && int32_t(l) == cfg_.ple_layer_idx) {
            // Overlap CPU PLE lookup with Gaudi2 running embed + layers 0..ple_layer_idx-1!
            ple_host_->lookup(input_ids, host_ple_emb_.as<uint16_t>());
            if (S > valid_len) {
                std::memset(host_ple_emb_.as<uint16_t>() + uint64_t(valid_len) * cfg_.hidden, 0,
                            uint64_t(S - valid_len) * cfg_.hidden * 2ULL);
            }
            stream_.upload(host_ple_emb_, 0, ple_emb_dev_, 0, uint64_t(S) * cfg_.hidden * 2ULL);
            const int next_h = cur_hyper_ ^ 1;
            auto& cin = ple_conv_state_[ple_conv_side_];
            auto& cout = ple_conv_state_[ple_conv_side_ ^ 1];
            get_ple_gpu_r(cidx).enqueue(stream_, {
                {"hyper_in", &hyper_buf_[cur_hyper_], 0},
                {"ple_emb", &ple_emb_dev_, 0},
                {"conv_in", &cin, 0},
                (S == kMidChunk64) ? Binding{"conv_pad", &ple_conv_pad_dev_, 0} : Binding{"conv_out", &cout, 0},
                {"hyper_out", &hyper_buf_[next_h], 0},
                w_.bind("key_proj", L(l, "ple.key_proj")),
                w_.bind("value_proj", L(l, "ple.value_proj")),
                w_.bind("norm_key", L(l, "ple.norm_key")),
                w_.bind("norm_query", L(l, "ple.norm_query")),
                w_.bind("norm_conv", L(l, "ple.norm_conv")),
                w_.bind("conv1d", L(l, "ple.conv1d")),
            });
            if (S == kMidChunk64) {
                const uint64_t hch_bytes = uint64_t(cfg_.hc_hidden()) * 2ULL;
                stream_.copy(ple_conv_pad_dev_, uint64_t(valid_len) * hch_bytes,
                             cout, 0, uint64_t(cfg_.ple_conv_state_len()) * hch_bytes);
            }
            cur_hyper_ = next_h;
            ple_conv_side_ ^= 1;
        }

        if (prof) {
            stream_.synchronize();
            const auto t0 = steady_ns();
            if (cfg_.is_qsa[l]) {
                run_qsa_layer(l, S, pos);
                stream_.synchronize();
                const auto t1 = steady_ns();
                t_qsa += double(t1 - t0) / 1e6;
                if (S > 1) {
                    run_moe_prefill(l, S);
                    stream_.synchronize();
                    t_moe += double(steady_ns() - t1) / 1e6;
                }
            } else {
                if (S == 1) {
                    run_gdn_decode(l);
                    stream_.synchronize();
                    t_gdn += double(steady_ns() - t0) / 1e6;
                } else {
                    run_gdn_prefill(l, S, valid_len);
                    stream_.synchronize();
                    const auto t1 = steady_ns();
                    t_gdn += double(t1 - t0) / 1e6;
                    run_moe_prefill(l, S);
                    stream_.synchronize();
                    t_moe += double(steady_ns() - t1) / 1e6;
                }
            }
        } else {
            if (cfg_.is_qsa[l]) {
                run_qsa_layer(l, S, pos);
                if (S > 1) run_moe_prefill(l, S);
            } else {
                if (S == 1) {
                    run_gdn_decode(l);
                } else {
                    run_gdn_prefill(l, S, valid_len);
                    run_moe_prefill(l, S);
                }
            }
        }
    }
    if (prof) {
        std::fprintf(stderr, "[PROF S0 pos=%u S=%u] gdn=%.2f ms, qsa=%.2f ms, moe=%.2f ms (sum=%.2f ms)\n",
                     pos, S, t_gdn, t_qsa, t_moe, t_gdn + t_qsa + t_moe);
    }
}

int32_t FlashNextStage::forward_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t S, uint32_t pos,
                                       bool compute_head, float* logits_out,
                                       uint32_t valid_len, int32_t save_cp_slot) {
    if (valid_len == 0) valid_len = S;
    cur_hyper_ = 0;

    static const bool no_mega = std::getenv("G2FN_NO_MEGAGRAPH") != nullptr;
    static const bool full_mega = std::getenv("G2FN_FULL_MEGA") != nullptr;
    static const bool force_block4 = std::getenv("G2FN_BLOCK4") != nullptr;
    if (S == 1 && cfg_.dense_fp8 && !cfg_.dense_fp8_selective && !no_mega && (full_mega || force_block4)) {
        if (!full_mega && check_block4_eligible()) {
            run_decode_block4_stage1(p2p_rx_buf, rx_off, pos);
            if (save_cp_slot >= 0) {
                save_checkpoint(uint32_t(save_cp_slot), pos + valid_len);
            }
            if (!compute_head) {
                stream_.synchronize();
                return 0;
            }
            // Fall through to get_stage1_head_r() below (overlapped while Block 5 runs on Gaudi2!)
            goto run_head_label;
        }
        run_decode_mega_stage1(p2p_rx_buf, rx_off, pos);
        if (save_cp_slot >= 0) {
            save_checkpoint(uint32_t(save_cp_slot), pos + valid_len);
        }
        if (!compute_head) {
            stream_.synchronize();
            return 0;
        }
        stream_.download(argmax_dev_, 0, host_argmax_, 0, sizeof(int32_t));
        if (logits_out) {
            stream_.download(logits_dev_, 0, host_logits_, 0, uint64_t(cfg_.vocab) * sizeof(float));
        }
        stream_.synchronize();
        if (logits_out) {
            std::memcpy(logits_out, host_logits_.data(), uint64_t(cfg_.vocab) * sizeof(float));
        }
        return *host_argmax_.as<int32_t>();
    }

    // Zero-copy: first layer reads directly from p2p_rx_buf + rx_off (eliminates 40-80 MiB copy!)
    for (uint32_t l = cfg_.layer_start; l < cfg_.layer_end; ++l) {
        const DeviceBuffer* rx_in = (l == cfg_.layer_start) ? &p2p_rx_buf : nullptr;
        if (cfg_.is_qsa[l]) {
            run_qsa_layer(l, S, pos, rx_in, rx_off);
            if (S > 1) run_moe_prefill(l, S);
        } else {
            if (S == 1) {
                run_gdn_decode(l, rx_in, rx_off);
            } else {
                run_gdn_prefill(l, S, valid_len, rx_in, rx_off);
                run_moe_prefill(l, S);
            }
        }
    }

    if (save_cp_slot >= 0) {
        save_checkpoint(uint32_t(save_cp_slot), pos + valid_len);
    }

    if (!compute_head) {
        stream_.synchronize();
        return 0;
    }

run_head_label:
    const uint64_t last_off = uint64_t(valid_len - 1u) * cfg_.hc_hidden() * 2ULL;
    std::vector<Binding> hb = {
        {"hyper_in", &hyper_buf_[cur_hyper_], last_off},
        {"logits", &logits_dev_, 0},
        {"argmax", &argmax_dev_, 0},
        w_.bind("hc_mixer.norm", "hc_mixer.norm"),
    };
    if (cfg_.dense_fp8_selective) {
        hb.push_back(w_.bind("hc_mixer.down", "hc_mixer.down"));
        hb.push_back(w_.bind("hc_mixer.up", "hc_mixer.up"));
        hb.push_back(w_.bind("lm_head.w", "lm_head.w"));
        hb.push_back(w_.bind("lm_head.s", "lm_head.s"));
    } else if (cfg_.dense_fp8) {
        hb.push_back(w_.bind("hc_mixer.down.w", "hc_mixer.down.w"));
        hb.push_back(w_.bind("hc_mixer.down.s", "hc_mixer.down.s"));
        hb.push_back(w_.bind("hc_mixer.up.w", "hc_mixer.up.w"));
        hb.push_back(w_.bind("hc_mixer.up.s", "hc_mixer.up.s"));
        hb.push_back(w_.bind("lm_head.w", "lm_head.w"));
        hb.push_back(w_.bind("lm_head.s", "lm_head.s"));
    } else {
        hb.push_back(w_.bind("hc_mixer.down", "hc_mixer.down"));
        hb.push_back(w_.bind("hc_mixer.up", "hc_mixer.up"));
        hb.push_back(w_.bind("lm_head", "lm_head"));
    }
    get_stage1_head_r().enqueue(stream_, hb);
    stream_.download(argmax_dev_, 0, host_argmax_, 0, sizeof(int32_t));
    if (logits_out) {
        stream_.download(logits_dev_, 0, host_logits_, 0, uint64_t(cfg_.vocab) * sizeof(float));
    }
    stream_.synchronize();
    if (logits_out) {
        std::memcpy(logits_out, host_logits_.data(), uint64_t(cfg_.vocab) * sizeof(float));
    }
    return *host_argmax_.as<int32_t>();
}

std::unique_ptr<DualCardFlashNext> DualCardFlashNext::launch(const Options& opt) {
    if (opt.pci0 == opt.pci1) throw std::invalid_argument("PP=2 requires two different PCI addresses");
    if (opt.mtp_k < 1 || opt.mtp_k >= FlashNextStage::kMaxVerifyT) {
        throw std::invalid_argument("--mtp-k must be between 1 and " +
                                    std::to_string(FlashNextStage::kMaxVerifyT - 1));
    }
    const bool dynamic = opt.slots > 1 || opt.host_cache_bytes > 0;
    if (!opt.slots || opt.slots > 8) throw std::invalid_argument("PP supports 1–8 sessions");
    if (dynamic && (std::getenv("G2FN_FULL_MEGA") || std::getenv("G2FN_BLOCK4"))) {
        throw std::invalid_argument("Multiple sessions require the fused per-layer decode graphs");
    }
    auto pack0 = std::make_unique<WeightPack>(opt.stage0_pack);
    auto pack1 = std::make_unique<WeightPack>(opt.stage1_pack);
    const auto left = nlohmann::json::parse(pack0->header_json());
    const auto right = nlohmann::json::parse(pack1->header_json());
    const auto cfg0 = FlashNextConfig::from_pack(*pack0);
    const auto cfg1 = FlashNextConfig::from_pack(*pack1);
    if (cfg0.stage != 0 || cfg1.stage != 1 || cfg0.layer_start != 0 ||
        cfg0.layer_end == 0 || cfg0.layer_end != cfg1.layer_start ||
        cfg1.layer_end != cfg0.total_layers || cfg0.total_layers != cfg1.total_layers ||
        cfg0.layer_end >= cfg1.layer_end || cfg0.is_qsa.size() != cfg0.total_layers ||
        left.at("config") != right.at("config") || left.at("layer_types") != right.at("layer_types") ||
        left.at("format") != right.at("format")) {
        throw std::invalid_argument("Invalid or mismatched stage weights for PP=2");
    }
    if (cfg0.vocab == 0 || cfg0.vocab > kMaxVocabLogits) {
        throw std::invalid_argument("Model vocabulary exceeds PP logits buffer");
    }
    if (opt.max_ctx == 0 || opt.max_ctx > left.at("config").value("max_position_embeddings", 262144u)) {
        throw std::invalid_argument("max-ctx must be within the checkpoint context limit");
    }
    if (cfg0.ple_layer_idx >= 0 &&
        (uint32_t(cfg0.ple_layer_idx) >= cfg0.layer_end || opt.ple_meta_json.empty())) {
        throw std::invalid_argument("Checkpoint PLE must be in stage 0 and requires --ple-meta");
    }
    const uint64_t step_bytes = uint64_t(cfg0.hc_hidden()) * sizeof(uint16_t);
    auto p2p = P2PChannel::fork_cluster(step_bytes * FlashNextStage::kPrefillChunk);

    if (p2p->rank() == 1) {
        try {
            Device dev1(opt.pci1);
            Stream stream1(dev1);
            auto info = dev1.info();
            std::fprintf(stderr, "[Rank1 %s] Acquired %s (free %.1f/%.1f GiB)\n",
                         opt.pci1.c_str(), info.name.c_str(),
                         double(info.free_bytes) / (1 << 30), double(info.total_bytes) / (1 << 30));

            auto st = pack1->upload(dev1, stream1);
            std::fprintf(stderr, "[Rank1 %s] Uploaded stage1 pack: %.2f GiB in %.2fs (%.2f GiB/s)\n",
                         opt.pci1.c_str(), st.gib, st.seconds, st.gib_per_s());

            FlashNextStage stage1(dev1, stream1, *pack1, nullptr, opt.max_ctx, dynamic);
            std::vector<FlashNextStage::Session> stage_sessions(dynamic ? opt.slots : 0);
            std::vector<MtpDraft::Session> draft_sessions(dynamic ? opt.slots : 0);
            uint32_t selected = 0;
            struct HostState {
                HostBuffer data;
                uint32_t rows = 0;
            };
            std::map<uint32_t, HostState> host_prefixes;
            std::unique_ptr<WeightPack> draft_pack;
            std::unique_ptr<MtpDraft> mtp;
            DeviceBuffer previous_residual;
            DeviceBuffer draft_checkpoints;
            std::array<int32_t, FlashNextStage::kMaxCheckpoints> draft_cp_rows;
            draft_cp_rows.fill(-1);
            if (!opt.mtp_pack.empty()) {
                draft_pack = std::make_unique<WeightPack>(opt.mtp_pack);
                draft_pack->upload(dev1, stream1);
                mtp = std::make_unique<MtpDraft>(dev1, stream1, *draft_pack, *pack1, opt.max_ctx);
                if (dynamic) mtp->allocate_session(0);
                previous_residual = DeviceBuffer(dev1, step_bytes);
                draft_checkpoints = DeviceBuffer(dev1, step_bytes * draft_cp_rows.size());
            }
            const auto save_draft_checkpoint = [&](uint32_t slot) {
                if (!mtp) return;
                draft_cp_rows.at(slot) = int32_t(mtp->size());
                stream1.copy(previous_residual, 0, draft_checkpoints, step_bytes * slot, step_bytes);
            };
            stage1.warmup_recipes();
            p2p->init_device_channel(dev1);

            for (;;) {
                const auto request = p2p->rank1_wait_cmd();
                if (request.cmd == P2PCmd::SHUTDOWN) {
                    p2p->rank1_signal_done();
                    break;
                }
                if (request.cmd == P2PCmd::RESET_KV) {
                    stage1.reset_state();
                    if (mtp) {
                        mtp->rewind(0);
                        if (!dynamic) draft_cp_rows.fill(-1);
                    }
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::SELECT_SESSION) {
                    stage1.swap_session(stage_sessions.at(selected));
                    if (mtp) {
                        auto& old = draft_sessions.at(selected);
                        mtp->swap_session(old);
                        std::swap(previous_residual, old.residual);
                    }
                    selected = request.seq_len;
                    stage1.swap_session(stage_sessions.at(selected));
                    if (mtp) {
                        auto& next = draft_sessions.at(selected);
                        mtp->swap_session(next);
                        std::swap(previous_residual, next.residual);
                    }
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::ALLOCATE_SESSION) {
                    stage1.allocate_session(request.seq_len);
                    if (mtp) {
                        mtp->allocate_session(request.seq_len);
                        if (request.seq_len && !previous_residual.size()) {
                            previous_residual = DeviceBuffer(dev1, step_bytes);
                        }
                    }
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::SAVE_HOST_PREFIX || request.cmd == P2PCmd::RESTORE_HOST_PREFIX) {
                    const bool restore = request.cmd == P2PCmd::RESTORE_HOST_PREFIX;
                    const uint32_t checkpoint = uint32_t(request.save_cp_slot);
                    const uint64_t target_bytes = stage1.prefix_bytes(request.pos);
                    if (!restore) {
                        const uint32_t rows = mtp ? uint32_t(draft_cp_rows.at(checkpoint)) : 0;
                        const uint64_t extra = mtp ? mtp->prefix_bytes(rows) + step_bytes : 0;
                        host_prefixes.emplace(request.seq_len, HostState{HostBuffer(dev1, target_bytes + extra), rows});
                    }
                    auto& prefix = host_prefixes.at(request.seq_len);
                    stage1.transfer_prefix(prefix.data, request.pos, checkpoint, restore);
                    if (mtp) {
                        mtp->transfer_prefix(prefix.data, target_bytes, prefix.rows, restore);
                        const uint64_t offset = target_bytes + mtp->prefix_bytes(prefix.rows);
                        if (restore) stream1.upload(prefix.data, offset, previous_residual, 0, step_bytes);
                        else stream1.download(draft_checkpoints, step_bytes * checkpoint, prefix.data, offset, step_bytes);
                    }
                    if (restore) stage1.restore_checkpoint(checkpoint);
                    stream1.synchronize();
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::ERASE_HOST_PREFIX) {
                    host_prefixes.erase(request.seq_len);
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::SAVE_CP) {
                    stage1.save_checkpoint(request.seq_len, request.pos);
                    save_draft_checkpoint(request.seq_len);
                    stream1.synchronize();
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::RESTORE_CP) {
                    stage1.restore_checkpoint(request.seq_len);
                    if (mtp) {
                        const auto rows = draft_cp_rows.at(request.seq_len);
                        if (rows < 0) throw std::runtime_error("Invalid MTP checkpoint slot");
                        mtp->rewind(uint32_t(rows));
                        stream1.copy(draft_checkpoints, step_bytes * request.seq_len, previous_residual, 0, step_bytes);
                        stream1.synchronize();
                    }
                    p2p->rank1_signal_done();
                    continue;
                }
                if (request.cmd == P2PCmd::VERIFY) {
                    p2p->rank1_verify(dev1, stream1, request.bytes);
                    continue;
                }
                if (request.cmd == P2PCmd::VERIFY_MTP) {
                    const uint32_t T = request.seq_len;
                    if (!mtp || T < 2 || T > FlashNextStage::kMaxVerifyT ||
                        request.bytes != step_bytes * T || request.pos + T > opt.max_ctx) {
                        throw std::invalid_argument("Invalid PP VERIFY_MTP request");
                    }
                    const auto start = steady_ns();
                    int32_t target_toks[FlashNextStage::kMaxVerifyT] = {};
                    const auto tv0 = steady_ns();
                    stage1.forward_stage1_verify(p2p->rank1_rx_buffer(), p2p->rank1_rx_offset(),
                                                 T, request.pos, target_toks);
                    const auto tv1 = steady_ns();
                    const auto verify_ids = std::span(p2p->mailbox()->mtp_tokens, T);
                    P2PResult result{};
                    result.started_ns = start;
                    uint32_t n_acc = 1;
                    for (uint32_t j = 0; j < T - 1; ++j) {
                        if (target_toks[j] == verify_ids[j + 1]) {
                            result.accepted_tokens[j] = verify_ids[j + 1];
                            ++n_acc;
                            if (verify_ids[j + 1] == request.eos0 || verify_ids[j + 1] == request.eos1) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    result.n_acc = n_acc;
                    result.token = target_toks[n_acc - 1];
                    p2p->rank1_signal_verify(n_acc);
                    stage1.commit_verify(T, n_acc);
                    const auto& hidden = stage1.output_hyper();
                    if (request.pos > 0) mtp->observe(previous_residual, 0, verify_ids[0]);
                    if (n_acc > 1) mtp->observe_rows(hidden, 0, verify_ids.subspan(1, n_acc - 1));
                    stream1.copy(hidden, uint64_t(n_acc - 1) * step_bytes, previous_residual, 0, step_bytes);
                    const uint32_t pos_after = request.pos + n_acc;
                    const bool hit_eos = (result.token == request.eos0 || result.token == request.eos1) ||
                                         (n_acc > 1 && (result.accepted_tokens[n_acc - 2] == request.eos0 ||
                                                        result.accepted_tokens[n_acc - 2] == request.eos1));
                    const uint32_t want_k = request.draft_k ? request.draft_k : opt.mtp_k;
                    if (!hit_eos && want_k > 0 && opt.max_ctx > pos_after + 1 &&
                        (!dynamic || pos_after < mtp->capacity())) {
                        const uint32_t max_k = std::min<uint32_t>(want_k, opt.max_ctx - pos_after - 1);
                        result.draft_count = mtp->predict_chain(previous_residual, 0, result.token,
                                                                max_k, result.draft_tokens);
                        result.draft_token = result.draft_count ? result.draft_tokens[0] : -1;
                    } else {
                        stream1.synchronize();
                    }
                    result.finished_ns = steady_ns();
                    static const bool v9p = std::getenv("G2FN_V9_PROF") != nullptr;
                    if (v9p) {
                        static int r1c = 0;
                        if (++r1c <= 8) std::fprintf(stderr, "[V9PROF R1 pos=%u T=%u n_acc=%u] s1_ver=%.2f ms, post+commit+mtp=%.2f ms\n",
                            request.pos, T, n_acc, double(tv1 - tv0) / 1e6, double(result.finished_ns - tv1) / 1e6);
                    }
                    p2p->rank1_signal_done(result);
                    continue;
                }
                const uint32_t vlen = request.valid_len ? request.valid_len : request.seq_len;
                if (request.cmd != P2PCmd::STEP || request.bytes != step_bytes * request.seq_len ||
                    request.pos >= opt.max_ctx || vlen == 0 || vlen > request.seq_len ||
                    vlen > opt.max_ctx - request.pos ||
                    (request.need_logits && !request.compute_head)) {
                    throw std::invalid_argument("Invalid PP stage-1 request");
                }
                const auto start = steady_ns();
                float* logits = request.need_logits ? p2p->mailbox()->logits : nullptr;
                const int32_t token = stage1.forward_stage1(p2p->rank1_rx_buffer(), p2p->rank1_rx_offset(),
                                                            request.seq_len, request.pos, request.compute_head,
                                                            logits, vlen, request.save_cp_slot);
                P2PResult result{token, start, 0};
                if (mtp) {
                    const auto& hidden = stage1.output_hyper();
                    const auto tokens = std::span(p2p->mailbox()->mtp_tokens, vlen);
                    if (request.pos > 0) mtp->observe(previous_residual, 0, tokens.front());
                    if (vlen > 1) mtp->observe_rows(hidden, 0, tokens.subspan(1));
                    stream1.copy(hidden, uint64_t(vlen - 1) * step_bytes, previous_residual, 0, step_bytes);
                    if (request.save_cp_slot >= 0) save_draft_checkpoint(uint32_t(request.save_cp_slot));
                    const uint32_t pos_after = request.pos + vlen;
                    const uint32_t want_k = request.draft_k ? request.draft_k : opt.mtp_k;
                    if (request.compute_head && !request.need_logits && !request.defer_draft &&
                        want_k > 0 && opt.max_ctx > pos_after + 1 && (!dynamic || pos_after < mtp->capacity())) {
                        const uint32_t max_k = std::min<uint32_t>(want_k, opt.max_ctx - pos_after - 1);
                        result.draft_count = mtp->predict_chain(previous_residual, 0, token,
                                                                max_k, result.draft_tokens);
                        result.draft_token = result.draft_count ? result.draft_tokens[0] : -1;
                    } else {
                        stream1.synchronize();
                    }
                }
                result.finished_ns = steady_ns();
                p2p->rank1_signal_done(result);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Rank1 FATAL] %s\n", e.what());
            p2p->rank1_signal_error(e.what());
            ::_exit(1);
        }
        ::_exit(0);
    }

    auto engine = std::unique_ptr<DualCardFlashNext>(new DualCardFlashNext());
    engine->overlap_prefill_ = opt.overlap_prefill;
    engine->mtp_enabled_ = !opt.mtp_pack.empty();
    engine->mtp_k_ = opt.mtp_k;
    engine->stage1_config_ = cfg1;
    engine->host_cache_limit_ = opt.host_cache_bytes;
    engine->host_cache_min_tokens_ = opt.host_cache_min_tokens;
    if (dynamic) engine->sessions_.resize(opt.slots);
    engine->p2p_ = std::move(p2p);
    engine->dev0_ = std::make_unique<Device>(opt.pci0);
    engine->stream0_ = std::make_unique<Stream>(*engine->dev0_);
    auto info = engine->dev0_->info();
    std::fprintf(stderr, "[Rank0 %s] Acquired %s (free %.1f/%.1f GiB)\n",
                 opt.pci0.c_str(), info.name.c_str(),
                 double(info.free_bytes) / (1 << 30), double(info.total_bytes) / (1 << 30));

    engine->pack0_ = std::move(pack0);
    auto st = engine->pack0_->upload(*engine->dev0_, *engine->stream0_);
    std::fprintf(stderr, "[Rank0 %s] Uploaded stage0 pack: %.2f GiB in %.2fs (%.2f GiB/s)\n",
                 opt.pci0.c_str(), st.gib, st.seconds, st.gib_per_s());

    if (!opt.ple_meta_json.empty()) {
        engine->ple_ = std::make_unique<HostPleTable>(opt.ple_meta_json, opt.populate_ple, 16, opt.ple_local_copy);
    }
    engine->stage0_ = std::make_unique<FlashNextStage>(*engine->dev0_, *engine->stream0_,
                                                       *engine->pack0_, engine->ple_.get(), opt.max_ctx, dynamic);
    engine->stage0_->warmup_recipes();
    engine->p2p_->init_device_channel(*engine->dev0_);
    if (opt.verify_p2p) {
        engine->p2p_->rank0_verify(*engine->dev0_, *engine->stream0_, step_bytes);
        engine->p2p_->rank0_verify(*engine->dev0_, *engine->stream0_, step_bytes * FlashNextStage::kMidChunk64);
        engine->p2p_->rank0_verify(*engine->dev0_, *engine->stream0_, step_bytes * FlashNextStage::kMidChunk256);
        engine->p2p_->rank0_verify(*engine->dev0_, *engine->stream0_, step_bytes * FlashNextStage::kPrefillChunk);
    }
    std::fprintf(stderr, "[PP] Card %s layers [%u, %u), card %s layers [%u, %u), chunk=%u/%u, prefill %s\n",
                 opt.pci0.c_str(), cfg0.layer_start, cfg0.layer_end,
                 opt.pci1.c_str(), cfg1.layer_start, cfg1.layer_end,
                 FlashNextStage::kPrefillChunk, FlashNextStage::kMidChunk,
                 opt.overlap_prefill ? "overlap enabled" : "serial");
    return engine;
}

DualCardFlashNext::~DualCardFlashNext() = default;

void DualCardFlashNext::reset() {
    stage0_->reset_state();
    p2p_->rank0_reset();
    active_tokens_.clear();
    checkpoints_.clear();
    next_cp_slot_ = 0;
    draft_count_ = 0;
    draft_seed_ = -1;
    prompt_pos_ = 0;
}

uint32_t DualCardFlashNext::session_capacity(uint32_t tokens) {
    return std::bit_ceil(std::max(4096u, tokens));
}

void DualCardFlashNext::select_session(uint32_t slot) {
    if (selected_ == slot) return;
    auto swap = [&](Session& s) {
        stage0_->swap_session(s.device);
        active_tokens_.swap(s.tokens);
        checkpoints_.swap(s.checkpoints);
        std::swap(next_cp_slot_, s.next_checkpoint);
        std::swap(session_rows_, s.capacity);
        std::swap(prompt_pos_, s.prompt_pos);
        std::swap(draft_tokens_, s.draft_tokens);
        std::swap(draft_count_, s.draft_count);
        std::swap(draft_seed_, s.draft_seed);
    };
    p2p_->rank0_control({.cmd = P2PCmd::SELECT_SESSION, .seq_len = slot}, [&] {
        swap(sessions_.at(selected_));
        swap(sessions_.at(slot));
        selected_ = slot;
    });
}

void DualCardFlashNext::configure_session(uint32_t capacity) {
    if (session_rows_ == capacity) return;
    const P2PRequest request{.cmd = P2PCmd::ALLOCATE_SESSION, .seq_len = capacity};
    p2p_->rank0_control(request, [&] { stage0_->allocate_session(capacity); });
    session_rows_ = capacity;
    active_tokens_.clear();
    checkpoints_.clear();
    next_cp_slot_ = prompt_pos_ = 0;
    draft_count_ = 0;
    draft_seed_ = -1;
}

void DualCardFlashNext::discard_session() { configure_session(0); }

uint32_t DualCardFlashNext::session_match(uint32_t slot, std::span<const int32_t> ids) const {
    const auto& tokens = slot == selected_ ? active_tokens_ : sessions_.at(slot).tokens;
    const auto& checkpoints = slot == selected_ ? checkpoints_ : sessions_.at(slot).checkpoints;
    const size_t common = std::min(tokens.size(), ids.empty() ? 0 : ids.size() - 1);
    const auto stop = std::mismatch(tokens.begin(), tokens.begin() + common, ids.begin()).first;
    const uint32_t matched = uint32_t(stop - tokens.begin());
    uint32_t best = 0;
    for (const auto& cp : checkpoints) {
        if (cp.pos <= matched) best = std::max(best, cp.pos);
    }
    return best;
}

void DualCardFlashNext::offload_session() {
    if (!host_cache_limit_ || prompt_pos_ < host_cache_min_tokens_) return;
    const CpEntry* saved = nullptr;
    for (const auto& cp : checkpoints_) {
        if (cp.pos > prompt_pos_ || cp.pos < host_cache_min_tokens_) continue;
        if (!saved || (cp.pos < prompt_pos_ && (saved->pos == prompt_pos_ || cp.pos > saved->pos))) saved = &cp;
    }
    if (!saved || saved->pos > active_tokens_.size()) return;
    const uint32_t pos = saved->pos;
    const auto tokens = std::span(active_tokens_).first(pos);
    for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
        if (std::ranges::equal(it->tokens, tokens)) {
            host_cache_.splice(host_cache_.begin(), host_cache_, it);
            return;
        }
    }
    const uint64_t local = stage0_->prefix_bytes(pos);
    const auto& c = stage1_config_;
    const size_t qsa = std::count(c.is_qsa.begin() + c.layer_start, c.is_qsa.begin() + c.layer_end, true);
    const uint64_t linear = c.layer_end - c.layer_start - qsa;
    const uint64_t row = uint64_t(c.kv_heads) * c.head_dim * 2;
    const uint64_t index = uint64_t(c.idx_head_dim) * 2;
    const uint64_t checkpoint = linear * (uint64_t(c.conv_kernel - 1) * c.conv_dim() * 2 +
        uint64_t(c.lin_v_heads) * c.lin_k_dim * c.lin_v_dim * sizeof(float)) +
        uint64_t(c.ple_conv_state_len()) * c.hc_hidden() * 2;
    const uint64_t bytes = local + checkpoint + qsa * (2 * pos * row + (uint64_t(pos) + pos / 4) * index)
        + (mtp_enabled_ ? 2 * pos * row + c.hc_hidden() * 2 : 0);
    if (bytes > host_cache_limit_) return;
    while (host_cache_used_ > host_cache_limit_ - bytes) {
        const auto& old = host_cache_.back();
        p2p_->rank0_control({.cmd = P2PCmd::ERASE_HOST_PREFIX, .seq_len = old.id});
        host_cache_used_ -= old.bytes;
        host_cache_.pop_back();
    }
    HostPrefix entry;
    entry.id = next_host_id_++;
    entry.tokens.assign(tokens.begin(), tokens.end());
    entry.ple = stage0_->checkpoint_ple(saved->slot);
    entry.bytes = bytes;
    entry.data = HostBuffer(*dev0_, local);
    p2p_->rank0_control({.cmd = P2PCmd::SAVE_HOST_PREFIX, .pos = pos, .seq_len = entry.id,
                        .save_cp_slot = int32_t(saved->slot)}, [&] {
        stage0_->transfer_prefix(entry.data, pos, saved->slot, false);
    });
    host_cache_.push_front(std::move(entry));
    host_cache_used_ += bytes;
    std::fprintf(stderr, "[KV] offload tokens=%u host_cache=%.3f GiB\n", pos, double(host_cache_used_) / (1ull << 30));
}

uint32_t DualCardFlashNext::alloc_cp_slot(uint32_t pos) {
    // Reuse slot if pos already checkpointed
    for (const auto& e : checkpoints_) {
        if (e.pos == pos) return e.slot;
    }
    const uint32_t total = FlashNextStage::kMaxCheckpoints - uint32_t(mtp_enabled_);
    const uint32_t count = sessions_.empty() ? total : total / uint32_t(sessions_.size());
    const uint32_t slot = selected_ * count + next_cp_slot_ % count;
    next_cp_slot_++;
    // Remove any previous entry pointing to this slot
    checkpoints_.erase(std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                                      [slot](const CpEntry& e) { return e.slot == slot; }),
                       checkpoints_.end());
    checkpoints_.push_back({pos, slot});
    return slot;
}

int32_t DualCardFlashNext::prefill_range(std::span<const int32_t> prompt_ids, uint32_t start_pos,
                                         float* last_logits_out, double* out_total_ms,
                                         double* out_p2p_ms, double* out_overlap_ms,
                                         const std::function<bool()>& should_cancel) {
    const auto start = steady_ns();
    double total_p2p = 0.0;
    int64_t overlap_ns = 0;
    bool pending = false;
    const uint32_t size = uint32_t(prompt_ids.size());

    const bool allow_4k = (size - start_pos >= 2u * FlashNextStage::kPrefillChunk);
    for (uint32_t pos = start_pos; pos < size;) {
        if (should_cancel && should_cancel()) {
            if (pending) p2p_->rank0_collect();
            return -1;
        }
        const uint32_t rem = size - pos;
        uint32_t count = 1;
        uint32_t pad_S = 1;
        if ((pos & 3u) == 0) {
            if (allow_4k && rem >= FlashNextStage::kPrefillChunk) { count = pad_S = FlashNextStage::kPrefillChunk; }
            else if (rem >= FlashNextStage::kMidChunk2048) { count = pad_S = FlashNextStage::kMidChunk2048; }
            else if (rem >= FlashNextStage::kMidChunk1024) { count = pad_S = FlashNextStage::kMidChunk1024; }
            else if (rem >= FlashNextStage::kMidChunk512) { count = pad_S = FlashNextStage::kMidChunk512; }
            else if (rem >= FlashNextStage::kMidChunk256) { count = pad_S = FlashNextStage::kMidChunk256; }
            else if (rem >= FlashNextStage::kMidChunk128) { count = pad_S = FlashNextStage::kMidChunk128; }
            else if (rem >= FlashNextStage::kMidChunk64) { count = pad_S = FlashNextStage::kMidChunk64; }
            else if (rem >= 6u) { count = rem; pad_S = FlashNextStage::kMidChunk64; }
        }
        if (session_rows_ && pos + pad_S > session_rows_) count = pad_S = 1;

        const bool final = (pos + count == size);
        const uint32_t end_pos = pos + count;
        int32_t cp_slot = -1;
        if (final || (count >= FlashNextStage::kMidChunk1024)) {
            cp_slot = int32_t(alloc_cp_slot(end_pos));
        }

        if (pending && !overlap_prefill_) {
            p2p_->rank0_collect();
            pending = false;
        }

        const auto stage0_start = steady_ns();
        stage0_->forward_stage0(prompt_ids.subspan(pos, count), pos, pad_S);
        if (cp_slot >= 0) {
            stage0_->save_checkpoint(uint32_t(cp_slot), end_pos);
        }

        if (pending) {
            stream0_->synchronize();
            const auto stage0_end = steady_ns();
            const auto previous = p2p_->rank0_collect();
            overlap_ns += std::max<int64_t>(0, std::min(stage0_end, previous.finished_ns) -
                                                std::max(stage0_start, previous.started_ns));
        }
        const uint64_t bytes = uint64_t(pad_S) * config().hc_hidden() * sizeof(uint16_t);
        total_p2p += p2p_->rank0_submit(*stream0_, stage0_->output_hyper().address(), {
            .cmd = P2PCmd::STEP, .pos = pos, .seq_len = pad_S, .valid_len = count, .bytes = bytes,
            .compute_head = final, .need_logits = final && last_logits_out != nullptr,
            .save_cp_slot = cp_slot,
        }, mtp_enabled_ ? prompt_ids.subspan(pos, count) : std::span<const int32_t>{});
        pending = true;
        pos = end_pos;
    }

    const auto final_res = p2p_->rank0_collect();
    draft_count_ = final_res.draft_count;
    for (uint32_t i = 0; i < draft_count_; ++i) draft_tokens_[i] = final_res.draft_tokens[i];
    draft_seed_ = final_res.token;
    if (last_logits_out) {
        std::memcpy(last_logits_out, p2p_->mailbox()->logits, uint64_t(vocab_size()) * sizeof(float));
    }
    active_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
    prompt_pos_ = uint32_t(prompt_ids.size());

    if (out_total_ms) *out_total_ms = double(steady_ns() - start) / 1e6;
    if (out_p2p_ms) *out_p2p_ms = total_p2p;
    if (out_overlap_ms) *out_overlap_ms = double(overlap_ns) / 1e6;
    return final_res.token;
}

int32_t DualCardFlashNext::prefill(std::span<const int32_t> prompt_ids, float* last_logits_out,
                                   double* out_total_ms, double* out_p2p_ms, double* out_overlap_ms,
                                   const std::function<bool()>& should_cancel) {
    if (prompt_ids.empty() || prompt_ids.size() > max_context()) {
        throw std::invalid_argument("Prompt length must be between 1 and max-ctx");
    }
    if (std::any_of(prompt_ids.begin(), prompt_ids.end(), [this](int32_t token) {
            return token < 0 || uint32_t(token) >= vocab_size();
        })) {
        throw std::invalid_argument("Prompt token ID outside model vocabulary");
    }
    return prefill_range(prompt_ids, 0, last_logits_out, out_total_ms, out_p2p_ms, out_overlap_ms, should_cancel);
}

int32_t DualCardFlashNext::prefill_cached(std::span<const int32_t> prompt_ids, float* last_logits_out,
                                          uint32_t* out_cached_tokens,
                                          double* out_total_ms, double* out_p2p_ms, double* out_overlap_ms,
                                          const std::function<bool()>& should_cancel) {
    if (prompt_ids.empty() || prompt_ids.size() > max_context()) {
        throw std::invalid_argument("Prompt length must be between 1 and max-ctx");
    }
    if (std::any_of(prompt_ids.begin(), prompt_ids.end(), [this](int32_t token) {
            return token < 0 || uint32_t(token) >= vocab_size();
        })) {
        throw std::invalid_argument("Prompt token ID outside model vocabulary");
    }

    uint32_t lcp = 0;
    const uint32_t max_lcp = uint32_t(std::min(active_tokens_.size(), prompt_ids.size()));
    while (lcp < max_lcp && active_tokens_[lcp] == prompt_ids[lcp]) ++lcp;
    // Always evaluate at least 1 token so lm_head produces fresh logits/argmax for the last prompt token
    const uint32_t max_reuse = (lcp >= prompt_ids.size()) ? uint32_t(prompt_ids.size() - 1) : lcp;

    uint32_t best_pos = 0;
    int best_slot = -1;
    for (const auto& cp : checkpoints_) {
        if (cp.pos > best_pos && cp.pos <= max_reuse) {
            best_pos = cp.pos;
            best_slot = int(cp.slot);
        }
    }

    auto host = host_cache_.end();
    for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
        const uint32_t count = uint32_t(it->tokens.size());
        if (count > best_pos && count < prompt_ids.size() &&
            std::ranges::equal(it->tokens, prompt_ids.first(count))) {
            best_pos = count;
            host = it;
        }
    }
    if (host != host_cache_.end()) {
        reset();
        const uint32_t checkpoint = alloc_cp_slot(best_pos);
        p2p_->rank0_control({.cmd = P2PCmd::RESTORE_HOST_PREFIX, .pos = best_pos, .seq_len = host->id,
                            .save_cp_slot = int32_t(checkpoint)}, [&] {
            stage0_->transfer_prefix(host->data, best_pos, checkpoint, true);
            stage0_->checkpoint_ple(checkpoint, host->ple);
            stage0_->restore_checkpoint(checkpoint);
        });
        // Rank 1 now has the restored live GDN and MTP state. Refresh the checkpoint metadata too.
        p2p_->rank0_save_cp(checkpoint, best_pos);
        active_tokens_ = host->tokens;
        host_cache_.splice(host_cache_.begin(), host_cache_, host);
        ++host_cache_hits_;
        std::fprintf(stderr, "[KV] restore tokens=%u hits=%llu\n", best_pos, static_cast<unsigned long long>(host_cache_hits_));
        if (out_cached_tokens) *out_cached_tokens = best_pos;
        return prefill_range(prompt_ids, best_pos, last_logits_out, out_total_ms, out_p2p_ms, out_overlap_ms, should_cancel);
    }

    if (best_slot >= 0) {
        stage0_->restore_checkpoint(uint32_t(best_slot));
        p2p_->rank0_restore_cp(uint32_t(best_slot));
        active_tokens_.resize(best_pos);
        checkpoints_.erase(std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                                          [best_pos](const CpEntry& e) { return e.pos > best_pos; }),
                           checkpoints_.end());
        if (out_cached_tokens) *out_cached_tokens = best_pos;
        return prefill_range(prompt_ids, best_pos, last_logits_out, out_total_ms, out_p2p_ms, out_overlap_ms, should_cancel);
    }

    reset();
    if (out_cached_tokens) *out_cached_tokens = 0;
    return prefill_range(prompt_ids, 0, last_logits_out, out_total_ms, out_p2p_ms, out_overlap_ms, should_cancel);
}

void DualCardFlashNext::checkpoint_current() {
    if (active_tokens_.empty()) return;
    const uint32_t pos = uint32_t(active_tokens_.size());
    const uint32_t slot = alloc_cp_slot(pos);
    stage0_->save_checkpoint(slot, pos);
    stream0_->synchronize();
    p2p_->rank0_save_cp(slot, pos);
}

int32_t DualCardFlashNext::decode_step(int32_t token_id, uint32_t pos, float* logits_out,
                                       double* out_stage0_ms, double* out_p2p_ms, double* out_stage1_ms) {
    if (pos >= max_context() || token_id < 0 || uint32_t(token_id) >= vocab_size()) {
        throw std::invalid_argument("Decode position or token ID outside model limits");
    }
    const auto t0 = std::chrono::steady_clock::now();
    stage0_->forward_stage0(std::span<const int32_t>(&token_id, 1), pos);
    // Single combined sync for Stage0 + P2P push!
    const uint64_t bytes = uint64_t(config().hc_hidden()) * sizeof(uint16_t);
    const double s0_plus_p2p_ms = p2p_->rank0_submit(*stream0_, stage0_->output_hyper().address(), {
        .cmd = P2PCmd::STEP, .pos = pos, .seq_len = 1, .bytes = bytes,
        .compute_head = true, .need_logits = logits_out != nullptr,
        .save_cp_slot = -1,
    }, mtp_enabled_ ? std::span<const int32_t>(&token_id, 1) : std::span<const int32_t>{});
    const auto t1 = std::chrono::steady_clock::now();
    if (out_stage0_ms) *out_stage0_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_p2p_ms) *out_p2p_ms = s0_plus_p2p_ms;

    const auto result = p2p_->rank0_collect();
    draft_count_ = result.draft_count;
    for (uint32_t i = 0; i < draft_count_; ++i) draft_tokens_[i] = result.draft_tokens[i];
    draft_seed_ = result.token;
    if (out_stage1_ms) *out_stage1_ms = result.stage_ms();
    if (logits_out) {
        std::memcpy(logits_out, p2p_->mailbox()->logits, uint64_t(vocab_size()) * sizeof(float));
    }
    if (pos == active_tokens_.size()) {
        active_tokens_.push_back(token_id);
    }
    return result.token;
}

DualCardFlashNext::GreedyStep DualCardFlashNext::decode_greedy(int32_t token_id, uint32_t pos,
                                                               uint32_t max_drafts, int32_t eos0, int32_t eos1) {
    const uint32_t ctx_lim = (pos < max_context()) ? (max_context() - pos) : 0u;
    const uint32_t cap_lim = session_rows_ ? (pos < session_rows_ ? session_rows_ - pos : 0u) : ctx_lim;
    const uint32_t avail_ctx = std::min(ctx_lim, cap_lim);
    const uint32_t k_use = (mtp_enabled_ && token_id == draft_seed_ && pos == active_tokens_.size() && avail_ctx >= 2)
                           ? std::min<uint32_t>(draft_count_, std::min<uint32_t>(max_drafts, std::min<uint32_t>(mtp_k_, avail_ctx - 1)))
                           : 0u;
    if (k_use == 0) {
        GreedyStep gs{};
        gs.next = decode_step(token_id, pos);
        return gs;
    }
    const uint32_t T = k_use + 1;
    std::array<int32_t, FlashNextStage::kMaxVerifyT> verify_ids{};
    verify_ids[0] = token_id;
    for (uint32_t j = 0; j < k_use; ++j) {
        if (draft_tokens_[j] < 0 || uint32_t(draft_tokens_[j]) >= vocab_size()) {
            GreedyStep gs{};
            gs.next = decode_step(token_id, pos);
            return gs;
        }
        verify_ids[j + 1] = draft_tokens_[j];
    }
    const auto vspan = std::span<const int32_t>(verify_ids.data(), T);
    const uint64_t step_bytes = uint64_t(config().hc_hidden()) * sizeof(uint16_t);
    stage0_->forward_stage0_verify(vspan, pos);
    p2p_->rank0_submit(*stream0_, stage0_->output_hyper().address(), {
        .cmd = P2PCmd::VERIFY_MTP, .pos = pos, .seq_len = T, .valid_len = T,
        .bytes = step_bytes * T, .compute_head = true,
        .draft_k = mtp_k_, .eos0 = eos0, .eos1 = eos1,
    }, vspan);
    const uint32_t n_acc = p2p_->rank0_wait_verify();
    if (!n_acc || n_acc > T) throw std::runtime_error("Invalid PP verification acceptance count");
    stage0_->commit_verify(T, n_acc, vspan.first(n_acc));
    const auto res = p2p_->rank0_collect();
    for (uint32_t i = 0; i < n_acc; ++i) active_tokens_.push_back(verify_ids[i]);
    draft_attempted_ += k_use;
    draft_accepted_ += (n_acc - 1);
    draft_count_ = res.draft_count;
    for (uint32_t i = 0; i < draft_count_; ++i) draft_tokens_[i] = res.draft_tokens[i];
    draft_seed_ = res.token;
    GreedyStep gs{};
    gs.accepted_count = n_acc - 1;
    for (uint32_t i = 0; i < gs.accepted_count; ++i) gs.accepted_tokens[i] = res.accepted_tokens[i];
    gs.accepted = gs.accepted_count ? gs.accepted_tokens[0] : -1;
    gs.next = res.token;
    return gs;
}

}  // namespace g2e
