// SPDX-License-Identifier: Apache-2.0
#include "fn_v9_mtp_kernels_gaudi2.hpp"
#include <cstring>

#define EXTERN_ELF(sym) \
    extern "C" const unsigned char _binary_##sym##_o_start; \
    extern "C" const unsigned char _binary_##sym##_o_end

EXTERN_ELF(fn_gdn_conv1d_silu_t_bf16_gaudi2);
EXTERN_ELF(fn_gdn_verify_t_f32_gaudi2);
EXTERN_ELF(fn_gdn_commit_t_f32_gaudi2);
EXTERN_ELF(fn_qsa_cache_write_pool_t_bf16_gaudi2);
EXTERN_ELF(fn_moe_dedup_t_gaudi2);
EXTERN_ELF(fn_moe_fp8_gu_silu_t_gaudi2);
EXTERN_ELF(fn_moe_fp8_dn_acc_t_gaudi2);
EXTERN_ELF(fn_moe_fp8_dn_join_t_gaudi2);

namespace {
tpc_lib_api::GlueCodeReturn CopyElf(tpc_lib_api::HabanaKernelInstantiation* out,
                                    const unsigned char* start, const unsigned char* end) {
    const uint32_t sz = static_cast<uint32_t>(end - start);
    if (!out->kernel.kernelElf || out->kernel.elfSize < sz) {
        out->kernel.elfSize = sz;
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    std::memcpy(out->kernel.kernelElf, start, sz);
    out->kernel.elfSize = sz;
    return tpc_lib_api::GLUE_SUCCESS;
}

void MarkAllRequired(tpc_lib_api::HabanaKernelInstantiation* out, unsigned nin, unsigned nout) {
    for (unsigned i = 0; i < nin; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(tpc_lib_api::TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = true;
    }
    for (unsigned i = 0; i < nout; ++i) {
        std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(tpc_lib_api::TensorAccessPattern));
        out->outputTensorAccessPattern[i].allRequired = true;
    }
}
}  // namespace

tpc_lib_api::GlueCodeReturn FnGdnConv1dSiluTBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& ci = in->inputTensors[0].geometry;
    const auto& qr = in->inputTensors[1].geometry;
    const auto& cw = in->inputTensors[2].geometry;
    const auto& qa = in->outputTensors[0].geometry;
    const auto& cp = in->outputTensors[1].geometry;
    if (ci.dataType != DATA_BF16 || qr.dataType != DATA_BF16 || cw.dataType != DATA_BF16 ||
        qa.dataType != DATA_BF16 || cp.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (ci.dims != 2 || qr.dims != 2 || cw.dims != 2 || qa.dims != 2 || cp.dims != 2)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t CD = ci.maxSizes[0], T = qr.maxSizes[1];
    if (!CD || (CD % 128) || ci.maxSizes[1] != 3 || qr.maxSizes[0] != CD || !T || T > 8 ||
        cw.maxSizes[0] != CD || cw.maxSizes[1] != 4 ||
        qa.maxSizes[0] != CD || qa.maxSizes[1] != T ||
        cp.maxSizes[0] != CD || cp.maxSizes[1] != T + 3)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = CD / 128;
    MarkAllRequired(out, 3, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_conv1d_silu_t_bf16_gaudi2_o_start,
                   &_binary_fn_gdn_conv1d_silu_t_bf16_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnGdnVerifyTF32Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& si = in->inputTensors[0].geometry;
    const auto& pq = in->inputTensors[1].geometry;
    const auto& dc = in->inputTensors[2].geometry;
    const auto& bt = in->inputTensors[3].geometry;
    const auto& so = in->outputTensors[0].geometry;
    const auto& yo = in->outputTensors[1].geometry;
    if (si.dataType != DATA_F32 || pq.dataType != DATA_BF16 || dc.dataType != DATA_F32 ||
        bt.dataType != DATA_BF16 || so.dataType != DATA_F32 || yo.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (si.dims != 4 || pq.dims != 2 || dc.dims != 2 || bt.dims != 2 || so.dims != 4 || yo.dims != 3)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = si.maxSizes[2], T = pq.maxSizes[1];
    if (si.maxSizes[0] != 128 || si.maxSizes[1] != 128 || !HV || si.maxSizes[3] != 1 ||
        !T || T > 8 || dc.maxSizes[0] != HV || dc.maxSizes[1] != T ||
        bt.maxSizes[0] != HV || bt.maxSizes[1] != T ||
        so.maxSizes[0] != 128 || so.maxSizes[1] != 128 || so.maxSizes[2] != HV || so.maxSizes[3] != 1 ||
        yo.maxSizes[0] != 128 || yo.maxSizes[1] != HV || yo.maxSizes[2] != T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = 4;
    out->indexSpaceGeometry[1] = HV;
    MarkAllRequired(out, 4, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_verify_t_f32_gaudi2_o_start,
                   &_binary_fn_gdn_verify_t_f32_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnGdnCommitTF32Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& si = in->inputTensors[0].geometry;
    const auto& pq = in->inputTensors[1].geometry;
    const auto& dc = in->inputTensors[2].geometry;
    const auto& bt = in->inputTensors[3].geometry;
    const auto& na = in->inputTensors[4].geometry;
    const auto& so = in->outputTensors[0].geometry;
    if (si.dataType != DATA_F32 || pq.dataType != DATA_BF16 || dc.dataType != DATA_F32 ||
        bt.dataType != DATA_BF16 || na.dataType != DATA_I32 || so.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (si.dims != 4 || pq.dims != 2 || dc.dims != 2 || bt.dims != 2 || na.dims != 1 || so.dims != 4)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = si.maxSizes[2], T = pq.maxSizes[1];
    if (si.maxSizes[0] != 128 || si.maxSizes[1] != 128 || !HV || si.maxSizes[3] != 1 ||
        !T || T > 8 || dc.maxSizes[0] != HV || dc.maxSizes[1] != T ||
        bt.maxSizes[0] != HV || bt.maxSizes[1] != T || na.maxSizes[0] != 1 ||
        so.maxSizes[0] != 128 || so.maxSizes[1] != 128 || so.maxSizes[2] != HV || so.maxSizes[3] != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = 4;
    out->indexSpaceGeometry[1] = HV;
    MarkAllRequired(out, 5, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_commit_t_f32_gaudi2_o_start,
                   &_binary_fn_gdn_commit_t_f32_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnQsaCacheWritePoolTBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 13) { in->inputTensorNr = 13; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& qi = in->inputTensors[0].geometry;
    const auto& iqi = in->inputTensors[1].geometry;
    const auto& kn = in->inputTensors[2].geometry;
    const auto& vn = in->inputTensors[3].geometry;
    const auto& ikn = in->inputTensors[4].geometry;
    const auto& lnw = in->inputTensors[5].geometry;
    const auto& ct = in->inputTensors[6].geometry;
    const auto& st = in->inputTensors[7].geometry;
    const auto& pos = in->inputTensors[8].geometry;
    const auto& kc = in->inputTensors[9].geometry;
    const auto& vc = in->inputTensors[10].geometry;
    const auto& ikc = in->inputTensors[11].geometry;
    const auto& bkc = in->inputTensors[12].geometry;
    const auto& qo = in->outputTensors[0].geometry;
    const auto& iqo = in->outputTensors[1].geometry;
    if (kn.dataType != DATA_BF16 || vn.dataType != DATA_BF16 || ikn.dataType != DATA_BF16 ||
        qi.dataType != DATA_BF16 || iqi.dataType != DATA_BF16 || pos.dataType != DATA_I32 ||
        lnw.dataType != DATA_F32 || ct.dataType != DATA_F32 || st.dataType != DATA_F32 ||
        kc.dataType != DATA_BF16 || vc.dataType != DATA_BF16 || ikc.dataType != DATA_BF16 ||
        bkc.dataType != DATA_BF16 || qo.dataType != DATA_BF16 || iqo.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (kn.dims != 3 || vn.dims != 3 || ikn.dims != 2 || qi.dims != 3 || iqi.dims != 3 ||
        pos.dims != 1 || lnw.dims != 1 || ct.dims != 2 || st.dims != 2 ||
        kc.dims != 3 || vc.dims != 3 || ikc.dims != 2 || bkc.dims != 2 || qo.dims != 3 || iqo.dims != 3)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t T = kn.maxSizes[2];
    if (kn.maxSizes[0] != 256 || vn.maxSizes[0] != 256 || ikn.maxSizes[0] != 128 ||
        qi.maxSizes[0] != 256 || iqi.maxSizes[0] != 128 || pos.maxSizes[0] != 1 ||
        lnw.maxSizes[0] != 128 || ct.maxSizes[0] != 32 || st.maxSizes[0] != 32 || !T || T > 8 ||
        vn.maxSizes[2] != T || ikn.maxSizes[1] != T || qi.maxSizes[2] != T || iqi.maxSizes[2] != T ||
        qo.maxSizes[0] != 256 || qo.maxSizes[1] != qi.maxSizes[1] || qo.maxSizes[2] != T ||
        iqo.maxSizes[0] != 128 || iqo.maxSizes[1] != iqi.maxSizes[1] || iqo.maxSizes[2] != T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    MarkAllRequired(out, 13, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_cache_write_pool_t_bf16_gaudi2_o_start,
                   &_binary_fn_qsa_cache_write_pool_t_bf16_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnMoeDedupTGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& idx = in->inputTensors[0].geometry;
    const auto& route = in->outputTensors[0].geometry;
    if (idx.dataType != DATA_I32 || route.dataType != DATA_I32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (idx.dims != 2 || route.dims != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t K = idx.maxSizes[0], T = idx.maxSizes[1];
    if (!K || K > 16 || !T || T > 4 || route.maxSizes[0] != K * T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    MarkAllRequired(out, 1, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_dedup_t_gaudi2_o_start,
                   &_binary_fn_moe_dedup_t_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnMoeFp8GuSiluTGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[0].geometry;
    const auto& route = in->inputTensors[1].geometry;
    const auto& w0 = in->inputTensors[2].geometry;
    const auto& w1 = in->inputTensors[3].geometry;
    const auto& scale = in->inputTensors[4].geometry;
    const auto& act = in->outputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || route.dataType != DATA_I32 ||
        w0.dataType != DATA_F8_143 || w1.dataType != DATA_F8_143 || scale.dataType != DATA_F32 ||
        act.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (x.dims != 2 || route.dims != 1 || w0.dims != 3 || w1.dims != 3 ||
        scale.dims != 2 || act.dims != 3)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t H = x.maxSizes[0], T = x.maxSizes[1];
    const uint64_t U = route.maxSizes[0], I = act.maxSizes[0], K = act.maxSizes[1];
    const uint64_t E = w0.maxSizes[2] + w1.maxSizes[2];
    if (!H || (H % 256) || H > 2560 || !T || T > 4 || !I || (I % 32) || !K || U != K * T ||
        E > 1024 || w0.maxSizes[0] != H || w0.maxSizes[1] != 2 * I ||
        w1.maxSizes[0] != H || w1.maxSizes[1] != 2 * I ||
        scale.maxSizes[0] != 2 * I || scale.maxSizes[1] != E || act.maxSizes[2] != T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = (I / 32) * U;
    MarkAllRequired(out, 5, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_fp8_gu_silu_t_gaudi2_o_start,
                   &_binary_fn_moe_fp8_gu_silu_t_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnMoeFp8DnAccTGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& act = in->inputTensors[0].geometry;
    const auto& route = in->inputTensors[1].geometry;
    const auto& w = in->inputTensors[2].geometry;
    const auto& s = in->inputTensors[3].geometry;
    const auto& y = in->outputTensors[0].geometry;
    if (act.dataType != DATA_BF16 || route.dataType != DATA_I32 ||
        w.dataType != DATA_F8_143 || s.dataType != DATA_F32 || y.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (act.dims != 3 || route.dims != 1 || w.dims != 3 || s.dims != 2 || y.dims != 3)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t I = act.maxSizes[0], K = act.maxSizes[1], T = act.maxSizes[2];
    const uint64_t U = route.maxSizes[0], H = y.maxSizes[0], E = w.maxSizes[2];
    if (!I || (I % 128) || I > 768 || !K || K > 16 || !T || T > 4 || U != K * T ||
        E > 1024 ||
        w.maxSizes[0] != I || w.maxSizes[1] != H ||
        s.maxSizes[0] != H || s.maxSizes[1] != E ||
        !H || (H % 16) || y.maxSizes[1] != K || y.maxSizes[2] != T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = H / 16;
    MarkAllRequired(out, 4, 1);
    out->outputTensorAccessPattern[0].allRequired = false;
    out->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out->outputTensorAccessPattern[0].mapping[0].a = 16;
    out->outputTensorAccessPattern[0].mapping[0].start_b = 0;
    out->outputTensorAccessPattern[0].mapping[0].end_b = 15;
    out->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out->outputTensorAccessPattern[0].mapping[1].a = 0;
    out->outputTensorAccessPattern[0].mapping[1].start_b = 0;
    out->outputTensorAccessPattern[0].mapping[1].end_b = K - 1;
    out->outputTensorAccessPattern[0].mapping[2].indexSpaceDim = 0;
    out->outputTensorAccessPattern[0].mapping[2].a = 0;
    out->outputTensorAccessPattern[0].mapping[2].start_b = 0;
    out->outputTensorAccessPattern[0].mapping[2].end_b = T - 1;
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_fp8_dn_acc_t_gaudi2_o_start,
                   &_binary_fn_moe_fp8_dn_acc_t_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnMoeFp8DnJoinTGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& parts = in->inputTensors[0].geometry;
    const auto& w = in->inputTensors[1].geometry;
    const auto& sh = in->inputTensors[2].geometry;
    const auto& y = in->outputTensors[0].geometry;
    if (parts.dataType != DATA_F32 || w.dataType != DATA_F32 ||
        sh.dataType != DATA_BF16 || y.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (parts.dims != 3 || w.dims != 2 || sh.dims != 2 || y.dims != 2)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t H = parts.maxSizes[0], K = parts.maxSizes[1], T = parts.maxSizes[2];
    if (!H || H % 64 || !K || K > 16 || !T || T > 4 ||
        w.maxSizes[0] != K || w.maxSizes[1] != T ||
        sh.maxSizes[0] != H || sh.maxSizes[1] != T || y.maxSizes[0] != H || y.maxSizes[1] != T)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = H / 64;
    out->indexSpaceGeometry[1] = T;
    MarkAllRequired(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_fp8_dn_join_t_gaudi2_o_start,
                   &_binary_fn_moe_fp8_dn_join_t_gaudi2_o_end);
}
