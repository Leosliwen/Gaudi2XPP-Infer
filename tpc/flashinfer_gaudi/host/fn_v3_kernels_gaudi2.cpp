// SPDX-License-Identifier: Apache-2.0
#include "fn_v3_kernels_gaudi2.hpp"

#include <cstring>

#define EXTERN_ELF(sym) \
    extern unsigned char _binary_##sym##_o_start; \
    extern unsigned char _binary_##sym##_o_end

EXTERN_ELF(fn_qsa_pool_blocks_bf16_gaudi2);
EXTERN_ELF(fn_qsa_block_scores_f32_gaudi2);
EXTERN_ELF(fn_qsa_blocks_to_mask_bf16_gaudi2);
EXTERN_ELF(fn_qsa_select_kept_f32_gaudi2);
EXTERN_ELF(fn_qsa_expand_mask_bf16_gaudi2);
EXTERN_ELF(fn_qsa_gather_blocks_bf16_gaudi2);
EXTERN_ELF(fn_moe_mme_count_gaudi2);
EXTERN_ELF(fn_moe_mme_prefix_gaudi2);
EXTERN_ELF(fn_moe_mme_tilemap_gaudi2);
EXTERN_ELF(fn_moe_mme_place_gaudi2);
EXTERN_ELF(fn_moe_mme_prefix_direct_gaudi2);
EXTERN_ELF(fn_moe_mme_tilemap_direct_gaudi2);
EXTERN_ELF(fn_moe_mme_place_direct_gaudi2);
EXTERN_ELF(fn_hc_group_rmsnorm_bf16_gaudi2);
EXTERN_ELF(fn_hc_mix_bf16_gaudi2);
EXTERN_ELF(fn_hc_inject_bf16_gaudi2);
EXTERN_ELF(fn_gdn_conv1d_silu_1_bf16_gaudi2);
EXTERN_ELF(fn_gdn_norm_gate_bf16_gaudi2);
EXTERN_ELF(fn_router_topk10_f32_gaudi2);
EXTERN_ELF(fn_row_quant_fp8_gaudi2);
EXTERN_ELF(fn_hc_group_rmsnorm_quant_fp8_gaudi2);
EXTERN_ELF(fn_gdn_norm_gate_quant_fp8_gaudi2);
EXTERN_ELF(fn_qsa_cache_write_pool_1_bf16_gaudi2);
EXTERN_ELF(fn_fp8_gemv_bf16_gaudi2);
EXTERN_ELF(fn_fp8_dequant_bf16_gaudi2);
EXTERN_ELF(fn_moe_mme_gather_a_fp8_gaudi2);
EXTERN_ELF(fn_moe_mme_gather_w_fp8_gaudi2);
EXTERN_ELF(fn_moe_mme_act_fp8_gaudi2);
EXTERN_ELF(fn_moe_mme_join_acc_gaudi2);

namespace {
using namespace tpc_lib_api;

GlueCodeReturn CopyElf(HabanaKernelInstantiation* out, const unsigned char* start, const unsigned char* end) {
    const unsigned size = static_cast<unsigned>(end - start);
    const unsigned cap = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (cap < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!out->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(out->kernel.kernelElf, start, size);
    return GLUE_SUCCESS;
}

void MarkAllReq(HabanaKernelInstantiation* out, unsigned nin, unsigned nout) {
    for (unsigned i = 0; i < nin; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = true;
    }
    for (unsigned o = 0; o < nout; ++o) {
        std::memset(&out->outputTensorAccessPattern[o], 0, sizeof(TensorAccessPattern));
        out->outputTensorAccessPattern[o].allRequired = true;
    }
}
}  // namespace

GlueCodeReturn FnQsaPoolBlocksBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& rk = in->inputTensors[0].geometry;
    const auto& bo = in->outputTensors[0].geometry;
    if (rk.dataType != DATA_F32 || bo.dataType != DATA_BF16 || rk.dims != 2 || bo.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t S = rk.maxSizes[1];
    if (rk.maxSizes[0] != 128 || !S || (S % 4) || bo.maxSizes[0] != 128 || bo.maxSizes[1] != S / 4)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = S / 4;
    MarkAllReq(out, 5, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_pool_blocks_bf16_gaudi2_o_start, &_binary_fn_qsa_pool_blocks_bf16_gaudi2_o_end);
}

GlueCodeReturn FnQsaBlockScoresF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& sc = in->inputTensors[0].geometry;
    const auto& y = in->outputTensors[0].geometry;
    if (sc.dataType != DATA_F32 || y.dataType != DATA_F32 || sc.dims != 3 || y.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t B = sc.maxSizes[0], S = sc.maxSizes[2];
    if (!B || (B % 64) || !S || y.maxSizes[0] != B || y.maxSizes[1] != S)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = B / 64;
    out->indexSpaceGeometry[1] = S;
    MarkAllReq(out, 2, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_block_scores_f32_gaudi2_o_start, &_binary_fn_qsa_block_scores_f32_gaudi2_o_end);
}

GlueCodeReturn FnQsaBlocksToMaskBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& ids = in->inputTensors[0].geometry;
    const auto& m = in->outputTensors[0].geometry;
    if (ids.dataType != DATA_I32 || m.dataType != DATA_BF16 || ids.dims != 2 || m.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t KV = m.maxSizes[0], S = m.maxSizes[1];
    if (!KV || (KV % 128) || !S || ids.maxSizes[1] != S) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = S;
    MarkAllReq(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_blocks_to_mask_bf16_gaudi2_o_start, &_binary_fn_qsa_blocks_to_mask_bf16_gaudi2_o_end);
}

GlueCodeReturn FnQsaGatherBlocksBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& ids = in->inputTensors[2].geometry;
    const auto& ko = in->outputTensors[0].geometry;
    if (ids.dataType != DATA_I32 || ko.dataType != DATA_BF16 || ids.dims != 2 || ko.dims != 3)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t K = ids.maxSizes[0], R = ids.maxSizes[1];
    if (!K || !R || ko.maxSizes[1] != (K + 1) * 4) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = K + 1;
    out->indexSpaceGeometry[1] = R;
    MarkAllReq(out, 5, 3);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_gather_blocks_bf16_gaudi2_o_start, &_binary_fn_qsa_gather_blocks_bf16_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeCountGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& ids = in->inputTensors[0].geometry;
    const auto& cnt = in->outputTensors[0].geometry;
    if (ids.dataType != DATA_I32 || cnt.dataType != DATA_F32 || ids.dims != 1 || cnt.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t slots = ids.maxSizes[0], E = cnt.maxSizes[0], blocks = cnt.maxSizes[1];
    if (!slots || (slots % 64) || blocks != slots / 64 || !E || (E % 64)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = blocks;
    out->indexSpaceGeometry[1] = E / 64;
    MarkAllReq(out, 1, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_mme_count_gaudi2_o_start, &_binary_fn_moe_mme_count_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmePrefixGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& cnt = in->inputTensors[0].geometry;
    const uint64_t E = cnt.maxSizes[0];
    if (cnt.dataType != DATA_F32 || cnt.dims != 2 || !E || (E % 64)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = E / 64;
    MarkAllReq(out, 1, 3);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_prefix_gaudi2_o_start, &_binary_fn_moe_mme_prefix_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeTilemapGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const uint64_t tiles = in->outputTensors[0].geometry.maxSizes[0];
    if (!tiles) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = tiles;
    MarkAllReq(out, 3, 2);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_tilemap_gaudi2_o_start, &_binary_fn_moe_mme_tilemap_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmePlaceGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const uint64_t slots = in->inputTensors[0].geometry.maxSizes[0];
    if (!slots || (slots % 64)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = slots / 64;
    MarkAllReq(out, 3, 3);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_place_gaudi2_o_start, &_binary_fn_moe_mme_place_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeGatherAFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt2Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& ao = in->outputTensors[0].geometry;
    const uint64_t M = ao.maxSizes[1], per = ao.maxSizes[2];
    if (!M || (M % 8) || !per) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = M / 8;
    out->indexSpaceGeometry[1] = per;
    MarkAllReq(out, 3, 2);
    const auto* p = static_cast<const FnInt2Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 2;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    out->kernel.scalarParams[1] = static_cast<uint32_t>(p->b);
    return CopyElf(out, &_binary_fn_moe_mme_gather_a_fp8_gaudi2_o_start, &_binary_fn_moe_mme_gather_a_fp8_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeGatherWFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& wo = in->outputTensors[0].geometry;
    const uint64_t N = wo.maxSizes[1], per = wo.maxSizes[2];
    if (!N || (N % 64) || !per) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = N / 64;
    out->indexSpaceGeometry[1] = per;
    MarkAllReq(out, 3, 2);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_gather_w_fp8_gaudi2_o_start, &_binary_fn_moe_mme_gather_w_fp8_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeActFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& ao = in->outputTensors[0].geometry;
    const uint64_t M = ao.maxSizes[1], per = ao.maxSizes[2];
    if (!M || (M % 4) || !per) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = M / 4;
    out->indexSpaceGeometry[1] = per;
    MarkAllReq(out, 4, 2);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_act_fp8_gaudi2_o_start, &_binary_fn_moe_mme_act_fp8_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeJoinAccGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 6) { in->inputTensorNr = 6; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt2Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& y = in->outputTensors[0].geometry;
    const uint64_t H = y.maxSizes[0], S = y.maxSizes[1];
    if (!H || (H % 128) || !S) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = H / 128;
    out->indexSpaceGeometry[1] = S;
    MarkAllReq(out, 6, 1);
    const auto* p = static_cast<const FnInt2Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 2;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    out->kernel.scalarParams[1] = static_cast<uint32_t>(p->b);
    return CopyElf(out, &_binary_fn_moe_mme_join_acc_gaudi2_o_start, &_binary_fn_moe_mme_join_acc_gaudi2_o_end);
}

GlueCodeReturn FnQsaSelectKeptF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& sc = in->inputTensors[0].geometry;
    const auto& kp = in->outputTensors[1].geometry;
    if (sc.dataType != DATA_F32 || kp.dataType != DATA_F32 || sc.dims != 3 || kp.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t B = sc.maxSizes[0], S = sc.maxSizes[2];
    if (!B || (B % 256) || !S || kp.maxSizes[0] != B || kp.maxSizes[1] != S)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = S;
    MarkAllReq(out, 2, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_select_kept_f32_gaudi2_o_start, &_binary_fn_qsa_select_kept_f32_gaudi2_o_end);
}

GlueCodeReturn FnQsaExpandMaskBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& kw = in->inputTensors[0].geometry;
    const auto& m = in->outputTensors[0].geometry;
    if (kw.dataType != DATA_F32 || m.dataType != DATA_BF16 || kw.dims != 2 || m.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t KV = m.maxSizes[0], S = m.maxSizes[1];
    if (!KV || (KV % 128) || !S || kw.maxSizes[0] != KV || kw.maxSizes[1] != S)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = S;
    MarkAllReq(out, 2, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_expand_mask_bf16_gaudi2_o_start, &_binary_fn_qsa_expand_mask_bf16_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmePrefixDirectGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const auto& cnt = in->inputTensors[0].geometry;
    const uint64_t E = cnt.maxSizes[0];
    if (cnt.dataType != DATA_F32 || cnt.dims != 2 || !E || (E % 64)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = E / 64;
    MarkAllReq(out, 1, 3);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_prefix_direct_gaudi2_o_start, &_binary_fn_moe_mme_prefix_direct_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmeTilemapDirectGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const uint64_t tiles = in->outputTensors[0].geometry.maxSizes[0];
    if (!tiles) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = tiles;
    MarkAllReq(out, 3, 2);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_tilemap_direct_gaudi2_o_start, &_binary_fn_moe_mme_tilemap_direct_gaudi2_o_end);
}

GlueCodeReturn FnMoeMmePlaceDirectGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize < sizeof(FnInt1Param))
        return GLUE_MISSING_PRIVATE_STRUCTURE;
    const uint64_t slots = in->inputTensors[0].geometry.maxSizes[0];
    if (!slots || (slots % 64)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = slots / 64;
    MarkAllReq(out, 3, 3);
    const auto* p = static_cast<const FnInt1Param*>(in->nodeParams.nodeParams);
    out->kernel.paramsNr = 1;
    out->kernel.scalarParams[0] = static_cast<uint32_t>(p->a);
    return CopyElf(out, &_binary_fn_moe_mme_place_direct_gaudi2_o_start, &_binary_fn_moe_mme_place_direct_gaudi2_o_end);
}

GlueCodeReturn FnHcGroupRmsnormBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || x.dims != 3) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = x.maxSizes[1];
    out->indexSpaceGeometry[1] = x.maxSizes[2];
    MarkAllReq(out, 2, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_hc_group_rmsnorm_bf16_gaudi2_o_start, &_binary_fn_hc_group_rmsnorm_bf16_gaudi2_o_end);
}

GlueCodeReturn FnHcMixBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& hn = in->inputTensors[0].geometry;
    if (hn.dataType != DATA_BF16 || hn.dims != 3 || (hn.maxSizes[0] % 128)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = hn.maxSizes[0] / 128;
    out->indexSpaceGeometry[1] = hn.maxSizes[2];
    MarkAllReq(out, 2, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_hc_mix_bf16_gaudi2_o_start, &_binary_fn_hc_mix_bf16_gaudi2_o_end);
}

GlueCodeReturn FnHcInjectBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& h = in->inputTensors[0].geometry;
    if (h.dataType != DATA_BF16 || h.dims != 3 || (h.maxSizes[0] % 128)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = h.maxSizes[0] / 128;
    out->indexSpaceGeometry[1] = h.maxSizes[2];
    MarkAllReq(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_hc_inject_bf16_gaudi2_o_start, &_binary_fn_hc_inject_bf16_gaudi2_o_end);
}

GlueCodeReturn FnGdnConv1dSilu1Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[1].geometry;
    if (x.dataType != DATA_BF16 || (x.maxSizes[0] % 128)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = x.maxSizes[0] / 128;
    MarkAllReq(out, 3, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_conv1d_silu_1_bf16_gaudi2_o_start, &_binary_fn_gdn_conv1d_silu_1_bf16_gaudi2_o_end);
}

GlueCodeReturn FnGdnNormGateBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& c = in->inputTensors[0].geometry;
    if (c.dataType != DATA_BF16 || c.dims != 2 || c.maxSizes[0] != 128) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = c.maxSizes[1];
    MarkAllReq(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_norm_gate_bf16_gaudi2_o_start, &_binary_fn_gdn_norm_gate_bf16_gaudi2_o_end);
}

GlueCodeReturn FnRouterTopk10F32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& l = in->inputTensors[0].geometry;
    if (l.dataType != DATA_BF16 || l.dims != 2 || l.maxSizes[0] != 512) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = l.maxSizes[1];
    MarkAllReq(out, 1, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_router_topk10_f32_gaudi2_o_start, &_binary_fn_router_topk10_f32_gaudi2_o_end);
}

GlueCodeReturn FnRowQuantFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || x.dims != 2 || (x.maxSizes[0] % 64)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = x.maxSizes[1];
    MarkAllReq(out, 1, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_row_quant_fp8_gaudi2_o_start, &_binary_fn_row_quant_fp8_gaudi2_o_end);
}

GlueCodeReturn FnHcGroupRmsnormQuantFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || x.dims != 3 || (x.maxSizes[0] % 256)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = x.maxSizes[2];
    MarkAllReq(out, 2, 3);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_hc_group_rmsnorm_quant_fp8_gaudi2_o_start, &_binary_fn_hc_group_rmsnorm_quant_fp8_gaudi2_o_end);
}

GlueCodeReturn FnGdnNormGateQuantFp8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& c = in->inputTensors[0].geometry;
    if (c.dataType != DATA_BF16 || c.dims != 3 || c.maxSizes[0] != 128 || (c.maxSizes[1] % 2)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = c.maxSizes[2];
    MarkAllReq(out, 3, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_gdn_norm_gate_quant_fp8_gaudi2_o_start, &_binary_fn_gdn_norm_gate_quant_fp8_gaudi2_o_end);
}

GlueCodeReturn FnQsaCacheWritePool1Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 13) { in->inputTensorNr = 13; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    MarkAllReq(out, 13, 2);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_cache_write_pool_1_bf16_gaudi2_o_start, &_binary_fn_qsa_cache_write_pool_1_bf16_gaudi2_o_end);
}

GlueCodeReturn FnFp8GemvBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& w = in->inputTensors[1].geometry;
    if (w.dataType != DATA_F8_143 || w.dims != 2 || (w.maxSizes[0] % 64)) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = (w.maxSizes[1] + 31) / 32;
    MarkAllReq(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_fp8_gemv_bf16_gaudi2_o_start, &_binary_fn_fp8_gemv_bf16_gaudi2_o_end);
}

GlueCodeReturn FnFp8DequantBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& r = in->inputTensors[0].geometry;
    if (r.dataType != DATA_BF16 || r.dims != 2) return GLUE_INCOMPATIBLE_DATA_TYPE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = (r.maxSizes[0] + 127) / 128;
    out->indexSpaceGeometry[1] = r.maxSizes[1];
    MarkAllReq(out, 3, 1);
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_fp8_dequant_bf16_gaudi2_o_start, &_binary_fn_fp8_dequant_bf16_gaudi2_o_end);
}
