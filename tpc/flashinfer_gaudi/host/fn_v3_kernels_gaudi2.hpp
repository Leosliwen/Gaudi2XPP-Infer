// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tpc_kernel_lib_interface.h>
#include <cstdint>

struct FnInt1Param { int32_t a; };
struct FnInt2Param { int32_t a; int32_t b; };

#define DECL_FN_KERNEL(Cls, Guid) \
class Cls { \
public: \
    static constexpr const char* name = Guid; \
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params, \
                                                 tpc_lib_api::HabanaKernelInstantiation* instance); \
}

DECL_FN_KERNEL(FnQsaPoolBlocksBf16Gaudi2, "fn_qsa_pool_blocks_bf16_gaudi2");
DECL_FN_KERNEL(FnQsaBlockScoresF32Gaudi2, "fn_qsa_block_scores_f32_gaudi2");
DECL_FN_KERNEL(FnQsaBlocksToMaskBf16Gaudi2, "fn_qsa_blocks_to_mask_bf16_gaudi2");
DECL_FN_KERNEL(FnQsaSelectKeptF32Gaudi2, "fn_qsa_select_kept_f32_gaudi2");
DECL_FN_KERNEL(FnQsaExpandMaskBf16Gaudi2, "fn_qsa_expand_mask_bf16_gaudi2");
DECL_FN_KERNEL(FnQsaGatherBlocksBf16Gaudi2, "fn_qsa_gather_blocks_bf16_gaudi2");
DECL_FN_KERNEL(FnMoeMmeCountGaudi2, "fn_moe_mme_count_gaudi2");
DECL_FN_KERNEL(FnMoeMmePrefixGaudi2, "fn_moe_mme_prefix_gaudi2");
DECL_FN_KERNEL(FnMoeMmeTilemapGaudi2, "fn_moe_mme_tilemap_gaudi2");
DECL_FN_KERNEL(FnMoeMmePlaceGaudi2, "fn_moe_mme_place_gaudi2");
DECL_FN_KERNEL(FnMoeMmePrefixDirectGaudi2, "fn_moe_mme_prefix_direct_gaudi2");
DECL_FN_KERNEL(FnMoeMmeTilemapDirectGaudi2, "fn_moe_mme_tilemap_direct_gaudi2");
DECL_FN_KERNEL(FnMoeMmePlaceDirectGaudi2, "fn_moe_mme_place_direct_gaudi2");
DECL_FN_KERNEL(FnMoeMmeGatherAFp8Gaudi2, "fn_moe_mme_gather_a_fp8_gaudi2");
DECL_FN_KERNEL(FnMoeMmeGatherWFp8Gaudi2, "fn_moe_mme_gather_w_fp8_gaudi2");
DECL_FN_KERNEL(FnMoeMmeActFp8Gaudi2, "fn_moe_mme_act_fp8_gaudi2");
DECL_FN_KERNEL(FnMoeMmeJoinAccGaudi2, "fn_moe_mme_join_acc_gaudi2");
DECL_FN_KERNEL(FnHcGroupRmsnormBf16Gaudi2, "fn_hc_group_rmsnorm_bf16_gaudi2");
DECL_FN_KERNEL(FnHcMixBf16Gaudi2, "fn_hc_mix_bf16_gaudi2");
DECL_FN_KERNEL(FnHcInjectBf16Gaudi2, "fn_hc_inject_bf16_gaudi2");
DECL_FN_KERNEL(FnGdnConv1dSilu1Bf16Gaudi2, "fn_gdn_conv1d_silu_1_bf16_gaudi2");
DECL_FN_KERNEL(FnGdnNormGateBf16Gaudi2, "fn_gdn_norm_gate_bf16_gaudi2");
DECL_FN_KERNEL(FnRouterTopk10F32Gaudi2, "fn_router_topk10_f32_gaudi2");
DECL_FN_KERNEL(FnRowQuantFp8Gaudi2, "fn_row_quant_fp8_gaudi2");
DECL_FN_KERNEL(FnHcGroupRmsnormQuantFp8Gaudi2, "fn_hc_group_rmsnorm_quant_fp8_gaudi2");
DECL_FN_KERNEL(FnGdnNormGateQuantFp8Gaudi2, "fn_gdn_norm_gate_quant_fp8_gaudi2");
DECL_FN_KERNEL(FnQsaCacheWritePool1Bf16Gaudi2, "fn_qsa_cache_write_pool_1_bf16_gaudi2");
DECL_FN_KERNEL(FnFp8GemvBf16Gaudi2, "fn_fp8_gemv_bf16_gaudi2");
DECL_FN_KERNEL(FnFp8DequantBf16Gaudi2, "fn_fp8_dequant_bf16_gaudi2");
#undef DECL_FN_KERNEL
