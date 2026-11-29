// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tpc_kernel_lib_interface.h>

#define DECL_V9_KERNEL(Cls, Guid) \
class Cls { \
public: \
    static constexpr const char* name = Guid; \
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params, \
                                                 tpc_lib_api::HabanaKernelInstantiation* instance); \
}

DECL_V9_KERNEL(FnGdnConv1dSiluTBf16Gaudi2, "fn_gdn_conv1d_silu_t_bf16_gaudi2");
DECL_V9_KERNEL(FnGdnVerifyTF32Gaudi2, "fn_gdn_verify_t_f32_gaudi2");
DECL_V9_KERNEL(FnGdnCommitTF32Gaudi2, "fn_gdn_commit_t_f32_gaudi2");
DECL_V9_KERNEL(FnQsaCacheWritePoolTBf16Gaudi2, "fn_qsa_cache_write_pool_t_bf16_gaudi2");
DECL_V9_KERNEL(FnMoeDedupTGaudi2, "fn_moe_dedup_t_gaudi2");
DECL_V9_KERNEL(FnMoeFp8GuSiluTGaudi2, "fn_moe_fp8_gu_silu_t_gaudi2");
DECL_V9_KERNEL(FnMoeFp8DnAccTGaudi2, "fn_moe_fp8_dn_acc_t_gaudi2");
DECL_V9_KERNEL(FnMoeFp8DnJoinTGaudi2, "fn_moe_fp8_dn_join_t_gaudi2");
#undef DECL_V9_KERNEL
