// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tpc_kernel_lib_interface.h>

class FnMoeFp8GuSiluGaudi2 {
public:
    static constexpr const char* name = "fn_moe_fp8_gu_silu_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params,
                                                 tpc_lib_api::HabanaKernelInstantiation* instance);
};

class FnMoeFp8DnAccGaudi2 {
public:
    static constexpr const char* name = "fn_moe_fp8_dn_acc_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params,
                                                 tpc_lib_api::HabanaKernelInstantiation* instance);
};

class FnQsaGatherBatchBf16Gaudi2 {
public:
    static constexpr const char* name = "fn_qsa_gather_batch_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params,
                                                 tpc_lib_api::HabanaKernelInstantiation* instance);
};
