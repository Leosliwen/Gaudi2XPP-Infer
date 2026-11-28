// SPDX-License-Identifier: Apache-2.0
#include "fn_flashnext_kernels_gaudi2.hpp"

#include <cstring>

extern unsigned char _binary_fn_moe_fp8_gu_silu_gaudi2_o_start;
extern unsigned char _binary_fn_moe_fp8_gu_silu_gaudi2_o_end;
extern unsigned char _binary_fn_moe_fp8_dn_acc_gaudi2_o_start;
extern unsigned char _binary_fn_moe_fp8_dn_acc_gaudi2_o_end;
extern unsigned char _binary_fn_qsa_gather_batch_bf16_gaudi2_o_start;
extern unsigned char _binary_fn_qsa_gather_batch_bf16_gaudi2_o_end;

namespace {
tpc_lib_api::GlueCodeReturn CopyElf(tpc_lib_api::HabanaKernelInstantiation* out,
                                    const unsigned char* start, const unsigned char* end) {
    const unsigned size = static_cast<unsigned>(end - start);
    const unsigned cap = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (cap < size) return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!out->kernel.kernelElf) return tpc_lib_api::GLUE_FAILED;
    std::memcpy(out->kernel.kernelElf, start, size);
    return tpc_lib_api::GLUE_SUCCESS;
}
}  // namespace

tpc_lib_api::GlueCodeReturn FnMoeFp8GuSiluGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& x = in->inputTensors[0].geometry;
    const auto& idx = in->inputTensors[1].geometry;
    const auto& w0 = in->inputTensors[2].geometry;
    const auto& w1 = in->inputTensors[3].geometry;
    const auto& s = in->inputTensors[4].geometry;
    const auto& act = in->outputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || idx.dataType != DATA_I32 || w0.dataType != DATA_F8_143 ||
        w1.dataType != DATA_F8_143 || s.dataType != DATA_F32 || act.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (x.dims != 1 || idx.dims != 1 || w0.dims != 3 || w1.dims != 3 || s.dims != 2 || act.dims != 2)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t H = x.maxSizes[0];
    const uint64_t K = idx.maxSizes[0];
    const uint64_t I = act.maxSizes[0];
    const uint64_t E0 = w0.maxSizes[2], E1 = w1.maxSizes[2];
    if (!H || (H % 256) || H > 4096 || !K || !I || (I % 128) || act.maxSizes[1] != K ||
        w0.maxSizes[0] != H || w0.maxSizes[1] != 2 * I ||
        w1.maxSizes[0] != H || w1.maxSizes[1] != 2 * I ||
        s.maxSizes[0] != 2 * I || s.maxSizes[1] != E0 + E1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = static_cast<uint64_t>(K * (I / 32));
    for (unsigned i = 0; i < 5; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = true;
    }
    std::memset(&out->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    out->outputTensorAccessPattern[0].allRequired = true;
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_fp8_gu_silu_gaudi2_o_start, &_binary_fn_moe_fp8_gu_silu_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnMoeFp8DnAccGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 6) { in->inputTensorNr = 6; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& act = in->inputTensors[0].geometry;
    const auto& idx = in->inputTensors[1].geometry;
    const auto& wk = in->inputTensors[2].geometry;
    const auto& w = in->inputTensors[3].geometry;
    const auto& s = in->inputTensors[4].geometry;
    const auto& sh = in->inputTensors[5].geometry;
    const auto& y = in->outputTensors[0].geometry;
    if (act.dataType != DATA_BF16 || idx.dataType != DATA_I32 || wk.dataType != DATA_F32 ||
        w.dataType != DATA_F8_143 || s.dataType != DATA_F32 || sh.dataType != DATA_BF16 ||
        y.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (act.dims != 2 || idx.dims != 1 || wk.dims != 1 || w.dims != 3 || s.dims != 2 || sh.dims != 1 || y.dims != 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t I_pad = act.maxSizes[0];
    const uint64_t K = act.maxSizes[1];
    const uint64_t I = w.maxSizes[0];
    const uint64_t H = y.maxSizes[0];
    const uint64_t E = w.maxSizes[2];
    if (!I || (I % 128) || I_pad != I || I_pad > 2048 || !K || !H || (H % 64) ||
        idx.maxSizes[0] != K || wk.maxSizes[0] != K ||
        w.maxSizes[1] != H ||
        s.maxSizes[0] != H || s.maxSizes[1] != E || sh.maxSizes[0] != H)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = H / 16;
    for (unsigned i = 0; i < 6; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = true;
    }
    std::memset(&out->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    out->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out->outputTensorAccessPattern[0].mapping[0].a = 16;
    out->outputTensorAccessPattern[0].mapping[0].start_b = 0;
    out->outputTensorAccessPattern[0].mapping[0].end_b = 15;
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_moe_fp8_dn_acc_gaudi2_o_start, &_binary_fn_moe_fp8_dn_acc_gaudi2_o_end);
}

tpc_lib_api::GlueCodeReturn FnQsaGatherBatchBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 3) { in->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& kc = in->inputTensors[0].geometry;
    const auto& vc = in->inputTensors[1].geometry;
    const auto& sel = in->inputTensors[2].geometry;
    const auto& ko = in->outputTensors[0].geometry;
    const auto& vo = in->outputTensors[1].geometry;
    const auto& mo = in->outputTensors[2].geometry;
    if (kc.dataType != DATA_BF16 || vc.dataType != DATA_BF16 || sel.dataType != DATA_I32 ||
        ko.dataType != DATA_BF16 || vo.dataType != DATA_BF16 || mo.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (kc.dims != 3 || vc.dims != 3 || sel.dims != 2 || ko.dims != 3 || vo.dims != 3 || mo.dims != 2)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t D = kc.maxSizes[0], NKV = kc.maxSizes[1], cap = kc.maxSizes[2];
    const uint64_t B = sel.maxSizes[0], R = sel.maxSizes[1];
    if (D != 256 || !NKV || !cap || !B || (B % 4) || !R ||
        vc.maxSizes[0] != D || vc.maxSizes[1] != NKV || vc.maxSizes[2] != cap ||
        ko.maxSizes[0] != D || ko.maxSizes[1] != B || ko.maxSizes[2] != NKV * R ||
        vo.maxSizes[0] != D || vo.maxSizes[1] != B || vo.maxSizes[2] != NKV * R ||
        mo.maxSizes[0] != B || mo.maxSizes[1] != R)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;

    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = B / 4;
    out->indexSpaceGeometry[1] = R;
    for (unsigned i = 0; i < 3; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = true;
    }
    for (unsigned o = 0; o < 3; ++o) {
        std::memset(&out->outputTensorAccessPattern[o], 0, sizeof(TensorAccessPattern));
        out->outputTensorAccessPattern[o].allRequired = true;
    }
    out->kernel.paramsNr = 0;
    return CopyElf(out, &_binary_fn_qsa_gather_batch_bf16_gaudi2_o_start, &_binary_fn_qsa_gather_batch_bf16_gaudi2_o_end);
}
