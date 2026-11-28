// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor core_b, tensor gdn_nw, tensor z, tensor gated) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    int5 wp = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wp, gdn_nw);
    const float64 w0 = fn_bf16_to_f32_lo64(wb);
    const float64 w1 = fn_bf16_to_f32_hi64(wb);

    for (int r = begin[0]; r < end[0]; ++r) {
        int5 p = {0, r, 0, 0, 0};
        const bfloat128 cb = v_bf16_ld_tnsr_b(p, core_b);
        const bfloat128 zb = v_bf16_ld_tnsr_b(p, z);
        const float64 c0 = fn_bf16_to_f32_lo64(cb);
        const float64 c1 = fn_bf16_to_f32_hi64(cb);
        const float64 sq = v_f32_reduce_add(c0 * c0 + c1 * c1);
        const float64 irms = fn_rsqrt_f32(sq * (1.0f / 128.0f) + 1.0e-6f);

        float128 out;
        out.v1 = (c0 * irms * w0) * fn_sigmoid_f32(fn_bf16_to_f32_lo64(zb));
        out.v2 = (c1 * irms * w1) * fn_sigmoid_f32(fn_bf16_to_f32_hi64(zb));
        v_bf16_st_tnsr(p, gated, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
    }
}
