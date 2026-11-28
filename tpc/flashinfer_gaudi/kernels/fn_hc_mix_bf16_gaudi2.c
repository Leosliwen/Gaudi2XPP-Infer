// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor hn, tensor mw_raw, tensor mixed) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int C = get_dim_size(hn, 1);
    const float inv_c = 1.0f / (float)C;

    for (int s = begin[1]; s < end[1]; ++s) {
        for (int b = begin[0]; b < end[0]; ++b) {
            const int d = b << 7;
            float64 acc0 = 0.0f, acc1 = 0.0f;
            for (int c = 0; c < C; ++c) {
                int5 p = {d, c, s, 0, 0};
                const bfloat128 hb = v_bf16_ld_tnsr_b(p, hn);
                const bfloat128 mb = v_bf16_ld_tnsr_b(p, mw_raw);
                acc0 = v_f32_mac_b(fn_sigmoid_f32(fn_bf16_to_f32_lo64(mb)), fn_bf16_to_f32_lo64(hb), acc0);
                acc1 = v_f32_mac_b(fn_sigmoid_f32(fn_bf16_to_f32_hi64(mb)), fn_bf16_to_f32_hi64(hb), acc1);
            }
            float128 out;
            out.v1 = acc0 * inv_c;
            out.v2 = acc1 * inv_c;
            int5 op = {d, s, 0, 0, 0};
            v_bf16_st_tnsr(op, mixed, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
        }
    }
}
