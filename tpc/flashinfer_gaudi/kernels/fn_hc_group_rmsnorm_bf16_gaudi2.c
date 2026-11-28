// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor x, tensor w, tensor y) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const float inv_h = 1.0f / (float)H;

    for (int s = begin[1]; s < end[1]; ++s) {
        for (int c = begin[0]; c < end[0]; ++c) {
            float64 acc = 0.0f;
            for (int d = 0; d < H; d += 128) {
                int5 xp = {d, c, s, 0, 0};
                const bfloat128 xb = v_bf16_ld_tnsr_b(xp, x);
                const float64 x0 = fn_bf16_to_f32_lo64(xb);
                const float64 x1 = fn_bf16_to_f32_hi64(xb);
                acc = v_f32_mac_b(x0, x0, acc);
                acc = v_f32_mac_b(x1, x1, acc);
            }
            const float64 irms = fn_rsqrt_f32(v_f32_reduce_add(acc) * inv_h + 1.0e-6f);
            for (int d = 0; d < H; d += 128) {
                int5 xp = {d, c, s, 0, 0};
                int5 wp = {d, c, 0, 0, 0};
                const bfloat128 xb = v_bf16_ld_tnsr_b(xp, x);
                const bfloat128 wb = v_bf16_ld_tnsr_b(wp, w);
                float128 out;
                out.v1 = (fn_bf16_to_f32_lo64(xb) * irms) * (1.0f + fn_bf16_to_f32_lo64(wb));
                out.v2 = (fn_bf16_to_f32_hi64(xb) * irms) * (1.0f + fn_bf16_to_f32_hi64(wb));
                v_bf16_st_tnsr(xp, y, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
            }
        }
    }
}
