// SPDX-License-Identifier: Apache-2.0
// Inputs: x [K, S] bf16 (K % 64 == 0) -> codes [K, S] f8, scale [1, S] f32. Index space: 1D [S].
#include "fn_v7_math.h"

void main(tensor x, tensor codes, tensor scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int K = get_dim_size(x, 0);
    const int full128 = (K / 128) * 128;
    const int full256 = (K / 256) * 256;
    const int tail = K - full256;

    for (int s = begin[0]; s < end[0]; ++s) {
        float64 peak = 0.0f;
        for (int k = 0; k < full128; k += 128) {
            int5 xp = {k, s, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(xp, x);
            const float64 v0 = fn_bf16_to_f32_lo64(xb);
            const float64 v1 = fn_bf16_to_f32_hi64(xb);
            peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v0, 0.0f, -v0, v0));
            peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v1, 0.0f, -v1, v1));
        }
        if (K > full128) {
            int5 xp = {full128, s, 0, 0, 0};
            const float64 v0 = fn_bf16_to_f32_lo64(v_bf16_ld_tnsr_b(xp, x));
            peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v0, 0.0f, -v0, v0));
        }
        const float64 sc = v_f32_reduce_max(peak) * (1.0f / 240.0f) + 1.0e-30f;
        const float64 inv = 1.0f / sc;
        int5 sp = {0, s, 0, 0, 0};
        v_f32_st_tnsr_partial(sp, scale, sc, 0, 0);

        for (int k = 0; k < full256; k += 256) {
            int5 p0 = {k, s, 0, 0, 0}, p1 = {k + 128, s, 0, 0, 0};
            const bfloat128 b0 = v_bf16_ld_tnsr_b(p0, x);
            const bfloat128 b1 = v_bf16_ld_tnsr_b(p1, x);
            float256 fv;
            fv.v1 = fn_bf16_to_f32_lo64(b0) * inv;
            fv.v2 = fn_bf16_to_f32_hi64(b0) * inv;
            fv.v3 = fn_bf16_to_f32_lo64(b1) * inv;
            fv.v4 = fn_bf16_to_f32_hi64(b1) * inv;
            v_f8_st_tnsr(p0, codes, v_convert_f32_to_f8_all_b(fv, SW_LINEAR));
        }
        if (tail > 0) {
            int5 p0 = {full256, s, 0, 0, 0};
            const bfloat128 b0 = v_bf16_ld_tnsr_b(p0, x);
            float256 fv;
            fv.v1 = fn_bf16_to_f32_lo64(b0) * inv;
            fv.v2 = (tail >= 128) ? (fn_bf16_to_f32_hi64(b0) * inv) : (float64)0.0f;
            if (tail >= 192) {
                int5 p1 = {full256 + 128, s, 0, 0, 0};
                fv.v3 = fn_bf16_to_f32_lo64(v_bf16_ld_tnsr_b(p1, x)) * inv;
            } else {
                fv.v3 = (float64)0.0f;
            }
            fv.v4 = (float64)0.0f;
            v_f8_st_tnsr_partial(p0, codes, v_convert_f32_to_f8_all_b(fv, SW_LINEAR),
                                 (unsigned char)(tail - 1), 0);
        }
    }
}
