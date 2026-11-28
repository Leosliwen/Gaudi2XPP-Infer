// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor x, tensor w, tensor hn3, tensor hn_f8, tensor hn_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int C = get_dim_size(x, 1);
    const float inv_h = 1.0f / (float)H;

    for (int s = begin[0]; s < end[0]; ++s) {
        float64 peak = 0.0f;
        for (int c = 0; c < C; ++c) {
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
                v_bf16_st_tnsr(xp, hn3, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
                peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(out.v1, 0.0f, -out.v1, out.v1));
                peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(out.v2, 0.0f, -out.v2, out.v2));
            }
        }
        const float64 sc = v_f32_reduce_max(peak) * (1.0f / 240.0f) + 1.0e-30f;
        const float64 inv = 1.0f / sc;
        int5 sp = {0, s, 0, 0, 0};
        v_f32_st_tnsr_partial(sp, hn_scale, sc, 0, 0);

        for (int c = 0; c < C; ++c) {
            const int base = c * H;
            for (int d = 0; d < H; d += 256) {
                int5 p0 = {d, c, s, 0, 0}, p1 = {d + 128, c, s, 0, 0};
                const bfloat128 b0 = v_bf16_ld_tnsr_b(p0, hn3);
                const bfloat128 b1 = v_bf16_ld_tnsr_b(p1, hn3);
                float256 fv;
                fv.v1 = fn_bf16_to_f32_lo64(b0) * inv;
                fv.v2 = fn_bf16_to_f32_hi64(b0) * inv;
                fv.v3 = fn_bf16_to_f32_lo64(b1) * inv;
                fv.v4 = fn_bf16_to_f32_hi64(b1) * inv;
                int5 fp = {base + d, s, 0, 0, 0};
                v_f8_st_tnsr(fp, hn_f8, v_convert_f32_to_f8_all_b(fv, SW_LINEAR));
            }
        }
    }
}
