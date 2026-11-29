// SPDX-License-Identifier: Apache-2.0
// g2fn V9: T-token causal depthwise conv1d (K=4) + SiLU, preserving read-only conv_in and writing conv_pad [T+3, CD].
// Inputs (dim 0 fastest): conv_in [CD, 3] bf16, qkv_raw [CD, T] bf16, conv_w [CD, 4] bf16
// Outputs: qkv_act [CD, T] bf16, conv_pad [CD, T + 3] bf16. Index space: 1D [CD / 128].
#include "fn_v7_math.h"

void main(tensor conv_in, tensor qkv_raw, tensor conv_w, tensor qkv_act, tensor conv_pad) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int T = get_dim_size(qkv_raw, 1);

    for (int b = begin[0]; b < end[0]; ++b) {
        const int d = b << 7;
        int5 p0 = {d, 0, 0, 0, 0}, p1 = {d, 1, 0, 0, 0}, p2 = {d, 2, 0, 0, 0}, p3 = {d, 3, 0, 0, 0};
        bfloat128 r0 = v_bf16_ld_tnsr_b(p0, conv_in);
        bfloat128 r1 = v_bf16_ld_tnsr_b(p1, conv_in);
        bfloat128 r2 = v_bf16_ld_tnsr_b(p2, conv_in);
        v_bf16_st_tnsr(p0, conv_pad, r0);
        v_bf16_st_tnsr(p1, conv_pad, r1);
        v_bf16_st_tnsr(p2, conv_pad, r2);

        const bfloat128 w0 = v_bf16_ld_tnsr_b(p0, conv_w);
        const bfloat128 w1 = v_bf16_ld_tnsr_b(p1, conv_w);
        const bfloat128 w2 = v_bf16_ld_tnsr_b(p2, conv_w);
        const bfloat128 w3 = v_bf16_ld_tnsr_b(p3, conv_w);
        const float64 w0_lo = fn_bf16_to_f32_lo64(w0), w0_hi = fn_bf16_to_f32_hi64(w0);
        const float64 w1_lo = fn_bf16_to_f32_lo64(w1), w1_hi = fn_bf16_to_f32_hi64(w1);
        const float64 w2_lo = fn_bf16_to_f32_lo64(w2), w2_hi = fn_bf16_to_f32_hi64(w2);
        const float64 w3_lo = fn_bf16_to_f32_lo64(w3), w3_hi = fn_bf16_to_f32_hi64(w3);

        for (int t = 0; t < T; ++t) {
            int5 tp = {d, t, 0, 0, 0};
            int5 pp = {d, t + 3, 0, 0, 0};
            const bfloat128 r3 = v_bf16_ld_tnsr_b(tp, qkv_raw);
            v_bf16_st_tnsr(pp, conv_pad, r3);

            float64 a0 = fn_bf16_to_f32_lo64(r0) * w0_lo;
            float64 a1 = fn_bf16_to_f32_hi64(r0) * w0_hi;
            a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(r1), w1_lo, a0);
            a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(r1), w1_hi, a1);
            a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(r2), w2_lo, a0);
            a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(r2), w2_hi, a1);
            a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(r3), w3_lo, a0);
            a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(r3), w3_hi, a1);

            float128 out;
            out.v1 = fn_silu_f32(a0);
            out.v2 = fn_silu_f32(a1);
            v_bf16_st_tnsr(tp, qkv_act, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));

            r0 = r1;
            r1 = r2;
            r2 = r3;
        }
    }
}
