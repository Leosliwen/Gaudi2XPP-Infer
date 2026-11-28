// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor conv_in, tensor qkv_raw, tensor conv_w, tensor qkv_act, tensor conv_out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    for (int b = begin[0]; b < end[0]; ++b) {
        const int d = b << 7;
        int5 p0 = {d, 0, 0, 0, 0}, p1 = {d, 1, 0, 0, 0}, p2 = {d, 2, 0, 0, 0}, p3 = {d, 3, 0, 0, 0};
        const bfloat128 x0 = v_bf16_ld_tnsr_b(p0, conv_in);
        const bfloat128 x1 = v_bf16_ld_tnsr_b(p1, conv_in);
        const bfloat128 x2 = v_bf16_ld_tnsr_b(p2, conv_in);
        const bfloat128 x3 = v_bf16_ld_tnsr_b(p0, qkv_raw);

        // Shift conv state: [x1, x2, x3]
        v_bf16_st_tnsr(p0, conv_out, x1);
        v_bf16_st_tnsr(p1, conv_out, x2);
        v_bf16_st_tnsr(p2, conv_out, x3);

        const bfloat128 w0 = v_bf16_ld_tnsr_b(p0, conv_w);
        const bfloat128 w1 = v_bf16_ld_tnsr_b(p1, conv_w);
        const bfloat128 w2 = v_bf16_ld_tnsr_b(p2, conv_w);
        const bfloat128 w3 = v_bf16_ld_tnsr_b(p3, conv_w);

        float64 a0 = fn_bf16_to_f32_lo64(x0) * fn_bf16_to_f32_lo64(w0);
        float64 a1 = fn_bf16_to_f32_hi64(x0) * fn_bf16_to_f32_hi64(w0);
        a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(x1), fn_bf16_to_f32_lo64(w1), a0);
        a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(x1), fn_bf16_to_f32_hi64(w1), a1);
        a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(x2), fn_bf16_to_f32_lo64(w2), a0);
        a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(x2), fn_bf16_to_f32_hi64(w2), a1);
        a0 = v_f32_mac_b(fn_bf16_to_f32_lo64(x3), fn_bf16_to_f32_lo64(w3), a0);
        a1 = v_f32_mac_b(fn_bf16_to_f32_hi64(x3), fn_bf16_to_f32_hi64(w3), a1);

        float128 out;
        out.v1 = fn_silu_f32(a0);
        out.v2 = fn_silu_f32(a1);
        v_bf16_st_tnsr(p0, qkv_act, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
    }
}
