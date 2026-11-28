// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor hyper_in, tensor block_out, tensor ij_raw, tensor hyper_out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int C = get_dim_size(hyper_in, 1);
    const float inv_c = 1.0f / (float)C;

    for (int s = begin[1]; s < end[1]; ++s) {
        float64 iw[4];
        for (int c = 0; c < C; ++c) {
            int5 cp = {c, s, 0, 0, 0};
            const float v = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(cp, ij_raw));
            iw[c] = 2.0f * fn_sigmoid_f32((float64)(v * inv_c));
        }
        for (int b = begin[0]; b < end[0]; ++b) {
            const int d = b << 7;
            int5 bp = {d, s, 0, 0, 0};
            const bfloat128 bb = v_bf16_ld_tnsr_b(bp, block_out);
            const float64 b0 = fn_bf16_to_f32_lo64(bb);
            const float64 b1 = fn_bf16_to_f32_hi64(bb);
            for (int c = 0; c < C; ++c) {
                int5 hp = {d, c, s, 0, 0};
                const bfloat128 hb = v_bf16_ld_tnsr_b(hp, hyper_in);
                float128 out;
                out.v1 = v_f32_mac_b(b0, iw[c], fn_bf16_to_f32_lo64(hb));
                out.v2 = v_f32_mac_b(b1, iw[c], fn_bf16_to_f32_hi64(hb));
                v_bf16_st_tnsr(hp, hyper_out, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
            }
        }
    }
}
