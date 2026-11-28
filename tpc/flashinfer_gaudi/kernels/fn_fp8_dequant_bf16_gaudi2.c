// SPDX-License-Identifier: Apache-2.0
// g2fn V8.1: 1-pass 24-TPC BF16 dequantization for unscaled FP8 MME prefill GEMMs.
// Inputs (TPC dim 0 fastest):
//   raw    [N, S]  bf16
//   row_s  [1, S]  f32
//   col_s  [N]     f32
// Output:
//   out    [N, S]  bf16  (out[n, s] = bf16(raw[n, s] * row_s[0, s] * col_s[n]))
// Index space: 2D [(N + 127) / 128, S]
#include "fn_v7_math.h"

void main(tensor raw, tensor row_s, tensor col_s, tensor out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int N = get_dim_size(raw, 0);

    for (int s = begin[1]; s < end[1]; ++s) {
        int5 rsp = {0, s, 0, 0, 0};
        const float rs = s_f32_ld_g((__global__ float*)gen_addr(rsp, row_s));
        const float64 rsv = (float64)rs;
        for (int blk = begin[0]; blk < end[0]; ++blk) {
            const int n0 = blk << 7;
            int rem = N - n0;
            if (rem <= 0) continue;
            int5 rp = {n0, s, 0, 0, 0};
            int5 cp0 = {n0, 0, 0, 0, 0};
            int5 cp1 = {n0 + 64, 0, 0, 0, 0};
            const bfloat128 rb = v_bf16_ld_tnsr_b(rp, raw);
            float128 v;
            v.v1 = fn_bf16_to_f32_lo64(rb) * (v_f32_ld_tnsr_b(cp0, col_s) * rsv);
            v.v2 = fn_bf16_to_f32_hi64(rb) * (v_f32_ld_tnsr_b(cp1, col_s) * rsv);
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(v, SW_LINEAR);
            if (rem >= 128) {
                v_bf16_st_tnsr(rp, out, ob);
            } else {
                v_bf16_st_tnsr_partial(rp, out, ob, (unsigned char)(rem - 1), 0);
            }
        }
    }
}
