// SPDX-License-Identifier: Apache-2.0
// g2fn V8.3: Zero-transpose 24-TPC Top-K FP8 Gate+Up GEMV + SiLU*Up for Gaudi2.
// Accepts LINEAR x [H] bf16 directly (deinterleaves in VLM once!) -> eliminates 48 x_perm transposes/tok!
// 32 rows per member (200 members for K=10, I=640). Index space: 1D [K * (I / 32)].

__local__ bfloat128 xl[32];

#include "fn_moe_fp8_gu_math.h"

void main(tensor x, tensor topk_idx, tensor w0, tensor w1, tensor s_gu, tensor act) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int I = get_dim_size(act, 0);
    const int E0 = get_dim_size(w0, 2);
    const int blocks = I >> 5;  // I / 32

    // Load LINEAR x [H] and deinterleave into [even128, odd128] per 256 cols ONCE!
    for (int c = 0; c < H; c += 256) {
        int5 p0 = {c, 0, 0, 0, 0}, p1 = {c + 128, 0, 0, 0, 0};
        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, x));
        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, x));
        float128 pe = {f0.v1, f1.v1};
        float128 po = {f0.v2, f1.v2};
        xl[c >> 7] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
        xl[(c >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
    }

    for (int member = begin[0]; member < end[0]; ++member) {
        const int k = member / blocks;
        const int blk = member - k * blocks;
        const int r0 = blk << 5;
        int5 ip = {k, 0, 0, 0, 0};
        const int eid = s_i32_ld_g((__global__ int*)gen_addr(ip, topk_idx));
        const int W = (eid < E0) ? 2 : 3;
        const int e = (eid < E0) ? eid : (eid - E0);

        const float64 g_v = gemv32_row_block(W, e, eid, r0, H, s_gu);
        const float64 u_v = gemv32_row_block(W, e, eid, I + r0, H, s_gu);
        const bfloat128 out32 = f32_to_bf16_lo64(silu_vec_f32(g_v) * u_v);
        int5 op = {r0, k, 0, 0, 0};
        v_bf16_st_tnsr_partial(op, act, out32, 31, 0);
    }
    (void)w1;
}
