// SPDX-License-Identifier: Apache-2.0
// g2fn V4: On-device MoE MME fused dequant + route-weighted sum + shared add (BF16 MME input!).
// Inputs (TPC dim 0 fastest):
//   out_dn    [H, tiles*M]  bf16  (BF16 output of FP8 MME batch_gemm!)
//   s_dn_t    [H, tiles]    f32
//   act_scale [tiles*M]     f32
//   place     [S*K]         i32
//   topk_w    [K, S]        f32
//   shared    [H, S]        f32
// Output:
//   out       [H, S]        bf16
// Params: int top_k, int M. Index space: 2D [H / 128, S].

static inline float64 bf16_to_f32_lo64(bfloat128 input) {
    bfloat128 u0 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    bfloat128 u1 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 fg = u0;
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(fg, 0xFFFFFFFF, 1, 2, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u0);
    return v_convert_bf16_to_f32_all_b(u0).v1;
}

static inline float64 bf16_to_f32_hi64(bfloat128 input) {
    bfloat128 shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 2, 0, MkWr(1, 1), (bfloat128)0);
    shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 3, 1, MkWr(1, 1), shifted);
    return bf16_to_f32_lo64(shifted);
}

void main(tensor out_dn, tensor s_dn_t, tensor act_scale, tensor place, tensor topk_w, tensor shared,
          tensor out, int top_k, int M) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    int shift = 0;
    while ((1 << shift) < M) ++shift;

    for (int t = begin[1]; t < end[1]; ++t) {
        int slots[10];
        float weights[10];
        float ascales[10];
        for (int k = 0; k < top_k; ++k) {
            int5 pp = {t * top_k + k, 0, 0, 0, 0};
            int5 wp = {k, t, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pp, place));
            slots[k] = pos;
            weights[k] = s_f32_ld_g((__global__ float*)gen_addr(wp, topk_w));
            int5 ap = {pos, 0, 0, 0, 0};
            ascales[k] = s_f32_ld_g((__global__ float*)gen_addr(ap, act_scale));
        }
        for (int blk = begin[0]; blk < end[0]; ++blk) {
            const int c0 = blk << 7;
            int5 sh0 = {c0, t, 0, 0, 0}, sh1 = {c0 + 64, t, 0, 0, 0};
            float64 acc0 = v_f32_ld_tnsr_b(sh0, shared);
            float64 acc1 = v_f32_ld_tnsr_b(sh1, shared);
            for (int k = 0; k < top_k; ++k) {
                const int pos = slots[k];
                const int tile = pos >> shift;
                const float64 w_a = (float64)(weights[k] * ascales[k]);
                int5 dp = {c0, pos, 0, 0, 0};
                const bfloat128 db = v_bf16_ld_tnsr_b(dp, out_dn);
                int5 s0 = {c0, tile, 0, 0, 0}, s1 = {c0 + 64, tile, 0, 0, 0};
                acc0 = v_f32_mac_b(bf16_to_f32_lo64(db), v_f32_ld_tnsr_b(s0, s_dn_t) * w_a, acc0);
                acc1 = v_f32_mac_b(bf16_to_f32_hi64(db), v_f32_ld_tnsr_b(s1, s_dn_t) * w_a, acc1);
            }
            float128 wide;
            wide.v1 = acc0;
            wide.v2 = acc1;
            int5 op = {c0, t, 0, 0, 0};
            v_bf16_st_tnsr(op, out, v_convert_f32_to_bf16_all_b(wide, SW_LINEAR));
        }
    }
}
