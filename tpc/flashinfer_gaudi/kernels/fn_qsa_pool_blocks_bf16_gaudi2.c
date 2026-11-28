// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device QSA indexer block pooling (4 rows -> mean -> BF16 -> RMSNorm -> BF16 -> Partial RoPE -> BF16).
// Inputs (TPC dim 0 fastest):
//   raw_k    [128, S]        f32   (S % 4 == 0)
//   k_ln_w   [128]           f32   (1.0 + idx.kn weight)
//   cos_tab  [32, max_rows]  f32
//   sin_tab  [32, max_rows]  f32
//   base_pos [1]             i32   (pos of raw_k[:, 0], multiple of 4)
// Output:
//   blk_k    [128, S / 4]    bf16
// Index space: 1D [S / 4].

static inline float64 round_bf16_f32(float64 x) {
    const float64_pair_t p = {x, (float64)0.0f};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline bfloat128 f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 f32_pair_to_bf16_linear(float64 lo, float64 hi) {
    bfloat128 p0 = f32_to_bf16_lo64(lo);
    const bfloat128 p1 = f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor raw_k, tensor k_ln_w, tensor cos_tab, tensor sin_tab, tensor base_pos_t, tensor blk_k) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    int5 z = {0, 0, 0, 0, 0};
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr(z, base_pos_t));
    int5 w0p = {0, 0, 0, 0, 0}, w1p = {64, 0, 0, 0, 0};
    const float64 w_lo = v_f32_ld_tnsr_b(w0p, k_ln_w);
    const float64 w_hi = v_f32_ld_tnsr_b(w1p, k_ln_w);
    const uint64 lane = (uint64)V_LANE_ID_32;
    const int all_grp = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    for (int b = begin[0]; b < end[0]; ++b) {
        const int r0 = b << 2;
        float64 lo = 0.0f, hi = 0.0f;
        for (int j = 0; j < 4; ++j) {
            int5 p0 = {0, r0 + j, 0, 0, 0}, p1 = {64, r0 + j, 0, 0, 0};
            lo += v_f32_ld_tnsr_b(p0, raw_k);
            hi += v_f32_ld_tnsr_b(p1, raw_k);
        }
        lo = round_bf16_f32(lo * 0.25f);
        hi = round_bf16_f32(hi * 0.25f);

        const float64 sq = v_f32_reduce_add(lo * lo + hi * hi);
        const float64 mean_sq = sq * (1.0f / 128.0f) + 1.0e-6f;
        const int64 mi = (int64)0x5f3759df - (as_int64(mean_sq) >> 1);
        float64 irms = as_float64(mi);
        const float64 h = 0.5f * mean_sq;
        irms = irms * (1.5f - h * irms * irms);
        irms = irms * (1.5f - h * irms * irms);

        lo = round_bf16_f32(lo * irms * w_lo);
        hi = round_bf16_f32(hi * irms * w_hi);

        const int pos = base_pos + r0;
        int5 rp = {0, pos, 0, 0, 0};
        const float64 c32 = round_bf16_f32(v_f32_ld_tnsr_b(rp, cos_tab));
        const float64 s32 = round_bf16_f32(v_f32_ld_tnsr_b(rp, sin_tab));
        float64 c_dup = v_f32_mov_dual_group_b(c32, 0xffffffff, 0, 2, MkWr(1, 1), c32);
        c_dup = v_f32_mov_dual_group_b(c32, 0xffffffff, 1, 3, MkWr(1, 1), c_dup);
        float64 s_dup = v_f32_mov_dual_group_b(s32, 0xffffffff, 0, 2, MkWr(1, 1), s32);
        s_dup = v_f32_mov_dual_group_b(s32, 0xffffffff, 1, 3, MkWr(1, 1), s_dup);

        const float64 lo_sw = v_f32_mov_dual_group_all_b(lo, 0xffffffff, 2, 3, 0, 1, all_grp, lo);
        const float64 y_lo = lo * c_dup - lo_sw * s_dup;
        const float64 y_hi = lo * c_dup + lo_sw * s_dup;
        const float64 lo_rot = v_f32_sel_less_u32_b(lane, 32u, y_lo, y_hi);

        int5 op = {0, b, 0, 0, 0};
        v_bf16_st_tnsr(op, blk_k, f32_pair_to_bf16_linear(lo_rot, hi));
    }
}
