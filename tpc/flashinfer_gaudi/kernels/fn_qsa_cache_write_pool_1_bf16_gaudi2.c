// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

static inline float64 fn_round_bf16(float64 x) {
    const float64_pair_t p = {x, (float64)0.0f};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

void main(tensor q_in, tensor iq_in, tensor k_new, tensor v_new, tensor ik_new,
          tensor k_ln_w, tensor cos_tab, tensor sin_tab, tensor cur_pos_t,
          tensor k_cache, tensor v_cache, tensor ik_cache, tensor blk_k_cache,
          tensor q_out, tensor iq_out) {
    const int5 begin = get_index_space_offset();
    if (begin[0] > 0) return;

    const int NH = get_dim_size(q_in, 1);
    const int INH = get_dim_size(iq_in, 1);
    const int NKV = get_dim_size(k_new, 1);
    int5 z = {0, 0, 0, 0, 0};
    const int pos = s_i32_ld_g((__global__ int*)gen_addr(z, cur_pos_t));

    // Write k_new, v_new into k_cache, v_cache at pos
    for (int h = 0; h < NKV; ++h) {
        int5 s0 = {0, h, 0, 0, 0}, s1 = {128, h, 0, 0, 0};
        int5 d0 = {0, h, pos, 0, 0}, d1 = {128, h, pos, 0, 0};
        v_bf16_st_tnsr(d0, k_cache, v_bf16_ld_tnsr_b(s0, k_new));
        v_bf16_st_tnsr(d1, k_cache, v_bf16_ld_tnsr_b(s1, k_new));
        v_bf16_st_tnsr(d0, v_cache, v_bf16_ld_tnsr_b(s0, v_new));
        v_bf16_st_tnsr(d1, v_cache, v_bf16_ld_tnsr_b(s1, v_new));
    }

    // Write ik_new into ik_cache at pos
    const bfloat128 ik_cur = v_bf16_ld_tnsr_b(z, ik_new);
    int5 ik_dst = {0, pos, 0, 0, 0};
    v_bf16_st_tnsr(ik_dst, ik_cache, ik_cur);

    // If this token completes a 4-token indexer block, pool rows [pos-3 .. pos] -> blk_k_cache[pos >> 2]
    if (((pos + 1) & 3) == 0) {
        const int base_p = pos - 3;
        float64 lo = fn_bf16_to_f32_lo64(ik_cur);
        float64 hi = fn_bf16_to_f32_hi64(ik_cur);
        for (int j = 0; j < 3; ++j) {
            int5 rp = {0, base_p + j, 0, 0, 0};
            const bfloat128 rb = v_bf16_ld_tnsr_b(rp, ik_cache);
            lo += fn_bf16_to_f32_lo64(rb);
            hi += fn_bf16_to_f32_hi64(rb);
        }
        lo = fn_round_bf16(lo * 0.25f);
        hi = fn_round_bf16(hi * 0.25f);

        const float64 sq = v_f32_reduce_add(lo * lo + hi * hi);
        const float64 irms = fn_rsqrt_f32(sq * (1.0f / 128.0f) + 1.0e-6f);
        int5 w0p = {0, 0, 0, 0, 0}, w1p = {64, 0, 0, 0, 0};
        lo = fn_round_bf16(lo * irms * v_f32_ld_tnsr_b(w0p, k_ln_w));
        hi = fn_round_bf16(hi * irms * v_f32_ld_tnsr_b(w1p, k_ln_w));

        int5 rp = {0, base_p, 0, 0, 0};
        const float64 c32 = fn_round_bf16(v_f32_ld_tnsr_b(rp, cos_tab));
        const float64 s32 = fn_round_bf16(v_f32_ld_tnsr_b(rp, sin_tab));
        float64 c_dup = v_f32_mov_dual_group_b(c32, 0xffffffff, 0, 2, MkWr(1, 1), c32);
        c_dup = v_f32_mov_dual_group_b(c32, 0xffffffff, 1, 3, MkWr(1, 1), c_dup);
        float64 s_dup = v_f32_mov_dual_group_b(s32, 0xffffffff, 0, 2, MkWr(1, 1), s32);
        s_dup = v_f32_mov_dual_group_b(s32, 0xffffffff, 1, 3, MkWr(1, 1), s_dup);

        const uint64 lane = (uint64)V_LANE_ID_32;
        const int all_grp = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                            SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
        const float64 lo_sw = v_f32_mov_dual_group_all_b(lo, 0xffffffff, 2, 3, 0, 1, all_grp, lo);
        const float64 y_lo = lo * c_dup - lo_sw * s_dup;
        const float64 y_hi = lo * c_dup + lo_sw * s_dup;
        const float64 lo_rot = v_f32_sel_less_u32_b(lane, 32u, y_lo, y_hi);

        float128 out;
        out.v1 = lo_rot;
        out.v2 = hi;
        int5 bp = {0, base_p >> 2, 0, 0, 0};
        v_bf16_st_tnsr(bp, blk_k_cache, v_convert_f32_to_bf16_all_b(out, SW_LINEAR));
    }

    // Pass q_in -> q_out and iq_in -> iq_out AFTER cache updates (dependency anchors!)
    for (int h = 0; h < NH; ++h) {
        int5 p0 = {0, h, 0, 0, 0}, p1 = {128, h, 0, 0, 0};
        v_bf16_st_tnsr(p0, q_out, v_bf16_ld_tnsr_b(p0, q_in));
        v_bf16_st_tnsr(p1, q_out, v_bf16_ld_tnsr_b(p1, q_in));
    }
    for (int h = 0; h < INH; ++h) {
        int5 p = {0, h, 0, 0, 0};
        v_bf16_st_tnsr(p, iq_out, v_bf16_ld_tnsr_b(p, iq_in));
    }
}
