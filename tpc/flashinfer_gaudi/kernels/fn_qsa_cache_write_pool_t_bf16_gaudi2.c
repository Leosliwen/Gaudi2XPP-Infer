// SPDX-License-Identifier: Apache-2.0
// g2fn V9: T-token QSA cache scatter + conditional 4-token block pool + dependency anchors.
// Matches fn_qsa_cache_write_pool_1_bf16_gaudi2 13-in, 2-out in-place mutation signature!
// Inputs (dim 0 fastest):
//   0: q_in        [256, NH, T]    bf16
//   1: iq_in       [128, INH, T]   bf16
//   2: k_new       [256, NKV, T]   bf16
//   3: v_new       [256, NKV, T]   bf16
//   4: ik_new      [128, T]        bf16
//   5: k_ln_w      [128]           f32
//   6: cos_tab     [32, rope_rows] f32
//   7: sin_tab     [32, rope_rows] f32
//   8: pos_t       [1]             i32
//   9: k_cache     [256, NKV, cap] bf16 (mutated in-place)
//  10: v_cache     [256, NKV, cap] bf16 (mutated in-place)
//  11: ik_cache    [128, cap]      bf16 (mutated in-place)
//  12: blk_k_cache [128, max_blks] bf16 (mutated in-place)
// Outputs:
//   0: q_out       [256, NH, T]    bf16
//   1: iq_out      [128, INH, T]   bf16
// Index space: 1D [1].
#include "fn_v7_math.h"

static inline float64 fn_round_bf16(float64 v) {
    float128 p;
    p.v1 = v;
    p.v2 = (float64)0.0f;
    return fn_bf16_to_f32_lo64(v_convert_f32_to_bf16_all_b(p, SW_LINEAR));
}

void main(tensor q_in, tensor iq_in, tensor k_new, tensor v_new, tensor ik_new,
          tensor k_ln_w, tensor cos_tab, tensor sin_tab, tensor pos_t,
          tensor k_cache, tensor v_cache, tensor ik_cache, tensor blk_k_cache,
          tensor q_out, tensor iq_out) {
    const int5 begin = get_index_space_offset();
    if (begin[0] != 0) return;

    int5 z = {0, 0, 0, 0, 0};
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(z, pos_t));
    const int NKV = get_dim_size(k_new, 1);
    const int T = get_dim_size(k_new, 2);
    const int NH = get_dim_size(q_in, 1);
    const int INH = get_dim_size(iq_in, 1);

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        for (int h = 0; h < NKV; ++h) {
            int5 s0 = {0, h, t, 0, 0}, s1 = {128, h, t, 0, 0};
            int5 d0 = {0, h, pos, 0, 0}, d1 = {128, h, pos, 0, 0};
            v_bf16_st_tnsr(d0, k_cache, v_bf16_ld_tnsr_b(s0, k_new));
            v_bf16_st_tnsr(d1, k_cache, v_bf16_ld_tnsr_b(s1, k_new));
            v_bf16_st_tnsr(d0, v_cache, v_bf16_ld_tnsr_b(s0, v_new));
            v_bf16_st_tnsr(d1, v_cache, v_bf16_ld_tnsr_b(s1, v_new));
        }

        int5 ik_src = {0, t, 0, 0, 0};
        const bfloat128 ik_cur = v_bf16_ld_tnsr_b(ik_src, ik_new);
        int5 ik_dst = {0, pos, 0, 0, 0};
        v_bf16_st_tnsr(ik_dst, ik_cache, ik_cur);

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
    }

    // Pass q_in -> q_out and iq_in -> iq_out AFTER cache updates (dependency anchors!)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            int5 p0 = {0, h, t, 0, 0}, p1 = {128, h, t, 0, 0};
            v_bf16_st_tnsr(p0, q_out, v_bf16_ld_tnsr_b(p0, q_in));
            v_bf16_st_tnsr(p1, q_out, v_bf16_ld_tnsr_b(p1, q_in));
        }
        for (int h = 0; h < INH; ++h) {
            int5 p = {0, h, t, 0, 0};
            v_bf16_st_tnsr(p, iq_out, v_bf16_ld_tnsr_b(p, iq_in));
        }
    }
}
