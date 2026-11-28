// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

void main(tensor logits, tensor topk_w, tensor topk_idx) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lane = (int64)V_LANE_ID_32;

    for (int s = begin[0]; s < end[0]; ++s) {
        float64 v[8];
        float64 vmax = -1.0e30f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int5 p = {i << 7, s, 0, 0, 0};
            const bfloat128 lb = v_bf16_ld_tnsr_b(p, logits);
            v[2 * i + 0] = fn_bf16_to_f32_lo64(lb);
            v[2 * i + 1] = fn_bf16_to_f32_hi64(lb);
            vmax = v_f32_max_b(vmax, v_f32_max_b(v[2 * i + 0], v[2 * i + 1]));
        }
        const float64 mx = v_f32_reduce_max(vmax);
        float64 esum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = fn_exp_f32(v[i] - mx);
            esum += v[i];
        }
        const float64 inv_sum = 1.0f / v_f32_reduce_add(esum);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

        float64 out_w = 0.0f;
        int64 out_id = 0;
        float64 wsum = 0.0f;
        for (int k = 0; k < 10; ++k) {
            float64 bv = -1.0f;
            int64 bi = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64 ids = lane + (i << 6);
                const float64 gt = v_f32_sel_grt_f32_b(v[i], bv, 1.0f, 0.0f);
                bi = v_i32_sel_eq_i32_b(v_convert_f32_to_i32_b(gt, 0), 1, ids, bi);
                bv = v_f32_max_b(bv, v[i]);
            }
            const float64 gmax = v_f32_reduce_max(bv);
            const int64 cand = v_i32_sel_eq_f32_b(bv, gmax, bi, (int64)999999);
            const int64 win_v = v_i32_reduce_min(cand);
            out_w = v_f32_sel_eq_i32_b(lane, k, gmax, out_w);
            out_id = v_i32_sel_eq_i32_b(lane, k, win_v, out_id);
            wsum += gmax;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64 ids = lane + (i << 6);
                v[i] = v_f32_sel_eq_i32_b(ids, win_v, -1.0f, v[i]);
            }
        }
        const float64 inv_w = 1.0f / (wsum + 1.0e-30f);
        int5 op = {0, s, 0, 0, 0};
        v_f32_st_tnsr_partial(op, topk_w, out_w * inv_w, 9, 0);
        v_i32_st_tnsr_partial(op, topk_idx, out_id, 9, 0);
    }
}
