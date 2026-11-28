// SPDX-License-Identifier: Apache-2.0
// g2fn V4: Vectorized 8-way threshold search for QSA top-512 block selection (ZERO topk sorting!).
// Inputs (TPC dim 0 fastest):
//   scores    [B, 4, S]  f32   (B % 256 == 0)
//   start_pos [1]        i32
// Outputs:
//   scratch   [B, S]     f32   (internal summed block scores)
//   kept      [B, S]     f32   (1.0f if block selected or own_blk, else 0.0f)
// Index space: 1D [S].

void main(tensor scores, tensor start_pos_t, tensor scratch, tensor kept) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int B = get_dim_size(scores, 0);
    const int heads = get_dim_size(scores, 1);
    const int vectors = B >> 6;
    const int64 lane = (int64)V_LANE_ID_32;
    int5 z = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(z, start_pos_t));

    for (int r = begin[0]; r < end[0]; ++r) {
        const int visible = start_pos + r + 1;
        const int own_blk = visible >> 2;
        const int rem = visible - (own_blk << 2);
        const int max_valid_blk = rem ? (own_blk + 1) : own_blk;

        if (own_blk <= 512) {
            for (int v = 0; v < vectors; ++v) {
                const int64 ids = lane + (v << 6);
                const float64 k = v_f32_sel_less_i32_b(ids, max_valid_blk, 1.0f, 0.0f);
                int5 op = {v << 6, r, 0, 0, 0};
                v_f32_st_tnsr(op, kept, k);
            }
            continue;
        }

        for (int v = 0; v < vectors; ++v) {
            float64 s = 0.0f;
            for (int h = 0; h < heads; ++h) {
                int5 sp = {v << 6, h, r, 0, 0};
                s += v_f32_max_b(v_f32_ld_tnsr_b(sp, scores), 0.0f);
            }
            const int64 ids = lane + (v << 6);
            s = v_f32_sel_less_i32_b(ids, own_blk, s, -1.0f);
            int5 op = {v << 6, r, 0, 0, 0};
            v_f32_st_tnsr(op, scratch, s);
        }

        int64 lo = 0, hi = 0x7F800000;
        for (int pass = 0; pass < 11; ++pass) {
            const int64 span = hi - lo + 1;
            const int64 stride = (span + 7) >> 3;
            int64 probe[7], count[7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                probe[k] = lo + stride * (k + 1);
                count[k] = 0;
            }
            for (int v = 0; v < vectors; v += 4) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int5 p = {(v + u) << 6, r, 0, 0, 0};
                    const int64 bits = as_int64(v_f32_ld_tnsr_b(p, scratch));
                    #pragma unroll
                    for (int k = 0; k < 7; ++k) {
                        count[k] += v_i32_sel_less_i32_b(bits, probe[k], (int64)0, (int64)1);
                    }
                }
            }
            int64 next_lo = lo, next_hi = hi;
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                const float64 total = v_f32_reduce_add(v_convert_i32_to_f32_b(count[k], 0));
                const int64 enough = v_convert_f32_to_i32_b(v_f32_sel_less_f32_b(total, 512.0f, 0.0f, 1.0f), 0);
                const int64 valid = v_i32_sel_less_i32_b(hi, probe[k], (int64)0, (int64)1);
                next_lo = v_i32_sel_eq_i32_b(enough * valid, 1, probe[k], next_lo);
                const int64 fail = v_i32_sel_eq_i32_b(enough, 1, (int64)0, valid);
                next_hi = v_i32_sel_eq_i32_b(fail, 1, v_i32_sel_less_i32_b(probe[k] - 1, next_hi, probe[k] - 1, next_hi), next_hi);
            }
            lo = next_lo;
            hi = next_hi;
        }
        const int64 threshold = lo;

        int64 above = 0;
        for (int v = 0; v < vectors; ++v) {
            int5 p = {v << 6, r, 0, 0, 0};
            const int64 bits = as_int64(v_f32_ld_tnsr_b(p, scratch));
            above += v_i32_sel_less_i32_b(bits, threshold + 1, (int64)0, (int64)1);
        }
        const float64 need = 512.0f - v_f32_reduce_add(v_convert_i32_to_f32_b(above, 0));

        int64 ilo = 0, ihi = B - 1;
        for (int pass = 0; pass < 6; ++pass) {
            const int64 span = ihi - ilo + 1;
            const int64 stride = (span + 7) >> 3;
            int64 probe[7], count[7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                probe[k] = ilo + stride * (k + 1) - 1;
                count[k] = 0;
            }
            for (int v = 0; v < vectors; v += 4) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int5 p = {(v + u) << 6, r, 0, 0, 0};
                    const int64 bits = as_int64(v_f32_ld_tnsr_b(p, scratch));
                    const int64 ids = lane + ((v + u) << 6);
                    const int64 tie = v_i32_sel_eq_i32_b(bits, threshold, (int64)1, (int64)0);
                    #pragma unroll
                    for (int k = 0; k < 7; ++k) {
                        count[k] += v_i32_sel_less_i32_b(ids, probe[k] + 1, tie, (int64)0);
                    }
                }
            }
            int64 next_lo = ilo, next_hi = ihi;
            #pragma unroll
            for (int k = 6; k >= 0; --k) {
                const float64 total = v_f32_reduce_add(v_convert_i32_to_f32_b(count[k], 0));
                const int64 enough = v_convert_f32_to_i32_b(v_f32_sel_less_f32_b(total, need, 0.0f, 1.0f), 0);
                const int64 valid = v_i32_sel_less_i32_b(ihi, probe[k], (int64)0, (int64)1);
                next_hi = v_i32_sel_eq_i32_b(enough * valid, 1, probe[k], next_hi);
            }
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                const float64 total = v_f32_reduce_add(v_convert_i32_to_f32_b(count[k], 0));
                const int64 short_ = v_convert_f32_to_i32_b(v_f32_sel_less_f32_b(total, need, 1.0f, 0.0f), 0);
                const int64 valid = v_i32_sel_less_i32_b(ihi, probe[k], (int64)0, (int64)1);
                next_lo = v_i32_sel_eq_i32_b(short_ * valid, 1, probe[k] + 1, next_lo);
            }
            ilo = next_lo;
            ihi = next_hi;
        }
        const int64 last_tie = ilo;
        const int64 has_need = v_convert_f32_to_i32_b(v_f32_sel_grt_f32_b(need, 0.5f, 1.0f, 0.0f), 0);

        for (int v = 0; v < vectors; ++v) {
            int5 p = {v << 6, r, 0, 0, 0};
            const int64 bits = as_int64(v_f32_ld_tnsr_b(p, scratch));
            const int64 ids = lane + (v << 6);
            const float64 tie_ok = v_f32_sel_eq_i32_b(bits, threshold,
                                       v_f32_sel_less_i32_b(ids, last_tie + 1,
                                           v_f32_sel_eq_i32_b(has_need, 1, 1.0f, 0.0f), 0.0f),
                                       0.0f);
            float64 sel = v_f32_sel_less_i32_b(threshold, bits, 1.0f, tie_ok);
            if (rem) {
                sel = v_f32_sel_eq_i32_b(ids, own_blk, 1.0f, sel);
            }
            v_f32_st_tnsr(p, kept, sel);
        }
    }
}
