// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device QSA block score reduction + causal complete-block masking.
// Inputs (TPC dim 0 fastest):
//   scores    [B, 4, S]  f32  (B % 64 == 0)
//   start_pos [1]        i32  (pos of query row 0)
// Output:
//   out       [B, S]     f32  (sum_h max(scores, 0) for id < (start_pos+r+1)/4, else -3e38)
// Index space: 2D [B / 64, S].

void main(tensor scores, tensor start_pos_t, tensor out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    int5 z = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(z, start_pos_t));
    const int heads = get_dim_size(scores, 1);
    const int64 lane = (int64)V_LANE_ID_32;

    for (int r = begin[1]; r < end[1]; ++r) {
        const float complete = (float)((start_pos + r + 1) >> 2);
        for (int v = begin[0]; v < end[0]; ++v) {
            float64 s = 0.0f;
            for (int h = 0; h < heads; ++h) {
                int5 p = {v << 6, h, r, 0, 0};
                s += v_f32_max_b(v_f32_ld_tnsr_b(p, scores), 0.0f);
            }
            const float64 id = v_convert_i32_to_f32_b(lane + (v << 6), 0);
            s = v_f32_sel_less_f32_b(id, complete, s, -3.0e38f);
            int5 o = {v << 6, r, 0, 0, 0};
            v_f32_st_tnsr(o, out, s);
        }
    }
}
