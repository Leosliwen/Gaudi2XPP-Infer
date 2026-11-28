// SPDX-License-Identifier: Apache-2.0
// g2fn V4: 100% vectorized BF16 SDPA additive mask from broadcast block-kept flags [KV, S] F32.
// Inputs (TPC dim 0 fastest):
//   kept_wide [KV, S]  f32   (KV % 128 == 0)
//   start_pos [1]      i32
// Output:
//   mask      [KV, S]  bf16  (0.0 if pos < visible && kept > 0.5, else -3.0e38)
// Index space: 1D [S].

void main(tensor kept_wide, tensor start_pos_t, tensor mask) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int pairs = get_dim_size(mask, 0) >> 7;
    const int64 lane = (int64)V_LANE_ID_32;
    const float neg_inf = -3.0e38f;
    int5 z = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(z, start_pos_t));

    for (int r = begin[0]; r < end[0]; ++r) {
        const float visible = (float)(start_pos + r + 1);
        for (int v = 0; v < pairs; ++v) {
            const int c0 = v << 7;
            int5 p0 = {c0, r, 0, 0, 0};
            int5 p1 = {c0 + 64, r, 0, 0, 0};
            const float64 k0 = v_f32_ld_tnsr_b(p0, kept_wide);
            const float64 k1 = v_f32_ld_tnsr_b(p1, kept_wide);
            const float64 pos0 = v_convert_i32_to_f32_b(lane + c0, 0);
            const float64 pos1 = v_convert_i32_to_f32_b(lane + c0 + 64, 0);
            float128 wide;
            wide.v1 = v_f32_sel_grt_f32_b(k0, 0.5f, v_f32_sel_less_f32_b(pos0, visible, 0.0f, neg_inf), neg_inf);
            wide.v2 = v_f32_sel_grt_f32_b(k1, 0.5f, v_f32_sel_less_f32_b(pos1, visible, 0.0f, neg_inf), neg_inf);
            v_bf16_st_tnsr(p0, mask, v_convert_f32_to_bf16_all_b(wide, SW_LINEAR));
        }
    }
}
