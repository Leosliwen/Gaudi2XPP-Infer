// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME bucketing step 2 — exclusive per-expert block offsets, totals, and tile counts.
// counts [E, blocks] f32 -> offsets [E, blocks] f32, totals [E] i32, tiles [E] f32.
// Param: int tile_rows (M). Index space: 1D [E / 64].

void main(tensor counts, tensor offsets, tensor totals, tensor tiles, int tile_rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int blocks = get_dim_size(counts, 1);
    const float inv_m = 1.0f / (float)tile_rows;
    const float ceil_bias = (float)tile_rows - 0.5f;

    for (int group = begin[0]; group < end[0]; ++group) {
        float64 running = 0.0f;
        for (int block = 0; block < blocks; ++block) {
            int5 p = {group << 6, block, 0, 0, 0};
            const float64 cnt = v_f32_ld_tnsr_b(p, counts);
            v_f32_st_tnsr(p, offsets, running);
            running += cnt;
        }
        int5 q = {group << 6, 0, 0, 0, 0};
        v_i32_st_tnsr(q, totals, v_convert_f32_to_i32_b(running, 0));
        const float64 tc = v_convert_i32_to_f32_b(v_convert_f32_to_i32_b((running + ceil_bias) * inv_m, SW_RD), 0);
        v_f32_st_tnsr(q, tiles, tc);
    }
}
