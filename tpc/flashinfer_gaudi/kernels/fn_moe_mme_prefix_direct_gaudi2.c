// SPDX-License-Identifier: Apache-2.0
// g2fn V6: Direct-on-w_all MoE bucketing step 2 — exclusive block offsets, totals, and overflow tile counts.
// counts [E, blocks] f32 -> offsets [E, blocks] f32, totals [E] i32, ovf_tiles [E] f32.
// Param: int C (fixed per-expert direct capacity, power of 2). Index space: 1D [E / 64].

void main(tensor counts, tensor offsets, tensor totals, tensor ovf_tiles, int C) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int blocks = get_dim_size(counts, 1);
    const float inv_c = 1.0f / (float)C;
    const float ceil_bias = (float)C - 0.5f;
    const float c_f = (float)C;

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
        // Overflow tokens = max(0, running - C); overflow tiles = ceil(overflow_tokens / C)
        const float64 ovf_tok = v_f32_max_b(running - c_f, 0.0f);
        const float64 t_cnt = v_f32_sel_grt_f32_b(
            ovf_tok, 0.5f,
            v_convert_i32_to_f32_b(v_convert_f32_to_i32_b((ovf_tok + ceil_bias) * inv_c, SW_RD), 0),
            0.0f);
        v_f32_st_tnsr(q, ovf_tiles, t_cnt);
    }
}
