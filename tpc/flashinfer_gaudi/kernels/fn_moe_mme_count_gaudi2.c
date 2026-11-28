// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME bucketing step 1 — count routed slots per (64-slot block, expert).
// ids [slots] i32 (slots % 64 == 0) -> counts [E, blocks] f32.
// Index space: 2D [blocks, E / 64].

void main(tensor ids, tensor counts) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int E = get_dim_size(counts, 0);

    for (int block = begin[0]; block < end[0]; ++block) {
        int5 ip = {block << 6, 0, 0, 0, 0};
        const float64 id = v_convert_i32_to_f32_b(v_i32_ld_tnsr_b(ip, ids), 0);
        for (int group = begin[1]; group < end[1] && (group << 6) < E; ++group) {
            for (int e0 = group << 6; e0 < (group << 6) + 64; e0 += 8) {
                float64 c[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    c[i] = v_f32_reduce_add(v_f32_sel_eq_f32_b(id, (float)(e0 + i), 1.0f, 0.0f));
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int5 op = {e0 + i, block, 0, 0, 0};
                    v_f32_st_tnsr_partial(op, counts, c[i], 0, 0);
                }
            }
        }
    }
}
