// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME bucketing step 4 — compute every routed slot's target tile row for SDK scatter.
// ids [slots] i32 (slots % 64 == 0), offsets [E, blocks] f32, start [E] f32
// -> place [slots] i32, slot_ids [slots] i32, blank [tiles * M] i32 (unwritten base for scatter_fwd_i32).
// Param: int M (power of 2, e.g. 32 or 64). Index space: 1D [blocks].

__local__ int placed[64];
__local__ int keys[64], counts[64];

void main(tensor ids, tensor offsets, tensor start, tensor place, tensor slot_ids, tensor blank, int M) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    (void)blank;
    int shift = 0;
    while ((1 << shift) < M) ++shift;
    const int mask = M - 1;
    const int64 lane = (int64)V_LANE_ID_32;

    for (int block = begin[0]; block < end[0]; ++block) {
        const int first = block << 6;
        for (int i = 0; i < 64; ++i) keys[i] = -1;
        for (int b0 = 0; b0 < 64; b0 += 8) {
            int id[8];
            float base[8], tile0[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int5 ip = {first + b0 + i, 0, 0, 0, 0};
                id[i] = s_i32_ld_g((__global__ int*)gen_addr(ip, ids));
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int5 op = {id[i], block, 0, 0, 0}, sp = {id[i], 0, 0, 0, 0};
                base[i] = s_f32_ld_g((__global__ float*)gen_addr(op, offsets));
                tile0[i] = s_f32_ld_g((__global__ float*)gen_addr(sp, start));
            }
            for (int i = 0; i < 8; ++i) {
                int h = id[i] & 63;
                while (keys[h] != id[i] && keys[h] >= 0) h = (h + 1) & 63;
                if (keys[h] < 0) { keys[h] = id[i]; counts[h] = 0; }
                const int earlier = counts[h]++;
                const int position = (int)base[i] + earlier;
                const int tile = (int)tile0[i] + (position >> shift);
                placed[b0 + i] = (tile << shift) + (position & mask);
            }
        }
        int64 row = 0;
        for (int j = 0; j < 64; ++j) row = v_i32_sel_eq_i32_b(lane, j, placed[j], row);
        int5 pp = {first, 0, 0, 0, 0};
        v_i32_st_tnsr(pp, place, row);
        v_i32_st_tnsr(pp, slot_ids, lane + first);
    }
}
