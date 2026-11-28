// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME gather of native FP8 expert weights + F32 scales for active tiles.
// Skips unused tiles (tile_expert < 0) to save HBM bandwidth!
// Inputs (TPC dim 0 fastest):
//   w_all       [K_in, N_out, E]         f8   (K_in % 128 == 0, N_out % 64 == 0)
//   s_all       [N_out, E]               f32
//   tile_expert [tiles]                  i32
// Outputs:
//   w_out       [K_in, N_out, per_chunk] f8
//   s_out       [N_out, per_chunk]       f32
// Param: int first_tile. Index space: 2D [N_out / 64, per_chunk].

void main(tensor w_all, tensor s_all, tensor tile_expert, tensor w_out, tensor s_out, int first_tile) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int K_in = get_dim_size(w_all, 0);
    const int full = (K_in / 256) * 256;
    const int tail = K_in - full;

    for (int l = begin[1]; l < end[1]; ++l) {
        int5 tp = {first_tile + l, 0, 0, 0, 0};
        const int eid = s_i32_ld_g((__global__ int*)gen_addr(tp, tile_expert));
        if (eid < 0) continue;
        for (int blk = begin[0]; blk < end[0]; ++blk) {
            const int r0 = blk << 6;
            int5 ss = {r0, eid, 0, 0, 0}, sd = {r0, l, 0, 0, 0};
            v_f32_st_tnsr(sd, s_out, v_f32_ld_tnsr_b(ss, s_all));
            for (int r = 0; r < 64; ++r) {
                const int rr = r0 + r;
                for (int c = 0; c < full; c += 256) {
                    int5 src = {c, rr, eid, 0, 0}, dst = {c, rr, l, 0, 0};
                    v_u8_st_tnsr(dst, w_out, v_u8_ld_tnsr_b(src, w_all));
                }
                if (tail) {
                    int5 src = {full, rr, eid, 0, 0}, dst = {full, rr, l, 0, 0};
                    const uchar256 v = v_u8_ld_tnsr_b(src, w_all);
                    v_u8_st_tnsr_partial(dst, w_out, v, (unsigned char)(tail - 1), 0);
                }
            }
        }
    }
}
