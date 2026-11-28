// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device QSA sparse KV block gather directly from top-512 block IDs + own partial block.
// Used for 100% on-device sparse decode (R=1, ZERO host sync up to 256K!) and >32K sparse prefill (R=16).
// Inputs (TPC dim 0 fastest):
//   k_cache   [256, NKV, cap]    bf16
//   v_cache   [256, NKV, cap]    bf16
//   top_ids   [512, R]           i32
//   top_vals  [512, R]           f32
//   start_pos [1]                i32
// Outputs:
//   k_out     [256, 2052, NKV*R] bf16
//   v_out     [256, 2052, NKV*R] bf16
//   mask_out  [2052, R]          f32
// Index space: 2D [513, R].

void main(tensor k_cache, tensor v_cache, tensor top_ids, tensor top_vals, tensor start_pos_t,
          tensor k_out, tensor v_out, tensor mask_out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int NKV = get_dim_size(k_cache, 1);
    const int K = get_dim_size(top_ids, 0);
    int5 z = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(z, start_pos_t));
    const bfloat128 zero = (bfloat128)(bf16)0.0f;

    for (int r = begin[1]; r < end[1]; ++r) {
        const int visible = start_pos + r + 1;
        const int own_blk = visible >> 2;
        const int rem = visible - (own_blk << 2);

        for (int rank = begin[0]; rank < end[0]; ++rank) {
            int bid = own_blk;
            int cnt = rem;
            if (rank < K) {
                int5 tp = {rank, r, 0, 0, 0};
                bid = s_i32_ld_g((__global__ int*)gen_addr(tp, top_ids));
                const float val = s_f32_ld_g((__global__ float*)gen_addr(tp, top_vals));
                cnt = (val > -1.0e37f && bid >= 0 && bid < own_blk) ? 4 : 0;
            }
            const int t0 = rank << 2;
            const int base = bid << 2;
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + j;
                const int valid = (j < cnt);
                int5 mp = {t, r, 0, 0, 0};
                s_f32_st_g((__global__ float*)gen_addr(mp, mask_out), valid ? 0.0f : -1.0e9f);
                for (int h = 0; h < NKV; ++h) {
                    const int bh = r * NKV + h;
                    int5 d0 = {0, t, bh, 0, 0}, d1 = {128, t, bh, 0, 0};
                    if (valid) {
                        const int src_row = base + j;
                        int5 s0 = {0, h, src_row, 0, 0}, s1 = {128, h, src_row, 0, 0};
                        v_bf16_st_tnsr(d0, k_out, v_bf16_ld_tnsr_b(s0, k_cache));
                        v_bf16_st_tnsr(d1, k_out, v_bf16_ld_tnsr_b(s1, k_cache));
                        v_bf16_st_tnsr(d0, v_out, v_bf16_ld_tnsr_b(s0, v_cache));
                        v_bf16_st_tnsr(d1, v_out, v_bf16_ld_tnsr_b(s1, v_cache));
                    } else {
                        v_bf16_st_tnsr(d0, k_out, zero);
                        v_bf16_st_tnsr(d1, k_out, zero);
                        v_bf16_st_tnsr(d0, v_out, zero);
                        v_bf16_st_tnsr(d1, v_out, zero);
                    }
                }
            }
        }
    }
}
