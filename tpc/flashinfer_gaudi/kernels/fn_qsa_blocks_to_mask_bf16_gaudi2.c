// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device expansion of top-512 QSA block IDs into BF16 SDPA additive mask [KV, S].
// Zero KV gather needed for KV <= 32768!
// Inputs (TPC dim 0 fastest):
//   top_ids   [512, S]  i32
//   top_vals  [512, S]  f32
//   start_pos [1]       i32
// Output:
//   mask      [KV, S]   bf16  (KV % 128 == 0; 0.0 for selected/own cells, -3e38 otherwise)
// Index space: 1D [S].

void main(tensor top_ids, tensor top_vals, tensor start_pos_t, tensor mask) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int KV = get_dim_size(mask, 0);
    const int K = get_dim_size(top_ids, 0);
    int5 z = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(z, start_pos_t));
    const bfloat128 neg_inf = (bfloat128)(bf16)(-3.0e38f);
    const bf16 zero_b = (bf16)0.0f;

    for (int r = begin[0]; r < end[0]; ++r) {
        for (int c = 0; c < KV; c += 128) {
            int5 op = {c, r, 0, 0, 0};
            v_bf16_st_tnsr(op, mask, neg_inf);
        }
        const int visible = start_pos + r + 1;
        const int own_blk = visible >> 2;
        const int rem = visible - (own_blk << 2);

        for (int k = 0; k < K; ++k) {
            int5 tp = {k, r, 0, 0, 0};
            const float val = s_f32_ld_g((__global__ float*)gen_addr(tp, top_vals));
            const int bid = s_i32_ld_g((__global__ int*)gen_addr(tp, top_ids));
            if (val > -1.0e37f && bid >= 0 && bid < own_blk) {
                const int base = bid << 2;
                int5 m0 = {base, r, 0, 0, 0};
                int5 m2 = {base + 2, r, 0, 0, 0};
                s_i32_st_g((__global__ int*)gen_addr(m0, mask), 0);
                s_i32_st_g((__global__ int*)gen_addr(m2, mask), 0);
            }
        }
        const int own_base = own_blk << 2;
        for (int j = 0; j < rem; ++j) {
            int5 mj = {own_base + j, r, 0, 0, 0};
            s_bf16_st_g((__global__ bf16*)gen_addr(mj, mask), zero_b);
        }
    }
}
