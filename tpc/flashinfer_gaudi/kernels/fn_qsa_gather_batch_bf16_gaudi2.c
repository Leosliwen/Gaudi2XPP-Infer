// SPDX-License-Identifier: Apache-2.0
// g2fn: Batched Sparse QSA KV Gather + Additive Mask Generator for Gaudi2.
//
// Inputs (TPC dim 0 fastest):
//   k_cache  [256, NKV, cap]    bf16
//   v_cache  [256, NKV, cap]    bf16
//   sel_idx  [B, R]             i32   (token index in [0, cap), or < 0 for masked padding)
// Outputs:
//   k_out    [256, B, NKV * R]  bf16  (ready directly for GQA batch_gemm without transpose)
//   v_out    [256, B, NKV * R]  bf16
//   mask_out [B, R]             f32   (0.0f if sel_idx >= 0, -1e9f otherwise)
// Index space: 2D [B / 4, R].

void main(tensor k_cache, tensor v_cache, tensor sel_idx, tensor k_out, tensor v_out, tensor mask_out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int NKV = get_dim_size(k_cache, 1);
    const bfloat128 zero = (bfloat128)(bf16)0.0f;

    for (int r = begin[1]; r < end[1]; ++r) {
        for (int blk = begin[0]; blk < end[0]; ++blk) {
            const int t0 = blk << 2;
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + j;
                int5 ip = {t, r, 0, 0, 0};
                const int idx = s_i32_ld_g((__global__ int*)gen_addr(ip, sel_idx));
                s_f32_st_g((__global__ float*)gen_addr(ip, mask_out), idx >= 0 ? 0.0f : -1.0e9f);
                for (int h = 0; h < NKV; ++h) {
                    const int bh = r * NKV + h;
                    int5 d0 = {0, t, bh, 0, 0};
                    int5 d1 = {128, t, bh, 0, 0};
                    if (idx >= 0) {
                        int5 s0 = {0, h, idx, 0, 0};
                        int5 s1 = {128, h, idx, 0, 0};
                        const bfloat128 k0 = v_bf16_ld_tnsr_b(s0, k_cache);
                        const bfloat128 k1 = v_bf16_ld_tnsr_b(s1, k_cache);
                        const bfloat128 v0 = v_bf16_ld_tnsr_b(s0, v_cache);
                        const bfloat128 v1 = v_bf16_ld_tnsr_b(s1, v_cache);
                        v_bf16_st_tnsr(d0, k_out, k0);
                        v_bf16_st_tnsr(d1, k_out, k1);
                        v_bf16_st_tnsr(d0, v_out, v0);
                        v_bf16_st_tnsr(d1, v_out, v1);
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
