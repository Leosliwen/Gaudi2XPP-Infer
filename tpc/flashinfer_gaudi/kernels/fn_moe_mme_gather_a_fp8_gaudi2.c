// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME gather + per-row FP8 quantization of input tokens into tile chunk.
// x [H, S] f32 (H % 256 == 0, H <= 4096), bucket [tiles*M] i32, tile_rows [tiles] i32
// -> a_out [H, M, per_chunk] f8, a_scale [M, per_chunk] f32.
// Params: int top_k, int first_tile. Index space: 2D [M / 8, per_chunk].

__local__ float64 cached[64];

void main(tensor x, tensor bucket, tensor tile_rows, tensor a_out, tensor a_scale, int top_k, int first_tile) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int M = get_dim_size(a_out, 1);

    for (int l = begin[1]; l < end[1]; ++l) {
        const int tile = first_tile + l;
        int5 tp = {tile, 0, 0, 0, 0};
        const int total = s_i32_ld_g((__global__ int*)gen_addr(tp, tile_rows));
        for (int chunk = begin[0]; chunk < end[0]; ++chunk) {
            const int r_start = chunk << 3;
            const int stop = r_start + 8 < total ? r_start + 8 : total;
            if (r_start >= stop) continue;
            int xrows[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r_start + i < stop ? r_start + i : r_start;
                int5 bp = {tile * M + r, 0, 0, 0, 0};
                xrows[i] = s_i32_ld_g((__global__ int*)gen_addr(bp, bucket)) / top_k;
            }
            for (int r = r_start; r < stop; ++r) {
                const int xrow = xrows[r - r_start];
                float64 peak = 0.0f;
                for (int k = 0; k < H; k += 256) {
                    int5 xp = {k, xrow, 0, 0, 0};
                    float64 v0 = v_f32_ld_tnsr_b(xp, x); xp[0] += 64;
                    float64 v1 = v_f32_ld_tnsr_b(xp, x); xp[0] += 64;
                    float64 v2 = v_f32_ld_tnsr_b(xp, x); xp[0] += 64;
                    float64 v3 = v_f32_ld_tnsr_b(xp, x);
                    cached[(k >> 6) + 0] = v0;
                    cached[(k >> 6) + 1] = v1;
                    cached[(k >> 6) + 2] = v2;
                    cached[(k >> 6) + 3] = v3;
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v0, 0.0f, -v0, v0));
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v1, 0.0f, -v1, v1));
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v2, 0.0f, -v2, v2));
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v3, 0.0f, -v3, v3));
                }
                const float64 scale_v = v_f32_reduce_max(peak) * (1.0f / 240.0f) + 1.0e-30f;
                const float64 inv_v = 1.0f / scale_v;
                int5 sp = {r, l, 0, 0, 0};
                v_f32_st_tnsr_partial(sp, a_scale, scale_v, 0, 0);
                for (int k = 0; k < H; k += 256) {
                    float256 fv;
                    fv.v1 = cached[(k >> 6) + 0] * inv_v;
                    fv.v2 = cached[(k >> 6) + 1] * inv_v;
                    fv.v3 = cached[(k >> 6) + 2] * inv_v;
                    fv.v4 = cached[(k >> 6) + 3] * inv_v;
                    int5 ap = {k, r, l, 0, 0};
                    v_f8_st_tnsr(ap, a_out, v_convert_f32_to_f8_all_b(fv, SW_LINEAR));
                }
            }
        }
    }
}
