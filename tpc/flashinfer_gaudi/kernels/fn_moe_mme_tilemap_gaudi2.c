// SPDX-License-Identifier: Apache-2.0
// g2fn: On-device MoE MME bucketing step 3 — map each tile j to (tile_expert[j], tile_rows[j]).
// end_ [E] f32, start [E] f32, totals [E] i32 -> tile_expert [tiles] i32, tile_rows [tiles] i32.
// Param: int M. Index space: 1D [tiles].

void main(tensor end_, tensor start, tensor totals, tensor tile_expert, tensor tile_rows, int M) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int E = get_dim_size(end_, 0);

    for (int j = begin[0]; j < end[0]; ++j) {
        int lo = 0, hi = E;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            int5 mp = {mid, 0, 0, 0, 0};
            if ((int)s_f32_ld_g((__global__ float*)gen_addr(mp, end_)) > j) hi = mid;
            else lo = mid + 1;
        }
        int expert = -1, count = 0;
        if (lo < E) {
            int5 ep = {lo, 0, 0, 0, 0};
            const int first = (int)s_f32_ld_g((__global__ float*)gen_addr(ep, start));
            const int total = s_i32_ld_g((__global__ int*)gen_addr(ep, totals));
            const int left = total - (j - first) * M;
            expert = lo;
            count = left < M ? left : M;
        }
        int5 tp = {j, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(tp, tile_expert), expert);
        s_i32_st_g((__global__ int*)gen_addr(tp, tile_rows), count);
    }
}
