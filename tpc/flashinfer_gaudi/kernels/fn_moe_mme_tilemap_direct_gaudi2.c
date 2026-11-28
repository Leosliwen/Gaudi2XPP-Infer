// SPDX-License-Identifier: Apache-2.0
// g2fn V6: Direct-on-w_all MoE bucketing step 3 — map tile [0..E-1] directly to expert j,
// and tile [E..E+O-1] to overflow experts via binary search on ovf_end.
// ovf_end [E] f32, ovf_start [E] f32, totals [E] i32 -> tile_expert [E+O] i32, tile_rows [E+O] i32.
// Param: int C. Index space: 1D [E + O].

void main(tensor ovf_end, tensor ovf_start, tensor totals, tensor tile_expert, tensor tile_rows, int C) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int E = get_dim_size(ovf_end, 0);

    for (int j = begin[0]; j < end[0]; ++j) {
        int expert = -1, count = 0;
        if (j < E) {
            expert = j;
            int5 ep = {j, 0, 0, 0, 0};
            const int tot = s_i32_ld_g((__global__ int*)gen_addr(ep, totals));
            count = tot < C ? tot : C;
        } else {
            const int oj = j - E;
            int lo = 0, hi = E;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                int5 mp = {mid, 0, 0, 0, 0};
                if ((int)s_f32_ld_g((__global__ float*)gen_addr(mp, ovf_end)) > oj) hi = mid;
                else lo = mid + 1;
            }
            if (lo < E) {
                int5 ep = {lo, 0, 0, 0, 0};
                const int first = (int)s_f32_ld_g((__global__ float*)gen_addr(ep, ovf_start));
                const int tot = s_i32_ld_g((__global__ int*)gen_addr(ep, totals));
                const int rem = tot - C - (oj - first) * C;
                expert = lo;
                count = rem < C ? (rem > 0 ? rem : 0) : C;
            }
        }
        int5 op = {j, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(op, tile_expert), expert);
        s_i32_st_g((__global__ int*)gen_addr(op, tile_rows), count);
    }
}
