// SPDX-License-Identifier: Apache-2.0
// One word per unique expert. Bits 0..9 hold the expert ID, and each token
// has five bits for its slot plus one (zero means the token did not route here).
__local__ int experts[64];
__local__ int routes[64];

void main(tensor topk_idx, tensor routing) {
    if (get_index_space_offset()[0] != 0) return;
    const int K = get_dim_size(topk_idx, 0);
    const int T = get_dim_size(topk_idx, 1);
    int size = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int5 p = {k, t, 0, 0, 0};
            const int eid = s_i32_ld_g((__global__ int*)gen_addr(p, topk_idx));
            int u = 0;
            while (u < size && experts[u] != eid) ++u;
            if (u == size) {
                experts[u] = eid;
                routes[u] = eid;
                ++size;
            }
            routes[u] |= (k + 1) << (10 + 5 * t);
        }
    }
    for (int u = 0; u < K * T; ++u) {
        int5 p = {u, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(p, routing), u < size ? routes[u] : -1);
    }
}
