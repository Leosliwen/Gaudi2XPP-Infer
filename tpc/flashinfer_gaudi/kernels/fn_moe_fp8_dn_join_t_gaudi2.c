// SPDX-License-Identifier: Apache-2.0
// The batched Down projection shares weight reads, then this kernel reduces
// the outputs in each token's router order with the original FP32 FMA.
#include "fn_v7_math.h"
#include "fn_gdn_verify_values.h"

void main(tensor parts, tensor weights, tensor shared, tensor output) {
    const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
    const int K = get_dim_size(parts, 1);
    for (int t = begin[1]; t < end[1]; ++t) {
        int5 wp = {0, t, 0, 0, 0};
        const float64 router = repeat_value_group(v_f32_ld_tnsr_b(wp, weights), 0);
        for (int tile = begin[0]; tile < end[0]; ++tile) {
            int5 op = {tile * 64, t, 0, 0, 0};
            float64 result = fn_bf16_to_f32_lo64(v_bf16_ld_tnsr_b(op, shared));
            for (int k = 0; k < K; ++k) {
                int5 rp = {tile * 64, k, t, 0, 0};
                result = v_f32_mac_b(v_f32_ld_tnsr_b(rp, parts), select_value(router, k), result);
            }
            const float128 packed = {result, (float64)0.0f};
            v_bf16_st_tnsr_partial(op, output, v_convert_f32_to_bf16_all_b(packed, SW_LINEAR), 63, 0);
        }
    }
}
