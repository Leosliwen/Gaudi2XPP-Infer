// SPDX-License-Identifier: Apache-2.0
#include "fn_v7_math.h"

__local__ float irms_cache[64];

void main(tensor core_b, tensor gdn_nw, tensor z, tensor gated_f8, tensor gated_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int HV = get_dim_size(core_b, 1);
    int5 wp = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wp, gdn_nw);
    const float64 w0 = fn_bf16_to_f32_lo64(wb);
    const float64 w1 = fn_bf16_to_f32_hi64(wb);

    for (int s = begin[0]; s < end[0]; ++s) {
        float64 peak = 0.0f;
        for (int h = 0; h < HV; ++h) {
            int5 p = {0, h, s, 0, 0};
            const bfloat128 cb = v_bf16_ld_tnsr_b(p, core_b);
            const bfloat128 zb = v_bf16_ld_tnsr_b(p, z);
            const float64 c0 = fn_bf16_to_f32_lo64(cb);
            const float64 c1 = fn_bf16_to_f32_hi64(cb);
            const float64 sq = v_f32_reduce_add(c0 * c0 + c1 * c1);
            const float64 irms = fn_rsqrt_f32(sq * (1.0f / 128.0f) + 1.0e-6f);
            // Store scalar irms in local array? Avoid vec[0] by saving into local vector or recomputing in pass 2 (3 cycles)!
            const float64 g0 = (c0 * irms * w0) * fn_sigmoid_f32(fn_bf16_to_f32_lo64(zb));
            const float64 g1 = (c1 * irms * w1) * fn_sigmoid_f32(fn_bf16_to_f32_hi64(zb));
            peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(g0, 0.0f, -g0, g0));
            peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(g1, 0.0f, -g1, g1));
        }
        (void)irms_cache;
        const float64 sc = v_f32_reduce_max(peak) * (1.0f / 240.0f) + 1.0e-30f;
        const float64 inv = 1.0f / sc;
        int5 sp = {0, s, 0, 0, 0};
        v_f32_st_tnsr_partial(sp, gated_scale, sc, 0, 0);

        for (int h = 0; h < HV; h += 2) {
            int5 p0 = {0, h, s, 0, 0}, p1 = {0, h + 1, s, 0, 0};
            const bfloat128 cb0 = v_bf16_ld_tnsr_b(p0, core_b);
            const bfloat128 zb0 = v_bf16_ld_tnsr_b(p0, z);
            const float64 c00 = fn_bf16_to_f32_lo64(cb0), c01 = fn_bf16_to_f32_hi64(cb0);
            const float64 ir0 = fn_rsqrt_f32(v_f32_reduce_add(c00 * c00 + c01 * c01) * (1.0f / 128.0f) + 1.0e-6f);

            const bfloat128 cb1 = v_bf16_ld_tnsr_b(p1, core_b);
            const bfloat128 zb1 = v_bf16_ld_tnsr_b(p1, z);
            const float64 c10 = fn_bf16_to_f32_lo64(cb1), c11 = fn_bf16_to_f32_hi64(cb1);
            const float64 ir1 = fn_rsqrt_f32(v_f32_reduce_add(c10 * c10 + c11 * c11) * (1.0f / 128.0f) + 1.0e-6f);

            float256 fv;
            fv.v1 = (c00 * ir0 * w0) * fn_sigmoid_f32(fn_bf16_to_f32_lo64(zb0)) * inv;
            fv.v2 = (c01 * ir0 * w1) * fn_sigmoid_f32(fn_bf16_to_f32_hi64(zb0)) * inv;
            fv.v3 = (c10 * ir1 * w0) * fn_sigmoid_f32(fn_bf16_to_f32_lo64(zb1)) * inv;
            fv.v4 = (c11 * ir1 * w1) * fn_sigmoid_f32(fn_bf16_to_f32_hi64(zb1)) * inv;
            int5 fp = {h << 7, s, 0, 0, 0};
            v_f8_st_tnsr(fp, gated_f8, v_convert_f32_to_f8_all_b(fv, SW_LINEAR));
        }
    }
}
