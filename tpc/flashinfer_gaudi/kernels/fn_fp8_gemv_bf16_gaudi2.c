// SPDX-License-Identifier: Apache-2.0
// g2fn V8.1: Universal 24-TPC FP8 Weight-Only BF16-Act GEMV for S=1 Decode.
// Inputs (TPC dim 0 fastest):
//   x  [K, 1]  bf16  (K % 64 == 0)
//   w  [K, N]  f8    (row-major [N, K] FP8 E4M3 weights)
//   s  [N]     f32   (per-row F32 dequant scales)
// Output:
//   y  [N, 1]  bf16  (y[r] = bf16((w[r] . x) * s[r]))
// Index space: 1D [(N + 31) / 32] (32 rows per block across all 24 TPCs).
#include "fn_v7_math.h"

__local__ bfloat128 xl[48];  // 12 KiB VLM -> holds up to 6144 BF16 elements (permuted [even128, odd128] per 256)

static inline void load_x_tile_eo(tensor x, int c0, int tile_k) {
    const int full256 = (tile_k >> 8) << 8;
    for (int c = 0; c < full256; c += 256) {
        int5 p0 = {c0 + c, 0, 0, 0, 0};
        int5 p1 = {c0 + c + 128, 0, 0, 0, 0};
        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, x));
        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, x));
        float128 pe = {f0.v1, f1.v1};  // even 128: [0,2,...,254]
        float128 po = {f0.v2, f1.v2};  // odd  128: [1,3,...,255]
        xl[c >> 7] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
        xl[(c >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
    }
    const int tail = tile_k - full256;
    if (tail > 0) {
        const ushort128 lane16 = V_LANE_ID_16;
        int5 p0 = {c0 + full256, 0, 0, 0, 0};
        bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x);
        if (tail < 128) {
            x0 = (bfloat128)v_u16_sel_less_u16_b(lane16, (unsigned short)tail, (ushort128)x0, (unsigned short)0);
        }
        bfloat128 x1 = (bfloat128)0;
        if (tail > 128) {
            int5 p1 = {c0 + full256 + 128, 0, 0, 0, 0};
            x1 = v_bf16_ld_tnsr_b(p1, x);
            x1 = (bfloat128)v_u16_sel_less_u16_b(lane16, (unsigned short)(tail - 128), (ushort128)x1, (unsigned short)0);
        }
        const float128 f0 = v_convert_bf16_to_f32_all_b(x0);
        const float128 f1 = v_convert_bf16_to_f32_all_b(x1);
        float128 pe = {f0.v1, f1.v1};
        float128 po = {f0.v2, f1.v2};
        xl[full256 >> 7] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
        xl[(full256 >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
    }
}

void main(tensor x, tensor w, tensor s, tensor y) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int K = get_dim_size(w, 0);
    const int N = get_dim_size(w, 1);
    const uint64 lane = (uint64)V_LANE_ID_32;
    const uchar256 lane8 = V_LANE_ID_8;

    const int single_tile = (K <= 6144);
    if (single_tile) {
        load_x_tile_eo(x, 0, K);
    }

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk << 5;
        int rem_n = N - r0;
        if (rem_n <= 0) continue;
        if (rem_n > 32) rem_n = 32;

        float64 res = 0.0f;
        for (int c0 = 0; c0 < K; c0 += 6144) {
            int tile_k = K - c0;
            if (tile_k > 6144) tile_k = 6144;
            if (!single_tile) {
                load_x_tile_eo(x, c0, tile_k);
            }
            const int full256 = (tile_k >> 8) << 8;
            const int tail = tile_k - full256;

            for (int r = 0; r < rem_n; r += 4) {
                const int r_0 = r0 + r;
                const int r_1 = (r + 1 < rem_n) ? (r0 + r + 1) : r_0;
                const int r_2 = (r + 2 < rem_n) ? (r0 + r + 2) : r_0;
                const int r_3 = (r + 3 < rem_n) ? (r0 + r + 3) : r_0;

                float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
                for (int c = 0; c < full256; c += 256) {
                    const bfloat128 x0 = xl[c >> 7];
                    const bfloat128 x1 = xl[(c >> 7) + 1];
                    int5 p0 = {c0 + c, r_0, 0, 0, 0};
                    int5 p1 = {c0 + c, r_1, 0, 0, 0};
                    int5 p2 = {c0 + c, r_2, 0, 0, 0};
                    int5 p3 = {c0 + c, r_3, 0, 0, 0};
                    const bfloat256 q0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p0, w), 0);
                    const bfloat256 q1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p1, w), 0);
                    const bfloat256 q2 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p2, w), 0);
                    const bfloat256 q3 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p3, w), 0);
                    a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0);
                    a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
                    a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2);
                    a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
                    a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0);
                    a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
                    a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2);
                    a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
                }
                if (tail > 0) {
                    const bfloat128 x0 = xl[full256 >> 7];
                    const bfloat128 x1 = xl[(full256 >> 7) + 1];
                    int5 p0 = {c0 + full256, r_0, 0, 0, 0};
                    int5 p1 = {c0 + full256, r_1, 0, 0, 0};
                    int5 p2 = {c0 + full256, r_2, 0, 0, 0};
                    int5 p3 = {c0 + full256, r_3, 0, 0, 0};
                    const uchar256 m0 = v_u8_sel_less_u8_b(lane8, (unsigned char)tail, v_u8_ld_tnsr_b(p0, w), (unsigned char)0);
                    const uchar256 m1 = v_u8_sel_less_u8_b(lane8, (unsigned char)tail, v_u8_ld_tnsr_b(p1, w), (unsigned char)0);
                    const uchar256 m2 = v_u8_sel_less_u8_b(lane8, (unsigned char)tail, v_u8_ld_tnsr_b(p2, w), (unsigned char)0);
                    const uchar256 m3 = v_u8_sel_less_u8_b(lane8, (unsigned char)tail, v_u8_ld_tnsr_b(p3, w), (unsigned char)0);
                    const bfloat256 q0 = v_convert_f8_to_bf16_all_b((minifloat256)m0, 0);
                    const bfloat256 q1 = v_convert_f8_to_bf16_all_b((minifloat256)m1, 0);
                    const bfloat256 q2 = v_convert_f8_to_bf16_all_b((minifloat256)m2, 0);
                    const bfloat256 q3 = v_convert_f8_to_bf16_all_b((minifloat256)m3, 0);
                    a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0);
                    a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
                    a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2);
                    a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
                    a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0);
                    a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
                    a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2);
                    a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
                }
                const float64 d0 = v_f32_reduce_add(a0.v1 + a0.v2);
                const float64 d1 = v_f32_reduce_add(a1.v1 + a1.v2);
                const float64 d2 = v_f32_reduce_add(a2.v1 + a2.v2);
                const float64 d3 = v_f32_reduce_add(a3.v1 + a3.v2);
                res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 0), res + d0, res);
                res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 1), res + d1, res);
                res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 2), res + d2, res);
                res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 3), res + d3, res);
            }
        }

        int5 sp = {r0, 0, 0, 0, 0};
        res = res * v_f32_ld_tnsr_b(sp, s);
        float128 pair;
        pair.v1 = res;
        pair.v2 = (float64)0.0f;
        const bfloat128 out_b = v_convert_f32_to_bf16_all_b(pair, SW_LINEAR);
        int5 op = {r0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(op, y, out_b, (unsigned char)(rem_n - 1), 0);
    }
}
