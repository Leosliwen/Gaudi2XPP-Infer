// SPDX-License-Identifier: Apache-2.0
// g2fn V9: Expert-deduplicated 24-TPC Top-K FP8 Down GEMV for T <= 4 tokens.
// Inputs (dim 0 fastest):
//   act        [I, K, T]  bf16  (LINEAR)
//   routing    [U]        i32
//   w_dn       [I, H, E]  f8
//   s_dn       [H, E]     f32
// Output:
//   out        [H, K, T]  f32
// Index space: 1D [H / 16].
#include "fn_v7_math.h"

__local__ bfloat128 av[32];   // up to 4 active tokens * 6 vecs (I<=768) = 24 vecs = 6 KiB VLM
__local__ int routing_l[64];

void main(tensor act, tensor routing, tensor w_dn, tensor s_dn, tensor out) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int I = get_dim_size(act, 0);
    const int T = get_dim_size(act, 2);
    const int U = get_dim_size(routing, 0);
    const int full = (I / 256) * 256;
    const int tail = I - full;
    const int vecs_per_k = ((I + 255) / 256) * 2;
    const uint64 lane = (uint64)V_LANE_ID_32;
    const uchar256 lane8 = V_LANE_ID_8;
    const ushort128 lane16 = V_LANE_ID_16;

    // Cache the packed expert plan while handling these output tiles.
    int n_uniq = 0;
    for (int u = 0; u < U; ++u) {
        int5 ep = {u, 0, 0, 0, 0};
        const int route = s_i32_ld_g((__global__ int*)gen_addr(ep, routing));
        if (route < 0) break;
        routing_l[n_uniq] = route;
        ++n_uniq;
    }

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk << 4;
        for (int u = 0; u < n_uniq; ++u) {
            const int route = routing_l[u];
            const int eid = route & 1023;
            int at[4];
            int slots[4];
            int na = 0;
            for (int t = 0; t < T; ++t) {
                const int k = ((route >> (10 + 5 * t)) & 31) - 1;
                if (k >= 0) {
                    at[na] = t;
                    slots[na] = k;
                    const int bv = na * vecs_per_k;
                    for (int c = 0; c < full; c += 256) {
                        int5 p0 = {c, k, t, 0, 0}, p1 = {c + 128, k, t, 0, 0};
                        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, act));
                        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, act));
                        float128 pe = {f0.v1, f1.v1};
                        float128 po = {f0.v2, f1.v2};
                        av[bv + (c >> 7)] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
                        av[bv + (c >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
                    }
                    if (tail > 0) {
                        int5 p0 = {full, k, t, 0, 0};
                        bfloat128 x0 = v_bf16_ld_tnsr_b(p0, act);
                        if (tail < 128) {
                            x0 = (bfloat128)v_u16_sel_less_u16_b(lane16, (unsigned short)tail, (ushort128)x0, (unsigned short)0);
                        }
                        bfloat128 x1 = (bfloat128)0;
                        if (tail > 128) {
                            int5 p1 = {full + 128, k, t, 0, 0};
                            x1 = v_bf16_ld_tnsr_b(p1, act);
                            x1 = (bfloat128)v_u16_sel_less_u16_b(lane16, (unsigned short)(tail - 128), (ushort128)x1, (unsigned short)0);
                        }
                        const float128 f0 = v_convert_bf16_to_f32_all_b(x0);
                        const float128 f1 = v_convert_bf16_to_f32_all_b(x1);
                        float128 pe = {f0.v1, f1.v1};
                        float128 po = {f0.v2, f1.v2};
                        av[bv + (full >> 7)] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
                        av[bv + (full >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
                    }
                    ++na;
                }
            }
            if (na == 0) continue;

            int5 sp = {r0, eid, 0, 0, 0};
            const float64 sc = v_f32_ld_tnsr_b(sp, s_dn);

            if (na == 1) {
                float64 dot = 0.0f;
                for (int r = 0; r < 16; r += 8) {
                    const int rr = r0 + r;
                    float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
                    float128 a4 = {0.0f, 0.0f}, a5 = {0.0f, 0.0f}, a6 = {0.0f, 0.0f}, a7 = {0.0f, 0.0f};
                    for (int c = 0; c < full; c += 256) {
                        const bfloat128 x0 = av[c >> 7];
                        const bfloat128 x1 = av[(c >> 7) + 1];
                        int5 p0 = {c, rr + 0, eid, 0, 0}, p1 = {c, rr + 1, eid, 0, 0};
                        int5 p2 = {c, rr + 2, eid, 0, 0}, p3 = {c, rr + 3, eid, 0, 0};
                        int5 p4 = {c, rr + 4, eid, 0, 0}, p5 = {c, rr + 5, eid, 0, 0};
                        int5 p6 = {c, rr + 6, eid, 0, 0}, p7 = {c, rr + 7, eid, 0, 0};
                        const bfloat256 q0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p0, w_dn), 0);
                        const bfloat256 q1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p1, w_dn), 0);
                        const bfloat256 q2 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p2, w_dn), 0);
                        const bfloat256 q3 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p3, w_dn), 0);
                        const bfloat256 q4 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p4, w_dn), 0);
                        const bfloat256 q5 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p5, w_dn), 0);
                        const bfloat256 q6 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p6, w_dn), 0);
                        const bfloat256 q7 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p7, w_dn), 0);
                        a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0); a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
                        a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2); a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
                        a4 = v_bf16_mac_acc32_b(q4.v1, x0, a4); a5 = v_bf16_mac_acc32_b(q5.v1, x0, a5);
                        a6 = v_bf16_mac_acc32_b(q6.v1, x0, a6); a7 = v_bf16_mac_acc32_b(q7.v1, x0, a7);
                        a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0); a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
                        a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2); a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
                        a4 = v_bf16_mac_acc32_b(q4.v2, x1, a4); a5 = v_bf16_mac_acc32_b(q5.v2, x1, a5);
                        a6 = v_bf16_mac_acc32_b(q6.v2, x1, a6); a7 = v_bf16_mac_acc32_b(q7.v2, x1, a7);
                    }
                    if (tail > 0) {
                        const bfloat128 x0 = av[full >> 7];
                        const bfloat128 x1 = av[(full >> 7) + 1];
                        const unsigned char tc = (unsigned char)tail;
                        int5 p0 = {full, rr + 0, eid, 0, 0}, p1 = {full, rr + 1, eid, 0, 0};
                        int5 p2 = {full, rr + 2, eid, 0, 0}, p3 = {full, rr + 3, eid, 0, 0};
                        int5 p4 = {full, rr + 4, eid, 0, 0}, p5 = {full, rr + 5, eid, 0, 0};
                        int5 p6 = {full, rr + 6, eid, 0, 0}, p7 = {full, rr + 7, eid, 0, 0};
                        const bfloat256 q0 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p0, w_dn), (unsigned char)0), 0);
                        const bfloat256 q1 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p1, w_dn), (unsigned char)0), 0);
                        const bfloat256 q2 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p2, w_dn), (unsigned char)0), 0);
                        const bfloat256 q3 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p3, w_dn), (unsigned char)0), 0);
                        const bfloat256 q4 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p4, w_dn), (unsigned char)0), 0);
                        const bfloat256 q5 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p5, w_dn), (unsigned char)0), 0);
                        const bfloat256 q6 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p6, w_dn), (unsigned char)0), 0);
                        const bfloat256 q7 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p7, w_dn), (unsigned char)0), 0);
                        a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0); a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
                        a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2); a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
                        a4 = v_bf16_mac_acc32_b(q4.v1, x0, a4); a5 = v_bf16_mac_acc32_b(q5.v1, x0, a5);
                        a6 = v_bf16_mac_acc32_b(q6.v1, x0, a6); a7 = v_bf16_mac_acc32_b(q7.v1, x0, a7);
                        a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0); a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
                        a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2); a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
                        a4 = v_bf16_mac_acc32_b(q4.v2, x1, a4); a5 = v_bf16_mac_acc32_b(q5.v2, x1, a5);
                        a6 = v_bf16_mac_acc32_b(q6.v2, x1, a6); a7 = v_bf16_mac_acc32_b(q7.v2, x1, a7);
                    }
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 0), v_f32_reduce_add(a0.v1 + a0.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 1), v_f32_reduce_add(a1.v1 + a1.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 2), v_f32_reduce_add(a2.v1 + a2.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 3), v_f32_reduce_add(a3.v1 + a3.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 4), v_f32_reduce_add(a4.v1 + a4.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 5), v_f32_reduce_add(a5.v1 + a5.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 6), v_f32_reduce_add(a6.v1 + a6.v2), dot);
                    dot = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 7), v_f32_reduce_add(a7.v1 + a7.v2), dot);
                }
                int5 op = {r0, slots[0], at[0], 0, 0};
                v_f32_st_tnsr_partial(op, out, dot * sc, 15, 0);
            } else {
                float64 dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int r = 0; r < 16; r += 2) {
                    const int rr = r0 + r;
                    float128 s0[4], s1[4];
                    for (int a = 0; a < 4; ++a) {
                        s0[a].v1 = 0.0f; s0[a].v2 = 0.0f;
                        s1[a].v1 = 0.0f; s1[a].v2 = 0.0f;
                    }
                    for (int c = 0; c < full; c += 256) {
                        int5 p0 = {c, rr + 0, eid, 0, 0}, p1 = {c, rr + 1, eid, 0, 0};
                        const bfloat256 q0 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p0, w_dn), 0);
                        const bfloat256 q1 = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(p1, w_dn), 0);
                        for (int a = 0; a < na; ++a) {
                            const int bv = a * vecs_per_k;
                            const bfloat128 x0 = av[bv + (c >> 7)];
                            const bfloat128 x1 = av[bv + (c >> 7) + 1];
                            s0[a] = v_bf16_mac_acc32_b(q0.v1, x0, s0[a]);
                            s1[a] = v_bf16_mac_acc32_b(q1.v1, x0, s1[a]);
                            s0[a] = v_bf16_mac_acc32_b(q0.v2, x1, s0[a]);
                            s1[a] = v_bf16_mac_acc32_b(q1.v2, x1, s1[a]);
                        }
                    }
                    if (tail > 0) {
                        const unsigned char tc = (unsigned char)tail;
                        int5 p0 = {full, rr + 0, eid, 0, 0}, p1 = {full, rr + 1, eid, 0, 0};
                        const bfloat256 q0 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p0, w_dn), (unsigned char)0), 0);
                        const bfloat256 q1 = v_convert_f8_to_bf16_all_b((minifloat256)v_u8_sel_less_u8_b(lane8, tc, v_u8_ld_tnsr_b(p1, w_dn), (unsigned char)0), 0);
                        for (int a = 0; a < na; ++a) {
                            const int bv = a * vecs_per_k;
                            const bfloat128 x0 = av[bv + (full >> 7)];
                            const bfloat128 x1 = av[bv + (full >> 7) + 1];
                            s0[a] = v_bf16_mac_acc32_b(q0.v1, x0, s0[a]);
                            s1[a] = v_bf16_mac_acc32_b(q1.v1, x0, s1[a]);
                            s0[a] = v_bf16_mac_acc32_b(q0.v2, x1, s0[a]);
                            s1[a] = v_bf16_mac_acc32_b(q1.v2, x1, s1[a]);
                        }
                    }
                    for (int a = 0; a < na; ++a) {
                        dot[a] = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 0), v_f32_reduce_add(s0[a].v1 + s0[a].v2), dot[a]);
                        dot[a] = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 1), v_f32_reduce_add(s1[a].v1 + s1[a].v2), dot[a]);
                    }
                }
                for (int a = 0; a < na; ++a) {
                    int5 op = {r0, slots[a], at[a], 0, 0};
                    v_f32_st_tnsr_partial(op, out, dot[a] * sc, 15, 0);
                }
            }
        }

    }
}
