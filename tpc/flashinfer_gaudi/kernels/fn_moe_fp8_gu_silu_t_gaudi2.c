// SPDX-License-Identifier: Apache-2.0
// Verification Gate/Up reuses one expert weight load for all routed rows.
__local__ bfloat128 xl[60];

#include "fn_moe_fp8_gu_math.h"


typedef struct { float64 a, b, c, d; } RoutedDots;

static inline RoutedDots gemv32_routed(tensor x, int weight, int expert, int eid, int fourth,
                                       int row, int H, int count, tensor scales) {
    const uint64 lane = (uint64)V_LANE_ID_32;
    const int stride = H >> 7;
    RoutedDots result = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < 32; ++r) {
        float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
        float128 a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
        for (int col = 0; col < H; col += 256) {
            int5 wp = {col, row + r, expert, 0, 0};
            const bfloat256 q = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(wp, weight), 0);
            const int i = col >> 7;
            a0 = v_bf16_mac_acc32_b(q.v1, xl[i], a0);
            a0 = v_bf16_mac_acc32_b(q.v2, xl[i + 1], a0);
            a1 = v_bf16_mac_acc32_b(q.v1, xl[stride + i], a1);
            a1 = v_bf16_mac_acc32_b(q.v2, xl[stride + i + 1], a1);
            if (count >= 3) {
                a2 = v_bf16_mac_acc32_b(q.v1, xl[2 * stride + i], a2);
                a2 = v_bf16_mac_acc32_b(q.v2, xl[2 * stride + i + 1], a2);
            }
            if (count == 4) {
                int5 xp = {col, fourth, 0, 0, 0};
                a3 = v_bf16_mac_acc32_b(q.v1, v_bf16_ld_tnsr_b(xp, x), a3);
                xp[0] += 128;
                a3 = v_bf16_mac_acc32_b(q.v2, v_bf16_ld_tnsr_b(xp, x), a3);
            }
        }
        result.a = v_f32_sel_eq_u32_b(lane, r, v_f32_reduce_add(a0.v1 + a0.v2), result.a);
        result.b = v_f32_sel_eq_u32_b(lane, r, v_f32_reduce_add(a1.v1 + a1.v2), result.b);
        if (count >= 3) result.c = v_f32_sel_eq_u32_b(lane, r, v_f32_reduce_add(a2.v1 + a2.v2), result.c);
        if (count == 4) result.d = v_f32_sel_eq_u32_b(lane, r, v_f32_reduce_add(a3.v1 + a3.v2), result.d);
    }
    int5 coord = {row, eid, 0, 0, 0};
    const float64 scale = v_f32_ld_tnsr_b(coord, scales);
    result.a *= scale; result.b *= scale; result.c *= scale; result.d *= scale;
    return result;
}

static inline void store_act(tensor act, int row, int slot, int token, float64 gate, float64 up) {
    int5 p = {row, slot, token, 0, 0};
    v_bf16_st_tnsr_partial(p, act, f32_to_bf16_lo64(silu_vec_f32(gate) * up), 31, 0);
}

void main(tensor x, tensor routing, tensor w0, tensor w1, tensor scales, tensor act) {
    const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0), T = get_dim_size(x, 1);
    const int I = get_dim_size(act, 0), E0 = get_dim_size(w0, 2), U = get_dim_size(routing, 0);
    const int stride = H >> 7;
    for (int member = begin[0]; member < end[0]; ++member) {
        const int tile = member / U, u = member - tile * U;
        const int row = tile << 5;
        int5 p = {u, 0, 0, 0, 0};
        const int route = s_i32_ld_g((__global__ int*)gen_addr(p, routing));
        if (route < 0) continue;
        const int eid = route & 1023;
        const int weight = (eid < E0) ? 2 : 3;
        const int expert = (eid < E0) ? eid : eid - E0;
        int tokens[4], slots[4], count = 0;
        for (int t = 0; t < T; ++t) {
            const int slot = ((route >> (10 + 5 * t)) & 31) - 1;
            if (slot < 0) continue;
            tokens[count] = t;
            slots[count] = slot;
            if (count < 3) {
                for (int col = 0; col < H; col += 128) {
                    int5 xp = {col, t, 0, 0, 0};
                    xl[count * stride + (col >> 7)] = v_bf16_ld_tnsr_b(xp, x);
                }
            }
            ++count;
        }
        if (count == 1) {
            const float64 g = gemv32_row_block(weight, expert, eid, row, H, scales);
            const float64 z = gemv32_row_block(weight, expert, eid, I + row, H, scales);
            store_act(act, row, slots[0], tokens[0], g, z);
            continue;
        }
        const int fourth = (count == 4) ? tokens[3] : 0;
        const RoutedDots g = gemv32_routed(x, weight, expert, eid, fourth, row, H, count, scales);
        const RoutedDots z = gemv32_routed(x, weight, expert, eid, fourth, I + row, H, count, scales);
        store_act(act, row, slots[0], tokens[0], g.a, z.a);
        store_act(act, row, slots[1], tokens[1], g.b, z.b);
        if (count >= 3) store_act(act, row, slots[2], tokens[2], g.c, z.c);
        if (count == 4) store_act(act, row, slots[3], tokens[3], g.d, z.d);
    }
    (void)w1;
}
