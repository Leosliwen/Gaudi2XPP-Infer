// SPDX-License-Identifier: Apache-2.0
// g2fn V9: T-token (T <= 8) exact sequential GDN verify in registers.
// Reads state_in [128, 128, HV, 1] f32 ONCE (read-only!), runs T exact updates in registers,
// emits output [128, HV, T] bf16 and final state_out [128, 128, HV, 1] f32.
// Index space: 2D [4, HV] (32 value rows per work item).
#include "fn_gdn_verify_values.h"

__local__ float64 q_lo_l[8];
__local__ float64 q_hi_l[8];
__local__ float64 k_lo_l[8];
__local__ float64 k_hi_l[8];
__local__ float decay_l[8];
__local__ float beta_l[8];
__local__ float64 v_lo_l[8], v_hi_l[8];

static inline float64_pair_t bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v1);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v2);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

void main(tensor state_in, tensor packed_qkv, tensor decay, tensor beta, tensor state_out, tensor output) {
    const uchar256 broadcast_lane_zero = 0x80;
    const int5 index_start = get_index_space_offset();
    const int5 index_end = get_index_space_size() + index_start;
    const int key_dim = 128;
    const int value_dim = 128;
    const int value_heads = get_dim_size(state_in, 2);
    const int packed_width = get_dim_size(packed_qkv, 0);
    const int T = get_dim_size(packed_qkv, 1);
    const int key_heads = (packed_width - value_heads * value_dim) / (2 * key_dim);
    const int head_repeat = value_heads / key_heads;
    const int key_offset = key_heads * key_dim;
    const int value_offset = 2 * key_offset;
    const float q_scale = 0.08838834764831845f;

    for (int value_head = index_start[1]; value_head < index_end[1]; ++value_head) {
        const int value_start = index_start[0] * 32;
        const int value_end = index_end[0] * 32;
        const int key_head = value_head / head_repeat;

        for (int t = 0; t < T; ++t) {
            int5 packed_coords = {key_head * key_dim, t, 0, 0, 0};
            const float64_pair_t q_f32 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(packed_coords, packed_qkv));
            packed_coords[0] = key_offset + key_head * key_dim;
            const float64_pair_t k_f32 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(packed_coords, packed_qkv));

            float64 q_lo = q_f32.v1, q_hi = q_f32.v2;
            float64 k_lo = k_f32.v1, k_hi = k_f32.v2;

            float64 q_norm = v_f32_mac_b(q_lo, q_lo, q_hi * q_hi);
            q_norm = v_f32_reduce_add(q_norm);
            q_norm = v_f32_shuffle_b(q_norm, broadcast_lane_zero, 0, q_norm);
            q_norm = v_rsqrt_f32(q_norm + 1e-6f) * q_scale;
            q_lo_l[t] = q_lo * q_norm;
            q_hi_l[t] = q_hi * q_norm;

            float64 k_norm = v_f32_mac_b(k_lo, k_lo, k_hi * k_hi);
            k_norm = v_f32_reduce_add(k_norm);
            k_norm = v_f32_shuffle_b(k_norm, broadcast_lane_zero, 0, k_norm);
            k_norm = v_rsqrt_f32(k_norm + 1e-6f);
            k_lo_l[t] = k_lo * k_norm;
            k_hi_l[t] = k_hi * k_norm;

            int5 sc = {value_head, t, 0, 0, 0};
            decay_l[t] = s_f32_ld_g((__global__ float*)gen_addr(sc, decay));
            beta_l[t] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sc, beta));
        }

        for (int value_block = value_start; value_block < value_end; value_block += 32) {
            for (int t = 0; t < T; ++t) {
                int5 vc = {value_offset + value_head * value_dim, t, 0, 0, 0};
                const float64_pair_t values = bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc, packed_qkv));
                const float64 lanes = value_block < 64 ? values.v1 : values.v2;
                const int group = (value_block & 32) >> 4;
                v_lo_l[t] = repeat_value_group(lanes, group);
                v_hi_l[t] = repeat_value_group(lanes, group + 1);
            }
            for (int value_row = value_block; value_row < value_block + 32; ++value_row) {
                int5 state_coords = {0, value_row, value_head, 0, 0};
                float64 state_lo = v_f32_ld_tnsr_b(state_coords, state_in);
                state_coords[0] = 64;
                float64 state_hi = v_f32_ld_tnsr_b(state_coords, state_in);

                for (int t = 0; t < T; ++t) {
                    const float64 v_value = select_value((value_row & 16) ? v_hi_l[t] : v_lo_l[t], value_row);
                    const float64 dec = (float64)decay_l[t];
                    const float64 bet = (float64)beta_l[t];
                    const float64 k_lo = k_lo_l[t];
                    const float64 k_hi = k_hi_l[t];
                    const float64 q_lo = q_lo_l[t];
                    const float64 q_hi = q_hi_l[t];

                    state_lo = state_lo * dec;
                    state_hi = state_hi * dec;

                    float64 proj = v_f32_mac_b(state_hi, k_hi, state_lo * k_lo);
                    proj = v_f32_reduce_add(proj);
                    proj = v_f32_shuffle_b(proj, broadcast_lane_zero, 0, proj);
                    const float64 delta = (v_value - proj) * bet;

                    state_lo = v_f32_mac_b(k_lo, delta, state_lo);
                    state_hi = v_f32_mac_b(k_hi, delta, state_hi);

                    float64 out_val = v_f32_mac_b(state_hi, q_hi, state_lo * q_lo);
                    out_val = v_f32_reduce_add(out_val);

                    int5 oc = {value_row, value_head, t, 0, 0};
                    float64_pair_t of32 = {out_val, out_val};
                    v_bf16_st_tnsr_partial(oc, output, v_convert_f32_to_bf16_all_b(of32), 0, 0);
                }

                state_coords[0] = 0;
                v_f32_st_tnsr(state_coords, state_out, state_lo);
                state_coords[0] = 64;
                v_f32_st_tnsr(state_coords, state_out, state_hi);
            }
        }
    }
}
