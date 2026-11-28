// SPDX-License-Identifier: Apache-2.0
// g2fn V4: On-device MoE MME fused dequant + SiLU(gate)*up + per-row FP8 quant (BF16 MME input!).
// Inputs (TPC dim 0 fastest):
//   gu_bf16   [2*I, M, per_chunk]  bf16  (I % 128 == 0, I <= 1280)
//   s_gu_t    [2*I, per_chunk]     f32
//   a_scale   [M, per_chunk]       f32
//   tile_rows [tiles]              i32
// Outputs:
//   act_out   [I, M, per_chunk]    f8
//   act_scale [M, per_chunk]       f32
// Param: int first_tile. Index space: 2D [M / 4, per_chunk].

__local__ float64 act_buf[20];

static inline float64 bf16_to_f32_lo64(bfloat128 input) {
    bfloat128 u0 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    bfloat128 u1 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 fg = u0;
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(fg, 0xFFFFFFFF, 1, 2, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u0);
    return v_convert_bf16_to_f32_all_b(u0).v1;
}

static inline float64 bf16_to_f32_hi64(bfloat128 input) {
    bfloat128 shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 2, 0, MkWr(1, 1), (bfloat128)0);
    shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 3, 1, MkWr(1, 1), shifted);
    return bf16_to_f32_lo64(shifted);
}

static inline float64 exp_vec_f32(float64 x) {
    const float64 xc = v_f32_max_b(x, -87.0f);
    const float64 t = xc * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 exp2n = (n + 127) << 23;
    return p * as_float64(exp2n);
}

static inline float64 silu_vec_f32(float64 x) {
    return x / (1.0f + exp_vec_f32(-x));
}

void main(tensor gu_bf16, tensor s_gu_t, tensor a_scale, tensor tile_rows,
          tensor act_out, tensor act_scale, int first_tile) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int I = get_dim_size(act_out, 0);
    const int full = (I / 256) * 256;
    const int tail = I - full;

    for (int l = begin[1]; l < end[1]; ++l) {
        int5 tp = {first_tile + l, 0, 0, 0, 0};
        const int total = s_i32_ld_g((__global__ int*)gen_addr(tp, tile_rows));
        for (int grp = begin[0]; grp < end[0]; ++grp) {
            const int r0 = grp << 2;
            const int stop = r0 + 4 < total ? r0 + 4 : total;
            for (int r = r0; r < stop; ++r) {
                int5 ap = {r, l, 0, 0, 0};
                const float64 asc = (float64)s_f32_ld_g((__global__ float*)gen_addr(ap, a_scale));
                float64 peak = 0.0f;
                for (int c = 0; c < I; c += 128) {
                    int5 gp = {c, r, l, 0, 0}, up = {I + c, r, l, 0, 0};
                    const bfloat128 gb = v_bf16_ld_tnsr_b(gp, gu_bf16);
                    const bfloat128 ub = v_bf16_ld_tnsr_b(up, gu_bf16);
                    int5 sg0 = {c, l, 0, 0, 0}, sg1 = {c + 64, l, 0, 0, 0};
                    int5 su0 = {I + c, l, 0, 0, 0}, su1 = {I + c + 64, l, 0, 0, 0};
                    const float64 gv0 = bf16_to_f32_lo64(gb) * (v_f32_ld_tnsr_b(sg0, s_gu_t) * asc);
                    const float64 gv1 = bf16_to_f32_hi64(gb) * (v_f32_ld_tnsr_b(sg1, s_gu_t) * asc);
                    const float64 uv0 = bf16_to_f32_lo64(ub) * (v_f32_ld_tnsr_b(su0, s_gu_t) * asc);
                    const float64 uv1 = bf16_to_f32_hi64(ub) * (v_f32_ld_tnsr_b(su1, s_gu_t) * asc);
                    const float64 v0 = silu_vec_f32(gv0) * uv0;
                    const float64 v1 = silu_vec_f32(gv1) * uv1;
                    act_buf[(c >> 6) + 0] = v0;
                    act_buf[(c >> 6) + 1] = v1;
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v0, 0.0f, -v0, v0));
                    peak = v_f32_max_b(peak, v_f32_sel_less_f32_b(v1, 0.0f, -v1, v1));
                }
                const float64 scale_v = v_f32_reduce_max(peak) * (1.0f / 240.0f) + 1.0e-30f;
                const float64 inv_v = 1.0f / scale_v;
                v_f32_st_tnsr_partial(ap, act_scale, scale_v, 0, 0);
                for (int c = 0; c < full; c += 256) {
                    float256 fv;
                    fv.v1 = act_buf[(c >> 6) + 0] * inv_v;
                    fv.v2 = act_buf[(c >> 6) + 1] * inv_v;
                    fv.v3 = act_buf[(c >> 6) + 2] * inv_v;
                    fv.v4 = act_buf[(c >> 6) + 3] * inv_v;
                    int5 op = {c, r, l, 0, 0};
                    v_f8_st_tnsr(op, act_out, v_convert_f32_to_f8_all_b(fv, SW_LINEAR));
                }
                if (tail) {
                    float256 fv;
                    fv.v1 = act_buf[(full >> 6) + 0] * inv_v;
                    fv.v2 = act_buf[(full >> 6) + 1] * inv_v;
                    fv.v3 = (float64)0.0f;
                    fv.v4 = (float64)0.0f;
                    int5 op = {full, r, l, 0, 0};
                    v_f8_st_tnsr_partial(op, act_out, v_convert_f32_to_f8_all_b(fv, SW_LINEAR),
                                         (unsigned char)(tail - 1), 0);
                }
            }
        }
    }
}
