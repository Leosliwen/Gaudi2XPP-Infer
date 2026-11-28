#pragma once

static inline float64 fn_bf16_to_f32_lo64(bfloat128 input) {
    bfloat128 u0 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    bfloat128 u1 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 fg = u0;
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(fg, 0xFFFFFFFF, 1, 2, MkWr(1, 1), u0);
    u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u0);
    return v_convert_bf16_to_f32_all_b(u0).v1;
}

static inline float64 fn_bf16_to_f32_hi64(bfloat128 input) {
    bfloat128 shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 2, 0, MkWr(1, 1), (bfloat128)0);
    shifted = v_bf16_mov_dual_group_b(input, 0xFFFFFFFF, 3, 1, MkWr(1, 1), shifted);
    return fn_bf16_to_f32_lo64(shifted);
}

static inline float64 fn_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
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

static inline float64 fn_sigmoid_f32(float64 x) {
    return 1.0f / (1.0f + fn_exp_f32(-x));
}

static inline float64 fn_silu_f32(float64 x) {
    return x * fn_sigmoid_f32(x);
}

static inline float64 fn_rsqrt_f32(float64 x) {
    const int64 mi = (int64)0x5f3759df - (as_int64(x) >> 1);
    float64 y = as_float64(mi);
    const float64 h = 0.5f * x;
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    return y;
}
