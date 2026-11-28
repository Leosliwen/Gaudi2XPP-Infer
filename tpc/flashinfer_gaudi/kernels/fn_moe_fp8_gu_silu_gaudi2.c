// SPDX-License-Identifier: Apache-2.0
// g2fn V8.3: Zero-transpose 24-TPC Top-K FP8 Gate+Up GEMV + SiLU*Up for Gaudi2.
// Accepts LINEAR x [H] bf16 directly (deinterleaves in VLM once!) -> eliminates 48 x_perm transposes/tok!
// 32 rows per member (200 members for K=10, I=640). Index space: 1D [K * (I / 32)].

__local__ bfloat128 xl[32];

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
    const int64 bits = (n + 127) << 23;
    const float64 r = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, -87.0f, 0.0f, r);
}

static inline float64 silu_vec_f32(float64 x) {
    const float64 ax = v_f32_sel_less_f32_b(x, 0.0f, -x, x);
    const float64 ea = exp_vec_f32(-ax);
    const float64 d = 1.0f + ea;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    const float64 sig = v_f32_sel_less_f32_b(x, 0.0f, ea * r, r);
    return x * sig;
}

static inline bfloat128 f32_to_bf16_lo64(float64 v) {
    float128 pair;
    pair.v1 = v;
    pair.v2 = (float64)0.0f;
    return v_convert_f32_to_bf16_all_b(pair, SW_LINEAR);
}

static inline float64 gemv32_row_block(int W, int e, int eid, int base_r, int H, tensor s_gu) {
    const uint64 lane = (uint64)V_LANE_ID_32;
    float64 res = 0.0f;
    for (int r = 0; r < 32; r += 4) {
        const int rr = base_r + r;
        float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
        int5 p0 = {0, rr + 0, e, 0, 0};
        int5 p1 = {0, rr + 1, e, 0, 0};
        int5 p2 = {0, rr + 2, e, 0, 0};
        int5 p3 = {0, rr + 3, e, 0, 0};
        minifloat256 raw0 = v_f8_ld_tnsr_b(p0, W);
        minifloat256 raw1 = v_f8_ld_tnsr_b(p1, W);
        minifloat256 raw2 = v_f8_ld_tnsr_b(p2, W);
        minifloat256 raw3 = v_f8_ld_tnsr_b(p3, W);
        for (int c = 0; c < H - 256; c += 256) {
            const bfloat128 x0 = xl[c >> 7];
            const bfloat128 x1 = xl[(c >> 7) + 1];
            const bfloat256 q0 = v_convert_f8_to_bf16_all_b(raw0, 0);
            const bfloat256 q1 = v_convert_f8_to_bf16_all_b(raw1, 0);
            const bfloat256 q2 = v_convert_f8_to_bf16_all_b(raw2, 0);
            const bfloat256 q3 = v_convert_f8_to_bf16_all_b(raw3, 0);
            p0[0] = c + 256; p1[0] = c + 256; p2[0] = c + 256; p3[0] = c + 256;
            raw0 = v_f8_ld_tnsr_b(p0, W);
            raw1 = v_f8_ld_tnsr_b(p1, W);
            raw2 = v_f8_ld_tnsr_b(p2, W);
            raw3 = v_f8_ld_tnsr_b(p3, W);
            a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0);
            a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
            a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2);
            a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
            a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0);
            a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
            a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2);
            a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
        }
        {
            const int c = H - 256;
            const bfloat128 x0 = xl[c >> 7];
            const bfloat128 x1 = xl[(c >> 7) + 1];
            const bfloat256 q0 = v_convert_f8_to_bf16_all_b(raw0, 0);
            const bfloat256 q1 = v_convert_f8_to_bf16_all_b(raw1, 0);
            const bfloat256 q2 = v_convert_f8_to_bf16_all_b(raw2, 0);
            const bfloat256 q3 = v_convert_f8_to_bf16_all_b(raw3, 0);
            a0 = v_bf16_mac_acc32_b(q0.v1, x0, a0);
            a1 = v_bf16_mac_acc32_b(q1.v1, x0, a1);
            a2 = v_bf16_mac_acc32_b(q2.v1, x0, a2);
            a3 = v_bf16_mac_acc32_b(q3.v1, x0, a3);
            a0 = v_bf16_mac_acc32_b(q0.v2, x1, a0);
            a1 = v_bf16_mac_acc32_b(q1.v2, x1, a1);
            a2 = v_bf16_mac_acc32_b(q2.v2, x1, a2);
            a3 = v_bf16_mac_acc32_b(q3.v2, x1, a3);
        }
        res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 0), v_f32_reduce_add(a0.v1 + a0.v2), res);
        res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 1), v_f32_reduce_add(a1.v1 + a1.v2), res);
        res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 2), v_f32_reduce_add(a2.v1 + a2.v2), res);
        res = v_f32_sel_eq_u32_b(lane, (unsigned)(r + 3), v_f32_reduce_add(a3.v1 + a3.v2), res);
    }
    int5 sp = {base_r, eid, 0, 0, 0};
    return res * v_f32_ld_tnsr_b(sp, s_gu);
}

void main(tensor x, tensor topk_idx, tensor w0, tensor w1, tensor s_gu, tensor act) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int I = get_dim_size(act, 0);
    const int E0 = get_dim_size(w0, 2);
    const int blocks = I >> 5;  // I / 32

    // Load LINEAR x [H] and deinterleave into [even128, odd128] per 256 cols ONCE!
    for (int c = 0; c < H; c += 256) {
        int5 p0 = {c, 0, 0, 0, 0}, p1 = {c + 128, 0, 0, 0, 0};
        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, x));
        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, x));
        float128 pe = {f0.v1, f1.v1};
        float128 po = {f0.v2, f1.v2};
        xl[c >> 7] = v_convert_f32_to_bf16_all_b(pe, SW_LINEAR);
        xl[(c >> 7) + 1] = v_convert_f32_to_bf16_all_b(po, SW_LINEAR);
    }

    for (int member = begin[0]; member < end[0]; ++member) {
        const int k = member / blocks;
        const int blk = member - k * blocks;
        const int r0 = blk << 5;
        int5 ip = {k, 0, 0, 0, 0};
        const int eid = s_i32_ld_g((__global__ int*)gen_addr(ip, topk_idx));
        const int W = (eid < E0) ? 2 : 3;
        const int e = (eid < E0) ? eid : (eid - E0);

        const float64 g_v = gemv32_row_block(W, e, eid, r0, H, s_gu);
        const float64 u_v = gemv32_row_block(W, e, eid, I + r0, H, s_gu);
        const bfloat128 out32 = f32_to_bf16_lo64(silu_vec_f32(g_v) * u_v);
        int5 op = {r0, k, 0, 0, 0};
        v_bf16_st_tnsr_partial(op, act, out32, 31, 0);
    }
    (void)w1;
}
