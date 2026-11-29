// SPDX-License-Identifier: Apache-2.0
#ifndef G2FN_GDN_VERIFY_VALUES_H
#define G2FN_GDN_VERIFY_VALUES_H

// A TPC member owns 32 value rows. Cache the two 16-lane groups for this tile
// and broadcast a lane from VLM instead of loading a scalar from HBM per row.
static inline float64 repeat_value_group(float64 values, int group) {
    const unsigned mask = 0xffffffff;
    const int writes = MkWrA(3, 3, 3, 3);
    switch (group) {
        case 0: return v_f32_mov_dual_group_all_b(values, mask, 0, 0, 0, 0, writes, values);
        case 1: return v_f32_mov_dual_group_all_b(values, mask, 1, 1, 1, 1, writes, values);
        case 2: return v_f32_mov_dual_group_all_b(values, mask, 2, 2, 2, 2, writes, values);
        default: return v_f32_mov_dual_group_all_b(values, mask, 3, 3, 3, 3, writes, values);
    }
}

static inline float64 select_value(float64 packed, int row) {
    const unsigned char shuffle = 0x80u | (row & 7) | ((row & 8) << 2);
    return v_f32_shuffle_b(packed, (uchar256)shuffle, 0, packed);
}

#endif
