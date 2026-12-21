// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

// Accumulate into caller-initialized chains in internal Dst encoding. BF16 k_tiles is a multiple of four.
void tt_matvec_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t chains[2][16]);
void tt_matvec_bf16_k(const uint8_t *tiles, size_t k_tiles, const uint32_t *b_value_rows, uint32_t phases,
                      uint32_t chains[2][16]);

void tt_matvec_bfp8(const uint8_t *strip, const uint32_t *b_value_rows, uint32_t chains[2][16]);
// A BFP8 strip k_tiles wide, in 1..4 fidelity phases (k_tiles a multiple of four).
void tt_matvec_bfp8_k(const uint8_t *strip, size_t k_tiles, const uint32_t *b_value_rows, uint32_t phases,
                      uint32_t chains[2][16]);
// A BFP4 strip k_tiles wide, in 1..4 fidelity phases (k_tiles a multiple of four).
void tt_matvec_bfp4_k(const uint8_t *strip, size_t k_tiles, const uint32_t *b_value_rows, uint32_t phases,
                      uint32_t chains[2][16]);

// One 16 x 16 tile's MVMUL into a 16-lane chain (internal Dst encoding) in fidelity phase `phase` (0, 1): `tile` as a
// strip holds it (srca_format 5: BF16 [K][N]; 6: BFP8, 16 exponents then [N][K] magnitudes), `b` the 16 SrcB values
// (BF16 << 3) of one row.
void tt_mvmul_tile(const uint8_t *tile, uint32_t srca_format, const uint32_t *b, uint32_t phase, uint32_t chain[16]);

// One MVMUL output row of 16 lanes in fidelity phase `phase`: dst[lane] (FP32 bits) plus the sum over k < 16 of
// a[k][lane] * b[k], with SrcA and SrcB as 19-bit Src data, accumulated in an FP32 Dst.
void tt_mvmul_row_phase(const uint32_t a[16][16], const uint32_t b[16], uint32_t phase, uint32_t dst[16]);

inline uint16_t dst_decode_bf16_proxy(uint16_t x) {
    const uint16_t e = x & 255;
    const uint16_t m = (x >> 8) & 127;
    return uint16_t((x & 0x8000) | (e << 7) | m);
}

inline uint16_t dst_encode_bf16_proxy(uint16_t x) {
    const uint16_t e = (x >> 7) & 255;
    const uint16_t m = x & 127;
    return uint16_t((x & 0x8000) | (m << 8) | e);
}

inline uint32_t dst_decode_fp32_proxy(uint32_t x) {
    return (uint32_t(dst_decode_bf16_proxy(uint16_t(x >> 16))) << 16) | (x & 0xFFFF);
}

inline uint32_t dst_encode_fp32_proxy(uint32_t x) {
    return (uint32_t(dst_encode_bf16_proxy(uint16_t(x >> 16))) << 16) | (x & 0xFFFF);
}
