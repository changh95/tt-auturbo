// SPDX-License-Identifier: Apache-2.0
// Header-only deterministic OpenMP bit-exact host proxy acceleration for tt-auturbo.
//
// Works identically whether compiled with `-fopenmp` (`_OPENMP` defined) or without.
//
// BIT-EXACTNESS INVARIANT:
//   Parallelism is restricted strictly to independent output rows, output strips,
//   output pixels, or attention heads (`#pragma omp parallel for schedule(static)`).
//   Reduction axes (K, pooling windows, norm channels, attention seq_kv) are always
//   accumulated sequentially in deterministic hardware order using exact q4_math /
//   Blackhole FPU (tt_mvmul_row_phase) / PACR BF16 (at_bh_pack_bf16) primitives
//   compiled with `-ffp-contract=off`, guaranteeing 0 bit diffs vs single-threaded
//   execution and vs Blackhole silicon.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "auturbo_fw_abi.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wint-to-pointer-cast"
#endif
#include "auturbo_math.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "third_party/tt_matvec.h"

enum AtPoolMode : uint32_t {
    AT_POOL_MAX = 0u,
    AT_POOL_AVG = 1u,
    AT_POOL_AVG_INCLUDE_PAD = 2u,
};

enum AtResizeMode : uint32_t {
    AT_RESIZE_NEAREST = 0u,
    AT_RESIZE_BILINEAR = 1u,
};

enum AtGridPaddingMode : uint32_t {
    AT_GRID_PAD_ZEROS = 0u,
    AT_GRID_PAD_BORDER = 1u,
};

static inline uint32_t at_omp_max_threads() {
#ifdef _OPENMP
    const int n = omp_get_max_threads();
    return (n > 0) ? static_cast<uint32_t>(n) : 1u;
#else
    return 1u;
#endif
}

template <typename Fn>
static inline void at_omp_parallel_for(size_t count, Fn &&fn) {
#ifdef _OPENMP
    if (count < 4u || omp_in_parallel()) {
        for (size_t i = 0u; i < count; ++i) {
            fn(i);
        }
        return;
    }
    const ptrdiff_t n = static_cast<ptrdiff_t>(count);
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < n; ++i) {
        fn(static_cast<size_t>(i));
    }
#else
    for (size_t i = 0u; i < count; ++i) {
        fn(i);
    }
#endif
}

static inline int32_t at_proxy_floor_i32(float x) {
    const int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? (i - 1) : i;
}

static inline float at_proxy_clamp_f32(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline size_t at_proxy_strip_bytes(size_t k_tiles, uint32_t weight_format) {
    if (weight_format == AT_FMT_BF16) {
        return k_tiles * 512u;
    }
    if (weight_format == AT_FMT_BFP8) {
        return k_tiles * 272u;
    }
    return k_tiles * 144u;
}

// Unpack one 16x16 SrcA face from a packed Blackhole BF16/BFP8/BFP4 weight strip,
// honoring 256-k_tile substrip chunking for K > 4096.
static inline void at_proxy_unpack_strip_face_srca(const uint8_t *strip, size_t kt, size_t k,
                                                   uint32_t fmt, uint32_t a[16][16]) {
    if (fmt == AT_FMT_BF16) {
        const auto *tile = reinterpret_cast<const uint16_t *>(strip + k * 512u);
        for (size_t kk = 0u; kk < 16u; ++kk) {
            for (size_t r = 0u; r < 16u; ++r) {
                a[kk][r] = static_cast<uint32_t>(tile[kk * 16u + r]) << 3;
            }
        }
        return;
    }
    const size_t kb = k & ~static_cast<size_t>(255u);
    const size_t kl = k - kb;
    const size_t kc = (kt - kb < 256u) ? (kt - kb) : 256u;
    const size_t blk_off = kb * ((fmt == AT_FMT_BFP8) ? 272u : 144u);
    const uint8_t *blk = strip + blk_off;
    const uint8_t *exps = blk + kl * 16u;
    if (fmt == AT_FMT_BFP8) {
        const uint8_t *dat = blk + kc * 16u + kl * 256u;
        for (size_t r = 0u; r < 16u; ++r) {
            const uint32_t se = exps[r];
            for (size_t kk = 0u; kk < 16u; ++kk) {
                const uint32_t p = dat[r * 16u + kk];
                const uint32_t sign = p >> 7;
                const uint32_t mag = (p << 1) & 255u;
                uint32_t bf16 = 0u;
                if (mag != 0u) {
                    const uint32_t lz = static_cast<uint32_t>(std::countl_zero(mag) - 24);
                    const uint32_t e = (se - lz) & 255u;
                    bf16 = (sign << 15) | (e << 7) | ((mag << lz) & 0x7Eu);
                } else {
                    bf16 = sign ? 0xFF80u : 0u;
                }
                a[kk][r] = bf16 << 3;
            }
        }
        return;
    }
    const uint8_t *dat = blk + kc * 16u + kl * 128u;
    for (size_t r = 0u; r < 16u; ++r) {
        const uint32_t se = exps[r];
        for (size_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t byte = dat[r * 8u + (kk >> 1)];
            const uint32_t nib = (kk & 1u) ? (byte >> 4) : (byte & 0xFu);
            const uint32_t sign = nib >> 3;
            const uint32_t mag = (nib & 7u) << 5;
            uint32_t bf16 = 0u;
            if (mag != 0u) {
                const uint32_t lz = static_cast<uint32_t>(std::countl_zero(mag) - 24);
                const uint32_t e = (se - lz) & 255u;
                bf16 = (sign << 15) | (e << 7) | ((mag << lz) & 0x7Eu);
            } else {
                bf16 = sign ? 0xFF80u : 0u;
            }
            a[kk][r] = bf16 << 3;
        }
    }
}

// Deterministic OpenMP MaxPool2d / AvgPool2d in HWC layout.
static inline void at_proxy_pool2d_f32(const float *in, float *out,
                                       uint32_t h_in, uint32_t w_in, uint32_t c,
                                       uint32_t h_out, uint32_t w_out,
                                       uint32_t kh, uint32_t kw,
                                       uint32_t sh, uint32_t sw,
                                       uint32_t ph, uint32_t pw,
                                       uint32_t mode = AT_POOL_MAX) {
    const size_t total_px = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);
    if (total_px == 0u || c == 0u) {
        return;
    }
    at_omp_parallel_for(total_px, [&](size_t px) {
        const uint32_t oy = static_cast<uint32_t>(px / w_out);
        const uint32_t ox = static_cast<uint32_t>(px - static_cast<size_t>(oy) * w_out);
        float *out_px = out + px * c;

        if (mode == AT_POOL_MAX) {
            bool has_valid = false;
            for (uint32_t ky = 0u; ky < kh; ++ky) {
                const int32_t iy = static_cast<int32_t>(oy * sh + ky) - static_cast<int32_t>(ph);
                if (iy < 0 || iy >= static_cast<int32_t>(h_in)) {
                    continue;
                }
                for (uint32_t kx = 0u; kx < kw; ++kx) {
                    const int32_t ix = static_cast<int32_t>(ox * sw + kx) - static_cast<int32_t>(pw);
                    if (ix < 0 || ix >= static_cast<int32_t>(w_in)) {
                        continue;
                    }
                    const float *in_px = in + (static_cast<size_t>(iy) * w_in + static_cast<size_t>(ix)) * c;
                    if (!has_valid) {
                        for (uint32_t ci = 0u; ci < c; ++ci) {
                            out_px[ci] = in_px[ci];
                        }
                        has_valid = true;
                    } else {
                        for (uint32_t ci = 0u; ci < c; ++ci) {
                            const float v = in_px[ci];
                            if (v > out_px[ci]) {
                                out_px[ci] = v;
                            }
                        }
                    }
                }
            }
            if (!has_valid) {
                for (uint32_t ci = 0u; ci < c; ++ci) {
                    out_px[ci] = 0.0f;
                }
            }
            return;
        }

        for (uint32_t ci = 0u; ci < c; ++ci) {
            out_px[ci] = 0.0f;
        }
        uint32_t valid_count = 0u;
        for (uint32_t ky = 0u; ky < kh; ++ky) {
            const int32_t iy = static_cast<int32_t>(oy * sh + ky) - static_cast<int32_t>(ph);
            if (iy < 0 || iy >= static_cast<int32_t>(h_in)) {
                continue;
            }
            for (uint32_t kx = 0u; kx < kw; ++kx) {
                const int32_t ix = static_cast<int32_t>(ox * sw + kx) - static_cast<int32_t>(pw);
                if (ix < 0 || ix >= static_cast<int32_t>(w_in)) {
                    continue;
                }
                const float *in_px = in + (static_cast<size_t>(iy) * w_in + static_cast<size_t>(ix)) * c;
                for (uint32_t ci = 0u; ci < c; ++ci) {
                    out_px[ci] = q4_add(out_px[ci], in_px[ci]);
                }
                ++valid_count;
            }
        }
        const uint32_t denom = (mode == AT_POOL_AVG_INCLUDE_PAD) ? (kh * kw) : valid_count;
        if (denom > 0u) {
            const float inv_d = q4_recip(static_cast<float>(denom));
            for (uint32_t ci = 0u; ci < c; ++ci) {
                out_px[ci] = q4_mul(out_px[ci], inv_d);
            }
        }
    });
}

// Deterministic OpenMP Nearest / Bilinear 2D resize in HWC layout.
static inline void at_proxy_resize_f32(const float *in, float *out,
                                       uint32_t h_in, uint32_t w_in, uint32_t c,
                                       uint32_t h_out, uint32_t w_out,
                                       uint32_t mode = AT_RESIZE_BILINEAR,
                                       bool align_corners = false) {
    const size_t total_px = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);
    if (total_px == 0u || h_in == 0u || w_in == 0u || c == 0u) {
        return;
    }
    const float scale_y = align_corners
                              ? ((h_out > 1u) ? q4_div(static_cast<float>(h_in - 1u), static_cast<float>(h_out - 1u))
                                              : 0.0f)
                              : q4_div(static_cast<float>(h_in), static_cast<float>(h_out));
    const float scale_x = align_corners
                              ? ((w_out > 1u) ? q4_div(static_cast<float>(w_in - 1u), static_cast<float>(w_out - 1u))
                                              : 0.0f)
                              : q4_div(static_cast<float>(w_in), static_cast<float>(w_out));
    const float max_y = static_cast<float>(h_in - 1u);
    const float max_x = static_cast<float>(w_in - 1u);

    at_omp_parallel_for(total_px, [&](size_t px) {
        const uint32_t oy = static_cast<uint32_t>(px / w_out);
        const uint32_t ox = static_cast<uint32_t>(px - static_cast<size_t>(oy) * w_out);
        float *out_px = out + px * c;

        if (mode == AT_RESIZE_NEAREST) {
            uint32_t iy = 0u;
            uint32_t ix = 0u;
            if (align_corners) {
                const float sy = q4_mul(static_cast<float>(oy), scale_y);
                const float sx = q4_mul(static_cast<float>(ox), scale_x);
                const int32_t iy_i = at_proxy_floor_i32(q4_add(sy, 0.5f));
                const int32_t ix_i = at_proxy_floor_i32(q4_add(sx, 0.5f));
                iy = (iy_i < 0) ? 0u : ((static_cast<uint32_t>(iy_i) >= h_in) ? (h_in - 1u) : static_cast<uint32_t>(iy_i));
                ix = (ix_i < 0) ? 0u : ((static_cast<uint32_t>(ix_i) >= w_in) ? (w_in - 1u) : static_cast<uint32_t>(ix_i));
            } else {
                const size_t y_idx = (static_cast<size_t>(oy) * h_in) / h_out;
                const size_t x_idx = (static_cast<size_t>(ox) * w_in) / w_out;
                iy = (y_idx >= h_in) ? (h_in - 1u) : static_cast<uint32_t>(y_idx);
                ix = (x_idx >= w_in) ? (w_in - 1u) : static_cast<uint32_t>(x_idx);
            }
            const float *src_px = in + (static_cast<size_t>(iy) * w_in + static_cast<size_t>(ix)) * c;
            std::memcpy(out_px, src_px, static_cast<size_t>(c) * sizeof(float));
            return;
        }

        const float src_y = align_corners
                                ? q4_mul(static_cast<float>(oy), scale_y)
                                : at_proxy_clamp_f32(q4_sub(q4_mul(q4_add(static_cast<float>(oy), 0.5f), scale_y), 0.5f),
                                                     0.0f, max_y);
        const float src_x = align_corners
                                ? q4_mul(static_cast<float>(ox), scale_x)
                                : at_proxy_clamp_f32(q4_sub(q4_mul(q4_add(static_cast<float>(ox), 0.5f), scale_x), 0.5f),
                                                     0.0f, max_x);

        int32_t y0 = at_proxy_floor_i32(src_y);
        int32_t x0 = at_proxy_floor_i32(src_x);
        if (y0 < 0) y0 = 0;
        if (x0 < 0) x0 = 0;
        if (y0 >= static_cast<int32_t>(h_in)) y0 = static_cast<int32_t>(h_in) - 1;
        if (x0 >= static_cast<int32_t>(w_in)) x0 = static_cast<int32_t>(w_in) - 1;
        const int32_t y1 = (y0 + 1 < static_cast<int32_t>(h_in)) ? (y0 + 1) : (static_cast<int32_t>(h_in) - 1);
        const int32_t x1 = (x0 + 1 < static_cast<int32_t>(w_in)) ? (x0 + 1) : (static_cast<int32_t>(w_in) - 1);

        const float wy = q4_sub(src_y, static_cast<float>(y0));
        const float wx = q4_sub(src_x, static_cast<float>(x0));
        const float wy0 = q4_sub(1.0f, wy);
        const float wx0 = q4_sub(1.0f, wx);

        const float w00 = q4_mul(wy0, wx0);
        const float w01 = q4_mul(wy0, wx);
        const float w10 = q4_mul(wy, wx0);
        const float w11 = q4_mul(wy, wx);

        const float *p00 = in + (static_cast<size_t>(y0) * w_in + static_cast<size_t>(x0)) * c;
        const float *p01 = in + (static_cast<size_t>(y0) * w_in + static_cast<size_t>(x1)) * c;
        const float *p10 = in + (static_cast<size_t>(y1) * w_in + static_cast<size_t>(x0)) * c;
        const float *p11 = in + (static_cast<size_t>(y1) * w_in + static_cast<size_t>(x1)) * c;

        for (uint32_t ci = 0u; ci < c; ++ci) {
            float v = q4_mul(w00, p00[ci]);
            v = q4_fma(w01, p01[ci], v);
            v = q4_fma(w10, p10[ci], v);
            v = q4_fma(w11, p11[ci], v);
            out_px[ci] = v;
        }
    });
}

// Deterministic OpenMP 2D bilinear GridSample in HWC layout.
// `in` is [h_in, w_in, c], `grid` is [h_out, w_out, 2] with (gx, gy) in [-1, 1], `out` is [h_out, w_out, c].
static inline void at_proxy_grid_sample_f32(const float *in, const float *grid, float *out,
                                            uint32_t h_in, uint32_t w_in, uint32_t c,
                                            uint32_t h_out, uint32_t w_out,
                                            uint32_t padding_mode = AT_GRID_PAD_ZEROS,
                                            bool align_corners = false) {
    const size_t total_px = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);
    if (total_px == 0u || h_in == 0u || w_in == 0u || c == 0u) {
        return;
    }
    const float fw = static_cast<float>(w_in);
    const float fh = static_cast<float>(h_in);
    const float fw_m1 = static_cast<float>(w_in - 1u);
    const float fh_m1 = static_cast<float>(h_in - 1u);
    const int32_t hi = static_cast<int32_t>(h_in);
    const int32_t wi = static_cast<int32_t>(w_in);

    at_omp_parallel_for(total_px, [&](size_t px) {
        const float gx = grid[px * 2u + 0u];
        const float gy = grid[px * 2u + 1u];

        float ix = align_corners
                       ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), fw_m1)
                       : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), fw), 0.5f);
        float iy = align_corners
                       ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), fh_m1)
                       : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), fh), 0.5f);

        if (padding_mode == AT_GRID_PAD_BORDER) {
            ix = at_proxy_clamp_f32(ix, 0.0f, fw_m1);
            iy = at_proxy_clamp_f32(iy, 0.0f, fh_m1);
        }

        const int32_t x0_raw = at_proxy_floor_i32(ix);
        const int32_t y0_raw = at_proxy_floor_i32(iy);
        const int32_t x1_raw = x0_raw + 1;
        const int32_t y1_raw = y0_raw + 1;

        const float wx = q4_sub(ix, static_cast<float>(x0_raw));
        const float wy = q4_sub(iy, static_cast<float>(y0_raw));
        const float wx0 = q4_sub(1.0f, wx);
        const float wy0 = q4_sub(1.0f, wy);

        const float w00 = q4_mul(wy0, wx0);
        const float w01 = q4_mul(wy0, wx);
        const float w10 = q4_mul(wy, wx0);
        const float w11 = q4_mul(wy, wx);

        auto resolve_coord = [](int32_t coord, int32_t lim, uint32_t pad_mode, bool &valid) -> int32_t {
            if (pad_mode == AT_GRID_PAD_BORDER) {
                valid = true;
                if (coord < 0) return 0;
                if (coord >= lim) return lim - 1;
                return coord;
            }
            valid = (coord >= 0 && coord < lim);
            return valid ? coord : 0;
        };

        bool vx0 = false, vx1 = false, vy0 = false, vy1 = false;
        const int32_t cx0 = resolve_coord(x0_raw, wi, padding_mode, vx0);
        const int32_t cx1 = resolve_coord(x1_raw, wi, padding_mode, vx1);
        const int32_t cy0 = resolve_coord(y0_raw, hi, padding_mode, vy0);
        const int32_t cy1 = resolve_coord(y1_raw, hi, padding_mode, vy1);

        const bool v00 = vy0 && vx0;
        const bool v01 = vy0 && vx1;
        const bool v10 = vy1 && vx0;
        const bool v11 = vy1 && vx1;

        const float *p00 = v00 ? (in + (static_cast<size_t>(cy0) * w_in + static_cast<size_t>(cx0)) * c) : nullptr;
        const float *p01 = v01 ? (in + (static_cast<size_t>(cy0) * w_in + static_cast<size_t>(cx1)) * c) : nullptr;
        const float *p10 = v10 ? (in + (static_cast<size_t>(cy1) * w_in + static_cast<size_t>(cx0)) * c) : nullptr;
        const float *p11 = v11 ? (in + (static_cast<size_t>(cy1) * w_in + static_cast<size_t>(cx1)) * c) : nullptr;

        float *out_px = out + px * c;
        for (uint32_t ci = 0u; ci < c; ++ci) {
            float v = p00 ? q4_mul(w00, p00[ci]) : 0.0f;
            if (p01) v = q4_fma(w01, p01[ci], v);
            if (p10) v = q4_fma(w10, p10[ci], v);
            if (p11) v = q4_fma(w11, p11[ci], v);
            out_px[ci] = v;
        }
    });
}

// Deterministic OpenMP row/index gather: out[i, :] = table[indices[i], :].
static inline void at_proxy_gather_f32(const float *table, const int32_t *indices, float *out,
                                       uint32_t num_rows, uint32_t row_width, uint32_t num_indices) {
    if (num_indices == 0u || row_width == 0u) {
        return;
    }
    const size_t row_bytes = static_cast<size_t>(row_width) * sizeof(float);
    at_omp_parallel_for(static_cast<size_t>(num_indices), [&](size_t i) {
        int32_t idx = indices[i];
        if (idx < 0) {
            idx += static_cast<int32_t>(num_rows);
        }
        float *dst = out + i * row_width;
        if (idx >= 0 && static_cast<uint32_t>(idx) < num_rows) {
            std::memcpy(dst, table + static_cast<size_t>(idx) * row_width, row_bytes);
        } else {
            std::memset(dst, 0, row_bytes);
        }
    });
}

// Deterministic OpenMP AdaRMSNorm: out[r, i] = RMSNorm(x[r])[i] * (1 + scale[i]) + shift[i].
// Parallelizes strictly across independent rows; K reduction is sequential via q4_fma.
static inline void at_proxy_adarms_norm_f32(const float *x, const float *scale, const float *shift, float *out,
                                            uint32_t m_rows, uint32_t k, float eps,
                                            const float *weight = nullptr, bool per_row_cond = false) {
    if (m_rows == 0u || k == 0u) {
        return;
    }
    const float inv_k = q4_recip(static_cast<float>(k));
    at_omp_parallel_for(static_cast<size_t>(m_rows), [&](size_t r) {
        const float *xr = x + r * k;
        float *orow = out + r * k;
        float sq_sum = 0.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            const float v = xr[i];
            sq_sum = q4_fma(v, v, sq_sum);
        }
        const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
        const float *sc = scale ? (per_row_cond ? (scale + r * k) : scale) : nullptr;
        const float *sh = shift ? (per_row_cond ? (shift + r * k) : shift) : nullptr;
        for (uint32_t i = 0u; i < k; ++i) {
            float normed = q4_mul(xr[i], rstd);
            if (weight) {
                normed = q4_mul(normed, weight[i]);
            }
            const float mult = sc ? q4_add(1.0f, sc[i]) : 1.0f;
            float y = q4_mul(normed, mult);
            if (sh) {
                y = q4_add(y, sh[i]);
            }
            orow[i] = y;
        }
    });
}

// Deterministic strip-parallel BF16/BFP8/BFP4 MVMUL inner engine matching Blackhole FPU
// accumulation order bit-for-bit.
//
// Parallelizes strictly across disjoint (strip, row_block) output partitions; every output
// element accumulates over k = 0..kt-1, ph = 0..fidelity-1 in exact hardware order via
// tt_mvmul_row_phase, hoisting strip SrcA face unpacking across rows within each block.
static inline void at_proxy_strip_mvmul_omp(const uint16_t *x_bf16, const uint8_t *weight_strips, float *out,
                                            uint32_t m_logical, uint32_t n_logical, uint32_t k_padded,
                                            uint32_t weight_format, uint32_t fidelity,
                                            const float *bias = nullptr, const float *residual = nullptr,
                                            uint32_t act_kind = AT_ACT_NONE, bool pack_bh_bf16 = false,
                                            size_t strip_stride_bytes = 0u, uint32_t out_row_stride = 0u,
                                            uint32_t col_offset = 0u, uint32_t n_strips_override = 0u) {
    const uint32_t kt = k_padded >> 4;
    const uint32_t n_strips = n_strips_override ? n_strips_override : ((n_logical + 15u) >> 4);
    if (m_logical == 0u || n_logical == 0u || kt == 0u || n_strips == 0u || fidelity == 0u) {
        return;
    }
    const size_t sb = strip_stride_bytes ? strip_stride_bytes : at_proxy_strip_bytes(kt, weight_format);
    const uint32_t stride_out = out_row_stride ? out_row_stride : n_logical;

    constexpr uint32_t kMaxRowBlk = 64u;
    const uint32_t n_threads = at_omp_max_threads();
    uint32_t row_blk = (m_logical < kMaxRowBlk) ? m_logical : kMaxRowBlk;
    if (n_strips < n_threads * 2u && m_logical >= 4u) {
        const uint32_t target = (m_logical + n_threads - 1u) / n_threads;
        row_blk = (target < 1u) ? 1u : ((target < kMaxRowBlk) ? target : kMaxRowBlk);
    }
    const uint32_t n_rblks = (m_logical + row_blk - 1u) / row_blk;
    const size_t total_tasks = static_cast<size_t>(n_strips) * static_cast<size_t>(n_rblks);

    at_omp_parallel_for(total_tasks, [&](size_t task) {
        const uint32_t s = static_cast<uint32_t>(task / n_rblks);
        const uint32_t rb = static_cast<uint32_t>(task - static_cast<size_t>(s) * n_rblks);
        const uint32_t r0 = rb * row_blk;
        const uint32_t r1 = (r0 + row_blk < m_logical) ? (r0 + row_blk) : m_logical;
        const uint32_t br = r1 - r0;
        const uint8_t *strip = weight_strips + static_cast<size_t>(s) * sb;

        uint32_t dst_blk[kMaxRowBlk][16];
        std::memset(dst_blk, 0, static_cast<size_t>(br) * 16u * sizeof(uint32_t));
        uint32_t a_face[16][16];
        uint32_t b_row[16];

        for (uint32_t k = 0u; k < kt; ++k) {
            at_proxy_unpack_strip_face_srca(strip, kt, k, weight_format, a_face);
            const size_t k_off = static_cast<size_t>(k) * 16u;
            for (uint32_t ri = 0u; ri < br; ++ri) {
                const uint16_t *xr = x_bf16 + static_cast<size_t>(r0 + ri) * k_padded + k_off;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    b_row[i] = static_cast<uint32_t>(xr[i]) << 3;
                }
                for (uint32_t ph = 0u; ph < fidelity; ++ph) {
                    tt_mvmul_row_phase(a_face, b_row, ph, dst_blk[ri]);
                }
            }
        }

        for (uint32_t ri = 0u; ri < br; ++ri) {
            const uint32_t r = r0 + ri;
            float *out_row = out + static_cast<size_t>(r) * stride_out;
            const float *res_row = residual ? (residual + static_cast<size_t>(r) * stride_out) : nullptr;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t c_idx = col_offset + s * 16u + i;
                if (c_idx >= n_logical) {
                    continue;
                }
                float v = q4_float(dst_blk[ri][i]);
                if (bias) {
                    v = q4_add(v, bias[c_idx]);
                }
                if (act_kind != AT_ACT_NONE) {
                    v = at_apply_activation(v, act_kind);
                }
                if (res_row) {
                    v = q4_add(v, res_row[c_idx]);
                }
                if (pack_bh_bf16) {
                    v = at_bf16_to_f32(at_bh_pack_bf16(v));
                }
                out_row[c_idx] = v;
            }
        }
    });
}

// Deterministic row-parallel FP32 -> BF16 input packing (with optional bias-in-K sentinel).
static inline void at_proxy_pack_bf16_rows_omp(const float *in_f32, uint16_t *out_bf16,
                                               uint32_t m_logical, uint32_t k_logical, uint32_t k_padded,
                                               bool bias_in_k = false) {
    at_omp_parallel_for(static_cast<size_t>(m_logical), [&](size_t r) {
        const float *src = in_f32 + r * k_logical;
        uint16_t *dst = out_bf16 + r * k_padded;
        for (uint32_t k = 0u; k < k_logical; ++k) {
            dst[k] = at_pack_bf16(src[k]);
        }
        for (uint32_t k = k_logical; k < k_padded; ++k) {
            dst[k] = 0u;
        }
        if (bias_in_k && k_logical < k_padded) {
            dst[k_logical] = 0x3F80u;
        }
    });
}

// Deterministic head-parallel scalar FlashAttention matching at_flash_attn_head bit-for-bit.
static inline void at_proxy_flash_attn_omp(const float *Q, const float *K, const float *V,
                                           float *out, uint32_t out_row_stride,
                                           uint32_t seq, uint32_t hq, uint32_t hkv, uint32_t dh,
                                           float scale, bool causal) {
    at_omp_parallel_for(static_cast<size_t>(hq), [&](size_t h) {
        at_flash_attn_head(Q, K, V, out, out_row_stride, static_cast<uint32_t>(h) * dh,
                           seq, hq, hkv, dh, static_cast<uint32_t>(h), scale, causal);
    });
}
