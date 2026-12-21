// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Scalar FP32 math the BRISCs compute and the host reproduces bit for bit. The BRISC's FPU rounds like an IEEE
// fused multiply-add but flushes denormals (tt-lab models it as the SFPU's MAD: an add is fma(a, 1, b), a multiply
// fma(a, b, signed zero)); it has no divide or square root. So everything here is built from add, multiply and fma
// (q4_add, q4_mul, q4_fma), which the firmware compiles to fadd.s, fmul.s and fmadd.s and the host evaluates with
// that model (q4_math_host.cpp); reciprocals and square roots are Newton iterations. Both builds compile this with
// -ffp-contract=off, so nothing else is fused.
#pragma once

#include <stdint.h>

#ifdef __riscv
#define Q4_INLINE static inline __attribute__((always_inline))
#else
#define Q4_INLINE static inline
#endif

Q4_INLINE uint32_t q4_bits(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    return u;
}

Q4_INLINE float q4_float(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, 4);
    return x;
}

#ifdef __riscv
Q4_INLINE float q4_add(float a, float b) {
    return a + b;
}
Q4_INLINE float q4_sub(float a, float b) {
    return a - b;
}
Q4_INLINE float q4_mul(float a, float b) {
    return a * b;
}
Q4_INLINE float q4_fma(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}
#else
float q4_add(float a, float b);
float q4_sub(float a, float b);
float q4_mul(float a, float b);
float q4_fma(float a, float b, float c);
// The SFPU's SFPMAD (a * b + c, one rounding, denormals flushed) and SFPMUL (a * b + 0) on FP32 bits, as tt-lab models
// them (tt_backend.cpp sfpu_mad_bh / sfpu_mul_bh).
uint32_t q4_sfpu_mad(uint32_t a, uint32_t b, uint32_t c);
uint32_t q4_sfpu_mul(uint32_t a, uint32_t b);
#endif

Q4_INLINE float q4_neg(float x) {
    return q4_float(q4_bits(x) ^ 0x80000000u);
}

// 1/x for normal x, about 1 ulp: a bit-pattern estimate and three Newton steps.
Q4_INLINE float q4_recip(float x) {
    float y = q4_float(0x7EF311C3u - q4_bits(x));
    for (int i = 0; i < 3; ++i) {
        y = q4_mul(y, q4_fma(q4_neg(x), y, 2.0f));
    }
    return y;
}

// 1/sqrt(x) for normal x > 0, about 1 ulp.
Q4_INLINE float q4_rsqrt(float x) {
    float y = q4_float(0x5F3759DFu - (q4_bits(x) >> 1u));
    const float half_x = q4_mul(-0.5f, x);
    for (int i = 0; i < 3; ++i) {
        y = q4_mul(y, q4_fma(half_x, q4_mul(y, y), 1.5f));
    }
    return y;
}

Q4_INLINE float q4_div(float a, float b) {
    return q4_mul(a, q4_recip(b));
}

// e^x (0 below -87, a large finite value above 88), within a few ulp.
Q4_INLINE float q4_exp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    // x = n ln2 + r, |r| <= ln2 / 2; n is x / ln2 rounded to nearest by the 1.5 * 2^23 trick.
    const float shifter = 12582912.0f;
    const float shifted = q4_fma(x, 1.44269502f, shifter);
    const float n = q4_sub(shifted, shifter);
    const float r = q4_fma(q4_neg(n), 1.42860677e-6f, q4_fma(q4_neg(n), 0.693145752f, x));
    float p = 1.98412698e-4f;
    p = q4_fma(p, r, 1.38888889e-3f);
    p = q4_fma(p, r, 8.33333333e-3f);
    p = q4_fma(p, r, 4.16666667e-2f);
    p = q4_fma(p, r, 1.66666667e-1f);
    p = q4_fma(p, r, 0.5f);
    p = q4_fma(p, r, 1.0f);
    p = q4_fma(p, r, 1.0f);
    // n as an integer from the shifted value's bits (|n| <= 127 keeps it in [2^23, 2^24)), not a float conversion:
    // Blackhole's FCVT ignores the rounding mode (ttsim rejects rm=1).
    const int32_t e = int32_t(q4_bits(shifted) - q4_bits(shifter));
    if (e < -125) {
        return q4_mul(q4_mul(p, q4_float(uint32_t(e + 127 + 64) << 23)), q4_float(uint32_t(127 - 64) << 23));
    }
    return q4_mul(p, q4_float(uint32_t(e + 127) << 23));
}

Q4_INLINE float q4_sigmoid(float x) {
    return q4_recip(q4_add(1.0f, q4_exp(q4_neg(x))));
}

Q4_INLINE float q4_silu(float x) {
    return q4_mul(x, q4_sigmoid(x));
}

// log(1 + y) for 0 <= y <= 1: 2 atanh(s) with s = y / (2 + y) <= 1/3.
Q4_INLINE float q4_log1p_unit(float y) {
    const float s = q4_div(y, q4_add(2.0f, y));
    const float s2 = q4_mul(s, s);
    float p = 1.0f / 15.0f;
    p = q4_fma(p, s2, 1.0f / 13.0f);
    p = q4_fma(p, s2, 1.0f / 11.0f);
    p = q4_fma(p, s2, 1.0f / 9.0f);
    p = q4_fma(p, s2, 1.0f / 7.0f);
    p = q4_fma(p, s2, 1.0f / 5.0f);
    p = q4_fma(p, s2, 1.0f / 3.0f);
    p = q4_fma(p, s2, 1.0f);
    return q4_mul(q4_mul(2.0f, s), p);
}

// softplus(x) = log(1 + e^x), as torch's (x above 20 gives x).
Q4_INLINE float q4_softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float ax = x < 0.0f ? q4_neg(x) : x;
    const float m = x > 0.0f ? x : 0.0f;
    return q4_add(m, q4_log1p_unit(q4_exp(q4_neg(ax))));
}
