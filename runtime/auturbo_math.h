// SPDX-License-Identifier: Apache-2.0
// Shared bit-exact scalar FP32 math & BF16 packing compiled identically by
// Blackhole RISC-V BRISC firmware and x86-64 host device proxy (-ffp-contract=off).
#pragma once

#include <stdint.h>
#include "third_party/q4_math.h"

static inline uint16_t at_pack_bf16(float x) {
    uint32_t u = q4_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u; // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static inline float at_bf16_to_f32(uint16_t b) {
    return q4_float(uint32_t(b) << 16);
}

// Fast polynomial GELU-tanh (max err ~4e-5 vs fp64, bit-exact across BRISC & host).
static inline float at_gelu_tanh(float x) {
    const float ax = (q4_bits(x) & 0x80000000u) ? q4_neg(x) : x;
    if (ax >= 4.25f) {
        return x > 0.0f ? x : 0.0f;
    }
    float q = q4_fma(ax, -1.432145018e-05f, 3.306026920e-04f);
    q = q4_fma(q, ax, -3.156597493e-03f);
    q = q4_fma(q, ax, 1.561119035e-02f);
    q = q4_fma(q, ax, -3.921917826e-02f);
    q = q4_fma(q, ax, 3.103299625e-02f);
    q = q4_fma(q, ax, 4.830191657e-02f);
    q = q4_fma(q, ax, 5.249063484e-03f);
    q = q4_fma(q, ax, -3.992681503e-01f);
    q = q4_fma(q, ax, 4.999349117e-01f);
    const float relu = x > 0.0f ? x : 0.0f;
    return q4_sub(relu, q4_mul(ax, q));
}

static inline float at_relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

static inline float at_apply_activation(float x, uint32_t act_kind) {
    if (act_kind == 1u) {
        return at_gelu_tanh(x);
    }
    if (act_kind == 2u) {
        return q4_silu(x);
    }
    if (act_kind == 3u) {
        return at_relu(x);
    }
    return x;
}

// Affine-folded LayerNorm fused with BF16 packing.
// Copies input once into 1-cycle RISC-V local stack SRAM (for k <= 512) to avoid
// repeated uncached L1 reads on Blackhole BRISC (CSR 0x7c0 bit 3 disables L1 dcache).
static inline void at_layernorm_pack_bf16(const float *in, uint16_t *out_bf16, uint32_t k, float eps) {
    if (k <= 512u) {
        float local[512];
        float sum = 0.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            const float v = in[i];
            local[i] = v;
            sum = q4_add(sum, v);
        }
        const float inv_k = q4_recip(float(k));
        const float mean = q4_mul(sum, inv_k);
        float var_sum = 0.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            const float d = q4_sub(local[i], mean);
            local[i] = d;
            var_sum = q4_fma(d, d, var_sum);
        }
        const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_k), eps));
        for (uint32_t i = 0u; i < k; ++i) {
            out_bf16[i] = at_pack_bf16(q4_mul(local[i], rstd));
        }
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        sum = q4_add(sum, in[i]);
    }
    const float inv_k = q4_recip(float(k));
    const float mean = q4_mul(sum, inv_k);
    float var_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        const float d = q4_sub(in[i], mean);
        var_sum = q4_fma(d, d, var_sum);
    }
    const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        out_bf16[i] = at_pack_bf16(q4_mul(q4_sub(in[i], mean), rstd));
    }
}

// Affine-folded RMSNorm fused with BF16 packing using 1-cycle local SRAM for k <= 512.
static inline void at_rmsnorm_pack_bf16(const float *in, uint16_t *out_bf16, uint32_t k, float eps) {
    if (k <= 512u) {
        float local[512];
        float sq_sum = 0.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            const float v = in[i];
            local[i] = v;
            sq_sum = q4_fma(v, v, sq_sum);
        }
        const float inv_k = q4_recip(float(k));
        const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
        for (uint32_t i = 0u; i < k; ++i) {
            out_bf16[i] = at_pack_bf16(q4_mul(local[i], rstd));
        }
        return;
    }
    float sq_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        sq_sum = q4_fma(in[i], in[i], sq_sum);
    }
    const float inv_k = q4_recip(float(k));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        out_bf16[i] = at_pack_bf16(q4_mul(in[i], rstd));
    }
}

// Affine-folded LayerNorm: y_i = (x_i - mean) * rsqrt(var + eps). Zero fdiv/fsqrt.
static inline void at_layernorm_folded(const float *in, float *out, uint32_t k, float eps) {
    float sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        sum = q4_add(sum, in[i]);
    }
    const float inv_k = q4_recip(float(k));
    const float mean = q4_mul(sum, inv_k);
    float var_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        const float d = q4_sub(in[i], mean);
        var_sum = q4_fma(d, d, var_sum);
    }
    const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        out[i] = q4_mul(q4_sub(in[i], mean), rstd);
    }
}

// Affine-folded RMSNorm: y_i = x_i * rsqrt(mean(x^2) + eps). Zero fdiv/fsqrt.
static inline void at_rmsnorm_folded(const float *in, float *out, uint32_t k, float eps) {
    float sq_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        sq_sum = q4_fma(in[i], in[i], sq_sum);
    }
    const float inv_k = q4_recip(float(k));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        out[i] = q4_mul(in[i], rstd);
    }
}
