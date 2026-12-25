// SPDX-License-Identifier: Apache-2.0
// Shared bit-exact scalar FP32 math, BF16 packing, RoPE, Online-Softmax FlashAttention,
// and Family-4 data movement helpers compiled identically by Blackhole RISC-V BRISC
// firmware and x86-64 host device proxy (-ffp-contract=off).
//
// Performance: On Blackhole BRISC, L1 data cache is disabled (CSR 0x7c0 bit 3) while
// RISC-V private stack SRAM (8 KiB) has 1-cycle latency. Noinline helpers keep peak
// stack frames disjoint (< 5.5 KiB total, verified by check_stack.py <= 7,168 B).
#pragma once

#include <stdint.h>
#include "third_party/q4_math.h"

#ifdef __riscv
#define AT_STACK_HELPER [[maybe_unused, gnu::noinline]] static
#define AT_EXT_STACK_HELPER [[maybe_unused, gnu::noinline, gnu::optimize("Os")]] static
#else
#define AT_STACK_HELPER [[maybe_unused]] static inline
#define AT_EXT_STACK_HELPER [[maybe_unused]] static inline
#endif

static inline uint16_t at_pack_bf16(float x) {
    uint32_t u = q4_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u; // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

// Matches Blackhole hardware PACR BF16 conversion (cfg(70u, 0x00000551u)) bit-for-bit:
// round-half-away-from-zero (+0x8000) with subnormal flush-to-zero and NaN->Inf clamp.
static inline uint16_t at_bh_pack_bf16(float x) {
    uint32_t value = q4_bits(x);
    if ((value & 0x7FFFFFFFu) > 0x7F800000u) {
        value = (value & 0x80000000u) | 0x7F800000u;
    }
    value = (value + 0x8000u) >> 16;
    if ((value & 0x7FFFu) < 0x80u) {
        value = 0u;
    }
    return uint16_t(value);
}

static inline float at_bf16_to_f32(uint16_t b) {
    return q4_float(uint32_t(b) << 16);
}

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
    if (act_kind == 1u) return at_gelu_tanh(x);
    if (act_kind == 2u) return q4_silu(x);
    if (act_kind == 3u) return at_relu(x);
    return x;
}

// Pure IEEE-754 natural logarithm ln(x) via q4_math (zero fdiv/fsqrt/fcvt.w.s.*rtz).
// Clamps x <= 0 or subnormal to -88.0f; reduces mantissa to [sqrt(2)/2, sqrt(2)] so |t| <= 0.1716.
[[maybe_unused]] static inline float at_log_f32(float x) {
    const uint32_t u = q4_bits(x);
    if (!(x > 0.0f) || (u & 0x7F800000u) == 0u) {
        return -88.0f;
    }
    int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    float m = q4_float((u & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356f) {
        m = q4_mul(m, 0.5f);
        e += 1;
    }
    const float t = q4_mul(q4_sub(m, 1.0f), q4_recip(q4_add(m, 1.0f)));
    const float t2 = q4_mul(t, t);
    float p = 0.111111112f;          // 1/9
    p = q4_fma(p, t2, 0.142857149f); // 1/7
    p = q4_fma(p, t2, 0.2f);         // 1/5
    p = q4_fma(p, t2, 0.333333343f); // 1/3
    p = q4_fma(p, t2, 1.0f);
    const float ln_m = q4_mul(q4_mul(2.0f, t), p);
    const float fe = float(e);
    return q4_fma(fe, 0.693145751953125f, q4_fma(fe, 1.428606820309417e-6f, ln_m));
}

// Pure q4_math hyperbolic tangent tanh(x) = 2 * sigmoid(2 * x) - 1 (saturated for |x| >= 10).
[[maybe_unused]] static inline float at_tanh_f32(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    return q4_sub(q4_mul(2.0f, q4_sigmoid(q4_mul(2.0f, x))), 1.0f);
}

// Pure q4_math division a / b = a * rcp(b) (zero fdiv).
[[maybe_unused]] static inline float at_div_f32(float a, float b) {
    return q4_mul(a, q4_recip(b));
}

// Affine-folded LayerNorm fused with coalesced 32-bit BF16 packing in 1-cycle local SRAM.
AT_STACK_HELPER void at_layernorm_pack_bf16(const float *in, uint16_t *out_bf16, uint32_t k, float eps) {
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
        if ((k & 1u) == 0u && ((uintptr_t(out_bf16) & 3u) == 0u)) {
            auto *out32 = reinterpret_cast<uint32_t *>(out_bf16);
            for (uint32_t i = 0u; i < k; i += 2u) {
                const uint32_t b0 = at_pack_bf16(q4_mul(local[i], rstd));
                const uint32_t b1 = at_pack_bf16(q4_mul(local[i + 1u], rstd));
                out32[i >> 1] = b0 | (b1 << 16);
            }
        } else {
            for (uint32_t i = 0u; i < k; ++i) {
                out_bf16[i] = at_pack_bf16(q4_mul(local[i], rstd));
            }
        }
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) sum = q4_add(sum, in[i]);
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

// Affine-folded RMSNorm fused with coalesced 32-bit BF16 packing in 1-cycle local SRAM.
AT_STACK_HELPER void at_rmsnorm_pack_bf16(const float *in, uint16_t *out_bf16, uint32_t k, float eps) {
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
        if ((k & 1u) == 0u && ((uintptr_t(out_bf16) & 3u) == 0u)) {
            auto *out32 = reinterpret_cast<uint32_t *>(out_bf16);
            for (uint32_t i = 0u; i < k; i += 2u) {
                const uint32_t b0 = at_pack_bf16(q4_mul(local[i], rstd));
                const uint32_t b1 = at_pack_bf16(q4_mul(local[i + 1u], rstd));
                out32[i >> 1] = b0 | (b1 << 16);
            }
        } else {
            for (uint32_t i = 0u; i < k; ++i) {
                out_bf16[i] = at_pack_bf16(q4_mul(local[i], rstd));
            }
        }
        return;
    }
    float sq_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) sq_sum = q4_fma(in[i], in[i], sq_sum);
    const float inv_k = q4_recip(float(k));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    if ((k & 1u) == 0u && ((uintptr_t(out_bf16) & 3u) == 0u)) {
        auto *out32 = reinterpret_cast<uint32_t *>(out_bf16);
        for (uint32_t i = 0u; i < k; i += 2u) {
            const uint32_t b0 = at_pack_bf16(q4_mul(in[i], rstd));
            const uint32_t b1 = at_pack_bf16(q4_mul(in[i + 1u], rstd));
            out32[i >> 1] = b0 | (b1 << 16);
        }
    } else {
        for (uint32_t i = 0u; i < k; ++i) {
            out_bf16[i] = at_pack_bf16(q4_mul(in[i], rstd));
        }
    }
}

// Bit-exact chunked RMSNorm matching BRISC's 2D (row, k_chunk) parallel RMSNorm across t_per_row tiles.
static inline void at_rmsnorm_pack_bf16_chunked(const float *in, uint16_t *out_bf16, uint32_t k_logical,
                                                uint32_t k_tiles, uint32_t t_per_row, float eps) {
    float sq_sum = 0.0f;
    for (uint32_t c = 0u; c < t_per_row; ++c) {
        const uint32_t kt0 = (c * k_tiles) / t_per_row;
        const uint32_t kt1 = ((c + 1u) * k_tiles) / t_per_row;
        const uint32_t e0 = kt0 * 16u;
        const uint32_t e1 = (kt1 * 16u < k_logical) ? (kt1 * 16u) : k_logical;
        float part = 0.0f;
        for (uint32_t i = e0; i < e1; ++i) {
            const float v = in[i];
            part = q4_fma(v, v, part);
        }
        sq_sum = q4_add(sq_sum, part);
    }
    const float inv_k = q4_recip(float(k_logical));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k_logical; ++i) {
        out_bf16[i] = at_pack_bf16(q4_mul(in[i], rstd));
    }
}

// Affine-folded LayerNorm using 1-cycle local SRAM (reads uncached L1 once instead of 3x).
AT_STACK_HELPER void at_layernorm_folded(const float *in, float *out, uint32_t k, float eps) {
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
            out[i] = q4_mul(local[i], rstd);
        }
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) sum = q4_add(sum, in[i]);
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

// Affine-folded RMSNorm using 1-cycle local SRAM (reads uncached L1 once instead of 2x).
AT_STACK_HELPER void at_rmsnorm_folded(const float *in, float *out, uint32_t k, float eps) {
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
            out[i] = q4_mul(local[i], rstd);
        }
        return;
    }
    float sq_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) sq_sum = q4_fma(in[i], in[i], sq_sum);
    const float inv_k = q4_recip(float(k));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        out[i] = q4_mul(in[i], rstd);
    }
}

// Split-half RoPE for one (head `h`, position `r`) slice.
static inline void at_rope_one(const float *in, float *out_row, const float *cos_sin,
                               uint32_t n_heads, uint32_t head_dim, uint32_t h, uint32_t r) {
    const uint32_t half = head_dim >> 1;
    const float *x = in + r * (n_heads * head_dim) + h * head_dim;
    const float *c = cos_sin + r * head_dim;
    const float *s = c + half;
    for (uint32_t j = 0u; j < half; ++j) {
        const float x1 = x[j];
        const float x2 = x[j + half];
        const float cj = c[j];
        const float sj = s[j];
        out_row[j] = q4_sub(q4_mul(x1, cj), q4_mul(x2, sj));
        out_row[j + half] = q4_add(q4_mul(x2, cj), q4_mul(x1, sj));
    }
}

// Split-half RoPE for one head `h` across all positions [0..seq-1].
static inline void at_rope_head(const float *in, float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                const float *cos_sin, uint32_t seq, uint32_t n_heads, uint32_t head_dim, uint32_t h) {
    for (uint32_t r = 0u; r < seq; ++r) {
        at_rope_one(in, out + r * out_row_stride + out_head_offset, cos_sin, n_heads, head_dim, h, r);
    }
}

// 2-Pass Local-SRAM FlashAttention for query rows [qi_start..qi_end) of head `hq_idx`.
// Stages K_head, V_head, Q_row, scores, and acc in 1-cycle local RISC-V SRAM when
// seq * dh <= 512 && seq <= 64 && dh <= 64: eliminates repeated uncached L1 reads of V,
// halves q4_exp calls, and preserves exact 0-bit-diff parity with the host proxy.
AT_STACK_HELPER void at_flash_attn_rows(const float *Q, const float *K, const float *V,
                                        float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                        uint32_t seq, uint32_t hq, uint32_t hkv, uint32_t dh,
                                        uint32_t hq_idx, uint32_t qi_start, uint32_t qi_end,
                                        float scale, bool causal) {
    const uint32_t q_stride = hq * dh;
    const uint32_t kv_stride = hkv * dh;
    const uint32_t rep = hq / hkv;
    const uint32_t kvh = hq_idx / rep;

    if (seq * dh <= 512u && dh <= 64u && seq <= 64u) {
        float k_loc[512];
        float v_loc[512];
        float q_loc[64];
        float scores[64];
        float acc[64];
        const uint32_t k_max = causal ? ((qi_end < seq) ? qi_end : seq) : seq;
        const bool dh4 = ((dh & 3u) == 0u);
        for (uint32_t ki = 0u; ki < k_max; ++ki) {
            const float *kr = K + ki * kv_stride + kvh * dh;
            const float *vr = V + ki * kv_stride + kvh * dh;
            float *kd = k_loc + ki * dh;
            float *vd = v_loc + ki * dh;
            if (dh4) {
                for (uint32_t d = 0u; d < dh; d += 4u) {
                    const float k0 = kr[d + 0u], k1 = kr[d + 1u], k2 = kr[d + 2u], k3 = kr[d + 3u];
                    kd[d + 0u] = k0; kd[d + 1u] = k1; kd[d + 2u] = k2; kd[d + 3u] = k3;
                    const float v0 = vr[d + 0u], v1 = vr[d + 1u], v2 = vr[d + 2u], v3 = vr[d + 3u];
                    vd[d + 0u] = v0; vd[d + 1u] = v1; vd[d + 2u] = v2; vd[d + 3u] = v3;
                }
            } else {
                for (uint32_t d = 0u; d < dh; ++d) {
                    kd[d] = kr[d];
                    vd[d] = vr[d];
                }
            }
        }
        for (uint32_t qi = qi_start; qi < qi_end; ++qi) {
            const float *qr = Q + qi * q_stride + hq_idx * dh;
            for (uint32_t d = 0u; d < dh; ++d) {
                q_loc[d] = qr[d];
                acc[d] = 0.0f;
            }
            const uint32_t k_end = causal ? ((qi + 1u < seq) ? (qi + 1u) : seq) : seq;
            float m = -1.0e30f;
            for (uint32_t ki = 0u; ki < k_end; ++ki) {
                const float *k_row = k_loc + ki * dh;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < dh; ++d) {
                    dot = q4_fma(q_loc[d], k_row[d], dot);
                }
                const float sc = q4_mul(dot, scale);
                scores[ki] = sc;
                if (sc > m) m = sc;
            }
            float l = 0.0f;
            for (uint32_t ki = 0u; ki < k_end; ++ki) {
                const float p = q4_exp(q4_sub(scores[ki], m));
                l = q4_add(l, p);
                const float *v_row = v_loc + ki * dh;
                for (uint32_t d = 0u; d < dh; ++d) {
                    acc[d] = q4_fma(p, v_row[d], acc[d]);
                }
            }
            const float inv_l = q4_recip(l);
            float *o_row = out + (qi - qi_start) * out_row_stride + out_head_offset;
            for (uint32_t d = 0u; d < dh; ++d) {
                o_row[d] = q4_mul(acc[d], inv_l);
            }
        }
        return;
    }

    float acc[256];
    for (uint32_t qi = qi_start; qi < qi_end; ++qi) {
        const float *q_row = Q + qi * q_stride + hq_idx * dh;
        const uint32_t k_end = causal ? ((qi + 1u < seq) ? (qi + 1u) : seq) : seq;
        float m = -1.0e30f;
        float l = 0.0f;
        for (uint32_t d = 0u; d < dh; ++d) acc[d] = 0.0f;
        for (uint32_t ki = 0u; ki < k_end; ++ki) {
            const float *k_row = K + ki * kv_stride + kvh * dh;
            const float *v_row = V + ki * kv_stride + kvh * dh;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < dh; ++d) dot = q4_fma(q_row[d], k_row[d], dot);
            const float score = q4_mul(dot, scale);
            const float m_new = (score > m) ? score : m;
            const float alpha = (ki == 0u) ? 0.0f : q4_exp(q4_sub(m, m_new));
            const float p = q4_exp(q4_sub(score, m_new));
            l = q4_fma(l, alpha, p);
            for (uint32_t d = 0u; d < dh; ++d) acc[d] = q4_fma(acc[d], alpha, q4_mul(p, v_row[d]));
            m = m_new;
        }
        const float inv_l = q4_recip(l);
        float *o_row = out + (qi - qi_start) * out_row_stride + out_head_offset;
        for (uint32_t d = 0u; d < dh; ++d) o_row[d] = q4_mul(acc[d], inv_l);
    }
}

static inline void at_flash_attn_head(const float *Q, const float *K, const float *V,
                                      float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                      uint32_t seq_q, uint32_t hq, uint32_t hkv, uint32_t dh,
                                      uint32_t hq_idx, float scale, bool causal, uint32_t seq_kv = 0u) {
    const uint32_t skv = (seq_kv > 0u) ? seq_kv : seq_q;
    at_flash_attn_rows(Q, K, V, out, out_row_stride, out_head_offset, skv, hq, hkv, dh, hq_idx, 0u, seq_q, scale, causal);
}

// Model-agnostic optimal tiles-per-head factorizer for FPU FlashAttention over (active, hq, seq_q, d_pad):
// Minimizes 8-row-aligned FPU work `align8(ceil(seq_q / tph))` while eliminating redundant active tiles
// and Tile-0 NoC gather packets, and preserving 1-cycle local-SRAM `o_acc` residency (bq * d_pad <= 512).
[[maybe_unused]] static inline uint32_t at_flash_attn_opt_tph(uint32_t active, uint32_t hq, uint32_t seq_q,
                                                              uint32_t d_pad) {
    if (hq == 0u || active < hq) return 1u;
    const uint32_t max_tph = active / hq;
    if (max_tph <= 1u || seq_q < 8u) return max_tph;
    const uint32_t min_rows = (seq_q + max_tph - 1u) / max_tph;
    const uint32_t min_padded = (min_rows + 7u) & ~7u;
    uint32_t max_rows_cap = min_padded;
    if (d_pad > 0u && min_rows * d_pad <= 512u) {
        const uint32_t sram_rows = 512u / d_pad;
        if (sram_rows < max_rows_cap) max_rows_cap = sram_rows;
    }
    if (max_rows_cap < min_rows) max_rows_cap = min_rows;
    uint32_t best_tph = (seq_q + max_rows_cap - 1u) / max_rows_cap;
    if (best_tph < 1u) best_tph = 1u;
    if (best_tph > max_tph) best_tph = max_tph;
    return best_tph;
}

// Direct coalesced 32-bit FP32 -> x_tiled [k_tiles][nt][16] BF16 packer for rows [r0..r1).
// Executed in parallel by 4 RISC-V CPUs per tile (BRISC + TRISC0/1/2) with zero NoC traffic.
static inline void at_pack_x_tiled_rows(const float *in_f32, uint32_t x_tiled_addr,
                                        uint32_t k_logical, uint32_t k_padded, uint32_t nt,
                                        uint32_t r0, uint32_t r1) {
    auto *xt32 = reinterpret_cast<uint32_t *>(uintptr_t(x_tiled_addr));
    const uint32_t k_tiles_pad = k_padded >> 4;
    if ((k_logical & 15u) == 0u) {
        const uint32_t k_tiles_valid = k_logical >> 4;
        for (uint32_t r = r0; r < r1; ++r) {
            const float *srow = in_f32 + r * k_logical;
            for (uint32_t kt = 0u; kt < k_tiles_valid; ++kt) {
                const float *sf = srow + (kt << 4);
                uint32_t *df = xt32 + (kt * nt + r) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t b0 = at_pack_bf16(sf[w * 2u]);
                    const uint32_t b1 = at_pack_bf16(sf[w * 2u + 1u]);
                    df[w] = b0 | (b1 << 16);
                }
            }
            for (uint32_t kt = k_tiles_valid; kt < k_tiles_pad; ++kt) {
                uint32_t *df = xt32 + (kt * nt + r) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    df[w] = 0u;
                }
            }
        }
    } else {
        auto *xt16 = reinterpret_cast<uint16_t *>(uintptr_t(x_tiled_addr));
        for (uint32_t r = r0; r < r1; ++r) {
            const float *srow = in_f32 + r * k_logical;
            for (uint32_t k = 0u; k < k_logical; ++k) {
                xt16[((k >> 4) * nt + r) * 16u + (k & 15u)] = at_pack_bf16(srow[k]);
            }
            for (uint32_t k = k_logical; k < k_padded; ++k) {
                xt16[((k >> 4) * nt + r) * 16u + (k & 15u)] = 0u;
            }
        }
    }
}

// 4-CPU on-tile parallel [optional Pre-Norm] + BF16 x_tiled packer (zero NoC traffic).
AT_STACK_HELPER void at_norm_pack_x_tiled_rows(const float *in_f32, uint32_t x_tiled_addr,
                                               uint32_t pre_norm, float norm_eps,
                                               uint32_t k_logical, uint32_t k_padded, uint32_t nt,
                                               uint32_t r0, uint32_t r1) {
    if (pre_norm == 0u) {
        at_pack_x_tiled_rows(in_f32, x_tiled_addr, k_logical, k_padded, nt, r0, r1);
        return;
    }
    auto *xt16 = reinterpret_cast<uint16_t *>(uintptr_t(x_tiled_addr));
    for (uint32_t r = r0; r < r1; ++r) {
        const float *in_row = in_f32 + r * k_logical;
        if (k_logical <= 512u) {
            float local[512];
            if (pre_norm == 1u) {
                float sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    const float v = in_row[i];
                    local[i] = v;
                    sum = q4_add(sum, v);
                }
                const float inv_k = q4_recip(float(k_logical));
                const float mean = q4_mul(sum, inv_k);
                float var_sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    const float d = q4_sub(local[i], mean);
                    local[i] = d;
                    var_sum = q4_fma(d, d, var_sum);
                }
                const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_k), norm_eps));
                if ((k_logical & 15u) == 0u) {
                    auto *xt32 = reinterpret_cast<uint32_t *>(uintptr_t(x_tiled_addr));
                    const uint32_t kt_v = k_logical >> 4;
                    for (uint32_t kt = 0u; kt < kt_v; ++kt) {
                        uint32_t *df = xt32 + (kt * nt + r) * 8u;
                        const float *sf = local + (kt << 4);
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            const uint32_t b0 = at_pack_bf16(q4_mul(sf[w * 2u], rstd));
                            const uint32_t b1 = at_pack_bf16(q4_mul(sf[w * 2u + 1u], rstd));
                            df[w] = b0 | (b1 << 16);
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < k_logical; ++i) {
                        xt16[((i >> 4) * nt + r) * 16u + (i & 15u)] = at_pack_bf16(q4_mul(local[i], rstd));
                    }
                }
            } else {
                float sq_sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    const float v = in_row[i];
                    local[i] = v;
                    sq_sum = q4_fma(v, v, sq_sum);
                }
                const float inv_k = q4_recip(float(k_logical));
                const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), norm_eps));
                if ((k_logical & 15u) == 0u) {
                    auto *xt32 = reinterpret_cast<uint32_t *>(uintptr_t(x_tiled_addr));
                    const uint32_t kt_v = k_logical >> 4;
                    for (uint32_t kt = 0u; kt < kt_v; ++kt) {
                        uint32_t *df = xt32 + (kt * nt + r) * 8u;
                        const float *sf = local + (kt << 4);
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            const uint32_t b0 = at_pack_bf16(q4_mul(sf[w * 2u], rstd));
                            const uint32_t b1 = at_pack_bf16(q4_mul(sf[w * 2u + 1u], rstd));
                            df[w] = b0 | (b1 << 16);
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < k_logical; ++i) {
                        xt16[((i >> 4) * nt + r) * 16u + (i & 15u)] = at_pack_bf16(q4_mul(local[i], rstd));
                    }
                }
            }
        } else {
            if (pre_norm == 1u) {
                float sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) sum = q4_add(sum, in_row[i]);
                const float inv_k = q4_recip(float(k_logical));
                const float mean = q4_mul(sum, inv_k);
                float var_sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    const float d = q4_sub(in_row[i], mean);
                    var_sum = q4_fma(d, d, var_sum);
                }
                const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_k), norm_eps));
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    xt16[((i >> 4) * nt + r) * 16u + (i & 15u)] = at_pack_bf16(q4_mul(q4_sub(in_row[i], mean), rstd));
                }
            } else {
                float sq_sum = 0.0f;
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    const float v = in_row[i];
                    sq_sum = q4_fma(v, v, sq_sum);
                }
                const float inv_k = q4_recip(float(k_logical));
                const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), norm_eps));
                for (uint32_t i = 0u; i < k_logical; ++i) {
                    xt16[((i >> 4) * nt + r) * 16u + (i & 15u)] = at_pack_bf16(q4_mul(in_row[i], rstd));
                }
            }
        }
        for (uint32_t i = k_logical; i < k_padded; ++i) {
            xt16[((i >> 4) * nt + r) * 16u + (i & 15u)] = 0u;
        }
    }
}

// Shared bit-exact elementwise / gated evaluator for AT_KOP_GATED_ACT modes 1..8 and 11..18.
AT_EXT_STACK_HELPER float at_gated_eval_f32(float va, float vb, uint32_t mode) {
    if (mode == 1u) return q4_mul(q4_silu(va), vb);
    if (mode == 2u) return q4_mul(at_gelu_tanh(va), vb);
    if (mode == 3u) return q4_mul(va, vb);
    if (mode == 4u) return q4_add(va, vb);
    if (mode == 5u) return (va > 0.0f) ? va : 0.0f;
    if (mode == 6u) return q4_silu(va);
    if (mode == 7u) return at_gelu_tanh(va);
    if (mode == 8u) return q4_sigmoid(va);
    if (mode == 11u) return at_div_f32(va, vb);
    if (mode == 12u) return q4_rsqrt(va);
    if (mode == 13u) return q4_recip(va);
    if (mode == 14u) return q4_exp(va);
    if (mode == 15u) return at_log_f32(va);
    if (mode == 16u) return at_tanh_f32(va);
    if (mode == 17u) return q4_sub(va, vb);
    if (mode == 18u) return q4_mul(va, va);
    return va;
}

// Extended elementwise evaluator adding AT_GATED_SCALE(19), ADD_CONST(20), CLAMP(21), NEG(22).
AT_EXT_STACK_HELPER float at_gated_eval_ext_f32(float va, float vb, uint32_t mode, float c0, float c1) {
    if (mode < 19u) return at_gated_eval_f32(va, vb, mode);
    if (mode == 19u) return q4_mul(va, c0);
    if (mode == 20u) return q4_add(va, c0);
    if (mode == 21u) return (va < c0) ? c0 : ((va > c1) ? c1 : va);
    if (mode == 22u) return q4_neg(va);
    return va;
}

AT_EXT_STACK_HELPER void at_gated_act_slice(const float *a, const float *b, float *out,
                                            uint32_t start, uint32_t count, uint32_t mode,
                                            float c0 = 0.0f, float c1 = 0.0f) {
    if (mode == 9u) {
        float mx = -3.40282347e+38f;
        for (uint32_t i = 0u; i < count; ++i) {
            const float v = a[start + i];
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (uint32_t i = 0u; i < count; ++i) {
            const float e = q4_exp(q4_sub(a[start + i], mx));
            out[i] = e;
            sum = q4_add(sum, e);
        }
        const float inv_s = q4_recip(sum);
        for (uint32_t i = 0u; i < count; ++i) {
            out[i] = q4_mul(out[i], inv_s);
        }
        return;
    }
    const bool is_binary = (mode >= 1u && mode <= 4u) || (mode == 11u) || (mode == 17u);
    for (uint32_t i = 0u; i < count; ++i) {
        const float va = a[start + i];
        const float vb = (is_binary && b) ? b[start + i] : 0.0f;
        out[i] = at_gated_eval_ext_f32(va, vb, mode, c0, c1);
    }
}

static inline void at_im2col_one_row(const uint32_t *in_u32, uint32_t *out_row,
                                     uint32_t h_in, uint32_t w_in, uint32_t c_in,
                                     uint32_t w_out, uint32_t kh, uint32_t kw,
                                     uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                     uint32_t r) {
    const uint32_t oy = r / w_out;
    const uint32_t ox = r - oy * w_out;
    uint32_t dst_off = 0u;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        const int32_t iy = int32_t(oy * sh + ky) - int32_t(ph);
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            const int32_t ix = int32_t(ox * sw + kx) - int32_t(pw);
            if (iy < 0 || iy >= int32_t(h_in) || ix < 0 || ix >= int32_t(w_in)) {
                for (uint32_t ci = 0u; ci < c_in; ++ci) out_row[dst_off + ci] = 0u;
            } else {
                const uint32_t src_off = (uint32_t(iy) * w_in + uint32_t(ix)) * c_in;
                for (uint32_t ci = 0u; ci < c_in; ++ci) out_row[dst_off + ci] = in_u32[src_off + ci];
            }
            dst_off += c_in;
        }
    }
}

static inline void at_im2col_pack_bf16_row(const float *in_f32, uint16_t *out_bf16,
                                           uint32_t h_in, uint32_t w_in, uint32_t c_in,
                                           uint32_t w_out, uint32_t kh, uint32_t kw,
                                           uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                           uint32_t r, uint32_t k_padded) {
    const uint32_t oy = r / w_out;
    const uint32_t ox = r - oy * w_out;
    uint32_t dst_off = 0u;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        const int32_t iy = int32_t(oy * sh + ky) - int32_t(ph);
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            const int32_t ix = int32_t(ox * sw + kx) - int32_t(pw);
            if (iy < 0 || iy >= int32_t(h_in) || ix < 0 || ix >= int32_t(w_in)) {
                for (uint32_t ci = 0u; ci < c_in; ++ci) out_bf16[dst_off + ci] = 0u;
            } else {
                const uint32_t src_off = (uint32_t(iy) * w_in + uint32_t(ix)) * c_in;
                for (uint32_t ci = 0u; ci < c_in; ++ci) out_bf16[dst_off + ci] = at_pack_bf16(in_f32[src_off + ci]);
            }
            dst_off += c_in;
        }
    }
    for (uint32_t k = dst_off; k < k_padded; ++k) out_bf16[k] = 0u;
}

static inline void at_concat_c_one_row(const uint32_t *a_u32, const uint32_t *b_u32, uint32_t *out_row,
                                       uint32_t c0, uint32_t c1, uint32_t r) {
    const uint32_t *ra = a_u32 + r * c0;
    const uint32_t *rb = b_u32 + r * c1;
    for (uint32_t i = 0u; i < c0; ++i) out_row[i] = ra[i];
    for (uint32_t i = 0u; i < c1; ++i) out_row[c0 + i] = rb[i];
}

// Pack one 16x16 BF16 SrcA face from row-major B^T[n, k] (e.g. K[n, k] for Q @ K^T).
// Output layout matches Blackhole BF16 strip: dst_face[k * 16 + n] = bf16(src[n * row_stride + k]).
static inline void at_pack_bf16_srca_face_t(const float *src, uint32_t row_stride, uint16_t *dst_face,
                                            uint32_t valid_n, uint32_t valid_k) {
    auto *d32 = reinterpret_cast<uint32_t *>(dst_face);
    const bool aligned = ((uintptr_t(dst_face) & 3u) == 0u);
    for (uint32_t k = 0u; k < 16u; ++k) {
        if (k < valid_k) {
            if (aligned && (valid_n == 16u)) {
                uint32_t *dr32 = d32 + k * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t b0 = at_pack_bf16(src[(w * 2u) * row_stride + k]);
                    const uint32_t b1 = at_pack_bf16(src[(w * 2u + 1u) * row_stride + k]);
                    dr32[w] = b0 | (b1 << 16);
                }
            } else {
                uint16_t *dr = dst_face + k * 16u;
                for (uint32_t n = 0u; n < valid_n; ++n) dr[n] = at_pack_bf16(src[n * row_stride + k]);
                for (uint32_t n = valid_n; n < 16u; ++n) dr[n] = 0u;
            }
        } else {
            uint32_t *dr32 = d32 + k * 8u;
            for (uint32_t w = 0u; w < 8u; ++w) dr32[w] = 0u;
        }
    }
}

// Pack one 16x16 BF16 SrcA face from row-major B[k, n] without transposition.
// Output layout matches Blackhole BF16 strip: dst_face[k * 16 + n] = bf16(src[k * row_stride + n]).
static inline void at_pack_bf16_srca_face_nt(const float *src, uint32_t row_stride, uint16_t *dst_face,
                                             uint32_t valid_k, uint32_t valid_n) {
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint16_t *dr = dst_face + k * 16u;
        if (k < valid_k) {
            const float *sr = src + k * row_stride;
            if ((valid_n & 1u) == 0u && ((uintptr_t(dr) & 3u) == 0u)) {
                auto *d32 = reinterpret_cast<uint32_t *>(dr);
                for (uint32_t n = 0u; n < valid_n; n += 2u) {
                    const uint32_t b0 = at_pack_bf16(sr[n]);
                    const uint32_t b1 = at_pack_bf16(sr[n + 1u]);
                    d32[n >> 1] = b0 | (b1 << 16);
                }
            } else {
                for (uint32_t n = 0u; n < valid_n; ++n) {
                    dr[n] = at_pack_bf16(sr[n]);
                }
            }
            for (uint32_t n = valid_n; n < 16u; ++n) {
                dr[n] = 0u;
            }
        } else {
            for (uint32_t n = 0u; n < 16u; ++n) {
                dr[n] = 0u;
            }
        }
    }
}

// Masked / boundary-block 2-pass Softmax -> BF16 P_x_tiled[4][nt][16] (shared bit-exact by BRISC & Host Proxy).
// Fallback for causal diagonal or partial tail blocks (kb + 64 > seq); full unmasked blocks run on TRISC1 SFPU.
AT_STACK_HELPER void at_masked_block_softmax_bf16(const float *S_strips, uint32_t k_strips, uint32_t nt,
                                                  uint32_t bq, uint32_t qi0, uint32_t kb, uint32_t seq,
                                                  bool causal, float *m_blk, float *l_blk, uint16_t *p_xt) {
    float s_row[64];
    for (uint32_t r = 0u; r < bq; ++r) {
        const uint32_t qi = qi0 + r;
        const uint32_t k_limit_abs = causal ? ((qi + 1u < seq) ? (qi + 1u) : seq) : seq;
        const uint32_t valid_k = (k_limit_abs > kb) ? ((k_limit_abs - kb < 64u) ? (k_limit_abs - kb) : 64u) : 0u;
        float m = -1.0e30f;
        for (uint32_t s = 0u; s < k_strips; ++s) {
            const float *sr = S_strips + (s * nt + r) * 16u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t c = s * 16u + i;
                const float v = (c < valid_k) ? sr[i] : -1.0e30f;
                s_row[c] = v;
                if (c < valid_k && v > m) m = v;
            }
        }
        m_blk[r] = m;
        float l = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint16_t *pr = p_xt + (s * nt + r) * 16u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t c = s * 16u + i;
                if (c < valid_k) {
                    const float p = q4_exp(q4_sub(s_row[c], m));
                    l = q4_add(l, p);
                    pr[i] = at_pack_bf16(p);
                } else {
                    pr[i] = 0u;
                }
            }
        }
        l_blk[r] = l;
    }
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t r = bq; r < nt; ++r) {
            uint16_t *pr = p_xt + (s * nt + r) * 16u;
            for (uint32_t i = 0u; i < 16u; ++i) pr[i] = 0u;
        }
    }
}

// Bit-exact IEEE-754 floor(x) -> int32_t via pure integer bit manipulation.
// Emits zero fcvt.w.s.*rtz instructions on Blackhole RISC-V and matches host proxy bit-for-bit.
[[maybe_unused]] static inline int32_t at_f32_floor_to_i32(float x) {
    const uint32_t u = q4_bits(x);
    const uint32_t sign = u >> 31;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127;
    const uint32_t frac = u & 0x7FFFFFu;
    if (exp < 0) {
        return (sign != 0u && (u & 0x7FFFFFFFu) != 0u) ? -1 : 0;
    }
    if (exp >= 23) {
        if (exp >= 31) {
            return sign ? (-2147483647 - 1) : 2147483647;
        }
        const uint32_t mag = (0x800000u | frac) << uint32_t(exp - 23);
        return sign ? -int32_t(mag) : int32_t(mag);
    }
    const uint32_t shift = uint32_t(23 - exp);
    const uint32_t mant = 0x800000u | frac;
    const uint32_t ipart = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    if (sign == 0u) {
        return int32_t(ipart);
    }
    return -int32_t(ipart + (rem != 0u ? 1u : 0u));
}

// NHWC 2D Pooling for one output spatial row `r = oy * w_out + ox`.
// mode: 0 = MaxPool2d, 1 = AvgPool2d (count_include_pad=true), 2 = AvgPool2d (count_include_pad=false).
AT_EXT_STACK_HELPER void at_pool2d_one_row(const float *in_f32, float *out_row,
                                           uint32_t h_in, uint32_t w_in, uint32_t c_in,
                                           uint32_t w_out, uint32_t kh, uint32_t kw,
                                           uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                           uint32_t mode, float inv_area, uint32_t r) {
    const uint32_t oy = r / w_out;
    const uint32_t ox = r - oy * w_out;
    float acc[256];
    const float init_val = (mode == 0u) ? -3.40282347e+38f : 0.0f;
    for (uint32_t c0 = 0u; c0 < c_in; c0 += 256u) {
        const uint32_t cb = (c_in - c0 < 256u) ? (c_in - c0) : 256u;
        for (uint32_t i = 0u; i < cb; ++i) acc[i] = init_val;
        uint32_t valid_cnt = 0u;
        for (uint32_t ky = 0u; ky < kh; ++ky) {
            const int32_t iy = int32_t(oy * sh + ky) - int32_t(ph);
            if (iy < 0 || iy >= int32_t(h_in)) continue;
            for (uint32_t kx = 0u; kx < kw; ++kx) {
                const int32_t ix = int32_t(ox * sw + kx) - int32_t(pw);
                if (ix < 0 || ix >= int32_t(w_in)) continue;
                ++valid_cnt;
                const float *sr = in_f32 + (uint32_t(iy) * w_in + uint32_t(ix)) * c_in + c0;
                if (mode == 0u) {
                    for (uint32_t i = 0u; i < cb; ++i) {
                        const float v = sr[i];
                        if (v > acc[i]) acc[i] = v;
                    }
                } else {
                    for (uint32_t i = 0u; i < cb; ++i) {
                        acc[i] = q4_add(acc[i], sr[i]);
                    }
                }
            }
        }
        if (mode == 0u) {
            if (valid_cnt == 0u) {
                for (uint32_t i = 0u; i < cb; ++i) out_row[c0 + i] = 0.0f;
            } else {
                for (uint32_t i = 0u; i < cb; ++i) out_row[c0 + i] = acc[i];
            }
        } else {
            const float inv = (mode == 2u)
                                  ? ((valid_cnt > 0u) ? q4_recip(float(valid_cnt)) : 0.0f)
                                  : ((inv_area > 0.0f) ? inv_area : q4_recip(float(kh * kw)));
            for (uint32_t i = 0u; i < cb; ++i) {
                out_row[c0 + i] = q4_mul(acc[i], inv);
            }
        }
    }
}

// NHWC 2D Resize for one output spatial row `r = oy * w_out + ox`.
// mode: 0 = Nearest, 1 = Bilinear (align_corners=false), 2 = Bilinear (align_corners=true).
AT_EXT_STACK_HELPER void at_resize_one_row(const float *in_f32, float *out_row,
                                           uint32_t h_in, uint32_t w_in, uint32_t c_in,
                                           uint32_t h_out, uint32_t w_out,
                                           uint32_t mode, float scale_y, float scale_x, uint32_t r) {
    if (h_in == 0u || w_in == 0u || h_out == 0u || w_out == 0u) return;
    const uint32_t oy = r / w_out;
    const uint32_t ox = r - oy * w_out;
    if (mode == 0u) {
        uint32_t iy = (oy * h_in) / h_out;
        uint32_t ix = (ox * w_in) / w_out;
        if (iy >= h_in) iy = h_in - 1u;
        if (ix >= w_in) ix = w_in - 1u;
        const auto *src32 = reinterpret_cast<const uint32_t *>(in_f32 + (iy * w_in + ix) * c_in);
        auto *dst32 = reinterpret_cast<uint32_t *>(out_row);
        for (uint32_t ci = 0u; ci < c_in; ++ci) dst32[ci] = src32[ci];
        return;
    }
    float fy = 0.0f, fx = 0.0f;
    if (mode == 2u) {
        const float sy = (scale_y > 0.0f) ? scale_y : ((h_out > 1u) ? q4_mul(float(h_in - 1u), q4_recip(float(h_out - 1u))) : 0.0f);
        const float sx = (scale_x > 0.0f) ? scale_x : ((w_out > 1u) ? q4_mul(float(w_in - 1u), q4_recip(float(w_out - 1u))) : 0.0f);
        fy = q4_mul(float(oy), sy);
        fx = q4_mul(float(ox), sx);
    } else {
        const float sy = (scale_y > 0.0f) ? scale_y : q4_mul(float(h_in), q4_recip(float(h_out)));
        const float sx = (scale_x > 0.0f) ? scale_x : q4_mul(float(w_in), q4_recip(float(w_out)));
        fy = q4_sub(q4_mul(q4_add(float(oy), 0.5f), sy), 0.5f);
        fx = q4_sub(q4_mul(q4_add(float(ox), 0.5f), sx), 0.5f);
    }
    const float max_y = float(h_in - 1u);
    const float max_x = float(w_in - 1u);
    if (fy < 0.0f) fy = 0.0f;
    if (fy > max_y) fy = max_y;
    if (fx < 0.0f) fx = 0.0f;
    if (fx > max_x) fx = max_x;

    const int32_t y0 = at_f32_floor_to_i32(fy);
    const int32_t x0 = at_f32_floor_to_i32(fx);
    const int32_t y1 = (y0 + 1 < int32_t(h_in)) ? (y0 + 1) : (int32_t(h_in) - 1);
    const int32_t x1 = (x0 + 1 < int32_t(w_in)) ? (x0 + 1) : (int32_t(w_in) - 1);
    const float wy = q4_sub(fy, float(y0));
    const float wx = q4_sub(fx, float(x0));
    const float oy_w = q4_sub(1.0f, wy);
    const float ox_w = q4_sub(1.0f, wx);
    const float w00 = q4_mul(oy_w, ox_w);
    const float w01 = q4_mul(oy_w, wx);
    const float w10 = q4_mul(wy, ox_w);
    const float w11 = q4_mul(wy, wx);

    const float *p00 = in_f32 + (uint32_t(y0) * w_in + uint32_t(x0)) * c_in;
    const float *p01 = in_f32 + (uint32_t(y0) * w_in + uint32_t(x1)) * c_in;
    const float *p10 = in_f32 + (uint32_t(y1) * w_in + uint32_t(x0)) * c_in;
    const float *p11 = in_f32 + (uint32_t(y1) * w_in + uint32_t(x1)) * c_in;
    for (uint32_t ci = 0u; ci < c_in; ++ci) {
        const float t0 = q4_fma(w00, p00[ci], q4_mul(w01, p01[ci]));
        const float t1 = q4_fma(w10, p10[ci], q4_mul(w11, p11[ci]));
        out_row[ci] = q4_add(t0, t1);
    }
}

// NHWC Bilinear 2D GridSample for one output spatial point `r` with normalized grid (gx, gy) in [-1, 1].
// mode bit 0: 0 = zeros padding, 1 = border padding; bit 1: 0 = align_corners=false, 1 = align_corners=true.
AT_EXT_STACK_HELPER void at_grid_sample_one_row(const float *in_f32, const float *grid_f32, float *out_row,
                                                uint32_t h_in, uint32_t w_in, uint32_t c_in,
                                                uint32_t mode, uint32_t r) {
    if (h_in == 0u || w_in == 0u) return;
    const bool border_pad = (mode & 1u) != 0u;
    const bool align_corners = (mode & 2u) != 0u;
    const float gx = grid_f32[r * 2u + 0u];
    const float gy = grid_f32[r * 2u + 1u];

    float ix = 0.0f, iy = 0.0f;
    if (align_corners) {
        ix = q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), float(w_in - 1u));
        iy = q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), float(h_in - 1u));
    } else {
        ix = q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), float(w_in)), 0.5f), 0.5f);
        iy = q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), float(h_in)), 0.5f), 0.5f);
    }
    if (border_pad) {
        const float max_x = float(w_in - 1u);
        const float max_y = float(h_in - 1u);
        if (ix < 0.0f) ix = 0.0f;
        if (ix > max_x) ix = max_x;
        if (iy < 0.0f) iy = 0.0f;
        if (iy > max_y) iy = max_y;
    }

    int32_t x0 = at_f32_floor_to_i32(ix);
    int32_t y0 = at_f32_floor_to_i32(iy);
    int32_t x1 = x0 + 1;
    int32_t y1 = y0 + 1;
    const float wx = q4_sub(ix, float(x0));
    const float wy = q4_sub(iy, float(y0));
    const float ox_w = q4_sub(1.0f, wx);
    const float oy_w = q4_sub(1.0f, wy);
    const float w00 = q4_mul(oy_w, ox_w);
    const float w01 = q4_mul(oy_w, wx);
    const float w10 = q4_mul(wy, ox_w);
    const float w11 = q4_mul(wy, wx);

    if (border_pad) {
        if (x0 < 0) x0 = 0;
        if (x0 >= int32_t(w_in)) x0 = int32_t(w_in) - 1;
        if (x1 < 0) x1 = 0;
        if (x1 >= int32_t(w_in)) x1 = int32_t(w_in) - 1;
        if (y0 < 0) y0 = 0;
        if (y0 >= int32_t(h_in)) y0 = int32_t(h_in) - 1;
        if (y1 < 0) y1 = 0;
        if (y1 >= int32_t(h_in)) y1 = int32_t(h_in) - 1;
    }

    const bool y0_ok = (y0 >= 0 && y0 < int32_t(h_in));
    const bool y1_ok = (y1 >= 0 && y1 < int32_t(h_in));
    const bool x0_ok = (x0 >= 0 && x0 < int32_t(w_in));
    const bool x1_ok = (x1 >= 0 && x1 < int32_t(w_in));

    const float *p00 = (y0_ok && x0_ok) ? (in_f32 + (uint32_t(y0) * w_in + uint32_t(x0)) * c_in) : nullptr;
    const float *p01 = (y0_ok && x1_ok) ? (in_f32 + (uint32_t(y0) * w_in + uint32_t(x1)) * c_in) : nullptr;
    const float *p10 = (y1_ok && x0_ok) ? (in_f32 + (uint32_t(y1) * w_in + uint32_t(x0)) * c_in) : nullptr;
    const float *p11 = (y1_ok && x1_ok) ? (in_f32 + (uint32_t(y1) * w_in + uint32_t(x1)) * c_in) : nullptr;

    for (uint32_t ci = 0u; ci < c_in; ++ci) {
        float acc = 0.0f;
        if (p00) acc = q4_fma(w00, p00[ci], acc);
        if (p01) acc = q4_fma(w01, p01[ci], acc);
        if (p10) acc = q4_fma(w10, p10[ci], acc);
        if (p11) acc = q4_fma(w11, p11[ci], acc);
        out_row[ci] = acc;
    }
}

// Row / embedding table gather: out_row[0..c_dim) = table[idx[r]][0..c_dim).
// idx_mode: 0 = FP32 indices (floor via IEEE bits), 1 = raw int32/uint32 indices.
[[maybe_unused]] static inline void at_gather_one_row(const uint32_t *table_u32, const uint32_t *idx_u32,
                                                      uint32_t *out_row, uint32_t vocab, uint32_t c_dim,
                                                      uint32_t idx_mode, uint32_t r) {
    if (vocab == 0u) return;
    int32_t idx = (idx_mode == 1u) ? int32_t(idx_u32[r]) : at_f32_floor_to_i32(q4_float(idx_u32[r]));
    if (idx < 0) idx = 0;
    if (uint32_t(idx) >= vocab) idx = int32_t(vocab - 1u);
    const uint32_t *src = table_u32 + uint32_t(idx) * c_dim;
    for (uint32_t ci = 0u; ci < c_dim; ++ci) out_row[ci] = src[ci];
}

// Adaptive RMSNorm for one row: y = (1 + scale) * (gamma * RMSNorm(x)) + shift.
// Stages rows (k <= 512) once in 1-cycle local SRAM; optional gamma/scale/shift may be nullptr.
AT_EXT_STACK_HELPER void at_adarms_norm_row(const float *in, const float *scale, const float *shift,
                                            const float *gamma, float *out, uint32_t k, float eps) {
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
            float nx = q4_mul(local[i], rstd);
            if (gamma) nx = q4_mul(nx, gamma[i]);
            const float sc = scale ? q4_add(1.0f, scale[i]) : 1.0f;
            const float sh = shift ? shift[i] : 0.0f;
            out[i] = q4_fma(sc, nx, sh);
        }
        return;
    }
    float sq_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        const float v = in[i];
        sq_sum = q4_fma(v, v, sq_sum);
    }
    const float inv_k = q4_recip(float(k));
    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_k), eps));
    for (uint32_t i = 0u; i < k; ++i) {
        float nx = q4_mul(in[i], rstd);
        if (gamma) nx = q4_mul(nx, gamma[i]);
        const float sc = scale ? q4_add(1.0f, scale[i]) : 1.0f;
        const float sh = shift ? shift[i] : 0.0f;
        out[i] = q4_fma(sc, nx, sh);
    }
}

// Table-driven RoPE on one BF16 token row [num_heads * head_dim] using FP32 cos/sin row slices.
// rope_style: 1 = HALF_SPLIT, 2 = ROTATE_HALF (0 = THETA shares ROTATE_HALF with tbl_dim == head_dim/2).
AT_EXT_STACK_HELPER void at_apply_rope_table_row(const uint16_t *in_bf16, uint16_t *out_bf16,
                                                 uint32_t num_heads, uint32_t head_dim,
                                                 const float *cos_row, const float *sin_row,
                                                 uint32_t tbl_dim, uint32_t rope_style) {
    const uint32_t half = head_dim >> 1;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        const uint16_t *xh = in_bf16 + h * head_dim;
        uint16_t *yh = out_bf16 + h * head_dim;
        if (rope_style == 1u) {
            for (uint32_t j = 0u; j < half; ++j) {
                const float x1 = at_bf16_to_f32(xh[j]);
                const float x2 = at_bf16_to_f32(xh[half + j]);
                const float cv = cos_row[j];
                const float sv = sin_row[j];
                yh[j] = at_bh_pack_bf16(q4_sub(q4_mul(x1, cv), q4_mul(x2, sv)));
                yh[half + j] = at_bh_pack_bf16(q4_add(q4_mul(x1, sv), q4_mul(x2, cv)));
            }
        } else {
            for (uint32_t j = 0u; j < half; ++j) {
                const float x1 = at_bf16_to_f32(xh[j]);
                const float x2 = at_bf16_to_f32(xh[half + j]);
                const float c1 = cos_row[j];
                const float s1 = sin_row[j];
                const float c2 = (tbl_dim >= head_dim) ? cos_row[half + j] : c1;
                const float s2 = (tbl_dim >= head_dim) ? sin_row[half + j] : s1;
                yh[j] = at_bh_pack_bf16(q4_sub(q4_mul(x1, c1), q4_mul(x2, s1)));
                yh[half + j] = at_bh_pack_bf16(q4_add(q4_mul(x2, c2), q4_mul(x1, s2)));
            }
        }
        if ((head_dim & 1u) != 0u) {
            yh[head_dim - 1u] = xh[head_dim - 1u];
        }
    }
}

// Exact LayerNorm (norm_kind == 1) or RMSNorm (norm_kind != 1) on one BF16 vector with optional FP32 gamma/beta.
AT_EXT_STACK_HELPER void at_norm_bf16_row(const uint16_t *in_bf16, uint16_t *out_bf16,
                                          uint32_t dim, uint32_t norm_kind, float eps,
                                          const float *gamma, const float *beta) {
    if (dim == 0u) return;
    const float inv_d = q4_recip(float(dim));
    if (dim <= 512u) {
        float local[512];
        if (norm_kind == 1u) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < dim; ++i) {
                const float v = at_bf16_to_f32(in_bf16[i]);
                local[i] = v;
                sum = q4_add(sum, v);
            }
            const float mean = q4_mul(sum, inv_d);
            float var_sum = 0.0f;
            for (uint32_t i = 0u; i < dim; ++i) {
                const float d = q4_sub(local[i], mean);
                local[i] = d;
                var_sum = q4_fma(d, d, var_sum);
            }
            const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_d), eps));
            for (uint32_t i = 0u; i < dim; ++i) {
                float y = q4_mul(local[i], rstd);
                if (gamma) y = q4_mul(y, gamma[i]);
                if (beta) y = q4_add(y, beta[i]);
                out_bf16[i] = at_bh_pack_bf16(y);
            }
        } else {
            float sq_sum = 0.0f;
            for (uint32_t i = 0u; i < dim; ++i) {
                const float v = at_bf16_to_f32(in_bf16[i]);
                local[i] = v;
                sq_sum = q4_fma(v, v, sq_sum);
            }
            const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_d), eps));
            for (uint32_t i = 0u; i < dim; ++i) {
                float y = q4_mul(local[i], rstd);
                if (gamma) y = q4_mul(y, gamma[i]);
                if (beta) y = q4_add(y, beta[i]);
                out_bf16[i] = at_bh_pack_bf16(y);
            }
        }
        return;
    }
    if (norm_kind == 1u) {
        float sum = 0.0f;
        uint32_t i = 0u;
        if ((uintptr_t(in_bf16) & 3u) == 0u) {
            const auto *p32 = reinterpret_cast<const uint32_t *>(in_bf16);
            for (; i + 8u <= dim; i += 8u) {
                const uint32_t w0 = p32[(i >> 1) + 0u];
                const uint32_t w1 = p32[(i >> 1) + 1u];
                const uint32_t w2 = p32[(i >> 1) + 2u];
                const uint32_t w3 = p32[(i >> 1) + 3u];
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w0)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w0 >> 16)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w1)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w1 >> 16)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w2)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w2 >> 16)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w3)));
                sum = q4_add(sum, at_bf16_to_f32(uint16_t(w3 >> 16)));
            }
        }
        for (; i < dim; ++i) {
            sum = q4_add(sum, at_bf16_to_f32(in_bf16[i]));
        }
        const float mean = q4_mul(sum, inv_d);
        float var_sum = 0.0f;
        i = 0u;
        if ((uintptr_t(in_bf16) & 3u) == 0u) {
            const auto *p32 = reinterpret_cast<const uint32_t *>(in_bf16);
            for (; i + 8u <= dim; i += 8u) {
                const uint32_t w0 = p32[(i >> 1) + 0u];
                const uint32_t w1 = p32[(i >> 1) + 1u];
                const uint32_t w2 = p32[(i >> 1) + 2u];
                const uint32_t w3 = p32[(i >> 1) + 3u];
                const float d0 = q4_sub(at_bf16_to_f32(uint16_t(w0)), mean);
                const float d1 = q4_sub(at_bf16_to_f32(uint16_t(w0 >> 16)), mean);
                const float d2 = q4_sub(at_bf16_to_f32(uint16_t(w1)), mean);
                const float d3 = q4_sub(at_bf16_to_f32(uint16_t(w1 >> 16)), mean);
                const float d4 = q4_sub(at_bf16_to_f32(uint16_t(w2)), mean);
                const float d5 = q4_sub(at_bf16_to_f32(uint16_t(w2 >> 16)), mean);
                const float d6 = q4_sub(at_bf16_to_f32(uint16_t(w3)), mean);
                const float d7 = q4_sub(at_bf16_to_f32(uint16_t(w3 >> 16)), mean);
                var_sum = q4_fma(d0, d0, var_sum);
                var_sum = q4_fma(d1, d1, var_sum);
                var_sum = q4_fma(d2, d2, var_sum);
                var_sum = q4_fma(d3, d3, var_sum);
                var_sum = q4_fma(d4, d4, var_sum);
                var_sum = q4_fma(d5, d5, var_sum);
                var_sum = q4_fma(d6, d6, var_sum);
                var_sum = q4_fma(d7, d7, var_sum);
            }
        }
        for (; i < dim; ++i) {
            const float d = q4_sub(at_bf16_to_f32(in_bf16[i]), mean);
            var_sum = q4_fma(d, d, var_sum);
        }
        const float rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_d), eps));
        i = 0u;
        if (((uintptr_t(in_bf16) | uintptr_t(out_bf16)) & 3u) == 0u) {
            const auto *p32 = reinterpret_cast<const uint32_t *>(in_bf16);
            auto *o32 = reinterpret_cast<uint32_t *>(out_bf16);
            for (; i + 4u <= dim; i += 4u) {
                const uint32_t w0 = p32[(i >> 1) + 0u];
                const uint32_t w1 = p32[(i >> 1) + 1u];
                float y0 = q4_mul(q4_sub(at_bf16_to_f32(uint16_t(w0)), mean), rstd);
                float y1 = q4_mul(q4_sub(at_bf16_to_f32(uint16_t(w0 >> 16)), mean), rstd);
                float y2 = q4_mul(q4_sub(at_bf16_to_f32(uint16_t(w1)), mean), rstd);
                float y3 = q4_mul(q4_sub(at_bf16_to_f32(uint16_t(w1 >> 16)), mean), rstd);
                if (gamma) {
                    const float g0 = gamma[i + 0u], g1 = gamma[i + 1u], g2 = gamma[i + 2u], g3 = gamma[i + 3u];
                    y0 = q4_mul(y0, g0); y1 = q4_mul(y1, g1); y2 = q4_mul(y2, g2); y3 = q4_mul(y3, g3);
                }
                if (beta) {
                    const float b0 = beta[i + 0u], b1 = beta[i + 1u], b2 = beta[i + 2u], b3 = beta[i + 3u];
                    y0 = q4_add(y0, b0); y1 = q4_add(y1, b1); y2 = q4_add(y2, b2); y3 = q4_add(y3, b3);
                }
                o32[(i >> 1) + 0u] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
                o32[(i >> 1) + 1u] = uint32_t(at_bh_pack_bf16(y2)) | (uint32_t(at_bh_pack_bf16(y3)) << 16);
            }
        }
        for (; i < dim; ++i) {
            float y = q4_mul(q4_sub(at_bf16_to_f32(in_bf16[i]), mean), rstd);
            if (gamma) y = q4_mul(y, gamma[i]);
            if (beta) y = q4_add(y, beta[i]);
            out_bf16[i] = at_bh_pack_bf16(y);
        }
    } else {
        float sq_sum = 0.0f;
        uint32_t i = 0u;
        if ((uintptr_t(in_bf16) & 3u) == 0u) {
            const auto *p32 = reinterpret_cast<const uint32_t *>(in_bf16);
            for (; i + 8u <= dim; i += 8u) {
                const uint32_t w0 = p32[(i >> 1) + 0u];
                const uint32_t w1 = p32[(i >> 1) + 1u];
                const uint32_t w2 = p32[(i >> 1) + 2u];
                const uint32_t w3 = p32[(i >> 1) + 3u];
                const float v0 = at_bf16_to_f32(uint16_t(w0));
                const float v1 = at_bf16_to_f32(uint16_t(w0 >> 16));
                const float v2 = at_bf16_to_f32(uint16_t(w1));
                const float v3 = at_bf16_to_f32(uint16_t(w1 >> 16));
                const float v4 = at_bf16_to_f32(uint16_t(w2));
                const float v5 = at_bf16_to_f32(uint16_t(w2 >> 16));
                const float v6 = at_bf16_to_f32(uint16_t(w3));
                const float v7 = at_bf16_to_f32(uint16_t(w3 >> 16));
                sq_sum = q4_fma(v0, v0, sq_sum);
                sq_sum = q4_fma(v1, v1, sq_sum);
                sq_sum = q4_fma(v2, v2, sq_sum);
                sq_sum = q4_fma(v3, v3, sq_sum);
                sq_sum = q4_fma(v4, v4, sq_sum);
                sq_sum = q4_fma(v5, v5, sq_sum);
                sq_sum = q4_fma(v6, v6, sq_sum);
                sq_sum = q4_fma(v7, v7, sq_sum);
            }
        }
        for (; i < dim; ++i) {
            const float v = at_bf16_to_f32(in_bf16[i]);
            sq_sum = q4_fma(v, v, sq_sum);
        }
        const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_d), eps));
        i = 0u;
        if (((uintptr_t(in_bf16) | uintptr_t(out_bf16)) & 3u) == 0u) {
            const auto *p32 = reinterpret_cast<const uint32_t *>(in_bf16);
            auto *o32 = reinterpret_cast<uint32_t *>(out_bf16);
            for (; i + 4u <= dim; i += 4u) {
                const uint32_t w0 = p32[(i >> 1) + 0u];
                const uint32_t w1 = p32[(i >> 1) + 1u];
                float y0 = q4_mul(at_bf16_to_f32(uint16_t(w0)), rstd);
                float y1 = q4_mul(at_bf16_to_f32(uint16_t(w0 >> 16)), rstd);
                float y2 = q4_mul(at_bf16_to_f32(uint16_t(w1)), rstd);
                float y3 = q4_mul(at_bf16_to_f32(uint16_t(w1 >> 16)), rstd);
                if (gamma) {
                    const float g0 = gamma[i + 0u], g1 = gamma[i + 1u], g2 = gamma[i + 2u], g3 = gamma[i + 3u];
                    y0 = q4_mul(y0, g0); y1 = q4_mul(y1, g1); y2 = q4_mul(y2, g2); y3 = q4_mul(y3, g3);
                }
                if (beta) {
                    const float b0 = beta[i + 0u], b1 = beta[i + 1u], b2 = beta[i + 2u], b3 = beta[i + 3u];
                    y0 = q4_add(y0, b0); y1 = q4_add(y1, b1); y2 = q4_add(y2, b2); y3 = q4_add(y3, b3);
                }
                o32[(i >> 1) + 0u] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
                o32[(i >> 1) + 1u] = uint32_t(at_bh_pack_bf16(y2)) | (uint32_t(at_bh_pack_bf16(y3)) << 16);
            }
        }
        for (; i < dim; ++i) {
            float y = q4_mul(at_bf16_to_f32(in_bf16[i]), rstd);
            if (gamma) y = q4_mul(y, gamma[i]);
            if (beta) y = q4_add(y, beta[i]);
            out_bf16[i] = at_bh_pack_bf16(y);
        }
    }
}

// Direct BF16 -> BF16 16x16 SrcA face packers (transposed & non-transposed) for Tier-3 FPU Attention.
[[maybe_unused]] static inline void at_pack_bf16_u16_srca_face_t(const uint16_t *src, uint32_t row_stride,
                                                                 uint16_t *dst_face, uint32_t valid_n,
                                                                 uint32_t valid_k) {
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint16_t *dr = dst_face + k * 16u;
        if (k < valid_k) {
            for (uint32_t n = 0u; n < valid_n; ++n) dr[n] = src[n * row_stride + k];
            for (uint32_t n = valid_n; n < 16u; ++n) dr[n] = 0u;
        } else {
            for (uint32_t n = 0u; n < 16u; ++n) dr[n] = 0u;
        }
    }
}

[[maybe_unused]] static inline void at_pack_bf16_u16_srca_face_nt(const uint16_t *src, uint32_t row_stride,
                                                                  uint16_t *dst_face, uint32_t valid_k,
                                                                  uint32_t valid_n) {
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint16_t *dr = dst_face + k * 16u;
        if (k < valid_k) {
            const uint16_t *sr = src + k * row_stride;
            for (uint32_t n = 0u; n < valid_n; ++n) dr[n] = sr[n];
            for (uint32_t n = valid_n; n < 16u; ++n) dr[n] = 0u;
        } else {
            for (uint32_t n = 0u; n < 16u; ++n) dr[n] = 0u;
        }
    }
}
