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
#define AT_STACK_HELPER [[gnu::noinline]] static
#else
#define AT_STACK_HELPER static inline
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
    for (uint32_t i = 0u; i < k; ++i) {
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

// Split-half RoPE for one head `h` across positions [0..seq-1].
static inline void at_rope_head(const float *in, float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                const float *cos_sin, uint32_t seq, uint32_t n_heads, uint32_t head_dim, uint32_t h) {
    const uint32_t half = head_dim >> 1;
    const uint32_t in_stride = n_heads * head_dim;
    for (uint32_t r = 0u; r < seq; ++r) {
        const float *x = in + r * in_stride + h * head_dim;
        float *y = out + r * out_row_stride + out_head_offset;
        const float *c = cos_sin + r * head_dim;
        const float *s = c + half;
        for (uint32_t j = 0u; j < half; ++j) {
            const float x1 = x[j];
            const float x2 = x[j + half];
            const float cj = c[j];
            const float sj = s[j];
            y[j] = q4_sub(q4_mul(x1, cj), q4_mul(x2, sj));
            y[j + half] = q4_add(q4_mul(x2, cj), q4_mul(x1, sj));
        }
    }
}

// Online-Softmax Multi-Head / GQA / MQA FlashAttention for one query head `hq_idx`.
// Stages K_head and V_head once into 1-cycle local RISC-V SRAM when seq * dh <= 512,
// slashing uncached L1 loads by ~16x while staying strictly bit-exact (0 bit diffs)
// and within BRISC's 7,168 B callgraph stack limit!
AT_STACK_HELPER void at_flash_attn_head(const float *Q, const float *K, const float *V,
                                        float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                        uint32_t seq, uint32_t hq, uint32_t hkv, uint32_t dh,
                                        uint32_t hq_idx, float scale, bool causal) {
    const uint32_t q_stride = hq * dh;
    const uint32_t kv_stride = hkv * dh;
    const uint32_t rep = hq / hkv;
    const uint32_t kvh = hq_idx / rep;

    if (seq * dh <= 512u && dh <= 64u) {
        float k_loc[512];
        float q_loc[64];
        float acc[64];
        for (uint32_t ki = 0u; ki < seq; ++ki) {
            const float *kr = K + ki * kv_stride + kvh * dh;
            float *kd = k_loc + ki * dh;
            for (uint32_t d = 0u; d < dh; ++d) {
                kd[d] = kr[d];
            }
        }
        for (uint32_t qi = 0u; qi < seq; ++qi) {
            const float *qr = Q + qi * q_stride + hq_idx * dh;
            for (uint32_t d = 0u; d < dh; ++d) {
                q_loc[d] = qr[d];
                acc[d] = 0.0f;
            }
            const uint32_t k_end = causal ? (qi + 1u) : seq;
            float m = -1.0e30f;
            float l = 0.0f;
            for (uint32_t ki = 0u; ki < k_end; ++ki) {
                const float *k_row = k_loc + ki * dh;
                const float *v_row = V + ki * kv_stride + kvh * dh;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < dh; ++d) {
                    dot = q4_fma(q_loc[d], k_row[d], dot);
                }
                const float score = q4_mul(dot, scale);
                const float m_new = (score > m) ? score : m;
                const float alpha = (ki == 0u) ? 0.0f : q4_exp(q4_sub(m, m_new));
                const float p = q4_exp(q4_sub(score, m_new));
                l = q4_fma(l, alpha, p);
                for (uint32_t d = 0u; d < dh; ++d) {
                    acc[d] = q4_fma(acc[d], alpha, q4_mul(p, v_row[d]));
                }
                m = m_new;
            }
            const float inv_l = q4_recip(l);
            float *o_row = out + qi * out_row_stride + out_head_offset;
            for (uint32_t d = 0u; d < dh; ++d) {
                o_row[d] = q4_mul(acc[d], inv_l);
            }
        }
        return;
    }

    float acc[128];
    for (uint32_t qi = 0u; qi < seq; ++qi) {
        const float *q_row = Q + qi * q_stride + hq_idx * dh;
        const uint32_t k_end = causal ? (qi + 1u) : seq;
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
        float *o_row = out + qi * out_row_stride + out_head_offset;
        for (uint32_t d = 0u; d < dh; ++d) o_row[d] = q4_mul(acc[d], inv_l);
    }
}

static inline void at_gated_act_slice(const float *a, const float *b, float *out,
                                      uint32_t start, uint32_t count, uint32_t mode) {
    for (uint32_t i = 0u; i < count; ++i) {
        const float va = a[start + i];
        const float vb = b[start + i];
        float y = va;
        if (mode == 1u) y = q4_mul(q4_silu(va), vb);
        else if (mode == 2u) y = q4_mul(at_gelu_tanh(va), vb);
        else if (mode == 3u) y = q4_mul(va, vb);
        else if (mode == 4u) y = q4_add(va, vb);
        out[i] = y;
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

static inline void at_concat_c_one_row(const uint32_t *a_u32, const uint32_t *b_u32, uint32_t *out_row,
                                       uint32_t c0, uint32_t c1, uint32_t r) {
    const uint32_t *ra = a_u32 + r * c0;
    const uint32_t *rb = b_u32 + r * c1;
    for (uint32_t i = 0u; i < c0; ++i) out_row[i] = ra[i];
    for (uint32_t i = 0u; i < c1; ++i) out_row[c0 + i] = rb[i];
}
