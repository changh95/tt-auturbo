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
#else
#define AT_STACK_HELPER [[maybe_unused]] static inline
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
        const uint32_t k_max = causal ? qi_end : seq;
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
            const uint32_t k_end = causal ? (qi + 1u) : seq;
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
        float *o_row = out + (qi - qi_start) * out_row_stride + out_head_offset;
        for (uint32_t d = 0u; d < dh; ++d) o_row[d] = q4_mul(acc[d], inv_l);
    }
}

static inline void at_flash_attn_head(const float *Q, const float *K, const float *V,
                                      float *out, uint32_t out_row_stride, uint32_t out_head_offset,
                                      uint32_t seq, uint32_t hq, uint32_t hkv, uint32_t dh,
                                      uint32_t hq_idx, float scale, bool causal) {
    at_flash_attn_rows(Q, K, V, out, out_row_stride, out_head_offset, seq, hq, hkv, dh, hq_idx, 0u, seq, scale, causal);
}

// Direct coalesced 32-bit FP32 -> x_tiled [k_tiles][nt][16] BF16 packer for rows [r0..r1).
// Executed in parallel by 4 RISC-V CPUs per tile (BRISC + TRISC0/1/2) with zero NoC traffic.
static inline void at_pack_x_tiled_rows(const float *in_f32, uint32_t x_tiled_addr,
                                        uint32_t k_logical, uint32_t k_padded, uint32_t nt,
                                        uint32_t r0, uint32_t r1) {
    auto *xt32 = (uint32_t *)x_tiled_addr;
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
        auto *xt16 = (uint16_t *)x_tiled_addr;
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
    auto *xt16 = (uint16_t *)x_tiled_addr;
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
                    auto *xt32 = (uint32_t *)x_tiled_addr;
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
                    auto *xt32 = (uint32_t *)x_tiled_addr;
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
        else if (mode == 5u) y = (va > 0.0f) ? va : 0.0f;
        else if (mode == 6u) y = q4_silu(va);
        else if (mode == 7u) y = at_gelu_tanh(va);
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
