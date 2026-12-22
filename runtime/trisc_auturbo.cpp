// SPDX-License-Identifier: Apache-2.0
// Resident TRISC0 (Unpack) / TRISC1 (Math) / TRISC2 (Pack) Tensix FPU engine for tt-auturbo.
// Compiled with -DTT_TRISC_INDEX=0,1,2; resident at [0x16E000, 0x17C000).
// Executes exact Blackhole 16-row strip MVMUL (BF16/BFP8/BFP4, LoFi..HiFi4, FP32/BF16 output).

#include <stddef.h>
#include <stdint.h>

#include "third_party/ckernel_ops.h"
#include "third_party/fw.h"
#include "auturbo_fw_abi.h"
#include "auturbo_math.h"

#if TT_TRISC_INDEX == 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "kernels_auturbo_sfpu.inc"
#include "sfpu_custom_dispatch_gen.h"
#pragma GCC diagnostic pop
#endif

#ifndef STALL_SYNC
#define STALL_SYNC (1 << 1)
#endif
#ifndef STALL_CFG
#define STALL_CFG (1 << 7)
#endif
#ifndef WAIT_UNPACK1
#define WAIT_UNPACK1 (1 << 2)
#endif

static_assert(TT_TRISC_INDEX < 3u, "TT_TRISC_INDEX must be 0, 1, or 2");

namespace {

static inline volatile AuturboTriscMailbox &mailbox() {
    return *(volatile AuturboTriscMailbox *)AT_TRISC_MAILBOX(TT_TRISC_INDEX);
}

static inline volatile AuturboMmDiag &diag() {
    return *(volatile AuturboMmDiag *)AT_MM_DIAG_ADDR;
}

static inline uint32_t read_csr_7c0() {
    uint32_t v = 0u;
    __asm__ volatile("csrr %0, 0x7c0" : "=r"(v));
    return v;
}

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

static inline AuturboStripDesc load_strip_desc() {
    AuturboStripDesc out;
    FENCE();
    const auto *src = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst = (uint32_t *)&out;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    return out;
}

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if TT_TRISC_INDEX == 1
    TTI_SETC16(12u, 0x0000u); // AddrMod0: nop
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(15u, 0x0800u); // AddrMod3: SrcB += 8
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x8000u); // AddrMod4: SrcA stay, SrcB=0, fidelity += 1
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(18u, 0x8010u); // AddrMod6: SrcA += 16, SrcB=0, clear fidelity
    TTI_SETC16(34u, 0x8000u);
    TTI_SETC16(19u, 0x8080u); // AddrMod7: clear SrcA & SrcB, clear fidelity
    TTI_SETC16(35u, 0x8000u);
#elif TT_TRISC_INDEX == 2
    TTI_SETC16(37u, 0x0000u); // AddrMod0: nop
    TTI_SETC16(38u, 0x0004u); // AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0820u); // AddrMod2: clear source Y/carry and destination Y
    TTI_SETC16(40u, 0x0041u); // AddrMod3: source Y += 1, destination Y += 1
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
#endif
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
}

#if TT_TRISC_INDEX == 0

[[gnu::noinline, gnu::optimize("Os")]] static void strip_init_trisc0(uint32_t x_datums) {
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, AT_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, AT_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

[[gnu::noinline, gnu::optimize("O2")]] static void strip_unpack_one(uint32_t x_addr, uint32_t w_l1, uint32_t k_tiles,
                                                                     uint32_t x_tile_bytes, uint32_t w_fmt) {
    const uint32_t w_face_bytes = (w_fmt == AT_FMT_BF16) ? 512u : ((w_fmt == AT_FMT_BFP8) ? 272u : 144u);
    for (uint32_t kb = 0u; kb < k_tiles; kb += 256u) {
        const uint32_t kc = (k_tiles - kb < 256u) ? (k_tiles - kb) : 256u;
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
        if (k_tiles > 256u && w_fmt != AT_FMT_BF16) {
            set_dma_reg(((kc >> 2) << 16) | 64u);
            tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
        }
        set_base_pipelined(L1Base::Unpack0, w_l1 + kb * w_face_bytes);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t k0 = 0u; k0 < kc; k0 += 32u) {
            const uint32_t k_end = (kc - k0 < 32u) ? (kc - k0) : 32u;
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK1));
            set_base_pipelined(L1Base::Unpack1, x_addr + (kb + k0) * x_tile_bytes);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, 0u));
            for (uint32_t lk = 0u; lk < k_end; lk += 4u) {
                tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, (k0 + lk) >> 2));
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
}

static void run_strip_trisc0(const AuturboStripDesc &sd) {
    const uint32_t g8 = (sd.nt + 7u) >> 3;
    const uint32_t x_tile_bytes = g8 * 256u;
    const bool is_gu = (sd.sfpu_act == AT_ACT_SWIGLU_GU || sd.sfpu_act == AT_ACT_GEGLU_GU ||
                        sd.sfpu_act >= AT_ACT_CUSTOM_DUAL_BASE);
    const uint32_t slot_stride = is_gu ? (2u * sd.w_strip_bytes) : sd.w_strip_bytes;
    tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, g8 * 128u - 1u, 0u));

    for (uint32_t s = 0u; s < sd.n_strips; ++s) {
        diag().bc[0] = s;
        const uint32_t w_l1 = sd.w_base + s * slot_stride;
        strip_unpack_one(sd.x_addr, w_l1, sd.k_tiles, x_tile_bytes, sd.w_format);
        if (is_gu) {
            strip_unpack_one(sd.x_addr, w_l1 + sd.w_strip_bytes, sd.k_tiles, x_tile_bytes, sd.w_format);
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

#elif TT_TRISC_INDEX == 1

[[gnu::noinline, gnu::optimize("O2")]] static void strip_math_k_loop(uint32_t g8, uint32_t d_last, uint32_t k_tiles,
                                                                      uint32_t phases, bool use_quad_replay,
                                                                      uint32_t quad_insns) {
    const uint32_t nq = k_tiles >> 2;
    if (use_quad_replay) {
        const uint32_t replay_word = TT_OP_REPLAY(0u, quad_insns, 0u, 0u);
        for (uint32_t q = 0u; q < nq; ++q) {
            tensix_instruction(replay_word);
        }
        return;
    }
    for (uint32_t q = 0u; q < nq; ++q) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t ph = 0u; ph + 1u < phases; ++ph) {
                if (g8 > 1u) {
                    tensix_instruction(TT_OP_REPLAY(0u, g8 - 1u, 0u, 0u));
                }
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, d_last));
            }
            if (g8 > 1u) {
                tensix_instruction(TT_OP_REPLAY(0u, g8 - 1u, 0u, 0u));
            }
            const bool last_j = (j == 3u);
            tensix_instruction(TT_OP_MVMUL(last_j ? 3u : 2u, 0u, last_j ? 7u : 6u, d_last));
        }
    }
}

static void run_strip_trisc1(const AuturboStripDesc &sd) {
    const uint32_t g8 = (sd.nt + 7u) >> 3;
    const uint32_t d_last = (g8 - 1u) * 8u;
    const uint32_t b4 = g8 << 1;
    const uint32_t quad_insns = 4u * sd.phases * g8;
    const bool use_quad_replay = (quad_insns > 0u && quad_insns <= 32u);
    const bool is_gu = (sd.sfpu_act == AT_ACT_SWIGLU_GU || sd.sfpu_act == AT_ACT_GEGLU_GU ||
                        sd.sfpu_act >= AT_ACT_CUSTOM_DUAL_BASE);
    TTI_SETC16(1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (use_quad_replay) {
        tensix_instruction(TT_OP_REPLAY(0u, quad_insns, 0u, 1u));
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t ph = 0u; ph + 1u < sd.phases; ++ph) {
                for (uint32_t i = 0u; i + 1u < g8; ++i) {
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                }
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, d_last));
            }
            for (uint32_t i = 0u; i + 1u < g8; ++i) {
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            }
            const bool last_j = (j == 3u);
            tensix_instruction(TT_OP_MVMUL(last_j ? 3u : 2u, 0u, last_j ? 7u : 6u, d_last));
        }
    } else if (g8 > 1u) {
        const uint32_t cnt = g8 - 1u;
        tensix_instruction(TT_OP_REPLAY(0u, cnt, 0u, 1u));
        for (uint32_t i = 0u; i < cnt; ++i) {
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        }
    }

    if (sd.mode == AT_STRIP_MODE_ATTN_QK) {
        // Multi-strip Q @ K_blk^T kept live in DST half 0 (rows [0..n_strips*stride_rows)),
        // In-place 32-lane hardware SFPU scale -> row-max -> sub -> exp_neg -> row-sum.
        // DST half 1 rows [256..256+stride_rows) hold m_blk; [320..320+stride_rows) hold l_blk.
        const uint32_t stride_rows = g8 << 3;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, AT_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(AT_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, AT_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(AT_SEM_EMPTY));

        tensix_instruction(TT_OP_SETC16(1u, 0u));
        tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, 0u));
        tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, 1u));
        for (uint32_t s = 0u; s < sd.n_strips; ++s) {
            diag().bc[1] = s;
            tensix_instruction(TT_OP_SETC16(1u, s * stride_rows));
            strip_math_k_loop(g8, d_last, sd.k_tiles, sd.phases, use_quad_replay, quad_insns);
        }

        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_SETC16(1u, 0u);
        for (uint32_t b = 0u; b < b4; ++b) {
            at_sfpu_scale_rowmax_init(4u * b, 256u + 4u * b, sd.sfpu_scale_bits);
            for (uint32_t s = 1u; s < sd.n_strips; ++s) {
                at_sfpu_scale_rowmax_acc(s * stride_rows + 4u * b, 256u + 4u * b, sd.sfpu_scale_bits);
            }
            at_sfpu_sub_exp_rowsum_init(4u * b, 256u + 4u * b, 320u + 4u * b);
            for (uint32_t s = 1u; s < sd.n_strips; ++s) {
                at_sfpu_sub_exp_rowsum_acc(s * stride_rows + 4u * b, 256u + 4u * b, 320u + 4u * b);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(AT_SEM_FILLED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        TTI_SETC16(1u, 0u);
        return;
    }

    if (is_gu) {
        // Dual-DST fused Gate+Up -> 32-lane hardware SFPU SwiGLU/GeGLU in-place into DST half 0.
        for (uint32_t s = 0u; s < sd.n_strips; ++s) {
            diag().bc[1] = s;
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, AT_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(AT_SEM_EMPTY));
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, AT_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(AT_SEM_EMPTY));

            // Gate strip -> DST half 0 (rows 0..nt-1)
            tensix_instruction(TT_OP_SETC16(1u, 0u));
            tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, 0u));
            strip_math_k_loop(g8, d_last, sd.k_tiles, sd.phases, use_quad_replay, quad_insns);

            // Up strip -> DST half 1 (rows 256..256+nt-1)
            tensix_instruction(TT_OP_SETC16(1u, 256u));
            tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, 1u));
            strip_math_k_loop(g8, d_last, sd.k_tiles, sd.phases, use_quad_replay, quad_insns);

            // Hardware 32-lane SFPU: DST[0..nt-1] = act(DST[0..nt-1]) * DST[256..256+nt-1]
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            TTI_SETC16(1u, 0u);
            if (sd.sfpu_act == AT_ACT_SWIGLU_GU) {
                for (uint32_t b = 0u; b < b4; ++b) {
                    at_sfpu_swiglu(4u * b, 256u + 4u * b);
                }
            } else if (sd.sfpu_act == AT_ACT_GEGLU_GU) {
                for (uint32_t b = 0u; b < b4; ++b) {
                    at_sfpu_geglu(4u * b, 256u + 4u * b);
                }
            } else {
                for (uint32_t b = 0u; b < b4; ++b) {
                    AT_DISPATCH_CUSTOM_SFPU_DUAL(sd.sfpu_act, 4u * b, 256u + 4u * b);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(AT_SEM_FILLED));
        }
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        TTI_SETC16(1u, 0u);
        return;
    }

    for (uint32_t s = 0u; s < sd.n_strips; ++s) {
        diag().bc[1] = s;
        const uint32_t half = s & 1u;
        const uint32_t d_off = half ? 256u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, AT_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(AT_SEM_EMPTY));
        tensix_instruction(TT_OP_SETC16(1u, d_off));
        tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, half));
        strip_math_k_loop(g8, d_last, sd.k_tiles, sd.phases, use_quad_replay, quad_insns);
        if (sd.sfpu_act != AT_ACT_NONE || sd.sfpu_scale_bits != 0u) {
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            TTI_SETC16(1u, 0u);
            if (sd.sfpu_scale_bits != 0u) {
                for (uint32_t b = 0u; b < b4; ++b) at_sfpu_scale_inplace(d_off + 4u * b, sd.sfpu_scale_bits);
            }
            if (sd.sfpu_act == AT_ACT_GELU) {
                for (uint32_t b = 0u; b < b4; ++b) at_sfpu_gelu_tanh(d_off + 4u * b);
            } else if (sd.sfpu_act == AT_ACT_SILU) {
                for (uint32_t b = 0u; b < b4; ++b) at_sfpu_silu(d_off + 4u * b);
            } else if (sd.sfpu_act == AT_ACT_RELU) {
                for (uint32_t b = 0u; b < b4; ++b) at_sfpu_relu(d_off + 4u * b);
            } else if (sd.sfpu_act >= AT_ACT_CUSTOM_UNARY_BASE && sd.sfpu_act < AT_ACT_CUSTOM_DUAL_BASE) {
                for (uint32_t b = 0u; b < b4; ++b) {
                    AT_DISPATCH_CUSTOM_SFPU_UNARY(sd.sfpu_act, d_off + 4u * b);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        } else {
            tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_FPU));
        }
        tensix_instruction(TT_OP_SEMPOST(AT_SEM_FILLED));
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
    TTI_SETC16(1u, 0u);
}

#elif TT_TRISC_INDEX == 2

static void run_strip_trisc2(const AuturboStripDesc &sd) {
    const uint32_t g8 = (sd.nt + 7u) >> 3;
    const uint32_t b4 = g8 << 1;
    const bool out_bf16 = (sd.out_format == AT_FMT_BF16);
    const uint32_t strip_out_b = out_bf16 ? (g8 * 256u) : (g8 * 512u);

    TTI_SETC16(37u, 0u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADCXX(4u, 15u, 0u);

    const bool is_gu = (sd.sfpu_act == AT_ACT_SWIGLU_GU || sd.sfpu_act == AT_ACT_GEGLU_GU ||
                        sd.sfpu_act >= AT_ACT_CUSTOM_DUAL_BASE);
    if (sd.mode == AT_STRIP_MODE_ATTN_QK) {
        const uint32_t stride_rows = g8 << 3;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, AT_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(AT_SEM_FILLED));
        for (uint32_t s = 0u; s < sd.n_strips; ++s) {
            diag().bc[2] = s;
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, sd.out_addr + s * strip_out_b);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, s * stride_rows));
            for (uint32_t b = 0u; b + 1u < b4; ++b) {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            }
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        // Pack m_blk (DST row 256) and l_blk (DST row 320) to sd.aux_out_addr.
        const uint32_t aux_dst_rows[2] = {256u, 320u};
        for (uint32_t a = 0u; a < 2u; ++a) {
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, sd.aux_out_addr + a * strip_out_b);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, aux_dst_rows[a]));
            for (uint32_t b = 0u; b + 1u < b4; ++b) {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            }
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
        tensix_instruction(TT_OP_SEMPOST(AT_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMPOST(AT_SEM_EMPTY));
        wait_tensix(WAIT_PACK);
        return;
    }

    for (uint32_t s = 0u; s < sd.n_strips; ++s) {
        diag().bc[2] = s;
        const uint32_t dst_row = is_gu ? 0u : ((s & 1u) ? 256u : 0u);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, AT_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(AT_SEM_FILLED));
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, sd.out_addr + s * strip_out_b);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
        for (uint32_t b = 0u; b + 1u < b4; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
        tensix_instruction(TT_OP_SEMPOST(AT_SEM_EMPTY));
        if (is_gu) {
            tensix_instruction(TT_OP_SEMPOST(AT_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void trisc_main() {
    volatile AuturboTriscMailbox &box = mailbox();
    uint32_t ping_count = 0u;
    box.args[4] = AT_TRISC_ALIVE | TT_TRISC_INDEX;
    FENCE();
    uint32_t seen = box.done;
    for (;;) {
        FENCE();
        const uint32_t seq = box.seq;
        if (seq == seen) {
            continue;
        }
        const uint32_t cmd = box.cmd;
        if (cmd == AT_TRISC_CMD_PARK) {
            box.done = seq;
            FENCE();
            for (;;) {
                FENCE();
            }
        }
        uint32_t args[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            args[i] = box.args[i];
        }
        if (cmd == AT_TRISC_CMD_SETUP) {
            thread_setup();
            box.args[3] = 0x5E700000u | TT_TRISC_INDEX;
        } else if (cmd == AT_TRISC_CMD_PING) {
            ++ping_count;
            box.args[1] = read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK;
            box.args[2] = ping_count;
            box.args[3] = (args[0] ^ (0x50494E00u | TT_TRISC_INDEX)) + (TT_TRISC_INDEX + 1u);
#if TT_TRISC_INDEX == 0
        } else if (cmd == AT_TRISC_CMD_STRIP_INIT) {
            strip_init_trisc0(args[0]);
#endif
        } else if (cmd == AT_TRISC_CMD_STRIP_MM) {
            const AuturboStripDesc sd = load_strip_desc();
#if TT_TRISC_INDEX == 0
            run_strip_trisc0(sd);
#elif TT_TRISC_INDEX == 1
            run_strip_trisc1(sd);
#else
            run_strip_trisc2(sd);
#endif
        } else if (cmd == AT_TRISC_CMD_PACK_X) {
            // 4-CPU on-tile parallel [optional Pre-Norm] + FP32 -> x_tiled BF16 pack
            // (args: in_addr, x_tiled_addr, k_log|k_pad<<16, m_log|nt<<16; pre_norm & eps in AT_MM_DESC_ADDR[0..1])
            const uint32_t in_addr = args[0];
            const uint32_t xt_addr = args[1];
            const uint32_t k_log = args[2] & 0xFFFFu;
            const uint32_t k_pad = args[2] >> 16;
            const uint32_t m_log = args[3] & 0xFFFFu;
            const uint32_t nt = args[3] >> 16;
            const uint32_t pre_norm = PHYS_RD32(AT_MM_DESC_ADDR + 0u);
            const float norm_eps = q4_float(PHYS_RD32(AT_MM_DESC_ADDR + 4u));
            const uint32_t cpu = TT_TRISC_INDEX + 1u; // 1, 2, 3 (BRISC is 0)
            const uint32_t r0 = (cpu * m_log) / 4u;
            const uint32_t r1 = ((cpu + 1u) * m_log) / 4u;
            if (r1 > r0) {
                at_norm_pack_x_tiled_rows((const float *)in_addr, xt_addr, pre_norm, norm_eps,
                                          k_log, k_pad, nt, r0, r1);
                FENCE_L1();
            }
        } else if (cmd == AT_TRISC_CMD_PACK_ROW) {
            // Parallel 1-row [Pre-Norm] + BF16 pack into contiguous staging buffer.
            const float *row_in = (const float *)args[0];
            uint16_t *row_buf = (uint16_t *)args[1];
            const uint32_t k_log = args[2] & 0xFFFFu;
            const uint32_t k_pad = args[2] >> 16;
            const uint32_t pre_norm = args[3];
            const float norm_eps = q4_float(PHYS_RD32(AT_MM_DESC_ADDR + 0u));
            if (pre_norm == AT_NORM_LAYERNORM) {
                at_layernorm_pack_bf16(row_in, row_buf, k_log, norm_eps);
            } else if (pre_norm == AT_NORM_RMSNORM) {
                at_rmsnorm_pack_bf16(row_in, row_buf, k_log, norm_eps);
            } else if ((k_log & 1u) == 0u && ((uintptr_t(row_buf) & 3u) == 0u)) {
                auto *dst32 = reinterpret_cast<uint32_t *>(row_buf);
                for (uint32_t k = 0u; k < k_log; k += 2u) {
                    dst32[k >> 1] = uint32_t(at_pack_bf16(row_in[k])) | (uint32_t(at_pack_bf16(row_in[k + 1u])) << 16);
                }
            } else {
                for (uint32_t k = 0u; k < k_log; ++k) row_buf[k] = at_pack_bf16(row_in[k]);
            }
            for (uint32_t k = k_log; k < k_pad; ++k) row_buf[k] = 0u;
            FENCE_L1();
        }
        FENCE();
        box.done = seq;
        FENCE();
        seen = seq;
    }
}
