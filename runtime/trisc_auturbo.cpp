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

// Private Tier-3 4-CPU on-tile parallel worker commands (BRISC = cpu 0, TRISC0/1/2 = cpu 1..3).
#ifndef AT_MODEL_HAS_TIER3_ACT
#define AT_MODEL_HAS_TIER3_ACT 1u
#endif
#ifndef AT_TRISC_OP_MASK
#define AT_TRISC_OP_MASK 0xFFFFFFFFu
#endif
#ifndef AT_TRISC_L1_OP_MASK
#if AT_MODEL_HAS_TIER3_ACT
#define AT_TRISC_L1_OP_MASK 0u
#else
#define AT_TRISC_L1_OP_MASK 0xFFFFFFFFu
#endif
#endif
#ifndef AT_TRISC_CMD_T3_PACK_XT
#define AT_TRISC_CMD_T3_PACK_XT    8u
#define AT_TRISC_CMD_T3_SCATTER    9u
#define AT_TRISC_CMD_T3_POOL_MAX   10u
#define AT_TRISC_CMD_T3_ELTWISE    11u
#define AT_TRISC_CMD_T3_FA_WORK    12u
#endif

struct AtT3FaDesc {
    uint32_t src_addr;
    uint32_t dst_addr;
    uint32_t aux_addr;
    uint32_t mode; // 0=pack_k_head, 1=pack_v_head, 2=merge_pv, 3=split_k_acc
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t p4;
    uint32_t p5;
    uint32_t p6;
};

struct AtT3PackDesc {
    uint32_t x_addr;
    uint32_t w_in;
    uint32_t c_in;
    uint32_t k_padded;
    uint32_t k_valid_tiles;
    uint32_t wo0;
    uint32_t mb;
    uint32_t nt;
    uint32_t kh_count;
    uint32_t kr_base;
    uint32_t kw;
    uint32_t sw;
    uint32_t pw;
    uint32_t dw;
    uint32_t flags;
    uint32_t row_ptrs[16];
};

struct AtT3ScatterDesc {
    uint32_t src_addr;
    uint32_t dst_addr;
    uint32_t bias_addr;
    uint32_t res_addr;
    uint32_t g_s0;
    uint32_t step_strips;
    uint32_t mb;
    uint32_t nt;
    uint32_t c_out;
    uint32_t act_flags;
};

struct AtT3PoolMaxDesc {
    uint32_t vpool_addr;
    uint32_t out_row_addr;
    uint32_t w_in;
    uint32_t c_in;
    uint32_t c0;
    uint32_t cb;
    uint32_t wi_min;
    uint32_t n_wi;
    uint32_t wo_lo;
    uint32_t wo_hi;
    uint32_t kw;
    uint32_t sw;
    uint32_t pw;
    uint32_t nb;
    uint32_t flags;
    uint32_t row_ptrs[16];
};

struct AtT3EltDesc {
    uint32_t a_addr;
    uint32_t b_addr;
    uint32_t out_addr;
    uint32_t count;
    uint32_t c0;
    uint32_t c1;
    uint32_t kind;
    uint32_t flags;
};

static_assert(sizeof(AtT3PackDesc) <= 0x200u, "AtT3PackDesc exceeds MM_DESC");
static_assert(sizeof(AtT3ScatterDesc) <= 0x200u, "AtT3ScatterDesc exceeds MM_DESC");
static_assert(sizeof(AtT3PoolMaxDesc) <= 0x200u, "AtT3PoolMaxDesc exceeds MM_DESC");
static_assert(sizeof(AtT3EltDesc) <= 0x200u, "AtT3EltDesc exceeds MM_DESC");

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

#if AT_MODEL_HAS_TIER3_ACT

[[gnu::noinline, gnu::optimize("O2")]] static float t3_q4_silu(float x) {
    return q4_silu(x);
}

[[gnu::noinline, gnu::optimize("O2")]] static float t3_q4_sigmoid(float x) {
    return q4_sigmoid(x);
}

[[gnu::noinline, gnu::optimize("O2")]] static float t3_gelu_tanh(float x) {
    return at_gelu_tanh(x);
}

[[gnu::noinline, gnu::optimize("Os")]] static float t3_eval_gated(float va, float vb, uint32_t mode) {
    if (mode == 1u) return q4_mul(t3_q4_silu(va), vb);
    if (mode == 2u) return q4_mul(t3_gelu_tanh(va), vb);
    if (mode == 3u) return q4_mul(va, vb);
    if (mode == 4u) return q4_add(va, vb);
    if (mode == 5u) return (va > 0.0f) ? va : 0.0f;
    if (mode == 6u) return t3_q4_silu(va);
    if (mode == 7u) return t3_gelu_tanh(va);
    if (mode == AT_GATED_SIGMOID) return t3_q4_sigmoid(va);
    return va;
}

static inline float t3_apply_act(float x, uint32_t act) {
    if (act == AT_ACT_SILU) return t3_q4_silu(x);
    if (act == AT_ACT_RELU) return (x > 0.0f) ? x : 0.0f;
    if (act == AT_ACT_GELU) return t3_gelu_tanh(x);
    return x;
}

[[gnu::noinline, gnu::optimize("O2")]] static void t3_zero_tile_rows(
    uint32_t *df, uint32_t count, uint32_t stride_u32) {
    for (uint32_t i = 0u; i < count; ++i, df += stride_u32) {
        df[0] = 0u; df[1] = 0u; df[2] = 0u; df[3] = 0u;
        df[4] = 0u; df[5] = 0u; df[6] = 0u; df[7] = 0u;
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void t3_pack_small_cin_row(
    const AtT3PackDesc &d, uint32_t p0, uint32_t p1, int32_t wi_lo, uint32_t n_elem) {
    uint16_t sram_row[512];
    auto *xt16 = (uint16_t *)d.x_addr;
    const int32_t s_step = int32_t(d.sw * d.c_in);
    for (uint32_t r = 0u; r < d.kh_count; ++r) {
        const uint32_t row_ptr = d.row_ptrs[r];
        if (row_ptr == 0u) continue;
        const uint16_t *src16 = (const uint16_t *)row_ptr + uint32_t(wi_lo) * d.c_in;
        uint32_t idx = 0u;
        if ((uintptr_t(src16) & 3u) != 0u) {
            sram_row[0] = src16[0];
            idx = 1u;
        }
        const uint32_t pair_end = idx + ((n_elem - idx) & ~1u);
        const auto *s32 = (const uint32_t *)(src16 + idx);
        for (uint32_t w_i = 0u; idx < pair_end; idx += 2u, ++w_i) {
            const uint32_t w = s32[w_i];
            sram_row[idx] = uint16_t(w);
            sram_row[idx + 1u] = uint16_t(w >> 16);
        }
        if (idx < n_elem) {
            sram_row[idx] = src16[idx];
        }
        for (uint32_t kc = 0u; kc < d.kw; ++kc) {
            const uint32_t k_tap_base = ((d.kr_base + r) * d.kw + kc) * d.c_in;
            uint32_t ci = 0u;
            while (ci < d.c_in) {
                const uint32_t k = k_tap_base + ci;
                const uint32_t lane = k & 15u;
                const uint32_t take = (16u - lane < d.c_in - ci) ? (16u - lane) : (d.c_in - ci);
                uint16_t *dp_base = xt16 + ((k >> 4) * d.nt + p0) * 16u + lane;
                int32_t wi = int32_t((d.wo0 + p0) * d.sw + kc * d.dw) - int32_t(d.pw);
                int32_t s_off = (wi - wi_lo) * int32_t(d.c_in) + int32_t(ci);
                for (uint32_t p = p0; p < p1; ++p, dp_base += 16u, wi += int32_t(d.sw), s_off += s_step) {
                    if (wi < 0 || wi >= int32_t(d.w_in)) continue;
                    const uint16_t *sp = sram_row + s_off;
                    uint32_t j = 0u;
                    if ((lane & 1u) != 0u) {
                        dp_base[0] = sp[0];
                        j = 1u;
                    }
                    auto *dp32 = (uint32_t *)(dp_base + j);
                    for (; j + 1u < take; j += 2u) {
                        *dp32++ = uint32_t(sp[j]) | (uint32_t(sp[j + 1u]) << 16);
                    }
                    if (j < take) {
                        dp_base[j] = sp[j];
                    }
                }
                ci += take;
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void t3_pack_wi_reuse_rows(
    const AtT3PackDesc &d, uint32_t c_tiles, uint32_t p0, uint32_t p1) {
    auto *xt32 = (uint32_t *)d.x_addr;
    const uint32_t sw = d.sw;
    const uint32_t sw_shift = sw - 1u;
    const uint32_t nt8 = d.nt * 8u;
    const uint32_t c_u32 = c_tiles * 8u;
    const uint32_t c_nt8 = c_tiles * nt8;
    const uint32_t df_hit_step = sw * c_nt8 - 8u;
    const int32_t wi_min_raw = int32_t((d.wo0 + p0) * sw) - int32_t(d.pw);
    const int32_t wi_max_raw = int32_t((d.wo0 + p1 - 1u) * sw + d.kw - 1u) - int32_t(d.pw);
    const bool has_left_pad = (wi_min_raw < 0);
    const bool has_right_pad = (wi_max_raw >= int32_t(d.w_in));
    const int32_t wi_lo = has_left_pad ? 0 : wi_min_raw;
    const int32_t wi_hi = has_right_pad ? (int32_t(d.w_in) - 1) : wi_max_raw;
    const int32_t base_x0 = wi_lo + int32_t(d.pw) - int32_t(d.wo0 * sw);

    for (uint32_t r = 0u; r < d.kh_count; ++r) {
        const uint32_t row_ptr = d.row_ptrs[r];
        const uint32_t kt_kr = (d.kr_base + r) * d.kw * c_tiles;
        uint32_t *xt_kr = xt32 + kt_kr * nt8;
        if (row_ptr == 0u) {
            const uint32_t kw_ct = d.kw * c_tiles;
            for (uint32_t kt = 0u; kt < kw_ct; ++kt) {
                t3_zero_tile_rows(xt_kr + kt * nt8 + (p0 << 3), p1 - p0, 8u);
            }
            continue;
        }
        if (has_left_pad) {
            for (uint32_t p = p0; p < p1; ++p) {
                const int32_t w_base = int32_t((d.wo0 + p) * sw) - int32_t(d.pw);
                if (w_base >= 0) break;
                const uint32_t kc_lim = (uint32_t(-w_base) < d.kw) ? uint32_t(-w_base) : d.kw;
                for (uint32_t kc = 0u; kc < kc_lim; ++kc) {
                    t3_zero_tile_rows(xt_kr + kc * c_nt8 + (p << 3), c_tiles, nt8);
                }
            }
        }
        if (has_right_pad) {
            for (int32_t p = int32_t(p1) - 1; p >= int32_t(p0); --p) {
                const int32_t w_base = int32_t((d.wo0 + uint32_t(p)) * sw) - int32_t(d.pw);
                if (w_base + int32_t(d.kw) <= int32_t(d.w_in)) break;
                const uint32_t kc_start = (w_base < int32_t(d.w_in)) ? uint32_t(int32_t(d.w_in) - w_base) : 0u;
                for (uint32_t kc = kc_start; kc < d.kw; ++kc) {
                    t3_zero_tile_rows(xt_kr + kc * c_nt8 + (uint32_t(p) << 3), c_tiles, nt8);
                }
            }
        }
        if (wi_lo > wi_hi) continue;
        const auto *s32 = (const uint32_t *)row_ptr + uint32_t(wi_lo) * c_u32;
        int32_t base_x = base_x0;
        for (int32_t wi = wi_lo; wi <= wi_hi; ++wi, s32 += c_u32, ++base_x) {
            int32_t p_hi = base_x >> sw_shift;
            if (p_hi >= int32_t(p1)) p_hi = int32_t(p1) - 1;
            const int32_t num = base_x - int32_t(d.kw - 1u);
            int32_t p_lo = (num > 0) ? ((num + int32_t(sw_shift)) >> sw_shift) : 0;
            if (p_lo < int32_t(p0)) p_lo = int32_t(p0);
            if (p_lo > p_hi) continue;
            const uint32_t n_hits = uint32_t(p_hi - p_lo + 1);
            const uint32_t kc_init = uint32_t(base_x) - (uint32_t(p_hi) << sw_shift);
            uint32_t *df_ct0 = xt_kr + kc_init * c_nt8 + (uint32_t(p_hi) << 3);
            const uint32_t *sf = s32;
            for (uint32_t ct = 0u; ct < c_tiles; ++ct, sf += 8u, df_ct0 += nt8) {
                const uint32_t v0 = sf[0], v1 = sf[1], v2 = sf[2], v3 = sf[3];
                const uint32_t v4 = sf[4], v5 = sf[5], v6 = sf[6], v7 = sf[7];
                uint32_t *df = df_ct0;
                for (uint32_t j = 0u; j < n_hits; ++j, df += df_hit_step) {
                    df[0] = v0; df[1] = v1; df[2] = v2; df[3] = v3;
                    df[4] = v4; df[5] = v5; df[6] = v6; df[7] = v7;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void at_t3_pack_xt_worker(uint32_t cpu) {
    AtT3PackDesc d;
    FENCE();
    const auto *src_d = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst_d = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(AtT3PackDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    const uint32_t p0 = (cpu * d.mb) / 4u;
    const uint32_t p1 = ((cpu + 1u) * d.mb) / 4u;
    const bool in_dram = (d.flags & 1u) != 0u;
    const bool do_tail_zero = (d.flags & 2u) != 0u;
    const uint32_t k_tiles = d.k_padded >> 4;
    auto *xt32 = (uint32_t *)d.x_addr;
    auto *xt16 = (uint16_t *)d.x_addr;

    if ((d.c_in & 15u) == 0u && d.c_in > 0u) {
        const uint32_t c_tiles = d.c_in >> 4;
        if (p1 > p0) {
            if (in_dram && d.kh_count == 1u && d.kw == 1u && d.sw == 1u && d.pw == 0u &&
                d.row_ptrs[0] != 0u && (d.wo0 + d.mb <= d.w_in)) {
                const auto *row32 = (const uint32_t *)d.row_ptrs[0];
                const uint32_t pix_u32 = c_tiles * 8u;
                const uint32_t kt_kr = d.kr_base * c_tiles;
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint32_t *s_pix = row32 + (d.wo0 + p) * pix_u32;
                    for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                        const uint32_t *sf = s_pix + ct * 8u;
                        uint32_t *df = xt32 + ((kt_kr + ct) * d.nt + p) * 8u;
                        const uint32_t v0 = sf[0], v1 = sf[1], v2 = sf[2], v3 = sf[3];
                        const uint32_t v4 = sf[4], v5 = sf[5], v6 = sf[6], v7 = sf[7];
                        df[0] = v0; df[1] = v1; df[2] = v2; df[3] = v3;
                        df[4] = v4; df[5] = v5; df[6] = v6; df[7] = v7;
                    }
                }
            } else if (in_dram && d.dw == 1u && (d.sw == 1u || d.sw == 2u) &&
                       d.kw > d.sw && (p1 - p0) >= 2u) {
                t3_pack_wi_reuse_rows(d, c_tiles, p0, p1);
            } else {
                const uint32_t c_u32 = c_tiles * 8u;
                for (uint32_t r = 0u; r < d.kh_count; ++r) {
                    const uint32_t row_ptr = d.row_ptrs[r];
                    const uint32_t kt_kr = (d.kr_base + r) * d.kw * c_tiles;
                    if (row_ptr == 0u) {
                        const uint32_t kt_end = kt_kr + d.kw * c_tiles;
                        for (uint32_t kt = kt_kr; kt < kt_end; ++kt) {
                            t3_zero_tile_rows(xt32 + (kt * d.nt + p0) * 8u, p1 - p0, 8u);
                        }
                        continue;
                    }
                    for (uint32_t kc = 0u; kc < d.kw; ++kc) {
                        const uint32_t kt_tap0 = kt_kr + kc * c_tiles;
                        for (uint32_t p = p0; p < p1; ++p) {
                            const int32_t wi = int32_t((d.wo0 + p) * d.sw + kc * d.dw) - int32_t(d.pw);
                            if (wi < 0 || wi >= int32_t(d.w_in)) {
                                t3_zero_tile_rows(xt32 + (kt_tap0 * d.nt + p) * 8u, c_tiles, d.nt * 8u);
                            } else if (in_dram) {
                                const auto *s32 = (const uint32_t *)row_ptr + uint32_t(wi) * c_u32;
                                for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                                    const uint32_t *sf = s32 + ct * 8u;
                                    uint32_t *df = xt32 + ((kt_tap0 + ct) * d.nt + p) * 8u;
                                    const uint32_t v0 = sf[0], v1 = sf[1], v2 = sf[2], v3 = sf[3];
                                    const uint32_t v4 = sf[4], v5 = sf[5], v6 = sf[6], v7 = sf[7];
                                    df[0] = v0; df[1] = v1; df[2] = v2; df[3] = v3;
                                    df[4] = v4; df[5] = v5; df[6] = v6; df[7] = v7;
                                }
                            } else {
                                const float *sf0 = (const float *)row_ptr + uint32_t(wi) * d.c_in;
                                for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                                    const float *sf = sf0 + (ct << 4);
                                    uint32_t *df = xt32 + ((kt_tap0 + ct) * d.nt + p) * 8u;
                                    for (uint32_t w = 0u; w < 8u; ++w) {
                                        df[w] = uint32_t(at_pack_bf16(sf[w * 2u])) |
                                                (uint32_t(at_pack_bf16(sf[w * 2u + 1u])) << 16);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (do_tail_zero && d.k_valid_tiles < k_tiles) {
                for (uint32_t kt = d.k_valid_tiles; kt < k_tiles; ++kt) {
                    t3_zero_tile_rows(xt32 + (kt * d.nt + p0) * 8u, p1 - p0, 8u);
                }
            }
        }
        if (do_tail_zero && d.mb < d.nt) {
            const uint32_t kt0 = (cpu * k_tiles) / 4u;
            const uint32_t kt1 = ((cpu + 1u) * k_tiles) / 4u;
            for (uint32_t kt = kt0; kt < kt1; ++kt) {
                t3_zero_tile_rows(xt32 + (kt * d.nt + d.mb) * 8u, d.nt - d.mb, 8u);
            }
        }
        return;
    }

    if (do_tail_zero) {
        if (p1 > p0) {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                t3_zero_tile_rows(xt32 + (kt * d.nt + p0) * 8u, p1 - p0, 8u);
            }
        }
        if (d.mb < d.nt) {
            const uint32_t kt0 = (cpu * k_tiles) / 4u;
            const uint32_t kt1 = ((cpu + 1u) * k_tiles) / 4u;
            for (uint32_t kt = kt0; kt < kt1; ++kt) {
                t3_zero_tile_rows(xt32 + (kt * d.nt + d.mb) * 8u, d.nt - d.mb, 8u);
            }
        }
    }
    if (p1 <= p0) return;
    if (in_dram && d.c_in > 0u && d.kw > 0u) {
        int32_t wi_lo = int32_t((d.wo0 + p0) * d.sw) - int32_t(d.pw);
        if (wi_lo < 0) wi_lo = 0;
        int32_t wi_hi = int32_t((d.wo0 + p1 - 1u) * d.sw + (d.kw - 1u) * d.dw) - int32_t(d.pw);
        if (wi_hi >= int32_t(d.w_in)) wi_hi = int32_t(d.w_in) - 1;
        if (wi_lo > wi_hi) return;
        const uint32_t n_elem = uint32_t(wi_hi - wi_lo + 1) * d.c_in;
        if (n_elem <= 512u) {
            t3_pack_small_cin_row(d, p0, p1, wi_lo, n_elem);
            return;
        }
    }
    const bool cin_even = ((d.c_in & 1u) == 0u);
    for (uint32_t r = 0u; r < d.kh_count; ++r) {
        const uint32_t row_ptr = d.row_ptrs[r];
        if (row_ptr == 0u) continue;
        for (uint32_t kc = 0u; kc < d.kw; ++kc) {
            const uint32_t k_tap_base = ((d.kr_base + r) * d.kw + kc) * d.c_in;
            for (uint32_t p = p0; p < p1; ++p) {
                const int32_t wi = int32_t((d.wo0 + p) * d.sw + kc * d.dw) - int32_t(d.pw);
                if (wi < 0 || wi >= int32_t(d.w_in)) continue;
                if (in_dram) {
                    const uint16_t *s16 = (const uint16_t *)row_ptr + uint32_t(wi) * d.c_in;
                    if (cin_even && ((uintptr_t(s16) & 3u) == 0u)) {
                        const auto *s32 = (const uint32_t *)s16;
                        for (uint32_t ci = 0u; ci < d.c_in; ci += 2u) {
                            const uint32_t pair = s32[ci >> 1];
                            const uint32_t k0 = k_tap_base + ci;
                            const uint32_t k1 = k0 + 1u;
                            xt16[((k0 >> 4) * d.nt + p) * 16u + (k0 & 15u)] = uint16_t(pair);
                            xt16[((k1 >> 4) * d.nt + p) * 16u + (k1 & 15u)] = uint16_t(pair >> 16);
                        }
                    } else {
                        for (uint32_t ci = 0u; ci < d.c_in; ++ci) {
                            const uint32_t k = k_tap_base + ci;
                            xt16[((k >> 4) * d.nt + p) * 16u + (k & 15u)] = s16[ci];
                        }
                    }
                } else {
                    const float *sf = (const float *)row_ptr + uint32_t(wi) * d.c_in;
                    for (uint32_t ci = 0u; ci < d.c_in; ++ci) {
                        const uint32_t k = k_tap_base + ci;
                        xt16[((k >> 4) * d.nt + p) * 16u + (k & 15u)] = at_pack_bf16(sf[ci]);
                    }
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_scatter_worker(uint32_t cpu) {
    AtT3ScatterDesc d;
    FENCE();
    const auto *src_d = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst_d = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(AtT3ScatterDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    const uint32_t act = d.act_flags & 0xFFu;
    const bool use_hw_bf16 = (d.act_flags & (1u << 8)) != 0u;
    const bool out_dram = (d.act_flags & (1u << 9)) != 0u;
    const bool res_dram = (d.act_flags & (1u << 10)) != 0u;
    const bool hw_sfpu_act = (d.act_flags & (1u << 11)) != 0u;
    const bool res_l1 = (d.act_flags & (1u << 12)) != 0u;
    const bool post_res_act = (d.act_flags & (1u << 13)) != 0u;
    const bool cout_aligned16 = ((d.c_out & 15u) == 0u) && (d.c_out > 0u);
    const bool split_s = (d.mb < 4u) && (d.step_strips >= 4u) && cout_aligned16;

    const uint32_t s0 = split_s ? ((cpu * d.step_strips) / 4u) : 0u;
    const uint32_t s1 = split_s ? (((cpu + 1u) * d.step_strips) / 4u) : d.step_strips;
    const uint32_t p0 = split_s ? 0u : ((cpu * d.mb) / 4u);
    const uint32_t p1 = split_s ? d.mb : (((cpu + 1u) * d.mb) / 4u);
    if (s1 <= s0 || p1 <= p0) return;

    if (use_hw_bf16) {
        if (cout_aligned16 && ((d.dst_addr & 3u) == 0u)) {
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t c_base = (d.g_s0 + s) * 16u;
                const auto *so_s = (const uint32_t *)(d.src_addr + s * d.nt * 32u);
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint32_t *s32 = so_s + p * 8u;
                    auto *d32 = (uint32_t *)(d.dst_addr + (p * d.c_out + c_base) * 2u);
                    const uint32_t v0 = s32[0], v1 = s32[1], v2 = s32[2], v3 = s32[3];
                    const uint32_t v4 = s32[4], v5 = s32[5], v6 = s32[6], v7 = s32[7];
                    d32[0] = v0; d32[1] = v1; d32[2] = v2; d32[3] = v3;
                    d32[4] = v4; d32[5] = v5; d32[6] = v6; d32[7] = v7;
                }
            }
        } else {
            const auto *so16 = (const uint16_t *)d.src_addr;
            auto *out16 = (uint16_t *)d.dst_addr;
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t c_base = (d.g_s0 + s) * 16u;
                const uint32_t c_valid =
                    (c_base + 16u <= d.c_out) ? 16u : ((c_base < d.c_out) ? (d.c_out - c_base) : 0u);
                for (uint32_t p = p0; p < p1; ++p) {
                    const uint16_t *sr = so16 + (s * d.nt + p) * 16u;
                    uint16_t *dr = out16 + p * d.c_out + c_base;
                    for (uint32_t i = 0u; i < c_valid; ++i) dr[i] = sr[i];
                }
            }
        }
        return;
    }

    const auto *so32 = (const float *)d.src_addr;
    const float *bias_ptr = d.bias_addr ? (const float *)d.bias_addr : nullptr;
    const uint16_t *res16 = res_dram ? (const uint16_t *)d.res_addr : nullptr;
    const float *res32 = res_l1 ? (const float *)d.res_addr : nullptr;
    const bool do_act = (!hw_sfpu_act) && (act != AT_ACT_NONE);
    const bool pre_act = do_act && (!post_res_act);
    const bool post_act = do_act && post_res_act;
    float b_loc[16];

    for (uint32_t s = s0; s < s1; ++s) {
        const uint32_t c_base = (d.g_s0 + s) * 16u;
        const uint32_t c_valid =
            (c_base + 16u <= d.c_out) ? 16u : ((c_base < d.c_out) ? (d.c_out - c_base) : 0u);
        if (bias_ptr) {
            for (uint32_t i = 0u; i < c_valid; ++i) b_loc[i] = bias_ptr[c_base + i];
        }
        if (out_dram && cout_aligned16 && ((d.dst_addr & 3u) == 0u)) {
            const bool res16_aligned = res_dram && ((uintptr_t(res16) & 3u) == 0u);
            for (uint32_t p = p0; p < p1; ++p) {
                const float *sr = so32 + (s * d.nt + p) * 16u;
                const uint32_t pix_off = p * d.c_out + c_base;
                auto *d32 = (uint32_t *)(d.dst_addr + pix_off * 2u);
                const uint32_t *r32p = res16_aligned ? (const uint32_t *)(res16 + pix_off) : nullptr;
                for (uint32_t i = 0u; i < 16u; i += 2u) {
                    float v0 = sr[i], v1 = sr[i + 1u];
                    if (bias_ptr) { v0 = q4_add(v0, b_loc[i]); v1 = q4_add(v1, b_loc[i + 1u]); }
                    if (pre_act) { v0 = t3_apply_act(v0, act); v1 = t3_apply_act(v1, act); }
                    if (r32p) {
                        const uint32_t rp = r32p[i >> 1];
                        v0 = q4_add(v0, at_bf16_to_f32(uint16_t(rp)));
                        v1 = q4_add(v1, at_bf16_to_f32(uint16_t(rp >> 16)));
                    } else if (res_dram) {
                        v0 = q4_add(v0, at_bf16_to_f32(res16[pix_off + i]));
                        v1 = q4_add(v1, at_bf16_to_f32(res16[pix_off + i + 1u]));
                    } else if (res32) {
                        v0 = q4_add(v0, res32[pix_off + i]);
                        v1 = q4_add(v1, res32[pix_off + i + 1u]);
                    }
                    if (post_act) { v0 = t3_apply_act(v0, act); v1 = t3_apply_act(v1, act); }
                    d32[i >> 1] = uint32_t(at_bh_pack_bf16(v0)) | (uint32_t(at_bh_pack_bf16(v1)) << 16);
                }
            }
        } else {
            auto *out16 = out_dram ? (uint16_t *)d.dst_addr : nullptr;
            auto *out32 = (!out_dram) ? (float *)d.dst_addr : nullptr;
            for (uint32_t p = p0; p < p1; ++p) {
                const float *sr = so32 + (s * d.nt + p) * 16u;
                const uint32_t pix_off = p * d.c_out + c_base;
                for (uint32_t i = 0u; i < c_valid; ++i) {
                    float v = sr[i];
                    if (bias_ptr) v = q4_add(v, b_loc[i]);
                    if (pre_act) v = t3_apply_act(v, act);
                    if (res_dram) v = q4_add(v, at_bf16_to_f32(res16[pix_off + i]));
                    else if (res32) v = q4_add(v, res32[pix_off + i]);
                    if (post_act) v = t3_apply_act(v, act);
                    if (out_dram) out16[pix_off + i] = at_bh_pack_bf16(v);
                    else out32[pix_off + i] = v;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void at_t3_pool_max_worker(uint32_t cpu) {
    AtT3PoolMaxDesc d;
    FENCE();
    const auto *src_d = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst_d = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(AtT3PoolMaxDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    const uint32_t n_pairs = d.cb >> 1;
    const uint32_t j0 = (cpu * n_pairs) / 4u;
    const uint32_t j1 = ((cpu + 1u) * n_pairs) / 4u;
    const uint32_t my_pairs = j1 - j0;
    if (my_pairs == 0u || my_pairs > 128u) return;

    int32_t acc[256];
    const bool first_batch = (d.flags & 1u) != 0u;
    const bool last_batch = (d.flags & 2u) != 0u;
    const bool valid_h = (d.flags & 4u) != 0u;

    const auto bf16_ord = [](uint32_t b) -> int32_t {
        return (b & 0x8000u) ? -int32_t(b & 0x7FFFu) : int32_t(b);
    };
    const auto ord_to_bh_bf16 = [](int32_t k) -> uint32_t {
        const uint32_t mag = (k < 0) ? uint32_t(-k) : uint32_t(k);
        if (mag < 0x80u) return 0u;
        return (k < 0) ? (0x8000u | mag) : mag;
    };

    if (d.nb > 0u && d.n_wi > 0u) {
        for (uint32_t iw = 0u; iw < d.n_wi; ++iw) {
            const uint32_t wi = d.wi_min + iw;
            auto *vp32 = (uint32_t *)(d.vpool_addr + iw * d.cb * 2u) + j0;
            if (first_batch) {
                const uint32_t n2 = my_pairs << 1;
                for (uint32_t k = 0u; k < n2; ++k) acc[k] = -32768;
            } else {
                for (uint32_t j = 0u; j < my_pairs; ++j) {
                    const uint32_t w = vp32[j];
                    acc[2u * j] = int32_t(int16_t(w & 0xFFFFu));
                    acc[2u * j + 1u] = int32_t(int16_t(w >> 16));
                }
            }
            const uint32_t col_off_b = (wi * d.c_in + d.c0) * 2u;
            for (uint32_t b = 0u; b < d.nb; ++b) {
                const auto *sp32 = (const uint32_t *)(d.row_ptrs[b] + col_off_b) + j0;
                for (uint32_t j = 0u; j < my_pairs; ++j) {
                    const uint32_t w = sp32[j];
                    const int32_t a0 = bf16_ord(w & 0xFFFFu);
                    const int32_t a1 = bf16_ord(w >> 16);
                    if (a0 > acc[2u * j]) acc[2u * j] = a0;
                    if (a1 > acc[2u * j + 1u]) acc[2u * j + 1u] = a1;
                }
            }
            for (uint32_t j = 0u; j < my_pairs; ++j) {
                vp32[j] = uint32_t(uint16_t(int16_t(acc[2u * j]))) |
                          (uint32_t(uint16_t(int16_t(acc[2u * j + 1u]))) << 16);
            }
        }
    }

    if (last_batch) {
        for (uint32_t wo = d.wo_lo; wo < d.wo_hi; ++wo) {
            auto *dp32 = (uint32_t *)(d.out_row_addr + wo * d.c_in * 2u) + j0;
            const int32_t x_lo = int32_t(wo * d.sw) - int32_t(d.pw);
            const int32_t cx0 = (x_lo > 0) ? x_lo : 0;
            const int32_t cx1 = (x_lo + int32_t(d.kw) < int32_t(d.w_in)) ? (x_lo + int32_t(d.kw)) : int32_t(d.w_in);
            if (!valid_h || cx1 <= cx0) {
                for (uint32_t j = 0u; j < my_pairs; ++j) dp32[j] = 0u;
                continue;
            }
            const auto *vp0 = (const uint32_t *)(d.vpool_addr + (uint32_t(cx0) - d.wi_min) * d.cb * 2u) + j0;
            for (uint32_t j = 0u; j < my_pairs; ++j) {
                const uint32_t w = vp0[j];
                acc[2u * j] = int32_t(int16_t(w & 0xFFFFu));
                acc[2u * j + 1u] = int32_t(int16_t(w >> 16));
            }
            for (int32_t wi = cx0 + 1; wi < cx1; ++wi) {
                const auto *vp = (const uint32_t *)(d.vpool_addr + (uint32_t(wi) - d.wi_min) * d.cb * 2u) + j0;
                for (uint32_t j = 0u; j < my_pairs; ++j) {
                    const uint32_t w = vp[j];
                    const int32_t a0 = int32_t(int16_t(w & 0xFFFFu));
                    const int32_t a1 = int32_t(int16_t(w >> 16));
                    if (a0 > acc[2u * j]) acc[2u * j] = a0;
                    if (a1 > acc[2u * j + 1u]) acc[2u * j + 1u] = a1;
                }
            }
            for (uint32_t j = 0u; j < my_pairs; ++j) {
                dp32[j] = ord_to_bh_bf16(acc[2u * j]) | (ord_to_bh_bf16(acc[2u * j + 1u]) << 16);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_softmax_sram(
    uint32_t a_addr, uint32_t out_addr, uint32_t c_out, uint32_t p0, uint32_t p1) {
    if (p1 <= p0 || c_out == 0u || c_out > 256u) return;
    float row_sram[256];
    const auto *a16 = (const uint16_t *)a_addr;
    auto *o16 = (uint16_t *)out_addr;
    for (uint32_t p = p0; p < p1; ++p) {
        const uint16_t *src = a16 + p * c_out;
        float mx = -3.40282347e+38f;
        uint32_t c = 0u;
        if ((uintptr_t(src) & 3u) != 0u) {
            const float v = at_bf16_to_f32(src[0]);
            row_sram[0] = v;
            if (v > mx) mx = v;
            c = 1u;
        }
        const uint32_t c_pair_end = c + ((c_out - c) & ~1u);
        const auto *s32 = (const uint32_t *)(src + c);
        for (uint32_t i = 0u; c < c_pair_end; c += 2u, ++i) {
            const uint32_t w = s32[i];
            const float v0 = at_bf16_to_f32(uint16_t(w));
            const float v1 = at_bf16_to_f32(uint16_t(w >> 16));
            row_sram[c] = v0;
            row_sram[c + 1u] = v1;
            if (v0 > mx) mx = v0;
            if (v1 > mx) mx = v1;
        }
        if (c < c_out) {
            const float v = at_bf16_to_f32(src[c]);
            row_sram[c] = v;
            if (v > mx) mx = v;
        }

        float sum = 0.0f;
        for (uint32_t i = 0u; i < c_out; ++i) {
            const float e = q4_exp(q4_sub(row_sram[i], mx));
            row_sram[i] = e;
            sum = q4_add(sum, e);
        }
        const float inv_s = q4_recip(sum);

        uint16_t *dst = o16 + p * c_out;
        uint32_t d = 0u;
        if ((uintptr_t(dst) & 3u) != 0u) {
            dst[0] = at_bh_pack_bf16(q4_mul(row_sram[0], inv_s));
            d = 1u;
        }
        const uint32_t d_pair_end = d + ((c_out - d) & ~1u);
        auto *d32 = (uint32_t *)(dst + d);
        for (uint32_t i = 0u; d < d_pair_end; d += 2u, ++i) {
            const uint32_t b0 = at_bh_pack_bf16(q4_mul(row_sram[d], inv_s));
            const uint32_t b1 = at_bh_pack_bf16(q4_mul(row_sram[d + 1u], inv_s));
            d32[i] = b0 | (b1 << 16);
        }
        if (d < c_out) {
            dst[d] = at_bh_pack_bf16(q4_mul(row_sram[d], inv_s));
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_eltwise_worker(uint32_t cpu) {
    AtT3EltDesc d;
    FENCE();
    const auto *src_d = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst_d = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(AtT3EltDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    if (d.kind == 2u) {
        uint32_t p0 = 0u, p1 = 0u;
        if ((d.c0 & 1u) == 0u) {
            p0 = (cpu * d.count) / 4u;
            p1 = ((cpu + 1u) * d.count) / 4u;
        } else {
            const uint32_t n_p2 = (d.count + 1u) >> 1;
            p0 = ((cpu * n_p2) / 4u) << 1;
            p1 = (((cpu + 1u) * n_p2) / 4u) << 1;
            if (p0 > d.count) p0 = d.count;
            if (p1 > d.count) p1 = d.count;
        }
        t3_softmax_sram(d.a_addr, d.out_addr, d.c0, p0, p1);
        return;
    }
    if (d.kind == 0u) {
        const uint32_t c_out = d.c0 + d.c1;
        if ((d.c0 & 1u) == 0u && (d.c1 & 1u) == 0u &&
            ((d.a_addr & 3u) == 0u) && ((d.b_addr & 3u) == 0u) && ((d.out_addr & 3u) == 0u)) {
            const uint32_t p0 = (cpu * d.count) / 4u;
            const uint32_t p1 = ((cpu + 1u) * d.count) / 4u;
            const uint32_t n0 = d.c0 >> 1;
            const uint32_t n1 = d.c1 >> 1;
            const uint32_t nout = c_out >> 1;
            const auto *a32 = (const uint32_t *)d.a_addr;
            const auto *b32 = (const uint32_t *)d.b_addr;
            auto *o32 = (uint32_t *)d.out_addr;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint32_t *sa = a32 + p * n0;
                const uint32_t *sb = b32 + p * n1;
                uint32_t *do0 = o32 + p * nout;
                for (uint32_t i = 0u; i < n0; ++i) do0[i] = sa[i];
                uint32_t *do1 = do0 + n0;
                for (uint32_t i = 0u; i < n1; ++i) do1[i] = sb[i];
            }
        } else {
            const uint32_t n_p2 = (d.count + 1u) >> 1;
            const uint32_t p0 = ((cpu * n_p2) / 4u) << 1;
            uint32_t p1 = (((cpu + 1u) * n_p2) / 4u) << 1;
            if (p1 > d.count) p1 = d.count;
            const auto *a16 = (const uint16_t *)d.a_addr;
            const auto *b16 = (const uint16_t *)d.b_addr;
            auto *o16 = (uint16_t *)d.out_addr;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint16_t *sa = a16 + p * d.c0;
                const uint16_t *sb = b16 + p * d.c1;
                uint16_t *dp = o16 + p * c_out;
                for (uint32_t i = 0u; i < d.c0; ++i) dp[i] = sa[i];
                for (uint32_t i = 0u; i < d.c1; ++i) dp[d.c0 + i] = sb[i];
            }
        }
        return;
    }

    const uint32_t mode = (d.flags >> 8) & 0xFFu;
    const bool is_binary = (mode >= 1u && mode <= 4u) || (mode == AT_GATED_SUB);
    const uint32_t n_pairs = d.count >> 1;
    const uint32_t j0 = (cpu * n_pairs) / 4u;
    const uint32_t j1 = ((cpu + 1u) * n_pairs) / 4u;
    const auto *a32 = (const uint32_t *)d.a_addr;
    const auto *b32 = is_binary ? (const uint32_t *)d.b_addr : nullptr;
    auto *o32 = (uint32_t *)d.out_addr;
    if (mode == AT_GATED_SIGMOID) {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = t3_q4_sigmoid(at_bf16_to_f32(uint16_t(wa)));
            const float y1 = t3_q4_sigmoid(at_bf16_to_f32(uint16_t(wa >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_ADD) {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_add(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_add(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SUB) {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_sub(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_sub(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_MUL) {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SCALE) {
        const float sc = q4_float(d.c0);
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), sc);
            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), sc);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_ADD_CONST) {
        const float sc = q4_float(d.c0);
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = q4_add(at_bf16_to_f32(uint16_t(wa)), sc);
            const float y1 = q4_add(at_bf16_to_f32(uint16_t(wa >> 16)), sc);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SILU) {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = t3_q4_silu(at_bf16_to_f32(uint16_t(wa)));
            const float y1 = t3_q4_silu(at_bf16_to_f32(uint16_t(wa >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else {
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const uint32_t wb = b32 ? b32[j] : 0u;
            const float y0 = t3_eval_gated(at_bf16_to_f32(uint16_t(wa)),
                                           is_binary ? at_bf16_to_f32(uint16_t(wb)) : 0.0f, mode);
            const float y1 = t3_eval_gated(at_bf16_to_f32(uint16_t(wa >> 16)),
                                           is_binary ? at_bf16_to_f32(uint16_t(wb >> 16)) : 0.0f, mode);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    }
    if ((d.count & 1u) != 0u && cpu == 3u) {
        const uint32_t idx = d.count - 1u;
        const float va = at_bf16_to_f32(((const uint16_t *)d.a_addr)[idx]);
        const float vb = is_binary ? at_bf16_to_f32(((const uint16_t *)d.b_addr)[idx]) : 0.0f;
        ((uint16_t *)d.out_addr)[idx] = at_bh_pack_bf16(t3_eval_gated(va, vb, mode));
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_fa_work_worker(uint32_t cpu) {
    AtT3FaDesc d;
    FENCE();
    const auto *src_d = (const volatile uint32_t *)AT_MM_DESC_ADDR;
    auto *dst_d = (uint32_t *)&d;
    for (uint32_t i = 0u; i < sizeof(AtT3FaDesc) / 4u; ++i) {
        dst_d[i] = src_d[i];
    }
    if (d.mode == 0u) {
        // 4-CPU K-head pack (paired 32-bit stores): cpu owns strip ks = cpu (k_strips <= 4).
        const uint32_t k_valid = d.p0, k_strips = d.p1, kv_row_elems = d.p2;
        const uint32_t head_off = d.p3, dh = d.p4, dh_kt = d.p5;
        if (cpu >= k_strips) return;
        const uint32_t ks = cpu;
        auto *kw32 = (uint32_t *)(d.dst_addr + ks * dh_kt * 512u);
        const uint32_t kz = dh_kt * 128u;
        for (uint32_t w = 0u; w < kz; ++w) kw32[w] = 0u;
        const uint32_t n0 = ks * 16u;
        const uint32_t n1 = (n0 + 16u < k_valid) ? (n0 + 16u) : k_valid;
        uint32_t n = n0;
        const bool align32 = ((dh & 1u) == 0u) && (((d.src_addr + head_off * 2u) & 3u) == 0u) && ((kv_row_elems & 1u) == 0u);
        for (; n + 1u < n1; n += 2u) {
            const uint32_t pair = (n - n0) >> 1;
            const auto *r0 = (const uint16_t *)(d.src_addr + (n * kv_row_elems + head_off) * 2u);
            const auto *r1 = (const uint16_t *)(d.src_addr + ((n + 1u) * kv_row_elems + head_off) * 2u);
            if (align32) {
                const auto *r0_32 = reinterpret_cast<const uint32_t *>(r0);
                const auto *r1_32 = reinterpret_cast<const uint32_t *>(r1);
                for (uint32_t dd = 0u; dd < dh; dd += 2u) {
                    const uint32_t w0 = r0_32[dd >> 1];
                    const uint32_t w1 = r1_32[dd >> 1];
                    const uint32_t base_w = ((dd >> 4) << 7) + ((dd & 15u) << 3) + pair;
                    kw32[base_w] = (w0 & 0xFFFFu) | ((w1 & 0xFFFFu) << 16);
                    kw32[base_w + 8u] = (w0 >> 16) | (w1 & 0xFFFF0000u);
                }
            } else {
                for (uint32_t dd = 0u; dd < dh; ++dd) {
                    kw32[((dd >> 4) << 7) + ((dd & 15u) << 3) + pair] = uint32_t(r0[dd]) | (uint32_t(r1[dd]) << 16);
                }
            }
        }
        if (n < n1) {
            auto *kw16 = (uint16_t *)(d.dst_addr + ks * dh_kt * 512u);
            const uint32_t n_loc = n - n0;
            const auto *r0 = (const uint16_t *)(d.src_addr + (n * kv_row_elems + head_off) * 2u);
            for (uint32_t dd = 0u; dd < dh; ++dd) {
                kw16[((dd >> 4) << 8) + ((dd & 15u) << 4) + n_loc] = r0[dd];
            }
        }
        return;
    }
    if (d.mode == 1u) {
        // 4-CPU V-head pack: cpu owns kt_v = cpu (0..3).
        const uint32_t k_valid = d.p0, d_strips = d.p1, kv_row_elems = d.p2;
        const uint32_t head_off = d.p3, dh = d.p4;
        const uint32_t kt_v = cpu;
        auto *vw32 = (uint32_t *)d.dst_addr;
        auto *vw16 = (uint16_t *)d.dst_addr;
        for (uint32_t ds = 0u; ds < d_strips; ++ds) {
            uint32_t *z = vw32 + ((ds * 4u + kt_v) << 7);
            for (uint32_t w = 0u; w < 128u; ++w) z[w] = 0u;
        }
        const uint32_t k0 = kt_v * 16u;
        if (k0 >= k_valid) return;
        const uint32_t k1 = (k0 + 16u < k_valid) ? (k0 + 16u) : k_valid;
        const uint32_t d_full_t = dh >> 4;
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t k_loc = k - k0;
            const auto *vr16 = (const uint16_t *)(d.src_addr + (k * kv_row_elems + head_off) * 2u);
            const auto *vr32 = reinterpret_cast<const uint32_t *>(vr16);
            for (uint32_t dt = 0u; dt < d_full_t; ++dt) {
                const uint32_t *sf = vr32 + dt * 8u;
                uint32_t *df = vw32 + (((dt * 4u + kt_v) << 7) + (k_loc << 3));
                for (uint32_t w = 0u; w < 8u; ++w) df[w] = sf[w];
            }
            for (uint32_t dd = d_full_t << 4; dd < dh; ++dd) {
                vw16[(((dd >> 4) * 4u + kt_v) << 8) + (k_loc << 4) + (dd & 15u)] = vr16[dd];
            }
        }
        return;
    }
    if (d.mode == 2u) {
        // 4-CPU online FlashAttention PV merge: cpu handles rows [r0, r1).
        const uint32_t bq = d.p0, bq_step = d.p1, nt = d.p2, d_pad = d.p3;
        const uint32_t dh = d.p4, ds0 = d.p5, ds_cnt = d.p6;
        const uint32_t r0 = (cpu * bq) >> 2;
        const uint32_t r1 = ((cpu + 1u) * bq) >> 2;
        const auto *pv_f32 = (const float *)d.src_addr;
        auto *oa = (float *)d.dst_addr;
        const auto *ml = (const float *)d.aux_addr;
        for (uint32_t r = r0; r < r1; ++r) {
            const float ar = ml[2u * bq_step + r];
            const float br = ml[3u * bq_step + r];
            for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
                const uint32_t d_base = (ds0 + ds) * 16u;
                const uint32_t dv = (d_base + 16u <= dh) ? 16u : (dh - d_base);
                const float *pvr = pv_f32 + (ds * nt + r) * 16u;
                float *oar = oa + r * d_pad + d_base;
                for (uint32_t i = 0u; i < dv; ++i) {
                    oar[i] = q4_fma(oar[i], ar, q4_mul(pvr[i], br));
                }
            }
        }
        return;
    }
    if (d.mode == 3u) {
        // 4-CPU split-K FP32 partial accumulation.
        const uint32_t n_f = d.p0;
        const uint32_t is_first = d.p1;
        const uint32_t i0 = (cpu * n_f) >> 2;
        const uint32_t i1 = ((cpu + 1u) * n_f) >> 2;
        const auto *pf = (const float *)d.src_addr;
        auto *acc = (float *)d.dst_addr;
        if (is_first) {
            for (uint32_t i = i0; i < i1; ++i) acc[i] = pf[i];
        } else {
            for (uint32_t i = i0; i < i1; ++i) acc[i] = q4_add(acc[i], pf[i]);
        }
        return;
    }
#if (AT_TRISC_OP_MASK & (1u << AT_KOP_GRID_SAMPLE)) != 0u
    if (d.mode == 4u) {
        // 4-CPU NCHW GridSample over pre-loaded 2-stripe input plane + grid stripe.
        const auto *p0 = (const uint16_t *)d.src_addr;
        const auto *p1 = (const uint16_t *)d.p0;
        const uint32_t rel0 = d.p1, in_rps = d.p2, h_in = d.p3, w_in = d.p4, g_run = d.p5;
        const uint32_t w_out_n = d.p6 & 0xFFFFu;
        const bool border_pad = ((d.p6 >> 16) & 1u) != 0u;
        const bool align_corners = ((d.p6 >> 17) & 1u) != 0u;
        const uint32_t r0 = (cpu * g_run) >> 2;
        const uint32_t r1 = ((cpu + 1u) * g_run) >> 2;
        const float max_x = float(w_in - 1u), max_y = float(h_in - 1u);
        const float fw = float(w_in), fh = float(h_in);
        for (uint32_t r = r0; r < r1; ++r) {
            const auto *g32 = ((const uint32_t *)d.aux_addr) + r * w_out_n;
            auto *o16 = ((uint16_t *)d.dst_addr) + r * w_out_n;
            for (uint32_t wo = 0u; wo < w_out_n; ++wo) {
                const uint32_t gp32 = g32[wo];
                const float gx = at_bf16_to_f32(uint16_t(gp32));
                const float gy = at_bf16_to_f32(uint16_t(gp32 >> 16));
                float ix = align_corners ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), max_x)
                                         : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), fw), 0.5f), 0.5f);
                float iy = align_corners ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), max_y)
                                         : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), fh), 0.5f), 0.5f);
                if (border_pad) {
                    if (ix < 0.0f) ix = 0.0f;
                    if (ix > max_x) ix = max_x;
                    if (iy < 0.0f) iy = 0.0f;
                    if (iy > max_y) iy = max_y;
                }
                int32_t x0 = at_f32_floor_to_i32(ix), y0 = at_f32_floor_to_i32(iy);
                int32_t x1 = x0 + 1, y1 = y0 + 1;
                const float wx = q4_sub(ix, float(x0)), wy = q4_sub(iy, float(y0));
                const float ox_w = q4_sub(1.0f, wx), oy_w = q4_sub(1.0f, wy);
                const float w00 = q4_mul(oy_w, ox_w), w01 = q4_mul(oy_w, wx);
                const float w10 = q4_mul(wy, ox_w), w11 = q4_mul(wy, wx);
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
                float acc = 0.0f;
                if (y0_ok && (x0_ok || x1_ok)) {
                    const uint32_t ry0 = rel0 + uint32_t(y0);
                    const uint16_t *r0p = (ry0 < in_rps) ? (p0 + ry0 * w_in) : (p1 + (ry0 - in_rps) * w_in);
                    if (x0_ok) acc = q4_fma(w00, at_bf16_to_f32(r0p[x0]), acc);
                    if (x1_ok) acc = q4_fma(w01, at_bf16_to_f32(r0p[x1]), acc);
                }
                if (y1_ok && (x0_ok || x1_ok)) {
                    const uint32_t ry1 = rel0 + uint32_t(y1);
                    const uint16_t *r1p = (ry1 < in_rps) ? (p0 + ry1 * w_in) : (p1 + (ry1 - in_rps) * w_in);
                    if (x0_ok) acc = q4_fma(w10, at_bf16_to_f32(r1p[x0]), acc);
                    if (x1_ok) acc = q4_fma(w11, at_bf16_to_f32(r1p[x1]), acc);
                }
                o16[wo] = at_bh_pack_bf16(acc);
            }
        }
    }
#endif
}
#endif // AT_MODEL_HAS_TIER3_ACT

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
#if (AT_TRISC_L1_OP_MASK & ((1u << AT_KOP_LINEAR_FUSED) | (1u << AT_KOP_NORM))) != 0u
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
#endif
        } else if (cmd == AT_TRISC_CMD_PACK_ROW) {
            // Parallel 1-row [Pre-Norm] + BF16 pack into contiguous staging buffer.
            const float *row_in = (const float *)args[0];
            uint16_t *row_buf = (uint16_t *)args[1];
            const uint32_t k_log = args[2] & 0xFFFFu;
            const uint32_t k_pad = args[2] >> 16;
            const uint32_t pre_norm = args[3];
            (void)pre_norm;
#if AT_TRISC_L1_OP_MASK != 0u
            const float norm_eps = q4_float(PHYS_RD32(AT_MM_DESC_ADDR + 0u));
            if (pre_norm == AT_NORM_LAYERNORM) {
                at_layernorm_pack_bf16(row_in, row_buf, k_log, norm_eps);
            } else if (pre_norm == AT_NORM_RMSNORM) {
                at_rmsnorm_pack_bf16(row_in, row_buf, k_log, norm_eps);
            } else
#endif
            if ((k_log & 1u) == 0u && ((uintptr_t(row_buf) & 3u) == 0u)) {
                auto *dst32 = reinterpret_cast<uint32_t *>(row_buf);
                for (uint32_t k = 0u; k < k_log; k += 2u) {
                    dst32[k >> 1] = uint32_t(at_pack_bf16(row_in[k])) | (uint32_t(at_pack_bf16(row_in[k + 1u])) << 16);
                }
            } else {
                for (uint32_t k = 0u; k < k_log; ++k) row_buf[k] = at_pack_bf16(row_in[k]);
            }
            for (uint32_t k = k_log; k < k_pad; ++k) row_buf[k] = 0u;
            FENCE_L1();
#if AT_MODEL_HAS_TIER3_ACT
        } else if (cmd == AT_TRISC_CMD_T3_PACK_XT) {
            at_t3_pack_xt_worker(TT_TRISC_INDEX + 1u);
            FENCE_L1();
#if (AT_TRISC_OP_MASK & (1u << AT_KOP_CONV2D_STREAM)) != 0u
        } else if (cmd == AT_TRISC_CMD_T3_SCATTER) {
            at_t3_scatter_worker(TT_TRISC_INDEX + 1u);
            FENCE_L1();
#endif
#if (AT_TRISC_OP_MASK & (1u << AT_KOP_POOL2D)) != 0u
        } else if (cmd == AT_TRISC_CMD_T3_POOL_MAX) {
            at_t3_pool_max_worker(TT_TRISC_INDEX + 1u);
            FENCE_L1();
#endif
#if (AT_TRISC_OP_MASK & ((1u << AT_KOP_GATED_ACT) | (1u << AT_KOP_CONCAT_C))) != 0u
        } else if (cmd == AT_TRISC_CMD_T3_ELTWISE) {
            at_t3_eltwise_worker(TT_TRISC_INDEX + 1u);
            FENCE_L1();
#endif
#if (AT_TRISC_OP_MASK & ((1u << AT_KOP_FLASH_ATTN) | (1u << AT_KOP_LINEAR_FUSED) | (1u << AT_KOP_GRID_SAMPLE))) != 0u
        } else if (cmd == AT_TRISC_CMD_T3_FA_WORK) {
            at_t3_fa_work_worker(TT_TRISC_INDEX + 1u);
            FENCE_L1();
#endif
#endif
        }
        FENCE();
        box.done = seq;
        FENCE();
        seen = seq;
    }
}
