// SPDX-License-Identifier: Apache-2.0
// Persistent bare-metal BRISC firmware for tt-auturbo on Blackhole p150.
// Executes an AT-Verify-approved model schedule (`model_schedule_gen.h`) in a
// single host command with zero host roundtrips between layers.
//
// Enforced Blackhole silicon invariants:
//   - Design (A) noc_reads_landed() on every NoC read path (0 U sites in check_reads.py).
//   - CSR 0x7c0 bits 3 + 18 (0x40008) + RISCV_IC_INVALIDATE boot preamble.
//   - Section D tp-register calibrated bounded waits + 64-byte fail slots + stack canary.
//   - Equal-trip 3-TRISC Tensix FPU MVMUL + bit-exact q4_math.h pre-norm / bias / act / residual.

#include <stdint.h>

#include "third_party/ckernel_ops.h"
#include "third_party/fw.h"
#include "third_party/tensix.h"
#include "auturbo_fw_abi.h"
#include "auturbo_math.h"
#include "model_schedule_gen.h"

#ifndef AT_MODEL_HAS_EXT_OPS
#define AT_MODEL_HAS_EXT_OPS 0u
#endif
#ifndef AT_MODEL_HAS_DRAM_EXT_OPS
#define AT_MODEL_HAS_DRAM_EXT_OPS 0u
#endif
#ifndef AT_MODEL_HAS_TIER3_ACT
#define AT_MODEL_HAS_TIER3_ACT 0u
#endif
#ifndef AT_MODEL_INPUT_IN_DRAM
#define AT_MODEL_INPUT_IN_DRAM 0u
#endif
#ifndef AT_MODEL_OUTPUT_IN_DRAM
#define AT_MODEL_OUTPUT_IN_DRAM 0u
#endif
#ifndef AT_MODEL_OP_MASK
#define AT_MODEL_OP_MASK 0xFFFFFFFFu
#endif
#ifndef AT_MODEL_L1_OP_MASK
#define AT_MODEL_L1_OP_MASK AT_MODEL_OP_MASK
#endif
#ifndef AT_MODEL_HAS_LINEAR_DRAM
#define AT_MODEL_HAS_LINEAR_DRAM AT_MODEL_HAS_DRAM_LAYERS
#endif
#ifndef AT_MODEL_ALL_DRAM_ACTS
#define AT_MODEL_ALL_DRAM_ACTS 0u
#endif
#ifndef AT_MODEL_HAS_2D_LINEAR
#define AT_MODEL_HAS_2D_LINEAR 1u
#endif
#ifndef AT_MODEL_HAS_SPLIT_K_LINEAR
#define AT_MODEL_HAS_SPLIT_K_LINEAR 1u
#endif
#ifndef AT_MODEL_HAS_FA_GRP_SPLIT
#define AT_MODEL_HAS_FA_GRP_SPLIT 1u
#endif
#ifndef AT_MODEL_HAS_FA_SPLIT2
#define AT_MODEL_HAS_FA_SPLIT2 1u
#endif
#ifndef AT_MODEL_HAS_FA_HEAD_LOCAL
#define AT_MODEL_HAS_FA_HEAD_LOCAL 1u
#endif
#ifndef AT_MODEL_HAS_FA_CAUSAL
#define AT_MODEL_HAS_FA_CAUSAL 1u
#endif
#ifndef AT_MODEL_ALL_FA_MCAST
#define AT_MODEL_ALL_FA_MCAST 0u
#endif
#ifndef AT_MODEL_HAS_GU_LINEAR
#define AT_MODEL_HAS_GU_LINEAR 1u
#endif
#ifndef AT_MODEL_HAS_MULTI_OUT_LINEAR
#define AT_MODEL_HAS_MULTI_OUT_LINEAR 1u
#endif
#ifndef AT_MODEL_HAS_CONCAT_M
#define AT_MODEL_HAS_CONCAT_M 1u
#endif
#ifndef AT_MODEL_HAS_ND_BCAST
#define AT_MODEL_HAS_ND_BCAST 1u
#endif

static constexpr bool at_has_op(uint32_t kop) {
    return ((AT_MODEL_OP_MASK >> kop) & 1u) != 0u;
}

static constexpr bool at_has_l1_op(uint32_t kop) {
    return ((AT_MODEL_L1_OP_MASK >> kop) & 1u) != 0u;
}

// On 100% L1-pinned models without DRAM layers, Tier-3 activations, or DRAM ext ops, NCRISC never
// issues NoC 0 DRAM reads and BRISC never issues NoC 1 DRAM writes, so BRISC runs writes/mcasts/atomics
// on NoC 0's 16-entry FIFO in forward (+X, +Y) direction from Tile 0 with zero wrap-around.
static constexpr bool AT_BRISC_USE_NOC0 =
    (AT_MODEL_HAS_DRAM_LAYERS == 0u) && (AT_MODEL_HAS_DRAM_EXT_OPS == 0u) && (AT_MODEL_HAS_TIER3_ACT == 0u);

static_assert(AT_FW_END == 0x018000u, "brisc.ld AT_FW_END");

#define NOC_READ_CMD_BUF     0u
#define NOC_WRITE_CMD_BUF    1u
#define NOC_ATOMIC_CMD_BUF   2u
#define NOC_MCAST_CMD_BUF    3u
#define NOC_MAX_BULK         16384u
#define NOC_WR_ACK_RECEIVED  (NOC_COUNTER_BASE + 1u * 4u)
#define NOC_RD_RESP_RECEIVED (NOC_COUNTER_BASE + 2u * 4u)

#ifndef WAIT_UNPACK1
#define WAIT_UNPACK1 (1 << 2)
#endif

enum : uint32_t { AT_FAM_MCAST, AT_FAM_TENSIX, AT_FAM_NOC_CMD, AT_FAM_NOC_ID, AT_FAM_CROSS, AT_FAMS };
#define AT_POLLS_BASE 0x80000000u
register uint32_t at_waits asm("tp");

static inline uint32_t fam_count(uint32_t fam) {
    return AT_POLLS_BASE >> (at_waits >> (5u * fam));
}

static bool at_reported;
static uint32_t at_fail_forced;
static uint32_t at_fail_detail[4];
static uint32_t q4_reads_issued;
static uint32_t at_cur_op;
static uint32_t at_cur_seq;
static uint32_t at_trisc_seq[3];
static uint32_t at_ncrisc_seq;
[[maybe_unused]] static bool at_common_cfg_done;
[[maybe_unused]] static bool at_strip_sems_ready;
[[maybe_unused]] static uint64_t at_strip_cfg_key;
[[maybe_unused]] static uint32_t at_fpu_dyn_tag;
[[maybe_unused]] static bool at_fpu_dyn_dirty;

static inline const volatile AuturboConfig *at_cfg() {
    return (const volatile AuturboConfig *)AT_CONFIG_ADDR;
}

static inline volatile AuturboStatus *at_status() {
    return (volatile AuturboStatus *)AT_STATUS_ADDR;
}

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * sizeof(uint32_t), value);
}

static inline uint32_t read_csr_7c0() {
    uint32_t v = 0u;
    __asm__ volatile("csrr %0, 0x7c0" : "=r"(v));
    return v;
}

static inline void noc_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(NOC0_BASE + offset, value);
}

static inline uint32_t noc_rd(uint32_t offset) {
    return PHYS_RD32(NOC0_BASE + offset);
}

[[maybe_unused]] static inline void noc1_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(AT_NOC1_BASE + offset, value);
}

[[maybe_unused]] static inline uint32_t noc1_rd(uint32_t offset) {
    return PHYS_RD32(AT_NOC1_BASE + offset);
}

// On Blackhole NoC 1, multicast rectangles swap (start, end) corners vs NoC 0.
[[maybe_unused]] static inline uint32_t noc0_rect_to_noc1(uint32_t rc) {
    return ((rc & 0xFFFu) << 12) | ((rc >> 12) & 0xFFFu);
}

[[gnu::always_inline]] static inline void noc_tx_wr(uint32_t offset, uint32_t value) {
    if constexpr (AT_BRISC_USE_NOC0) {
        noc_wr(offset, value);
    } else {
        noc1_wr(offset, value);
    }
}

[[gnu::always_inline]] static inline uint32_t noc_tx_rd(uint32_t offset) {
    if constexpr (AT_BRISC_USE_NOC0) {
        return noc_rd(offset);
    } else {
        return noc1_rd(offset);
    }
}

static inline uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

static inline void waypoint(uint32_t value) {
    PHYS_WR32(AT_WAYPOINT_ADDR, value);
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

#define AT_SITE(s) (0xBAD70000u | ((s) << 8))

[[noreturn, gnu::noinline]] static void wait_failed(uint32_t code, bool noc_ok);

[[noreturn, gnu::noinline, gnu::cold]] static void wait_timeout(uint32_t code, bool noc_ok, uint32_t fam) {
    at_fail_forced = fam_count(fam) == 1u ? 1u << fam : 0u;
    wait_failed(code, noc_ok);
}

#define AT_WAIT(ready, fam, code, noc_ok)                                                                              \
    do {                                                                                                               \
        uint32_t at_n_ = fam_count(fam);                                                                               \
        while (!(ready)) {                                                                                             \
            if (!--at_n_) [[unlikely]] {                                                                               \
                wait_timeout((code), (noc_ok), (fam));                                                                 \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

[[noreturn, gnu::noinline]] static void wait_failed(uint32_t code, bool noc_ok) {
    const uint32_t tile = at_cfg()->tile_idx;
    if ((code >> 16) == 0xBAD7u) {
        code |= (tile & 0xFFu);
    }
    if (!at_reported) {
        at_reported = true;
        const uint32_t slot = tile ? AT_FAIL_STAGE_ADDR : AT_FAIL_SLOTS_ADDR;
        PHYS_WR32(slot + 4u, wall_clock());
        PHYS_WR32(slot + 8u, at_cur_op);
        PHYS_WR32(slot + 12u, PHYS_RD32(AT_WAYPOINT_ADDR));
        PHYS_WR32(slot + 16u, at_cur_seq);
        PHYS_WR32(slot + 20u, at_fail_forced);
        for (uint32_t i = 0u; i < 4u; ++i) {
            PHYS_WR32(slot + 24u + 4u * i, at_fail_detail[i]);
        }
        FENCE_L1();
        PHYS_WR32(slot + 0u, code);
        PHYS_WR32(AT_ERROR_ADDR, code);
        PHYS_WR32(AT_WAYPOINT_ADDR, code);
        if (!tile) {
            at_status()->error_word = code;
        }
        FENCE_L1();
        const uint32_t wb = NOC_WRITE_CMD_BUF;
        if (tile && noc_ok && !noc_tx_rd(noc_cmd_offset(wb, NOC_CMD_CTRL))) {
            noc_tx_wr(noc_cmd_offset(wb, NOC_TARG_ADDR_LO), AT_FAIL_STAGE_ADDR);
            noc_tx_wr(noc_cmd_offset(wb, NOC_RET_ADDR_LO), AT_FAIL_SLOTS_ADDR + tile * AT_FAIL_SLOT_BYTES);
            noc_tx_wr(noc_cmd_offset(wb, NOC_RET_ADDR_MID), 0u);
            noc_tx_wr(noc_cmd_offset(wb, NOC_RET_ADDR_HI), at_cfg()->root_coord);
            noc_tx_wr(noc_cmd_offset(wb, NOC_PACKET_TAG), 0u);
            noc_tx_wr(noc_cmd_offset(wb, NOC_AT_LEN_BE), AT_FAIL_SLOT_BYTES);
            noc_tx_wr(noc_cmd_offset(wb, NOC_CMD_CTRL), 1u);
            while (noc_tx_rd(noc_cmd_offset(wb, NOC_CMD_CTRL))) {
            }
            noc_tx_wr(noc_cmd_offset(wb, NOC_TARG_ADDR_LO), AT_ERROR_ADDR);
            noc_tx_wr(noc_cmd_offset(wb, NOC_RET_ADDR_LO), AT_ERROR_ADDR);
            noc_tx_wr(noc_cmd_offset(wb, NOC_RET_ADDR_HI), at_cfg()->root_coord);
            noc_tx_wr(noc_cmd_offset(wb, NOC_AT_LEN_BE), 4u);
            noc_tx_wr(noc_cmd_offset(wb, NOC_CMD_CTRL), 1u);
        }
    }
    for (;;) {
        FENCE();
    }
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    AT_WAIT(!*done, AT_FAM_TENSIX, AT_SITE(0x01u), true);
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    AT_WAIT(*done, AT_FAM_TENSIX, AT_SITE(0x02u), true);
}

[[gnu::always_inline]] static inline void noc_wait_cmd_ready(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    AT_WAIT(!noc_rd(ctrl) && ((noc_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu),
            AT_FAM_NOC_CMD, AT_SITE(0x03u), false);
}

[[gnu::always_inline]] static inline void noc_trigger(uint32_t cmd_buf) {
    noc_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u);
}

[[gnu::always_inline]] static inline void noc_wait_cmd_accepted(uint32_t cmd_buf) {
    AT_WAIT(!noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)), AT_FAM_NOC_CMD, AT_SITE(0x04u), false);
}

[[maybe_unused, gnu::always_inline]] static inline void noc1_wait_cmd_ready(uint32_t cmd_buf) {
    // NoC 1 runs with NIU_CFG_0 bit 16 = 0 (DRAM/NoC1 separation invariant; 1-entry command buffer).
    AT_WAIT(!noc1_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)), AT_FAM_NOC_CMD, AT_SITE(0x03u), false);
}

[[maybe_unused, gnu::always_inline]] static inline void noc1_trigger(uint32_t cmd_buf) {
    noc1_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u);
}

[[maybe_unused, gnu::always_inline]] static inline void noc1_wait_cmd_accepted(uint32_t cmd_buf) {
    AT_WAIT(!noc1_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)), AT_FAM_NOC_CMD, AT_SITE(0x04u), false);
}

[[gnu::always_inline]] static inline void noc_tx_wait_cmd_ready(uint32_t cmd_buf) {
    if constexpr (AT_BRISC_USE_NOC0) {
        noc_wait_cmd_ready(cmd_buf);
    } else {
        noc1_wait_cmd_ready(cmd_buf);
    }
}

[[gnu::always_inline]] static inline void noc_tx_trigger(uint32_t cmd_buf) {
    if constexpr (AT_BRISC_USE_NOC0) {
        noc_trigger(cmd_buf);
    } else {
        noc1_trigger(cmd_buf);
    }
}

[[gnu::always_inline]] static inline void noc_tx_wait_cmd_accepted(uint32_t cmd_buf) {
    if constexpr (AT_BRISC_USE_NOC0) {
        noc_wait_cmd_accepted(cmd_buf);
    } else {
        noc1_wait_cmd_accepted(cmd_buf);
    }
}

static inline __attribute__((always_inline)) void noc_wait_outstanding_id(uint32_t id) {
    noc_wait_cmd_accepted(NOC_READ_CMD_BUF);
    AT_WAIT(!(noc_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t)) & 0xFFu),
            AT_FAM_NOC_ID, AT_SITE(0x05u), false);
}

static inline __attribute__((always_inline)) void noc_read_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr,
                                                                    uint32_t dst_addr, uint32_t size,
                                                                    uint32_t src_addr_hi = 0u) {
    noc_wait_cmd_ready(NOC_READ_CMD_BUF);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), src_addr_hi);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), id << 10);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_trigger(NOC_READ_CMD_BUF);
    noc_wait_cmd_accepted(NOC_READ_CMD_BUF);
    ++q4_reads_issued;
}

// Blackhole Design (A) global-landed NoC0 read guard: waits for NIU_MST_RD_RESP_RECEIVED.
[[gnu::always_inline]] static inline void noc_reads_landed(uint32_t site) {
    AT_WAIT(int32_t(noc_rd(NOC_RD_RESP_RECEIVED) - q4_reads_issued) >= 0, AT_FAM_NOC_ID, 0xBAD5F500u | site, false);
}

[[gnu::noinline]] static void at_noc_read(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size,
                                          uint32_t site) {
    q4_reads_issued = noc_rd(NOC_RD_RESP_RECEIVED);
    uint32_t done = 0u;
    while (done < size) {
        const uint32_t rest = size - done;
        const uint32_t chunk = rest <= NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        noc_read_async_id(0u, src_coord, src_addr + done, dst_addr + done, chunk);
        done += chunk;
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(site);
}

[[gnu::noinline, maybe_unused]] static void at_noc_read_pcie(uint32_t pcie_coord, uint64_t host_paddr, uint32_t dst_addr,
                                               uint32_t size, uint32_t site) {
    q4_reads_issued = noc_rd(NOC_RD_RESP_RECEIVED);
    uint32_t done = 0u;
    while (done < size) {
        const uint32_t rest = size - done;
        const uint32_t chunk = rest <= NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        const uint64_t src = host_paddr + done;
        noc_read_async_id(0u, pcie_coord, uint32_t(src), dst_addr + done, chunk, uint32_t(src >> 32));
        done += chunk;
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(site);
}

static uint32_t noc_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    uint32_t packets = 0u;
    for (uint32_t done = 0u; done < size; done += NOC_MAX_BULK) {
        const uint32_t rest = size - done;
        noc_tx_wait_cmd_ready(NOC_WRITE_CMD_BUF);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dst_addr + done);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc_tx_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK);
        noc_tx_trigger(NOC_WRITE_CMD_BUF);
        noc_tx_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
        ++packets;
    }
    return packets;
}

static inline uint32_t noc0_write_acks() {
    return noc_rd(NOC_WR_ACK_RECEIVED);
}

static inline uint32_t noc_write_acks() {
    return noc_tx_rd(NOC_WR_ACK_RECEIVED);
}

static void noc_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc_write_acks();
    const uint32_t expected = noc_write_async(dst_coord, dst_addr, src_addr, size);
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x06u), true);
}

// SYS-1419 tail-safe bulk 16 KiB NoC1 DRAM write (>=2 KiB, 64B aligned; tail chunk never drops below 2 KiB).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static uint32_t noc1_dram_write_async(
    uint32_t dst_coord, uint32_t dram_addr, uint32_t src_addr, uint32_t size) {
    uint32_t expected = 0u;
    uint32_t done = 0u;
    while (done < size) {
        const uint32_t rest = size - done;
        const uint32_t chunk = (rest <= NOC_MAX_BULK)
                                   ? rest
                                   : ((rest - NOC_MAX_BULK < 2048u) ? (NOC_MAX_BULK - 2048u) : NOC_MAX_BULK);
        noc1_wait_cmd_ready(NOC_WRITE_CMD_BUF);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dram_addr + done);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), chunk);
        noc1_trigger(NOC_WRITE_CMD_BUF);
        noc1_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
        ++expected;
        done += chunk;
    }
    return expected;
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void noc1_dram_write_sync(
    uint32_t dst_coord, uint32_t dram_addr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc1_rd(NOC_WR_ACK_RECEIVED);
    const uint32_t expected = noc1_dram_write_async(dst_coord, dram_addr, src_addr, size);
    AT_WAIT(noc1_rd(NOC_WR_ACK_RECEIVED) - base >= expected, AT_FAM_MCAST, AT_SITE(0x06u), true);
}

static void noc_write_pcie_sync(uint32_t pcie_coord, uint64_t host_paddr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc0_write_acks();
    uint32_t expected = 0u;
    for (uint32_t done = 0u; done < size; done += NOC_MAX_BULK) {
        const uint32_t rest = size - done;
        const uint32_t chunk = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        const uint64_t dst = host_paddr + done;
        noc_wait_cmd_ready(NOC_WRITE_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), uint32_t(dst));
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), uint32_t(dst >> 32));
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), pcie_coord);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), chunk);
        noc_trigger(NOC_WRITE_CMD_BUF);
        noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
        ++expected;
    }
    AT_WAIT(noc0_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x0Cu), true);
}

static void mcast_write_list(uint32_t dst, uint32_t src, uint32_t bytes,
                             const volatile uint32_t (*rects)[2], uint32_t rect_count, uint32_t fallback_tiles) {
    if (!rect_count) {
        const uint32_t base = noc_write_acks();
        uint32_t expected = 0u;
        for (uint32_t t = 1u; t < fallback_tiles; ++t) {
            expected += noc_write_async(PHYS_RD32(AT_COORDS_ADDR + 4u * t), dst, src, bytes);
        }
        AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x07u), true);
        return;
    }
    const uint32_t base = noc_write_acks();
    uint32_t expected = 0u;
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        const uint32_t chunk = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        for (uint32_t r = 0u; r < rect_count; ++r) {
            if (!rects[r][1]) continue;
            const uint32_t rect_coord = AT_BRISC_USE_NOC0 ? rects[r][0] : noc0_rect_to_noc1(rects[r][0]);
            noc_tx_wait_cmd_ready(NOC_MCAST_CMD_BUF);
            noc_tx_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_LO), src + done);
            noc_tx_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_LO), dst + done);
            noc_tx_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_HI), rect_coord);
            noc_tx_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_AT_LEN_BE), chunk);
            noc_tx_trigger(NOC_MCAST_CMD_BUF);
            noc_tx_wait_cmd_accepted(NOC_MCAST_CMD_BUF);
            expected += rects[r][1];
        }
    }
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x07u), true);
}

static void mcast_write(uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile AuturboConfig *c = at_cfg();
    mcast_write_list(dst, src, bytes, c->mcast_rects, c->mcast_count, c->num_tiles);
}

[[maybe_unused]] static void mcast_write_active(uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile AuturboConfig *c = at_cfg();
    mcast_write_list(dst, src, bytes, c->active_mcast_rects, c->active_mcast_count, c->active_tiles);
}

[[maybe_unused]] static void mcast_write_row(uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile AuturboConfig *c = at_cfg();
    if (c->row_tiles <= 1u) {
        return;
    }
    if (c->row_mcast_count > 0u) {
        mcast_write_list(dst, src, bytes, c->row_mcast_rects, c->row_mcast_count, 0u);
        return;
    }
    const uint32_t row_start = c->row * c->grid_cols;
    const uint32_t row_end = row_start + c->row_tiles;
    const uint32_t base = noc_write_acks();
    uint32_t expected = 0u;
    for (uint32_t t = row_start; t < row_end; ++t) {
        if (t == c->row_leader_tile) continue;
        expected += noc_write_async(PHYS_RD32(AT_COORDS_ADDR + 4u * t), dst, src, bytes);
    }
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x07u), true);
}

[[gnu::always_inline]] static inline void noc_tx_atomic_inc(uint32_t dst_coord, uint32_t dst_addr) {
    noc_tx_wait_cmd_ready(NOC_ATOMIC_CMD_BUF);
    noc_tx_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), dst_addr);
    noc_tx_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_HI), dst_coord);
    noc_tx_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((dst_addr >> 2) & 3u));
    noc_tx_trigger(NOC_ATOMIC_CMD_BUF);
    noc_tx_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF);
}

[[maybe_unused]] static void at_sync_row() {
    const volatile AuturboConfig *c = at_cfg();
    if (c->row_tiles <= 1u) {
        return;
    }
    if (c->tile_idx == c->row_leader_tile) {
        const uint32_t target = PHYS_RD32(AT_ROW_BARRIER_TGT) + (c->row_tiles - 1u);
        PHYS_WR32(AT_ROW_BARRIER_TGT, target);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_ROW_BARRIER_CNT) == target;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Du), true);
        const uint32_t next = PHYS_RD32(AT_ROW_STEP_GO) + 1u;
        PHYS_WR32(AT_ROW_STEP_GO, next);
        FENCE_L1();
        mcast_write_row(AT_ROW_STEP_GO, AT_ROW_STEP_GO, 4u);
    } else {
        noc_tx_atomic_inc(c->row_leader_coord, AT_ROW_BARRIER_CNT);
        const uint32_t next = PHYS_RD32(AT_ROW_STEP_SEQ) + 1u;
        PHYS_WR32(AT_ROW_STEP_SEQ, next);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_ROW_STEP_GO) == next;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Eu), true);
    }
}

[[maybe_unused]] static void mcast_write_pair(uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile AuturboConfig *c = at_cfg();
    if (c->pair_tiles <= 1u) {
        return;
    }
    if (c->pair_mcast_count > 0u) {
        mcast_write_list(dst, src, bytes, c->pair_mcast_rects, c->pair_mcast_count, 0u);
        return;
    }
    const uint32_t p_start = (c->row & ~1u) * c->grid_cols;
    const uint32_t p_end = p_start + c->pair_tiles;
    const uint32_t base = noc_write_acks();
    uint32_t expected = 0u;
    for (uint32_t t = p_start; t < p_end; ++t) {
        if (t == c->pair_leader_tile) continue;
        expected += noc_write_async(PHYS_RD32(AT_COORDS_ADDR + 4u * t), dst, src, bytes);
    }
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x07u), true);
}

[[maybe_unused]] static void at_sync_pair() {
    const volatile AuturboConfig *c = at_cfg();
    if (c->pair_tiles <= 1u) {
        return;
    }
    if (c->tile_idx == c->pair_leader_tile) {
        const uint32_t target = PHYS_RD32(AT_PAIR_BARRIER_TGT) + (c->pair_tiles - 1u);
        PHYS_WR32(AT_PAIR_BARRIER_TGT, target);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_PAIR_BARRIER_CNT) == target;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Du), true);
        const uint32_t next = PHYS_RD32(AT_PAIR_STEP_GO) + 1u;
        PHYS_WR32(AT_PAIR_STEP_GO, next);
        FENCE_L1();
        mcast_write_pair(AT_PAIR_STEP_GO, AT_PAIR_STEP_GO, 4u);
    } else {
        noc_tx_atomic_inc(c->pair_leader_coord, AT_PAIR_BARRIER_CNT);
        const uint32_t next = PHYS_RD32(AT_PAIR_STEP_SEQ) + 1u;
        PHYS_WR32(AT_PAIR_STEP_SEQ, next);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_PAIR_STEP_GO) == next;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Eu), true);
    }
}

static void at_sync_active() {
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (active <= 1u) {
        return;
    }
    const volatile AuturboConfig *c = at_cfg();
    const bool use_hier = (active >= 2u * c->grid_cols) && (c->active_rows > 1u) && (c->grid_cols > 1u);
    if (use_hier) {
        if (c->tile_idx == c->row_leader_tile) {
            if (c->row_tiles > 1u) {
                const uint32_t r_target = PHYS_RD32(AT_ROW_BARRIER_TGT) + (c->row_tiles - 1u);
                PHYS_WR32(AT_ROW_BARRIER_TGT, r_target);
                AT_WAIT(([&] {
                            FENCE();
                            return PHYS_RD32(AT_ROW_BARRIER_CNT) == r_target;
                        }()),
                        AT_FAM_CROSS, AT_SITE(0x0Du), true);
            }
            noc_tx_atomic_inc(c->root_coord, AT_COL_BARRIER_CNT);
            const uint32_t next = PHYS_RD32(AT_ACTIVE_STEP_SEQ) + 1u;
            PHYS_WR32(AT_ACTIVE_STEP_SEQ, next);
            AT_WAIT(([&] {
                        FENCE();
                        return PHYS_RD32(AT_ACTIVE_STEP_GO) == next;
                    }()),
                    AT_FAM_CROSS, AT_SITE(0x0Bu), true);
        } else if (!c->tile_idx) {
            // Tile 0 is never row 0's leader when grid_cols > 1; send non-blocking row arrival before waiting on col arrivals.
            noc_tx_atomic_inc(c->row_leader_coord, AT_ROW_BARRIER_CNT);
            const uint32_t c_target = PHYS_RD32(AT_COL_BARRIER_TGT) + c->active_rows;
            PHYS_WR32(AT_COL_BARRIER_TGT, c_target);
            AT_WAIT(([&] {
                        FENCE();
                        return PHYS_RD32(AT_COL_BARRIER_CNT) == c_target;
                    }()),
                    AT_FAM_CROSS, AT_SITE(0x0Au), true);
            const uint32_t next = PHYS_RD32(AT_ACTIVE_STEP_GO) + 1u;
            PHYS_WR32(AT_ACTIVE_STEP_GO, next);
            FENCE_L1();
            mcast_write_active(AT_ACTIVE_STEP_GO, AT_ACTIVE_STEP_GO, 4u);
        } else {
            noc_tx_atomic_inc(c->row_leader_coord, AT_ROW_BARRIER_CNT);
            const uint32_t next = PHYS_RD32(AT_ACTIVE_STEP_SEQ) + 1u;
            PHYS_WR32(AT_ACTIVE_STEP_SEQ, next);
            AT_WAIT(([&] {
                        FENCE();
                        return PHYS_RD32(AT_ACTIVE_STEP_GO) == next;
                    }()),
                    AT_FAM_CROSS, AT_SITE(0x0Bu), true);
        }
        return;
    }
    if (!c->tile_idx) {
        const uint32_t target = PHYS_RD32(AT_ACTIVE_BARRIER_TGT) + (active - 1u);
        PHYS_WR32(AT_ACTIVE_BARRIER_TGT, target);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_ACTIVE_BARRIER_CNT) == target;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Au), true);
        const uint32_t next = PHYS_RD32(AT_ACTIVE_STEP_GO) + 1u;
        PHYS_WR32(AT_ACTIVE_STEP_GO, next);
        FENCE_L1();
        mcast_write_active(AT_ACTIVE_STEP_GO, AT_ACTIVE_STEP_GO, 4u);
    } else {
        noc_tx_atomic_inc(c->root_coord, AT_ACTIVE_BARRIER_CNT);
        const uint32_t next = PHYS_RD32(AT_ACTIVE_STEP_SEQ) + 1u;
        PHYS_WR32(AT_ACTIVE_STEP_SEQ, next);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_ACTIVE_STEP_GO) == next;
                }()),
                AT_FAM_CROSS, AT_SITE(0x0Bu), true);
    }
}

static void at_sync() {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tiles = c->num_tiles;
    if (tiles <= 1u) {
        return;
    }
    if (!c->tile_idx) {
        const uint32_t target = PHYS_RD32(AT_BARRIER_TARGET_ADDR) + (tiles - 1u);
        PHYS_WR32(AT_BARRIER_TARGET_ADDR, target);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_BARRIER_COUNT_ADDR) == target;
                }()),
                AT_FAM_CROSS, AT_SITE(0x08u), true);
        const uint32_t next = PHYS_RD32(AT_STEP_GO_ADDR) + 1u;
        PHYS_WR32(AT_STEP_GO_ADDR, next);
        FENCE_L1();
        mcast_write(AT_STEP_GO_ADDR, AT_STEP_GO_ADDR, 4u);
    } else {
        noc_tx_atomic_inc(c->root_coord, AT_BARRIER_COUNT_ADDR);
        const uint32_t next = PHYS_RD32(AT_STEP_SEQ_ADDR) + 1u;
        PHYS_WR32(AT_STEP_SEQ_ADDR, next);
        AT_WAIT(([&] {
                    FENCE();
                    return PHYS_RD32(AT_STEP_GO_ADDR) == next;
                }()),
                AT_FAM_CROSS, AT_SITE(0x09u), true);
    }
}

static uint32_t trisc_issue4(uint32_t tr, uint32_t cmd, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_TRISC_MAILBOX(tr);
    box.cmd = cmd;
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    FENCE_L1();
    const uint32_t next = ++at_trisc_seq[tr];
    box.seq = next;
    FENCE_L1();
    return next;
}

static uint32_t trisc_issue(uint32_t tr, uint32_t cmd, uint32_t a0 = 0u) {
    return trisc_issue4(tr, cmd, a0, 0u, 0u, 0u);
}

static void trisc_wait(uint32_t tr, uint32_t seq) {
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_TRISC_MAILBOX(tr);
    at_fail_detail[0] = tr;
    at_fail_detail[1] = seq;
    AT_WAIT(([&] {
                FENCE();
                return box.done == seq;
            }()),
            AT_FAM_TENSIX, AT_SITE(0x10u), true);
    at_fail_detail[0] = at_fail_detail[1] = 0u;
    FENCE();
}

[[gnu::noinline]] static void trisc_boot_all() {
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        volatile uint32_t *m = (volatile uint32_t *)AT_TRISC_MAILBOX(tr);
        for (uint32_t i = 0u; i < sizeof(AuturboTriscMailbox) / 4u; ++i) {
            m[i] = 0u;
        }
        at_trisc_seq[tr] = 0u;
    }
    FENCE_L1();
    PHYS_WR32(0xFFB12228u, AT_TRISC0_ADDR);
    PHYS_WR32(0xFFB1222Cu, AT_TRISC1_ADDR);
    PHYS_WR32(0xFFB12230u, AT_TRISC2_ADDR);
    PHYS_WR32(0xFFB12234u, 7u);
    cfg(185u, 0xEu); // invalidate TRISC0/1/2 icaches
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(7u << 12));
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_TRISC_MAILBOX(tr);
        at_fail_detail[0] = tr;
        AT_WAIT(([&] {
                    FENCE();
                    return box.args[4] == (AT_TRISC_ALIVE | tr);
                }()),
                AT_FAM_TENSIX, AT_SITE(0x11u), true);
        at_fail_detail[0] = 0u;
    }
    uint32_t s[3];
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        s[tr] = trisc_issue(tr, AT_TRISC_CMD_SETUP);
    }
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        trisc_wait(tr, s[tr]);
    }
}

[[gnu::noinline]] static void trisc_park_all() {
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    uint32_t s[3];
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        s[tr] = trisc_issue(tr, AT_TRISC_CMD_PARK);
    }
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        trisc_wait(tr, s[tr]);
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) | (7u << 12));
    FENCE();
}

static uint32_t ncrisc_issue4(uint32_t cmd, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
    box.cmd = cmd;
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    FENCE_L1();
    const uint32_t next = ++at_ncrisc_seq;
    box.seq = next;
    FENCE_L1();
    return next;
}

[[maybe_unused]] static uint32_t ncrisc_issue5(uint32_t cmd, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4) {
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
    box.cmd = cmd;
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    box.args[4] = a4;
    FENCE_L1();
    const uint32_t next = ++at_ncrisc_seq;
    box.seq = next;
    FENCE_L1();
    return next;
}

static void ncrisc_wait(uint32_t seq) {
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
    at_fail_detail[0] = 4u;
    at_fail_detail[1] = seq;
    AT_WAIT(([&] {
                FENCE();
                return box.done == seq;
            }()),
            AT_FAM_TENSIX, AT_SITE(0x13u), true);
    at_fail_detail[0] = at_fail_detail[1] = 0u;
    FENCE();
}

[[gnu::noinline]] static void ncrisc_boot() {
    volatile uint32_t *m = (volatile uint32_t *)AT_NCRISC_MAILBOX_ADDR;
    for (uint32_t i = 0u; i < sizeof(AuturboTriscMailbox) / 4u; ++i) {
        m[i] = 0u;
    }
    at_ncrisc_seq = 0u;
    FENCE_L1();
    PHYS_WR32(0xFFB12238u, AT_NCRISC_ADDR);
    PHYS_WR32(0xFFB1223Cu, 1u);
    cfg(185u, 0x10u); // invalidate NCRISC icache
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(1u << 18));
    volatile AuturboTriscMailbox &box = *(volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
    AT_WAIT(([&] {
                FENCE();
                return box.args[4] == AT_NCRISC_ALIVE;
            }()),
            AT_FAM_TENSIX, AT_SITE(0x12u), true);
}

[[gnu::noinline]] static void ncrisc_park() {
    const uint32_t s = ncrisc_issue4(AT_NCRISC_CMD_PARK, 0u, 0u, 0u, 0u);
    ncrisc_wait(s);
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) | (1u << 18));
    FENCE();
}

[[gnu::noinline, maybe_unused]] static void strip_setup_tensix(
    uint32_t w_fmt, uint32_t g8, uint32_t k_tiles, bool out_bf16 = false, bool l1_acc = false) {
    const uint64_t key = uint64_t(w_fmt & 7u) | (uint64_t(g8 & 15u) << 3) | (uint64_t(k_tiles & 65535u) << 7) |
                         (uint64_t(out_bf16 ? 1u : 0u) << 23) | (uint64_t(l1_acc ? 1u : 0u) << 24) | (1ULL << 63);
    if (at_strip_cfg_key == key) {
        return;
    }
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t w_tr = (w_fmt != AT_FMT_BF16) ? 1u : 0u;
    if (!at_common_cfg_done) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
        cfg(0u, 0u);
        for (uint32_t reg = 180u; reg < 184u; ++reg) {
            cfg(reg, 0u);
        }
        cfg(2u, 0u);
        cfg(18u, 1u);
        cfg(68u, 0u);
        cfg(71u, 0u);
        cfg(13u, 0u);
        cfg(15u, 0u);
        cfg(20u, 0u);
        cfg(24u, 0x0000FFFFu);
        cfg(28u, 0x00000100u);
        cfg(50u, 0x00000100u);
        cfg(56u, 0x00100000u);
        cfg(59u, 0x00000100u);
        cfg(84u, 0x00400040u);
        cfg(92u, 0u);
        cfg(113u, 8u);
        cfg(120u, bf16);
        cfg(121u, 0x03u);
        at_common_cfg_done = true;
    }
    at_strip_cfg_key = key;
    cfg(1u, (w_fmt << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, out_bf16 ? 0x00000551u : 0x00000001u); // HW BF16 or FP32 pack output
    cfg(71u, l1_acc ? (1u << 19) : 0u);             // HW Pack_L1_Acc (FP32 accumulate in L1)
    cfg(12u, (out_bf16 ? 32u : 64u) << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (16u << 16) | 0x10u | w_fmt);
    // tile_y_dim=64, tile_z_dim=k_cfg/4 gives ch0_z_stride=1024 datums (4 faces)
    // and keeps first_datum + count <= 65536 per 256-tile sub-strip on Blackhole hardware.
    const uint32_t k_cfg = (k_tiles <= 256u) ? k_tiles : 256u;
    cfg(65u, (((w_fmt == AT_FMT_BF16 ? 180u : (k_cfg >> 2)) << 16) | 64u));
    cfg(72u, w_fmt | (w_tr << 8));
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, ((g8 * 128u) << 16) | 0x10u | bf16);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 112u * 4u);
    FENCE();
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, g8 * 128u - 1u, 0u));
}

[[gnu::noinline, maybe_unused]] static void run_strip_local(const AuturboStripDesc &sd) {
    const uint32_t g8 = (sd.nt + 7u) >> 3;
    const bool out_bf16 = ((sd.out_format & 0x7Fu) == AT_FMT_BF16);
    const bool l1_acc = ((sd.out_format & AT_FMT_L1_ACC_FLAG) != 0u);
    strip_setup_tensix(sd.w_format, g8, sd.k_tiles, out_bf16, l1_acc);
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const uint32_t *src = (const uint32_t *)&sd;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
    FENCE_L1();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, g8 * 128u));
        at_strip_sems_ready = true;
    }
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    if (sd.k_tiles > 256u || (sd.mode == AT_STRIP_MODE_ATTN_QK && out_bf16)) {
        at_strip_cfg_key = 0ULL;
    }
}

[[gnu::noinline, maybe_unused]] static void run_tilize_local(
    uint32_t src_addr, uint32_t dst_addr, uint32_t row_stride, uint32_t k_tiles, uint32_t nt) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    if (!at_common_cfg_done) {
        strip_setup_tensix(bf16, 1u, 4u, true);
    }
    const uint32_t shift_16b = (row_stride >> 4) & 0xFFFu;
    at_strip_cfg_key = 0ULL;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (1024u << 16) | 0x10u | bf16);
    cfg(65u, (1u << 16) | 1u);
    cfg(72u, bf16 | (2u << 4) | (1u << 9) | (shift_16b << 16));
    cfg(73u, 0x03u);
    cfg(86u, (1024u << 16) | 1024u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    AuturboStripDesc sd{};
    sd.x_addr = src_addr;
    sd.out_addr = dst_addr;
    sd.w_strip_bytes = row_stride;
    sd.k_tiles = k_tiles;
    sd.nt = nt;
    sd.mode = AT_STRIP_MODE_TILIZE;
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const uint32_t *src = (const uint32_t *)&sd;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
    FENCE_L1();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, 128u));
        at_strip_sems_ready = true;
    }
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

[[gnu::noinline, maybe_unused]] static void run_transpose16_local(
    uint32_t src_addr, uint32_t dst_addr, uint32_t d_strips, uint32_t k_strips, uint32_t dh_kt) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    if (!at_common_cfg_done) {
        strip_setup_tensix(bf16, 1u, 4u, true);
    }
    at_strip_cfg_key = 0ULL;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (1024u << 16) | 0x10u | bf16);
    cfg(65u, (1u << 16) | 1u);
    cfg(72u, bf16 | (1u << 8));
    cfg(73u, 0x03u);
    cfg(86u, (1024u << 16) | 1024u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    AuturboStripDesc sd{};
    sd.x_addr = src_addr;
    sd.out_addr = dst_addr;
    sd.k_tiles = d_strips;
    sd.n_strips = k_strips;
    sd.nt = dh_kt;
    sd.mode = AT_STRIP_MODE_TRANSPOSE16;
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const uint32_t *src = (const uint32_t *)&sd;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
    FENCE_L1();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, 128u));
        at_strip_sems_ready = true;
    }
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void run_axpby_local(
    uint32_t oa_addr, uint32_t pv_addr, uint32_t ab_addr, uint32_t out_addr,
    uint32_t n_strips, uint32_t nt, bool out_bf16) {
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    if (!at_common_cfg_done) {
        strip_setup_tensix(bf16, 1u, 4u, false);
    }
    const uint32_t g8 = (nt + 7u) >> 3;
    at_strip_cfg_key = 0ULL;
    cfg(1u, (fp32 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(56u, 0x00400000u); // UNP0 ch1 Ystride = 64 B (1 row of 16 FP32 datums)
    cfg(70u, out_bf16 ? 0x00000551u : 0x00000001u);
    cfg(71u, 0u);
    cfg(12u, (out_bf16 ? 32u : 64u) << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (1024u << 16) | 0x10u | fp32);
    cfg(65u, (1u << 16) | 1u);
    cfg(72u, fp32);
    cfg(73u, 0x03u | (1u << 4)); // Disable_zero_compress_cntx0/1 + Unpack_if_sel_cntx0 = 1 (unpack_to_dst!)
    cfg(86u, (1024u << 16) | 1024u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    AuturboStripDesc sd{};
    sd.x_addr = oa_addr;
    sd.w_base = pv_addr;
    sd.aux_out_addr = ab_addr;
    sd.out_addr = out_addr;
    sd.n_strips = n_strips;
    sd.nt = g8 << 3;
    sd.mode = AT_STRIP_MODE_AXPBY;
    sd.out_format = out_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const uint32_t *src = (const uint32_t *)&sd;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
    FENCE_L1();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, 128u));
        at_strip_sems_ready = true;
    }
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    cfg(56u, 0x00100000u);
    cfg(73u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 73u * 4u);
    FENCE();
}

[[gnu::noinline, maybe_unused]] static void run_softmax_local(
    uint32_t s_f32_addr, uint32_t p_bf16_addr, uint32_t ml_aux_addr,
    uint32_t k_strips, uint32_t nt, uint32_t scale_bits) {
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    if (!at_common_cfg_done) {
        strip_setup_tensix(bf16, 1u, 4u, false);
    }
    const uint32_t g8 = (nt + 7u) >> 3;
    at_strip_cfg_key = 0ULL;
    cfg(1u, (fp32 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(56u, 0x00400000u); // UNP0 ch1 Ystride = 64 B (1 row of 16 FP32 datums)
    cfg(70u, 0x00000551u); // HW BF16 pack for P_blk (TRISC2 switches to FP32 for m_blk/l_blk)
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (1024u << 16) | 0x10u | fp32);
    cfg(65u, (1u << 16) | 1u);
    cfg(72u, fp32);
    cfg(73u, 0x03u | (1u << 4)); // unpack_to_dst = 1
    cfg(86u, (1024u << 16) | 1024u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    AuturboStripDesc sd{};
    sd.x_addr = s_f32_addr;
    sd.out_addr = p_bf16_addr;
    sd.aux_out_addr = ml_aux_addr;
    sd.n_strips = k_strips;
    sd.nt = g8 << 3;
    sd.sfpu_scale_bits = scale_bits;
    sd.mode = AT_STRIP_MODE_SOFTMAX;
    sd.out_format = AT_FMT_BF16;
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const uint32_t *src = (const uint32_t *)&sd;
    for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) {
        dst[i] = src[i];
    }
    PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
    FENCE_L1();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, 128u));
        at_strip_sems_ready = true;
    }
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    cfg(56u, 0x00100000u);
    cfg(73u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 73u * 4u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void run_bf16_binop_local(
    uint32_t a_addr, uint32_t b_addr, uint32_t out_addr, uint32_t n_elems, uint32_t op) {
    // Blackhole HW UNP0(BF16->SrcA) -> MOVA2D(FP32 Dst) -> 32-lane SFPU -> PACR(HW BF16).
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    if (!at_common_cfg_done) {
        strip_setup_tensix(bf16, 1u, 4u, true);
    }
    at_strip_cfg_key = 0ULL;
    cfg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(70u, 0x00000551u);
    cfg(71u, 0u);
    cfg(12u, 32u << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (1024u << 16) | 0x10u | bf16);
    cfg(65u, (1u << 16) | 1u);
    cfg(72u, bf16);
    cfg(73u, 0x03u);
    cfg(86u, (1024u << 16) | 1024u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
    if (!at_strip_sems_ready) {
        trisc_wait(0u, trisc_issue(0u, AT_TRISC_CMD_STRIP_INIT, 128u));
        at_strip_sems_ready = true;
    }
    const auto launch = [&](uint32_t off_b, uint32_t n_chunks, uint32_t nt_c) {
        AuturboStripDesc sd{};
        sd.x_addr = a_addr + off_b;
        sd.w_base = b_addr ? (b_addr + off_b) : 0u;
        sd.out_addr = out_addr + off_b;
        sd.n_strips = n_chunks;
        sd.nt = nt_c;
        sd.sfpu_act = op;
        sd.mode = AT_STRIP_MODE_BF16_BINOP;
        sd.out_format = AT_FMT_BF16;
        volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
        const uint32_t *src = (const uint32_t *)&sd;
        for (uint32_t i = 0u; i < sizeof(AuturboStripDesc) / 4u; ++i) dst[i] = src[i];
        PHYS_WR32(AT_MM_DIAG_ADDR, 0u);
        FENCE_L1();
        const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_STRIP_MM);
        const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_STRIP_MM);
        const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_STRIP_MM);
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    };
    const uint32_t n_full = n_elems >> 10;
    if (n_full > 0u) launch(0u, n_full, 64u);
    const uint32_t rem = n_elems & 1023u;
    if (rem > 0u) launch(n_full << 11, 1u, rem >> 4);
}

[[gnu::noinline]] static void calibrate_waits() {
    // Use generous Section D wait shifts calibrated at boot; allow AT_FAM_CROSS extra headroom
    // for very large Tier-3 spatial/deformable layers while staying strictly bounded.
    uint32_t waits = 0u;
    for (uint32_t f = 0u; f < AT_FAMS; ++f) {
        const uint32_t shift = (f == AT_FAM_CROSS) ? 2u : 5u;
        waits |= shift << (5u * f);
    }
    at_waits = waits;
    PHYS_WR32(AT_WAIT_CAL_ADDR, waits);
}

[[gnu::noinline]] static void at_hw_init() {
    __asm__ volatile("csrrsi zero, 0x7c0, 0x2\n\t"
                     "lui t1, 0x40\n\t"
                     "fence\n\t"
                     "csrrs zero, 0x7c0, t1\n\t"
                     "csrrci zero, 0x7c0, 0x2\n\t"
                     "fence\n\t"
                     "csrrsi zero, 0x7c0, 0x8\n\t"
                     "fence" ::
                         : "t1", "memory");
    cfg(185u, 0x1u);
    TTI_SETC16(0u, 0u);
    TTI_SETC16(1u, 0u);
    TTI_SETC16(2u, 0u);
    TTI_SETC16(3u, 0u);
    TTI_SETC16(5u, 0u);
    TTI_SETC16(7u, 0u);
    TTI_SETC16(11u, 0u);
    TTI_SETC16(41u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    FENCE();

    const uint32_t me0 = noc_rd(NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t root = at_cfg()->root_coord;

    // NoC 0: NIU_CFG_0 bit 16 = 1 (16-entry command FIFO); used for NCRISC DRAM reads, idle-window PCIe DMA,
    // and (when AT_BRISC_USE_NOC0 is true on 100% L1-pinned models) all BRISC writes, mcasts, and atomics.
    noc_wr(0x100u, noc_rd(0x100u) | (1u << 16));
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), me0);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_RD_NONPOSTED);

    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), me0);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_WR_NONPOSTED);

    if constexpr (AT_BRISC_USE_NOC0) {
        noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_HI), me0);
        noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_PACKET_TAG), AT_NOC_MCAST_ID << 10);
        noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_WR_MCAST);

        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_LO), AT_ATOMIC_RET_ADDR);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_HI), me0);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_CTRL), NOC_CTRL_AT_POSTED);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_DATA), 1u);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), AT_BARRIER_COUNT_ADDR);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_HI), root);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((AT_BARRIER_COUNT_ADDR >> 2) & 3u));
        noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);
    } else {
        noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);

        // NoC 1: NIU_CFG_0 bit 16 = 0 (Blackhole DRAM/NoC1 separation invariant); owns all in-flight writes, mcasts, atomics.
        const uint32_t me1 = noc1_rd(NOC_ID_LOGICAL) & 0xFFFu;
        for (uint32_t b = 0u; b < 4u; ++b) {
            noc1_wait_cmd_accepted(b);
        }
        noc1_wr(0x100u, noc1_rd(0x100u) & ~(1u << 16));
        FENCE();

        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), me1);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc1_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_WR_NONPOSTED);

        noc1_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_HI), me1);
        noc1_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_PACKET_TAG), AT_NOC_MCAST_ID << 10);
        noc1_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_WR_MCAST);

        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_LO), AT_ATOMIC_RET_ADDR);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_HI), me1);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_CTRL), NOC_CTRL_AT_POSTED);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_DATA), 1u);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), AT_BARRIER_COUNT_ADDR);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_HI), root);
        noc1_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((AT_BARRIER_COUNT_ADDR >> 2) & 3u));
        noc1_wr(NOC_COUNTER_CLEAR, 0xFFFFu);
    }

    FENCE();
    q4_reads_issued = noc_rd(NOC_RD_RESP_RECEIVED);
}

extern "C" void *memset(void *dst, int c, unsigned int n) {
    uint8_t *p = (uint8_t *)dst;
    for (unsigned int i = 0u; i < n; ++i) {
        p[i] = uint8_t(c);
    }
    return dst;
}

extern "C" void *memcpy(void *dst, const void *src, unsigned int n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (unsigned int i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

[[gnu::noinline]] static void op_ping(const volatile AuturboCmd *cmd) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    const uint32_t tiles = c->num_tiles;
    const uint32_t token = cmd->arg0;
    bool ok = ((read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK) == AT_CSR_CFG0_HARDENED_MASK);

    uint32_t s[3];
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        s[tr] = trisc_issue(tr, AT_TRISC_CMD_PING, token ^ tile);
    }
    for (uint32_t tr = 0u; tr < 3u; ++tr) {
        trisc_wait(tr, s[tr]);
        const volatile AuturboTriscMailbox &box = *(const volatile AuturboTriscMailbox *)AT_TRISC_MAILBOX(tr);
        const uint32_t want = ((token ^ tile) ^ (0x50494E00u | tr)) + (tr + 1u);
        if (box.args[3] != want || box.args[1] != AT_CSR_CFG0_HARDENED_MASK) {
            ok = false;
        }
    }
    {
        const uint32_t ns = ncrisc_issue4(AT_NCRISC_CMD_PING, token ^ tile, 0u, 0u, 0u);
        ncrisc_wait(ns);
        const volatile AuturboTriscMailbox &nbox = *(const volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
        const uint32_t nwant = ((token ^ tile) ^ 0x50494E04u) + 5u;
        if (nbox.args[3] != nwant || nbox.args[1] != AT_CSR_CFG0_HARDENED_MASK) {
            ok = false;
        }
    }

    // Exercise Design (A) guarded NoC0 read from root tile 0 command block.
    const uint32_t buf = AT_SCRATCH_ADDR + 0x1000u;
    at_noc_read(c->root_coord, AT_CMD_ADDR, buf, sizeof(AuturboCmd), 0x50u);
    FENCE();
    if (PHYS_RD32(buf + 0u) != cmd->seq || PHYS_RD32(buf + 4u) != cmd->op || PHYS_RD32(buf + 8u) != token) {
        ok = false;
    }

    const uint32_t rbuf = AT_SCRATCH_ADDR;
    PHYS_WR32(rbuf + 0u, ok ? 1u : 0u);
    PHYS_WR32(rbuf + 4u, token ^ tile);
    FENCE_L1();
    if (tile) {
        noc_write_sync(c->root_coord, AT_SHARED_ADDR + tile * 16u, rbuf, 16u);
    }
    at_sync();
    if (!tile) {
        FENCE();
        uint32_t verified = ok ? 1u : 0u;
        for (uint32_t t = 1u; t < tiles; ++t) {
            const uint32_t slot = AT_SHARED_ADDR + t * 16u;
            if (PHYS_RD32(slot + 0u) == 1u && PHYS_RD32(slot + 4u) == (token ^ t)) {
                ++verified;
            }
        }
        volatile AuturboStatus *st = at_status();
        st->ping_echo = token ^ 0xA7005A5Au;
        st->tiles_verified = verified;
        st->trisc_alive_mask = (verified == tiles) ? 0x7u : 0u;
        st->csr_7c0_sample = read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK;
    }
}

// 2D (row, k_chunk) parallel RMSNorm + BF16 pack across all active tiles for wide K > 512.
// Each tile stages <=512 floats once in 1-cycle local SRAM, avoiding 2x uncached L1 scans.
[[gnu::noinline, maybe_unused]] static void pack_2d_rmsnorm_wide_k(uint32_t tile, uint32_t active, uint32_t root_coord,
                                                     uint32_t in_addr, float norm_eps,
                                                     uint32_t m_logical, uint32_t nt,
                                                     uint32_t k_logical, uint32_t k_padded,
                                                     uint32_t local_stage_addr) {
    const uint32_t k_tiles = k_padded >> 4;
    const uint32_t t_per_row = active / m_logical;
    const uint32_t used = m_logical * t_per_row;
    float local[512];
    uint32_t my_r = 0u, my_kt0 = 0u, my_kt1 = 0u, my_e0 = 0u, my_e1 = 0u;

    if (tile < used) {
        my_r = tile / t_per_row;
        const uint32_t c = tile - my_r * t_per_row;
        my_kt0 = (c * k_tiles) / t_per_row;
        my_kt1 = ((c + 1u) * k_tiles) / t_per_row;
        my_e0 = my_kt0 * 16u;
        my_e1 = (my_kt1 * 16u < k_logical) ? (my_kt1 * 16u) : k_logical;
        const float *row_in = (const float *)in_addr + my_r * k_logical;
        float part = 0.0f;
        for (uint32_t i = my_e0; i < my_e1; ++i) {
            const float v = row_in[i];
            local[i - my_e0] = v;
            part = q4_fma(v, v, part);
        }
        if (tile == 0u) {
            *((volatile float *)(AT_SHARED_ADDR + 0u)) = part;
            FENCE_L1();
        } else {
            *((volatile float *)local_stage_addr) = part;
            FENCE_L1();
            // 16-byte aligned slot per tile so (src_addr & 15) == (dst_addr & 15) == 0 on Blackhole NoC.
            noc_write_sync(root_coord, AT_SHARED_ADDR + tile * 16u, local_stage_addr, 4u);
        }
    }

    at_sync_active();
    if (tile == 0u) {
        FENCE();
        const float inv_k = q4_recip(float(k_logical));
        const volatile float *parts = (const volatile float *)AT_SHARED_ADDR;
        volatile float *rstds = (volatile float *)(AT_SHARED_ADDR + 0x800u);
        for (uint32_t r = 0u; r < m_logical; ++r) {
            float sq = 0.0f;
            for (uint32_t c = 0u; c < t_per_row; ++c) {
                sq = q4_add(sq, parts[(r * t_per_row + c) * 4u]);
            }
            rstds[r] = q4_rsqrt(q4_add(q4_mul(sq, inv_k), norm_eps));
        }
        FENCE_L1();
        mcast_write_active(AT_SHARED_ADDR + 0x800u, AT_SHARED_ADDR + 0x800u, m_logical * 4u);
    }
    at_sync_active();

    if (tile < used) {
        FENCE();
        const float rstd = *((const volatile float *)(AT_SHARED_ADDR + 0x800u + my_r * 4u));
        const uint32_t cnt = my_e1 - my_e0;
        const uint32_t n_kt = my_kt1 - my_kt0;
        if (tile == 0u) {
            auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
            for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                uint32_t *df = xt32 + ((my_kt0 + lk) * nt + my_r) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t idx0 = lk * 16u + w * 2u;
                    const uint32_t b0 = (idx0 < cnt) ? at_pack_bf16(q4_mul(local[idx0], rstd)) : 0u;
                    const uint32_t b1 = (idx0 + 1u < cnt) ? at_pack_bf16(q4_mul(local[idx0 + 1u], rstd)) : 0u;
                    df[w] = b0 | (b1 << 16);
                }
            }
            FENCE_L1();
        } else {
            auto *stg32 = (uint32_t *)local_stage_addr;
            for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                uint32_t *df = stg32 + lk * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t idx0 = lk * 16u + w * 2u;
                    const uint32_t b0 = (idx0 < cnt) ? at_pack_bf16(q4_mul(local[idx0], rstd)) : 0u;
                    const uint32_t b1 = (idx0 + 1u < cnt) ? at_pack_bf16(q4_mul(local[idx0 + 1u], rstd)) : 0u;
                    df[w] = b0 | (b1 << 16);
                }
            }
            FENCE_L1();
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                const uint32_t src_a = local_stage_addr + lk * 32u;
                const uint32_t dst_a = AT_MODEL_X_TILED_ADDR + ((my_kt0 + lk) * nt + my_r) * 32u;
                exp_acks += noc_write_async(root_coord, dst_a, src_a, 32u);
            }
            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
    }
    if (tile == 0u && m_logical < nt) {
        auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            for (uint32_t rr = m_logical; rr < nt; ++rr) {
                uint32_t *df = xt32 + (kt * nt + rr) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
            }
        }
        FENCE_L1();
    }
    at_sync_active();
    if (!tile) {
        FENCE_L1();
        mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_X_TILED_ADDR, k_tiles * nt * 32u);
    }
    at_sync_active();
}

// Stamp homogeneous bias unit 1.0 (BF16 0x3F80) at column k_logical across packed x_tiled rows.
[[maybe_unused]] static inline void stamp_bias_one_xt(uint32_t xt_addr, uint32_t m_logical, uint32_t nt,
                                     uint32_t k_logical, uint32_t k_padded, uint32_t m_groups = 1u) {
    const uint32_t kt = k_logical >> 4;
    const uint32_t col = k_logical & 15u;
    auto *xt16 = (uint16_t *)xt_addr;
    if (m_groups <= 1u) {
        for (uint32_t r = 0u; r < m_logical; ++r) {
            xt16[(kt * nt + r) * 16u + col] = 0x3F80u;
        }
        for (uint32_t r = m_logical; r < nt; ++r) {
            xt16[(kt * nt + r) * 16u + col] = 0u;
        }
    } else {
        const uint32_t max_m_g = (m_logical + m_groups - 1u) / m_groups;
        const uint32_t nt_g = (max_m_g + 7u) & ~7u;
        const uint32_t slice_u16 = (k_padded >> 4) * nt_g * 16u;
        for (uint32_t g = 0u; g < m_groups; ++g) {
            const uint32_t mr0 = (g * m_logical) / m_groups;
            const uint32_t mr1 = ((g + 1u) * m_logical) / m_groups;
            const uint32_t m_loc = mr1 - mr0;
            uint16_t *gx = xt16 + g * slice_u16;
            for (uint32_t r = 0u; r < m_loc; ++r) {
                gx[(kt * nt_g + r) * 16u + col] = 0x3F80u;
            }
            for (uint32_t r = m_loc; r < nt_g; ++r) {
                gx[(kt * nt_g + r) * 16u + col] = 0u;
            }
        }
    }
}

// Row-parallel and 2D wide-K / multi-group shared FP32 -> x_tiled BF16 pack across active tiles.
[[gnu::noinline, maybe_unused]] static void pack_to_xtiled_parallel(uint32_t tile, uint32_t active, uint32_t root_coord,
                                                      uint32_t in_addr, uint32_t pre_norm, float norm_eps,
                                                      uint32_t m_logical, uint32_t nt,
                                                      uint32_t k_logical, uint32_t k_padded,
                                                      uint32_t local_stage_addr, uint32_t m_groups = 1u,
                                                      bool bias_in_k = false,
                                                      uint32_t my_mg_only = 0xFFFFFFFFu) {
    const uint32_t k_tiles = k_padded >> 4;
    // Fast path A: 2D (row, k_chunk) parallel RMSNorm for wide K > 512.
    if (m_groups == 1u && !bias_in_k && pre_norm == AT_NORM_RMSNORM && k_logical > 512u &&
        (k_logical & 15u) == 0u && active >= 2u * m_logical) {
        const uint32_t t_per_row = active / m_logical;
        if (k_tiles >= t_per_row && ((k_tiles + t_per_row - 1u) / t_per_row) * 16u <= 512u) {
            pack_2d_rmsnorm_wide_k(tile, active, root_coord, in_addr, norm_eps, m_logical, nt,
                                   k_logical, k_padded, local_stage_addr);
            return;
        }
    }

    // Fast path B: 2D (k_tile, row)-major coalesced BF16 pack without pre-norm for wide K.
    if (m_groups == 1u && pre_norm == AT_NORM_NONE && active >= 2u * m_logical &&
        k_tiles >= 16u && (k_logical & 15u) == 0u) {
        const uint32_t total_faces = m_logical * k_tiles;
        const uint32_t f0 = (tile * total_faces) / active;
        const uint32_t f1 = ((tile + 1u) * total_faces) / active;
        const float *in_f32 = (const float *)in_addr;
        const uint32_t kt_valid = k_logical >> 4;
        if (f1 > f0) {
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            uint32_t fi = f0;
            while (fi < f1) {
                const uint32_t kt = fi / m_logical;
                const uint32_t r_start = fi - kt * m_logical;
                const uint32_t kt_end_fi = (kt + 1u) * m_logical;
                const uint32_t run_end = (kt_end_fi < f1) ? kt_end_fi : f1;
                const uint32_t run_rows = run_end - fi;
                const uint32_t dst_a0 = AT_MODEL_X_TILED_ADDR + (kt * nt + r_start) * 32u;
                const uint32_t stg_a0 = (tile == 0u) ? dst_a0 : (local_stage_addr + (fi - f0) * 32u);
                for (uint32_t j = 0u; j < run_rows; ++j) {
                    const uint32_t rr = r_start + j;
                    uint32_t *df = (uint32_t *)(stg_a0 + j * 32u);
                    if (kt < kt_valid) {
                        const float *sf = in_f32 + rr * k_logical + (kt << 4);
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            df[w] = uint32_t(at_pack_bf16(sf[w * 2u])) | (uint32_t(at_pack_bf16(sf[w * 2u + 1u])) << 16);
                        }
                    } else {
                        for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                    }
                }
                if (tile != 0u) {
                    FENCE_L1();
                    exp_acks += noc_write_async(root_coord, dst_a0, stg_a0, run_rows * 32u);
                }
                fi = run_end;
            }
            if (tile == 0u) FENCE_L1();
            else if (exp_acks > 0u) AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
        if (tile == 0u && m_logical < nt) {
            auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                for (uint32_t rr = m_logical; rr < nt; ++rr) {
                    uint32_t *df = xt32 + (kt * nt + rr) * 8u;
                    for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                }
            }
            FENCE_L1();
        }
        if (active > 1u) {
            at_sync_active();
            if (!tile) {
                if (bias_in_k) {
                    stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, m_logical, nt, k_logical, k_padded, 1u);
                }
                FENCE_L1();
                mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_X_TILED_ADDR, k_tiles * nt * 32u);
            }
            at_sync_active();
        } else if (bias_in_k) {
            stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, m_logical, nt, k_logical, k_padded, 1u);
            FENCE_L1();
        }
        return;
    }

    // General path C: row-parallel pack into 1 or m_groups contiguous x_tiled slices.
    const uint32_t max_m_g = (m_groups > 1u) ? ((m_logical + m_groups - 1u) / m_groups) : m_logical;
    const uint32_t nt_g = (m_groups > 1u) ? ((max_m_g + 7u) & ~7u) : nt;
    const uint32_t xt_slice_bytes = k_tiles * nt_g * 32u;
    const uint32_t row_pad_bytes = k_padded * 2u;
    const uint32_t max_stage_rows = (row_pad_bytes > 0u && (48u * 1024u) >= row_pad_bytes) ? ((48u * 1024u) / row_pad_bytes) : 1u;
    const uint32_t r0 = (tile * m_logical) / active;
    const uint32_t r1 = ((tile + 1u) * m_logical) / active;
    const float *in_f32 = (const float *)in_addr;

    if (r1 > r0) {
        uint32_t r = r0;
        while (r < r1) {
            const uint32_t batch_end = (r + max_stage_rows < r1) ? (r + max_stage_rows) : r1;
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            // Process up to 4 rows in parallel across BRISC + TRISC0/1/2 when a tile owns >=2 rows.
            uint32_t rr = r;
            while (rr < batch_end) {
                const uint32_t n_par = ((batch_end - rr) >= 4u) ? 4u : (batch_end - rr);
                uint32_t tseq[3] = {};
                if (n_par >= 2u && k_logical <= 512u) {
                    PHYS_WR32(AT_MM_DESC_ADDR + 0u, q4_bits(norm_eps));
                    FENCE_L1();
                    for (uint32_t c = 1u; c < n_par; ++c) {
                        const uint32_t r_in_a = in_addr + (rr + c) * k_logical * 4u;
                        const uint32_t r_buf_a = local_stage_addr + (rr + c - r) * row_pad_bytes;
                        tseq[c - 1u] = trisc_issue4(c - 1u, AT_TRISC_CMD_PACK_ROW, r_in_a, r_buf_a,
                                                    k_logical | (k_padded << 16), pre_norm);
                    }
                    // BRISC packs row `rr` concurrently with TRISCs packing rows `rr+1..rr+n_par-1`.
                    const float *row_in = in_f32 + rr * k_logical;
                    uint16_t *row_buf = (uint16_t *)(local_stage_addr + (rr - r) * row_pad_bytes);
                    if (pre_norm == AT_NORM_LAYERNORM) {
                        at_layernorm_pack_bf16(row_in, row_buf, k_logical, norm_eps);
                    } else if (pre_norm == AT_NORM_RMSNORM) {
                        at_rmsnorm_pack_bf16(row_in, row_buf, k_logical, norm_eps);
                    } else if ((k_logical & 1u) == 0u && ((uintptr_t(row_buf) & 3u) == 0u)) {
                        auto *dst32 = reinterpret_cast<uint32_t *>(row_buf);
                        for (uint32_t k = 0u; k < k_logical; k += 2u) {
                            dst32[k >> 1] = uint32_t(at_pack_bf16(row_in[k])) | (uint32_t(at_pack_bf16(row_in[k + 1u])) << 16);
                        }
                    } else {
                        for (uint32_t k = 0u; k < k_logical; ++k) row_buf[k] = at_pack_bf16(row_in[k]);
                    }
                    for (uint32_t k = k_logical; k < k_padded; ++k) row_buf[k] = 0u;
                    for (uint32_t c = 1u; c < n_par; ++c) trisc_wait(c - 1u, tseq[c - 1u]);
                } else {
                    for (uint32_t c = 0u; c < n_par; ++c) {
                        const float *row_in = in_f32 + (rr + c) * k_logical;
                        uint16_t *row_buf = (uint16_t *)(local_stage_addr + (rr + c - r) * row_pad_bytes);
                        if (pre_norm == AT_NORM_LAYERNORM) {
                            at_layernorm_pack_bf16(row_in, row_buf, k_logical, norm_eps);
                        } else if (pre_norm == AT_NORM_RMSNORM) {
                            at_rmsnorm_pack_bf16(row_in, row_buf, k_logical, norm_eps);
                        } else if ((k_logical & 1u) == 0u && ((uintptr_t(row_buf) & 3u) == 0u)) {
                            auto *dst32 = reinterpret_cast<uint32_t *>(row_buf);
                            for (uint32_t k = 0u; k < k_logical; k += 2u) {
                                dst32[k >> 1] = uint32_t(at_pack_bf16(row_in[k])) | (uint32_t(at_pack_bf16(row_in[k + 1u])) << 16);
                            }
                        } else {
                            for (uint32_t k = 0u; k < k_logical; ++k) row_buf[k] = at_pack_bf16(row_in[k]);
                        }
                        for (uint32_t k = k_logical; k < k_padded; ++k) row_buf[k] = 0u;
                    }
                }
                for (uint32_t c = 0u; c < n_par; ++c) {
                    const uint32_t cur_r = rr + c;
                    uint32_t mg = 0u;
                    uint32_t loc_r = cur_r;
                    if (m_groups > 1u) {
                        mg = (cur_r * m_groups) / m_logical;
                        while (mg + 1u < m_groups && ((mg + 1u) * m_logical) / m_groups <= cur_r) ++mg;
                        loc_r = cur_r - (mg * m_logical) / m_groups;
                    }
                    const uint32_t slice_base = AT_MODEL_X_TILED_ADDR + mg * xt_slice_bytes;
                    const uint32_t row_l1 = local_stage_addr + (cur_r - r) * row_pad_bytes;
                    if (tile == 0u) {
                        const auto *src32 = reinterpret_cast<const uint32_t *>(row_l1);
                        auto *xt32 = (uint32_t *)slice_base;
                        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                            uint32_t *df = xt32 + (kt * nt_g + loc_r) * 8u;
                            const uint32_t *sf = src32 + kt * 8u;
                            for (uint32_t w = 0u; w < 8u; ++w) df[w] = sf[w];
                        }
                    } else {
                        FENCE_L1();
                        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                            const uint32_t src_a = row_l1 + kt * 32u;
                            const uint32_t dst_a = slice_base + (kt * nt_g + loc_r) * 32u;
                            exp_acks += noc_write_async(root_coord, dst_a, src_a, 32u);
                        }
                    }
                }
                rr += n_par;
            }
            if (tile == 0u) {
                FENCE_L1();
            } else if (exp_acks > 0u) {
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
            r = batch_end;
        }
    }
    // Padding rows >= m_loc are never read by output (each MVMUL row is independent and x_tiled is zeroed at boot).
    if (active > 1u) {
        at_sync_active();
        if (!tile) {
            if (bias_in_k) {
                stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, m_logical, nt, k_logical, k_padded, m_groups);
            }
            const uint32_t xt_bytes = m_groups * xt_slice_bytes;
            FENCE_L1();
            mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_X_TILED_ADDR, xt_bytes);
        }
        at_sync_active();
    } else if (bias_in_k) {
        stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, m_logical, nt, k_logical, k_padded, m_groups);
        FENCE_L1();
    }
}

static inline uint32_t at_align64(uint32_t v) {
    return (v + 63u) & ~63u;
}

// 4-CPU on-tile parallel [optional Pre-Norm] + FP32 -> x_tiled BF16 pack (zero NoC traffic).
[[gnu::noinline, maybe_unused]] static void pack_local_4cpu(uint32_t in_addr, uint32_t xt_addr,
                                                            uint32_t pre_norm, float norm_eps,
                                                            uint32_t mb, uint32_t nt,
                                                            uint32_t k_log, uint32_t k_pad,
                                                            bool bias_in_k = false) {
    if (mb >= 4u) {
        PHYS_WR32(AT_MM_DESC_ADDR + 0u, pre_norm);
        PHYS_WR32(AT_MM_DESC_ADDR + 4u, q4_bits(norm_eps));
        FENCE_L1();
        const uint32_t a2 = k_log | (k_pad << 16);
        const uint32_t a3 = mb | (nt << 16);
        const uint32_t s0 = trisc_issue4(0u, AT_TRISC_CMD_PACK_X, in_addr, xt_addr, a2, a3);
        const uint32_t s1 = trisc_issue4(1u, AT_TRISC_CMD_PACK_X, in_addr, xt_addr, a2, a3);
        const uint32_t s2 = trisc_issue4(2u, AT_TRISC_CMD_PACK_X, in_addr, xt_addr, a2, a3);
        const uint32_t r1 = mb / 4u;
        if (r1 > 0u) {
            at_norm_pack_x_tiled_rows((const float *)in_addr, xt_addr, pre_norm, norm_eps, k_log, k_pad, nt, 0u, r1);
        }
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    } else if (mb > 0u) {
        at_norm_pack_x_tiled_rows((const float *)in_addr, xt_addr, pre_norm, norm_eps, k_log, k_pad, nt, 0u, mb);
    }
    if (bias_in_k) {
        stamp_bias_one_xt(xt_addr, mb, nt, k_log, k_pad, 1u);
    }
    if (mb < nt) {
        const uint32_t k_tiles = k_pad >> 4;
        auto *xt32 = (uint32_t *)xt_addr;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            for (uint32_t r = mb; r < nt; ++r) {
                uint32_t *df = xt32 + (kt * nt + r) * 8u;
                for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
            }
        }
    }
    FENCE_L1();
}

// Coalesced FP32 strip gather: transposes >=2 contiguous strips into row-major [rb, c_strips*16]
// in local_stage_addr via tile-local NoC DMA (zero uncached L1 loads, zero Tile-0 contention)
// and sends one c_strips*64B write per row (or one contiguous write when c_strips*16 == dst_stride).
[[gnu::noinline, maybe_unused]] static void gather_fp32_run_coalesced(
    uint32_t tile, uint32_t my_coord, uint32_t root_coord, uint32_t local_stage_addr,
    uint32_t s_start, uint32_t run_strips, uint32_t nt, uint32_t mb,
    uint32_t dst_base, uint32_t dst_row_base, uint32_t dst_stride, uint32_t dst_col0) {
    if (run_strips == 0u || mb == 0u) {
        return;
    }
    FENCE_L1();
    if (tile == 0u) {
        const uint32_t base_acks = noc_write_acks();
        uint32_t exp_acks = 0u;
        if (run_strips == 1u && dst_col0 == 0u && dst_stride == 16u) {
            const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + s_start * nt * 64u;
            const uint32_t dst_a = dst_base + dst_row_base * 64u;
            exp_acks += noc_write_async(my_coord, dst_a, src_a, mb * 64u);
        } else {
            for (uint32_t ls = 0u; ls < run_strips; ++ls) {
                const uint32_t s = s_start + ls;
                const uint32_t col = dst_col0 + ls * 16u;
                for (uint32_t r = 0u; r < mb; ++r) {
                    const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + (s * nt + r) * 64u;
                    const uint32_t dst_a = dst_base + ((dst_row_base + r) * dst_stride + col) * 4u;
                    exp_acks += noc_write_async(my_coord, dst_a, src_a, 64u);
                }
            }
        }
        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        FENCE();
        return;
    }
    if (run_strips == 1u) {
        const uint32_t base_acks = noc_write_acks();
        uint32_t exp_acks = 0u;
        if (dst_col0 == 0u && dst_stride == 16u) {
            const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + s_start * nt * 64u;
            const uint32_t dst_a = dst_base + dst_row_base * 64u;
            exp_acks += noc_write_async(root_coord, dst_a, src_a, mb * 64u);
        } else {
            for (uint32_t r = 0u; r < mb; ++r) {
                const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + (s_start * nt + r) * 64u;
                const uint32_t dst_a = dst_base + ((dst_row_base + r) * dst_stride + dst_col0) * 4u;
                exp_acks += noc_write_async(root_coord, dst_a, src_a, 64u);
            }
        }
        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        return;
    }
    constexpr uint32_t MAX_STAGE_STRIPS = 512u; // 512 * 64 B = 32 KiB <= 48 KiB local_stage_addr
    for (uint32_t sc = 0u; sc < run_strips; sc += MAX_STAGE_STRIPS) {
        const uint32_t c_strips = (run_strips - sc < MAX_STAGE_STRIPS) ? (run_strips - sc) : MAX_STAGE_STRIPS;
        const uint32_t c_col0 = dst_col0 + sc * 16u;
        const uint32_t row_bytes = c_strips * 64u;
        const uint32_t max_r_batch = (48u * 1024u) / row_bytes;
        const bool full_row = (c_col0 == 0u) && (c_strips * 16u == dst_stride);
        uint32_t rb0 = 0u;
        while (rb0 < mb) {
            const uint32_t rb1 = (rb0 + max_r_batch < mb) ? (rb0 + max_r_batch) : mb;
            const uint32_t rb_cnt = rb1 - rb0;
            {
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t ls = 0u; ls < c_strips; ++ls) {
                    const uint32_t s = s_start + sc + ls;
                    for (uint32_t r = rb0; r < rb1; ++r) {
                        const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + (s * nt + r) * 64u;
                        const uint32_t stg_a = local_stage_addr + (r - rb0) * row_bytes + ls * 64u;
                        exp_acks += noc_write_async(my_coord, stg_a, src_a, 64u);
                    }
                }
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                FENCE();
            }
            {
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                if (full_row) {
                    const uint32_t dst_a = dst_base + (dst_row_base + rb0) * row_bytes;
                    exp_acks += noc_write_async(root_coord, dst_a, local_stage_addr, rb_cnt * row_bytes);
                } else {
                    for (uint32_t r = rb0; r < rb1; ++r) {
                        const uint32_t src_a = local_stage_addr + (r - rb0) * row_bytes;
                        const uint32_t dst_a = dst_base + ((dst_row_base + r) * dst_stride + c_col0) * 4u;
                        exp_acks += noc_write_async(root_coord, dst_a, src_a, row_bytes);
                    }
                }
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
            rb0 = rb1;
        }
    }
}

[[gnu::noinline, maybe_unused]] static void gather_fp32_multi_output_coalesced(
    uint32_t tile, uint32_t my_coord, uint32_t root_coord, uint32_t local_stage_addr,
    const AtLayerDesc &lyr, uint32_t strip_start, uint32_t n_strips, uint32_t nt,
    uint32_t mb, uint32_t dst_row_base) {
    uint32_t s = 0u;
    while (s < n_strips) {
        const uint32_t g_s = strip_start + s;
        uint32_t bi = 0u, base_s = 0u;
        while (bi + 1u < lyr.out_count && g_s >= lyr.out_strip_end[bi]) {
            base_s = lyr.out_strip_end[bi];
            ++bi;
        }
        const uint32_t branch_end_g = lyr.out_strip_end[bi];
        const uint32_t rem_in_branch = (branch_end_g > g_s) ? (branch_end_g - g_s) : 1u;
        const uint32_t rem_tile = n_strips - s;
        const uint32_t run_strips = (rem_in_branch < rem_tile) ? rem_in_branch : rem_tile;
        const uint32_t dst_col0 = (g_s - base_s) * 16u;
        gather_fp32_run_coalesced(tile, my_coord, root_coord, local_stage_addr,
                                  s, run_strips, nt, mb,
                                  lyr.out_l1_addrs[bi], dst_row_base, lyr.out_n_logical[bi], dst_col0);
        s += run_strips;
    }
}

// 2D BLOCK_2D(M_G x N_G) execution with local pack or shared parallel pack + native BF16 out_to_xtiled
// + zero-Tile-0 row-local intra-row all-gather, & zero-NoC HEIGHT_SHARDED(P x 1) Linear engine.
// Returns true when intra-row all-gather already populated AT_MODEL_X_TILED_ADDR[mg] for all tiles in each row.
[[gnu::noinline, maybe_unused]] static bool run_linear_block2d(uint32_t tile, uint32_t active,
                                                               const volatile AuturboConfig *c,
                                                               const AtLayerDesc &lyr, uint32_t local_stage_addr,
                                                               uint32_t &last_xt_src, uint32_t &last_xt_m,
                                                               uint32_t &last_xt_k, uint32_t &last_xt_mg,
                                                               uint32_t &last_xt_bias) {
    const uint32_t root_coord = c->root_coord;
    const uint32_t k_tiles = lyr.k_padded / 16u;
    const bool shared_p = (lyr.shared_pack != 0u);
    const uint32_t max_m_g = (lyr.m_logical + lyr.m_groups - 1u) / lyr.m_groups;
    const uint32_t nt_shared = (max_m_g + 7u) & ~7u;
    const uint32_t xt_slice_bytes = k_tiles * nt_shared * 32u;

    if (shared_p) {
        // Active tiles collaboratively pack M rows once (or skip on xt_hit from previous out_to_xtiled).
        const bool xt_hit = (lyr.pre_norm == AT_NORM_NONE) && (lyr.input_l1_addr == last_xt_src) &&
                            (lyr.m_logical == last_xt_m) && (lyr.k_logical == last_xt_k) &&
                            (lyr.m_groups == last_xt_mg) && (lyr.bias_in_k == last_xt_bias);
        if (!xt_hit) {
            const uint32_t mg_hint = (lyr.pre_norm != AT_NORM_NONE) ? (tile / lyr.n_groups) : 0xFFFFFFFFu;
            pack_to_xtiled_parallel(tile, active, root_coord, lyr.input_l1_addr, lyr.pre_norm, lyr.norm_eps,
                                    lyr.m_logical, nt_shared, lyr.k_logical, lyr.k_padded, local_stage_addr,
                                    lyr.m_groups, lyr.bias_in_k != 0u, mg_hint);
            if (lyr.pre_norm == AT_NORM_NONE) {
                last_xt_src = lyr.input_l1_addr;
                last_xt_m = lyr.m_logical;
                last_xt_k = lyr.k_logical;
                last_xt_mg = lyr.m_groups;
                last_xt_bias = lyr.bias_in_k;
            } else {
                last_xt_src = 0u;
                last_xt_mg = 0u;
                last_xt_bias = 0u;
            }
        }
    } else {
        last_xt_src = 0u;
        last_xt_mg = 0u;
        last_xt_bias = 0u;
    }

    const bool do_row_allgather = (lyr.out_to_xtiled != 0u) && (lyr.row_local_allgather != 0u) &&
                                  (lyr.m_groups == c->active_rows) && (lyr.n_groups == c->grid_cols) &&
                                  (active == lyr.m_groups * lyr.n_groups) && (c->grid_cols > 1u) &&
                                  (lyr.next_m_groups == lyr.m_groups) && (max_m_g <= 64u);

    const uint32_t mg = tile / lyr.n_groups;
    if (!do_row_allgather && mg >= lyr.m_groups) {
        return false;
    }
    const AtTileShard sh = at_tile_shard(lyr, tile);
    const uint32_t mr0 = (mg * lyr.m_logical) / lyr.m_groups;
    const uint32_t mr1 = ((mg + 1u) * lyr.m_logical) / lyr.m_groups;
    const uint32_t m_loc = mr1 - mr0;
    if (!do_row_allgather && (sh.strip_count == 0u || m_loc == 0u)) {
        return false;
    }

    const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.activation != AT_ACT_NONE);
    const bool passthrough = (lyr.bias_l1_addr == 0u) && (lyr.residual_l1_addr == 0u) &&
                             (lyr.activation == AT_ACT_NONE || hw_sfpu_act);
    const bool use_hw_bf16 = (lyr.native_bf16_out != 0u) && (lyr.out_to_xtiled != 0u) &&
                             (lyr.out_count == 1u) && passthrough &&
                             (lyr.next_m_groups == lyr.m_groups) && (max_m_g <= 64u);
    const uint32_t sh_n_start = uint32_t(sh.strip_start) * 16u;
    const uint32_t sh_n_count = uint32_t(sh.strip_count) * 16u;
    const bool local_out = (lyr.out_hs != 0u);
    const uint32_t nxt_mg = lyr.next_m_groups;
    const uint32_t nxt_max_m = (lyr.m_logical + nxt_mg - 1u) / nxt_mg;
    const uint32_t nxt_nt = (nxt_max_m + 7u) & ~7u;
    const uint32_t nxt_k_pad = (lyr.next_bias_in_k != 0u) ? ((lyr.n_logical + 64u) & ~63u) : lyr.n_padded;
    const uint32_t nxt_kt = nxt_k_pad >> 4;
    const uint32_t nxt_slice_b = nxt_kt * nxt_nt * 32u;
    const uint32_t nxt_strip_b = nxt_nt * 32u;
    const uint32_t gather_coord = do_row_allgather ? c->row_leader_coord : root_coord;
    const bool is_gather_dst = do_row_allgather ? (tile == c->row_leader_tile) : (tile == 0u);

    if (sh.strip_count > 0u && m_loc > 0u) {
    for (uint32_t c0 = 0u; c0 < m_loc; c0 += 64u) {
        const uint32_t mb = (m_loc - c0 < 64u) ? (m_loc - c0) : 64u;
        const uint32_t nt = (shared_p || use_hw_bf16 || do_row_allgather) ? nt_shared : ((mb + 7u) & ~7u);

        if (!shared_p) {
            const uint32_t in_row_base = (lyr.in_hs != 0u) ? c0 : (mr0 + c0);
            const uint32_t chunk_in_addr = lyr.input_l1_addr + in_row_base * lyr.k_logical * 4u;
            pack_local_4cpu(chunk_in_addr, AT_MODEL_X_TILED_ADDR, lyr.pre_norm, lyr.norm_eps,
                            mb, nt, lyr.k_logical, lyr.k_padded, lyr.bias_in_k != 0u);
        }

        const uint32_t hw_dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + mg * nxt_slice_b + uint32_t(sh.strip_start) * nxt_strip_b;
        AuturboStripDesc sd{};
        sd.x_addr = shared_p ? (AT_MODEL_X_TILED_ADDR + mg * xt_slice_bytes) : AT_MODEL_X_TILED_ADDR;
        sd.w_base = sh.pin_l1_addr;
        sd.out_addr = (use_hw_bf16 && is_gather_dst) ? hw_dst_l1 : AT_MODEL_STRIP_OUT_ADDR;
        sd.w_strip_bytes = lyr.strip_bytes;
        sd.n_strips = sh.strip_count;
        sd.k_tiles = k_tiles;
        sd.nt = nt;
        sd.phases = lyr.fidelity;
        sd.w_format = lyr.weight_format;
        sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
        sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
        run_strip_local(sd);

        const uint32_t res_row_base = (lyr.res_hs != 0u) ? c0 : (mr0 + c0);
        const uint32_t dst_row_base = local_out ? c0 : (mr0 + c0);

        if (use_hw_bf16) {
            FENCE_L1();
            if (!is_gather_dst) {
                noc_write_sync(gather_coord, hw_dst_l1, AT_MODEL_STRIP_OUT_ADDR, uint32_t(sh.strip_count) * nxt_strip_b);
            }
        } else if (lyr.out_to_xtiled != 0u) {
            // Native multi-group BF16 x_tiled handoff into AT_MODEL_COMPACT_BF16_ADDR.
            const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
            const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
            const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;

            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            uint32_t stg_off = 0u;
            for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                const uint32_t g_s = uint32_t(sh.strip_start) + s;
                uint32_t r = 0u;
                while (r < mb) {
                    const uint32_t r_abs = mr0 + c0 + r;
                    uint32_t dmg = (r_abs * nxt_mg) / lyr.m_logical;
                    while (dmg + 1u < nxt_mg && ((dmg + 1u) * lyr.m_logical) / nxt_mg <= r_abs) ++dmg;
                    const uint32_t d_mr0 = (dmg * lyr.m_logical) / nxt_mg;
                    const uint32_t d_mr1 = ((dmg + 1u) * lyr.m_logical) / nxt_mg;
                    const uint32_t loc_r0 = r_abs - d_mr0;
                    const uint32_t seg_end_abs = (mr0 + c0 + mb < d_mr1) ? (mr0 + c0 + mb) : d_mr1;
                    const uint32_t seg_rows = seg_end_abs - r_abs;
                    const uint32_t seg_bytes = seg_rows * 32u;
                    if (!is_gather_dst && stg_off + seg_bytes > 48u * 1024u) {
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        stg_off = 0u;
                    }
                    const uint32_t dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + dmg * nxt_slice_b + (g_s * nxt_nt + loc_r0) * 32u;
                    const uint32_t stg_l1 = is_gather_dst ? dst_l1 : (local_stage_addr + stg_off);
                    auto *dst32 = (uint32_t *)stg_l1;
                    for (uint32_t lr = 0u; lr < seg_rows; ++lr) {
                        const float *sr = strip_out + (s * nt + (r + lr)) * 16u;
                        uint32_t *dr = dst32 + lr * 8u;
                        if (passthrough) {
                            for (uint32_t i = 0u; i < 16u; i += 2u) {
                                dr[i >> 1] = uint32_t(at_pack_bf16(sr[i])) | (uint32_t(at_pack_bf16(sr[i + 1u])) << 16);
                            }
                        } else {
                            for (uint32_t i = 0u; i < 16u; i += 2u) {
                                const uint32_t c0i = g_s * 16u + i;
                                float v0 = sr[i], v1 = sr[i + 1u];
                                if (bias_ptr) { v0 = q4_add(v0, bias_ptr[c0i]); v1 = q4_add(v1, bias_ptr[c0i + 1u]); }
                                if (!hw_sfpu_act) {
                                    v0 = at_apply_activation(v0, lyr.activation);
                                    v1 = at_apply_activation(v1, lyr.activation);
                                }
                                if (res_ptr) {
                                    v0 = q4_add(v0, res_ptr[(res_row_base + r + lr) * lyr.n_logical + c0i]);
                                    v1 = q4_add(v1, res_ptr[(res_row_base + r + lr) * lyr.n_logical + c0i + 1u]);
                                }
                                dr[i >> 1] = uint32_t(at_pack_bf16(v0)) | (uint32_t(at_pack_bf16(v1)) << 16);
                            }
                        }
                    }
                    if (!is_gather_dst) {
                        FENCE_L1();
                        exp_acks += noc_write_async(gather_coord, dst_l1, stg_l1, seg_bytes);
                        stg_off += seg_bytes;
                    }
                    r += seg_rows;
                }
            }
            if (is_gather_dst) FENCE_L1();
            else if (exp_acks > 0u) AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        } else if (local_out) {
            // HEIGHT_SHARDED output stays tile-local in [c0..c0+mb) with zero NoC traffic.
            const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
            const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
            const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;
            float *out_f32 = (float *)lyr.output_l1_addr;
            if (passthrough && (sh_n_start + sh_n_count <= lyr.n_logical) && ((lyr.n_logical & 3u) == 0u)) {
                gather_fp32_run_coalesced(0u, c->my_coord, c->my_coord, local_stage_addr,
                                          0u, sh.strip_count, nt, mb,
                                          lyr.output_l1_addr, dst_row_base, lyr.n_logical, sh_n_start);
            } else {
                for (uint32_t r = 0u; r < mb; ++r) {
                    for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t c_idx = (sh.strip_start + s) * 16u + i;
                            if (c_idx >= lyr.n_logical) continue;
                            float v = strip_out[(s * nt + r) * 16u + i];
                            if (bias_ptr) v = q4_add(v, bias_ptr[c_idx]);
                            if (!hw_sfpu_act) v = at_apply_activation(v, lyr.activation);
                            if (res_ptr) v = q4_add(v, res_ptr[(res_row_base + r) * lyr.n_logical + c_idx]);
                            out_f32[(dst_row_base + r) * lyr.n_logical + c_idx] = v;
                        }
                    }
                }
                FENCE_L1();
            }
        } else if (lyr.out_count > 1u) {
            gather_fp32_multi_output_coalesced(tile, c->my_coord, root_coord, local_stage_addr,
                                               lyr, sh.strip_start, sh.strip_count, nt, mb, dst_row_base);
        } else if (passthrough && (sh_n_start + sh_n_count <= lyr.n_logical) && ((lyr.n_logical & 3u) == 0u)) {
            gather_fp32_run_coalesced(tile, c->my_coord, root_coord, local_stage_addr,
                                      0u, sh.strip_count, nt, mb,
                                      lyr.output_l1_addr, dst_row_base, lyr.n_logical, sh_n_start);
        } else if (lyr.bias_l1_addr == 0u && lyr.residual_l1_addr != 0u &&
                   (lyr.activation == AT_ACT_NONE || hw_sfpu_act) &&
                   sh.strip_count == 1u && (sh_n_start + 16u <= lyr.n_logical)) {
            const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
            const float *res_ptr = (const float *)lyr.residual_l1_addr;
            if (tile == 0u) {
                float *out_f32 = (float *)lyr.output_l1_addr;
                for (uint32_t r = 0u; r < mb; ++r) {
                    const float *sr = strip_out + r * 16u;
                    const float *rr = res_ptr + (res_row_base + r) * lyr.n_logical + sh_n_start;
                    float *dr = out_f32 + (dst_row_base + r) * lyr.n_logical + sh_n_start;
                    for (uint32_t i = 0u; i < 16u; i += 4u) {
                        const float s0 = sr[i], s1 = sr[i + 1u], s2 = sr[i + 2u], s3 = sr[i + 3u];
                        const float r0 = rr[i], r1 = rr[i + 1u], r2 = rr[i + 2u], r3 = rr[i + 3u];
                        dr[i] = q4_add(s0, r0);
                        dr[i + 1u] = q4_add(s1, r1);
                        dr[i + 2u] = q4_add(s2, r2);
                        dr[i + 3u] = q4_add(s3, r3);
                    }
                }
                FENCE_L1();
            } else {
                float *stg = (float *)local_stage_addr;
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t r = 0u; r < mb; ++r) {
                    const float *sr = strip_out + r * 16u;
                    const float *rr = res_ptr + (res_row_base + r) * lyr.n_logical + sh_n_start;
                    float *dr = stg + r * 16u;
                    for (uint32_t i = 0u; i < 16u; i += 4u) {
                        const float s0 = sr[i], s1 = sr[i + 1u], s2 = sr[i + 2u], s3 = sr[i + 3u];
                        const float r0 = rr[i], r1 = rr[i + 1u], r2 = rr[i + 2u], r3 = rr[i + 3u];
                        dr[i] = q4_add(s0, r0);
                        dr[i + 1u] = q4_add(s1, r1);
                        dr[i + 2u] = q4_add(s2, r2);
                        dr[i + 3u] = q4_add(s3, r3);
                    }
                    FENCE_L1();
                    const uint32_t src_a = local_stage_addr + r * 64u;
                    const uint32_t dst_a = lyr.output_l1_addr + ((dst_row_base + r) * lyr.n_logical + sh_n_start) * 4u;
                    exp_acks += noc_write_async(root_coord, dst_a, src_a, 64u);
                }
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
        } else {
            const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
            const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
            const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;
            const uint32_t n_valid =
                (sh_n_start + sh_n_count <= lyr.n_logical) ? sh_n_count : (lyr.n_logical - sh_n_start);
            const uint32_t row_stg_b = sh_n_count * 4u;
            const uint32_t max_r_batch = (48u * 1024u >= row_stg_b && row_stg_b > 0u) ? ((48u * 1024u) / row_stg_b) : 1u;
            uint32_t rb0 = 0u;
            while (rb0 < mb) {
                const uint32_t rb1 = (rb0 + max_r_batch < mb) ? (rb0 + max_r_batch) : mb;
                float *local_stage = (tile == 0u) ? (float *)lyr.output_l1_addr : (float *)local_stage_addr;
                for (uint32_t r = rb0; r < rb1; ++r) {
                    for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t c_idx = (sh.strip_start + s) * 16u + i;
                            if (c_idx >= lyr.n_logical) continue;
                            float v = strip_out[(s * nt + r) * 16u + i];
                            if (bias_ptr) v = q4_add(v, bias_ptr[c_idx]);
                            if (!hw_sfpu_act) v = at_apply_activation(v, lyr.activation);
                            if (res_ptr) v = q4_add(v, res_ptr[(res_row_base + r) * lyr.n_logical + c_idx]);
                            if (tile == 0u) {
                                local_stage[(dst_row_base + r) * lyr.n_logical + c_idx] = v;
                            } else {
                                local_stage[(r - rb0) * sh_n_count + s * 16u + i] = v;
                            }
                        }
                    }
                }
                FENCE_L1();
                if (tile != 0u) {
                    const uint32_t base_acks = noc_write_acks();
                    uint32_t exp_acks = 0u;
                    for (uint32_t r = rb0; r < rb1; ++r) {
                        const uint32_t src_a = local_stage_addr + ((r - rb0) * sh_n_count) * 4u;
                        const uint32_t dst_a = lyr.output_l1_addr + ((dst_row_base + r) * lyr.n_logical + sh_n_start) * 4u;
                        exp_acks += noc_write_async(root_coord, dst_a, src_a, n_valid * 4u);
                    }
                    AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
                rb0 = rb1;
            }
        }
    }
    } // end if (sh.strip_count > 0u && m_loc > 0u)

    if (do_row_allgather) {
        at_sync_row();
        if (tile == c->row_leader_tile) {
            const uint32_t src_slice = AT_MODEL_COMPACT_BF16_ADDR + mg * nxt_slice_b;
            const uint32_t dst_slice = AT_MODEL_X_TILED_ADDR + mg * nxt_slice_b;
            if (lyr.next_bias_in_k != 0u) {
                const uint32_t valid_kt = lyr.n_padded >> 4;
                if (nxt_kt > valid_kt) {
                    auto *sb32 = (uint32_t *)src_slice;
                    for (uint32_t kt = valid_kt; kt < nxt_kt; ++kt) {
                        uint32_t *df = sb32 + kt * nxt_nt * 8u;
                        for (uint32_t w = 0u; w < nxt_nt * 8u; ++w) df[w] = 0u;
                    }
                }
                const uint32_t kt_b = lyr.n_logical >> 4;
                const uint32_t col_b = lyr.n_logical & 15u;
                auto *gx = (uint16_t *)src_slice;
                for (uint32_t r = 0u; r < m_loc; ++r) {
                    gx[(kt_b * nxt_nt + r) * 16u + col_b] = 0x3F80u;
                }
            }
            FENCE_L1();
            mcast_write_row(dst_slice, src_slice, nxt_slice_b);
            noc_write_sync(c->my_coord, dst_slice, src_slice, nxt_slice_b);
            FENCE_L1();
        }
        at_sync_row();
        return true;
    }
    return false;
}

// 5-core asynchronous NCRISC GDDR6 DRAM prefetch + ping-pong L1 double-buffering.
// Overlaps NCRISC NoC0 DRAM reads into ping_a/ping_b with BRISC input pack, 3-TRISC Tensix FPU,
// and BRISC output epilogue / NoC1 gather. Enforces SYS-1419 (>=2 KiB) & Blackhole Design (A).
// Issue asynchronous NCRISC NoC 0 DRAM batch-0 prefetch for layer `tgt_l` into `dst_slot` (0=PING_A, 1=PING_B).
[[gnu::noinline, maybe_unused]] static void at_issue_dram_prefetch(
    uint32_t tile, const volatile AuturboConfig *c, uint32_t tgt_l, uint32_t dst_slot,
    uint32_t &prefetched_dram_layer, uint32_t &prefetched_dram_buf, uint32_t &prefetched_nseq) {
#if AT_MODEL_LAYERS_IN_DRAM == 0u
    if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
        if (tgt_l < AT_MODEL_NUM_LAYERS && prefetched_dram_layer == 0xFFFFFFFFu) {
            const AtLayerDesc &nl = AT_MODEL_LAYERS[tgt_l];
            bool nl_t3 = false;
#if AT_MODEL_HAS_TIER3_ACT
            nl_t3 = (nl.in_in_dram != 0u) || (nl.out_in_dram != 0u) ||
                    (nl.src1_in_dram != 0u) || (nl.src2_in_dram != 0u) ||
                    (nl.res_in_dram != 0u) || (nl.aux_in_dram != 0u);
#endif
            if (!nl_t3 && nl.op_kind == AT_KOP_LINEAR_FUSED && nl.dram_base_offset != 0xFFFFFFFFu) {
                const AtTileShard nsh = at_tile_shard(nl, tile);
                const bool is_2d = (nl.m_groups > 1u);
                const bool has_m = !is_2d || ((tile / nl.n_groups) < nl.m_groups);
                if (nsh.strip_count > 0u && has_m) {
                    const AtDramShard nds = at_dram_shard(nl, tile);
                    const bool is_gu = (nl.activation == AT_ACT_SWIGLU_GU || nl.activation == AT_ACT_GEGLU_GU ||
                                        nl.activation >= AT_ACT_CUSTOM_DUAL_BASE);
                    const uint32_t slot_stride = is_gu ? (2u * nl.strip_bytes) : nl.strip_bytes;
                    const uint32_t max_bs = (AT_MODEL_DRAM_PING_BYTES >= slot_stride && slot_stride > 0u)
                                                ? (AT_MODEL_DRAM_PING_BYTES / slot_stride)
                                                : 1u;
                    const uint32_t b_strips = (max_bs < nsh.strip_count) ? max_bs : nsh.strip_count;
                    const uint32_t raw_b = b_strips * slot_stride;
                    const uint32_t read_b = at_align64((raw_b >= 2048u) ? raw_b : 2048u);
                    const uint32_t d_ch = nds.dram_bytes_and_ch >> 28;
                    const uint32_t dst_buf = (dst_slot & 1u) ? AT_MODEL_DRAM_PING_B : AT_MODEL_DRAM_PING_A;
                    prefetched_nseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[d_ch],
                                                    nds.dram_offset, dst_buf, read_b);
                    prefetched_dram_layer = tgt_l;
                    prefetched_dram_buf = dst_slot & 1u;
                }
            }
        }
    }
#endif
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void run_linear_dram_pipelined(uint32_t tile, uint32_t active,
                                                                      const volatile AuturboConfig *c,
                                                                      const AtLayerDesc &lyr,
                                                                      uint32_t local_stage_addr,
                                                                      uint32_t &last_xt_src,
                                                                      uint32_t &last_xt_m,
                                                                      uint32_t &last_xt_k,
                                                                      uint32_t &last_xt_mg,
                                                                      uint32_t &last_xt_bias,
                                                                      uint32_t cur_layer_idx,
                                                                      uint32_t &prefetched_dram_layer,
                                                                      uint32_t &prefetched_dram_buf,
                                                                      uint32_t &prefetched_nseq) {
    const AtTileShard sh = at_tile_shard(lyr, tile);
    const AtDramShard ds = at_dram_shard(lyr, tile);
    const bool is_gu = (lyr.activation == AT_ACT_SWIGLU_GU || lyr.activation == AT_ACT_GEGLU_GU ||
                        lyr.activation >= AT_ACT_CUSTOM_DUAL_BASE);
    const uint32_t slot_stride = is_gu ? (2u * lyr.strip_bytes) : lyr.strip_bytes;
    const uint32_t max_b_strips =
        (AT_MODEL_DRAM_PING_BYTES >= slot_stride && slot_stride > 0u) ? (AT_MODEL_DRAM_PING_BYTES / slot_stride) : 1u;
    const uint32_t strips_per_batch =
        (sh.strip_count > 0u) ? ((max_b_strips < sh.strip_count) ? max_b_strips : sh.strip_count) : 1u;
    const uint32_t n_batches = (sh.strip_count > 0u) ? ((sh.strip_count + strips_per_batch - 1u) / strips_per_batch) : 0u;

    const bool is_2d = (lyr.m_groups > 1u);
    const uint32_t mg = is_2d ? (tile / lyr.n_groups) : 0u;
    const bool tile_has_m = !is_2d || (mg < lyr.m_groups);
    const uint32_t mr0 = is_2d ? ((mg * lyr.m_logical) / lyr.m_groups) : 0u;
    const uint32_t mr1 = is_2d ? (((mg + 1u) * lyr.m_logical) / lyr.m_groups) : lyr.m_logical;
    const uint32_t m_span = tile_has_m ? (mr1 - mr0) : 0u;

    const uint32_t k_tiles = lyr.k_padded / 16u;
    const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.activation != AT_ACT_NONE);
    const bool passthrough = (lyr.bias_l1_addr == 0u) && (lyr.residual_l1_addr == 0u) &&
                             (lyr.activation == AT_ACT_NONE || hw_sfpu_act);
    const bool local_out = (lyr.out_hs != 0u);
    const bool single_m_chunk = (!is_2d) && (lyr.m_logical <= 64u);

    const auto issue_batch = [&](uint32_t b, uint32_t dst_buf) -> uint32_t {
        const uint32_t s_off = b * strips_per_batch;
        const uint32_t b_strips = (sh.strip_count - s_off < strips_per_batch) ? (sh.strip_count - s_off) : strips_per_batch;
        const uint32_t raw_b = b_strips * slot_stride;
        const uint32_t read_b = at_align64((raw_b >= 2048u) ? raw_b : 2048u);
        const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
        return ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[d_ch],
                             ds.dram_offset + s_off * slot_stride, dst_buf, read_b);
    };

    // If all strips of this tile fit in one ping buffer, prefetch once and reuse across 64-row M chunks.
    const bool reuse_single_batch = (n_batches == 1u);
    bool batch0_loaded = false;
    uint32_t nseq = 0u;

    // For 1D WIDTH_SHARDED, every active tile must enter pack_to_xtiled_parallel together even if strip_count == 0.
    const uint32_t m_loop_end = is_2d ? m_span : lyr.m_logical;
    for (uint32_t c0 = 0u; c0 < m_loop_end; c0 += 64u) {
        const uint32_t mb = (m_loop_end - c0 < 64u) ? (m_loop_end - c0) : 64u;
        const uint32_t nt = (mb + 7u) & ~7u;

        // Reuse inter-layer NCRISC prefetch if already in-flight; else overlap batch 0 with input pack.
        bool pending_b0 = false;
        uint32_t b0_slot = 0u;
        if (n_batches > 0u && tile_has_m && !(reuse_single_batch && batch0_loaded)) {
            if (c0 == 0u && prefetched_dram_layer == cur_layer_idx) {
                nseq = prefetched_nseq;
                b0_slot = prefetched_dram_buf & 1u;
                prefetched_dram_layer = 0xFFFFFFFFu;
                pending_b0 = true;
            } else {
                b0_slot = 0u;
                nseq = issue_batch(0u, AT_MODEL_DRAM_PING_A);
                pending_b0 = true;
            }
        }

        if (!is_2d) {
            const bool xt_hit = single_m_chunk && (lyr.pre_norm == AT_NORM_NONE) &&
                                (lyr.input_l1_addr == last_xt_src) &&
                                (lyr.m_logical == last_xt_m) && (lyr.k_logical == last_xt_k) &&
                                (last_xt_mg == 1u) && (lyr.bias_in_k == last_xt_bias);
            if (!xt_hit) {
                pack_to_xtiled_parallel(tile, active, c->root_coord, lyr.input_l1_addr + c0 * lyr.k_logical * 4u,
                                        lyr.pre_norm, lyr.norm_eps, mb, nt, lyr.k_logical, lyr.k_padded,
                                        local_stage_addr, 1u, lyr.bias_in_k != 0u);
                if (single_m_chunk && lyr.pre_norm == AT_NORM_NONE) {
                    last_xt_src = lyr.input_l1_addr;
                    last_xt_m = lyr.m_logical;
                    last_xt_k = lyr.k_logical;
                    last_xt_mg = 1u;
                    last_xt_bias = lyr.bias_in_k;
                } else {
                    last_xt_src = 0u;
                    last_xt_mg = 0u;
                    last_xt_bias = 0u;
                }
            }
        } else {
            const uint32_t in_row_base = (lyr.in_hs != 0u) ? c0 : (mr0 + c0);
            pack_local_4cpu(lyr.input_l1_addr + in_row_base * lyr.k_logical * 4u, AT_MODEL_X_TILED_ADDR,
                            lyr.pre_norm, lyr.norm_eps, mb, nt, lyr.k_logical, lyr.k_padded, lyr.bias_in_k != 0u);
            last_xt_src = 0u;
            last_xt_mg = 0u;
            last_xt_bias = 0u;
        }

        if (n_batches > 0u && tile_has_m) {
            const uint32_t res_row_base = (lyr.res_hs != 0u) ? c0 : (mr0 + c0);
            const uint32_t dst_row_base = local_out ? c0 : (mr0 + c0);

            for (uint32_t b = 0u; b < n_batches; ++b) {
                const uint32_t cur_slot = (b ^ b0_slot) & 1u;
                const uint32_t nxt_slot = cur_slot ^ 1u;
                const uint32_t cur_buf = cur_slot ? AT_MODEL_DRAM_PING_B : AT_MODEL_DRAM_PING_A;
                const uint32_t nxt_buf = nxt_slot ? AT_MODEL_DRAM_PING_B : AT_MODEL_DRAM_PING_A;
                if (b == 0u) {
                    if (pending_b0) {
                        ncrisc_wait(nseq);
                        batch0_loaded = true;
                    }
                } else {
                    ncrisc_wait(nseq);
                }
                // Prefetch next batch into the disjoint ping-pong buffer, OR on the final batch of the
                // final M chunk overlap the NEXT DRAM layer's batch 0 across FPU + gather + mcast + barriers!
                if (b + 1u < n_batches) {
                    nseq = issue_batch(b + 1u, nxt_buf);
                } else if (c0 + 64u >= m_loop_end) {
                    at_issue_dram_prefetch(tile, c, cur_layer_idx + 1u, nxt_slot,
                                           prefetched_dram_layer, prefetched_dram_buf, prefetched_nseq);
                }

                const uint32_t s_off = b * strips_per_batch;
                const uint32_t b_strips =
                    (sh.strip_count - s_off < strips_per_batch) ? (sh.strip_count - s_off) : strips_per_batch;
                const uint32_t b_strip_start = uint32_t(sh.strip_start) + s_off;
                const uint32_t b_n_start = b_strip_start * 16u;
                const uint32_t b_n_count = b_strips * 16u;
                const bool use_hw_bf16 = (lyr.native_bf16_out != 0u) && (lyr.out_to_xtiled != 0u) &&
                                         (lyr.out_count == 1u) && passthrough && (!is_2d) &&
                                         (lyr.next_m_groups == 1u) && single_m_chunk;
                const uint32_t strip_xt_bytes = nt * 32u;
                const uint32_t hw_dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + b_strip_start * strip_xt_bytes;

                AuturboStripDesc sd{};
                sd.x_addr = AT_MODEL_X_TILED_ADDR;
                sd.w_base = cur_buf;
                sd.out_addr = (use_hw_bf16 && tile == 0u) ? hw_dst_l1 : AT_MODEL_STRIP_OUT_ADDR;
                sd.w_strip_bytes = lyr.strip_bytes;
                sd.n_strips = b_strips;
                sd.k_tiles = k_tiles;
                sd.nt = nt;
                sd.phases = lyr.fidelity;
                sd.w_format = lyr.weight_format;
                sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
                run_strip_local(sd);

                // Write this batch's output strips while NCRISC concurrently prefetches batch b+1.
                const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
                const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;

                if (use_hw_bf16) {
                    FENCE_L1();
                    if (tile != 0u) {
                        noc_write_sync(c->root_coord, hw_dst_l1, AT_MODEL_STRIP_OUT_ADDR, b_strips * strip_xt_bytes);
                    }
                } else if (lyr.out_to_xtiled != 0u && !is_2d) {
                    // Stage into AT_MODEL_COMPACT_BF16_ADDR so Tile 0 never clobbers AT_MODEL_X_TILED_ADDR across batches.
                    const uint32_t base_acks = noc_write_acks();
                    uint32_t exp_acks = 0u;
                    for (uint32_t s = 0u; s < b_strips; ++s) {
                        const uint32_t g_s = b_strip_start + s;
                        const uint32_t dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + g_s * strip_xt_bytes;
                        const uint32_t stg_l1 = (tile == 0u) ? dst_l1 : (local_stage_addr + s * strip_xt_bytes);
                        auto *dst32 = (uint32_t *)stg_l1;
                        for (uint32_t r = 0u; r < mb; ++r) {
                            const float *sr = strip_out + (s * nt + r) * 16u;
                            uint32_t *dr = dst32 + r * 8u;
                            for (uint32_t i = 0u; i < 16u; i += 2u) {
                                const uint32_t c0i = g_s * 16u + i;
                                float v0 = sr[i], v1 = sr[i + 1u];
                                if (bias_ptr) { v0 = q4_add(v0, bias_ptr[c0i]); v1 = q4_add(v1, bias_ptr[c0i + 1u]); }
                                if (!hw_sfpu_act) {
                                    v0 = at_apply_activation(v0, lyr.activation);
                                    v1 = at_apply_activation(v1, lyr.activation);
                                }
                                if (res_ptr) {
                                    v0 = q4_add(v0, res_ptr[(res_row_base + r) * lyr.n_logical + c0i]);
                                    v1 = q4_add(v1, res_ptr[(res_row_base + r) * lyr.n_logical + c0i + 1u]);
                                }
                                dr[i >> 1] = uint32_t(at_pack_bf16(v0)) | (uint32_t(at_pack_bf16(v1)) << 16);
                            }
                        }
                        for (uint32_t r = mb; r < nt; ++r) {
                            uint32_t *dr = dst32 + r * 8u;
                            for (uint32_t w = 0u; w < 8u; ++w) dr[w] = 0u;
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            exp_acks += noc_write_async(c->root_coord, dst_l1, stg_l1, strip_xt_bytes);
                        }
                    }
                    if (tile == 0u) FENCE_L1();
                    else if (exp_acks > 0u) AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                } else if (local_out) {
                    float *out_f32 = (float *)lyr.output_l1_addr;
                    for (uint32_t r = 0u; r < mb; ++r) {
                        for (uint32_t s = 0u; s < b_strips; ++s) {
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                const uint32_t c_idx = (b_strip_start + s) * 16u + i;
                                if (c_idx >= lyr.n_logical) continue;
                                float v = strip_out[(s * nt + r) * 16u + i];
                                if (bias_ptr) v = q4_add(v, bias_ptr[c_idx]);
                                if (!hw_sfpu_act) v = at_apply_activation(v, lyr.activation);
                                if (res_ptr) v = q4_add(v, res_ptr[(res_row_base + r) * lyr.n_logical + c_idx]);
                                out_f32[(dst_row_base + r) * lyr.n_logical + c_idx] = v;
                            }
                        }
                    }
                    FENCE_L1();
                } else if (lyr.out_count > 1u) {
                    gather_fp32_multi_output_coalesced(tile, c->my_coord, c->root_coord, local_stage_addr,
                                                       lyr, b_strip_start, b_strips, nt, mb, dst_row_base);
                } else if (passthrough && (b_n_start + b_n_count <= lyr.n_logical) && ((lyr.n_logical & 3u) == 0u)) {
                    gather_fp32_run_coalesced(tile, c->my_coord, c->root_coord, local_stage_addr,
                                              0u, b_strips, nt, mb,
                                              lyr.output_l1_addr, dst_row_base, lyr.n_logical, b_n_start);
                } else {
                    const uint32_t n_valid =
                        (b_n_start + b_n_count <= lyr.n_logical) ? b_n_count : (lyr.n_logical - b_n_start);
                    const uint32_t row_stg_b = b_n_count * 4u;
                    const uint32_t max_r_batch =
                        (48u * 1024u >= row_stg_b && row_stg_b > 0u) ? ((48u * 1024u) / row_stg_b) : 1u;
                    uint32_t rb0 = 0u;
                    while (rb0 < mb) {
                        const uint32_t rb1 = (rb0 + max_r_batch < mb) ? (rb0 + max_r_batch) : mb;
                        float *local_stage = (tile == 0u) ? (float *)lyr.output_l1_addr : (float *)local_stage_addr;
                        for (uint32_t r = rb0; r < rb1; ++r) {
                            for (uint32_t s = 0u; s < b_strips; ++s) {
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    const uint32_t c_idx = (b_strip_start + s) * 16u + i;
                                    if (c_idx >= lyr.n_logical) continue;
                                    float v = strip_out[(s * nt + r) * 16u + i];
                                    if (bias_ptr) v = q4_add(v, bias_ptr[c_idx]);
                                    if (!hw_sfpu_act) v = at_apply_activation(v, lyr.activation);
                                    if (res_ptr) v = q4_add(v, res_ptr[(res_row_base + r) * lyr.n_logical + c_idx]);
                                    if (tile == 0u) {
                                        local_stage[(dst_row_base + r) * lyr.n_logical + c_idx] = v;
                                    } else {
                                        local_stage[(r - rb0) * b_n_count + s * 16u + i] = v;
                                    }
                                }
                            }
                        }
                        FENCE_L1();
                        if (tile != 0u) {
                            const uint32_t base_acks = noc_write_acks();
                            uint32_t exp_acks = 0u;
                            for (uint32_t r = rb0; r < rb1; ++r) {
                                const uint32_t src_a = local_stage_addr + ((r - rb0) * b_n_count) * 4u;
                                const uint32_t dst_a = lyr.output_l1_addr + ((dst_row_base + r) * lyr.n_logical + b_n_start) * 4u;
                                exp_acks += noc_write_async(c->root_coord, dst_a, src_a, n_valid * 4u);
                            }
                            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        }
                        rb0 = rb1;
                    }
                }
            }
        }
        if (!is_2d && c0 + 64u < m_loop_end && active > 1u) {
            at_sync_active();
        }
    }
    // Tiles with 0 strips on this DRAM layer may still hold strips on the next DRAM layer.
    if (n_batches == 0u || !tile_has_m) {
        at_issue_dram_prefetch(tile, c, cur_layer_idx + 1u, 0u,
                               prefetched_dram_layer, prefetched_dram_buf, prefetched_nseq);
    }
}

// Collaborative multi-tile parallel pack of K_blk + V_blk (16x16 BF16 SrcA faces) into Tile 0 + single active mcast.
// Clamps K/V strip count to n_k_strips = ceil(min(64, seq - kb) / 16) so short sequences (e.g. seq=16)
// pack and broadcast only 1 strip instead of 4 empty strips.
[[gnu::noinline, maybe_unused]] static void pack_kv_blk_parallel(uint32_t tile, uint32_t active, uint32_t root_coord,
                                                   const float *K, const float *V, uint32_t seq, uint32_t hkv,
                                                   uint32_t dh, uint32_t kb, uint32_t kt_d, uint32_t d_strips,
                                                   uint32_t k_blk_strips, uint32_t k_blk_addr, uint32_t v_blk_addr,
                                                   uint32_t kv_total_bytes, uint32_t local_stage_addr) {
    const uint32_t k_rem = (kb < seq) ? (seq - kb) : 0u;
    const uint32_t n_k_valid = (k_rem < 64u) ? k_rem : 64u;
    const uint32_t n_k_strips = (n_k_valid > 0u) ? ((n_k_valid + 15u) >> 4) : 1u;
    const uint32_t kt_valid = (dh + 15u) >> 4;
    const uint32_t n_k_faces = hkv * n_k_strips * kt_valid;
    const uint32_t n_v_faces = hkv * d_strips * k_blk_strips;
    const uint32_t total_faces = n_k_faces + n_v_faces;
    const uint32_t f0 = (tile * total_faces) / active;
    const uint32_t f1 = ((tile + 1u) * total_faces) / active;
    const uint32_t kv_stride = hkv * dh;

    if (f1 > f0) {
        constexpr uint32_t MAX_BATCH_FACES = 64u; // 64 * 512 B = 32 KiB <= 48 KiB local_stage
        uint32_t f = f0;
        while (f < f1) {
            const uint32_t f_end = (f + MAX_BATCH_FACES < f1) ? (f + MAX_BATCH_FACES) : f1;
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            for (uint32_t fi = f; fi < f_end; ++fi) {
                uint32_t dst_l1 = 0u;
                uint16_t *dst_face = nullptr;
                if (fi < n_k_faces) {
                    const uint32_t kvh = fi / (n_k_strips * kt_valid);
                    const uint32_t rem = fi - kvh * (n_k_strips * kt_valid);
                    const uint32_t ks = rem / kt_valid;
                    const uint32_t kt = rem - ks * kt_valid;
                    dst_l1 = k_blk_addr + ((kvh * k_blk_strips + ks) * kt_d + kt) * 512u;
                    dst_face = (uint16_t *)((tile == 0u) ? dst_l1 : (local_stage_addr + (fi - f) * 512u));
                    const uint32_t n0 = kb + ks * 16u;
                    const uint32_t k0 = kt * 16u;
                    const uint32_t vn = (n0 < seq) ? ((seq - n0 < 16u) ? (seq - n0) : 16u) : 0u;
                    const uint32_t vk = (k0 < dh) ? ((dh - k0 < 16u) ? (dh - k0) : 16u) : 0u;
                    at_pack_bf16_srca_face_t(K + n0 * kv_stride + kvh * dh + k0, kv_stride, dst_face, vn, vk);
                } else {
                    const uint32_t vi = fi - n_k_faces;
                    dst_l1 = v_blk_addr + vi * 512u;
                    dst_face = (uint16_t *)((tile == 0u) ? dst_l1 : (local_stage_addr + (fi - f) * 512u));
                    const uint32_t kvh = vi / (d_strips * k_blk_strips);
                    const uint32_t rem = vi - kvh * (d_strips * k_blk_strips);
                    const uint32_t ds = rem / k_blk_strips;
                    const uint32_t kt = rem - ds * k_blk_strips;
                    const uint32_t k0 = kb + kt * 16u;
                    const uint32_t n0 = ds * 16u;
                    const uint32_t vk = (k0 < seq) ? ((seq - k0 < 16u) ? (seq - k0) : 16u) : 0u;
                    const uint32_t vn = (n0 < dh) ? ((dh - n0 < 16u) ? (dh - n0) : 16u) : 0u;
                    if (vk > 0u && vn > 0u) {
                        at_pack_bf16_srca_face_nt(V + k0 * kv_stride + kvh * dh + n0, kv_stride, dst_face, vk, vn);
                    } else {
                        auto *z32 = reinterpret_cast<uint32_t *>(dst_face);
                        for (uint32_t w = 0u; w < 128u; ++w) z32[w] = 0u;
                    }
                }
                if (tile != 0u) {
                    FENCE_L1();
                    exp_acks += noc_write_async(root_coord, dst_l1, local_stage_addr + (fi - f) * 512u, 512u);
                }
            }
            if (tile == 0u) {
                FENCE_L1();
            } else if (exp_acks > 0u) {
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
            f = f_end;
        }
    }
    if (active > 1u) {
        at_sync_active();
        if (!tile) {
            FENCE_L1();
            mcast_write_active(k_blk_addr, k_blk_addr, kv_total_bytes);
        }
        at_sync_active();
    }
}

// Tiled 3-TRISC Tensix FPU + 32-lane Hardware SFPU FlashAttention (BK=64, BQ<=64, O(1) L1 scratch).
// Supports both Self-Attention (seq_kv == seq_q) and Cross-Attention (seq_kv != seq_q) for all seq >= 16
// with clamped k_blk_strips, optimal 8-row-aligned tph, 32-lane HW SFPU softmax, and coalesced gathers.
[[gnu::noinline, maybe_unused]] static void run_fpu_flash_attn(uint32_t tile, uint32_t active,
                                                 const volatile AuturboConfig *c,
                                                 const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t root_coord = c->root_coord;
    const uint32_t seq_q = lyr.m_logical;
    const uint32_t seq_kv = (lyr.k_logical > 0u) ? lyr.k_logical : lyr.m_logical;
    const uint32_t hq = lyr.num_q_heads;
    const uint32_t hkv = lyr.num_kv_heads;
    const uint32_t rep = hq / hkv;
    const uint32_t dh = lyr.head_dim;
    const uint32_t kt_d = ((dh + 63u) / 64u) * 4u;
    const uint32_t d_strips = (dh + 15u) / 16u;
    const uint32_t d_pad = d_strips * 16u;
    const uint32_t k_blk_strips = (seq_kv < 64u) ? ((seq_kv + 15u) >> 4) : 4u;
    const bool causal = (AT_MODEL_HAS_FA_CAUSAL != 0u) && (lyr.causal != 0u);
    const uint32_t scale_bits = q4_bits(lyr.attn_scale);

    const uint32_t tph = at_flash_attn_opt_tph(active, hq, seq_q, d_pad);
    const uint32_t rows_per_sub = (seq_q + tph - 1u) / tph;
    const uint32_t bq_max = (rows_per_sub < 64u) ? rows_per_sub : 64u;
    const uint32_t nt_max = (bq_max + 7u) & ~7u;

    const uint32_t k_blk_bytes = at_align64(hkv * k_blk_strips * kt_d * 512u);
    const uint32_t v_blk_bytes = at_align64(hkv * d_strips * k_blk_strips * 512u);
    const uint32_t v_head_pad_bytes = (k_blk_strips < 4u) ? at_align64(d_strips * 4u * 512u) : 0u;
    const uint32_t k_blk_addr = AT_MODEL_FPU_DYN_ADDR;
    const uint32_t v_blk_addr = k_blk_addr + k_blk_bytes;
    const uint32_t v_head_pad_addr = v_blk_addr + v_blk_bytes;
    const uint32_t q_xt_addr = v_head_pad_addr + v_head_pad_bytes;
    const uint32_t p_xt_addr = q_xt_addr + at_align64(kt_d * nt_max * 32u);
    const uint32_t ml_addr = p_xt_addr + at_align64(4u * nt_max * 32u);
    const uint32_t o_acc_addr = ml_addr + at_align64(2u * nt_max * 64u);
    const uint32_t m_acc_addr = o_acc_addr + at_align64(bq_max * d_pad * 4u);
    const uint32_t l_acc_addr = m_acc_addr + at_align64(bq_max * 4u);

    const uint32_t cur_tag = (hkv << 20) | (dh << 8) | (k_blk_strips << 4) | (kt_d & 0xFu);
    if (at_fpu_dyn_dirty || (at_fpu_dyn_tag != 0u && at_fpu_dyn_tag != cur_tag)) {
        const uint32_t z_words = (k_blk_bytes + v_blk_bytes + v_head_pad_bytes) >> 2;
        auto *z32 = (uint32_t *)AT_MODEL_FPU_DYN_ADDR;
        for (uint32_t w = 0u; w < z_words; ++w) z32[w] = 0u;
        FENCE_L1();
        if (active > 1u) {
            at_sync_active();
        }
    }
    at_fpu_dyn_tag = cur_tag;
    at_fpu_dyn_dirty = false;

    const float *Q = (const float *)lyr.input_l1_addr;
    const float *K = (const float *)lyr.src1_l1_addr;
    const float *V = (const float *)lyr.src2_l1_addr;

    const uint32_t q_chunks_per_sub = (rows_per_sub + 63u) / 64u;
    const uint32_t heads_per_tile = (active >= hq) ? 1u : ((hq + active - 1u) / active);
    const uint32_t total_passes = heads_per_tile * q_chunks_per_sub;

    float m_blk_loc[64];
    float l_blk_loc[64];
    // Use 1-cycle local SRAM accumulators when bq * d_pad <= 512 to avoid uncached L1 traffic.
    float o_acc_sram[512];
    float m_acc_sram[64];
    float l_acc_sram[64];

    for (uint32_t pass = 0u; pass < total_passes; ++pass) {
        const uint32_t h_pass = pass / q_chunks_per_sub;
        const uint32_t c_pass = pass - h_pass * q_chunks_per_sub;
        bool has_work = false;
        uint32_t h = 0u, kvh = 0u, qi0 = 0u, qi1 = 0u, bq = 0u, nt = 0u;

        if (active >= hq) {
            const uint32_t used = tph * hq;
            if (tile < used) {
                h = tile / tph;
                const uint32_t sub = tile - h * tph;
                const uint32_t sub_q0 = (sub * seq_q) / tph;
                const uint32_t sub_q1 = ((sub + 1u) * seq_q) / tph;
                qi0 = sub_q0 + c_pass * 64u;
                if (qi0 < sub_q1) {
                    qi1 = (qi0 + 64u < sub_q1) ? (qi0 + 64u) : sub_q1;
                    has_work = true;
                }
            }
        } else {
            h = h_pass * active + tile;
            if (h < hq) {
                qi0 = c_pass * 64u;
                if (qi0 < seq_q) {
                    qi1 = (qi0 + 64u < seq_q) ? (qi0 + 64u) : seq_q;
                    has_work = true;
                }
            }
        }

        if (has_work) {
            kvh = h / rep;
            bq = qi1 - qi0;
            nt = (bq + 7u) & ~7u;
            // Pack this tile's Q chunk [bq, dh] -> q_xt_addr [kt_d][nt][16] BF16 (32-bit coalesced writes).
            auto *qxt32 = (uint32_t *)q_xt_addr;
            for (uint32_t kt = 0u; kt < kt_d; ++kt) {
                const uint32_t k0 = kt * 16u;
                if (k0 + 16u <= dh) {
                    for (uint32_t r = 0u; r < bq; ++r) {
                        const float *qr = Q + (qi0 + r) * (hq * dh) + h * dh + k0;
                        uint32_t *dr32 = qxt32 + (kt * nt + r) * 8u;
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            dr32[w] = uint32_t(at_pack_bf16(qr[w * 2u])) | (uint32_t(at_pack_bf16(qr[w * 2u + 1u])) << 16);
                        }
                    }
                } else if (k0 < dh) {
                    for (uint32_t r = 0u; r < bq; ++r) {
                        const float *qr = Q + (qi0 + r) * (hq * dh) + h * dh + k0;
                        uint32_t *dr32 = qxt32 + (kt * nt + r) * 8u;
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            const uint32_t b0 = (k0 + w * 2u < dh) ? at_pack_bf16(qr[w * 2u]) : 0u;
                            const uint32_t b1 = (k0 + w * 2u + 1u < dh) ? at_pack_bf16(qr[w * 2u + 1u]) : 0u;
                            dr32[w] = b0 | (b1 << 16);
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < bq; ++r) {
                        uint32_t *dr32 = qxt32 + (kt * nt + r) * 8u;
                        for (uint32_t w = 0u; w < 8u; ++w) dr32[w] = 0u;
                    }
                }
            }
            FENCE_L1();
        }

        const bool use_sram_acc = has_work && (bq * d_pad <= 512u) && (bq <= 64u);
        float *o_acc = use_sram_acc ? o_acc_sram : (float *)o_acc_addr;
        float *m_acc = use_sram_acc ? m_acc_sram : (float *)m_acc_addr;
        float *l_acc = use_sram_acc ? l_acc_sram : (float *)l_acc_addr;

        for (uint32_t kb = 0u; kb < seq_kv; kb += 64u) {
            // Ensure Tile 0 finished consuming the previous block's K_blk/V_blk before any
            // idle or causal-skipped tile overwrites Tile 0's k_blk_addr/v_blk_addr for the next block.
            if ((kb > 0u || pass > 0u) && active > 1u) {
                at_sync_active();
            }
            pack_kv_blk_parallel(tile, active, root_coord, K, V, seq_kv, hkv, dh, kb, kt_d, d_strips,
                                 k_blk_strips, k_blk_addr, v_blk_addr, k_blk_bytes + v_blk_bytes, local_stage_addr);

            if (!has_work || (causal && kb >= qi1)) {
                continue;
            }
            const uint32_t k_rem = seq_kv - kb;
            const uint32_t n_k_valid = (k_rem < 64u) ? k_rem : 64u;
            const uint32_t k_strips = (n_k_valid + 15u) / 16u;
            const bool full_unmasked = ((n_k_valid & 15u) == 0u) && (!causal || (kb + n_k_valid <= qi0));

            // 1. 3-TRISC Tensix FPU: Q_blk @ K_blk^T (+ in-place 32-lane HW SFPU Softmax when full_unmasked).
            AuturboStripDesc sd_qk{};
            sd_qk.x_addr = q_xt_addr;
            sd_qk.w_base = k_blk_addr + kvh * (k_blk_strips * kt_d * 512u);
            sd_qk.out_addr = AT_MODEL_STRIP_OUT_ADDR;
            sd_qk.w_strip_bytes = kt_d * 512u;
            sd_qk.n_strips = k_strips;
            sd_qk.k_tiles = kt_d;
            sd_qk.nt = nt;
            sd_qk.phases = 2u;
            sd_qk.w_format = AT_FMT_BF16;
            sd_qk.sfpu_act = AT_ACT_NONE;
            sd_qk.sfpu_scale_bits = scale_bits;
            sd_qk.aux_out_addr = ml_addr;
            sd_qk.mode = full_unmasked ? AT_STRIP_MODE_ATTN_QK : AT_STRIP_MODE_STD;
            run_strip_local(sd_qk);

            if (full_unmasked) {
                // P_blk is contiguous [k_strips][nt][16] in AT_MODEL_STRIP_OUT_ADDR -> parallel BF16 pack across strips 0..k_strips-1.
                const float *p_f32 = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                auto *p_dst32 = (uint32_t *)p_xt_addr;
                if (k_strips > 1u && bq >= 4u) {
                    const uint32_t strip_elems = bq * 16u;
                    const uint32_t a2 = strip_elems | (strip_elems << 16);
                    uint32_t tseq[3] = {};
                    for (uint32_t s = 1u; s < k_strips; ++s) {
                        tseq[s - 1u] = trisc_issue4(s - 1u, AT_TRISC_CMD_PACK_ROW,
                                                    AT_MODEL_STRIP_OUT_ADDR + s * nt * 64u,
                                                    p_xt_addr + s * nt * 32u, a2, AT_NORM_NONE);
                    }
                    for (uint32_t i = 0u; i < strip_elems; i += 2u) {
                        p_dst32[i >> 1] = uint32_t(at_pack_bf16(p_f32[i])) | (uint32_t(at_pack_bf16(p_f32[i + 1u])) << 16);
                    }
                    for (uint32_t s = 1u; s < k_strips; ++s) {
                        trisc_wait(s - 1u, tseq[s - 1u]);
                    }
                } else {
                    for (uint32_t s = 0u; s < k_strips; ++s) {
                        for (uint32_t r = 0u; r < bq; ++r) {
                            const float *sr = p_f32 + (s * nt + r) * 16u;
                            uint32_t *dr = p_dst32 + (s * nt + r) * 8u;
                            for (uint32_t i = 0u; i < 16u; i += 2u) {
                                dr[i >> 1] = uint32_t(at_pack_bf16(sr[i])) | (uint32_t(at_pack_bf16(sr[i + 1u])) << 16);
                            }
                        }
                    }
                }
                for (uint32_t s = k_strips; s < 4u; ++s) {
                    for (uint32_t r = 0u; r < bq; ++r) {
                        uint32_t *dr = p_dst32 + (s * nt + r) * 8u;
                        for (uint32_t w = 0u; w < 8u; ++w) dr[w] = 0u;
                    }
                }
            } else {
                at_masked_block_softmax_bf16((const float *)AT_MODEL_STRIP_OUT_ADDR, k_strips, nt, bq, qi0, kb, seq_kv,
                                             causal, m_blk_loc, l_blk_loc, (uint16_t *)p_xt_addr);
            }
            FENCE_L1();

            // 2. 3-TRISC Tensix FPU: O_blk = P_blk @ V_blk (expand only this tile's kvh via local NoC DMA when k_blk_strips < 4).
            uint32_t v_pv_base = v_blk_addr + kvh * (d_strips * 4u * 512u);
            if (k_blk_strips < 4u) {
                const uint32_t src_v_head = v_blk_addr + kvh * (d_strips * k_blk_strips * 512u);
                const uint32_t valid_v_bytes = k_blk_strips * 512u;
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                    exp_acks += noc_write_async(c->my_coord, v_head_pad_addr + ds * 4u * 512u,
                                                src_v_head + ds * valid_v_bytes, valid_v_bytes);
                }
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                FENCE();
                v_pv_base = v_head_pad_addr;
            }
            AuturboStripDesc sd_pv{};
            sd_pv.x_addr = p_xt_addr;
            sd_pv.w_base = v_pv_base;
            sd_pv.out_addr = AT_MODEL_STRIP_OUT_ADDR;
            sd_pv.w_strip_bytes = 4u * 512u;
            sd_pv.n_strips = d_strips;
            sd_pv.k_tiles = 4u;
            sd_pv.nt = nt;
            sd_pv.phases = 2u;
            sd_pv.w_format = AT_FMT_BF16;
            sd_pv.sfpu_act = AT_ACT_NONE;
            sd_pv.sfpu_scale_bits = 0u;
            sd_pv.mode = AT_STRIP_MODE_STD;
            run_strip_local(sd_pv);

            // 3. Online FlashAttention merge across BK=64 blocks.
            const float *o_blk = (const float *)AT_MODEL_STRIP_OUT_ADDR;
            const float *ml_f32 = (const float *)ml_addr;
            for (uint32_t r = 0u; r < bq; ++r) {
                const float mb = full_unmasked ? ml_f32[r * 16u] : m_blk_loc[r];
                const float lb = full_unmasked ? ml_f32[(nt + r) * 16u] : l_blk_loc[r];
                if (kb == 0u) {
                    m_acc[r] = mb;
                    l_acc[r] = lb;
                    for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                        const float *sr = o_blk + (ds * nt + r) * 16u;
                        float *dr = o_acc + r * d_pad + ds * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) dr[i] = sr[i];
                    }
                } else {
                    const float m_old = m_acc[r];
                    const float m_new = (mb > m_old) ? mb : m_old;
                    const float alpha = q4_exp(q4_sub(m_old, m_new));
                    const float beta = q4_exp(q4_sub(mb, m_new));
                    l_acc[r] = q4_fma(l_acc[r], alpha, q4_mul(lb, beta));
                    for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                        const float *sr = o_blk + (ds * nt + r) * 16u;
                        float *dr = o_acc + r * d_pad + ds * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            dr[i] = q4_fma(dr[i], alpha, q4_mul(sr[i], beta));
                        }
                    }
                    m_acc[r] = m_new;
                }
            }
        }

        if (has_work) {
            if (lyr.out_to_xtiled != 0u) {
                // Coalesced FLASH_ATTN -> BF16 multi-group x_tiled handoff into AT_MODEL_COMPACT_BF16_ADDR.
                // Sends one contiguous NoC1 write per (d_strip, dmg) segment instead of one 32B packet per row.
                const uint32_t nxt_mg = lyr.next_m_groups;
                const uint32_t nxt_max_m = (seq_q + nxt_mg - 1u) / nxt_mg;
                const uint32_t nxt_nt = (nxt_max_m + 7u) & ~7u;
                const uint32_t nxt_kt = lyr.n_padded >> 4;
                const uint32_t nxt_slice_b = nxt_kt * nxt_nt * 32u;
                for (uint32_t r = 0u; r < bq; ++r) {
                    l_blk_loc[r] = q4_recip(l_acc[r]);
                }
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                uint32_t stg_off = 0u;
                for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                    const uint32_t kt = h * d_strips + ds;
                    uint32_t r = 0u;
                    while (r < bq) {
                        const uint32_t r_abs = qi0 + r;
                        uint32_t dmg = (r_abs * nxt_mg) / seq_q;
                        while (dmg + 1u < nxt_mg && ((dmg + 1u) * seq_q) / nxt_mg <= r_abs) ++dmg;
                        const uint32_t d_mr0 = (dmg * seq_q) / nxt_mg;
                        const uint32_t d_mr1 = ((dmg + 1u) * seq_q) / nxt_mg;
                        const uint32_t loc_r0 = r_abs - d_mr0;
                        const uint32_t seg_end_abs = (qi1 < d_mr1) ? qi1 : d_mr1;
                        const uint32_t seg_rows = seg_end_abs - r_abs;
                        const uint32_t seg_bytes = seg_rows * 32u;
                        if (tile != 0u && stg_off + seg_bytes > 48u * 1024u) {
                            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            stg_off = 0u;
                        }
                        const uint32_t dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + dmg * nxt_slice_b + (kt * nxt_nt + loc_r0) * 32u;
                        const uint32_t stg_l1 = (tile == 0u) ? dst_l1 : (local_stage_addr + stg_off);
                        auto *dst32 = (uint32_t *)stg_l1;
                        for (uint32_t lr = 0u; lr < seg_rows; ++lr) {
                            const float inv_l = l_blk_loc[r + lr];
                            const float *sf = o_acc + (r + lr) * d_pad + ds * 16u;
                            uint32_t *dr = dst32 + lr * 8u;
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                const uint32_t b0 = at_pack_bf16(q4_mul(sf[w * 2u], inv_l));
                                const uint32_t b1 = at_pack_bf16(q4_mul(sf[w * 2u + 1u], inv_l));
                                dr[w] = b0 | (b1 << 16);
                            }
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            exp_acks += noc_write_async(root_coord, dst_l1, stg_l1, seg_bytes);
                            stg_off += seg_bytes;
                        }
                        r += seg_rows;
                    }
                }
                if (tile == 0u) FENCE_L1();
                else if (exp_acks > 0u) AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            } else {
                const uint32_t dh_bytes = dh * 4u;
                if (tile == 0u) {
                    float *out_f32 = (float *)lyr.output_l1_addr;
                    for (uint32_t r = 0u; r < bq; ++r) {
                        const float inv_l = q4_recip(l_acc[r]);
                        float *dr = out_f32 + (qi0 + r) * lyr.n_logical + h * dh;
                        const float *sr = o_acc + r * d_pad;
                        for (uint32_t d = 0u; d < dh; ++d) dr[d] = q4_mul(sr[d], inv_l);
                    }
                    FENCE_L1();
                } else {
                    const uint32_t max_r_batch =
                        (48u * 1024u >= dh_bytes && dh_bytes > 0u) ? ((48u * 1024u) / dh_bytes) : 1u;
                    uint32_t rb0 = 0u;
                    while (rb0 < bq) {
                        const uint32_t rb1 = (rb0 + max_r_batch < bq) ? (rb0 + max_r_batch) : bq;
                        float *stg = (float *)local_stage_addr;
                        for (uint32_t r = rb0; r < rb1; ++r) {
                            const float inv_l = q4_recip(l_acc[r]);
                            float *dr = stg + (r - rb0) * dh;
                            const float *sr = o_acc + r * d_pad;
                            for (uint32_t d = 0u; d < dh; ++d) dr[d] = q4_mul(sr[d], inv_l);
                        }
                        FENCE_L1();
                        const uint32_t base_acks = noc_write_acks();
                        uint32_t exp_acks = 0u;
                        if (lyr.n_logical == dh) {
                            const uint32_t dst_a = lyr.output_l1_addr + (qi0 + rb0) * dh_bytes;
                            exp_acks += noc_write_async(root_coord, dst_a, local_stage_addr, (rb1 - rb0) * dh_bytes);
                        } else {
                            for (uint32_t r = rb0; r < rb1; ++r) {
                                const uint32_t src_a = local_stage_addr + (r - rb0) * dh_bytes;
                                const uint32_t dst_a = lyr.output_l1_addr + ((qi0 + r) * lyr.n_logical + h * dh) * 4u;
                                exp_acks += noc_write_async(root_coord, dst_a, src_a, dh_bytes);
                            }
                        }
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        rb0 = rb1;
                    }
                }
            }
        }
    }
}

// General 3-TRISC Tensix FPU BatchedMatMul: A[1, H_a, M, K] @ B[1, H_b, K, N] (or B^T).
[[gnu::noinline, maybe_unused]] static void run_bmm_fpu(uint32_t tile, uint32_t active, uint32_t root_coord,
                                          const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    at_fpu_dyn_dirty = true;
    const uint32_t m_tot = lyr.m_logical;
    const uint32_t ha = lyr.num_q_heads;
    const uint32_t hb = lyr.num_kv_heads;
    const uint32_t rep = ha / hb;
    const uint32_t kh = lyr.head_dim;
    const uint32_t nh = lyr.n_logical / ha;
    const uint32_t kt_k = ((kh + 63u) / 64u) * 4u;
    const bool tb = (lyr.bmm_transpose_b != 0u);
    const uint32_t scale_bits = (lyr.attn_scale != 1.0f) ? q4_bits(lyr.attn_scale) : 0u;

    const uint32_t tph = (active >= ha) ? (active / ha) : 1u;
    const uint32_t rows_per_sub = (m_tot + tph - 1u) / tph;

    const uint32_t b_blk_bytes = at_align64(hb * 4u * kt_k * 512u);
    const uint32_t b_blk_addr = AT_MODEL_FPU_DYN_ADDR;
    const uint32_t a_xt_addr = b_blk_addr + b_blk_bytes;

    const float *A = (const float *)lyr.input_l1_addr;
    const float *B = (const float *)lyr.src1_l1_addr;

    const uint32_t m_chunks_per_sub = (rows_per_sub + 63u) / 64u;
    const uint32_t heads_per_tile = (active >= ha) ? 1u : ((ha + active - 1u) / active);
    const uint32_t total_passes = heads_per_tile * m_chunks_per_sub;

    for (uint32_t pass = 0u; pass < total_passes; ++pass) {
        const uint32_t h_pass = pass / m_chunks_per_sub;
        const uint32_t c_pass = pass - h_pass * m_chunks_per_sub;
        bool has_work = false;
        uint32_t h = 0u, bh = 0u, m0 = 0u, m1 = 0u, bm = 0u, nt = 0u;

        if (active >= ha) {
            const uint32_t used = tph * ha;
            if (tile < used) {
                h = tile / tph;
                const uint32_t sub = tile - h * tph;
                const uint32_t sub_m0 = (sub * m_tot) / tph;
                const uint32_t sub_m1 = ((sub + 1u) * m_tot) / tph;
                m0 = sub_m0 + c_pass * 64u;
                if (m0 < sub_m1) {
                    m1 = (m0 + 64u < sub_m1) ? (m0 + 64u) : sub_m1;
                    has_work = true;
                }
            }
        } else {
            h = h_pass * active + tile;
            if (h < ha) {
                m0 = c_pass * 64u;
                if (m0 < m_tot) {
                    m1 = (m0 + 64u < m_tot) ? (m0 + 64u) : m_tot;
                    has_work = true;
                }
            }
        }

        if (has_work) {
            bh = h / rep;
            bm = m1 - m0;
            nt = (bm + 7u) & ~7u;
            auto *axt = (uint16_t *)a_xt_addr;
            for (uint32_t kt = 0u; kt < kt_k; ++kt) {
                const uint32_t k0 = kt * 16u;
                for (uint32_t r = 0u; r < bm; ++r) {
                    const float *ar = A + (m0 + r) * (ha * kh) + h * kh + k0;
                    uint16_t *dr = axt + (kt * nt + r) * 16u;
                    for (uint32_t i = 0u; i < 16u; ++i) dr[i] = (k0 + i < kh) ? at_pack_bf16(ar[i]) : 0u;
                }
                for (uint32_t r = bm; r < nt; ++r) {
                    auto *dr32 = (uint32_t *)(axt + (kt * nt + r) * 16u);
                    for (uint32_t w = 0u; w < 8u; ++w) dr32[w] = 0u;
                }
            }
            FENCE_L1();
        }

        for (uint32_t nb = 0u; nb < nh; nb += 64u) {
            if ((nb > 0u || pass > 0u) && active > 1u) {
                at_sync_active();
            }
            const uint32_t n_rem = nh - nb;
            const uint32_t n_valid = (n_rem < 64u) ? n_rem : 64u;
            const uint32_t n_strips = (n_valid + 15u) / 16u;
            const uint32_t total_faces = hb * n_strips * kt_k;
            const uint32_t f0 = (tile * total_faces) / active;
            const uint32_t f1 = ((tile + 1u) * total_faces) / active;

            if (f1 > f0) {
                constexpr uint32_t MAX_BATCH_FACES = 64u;
                uint32_t f = f0;
                while (f < f1) {
                    const uint32_t f_end = (f + MAX_BATCH_FACES < f1) ? (f + MAX_BATCH_FACES) : f1;
                    const uint32_t base_acks = noc_write_acks();
                    uint32_t exp_acks = 0u;
                    for (uint32_t fi = f; fi < f_end; ++fi) {
                        const uint32_t hbi = fi / (n_strips * kt_k);
                        const uint32_t rem = fi - hbi * (n_strips * kt_k);
                        const uint32_t ns = rem / kt_k;
                        const uint32_t kt = rem - ns * kt_k;
                        const uint32_t dst_l1 = b_blk_addr + ((hbi * 4u + ns) * kt_k + kt) * 512u;
                        auto *dst_face = (uint16_t *)((tile == 0u) ? dst_l1 : (local_stage_addr + (fi - f) * 512u));
                        const uint32_t n0 = nb + ns * 16u;
                        const uint32_t k0 = kt * 16u;
                        const uint32_t vn = (n0 < nh) ? ((nh - n0 < 16u) ? (nh - n0) : 16u) : 0u;
                        const uint32_t vk = (k0 < kh) ? ((kh - k0 < 16u) ? (kh - k0) : 16u) : 0u;
                        if (tb) {
                            at_pack_bf16_srca_face_t(B + n0 * (hb * kh) + hbi * kh + k0, hb * kh, dst_face, vn, vk);
                        } else {
                            at_pack_bf16_srca_face_nt(B + k0 * (hb * nh) + hbi * nh + n0, hb * nh, dst_face, vk, vn);
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            exp_acks += noc_write_async(root_coord, dst_l1, local_stage_addr + (fi - f) * 512u, 512u);
                        }
                    }
                    if (tile == 0u) {
                        FENCE_L1();
                    } else if (exp_acks > 0u) {
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                    }
                    f = f_end;
                }
            }
            if (active > 1u) {
                at_sync_active();
                if (!tile) {
                    FENCE_L1();
                    mcast_write_active(b_blk_addr, b_blk_addr, b_blk_bytes);
                }
                at_sync_active();
            }

            if (!has_work) continue;
            AuturboStripDesc sd{};
            sd.x_addr = a_xt_addr;
            sd.w_base = b_blk_addr + bh * (4u * kt_k * 512u);
            sd.out_addr = AT_MODEL_STRIP_OUT_ADDR;
            sd.w_strip_bytes = kt_k * 512u;
            sd.n_strips = n_strips;
            sd.k_tiles = kt_k;
            sd.nt = nt;
            sd.phases = 2u;
            sd.w_format = AT_FMT_BF16;
            sd.sfpu_act = AT_ACT_NONE;
            sd.sfpu_scale_bits = scale_bits;
            sd.mode = AT_STRIP_MODE_STD;
            run_strip_local(sd);

            if (tile == 0u) {
                const auto *src32 = (const uint32_t *)AT_MODEL_STRIP_OUT_ADDR;
                auto *dst32 = (uint32_t *)lyr.output_l1_addr;
                for (uint32_t ns = 0u; ns < n_strips; ++ns) {
                    const uint32_t col0 = nb + ns * 16u;
                    const uint32_t vn = (col0 + 16u <= nh) ? 16u : (nh - col0);
                    for (uint32_t r = 0u; r < bm; ++r) {
                        const uint32_t *sr = src32 + (ns * nt + r) * 16u;
                        uint32_t *dr = dst32 + (m0 + r) * lyr.n_logical + h * nh + col0;
                        for (uint32_t i = 0u; i < vn; ++i) dr[i] = sr[i];
                    }
                }
                FENCE_L1();
            } else {
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t ns = 0u; ns < n_strips; ++ns) {
                    const uint32_t col0 = nb + ns * 16u;
                    const uint32_t vn = (col0 + 16u <= nh) ? 16u : (nh - col0);
                    for (uint32_t r = 0u; r < bm; ++r) {
                        const uint32_t src_a = AT_MODEL_STRIP_OUT_ADDR + (ns * nt + r) * 64u;
                        const uint32_t dst_a = lyr.output_l1_addr + ((m0 + r) * lyr.n_logical + h * nh + col0) * 4u;
                        exp_acks += noc_write_async(root_coord, dst_a, src_a, vn * 4u);
                    }
                }
                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
        }
    }
}

// Compact M3 extended-primitive dispatcher (Pool2d, Resize, GridSample, Gather, AdaRMSNorm,
// Tier-3 DRAM Spill on NoC1, Tier-3 DRAM Load via NCRISC NoC0). Gated by AT_MODEL_HAS_EXT_OPS
// so models not using op_kind >= 8 incur zero BRISC code size overhead.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_ext_op(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c, const AtLayerDesc &lyr,
    uint32_t local_stage_addr, uint32_t &prefetched_dram_layer, uint32_t &prefetched_nseq) {
    if (lyr.op_kind == AT_KOP_DRAM_SPILL) {
        const uint32_t raw_bytes = lyr.m_logical * lyr.n_logical * 4u;
        const uint32_t eff_bytes = at_align64((raw_bytes >= 2048u) ? raw_bytes : 2048u);
        const uint32_t ch = lyr.gated_mode & 7u;
        if (lyr.in_hs != 0u || tile == 0u) {
            if (raw_bytes < eff_bytes && eff_bytes <= 48u * 1024u) {
                const auto *src32 = (const uint32_t *)lyr.input_l1_addr;
                auto *stg32 = (uint32_t *)local_stage_addr;
                const uint32_t raw_w = raw_bytes >> 2;
                const uint32_t eff_w = eff_bytes >> 2;
                for (uint32_t i = 0u; i < raw_w; ++i) stg32[i] = src32[i];
                for (uint32_t i = raw_w; i < eff_w; ++i) stg32[i] = 0u;
                FENCE_L1();
                noc1_dram_write_sync(c->dram_noc1[ch], lyr.dram_base_offset, local_stage_addr, eff_bytes);
            } else {
                FENCE_L1();
                noc1_dram_write_sync(c->dram_noc1[ch], lyr.dram_base_offset, lyr.input_l1_addr, eff_bytes);
            }
        }
        if (active > 1u && lyr.in_hs == 0u) {
            at_sync_active();
        }
        return true;
    }
    if (lyr.op_kind == AT_KOP_DRAM_LOAD) {
        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
            if (prefetched_dram_layer != 0xFFFFFFFFu) {
                ncrisc_wait(prefetched_nseq);
                prefetched_dram_layer = 0xFFFFFFFFu;
            }
        }
        const uint32_t raw_bytes = lyr.m_logical * lyr.n_logical * 4u;
        const uint32_t eff_bytes = at_align64((raw_bytes >= 2048u) ? raw_bytes : 2048u);
        const uint32_t ch = lyr.gated_mode & 7u;
        if (lyr.out_hs != 0u || tile == 0u) {
            if (raw_bytes < eff_bytes && eff_bytes <= 48u * 1024u) {
                const uint32_t nseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[ch],
                                                    lyr.dram_base_offset, local_stage_addr, eff_bytes);
                ncrisc_wait(nseq);
                const auto *stg32 = (const uint32_t *)local_stage_addr;
                auto *dst32 = (uint32_t *)lyr.output_l1_addr;
                const uint32_t raw_w = raw_bytes >> 2;
                for (uint32_t i = 0u; i < raw_w; ++i) dst32[i] = stg32[i];
                FENCE_L1();
            } else {
                const uint32_t nseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[ch],
                                                    lyr.dram_base_offset, lyr.output_l1_addr, eff_bytes);
                ncrisc_wait(nseq);
                FENCE_L1();
            }
        }
        return false;
    }

    const uint32_t r0 = (tile * lyr.m_logical) / active;
    const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
    if (r1 <= r0) {
        return false;
    }
    const uint32_t row_bytes = lyr.n_logical * 4u;
    const uint32_t max_batch = (48u * 1024u >= row_bytes && row_bytes > 0u) ? ((48u * 1024u) / row_bytes) : 1u;
    uint32_t rb = r0;
    while (rb < r1) {
        const uint32_t rb_end = (rb + max_batch < r1) ? (rb + max_batch) : r1;
        for (uint32_t r = rb; r < rb_end; ++r) {
            float *dst_row = (tile == 0u) ? ((float *)lyr.output_l1_addr + r * lyr.n_logical)
                                          : ((float *)local_stage_addr + (r - rb) * lyr.n_logical);
            if (lyr.op_kind == AT_KOP_POOL2D) {
                at_pool2d_one_row((const float *)lyr.input_l1_addr, dst_row,
                                  lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_w_out, lyr.im2col_kh, lyr.im2col_kw,
                                  lyr.im2col_sh, lyr.im2col_sw, lyr.im2col_ph, lyr.im2col_pw,
                                  lyr.gated_mode, lyr.attn_scale, r);
            } else if (lyr.op_kind == AT_KOP_RESIZE) {
                at_resize_one_row((const float *)lyr.input_l1_addr, dst_row,
                                  lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_h_out, lyr.im2col_w_out,
                                  lyr.gated_mode, lyr.attn_scale, lyr.norm_eps, r);
            } else if (lyr.op_kind == AT_KOP_GRID_SAMPLE) {
                at_grid_sample_one_row((const float *)lyr.input_l1_addr, (const float *)lyr.src1_l1_addr, dst_row,
                                       lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in, lyr.gated_mode, r);
            } else if (lyr.op_kind == AT_KOP_GATHER) {
                const auto *tbl = (const uint32_t *)(lyr.aux_l1_addr ? lyr.aux_l1_addr : lyr.input_l1_addr);
                const auto *idx = (const uint32_t *)(lyr.aux_l1_addr ? lyr.input_l1_addr : lyr.src1_l1_addr);
                const uint32_t vocab = lyr.im2col_h_in ? lyr.im2col_h_in : lyr.k_logical;
                at_gather_one_row(tbl, idx, reinterpret_cast<uint32_t *>(dst_row), vocab, lyr.n_logical,
                                  lyr.gated_mode, r);
            } else if (lyr.op_kind == AT_KOP_ADARMS_NORM) {
                const float *x_in = (const float *)lyr.input_l1_addr + r * lyr.k_logical;
                const uint32_t cond_off = (lyr.gated_mode != 0u) ? (r * lyr.k_logical) : 0u;
                const float *sc = lyr.src1_l1_addr ? ((const float *)lyr.src1_l1_addr + cond_off) : nullptr;
                const float *sh = lyr.src2_l1_addr ? ((const float *)lyr.src2_l1_addr + cond_off) : nullptr;
                const float *gm = lyr.aux_l1_addr ? (const float *)lyr.aux_l1_addr : nullptr;
                at_adarms_norm_row(x_in, sc, sh, gm, dst_row, lyr.k_logical, lyr.norm_eps);
            }
        }
        FENCE_L1();
        if (tile != 0u) {
            noc_write_sync(c->root_coord, lyr.output_l1_addr + rb * row_bytes, local_stage_addr,
                           (rb_end - rb) * row_bytes);
        }
        rb = rb_end;
    }
    return false;
}

#if AT_MODEL_HAS_TIER3_ACT

#ifndef AT_MODEL_TIER3_SPLIT_BUF
#define AT_MODEL_TIER3_SPLIT_BUF 0u
#endif
#ifndef AT_MODEL_TIER3_BUF_BYTES
#define AT_MODEL_TIER3_BUF_BYTES AT_MODEL_TIER3_IN_BYTES
#endif

static inline void tier3_partition_buf(uint32_t out_stride, uint32_t aux_stride,
                                       uint32_t &in_addr, uint32_t &in_bytes,
                                       uint32_t &out_addr, uint32_t &aux_addr, uint32_t &aux_bytes) {
    if constexpr (AT_MODEL_TIER3_SPLIT_BUF != 0u) {
        const uint32_t end_a = AT_MODEL_TIER3_BUF_ADDR + AT_MODEL_TIER3_BUF_BYTES;
        out_addr = (out_stride > 0u) ? (end_a - out_stride) : end_a;
        aux_addr = (aux_stride > 0u && out_addr >= AT_MODEL_TIER3_BUF_ADDR + aux_stride)
                       ? (out_addr - aux_stride)
                       : out_addr;
        aux_bytes = out_addr - aux_addr;
        in_addr = AT_MODEL_TIER3_BUF_ADDR;
        in_bytes = aux_addr - AT_MODEL_TIER3_BUF_ADDR;
    } else {
        in_addr = AT_MODEL_TIER3_IN_ADDR;
        in_bytes = AT_MODEL_TIER3_IN_BYTES;
        out_addr = AT_MODEL_TIER3_OUT_ADDR;
        aux_addr = AT_MODEL_TIER3_RES_ADDR;
        aux_bytes = AT_MODEL_TIER3_RES_BYTES;
    }
}

// Tier-3 Row-Striped GDDR6 BF16 Streaming Helpers (100% Dual-NoC separated):
//   - All GDDR6 READs go through NCRISC on NoC 0 (Design (A) guarded, SYS-1419 >=2 KiB & 64B aligned).
//   - All GDDR6 WRITEs go through BRISC on NoC 1 (noc1_dram_write_sync, SYS-1419 tail-safe 16 KiB chunks).
//   - Stripe `s` lives on channel `s & 7u` at byte offset `base + (s >> 3) * row_stride`.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_read_stripe(
    const volatile AuturboConfig *c, uint32_t base, uint32_t row_stride,
    uint32_t stripe_idx, uint32_t dst_l1) {
    const uint32_t ch = stripe_idx & 7u;
    const uint32_t off = base + (stripe_idx >> 3) * row_stride;
    const uint32_t seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[ch], off, dst_l1, row_stride);
    ncrisc_wait(seq);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_read_stripe_win(
    const volatile AuturboConfig *c, uint32_t base, uint32_t row_stride,
    uint32_t stripe_idx, uint32_t win_off, uint32_t win_bytes, uint32_t dst_l1) {
    const uint32_t ch = stripe_idx & 7u;
    const uint32_t off = base + (stripe_idx >> 3) * row_stride + win_off;
    const uint32_t seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[ch], off, dst_l1, win_bytes);
    ncrisc_wait(seq);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static uint32_t tier3_write_stripe_async(
    const volatile AuturboConfig *c, uint32_t base, uint32_t row_stride,
    uint32_t stripe_idx, uint32_t src_l1) {
    FENCE_L1();
    const uint32_t ch = stripe_idx & 7u;
    const uint32_t off = base + (stripe_idx >> 3) * row_stride;
    return noc1_dram_write_async(c->dram_noc1[ch], off, src_l1, row_stride);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_write_stripe(
    const volatile AuturboConfig *c, uint32_t base, uint32_t row_stride,
    uint32_t stripe_idx, uint32_t src_l1) {
    FENCE_L1();
    const uint32_t ch = stripe_idx & 7u;
    const uint32_t off = base + (stripe_idx >> 3) * row_stride;
    noc1_dram_write_sync(c->dram_noc1[ch], off, src_l1, row_stride);
}

// SYS-1419-safe replicated 8-channel aux DRAM read (FP32 gamma/beta, RoPE cos/sin, or Gather table).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_read_aux(
    const volatile AuturboConfig *c, uint32_t tile, uint32_t aux_base,
    uint32_t off, uint32_t bytes, uint32_t dst_l1) {
    const uint32_t ch = tile & 7u;
    const uint32_t read_b = at_align64((bytes >= 2048u) ? bytes : 2048u);
    const uint32_t seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[ch],
                                       aux_base + off, dst_l1, read_b);
    ncrisc_wait(seq);
}

struct Tier3StripeCache {
    uint32_t last_tag;
    uint32_t last_addr;
    uint32_t tags[16];
    uint32_t lru[16];
    uint32_t n_slots;
    uint32_t tick;
    uint32_t l1_base;
    uint32_t dram_base;
    uint32_t row_stride;
};

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_cache_init(
    Tier3StripeCache &sc, uint32_t l1_base, uint32_t l1_bytes,
    uint32_t dram_base, uint32_t row_stride) {
    uint32_t n = (row_stride > 0u) ? (l1_bytes / row_stride) : 1u;
    if (n == 0u) n = 1u;
    if (n > 16u) n = 16u;
    sc.last_tag = 0xFFFFFFFFu;
    sc.last_addr = l1_base;
    sc.n_slots = n;
    sc.tick = 0u;
    sc.l1_base = l1_base;
    sc.dram_base = dram_base;
    sc.row_stride = row_stride;
    for (uint32_t i = 0u; i < n; ++i) {
        sc.tags[i] = 0xFFFFFFFFu;
        sc.lru[i] = 0u;
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static uint32_t tier3_cache_get_slow(
    const volatile AuturboConfig *c, Tier3StripeCache &sc, uint32_t stripe_idx) {
    for (uint32_t i = 0u; i < sc.n_slots; ++i) {
        if (sc.tags[i] == stripe_idx) {
            sc.lru[i] = ++sc.tick;
            const uint32_t addr = sc.l1_base + i * sc.row_stride;
            sc.last_tag = stripe_idx;
            sc.last_addr = addr;
            return addr;
        }
    }
    uint32_t best = 0u;
    uint32_t min_lru = sc.lru[0];
    for (uint32_t i = 1u; i < sc.n_slots; ++i) {
        if (sc.lru[i] < min_lru) {
            min_lru = sc.lru[i];
            best = i;
        }
    }
    const uint32_t dst_l1 = sc.l1_base + best * sc.row_stride;
    tier3_read_stripe(c, sc.dram_base, sc.row_stride, stripe_idx, dst_l1);
    sc.tags[best] = stripe_idx;
    sc.lru[best] = ++sc.tick;
    sc.last_tag = stripe_idx;
    sc.last_addr = dst_l1;
    return dst_l1;
}

static inline uint32_t tier3_cache_get(
    const volatile AuturboConfig *c, Tier3StripeCache &sc, uint32_t stripe_idx) {
    if (stripe_idx == sc.last_tag) [[likely]] {
        return sc.last_addr;
    }
    return tier3_cache_get_slow(c, sc, stripe_idx);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_zero_tail(
    uint32_t base_addr, uint32_t valid_bytes, uint32_t total_bytes) {
    if (valid_bytes >= total_bytes) return;
    uint32_t b = valid_bytes;
    auto *p8 = (uint8_t *)base_addr;
    while (b < total_bytes && (b & 3u) != 0u) {
        p8[b++] = 0u;
    }
    auto *p32 = (uint32_t *)(base_addr + b);
    const uint32_t n32 = (total_bytes - b) >> 2;
    for (uint32_t i = 0u; i < n32; ++i) p32[i] = 0u;
    b += n32 << 2;
    while (b < total_bytes) p8[b++] = 0u;
}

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
    uint32_t mode;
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

static inline uint32_t at_align16_unit(uint32_t elem_bytes) {
    if ((elem_bytes & 15u) == 0u) return 1u;
    if ((elem_bytes & 7u) == 0u) return 2u;
    if ((elem_bytes & 3u) == 0u) return 4u;
    if ((elem_bytes & 1u) == 0u) return 8u;
    return 16u;
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_write_desc(
    const void *desc, uint32_t words) {
    volatile uint32_t *dst = (volatile uint32_t *)AT_MM_DESC_ADDR;
    const auto *src = (const uint32_t *)desc;
    for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
    FENCE_L1();
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static float at_t3_q4_silu(float x) {
    return q4_silu(x);
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static float at_t3_q4_sigmoid(float x) {
    return q4_sigmoid(x);
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static float at_t3_gelu_tanh(float x) {
    return at_gelu_tanh(x);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static float at_t3_eval_gated(
    float va, float vb, uint32_t mode, float c0 = 0.0f, float c1 = 0.0f) {
    if (mode == 1u) return q4_mul(at_t3_q4_silu(va), vb);
    if (mode == 2u) return q4_mul(at_t3_gelu_tanh(va), vb);
    if (mode == 3u) return q4_mul(va, vb);
    if (mode == 4u) return q4_add(va, vb);
    if (mode == 5u) return (va > 0.0f) ? va : 0.0f;
    if (mode == 6u) return at_t3_q4_silu(va);
    if (mode == 7u) return at_t3_gelu_tanh(va);
    if (mode == AT_GATED_SIGMOID) return at_t3_q4_sigmoid(va);
    if (mode >= AT_GATED_DIV) return at_gated_eval_ext_f32(va, vb, mode, c0, c1);
    return va;
}

static inline float at_t3_apply_act(float x, uint32_t act) {
    if (act == AT_ACT_SILU) return at_t3_q4_silu(x);
    if (act == AT_ACT_RELU) return (x > 0.0f) ? x : 0.0f;
    if (act == AT_ACT_GELU) return at_t3_gelu_tanh(x);
    return x;
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_pack_small_cin_row(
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

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_pack_wi_reuse_rows(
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

    const auto zero_tile_row = [](uint32_t *df) {
        df[0] = 0u; df[1] = 0u; df[2] = 0u; df[3] = 0u;
        df[4] = 0u; df[5] = 0u; df[6] = 0u; df[7] = 0u;
    };

    for (uint32_t r = 0u; r < d.kh_count; ++r) {
        const uint32_t row_ptr = d.row_ptrs[r];
        const uint32_t kt_kr = (d.kr_base + r) * d.kw * c_tiles;
        uint32_t *xt_kr = xt32 + kt_kr * nt8;
        if (row_ptr == 0u) {
            const uint32_t kw_ct = d.kw * c_tiles;
            for (uint32_t kt = 0u; kt < kw_ct; ++kt) {
                uint32_t *df = xt_kr + kt * nt8 + (p0 << 3);
                for (uint32_t p = p0; p < p1; ++p, df += 8u) {
                    zero_tile_row(df);
                }
            }
            continue;
        }
        if (has_left_pad) {
            for (uint32_t p = p0; p < p1; ++p) {
                const int32_t w_base = int32_t((d.wo0 + p) * sw) - int32_t(d.pw);
                if (w_base >= 0) break;
                const uint32_t kc_lim = (uint32_t(-w_base) < d.kw) ? uint32_t(-w_base) : d.kw;
                for (uint32_t kc = 0u; kc < kc_lim; ++kc) {
                    uint32_t *df = xt_kr + kc * c_nt8 + (p << 3);
                    for (uint32_t ct = 0u; ct < c_tiles; ++ct, df += nt8) {
                        zero_tile_row(df);
                    }
                }
            }
        }
        if (has_right_pad) {
            for (int32_t p = int32_t(p1) - 1; p >= int32_t(p0); --p) {
                const int32_t w_base = int32_t((d.wo0 + uint32_t(p)) * sw) - int32_t(d.pw);
                if (w_base + int32_t(d.kw) <= int32_t(d.w_in)) break;
                const uint32_t kc_start = (w_base < int32_t(d.w_in)) ? uint32_t(int32_t(d.w_in) - w_base) : 0u;
                for (uint32_t kc = kc_start; kc < d.kw; ++kc) {
                    uint32_t *df = xt_kr + kc * c_nt8 + (uint32_t(p) << 3);
                    for (uint32_t ct = 0u; ct < c_tiles; ++ct, df += nt8) {
                        zero_tile_row(df);
                    }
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

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void at_t3_pack_xt_brisc(
    const AtT3PackDesc &d, uint32_t n_cpus) {
    const uint32_t p0 = 0u;
    const uint32_t p1 = d.mb / n_cpus;
    const bool in_dram = (d.flags & 1u) != 0u;
    const bool do_tail_zero = (d.flags & 2u) != 0u;
    const uint32_t k_tiles = d.k_padded >> 4;
    auto *xt32 = (uint32_t *)d.x_addr;
    auto *xt16 = (uint16_t *)d.x_addr;

    const auto zero_tile_row = [](uint32_t *df) {
        df[0] = 0u; df[1] = 0u; df[2] = 0u; df[3] = 0u;
        df[4] = 0u; df[5] = 0u; df[6] = 0u; df[7] = 0u;
    };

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
                            for (uint32_t p = p0; p < p1; ++p) {
                                zero_tile_row(xt32 + (kt * d.nt + p) * 8u);
                            }
                        }
                        continue;
                    }
                    for (uint32_t kc = 0u; kc < d.kw; ++kc) {
                        const uint32_t kt_tap0 = kt_kr + kc * c_tiles;
                        for (uint32_t p = p0; p < p1; ++p) {
                            const int32_t wi = int32_t((d.wo0 + p) * d.sw + kc * d.dw) - int32_t(d.pw);
                            if (wi < 0 || wi >= int32_t(d.w_in)) {
                                for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                                    zero_tile_row(xt32 + ((kt_tap0 + ct) * d.nt + p) * 8u);
                                }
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
                    for (uint32_t p = p0; p < p1; ++p) {
                        zero_tile_row(xt32 + (kt * d.nt + p) * 8u);
                    }
                }
            }
        }
        if (do_tail_zero && d.mb < d.nt) {
            const uint32_t kt1 = k_tiles / n_cpus;
            for (uint32_t kt = 0u; kt < kt1; ++kt) {
                for (uint32_t p = d.mb; p < d.nt; ++p) {
                    zero_tile_row(xt32 + (kt * d.nt + p) * 8u);
                }
            }
        }
        return;
    }

    if (do_tail_zero) {
        if (p1 > p0) {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                for (uint32_t p = p0; p < p1; ++p) {
                    zero_tile_row(xt32 + (kt * d.nt + p) * 8u);
                }
            }
        }
        if (d.mb < d.nt) {
            const uint32_t kt1 = k_tiles / n_cpus;
            for (uint32_t kt = 0u; kt < kt1; ++kt) {
                for (uint32_t p = d.mb; p < d.nt; ++p) {
                    zero_tile_row(xt32 + (kt * d.nt + p) * 8u);
                }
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

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_scatter_brisc(
    const AtT3ScatterDesc &d, uint32_t n_cpus) {
    const uint32_t act = d.act_flags & 0xFFu;
    const bool use_hw_bf16 = (d.act_flags & (1u << 8)) != 0u;
    const bool out_dram = (d.act_flags & (1u << 9)) != 0u;
    const bool res_dram = (d.act_flags & (1u << 10)) != 0u;
    const bool hw_sfpu_act = (d.act_flags & (1u << 11)) != 0u;
    const bool res_l1 = (d.act_flags & (1u << 12)) != 0u;
    const bool post_res_act = (d.act_flags & (1u << 13)) != 0u;
    const bool cout_aligned16 = ((d.c_out & 15u) == 0u) && (d.c_out > 0u);
    const bool split_s = (n_cpus == 4u) && (d.mb < 4u) && (d.step_strips >= 4u) && cout_aligned16;

    const uint32_t s1 = split_s ? (d.step_strips / 4u) : d.step_strips;
    const uint32_t p1 = split_s ? d.mb : (d.mb / n_cpus);
    if (s1 == 0u || p1 == 0u) return;

    if (use_hw_bf16) {
        if (cout_aligned16 && ((d.dst_addr & 3u) == 0u)) {
            for (uint32_t s = 0u; s < s1; ++s) {
                const uint32_t c_base = (d.g_s0 + s) * 16u;
                const auto *so_s = (const uint32_t *)(d.src_addr + s * d.nt * 32u);
                for (uint32_t p = 0u; p < p1; ++p) {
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
            for (uint32_t s = 0u; s < s1; ++s) {
                const uint32_t c_base = (d.g_s0 + s) * 16u;
                const uint32_t c_valid =
                    (c_base + 16u <= d.c_out) ? 16u : ((c_base < d.c_out) ? (d.c_out - c_base) : 0u);
                for (uint32_t p = 0u; p < p1; ++p) {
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

    for (uint32_t s = 0u; s < s1; ++s) {
        const uint32_t c_base = (d.g_s0 + s) * 16u;
        const uint32_t c_valid =
            (c_base + 16u <= d.c_out) ? 16u : ((c_base < d.c_out) ? (d.c_out - c_base) : 0u);
        if (bias_ptr) {
            for (uint32_t i = 0u; i < c_valid; ++i) b_loc[i] = bias_ptr[c_base + i];
        }
        if (out_dram && cout_aligned16 && ((d.dst_addr & 3u) == 0u)) {
            const bool res16_aligned = res_dram && ((uintptr_t(res16) & 3u) == 0u);
            for (uint32_t p = 0u; p < p1; ++p) {
                const float *sr = so32 + (s * d.nt + p) * 16u;
                const uint32_t pix_off = p * d.c_out + c_base;
                auto *d32 = (uint32_t *)(d.dst_addr + pix_off * 2u);
                const uint32_t *r32p = res16_aligned ? (const uint32_t *)(res16 + pix_off) : nullptr;
                for (uint32_t i = 0u; i < 16u; i += 2u) {
                    float v0 = sr[i], v1 = sr[i + 1u];
                    if (bias_ptr) { v0 = q4_add(v0, b_loc[i]); v1 = q4_add(v1, b_loc[i + 1u]); }
                    if (pre_act) { v0 = at_t3_apply_act(v0, act); v1 = at_t3_apply_act(v1, act); }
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
                    if (post_act) { v0 = at_t3_apply_act(v0, act); v1 = at_t3_apply_act(v1, act); }
                    d32[i >> 1] = uint32_t(at_bh_pack_bf16(v0)) | (uint32_t(at_bh_pack_bf16(v1)) << 16);
                }
            }
        } else {
            auto *out16 = out_dram ? (uint16_t *)d.dst_addr : nullptr;
            auto *out32 = (!out_dram) ? (float *)d.dst_addr : nullptr;
            for (uint32_t p = 0u; p < p1; ++p) {
                const float *sr = so32 + (s * d.nt + p) * 16u;
                const uint32_t pix_off = p * d.c_out + c_base;
                for (uint32_t i = 0u; i < c_valid; ++i) {
                    float v = sr[i];
                    if (bias_ptr) v = q4_add(v, b_loc[i]);
                    if (pre_act) v = at_t3_apply_act(v, act);
                    if (res_dram) v = q4_add(v, at_bf16_to_f32(res16[pix_off + i]));
                    else if (res32) v = q4_add(v, res32[pix_off + i]);
                    if (post_act) v = at_t3_apply_act(v, act);
                    if (out_dram) out16[pix_off + i] = at_bh_pack_bf16(v);
                    else out32[pix_off + i] = v;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void at_t3_pool_max_brisc(
    const AtT3PoolMaxDesc &d, uint32_t n_cpus) {
    const uint32_t n_pairs = d.cb >> 1;
    const uint32_t my_pairs = n_pairs / n_cpus;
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
            auto *vp32 = (uint32_t *)(d.vpool_addr + iw * d.cb * 2u);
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
                const auto *sp32 = (const uint32_t *)(d.row_ptrs[b] + col_off_b);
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
            auto *dp32 = (uint32_t *)(d.out_row_addr + wo * d.c_in * 2u);
            const int32_t x_lo = int32_t(wo * d.sw) - int32_t(d.pw);
            const int32_t cx0 = (x_lo > 0) ? x_lo : 0;
            const int32_t cx1 = (x_lo + int32_t(d.kw) < int32_t(d.w_in)) ? (x_lo + int32_t(d.kw)) : int32_t(d.w_in);
            if (!valid_h || cx1 <= cx0) {
                for (uint32_t j = 0u; j < my_pairs; ++j) dp32[j] = 0u;
                continue;
            }
            const auto *vp0 = (const uint32_t *)(d.vpool_addr + (uint32_t(cx0) - d.wi_min) * d.cb * 2u);
            for (uint32_t j = 0u; j < my_pairs; ++j) {
                const uint32_t w = vp0[j];
                acc[2u * j] = int32_t(int16_t(w & 0xFFFFu));
                acc[2u * j + 1u] = int32_t(int16_t(w >> 16));
            }
            for (int32_t wi = cx0 + 1; wi < cx1; ++wi) {
                const auto *vp = (const uint32_t *)(d.vpool_addr + (uint32_t(wi) - d.wi_min) * d.cb * 2u);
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

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void at_t3_softmax_sram(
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

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_eltwise_brisc(
    const AtT3EltDesc &d, uint32_t n_cpus) {
    if (d.kind == 2u) {
        uint32_t p1 = 0u;
        if ((d.c0 & 1u) == 0u) {
            p1 = d.count / n_cpus;
        } else {
            const uint32_t n_p2 = (d.count + 1u) >> 1;
            p1 = (n_p2 / n_cpus) << 1;
            if (p1 > d.count) p1 = d.count;
        }
        at_t3_softmax_sram(d.a_addr, d.out_addr, d.c0, 0u, p1);
        return;
    }
    if (d.kind == 0u) {
        const uint32_t c_out = d.c0 + d.c1;
        if ((d.c0 & 1u) == 0u && (d.c1 & 1u) == 0u &&
            ((d.a_addr & 3u) == 0u) && ((d.b_addr & 3u) == 0u) && ((d.out_addr & 3u) == 0u)) {
            const uint32_t p1 = d.count / n_cpus;
            const uint32_t n0 = d.c0 >> 1;
            const uint32_t n1 = d.c1 >> 1;
            const uint32_t nout = c_out >> 1;
            const auto *a32 = (const uint32_t *)d.a_addr;
            const auto *b32 = (const uint32_t *)d.b_addr;
            auto *o32 = (uint32_t *)d.out_addr;
            for (uint32_t p = 0u; p < p1; ++p) {
                const uint32_t *sa = a32 + p * n0;
                const uint32_t *sb = b32 + p * n1;
                uint32_t *do0 = o32 + p * nout;
                for (uint32_t i = 0u; i < n0; ++i) do0[i] = sa[i];
                uint32_t *do1 = do0 + n0;
                for (uint32_t i = 0u; i < n1; ++i) do1[i] = sb[i];
            }
        } else {
            const uint32_t n_p2 = (d.count + 1u) >> 1;
            uint32_t p1 = (n_p2 / n_cpus) << 1;
            if (p1 > d.count) p1 = d.count;
            const auto *a16 = (const uint16_t *)d.a_addr;
            const auto *b16 = (const uint16_t *)d.b_addr;
            auto *o16 = (uint16_t *)d.out_addr;
            for (uint32_t p = 0u; p < p1; ++p) {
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
    const uint32_t j1 = n_pairs / n_cpus;
    const auto *a32 = (const uint32_t *)d.a_addr;
    const auto *b32 = is_binary ? (const uint32_t *)d.b_addr : nullptr;
    auto *o32 = (uint32_t *)d.out_addr;
    if (mode == AT_GATED_SIGMOID) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = at_t3_q4_sigmoid(at_bf16_to_f32(uint16_t(wa)));
            const float y1 = at_t3_q4_sigmoid(at_bf16_to_f32(uint16_t(wa >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_ADD) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_add(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_add(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SUB) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_sub(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_sub(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_MUL) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SCALE) {
        const float sc = q4_float(d.c0);
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), sc);
            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), sc);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_ADD_CONST) {
        const float sc = q4_float(d.c0);
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = q4_add(at_bf16_to_f32(uint16_t(wa)), sc);
            const float y1 = q4_add(at_bf16_to_f32(uint16_t(wa >> 16)), sc);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else if (mode == AT_GATED_SILU) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const float y0 = at_t3_q4_silu(at_bf16_to_f32(uint16_t(wa)));
            const float y1 = at_t3_q4_silu(at_bf16_to_f32(uint16_t(wa >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    } else {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j];
            const uint32_t wb = b32 ? b32[j] : 0u;
            const float y0 = at_t3_eval_gated(at_bf16_to_f32(uint16_t(wa)),
                                              is_binary ? at_bf16_to_f32(uint16_t(wb)) : 0.0f, mode);
            const float y1 = at_t3_eval_gated(at_bf16_to_f32(uint16_t(wa >> 16)),
                                              is_binary ? at_bf16_to_f32(uint16_t(wb >> 16)) : 0.0f, mode);
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    }
    if ((d.count & 1u) != 0u && n_cpus == 1u) {
        const uint32_t idx = d.count - 1u;
        const float va = at_bf16_to_f32(((const uint16_t *)d.a_addr)[idx]);
        const float vb = is_binary ? at_bf16_to_f32(((const uint16_t *)d.b_addr)[idx]) : 0.0f;
        ((uint16_t *)d.out_addr)[idx] = at_bh_pack_bf16(at_t3_eval_gated(va, vb, mode));
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_run_pack_xt(
    const AtT3PackDesc &d, bool use_4cpu) {
    if (use_4cpu) {
        at_t3_write_desc(&d, sizeof(AtT3PackDesc) / 4u);
        const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_T3_PACK_XT);
        const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_T3_PACK_XT);
        const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_T3_PACK_XT);
        at_t3_pack_xt_brisc(d, 4u);
        FENCE_L1();
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    } else {
        at_t3_pack_xt_brisc(d, 1u);
        FENCE_L1();
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_run_scatter(
    const AtT3ScatterDesc &d, bool use_4cpu) {
    if (use_4cpu) {
        at_t3_write_desc(&d, sizeof(AtT3ScatterDesc) / 4u);
        const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_T3_SCATTER);
        const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_T3_SCATTER);
        const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_T3_SCATTER);
        at_t3_scatter_brisc(d, 4u);
        FENCE_L1();
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    } else {
        at_t3_scatter_brisc(d, 1u);
        FENCE_L1();
    }
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_gs_nchw_row_fast_o2(
    const uint16_t *p0_base, const uint16_t *p1_base, uint32_t s_p0_row0, uint32_t split_row,
    uint32_t in_plane_row0, uint32_t h_in, uint32_t w_in,
    const uint32_t *g32_base, uint32_t w_out_n, uint16_t *o16,
    bool border_pad, bool align_corners);

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_fa_merge_pv_brisc_o2(
    const AtT3FaDesc &d) {
    const uint32_t bq = d.p0, bq_step = d.p1, nt = d.p2, d_pad = d.p3;
    const uint32_t dh = d.p4, ds0 = d.p5, ds_cnt = d.p6;
    const uint32_t r1 = bq >> 2;
    const auto *pv_f32 = (const float *)d.src_addr;
    auto *oa = (float *)d.dst_addr;
    const auto *ml = (const float *)d.aux_addr;
    for (uint32_t r = 0u; r < r1; ++r) {
        const float ar = ml[2u * bq_step + r];
        const float br = ml[3u * bq_step + r];
        if (ar == 1.0f && br == 0.0f) continue;
        const bool is_first = (ar == 0.0f && br == 1.0f);
        for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
            const uint32_t d_base = (ds0 + ds) * 16u;
            const uint32_t dv = (d_base + 16u <= dh) ? 16u : (dh - d_base);
            const float *pvr = pv_f32 + (ds * nt + r) * 16u;
            float *oar = oa + r * d_pad + d_base;
            if (is_first) {
                for (uint32_t i = 0u; i < dv; ++i) oar[i] = pvr[i];
            } else if (dv == 16u) {
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    const float p0 = q4_mul(pvr[i + 0u], br), p1 = q4_mul(pvr[i + 1u], br);
                    const float p2 = q4_mul(pvr[i + 2u], br), p3 = q4_mul(pvr[i + 3u], br);
                    oar[i + 0u] = q4_fma(oar[i + 0u], ar, p0);
                    oar[i + 1u] = q4_fma(oar[i + 1u], ar, p1);
                    oar[i + 2u] = q4_fma(oar[i + 2u], ar, p2);
                    oar[i + 3u] = q4_fma(oar[i + 3u], ar, p3);
                }
            } else {
                for (uint32_t i = 0u; i < dv; ++i) oar[i] = q4_fma(oar[i], ar, q4_mul(pvr[i], br));
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void t3_qknorm_work_brisc(const AtT3FaDesc &d) {
    const uint32_t n_heads = d.p0, norm_dim = d.p2;
    const float eps = q4_float(d.p3), inv_d = q4_float(d.p4);
    const auto *gm = (const float *)d.aux_addr;
    const auto *in16 = (const uint16_t *)d.src_addr;
    auto *out16 = (uint16_t *)d.dst_addr;
    float gm_loc[128];
    float x_loc[128];
    if (gm) {
        for (uint32_t i = 0u; i < norm_dim; ++i) gm_loc[i] = gm[i];
    }
    const uint32_t np = norm_dim >> 1;
    for (uint32_t h = 0u; h < n_heads; h += 4u) {
        const auto *x32 = reinterpret_cast<const uint32_t *>(in16 + h * norm_dim);
        auto *y32 = reinterpret_cast<uint32_t *>(out16 + h * norm_dim);
        float sq = 0.0f;
        for (uint32_t j = 0u; j < np; ++j) {
            const uint32_t w = x32[j];
            const float v0 = at_bf16_to_f32(uint16_t(w));
            const float v1 = at_bf16_to_f32(uint16_t(w >> 16));
            x_loc[2u * j] = v0;
            x_loc[2u * j + 1u] = v1;
            sq = q4_fma(v0, v0, sq);
            sq = q4_fma(v1, v1, sq);
        }
        const float rstd = q4_rsqrt(q4_add(q4_mul(sq, inv_d), eps));
        for (uint32_t j = 0u; j < np; ++j) {
            float y0 = q4_mul(x_loc[2u * j], rstd);
            float y1 = q4_mul(x_loc[2u * j + 1u], rstd);
            if (gm) {
                y0 = q4_mul(y0, gm_loc[2u * j]);
                y1 = q4_mul(y1, gm_loc[2u * j + 1u]);
            }
            y32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void t3_rope_work_brisc(const AtT3FaDesc &d) {
    const uint32_t nq = d.p0, dh = d.p1, tbl_dim = d.p2, style = d.p3, nk = d.p6;
    const uint32_t tot_h = nq + nk;
    const uint32_t half = dh >> 1;
    const auto *cos_r = (const float *)d.aux_addr;
    const auto *sin_r = cos_r + tbl_dim;
    const uint32_t half32 = half >> 1;
    const bool split_h = (tot_h >= 4u);
    const uint32_t h1 = split_h ? (tot_h >> 2) : tot_h;
    const uint32_t j1 = split_h ? half32 : (half32 >> 2);
    const bool has_sep_c2 = (style != 1u) && (tbl_dim >= dh);
    const uint32_t c_len = has_sep_c2 ? dh : half;
    float cs_loc[256];
    const float *c1p = cos_r;
    const float *s1p = sin_r;
    if (h1 >= 3u) {
        for (uint32_t j = 0u; j < c_len; ++j) {
            cs_loc[j] = cos_r[j];
            cs_loc[c_len + j] = sin_r[j];
        }
        c1p = cs_loc;
        s1p = cs_loc + c_len;
    }
    const float *c2p = has_sep_c2 ? (c1p + half) : c1p;
    const float *s2p = has_sep_c2 ? (s1p + half) : s1p;
    for (uint32_t hi = 0u; hi < h1; ++hi) {
        const uint16_t *xh = (hi < nq) ? ((const uint16_t *)d.src_addr + hi * dh)
                                       : ((const uint16_t *)d.p4 + (hi - nq) * dh);
        uint16_t *yh = (hi < nq) ? ((uint16_t *)d.dst_addr + hi * dh)
                                 : ((uint16_t *)d.p5 + (hi - nq) * dh);
        const auto *s1_32 = reinterpret_cast<const uint32_t *>(xh);
        const auto *s2_32 = reinterpret_cast<const uint32_t *>(xh + half);
        auto *o1_32 = reinterpret_cast<uint32_t *>(yh);
        auto *o2_32 = reinterpret_cast<uint32_t *>(yh + half);
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t w1 = s1_32[j], w2 = s2_32[j];
            const uint32_t k0 = j << 1, k1 = k0 + 1u;
            const float x1a = at_bf16_to_f32(uint16_t(w1)), x1b = at_bf16_to_f32(uint16_t(w1 >> 16));
            const float x2a = at_bf16_to_f32(uint16_t(w2)), x2b = at_bf16_to_f32(uint16_t(w2 >> 16));
            const uint32_t b1a = at_bh_pack_bf16(q4_fma(x1a, c1p[k0], q4_mul(x2a, q4_neg(s1p[k0]))));
            const uint32_t b1b = at_bh_pack_bf16(q4_fma(x1b, c1p[k1], q4_mul(x2b, q4_neg(s1p[k1]))));
            const uint32_t b2a = at_bh_pack_bf16(q4_fma(x2a, c2p[k0], q4_mul(x1a, s2p[k0])));
            const uint32_t b2b = at_bh_pack_bf16(q4_fma(x2b, c2p[k1], q4_mul(x1b, s2p[k1])));
            o1_32[j] = b1a | (b1b << 16);
            o2_32[j] = b2a | (b2b << 16);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_fa_work_brisc(
    const AtT3FaDesc &d) {
    if (d.mode == 0u) {
        const uint32_t k_valid = d.p0, k_strips = d.p1, kv_row_elems = d.p2;
        const uint32_t head_off = d.p3, dh = d.p4, dh_kt = d.p5, d_st = d.p6;
        if (0u >= k_strips) return;
        auto *kw32 = (uint32_t *)d.dst_addr;
        for (uint32_t dt = d_st; dt < dh_kt; ++dt) {
            uint32_t *z = kw32 + dt * 128u;
            for (uint32_t w = 0u; w < 128u; ++w) z[w] = 0u;
        }
        const uint32_t d0 = d_st << 4;
        if (d0 >= dh) return;
        const uint32_t n1 = (16u < k_valid) ? 16u : k_valid;
        uint32_t n = 0u;
        const bool align32 = ((dh & 1u) == 0u) && (((d.src_addr + head_off * 2u) & 3u) == 0u) && ((kv_row_elems & 1u) == 0u);
        for (; n + 1u < n1; n += 2u) {
            const uint32_t pair = n >> 1;
            const auto *r0 = (const uint16_t *)(d.src_addr + (n * kv_row_elems + head_off) * 2u);
            const auto *r1 = (const uint16_t *)(d.src_addr + ((n + 1u) * kv_row_elems + head_off) * 2u);
            if (align32) {
                const auto *r0_32 = reinterpret_cast<const uint32_t *>(r0);
                const auto *r1_32 = reinterpret_cast<const uint32_t *>(r1);
                for (uint32_t dd = d0; dd < dh; dd += 2u) {
                    const uint32_t w0 = r0_32[dd >> 1];
                    const uint32_t w1 = r1_32[dd >> 1];
                    const uint32_t base_w = ((dd >> 4) << 7) + ((dd & 15u) << 3) + pair;
                    kw32[base_w] = (w0 & 0xFFFFu) | ((w1 & 0xFFFFu) << 16);
                    kw32[base_w + 8u] = (w0 >> 16) | (w1 & 0xFFFF0000u);
                }
            } else {
                for (uint32_t dd = d0; dd < dh; ++dd) {
                    kw32[((dd >> 4) << 7) + ((dd & 15u) << 3) + pair] = uint32_t(r0[dd]) | (uint32_t(r1[dd]) << 16);
                }
            }
        }
        if (n < n1) {
            auto *kw16 = (uint16_t *)d.dst_addr;
            const auto *r0 = (const uint16_t *)(d.src_addr + (n * kv_row_elems + head_off) * 2u);
            for (uint32_t dd = d0; dd < dh; ++dd) {
                kw16[((dd >> 4) << 8) + ((dd & 15u) << 4) + n] = r0[dd];
            }
        }
        return;
    }
    if (d.mode == 1u) {
        const uint32_t k_valid = d.p0, d_strips = d.p1, kv_row_elems = d.p2;
        const uint32_t head_off = d.p3, dh = d.p4;
        auto *vw32 = (uint32_t *)d.dst_addr;
        auto *vw16 = (uint16_t *)d.dst_addr;
        for (uint32_t ds = 0u; ds < d_strips; ++ds) {
            uint32_t *z = vw32 + ((ds * 4u) << 7);
            for (uint32_t w = 0u; w < 128u; ++w) z[w] = 0u;
        }
        const uint32_t k1 = (16u < k_valid) ? 16u : k_valid;
        const uint32_t d_full_t = dh >> 4;
        for (uint32_t k = 0u; k < k1; ++k) {
            const auto *vr16 = (const uint16_t *)(d.src_addr + (k * kv_row_elems + head_off) * 2u);
            const auto *vr32 = reinterpret_cast<const uint32_t *>(vr16);
            for (uint32_t dt = 0u; dt < d_full_t; ++dt) {
                const uint32_t *sf = vr32 + dt * 8u;
                uint32_t *df = vw32 + (((dt * 4u) << 7) + (k << 3));
                for (uint32_t w = 0u; w < 8u; ++w) df[w] = sf[w];
            }
            for (uint32_t dd = d_full_t << 4; dd < dh; ++dd) {
                vw16[(((dd >> 4) * 4u) << 8) + (k << 4) + (dd & 15u)] = vr16[dd];
            }
        }
        return;
    }
    if (d.mode == 2u) {
        t3_fa_merge_pv_brisc_o2(d);
        return;
    }
    if (d.mode == 7u) {
        const uint32_t n_pairs = d.p0 >> 1;
        const uint32_t j1 = n_pairs >> 2;
        auto *o32 = (uint32_t *)d.dst_addr;
        const auto *r32 = (const uint32_t *)d.src_addr;
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t oa = o32[j], ra = r32[j];
            const float y0 = q4_add(at_bf16_to_f32(uint16_t(oa)), at_bf16_to_f32(uint16_t(ra)));
            const float y1 = q4_add(at_bf16_to_f32(uint16_t(oa >> 16)), at_bf16_to_f32(uint16_t(ra >> 16)));
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
        return;
    }
    if (d.mode == 8u) {
        const uint32_t n_pairs = d.p0 >> 1;
        const uint32_t norm_kind = d.p1;
        const float mean = q4_float(d.p2);
        const float rstd = q4_float(d.p3);
        const auto *gamma = (const float *)d.aux_addr;
        const auto *beta = (const float *)d.p4;
        const uint32_t j1 = n_pairs >> 2;
        const auto *p32 = (const uint32_t *)d.src_addr;
        auto *o32 = (uint32_t *)d.dst_addr;
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t w = p32[j];
            const uint32_t i0 = j << 1;
            float y0 = at_bf16_to_f32(uint16_t(w));
            float y1 = at_bf16_to_f32(uint16_t(w >> 16));
            if (norm_kind == 1u) {
                y0 = q4_sub(y0, mean);
                y1 = q4_sub(y1, mean);
            }
            y0 = q4_mul(y0, rstd);
            y1 = q4_mul(y1, rstd);
            if (gamma) {
                y0 = q4_mul(y0, gamma[i0]);
                y1 = q4_mul(y1, gamma[i0 + 1u]);
            }
            if (beta) {
                y0 = q4_add(y0, beta[i0]);
                y1 = q4_add(y1, beta[i0 + 1u]);
            }
            o32[j] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
        }
        return;
    }
    if (d.mode == 12u) {
        if (d.p1 == 3u) {
            t3_qknorm_work_brisc(d);
            return;
        }
        const uint32_t n_pairs = d.p0 >> 1;
        const uint32_t op = d.p1;
        const float mean = q4_float(d.p2);
        const uint32_t j1 = n_pairs >> 2;
        const auto *p32 = (const uint32_t *)d.src_addr;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t w = p32[j];
            float v0 = at_bf16_to_f32(uint16_t(w)), v1 = at_bf16_to_f32(uint16_t(w >> 16));
            if (op == 0u) {
                s0 = q4_add(s0, v0); s1 = q4_add(s1, v1);
            } else {
                if (op == 1u) { v0 = q4_sub(v0, mean); v1 = q4_sub(v1, mean); }
                s0 = q4_fma(v0, v0, s0); s1 = q4_fma(v1, v1, s1);
            }
        }
        ((volatile float *)d.dst_addr)[0] = q4_add(s0, s1);
        return;
    }
    if (d.mode == 13u) {
        if (d.p6 == 1u) {
            const uint32_t mb = d.p0, nt = d.p1, ds_cnt = d.p2, col_cnt = d.p3, dst_stride_b = d.p4, col_off_b = d.p5;
            const uint32_t r1 = mb >> 2;
            const auto *sb16 = (const uint16_t *)d.src_addr;
            for (uint32_t r = 0u; r < r1; ++r) {
                auto *dr16 = (uint16_t *)(d.dst_addr + r * dst_stride_b + col_off_b);
                for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
                    const uint32_t c_base = ds * 16u;
                    const uint32_t cv = (c_base + 16u <= col_cnt) ? 16u : (col_cnt - c_base);
                    const uint16_t *sr = sb16 + (ds * nt + r) * 16u;
                    if (cv == 16u && ((uintptr_t(dr16 + c_base) & 3u) == 0u)) {
                        const auto *sr32 = reinterpret_cast<const uint32_t *>(sr);
                        auto *d32 = reinterpret_cast<uint32_t *>(dr16 + c_base);
                        for (uint32_t w = 0u; w < 8u; ++w) d32[w] = sr32[w];
                    } else {
                        for (uint32_t i = 0u; i < cv; ++i) dr16[c_base + i] = sr[i];
                    }
                }
            }
            return;
        }
        if constexpr (at_has_op(AT_KOP_FLASH_ATTN)) {
            const uint32_t bq = d.p0, bq_step = d.p1, nt = d.p2;
            auto *ml0 = (float *)d.src_addr;
            const auto *ml1 = (const float *)d.aux_addr;
            auto *ab_a = (uint32_t *)d.dst_addr;
            auto *ab_b = (uint32_t *)(d.dst_addr + nt * 64u);
            for (uint32_t r = 0u; r < nt; r += 4u) {
                uint32_t a0_b = 0u, a1_b = 0u;
                if (r < bq) {
                    const float m0 = ml0[r], m1 = ml1[r];
                    const float m_new = (m1 > m0) ? m1 : m0;
                    const float a0 = q4_exp(q4_sub(m0, m_new));
                    const float a1 = q4_exp(q4_sub(m1, m_new));
                    ml0[r] = m_new;
                    ml0[bq_step + r] = q4_fma(ml0[bq_step + r], a0, q4_mul(ml1[bq_step + r], a1));
                    a0_b = q4_bits(a0);
                    a1_b = q4_bits(a1);
                }
                uint32_t *ra = ab_a + r * 16u;
                uint32_t *rb = ab_b + r * 16u;
                for (uint32_t i = 0u; i < 16u; ++i) { ra[i] = a0_b; rb[i] = a1_b; }
            }
        }
        return;
    }
    if constexpr (at_has_op(AT_KOP_FLASH_ATTN)) {
        if (d.mode == 6u) {
            const uint32_t bq = d.p0, nt = d.p2, q_lo = d.p3, kb = d.p4;
            const bool causal = (d.p5 & 0x80000000u) != 0u;
            const uint32_t seq_kv = d.p5 & 0x3FFFFFFFu;
            const uint32_t k_cols = d.dst_addr;
            auto *s_u32 = (uint32_t *)d.src_addr;
            for (uint32_t r = 0u; r < bq; r += 4u) {
                const uint32_t qi = q_lo + r;
                const uint32_t lim = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
                const uint32_t vk = (lim > kb) ? ((lim - kb < k_cols) ? (lim - kb) : k_cols) : 0u;
                for (uint32_t ci = vk; ci < k_cols; ++ci) {
                    s_u32[((ci >> 4) * nt + r) * 16u + (ci & 15u)] = 0xE0AD78ECu;
                }
            }
            return;
        }
        if (d.mode == 9u) {
            const uint32_t bq = d.p0, bq_step = d.p1, nt = d.p2, is_first = d.p3;
            const uint32_t r1 = nt >> 2;
            const auto *ml_hw = (const float *)d.src_addr;
            auto *ml = (float *)d.dst_addr;
            auto *ab_a = d.aux_addr ? (uint32_t *)d.aux_addr : nullptr;
            auto *ab_b = d.aux_addr ? (uint32_t *)(d.aux_addr + nt * 64u) : nullptr;
            for (uint32_t r = 0u; r < r1; ++r) {
                uint32_t ab_va = 0u, ab_vb = 0u;
                if (r < bq) {
                    const float mb = ml_hw[r * 16u];
                    const float lb = ml_hw[(nt + r) * 16u];
                    if (is_first) {
                        ml[r] = mb; ml[bq_step + r] = lb;
                        ml[2u * bq_step + r] = 0.0f; ml[3u * bq_step + r] = 1.0f;
                        ab_vb = 0x3F800000u;
                    } else {
                        const float m_old = ml[r];
                        const float m_new = (mb > m_old) ? mb : m_old;
                        const float alpha = q4_exp(q4_sub(m_old, m_new));
                        const float beta = q4_exp(q4_sub(mb, m_new));
                        ml[bq_step + r] = q4_fma(ml[bq_step + r], alpha, q4_mul(lb, beta));
                        ml[r] = m_new;
                        ml[2u * bq_step + r] = alpha;
                        ml[3u * bq_step + r] = beta;
                        ab_va = q4_bits(alpha);
                        ab_vb = q4_bits(beta);
                    }
                }
                if (ab_a) {
                    uint32_t *ra = ab_a + r * 16u;
                    uint32_t *rb = ab_b + r * 16u;
                    for (uint32_t i = 0u; i < 16u; ++i) { ra[i] = ab_va; rb[i] = ab_vb; }
                }
            }
            return;
        }
    }
    if constexpr (at_has_op(AT_KOP_ADARMS_NORM)) {
        if (d.mode == 10u) {
            const uint32_t n_pairs = d.p0 >> 1;
            const float rstd = q4_float(d.p1);
            const auto *gm = (const float *)d.aux_addr;
            const auto *sc32 = (const uint32_t *)d.p2;
            const auto *sh32 = (const uint32_t *)d.p3;
            const auto *x32 = (const uint32_t *)d.src_addr;
            auto *o32 = (uint32_t *)d.dst_addr;
            const uint32_t j1 = n_pairs >> 2;
            for (uint32_t j = 0u; j < j1; ++j) {
                const uint32_t wx = x32[j];
                const uint32_t i0 = j << 1;
                float nx0 = q4_mul(at_bf16_to_f32(uint16_t(wx)), rstd);
                float nx1 = q4_mul(at_bf16_to_f32(uint16_t(wx >> 16)), rstd);
                if (gm) { nx0 = q4_mul(nx0, gm[i0]); nx1 = q4_mul(nx1, gm[i0 + 1u]); }
                const float sc0 = sc32 ? q4_add(1.0f, at_bf16_to_f32(uint16_t(sc32[j]))) : 1.0f;
                const float sc1 = sc32 ? q4_add(1.0f, at_bf16_to_f32(uint16_t(sc32[j] >> 16))) : 1.0f;
                const float sh0 = sh32 ? at_bf16_to_f32(uint16_t(sh32[j])) : 0.0f;
                const float sh1 = sh32 ? at_bf16_to_f32(uint16_t(sh32[j] >> 16)) : 0.0f;
                o32[j] = uint32_t(at_bh_pack_bf16(q4_fma(sc0, nx0, sh0))) |
                         (uint32_t(at_bh_pack_bf16(q4_fma(sc1, nx1, sh1))) << 16);
            }
            return;
        }
    }
    if constexpr (at_has_op(AT_KOP_ROPE)) {
        if (d.mode == 11u) {
            t3_rope_work_brisc(d);
            return;
        }
    }
    if constexpr (at_has_op(AT_KOP_GRID_SAMPLE)) {
        if (d.mode == 4u) {
            const auto *p0 = (const uint16_t *)d.src_addr;
            const auto *p1 = (const uint16_t *)d.p0;
            const uint32_t rel0 = d.p1, in_rps = d.p2, h_in = d.p3, w_in = d.p4, g_run = d.p5;
            const uint32_t w_out_n = d.p6 & 0xFFFFu;
            const bool border_pad = ((d.p6 >> 16) & 1u) != 0u;
            const bool align_corners = ((d.p6 >> 17) & 1u) != 0u;
            const uint32_t r1 = g_run >> 2;
            for (uint32_t r = 0u; r < r1; ++r) {
                t3_gs_nchw_row_fast_o2(p0, p1, 0u, in_rps, rel0, h_in, w_in,
                                       ((const uint32_t *)d.aux_addr) + r * w_out_n, w_out_n,
                                       ((uint16_t *)d.dst_addr) + r * w_out_n, border_pad, align_corners);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_run_fa_work(
    const AtT3FaDesc &d) {
    at_t3_write_desc(&d, sizeof(AtT3FaDesc) / 4u);
    const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_T3_FA_WORK);
    const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_T3_FA_WORK);
    const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_T3_FA_WORK);
    at_t3_fa_work_brisc(d);
    FENCE_L1();
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_run_pool_max(
    const AtT3PoolMaxDesc &d, bool use_4cpu) {
    if (use_4cpu) {
        at_t3_write_desc(&d, sizeof(AtT3PoolMaxDesc) / 4u);
        const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_T3_POOL_MAX);
        const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_T3_POOL_MAX);
        const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_T3_POOL_MAX);
        at_t3_pool_max_brisc(d, 4u);
        FENCE_L1();
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    } else {
        at_t3_pool_max_brisc(d, 1u);
        FENCE_L1();
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void at_t3_run_eltwise(
    const AtT3EltDesc &d, bool use_4cpu) {
    if (use_4cpu) {
        at_t3_write_desc(&d, sizeof(AtT3EltDesc) / 4u);
        const uint32_t s0 = trisc_issue(0u, AT_TRISC_CMD_T3_ELTWISE);
        const uint32_t s1 = trisc_issue(1u, AT_TRISC_CMD_T3_ELTWISE);
        const uint32_t s2 = trisc_issue(2u, AT_TRISC_CMD_T3_ELTWISE);
        at_t3_eltwise_brisc(d, 4u);
        FENCE_L1();
        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
    } else {
        at_t3_eltwise_brisc(d, 1u);
        FENCE_L1();
    }
}

struct Tier3SubSplit {
    uint32_t split_mode; // 0 = standard, 1 = ho-split, 2 = w_out-split
    uint32_t t_per_s;
    uint32_t used_tiles;
    uint32_t s0;
    uint32_t s1;
    uint32_t my_os;
    uint32_t sub;
    uint32_t ho_start;
    uint32_t ho_end;
    uint32_t my_ho0;
    uint32_t my_ho1;
    uint32_t my_wo0;
    uint32_t my_wo1;
};

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static Tier3SubSplit tier3_plan_sub_split(
    uint32_t tile, uint32_t active, bool out_dram, uint32_t num_out_stripes,
    uint32_t h_out, uint32_t w_out, uint32_t out_rps, uint32_t out_row_bytes,
    uint32_t pix_bytes, bool allow_wo_split) {
    Tier3SubSplit sp{};
    sp.t_per_s = 1u;
    sp.my_wo0 = 0u;
    sp.my_wo1 = w_out;
    if (out_dram && num_out_stripes > 0u && num_out_stripes < active && (active / num_out_stripes) >= 2u) {
        const uint32_t t_per_s = active / num_out_stripes;
        const uint32_t row_align = at_align16_unit(out_row_bytes);
        const uint32_t pix_align = at_align16_unit(pix_bytes);
        if (out_rps >= 2u && (out_rps / row_align) >= 2u) {
            sp.split_mode = 1u;
        } else if (allow_wo_split && ((out_row_bytes & 15u) == 0u) && (w_out / pix_align) >= 2u) {
            sp.split_mode = 2u;
        }
        if (sp.split_mode != 0u) {
            sp.t_per_s = t_per_s;
            sp.used_tiles = num_out_stripes * t_per_s;
            if (tile < sp.used_tiles) {
                sp.my_os = tile / t_per_s;
                sp.sub = tile - sp.my_os * t_per_s;
                sp.s0 = sp.my_os;
                sp.s1 = sp.my_os + 1u;
                sp.ho_start = sp.my_os * out_rps;
                sp.ho_end = (sp.ho_start + out_rps < h_out) ? (sp.ho_start + out_rps) : h_out;
                const uint32_t ho_cnt = sp.ho_end - sp.ho_start;
                if (sp.split_mode == 1u) {
                    const uint32_t n_u = (ho_cnt + row_align - 1u) / row_align;
                    uint32_t h0 = sp.ho_start + ((sp.sub * n_u) / t_per_s) * row_align;
                    uint32_t h1 = sp.ho_start + (((sp.sub + 1u) * n_u) / t_per_s) * row_align;
                    if (h0 > sp.ho_end) h0 = sp.ho_end;
                    if (h1 > sp.ho_end) h1 = sp.ho_end;
                    sp.my_ho0 = h0;
                    sp.my_ho1 = h1;
                    sp.my_wo0 = 0u;
                    sp.my_wo1 = w_out;
                } else {
                    sp.my_ho0 = sp.ho_start;
                    sp.my_ho1 = sp.ho_end;
                    const uint32_t n_u = (w_out + pix_align - 1u) / pix_align;
                    uint32_t w0 = ((sp.sub * n_u) / t_per_s) * pix_align;
                    uint32_t w1 = (((sp.sub + 1u) * n_u) / t_per_s) * pix_align;
                    if (w0 > w_out) w0 = w_out;
                    if (w1 > w_out) w1 = w_out;
                    sp.my_wo0 = w0;
                    sp.my_wo1 = w1;
                }
            } else {
                sp.s0 = sp.s1 = 0u;
                sp.my_ho0 = sp.my_ho1 = 0u;
                sp.my_wo0 = sp.my_wo1 = 0u;
            }
            return sp;
        }
    }
    sp.s0 = (tile * num_out_stripes) / active;
    sp.s1 = ((tile + 1u) * num_out_stripes) / active;
    return sp;
}

// Helper for 16-byte-aligned sub-stripe gather to stripe leader + 2-barrier GDDR6 commit.
// split_mode: 1 = ho-split [my_ho0..my_ho1), 2 = w_out-split [my_wo0..my_wo1) across [ho_start..ho_end).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_sub_commit_ho_or_wo(
    const volatile AuturboConfig *c, uint32_t tile, uint32_t used_tiles, uint32_t t_per_s,
    uint32_t split_mode, uint32_t t3_out_addr, uint32_t out_dram_base, uint32_t out_stride,
    uint32_t out_row_bytes, uint32_t pix_bytes,
    uint32_t my_os, uint32_t sub, uint32_t ho_start, uint32_t ho_end,
    uint32_t my_ho0, uint32_t my_ho1, uint32_t my_wo0, uint32_t my_wo1) {
    if (tile < used_tiles && sub > 0u) {
        const uint32_t leader_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * (my_os * t_per_s));
        FENCE_L1();
        if (split_mode == 1u) {
            if (my_ho1 > my_ho0) {
                const uint32_t off = (my_ho0 - ho_start) * out_row_bytes;
                const uint32_t sz = (my_ho1 - my_ho0) * out_row_bytes;
                noc_write_sync(leader_coord, t3_out_addr + off, t3_out_addr + off, sz);
            }
        } else if (my_wo1 > my_wo0) {
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            const uint32_t sz = (my_wo1 - my_wo0) * pix_bytes;
            for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
                const uint32_t off = (ho - ho_start) * out_row_bytes + my_wo0 * pix_bytes;
                exp_acks += noc_write_async(leader_coord, t3_out_addr + off, t3_out_addr + off, sz);
            }
            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
    }
    at_sync_active();
    if (tile < used_tiles && sub == 0u) {
        tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
        tier3_write_stripe(c, out_dram_base, out_stride, my_os, t3_out_addr);
    }
    at_sync_active();
}

// Model-agnostic Tier-3 GDDR6 row-striped streaming Conv2d (arbitrary kh/kw/sh/sw/ph/pw/dh/dw,
// L1-pinned or DRAM-streamed weights, full 120-tile 2D n_strips/ho/w_out parallelism, multi-chunk
// x_tiled weight reuse, NCRISC weight batch-0 prefetch overlap, 1x1 self-DMA fast path, and 4-CPU
// parallel packing/scattering with HW 32-lane SFPU + HW BF16 PACR or FP32 bias/act/residual epilogue).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_conv2d_stream(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t h_in = lyr.im2col_h_in;
    const uint32_t w_in = lyr.im2col_w_in;
    const uint32_t c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out;
    const uint32_t w_out = lyr.im2col_w_out;
    const uint32_t c_out = lyr.n_logical;
    const uint32_t kh = lyr.im2col_kh;
    const uint32_t kw = lyr.im2col_kw;
    const uint32_t sh = lyr.im2col_sh;
    const uint32_t sw = lyr.im2col_sw;
    const uint32_t ph = lyr.im2col_ph;
    const uint32_t pw = lyr.im2col_pw;
    const uint32_t dh = lyr.im2col_dh ? lyr.im2col_dh : 1u;
    const uint32_t dw = lyr.im2col_dw ? lyr.im2col_dw : 1u;
    const uint32_t k_tiles = lyr.k_padded >> 4;
    const uint32_t n_strips = lyr.n_padded >> 4;

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const bool res_dram = (lyr.res_in_dram != 0u);
    const bool has_res = res_dram || (lyr.residual_l1_addr != 0u);
    const bool w_in_dram = (lyr.dram_base_offset != 0xFFFFFFFFu);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t in_row_bytes = w_in * c_in * 2u;

    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * c_out * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const uint32_t res_rps = (res_dram && lyr.res_rows_per_stripe > 0u) ? lyr.res_rows_per_stripe : 1u;
    const uint32_t res_stride = res_dram ? lyr.res_row_stride() : 0u;
    const uint32_t res_row_elems = w_out * c_out;

    const bool cin_aligned16 = ((c_in & 15u) == 0u) && (c_in > 0u);
    const uint32_t c_tiles = c_in >> 4;
    const bool cout_aligned16 = ((c_out & 15u) == 0u) && (c_out > 0u);
    const uint32_t ping_cap = AT_MODEL_DRAM_PING_BYTES & ~63u;

    // Tile-invariant 2D sub-stripe parallelism selection when num_out_stripes < active.
    // conv_split_mode: 0 = full stripes, 1 = n_strips-split, 2 = w_out-split, 3 = ho-split.
    uint32_t conv_split_mode = 0u;
    uint32_t t_per_s = 1u;
    uint32_t used_tiles = 0u;
    uint32_t s0 = 0u, s1 = 0u;
    uint32_t my_os = 0u, sub = 0u;
    uint32_t ho_start_sub = 0u, ho_end_sub = 0u;
    uint32_t my_ho0 = 0u, my_ho1 = 0u;
    uint32_t my_wo0 = 0u, my_wo1 = w_out;
    uint32_t my_ns0 = 0u, my_ns1 = n_strips;

    if (out_dram && num_out_stripes > 0u && num_out_stripes < active && (active / num_out_stripes) >= 2u) {
        t_per_s = active / num_out_stripes;
        const uint32_t row_align = at_align16_unit(out_row_bytes);
        const uint32_t pix_align = at_align16_unit(c_out * 2u);
        const uint32_t min_ns = n_strips / t_per_s;
        const uint32_t max_ns = (n_strips + t_per_s - 1u) / t_per_s;
        const bool dram_ns_ok = (!w_in_dram) ||
                                (((lyr.strip_bytes & 63u) == 0u) && (min_ns * lyr.strip_bytes >= 2048u) &&
                                 ((lyr.strip_bytes >= 2048u) || (max_ns * lyr.strip_bytes <= ping_cap)));
        const bool can_ns_split = (n_strips >= t_per_s) && cout_aligned16 && dram_ns_ok;
        const bool can_ho_split = (out_rps >= 2u) && ((out_rps / row_align) >= 2u);
        const bool can_wo_split = ((out_row_bytes & 15u) == 0u) && ((w_out / pix_align) >= 2u);

        if (w_in_dram && can_ns_split) {
            conv_split_mode = 1u;
        } else if (can_ho_split) {
            conv_split_mode = 3u;
        } else if (can_wo_split && (!can_ns_split || w_out >= t_per_s * 8u)) {
            conv_split_mode = 2u;
        } else if (can_ns_split) {
            conv_split_mode = 1u;
        } else if (can_wo_split) {
            conv_split_mode = 2u;
        }

        if (conv_split_mode != 0u) {
            used_tiles = num_out_stripes * t_per_s;
            if (tile < used_tiles) {
                my_os = tile / t_per_s;
                sub = tile - my_os * t_per_s;
                s0 = my_os;
                s1 = my_os + 1u;
                ho_start_sub = my_os * out_rps;
                ho_end_sub = (ho_start_sub + out_rps < h_out) ? (ho_start_sub + out_rps) : h_out;
                const uint32_t ho_cnt = ho_end_sub - ho_start_sub;
                if (conv_split_mode == 1u) {
                    my_ho0 = ho_start_sub;
                    my_ho1 = ho_end_sub;
                    my_wo0 = 0u;
                    my_wo1 = w_out;
                    my_ns0 = (sub * n_strips) / t_per_s;
                    my_ns1 = ((sub + 1u) * n_strips) / t_per_s;
                } else if (conv_split_mode == 2u) {
                    my_ho0 = ho_start_sub;
                    my_ho1 = ho_end_sub;
                    const uint32_t n_u = (w_out + pix_align - 1u) / pix_align;
                    my_wo0 = ((sub * n_u) / t_per_s) * pix_align;
                    my_wo1 = (((sub + 1u) * n_u) / t_per_s) * pix_align;
                    if (my_wo0 > w_out) my_wo0 = w_out;
                    if (my_wo1 > w_out) my_wo1 = w_out;
                } else {
                    const uint32_t n_u = (ho_cnt + row_align - 1u) / row_align;
                    my_ho0 = ho_start_sub + ((sub * n_u) / t_per_s) * row_align;
                    my_ho1 = ho_start_sub + (((sub + 1u) * n_u) / t_per_s) * row_align;
                    if (my_ho0 > ho_end_sub) my_ho0 = ho_end_sub;
                    if (my_ho1 > ho_end_sub) my_ho1 = ho_end_sub;
                    my_wo0 = 0u;
                    my_wo1 = w_out;
                }
            }
        }
    }
    if (conv_split_mode == 0u) {
        s0 = (tile * num_out_stripes) / active;
        s1 = ((tile + 1u) * num_out_stripes) / active;
    }

    const uint32_t my_n_strips = (my_ns1 > my_ns0) ? (my_ns1 - my_ns0) : 0u;
    const bool has_work = (s1 > s0) && (my_n_strips > 0u) &&
                          ((conv_split_mode == 0u) || ((tile < used_tiles) && (my_ho1 > my_ho0) && (my_wo1 > my_wo0)));

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_res_addr = 0u, t3_res_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, res_dram ? res_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_res_addr, t3_res_bytes);
    (void)t3_res_bytes;

    if (has_work) {
        const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.post_res_act == 0u) && (lyr.activation != AT_ACT_NONE);
        const bool passthrough = (lyr.bias_l1_addr == 0u) && (!has_res) &&
                                 (lyr.activation == AT_ACT_NONE || hw_sfpu_act);
        const bool use_hw_bf16 = out_dram && passthrough;

        const uint32_t kt_row_b = k_tiles * 32u;
        uint32_t max_nt = (kt_row_b > 0u) ? ((AT_MODEL_X_TILED_BYTES / kt_row_b) & ~7u) : 64u;
        const uint32_t so_row_b = use_hw_bf16 ? 32u : 64u;
        const uint32_t max_nt_so = (AT_MODEL_STRIP_OUT_BYTES / so_row_b) & ~7u;
        if (max_nt_so < max_nt) max_nt = max_nt_so;
        if (max_nt > 64u) max_nt = 64u;
        if (max_nt < 8u) max_nt = 8u;
        uint32_t max_mb = max_nt;
        if (!out_dram && tile != 0u && c_out > 0u) {
            const uint32_t stage_mb = (48u * 1024u) / (c_out * 4u);
            if (stage_mb > 0u && stage_mb < max_mb) max_mb = stage_mb;
        }

        [[maybe_unused]] uint32_t w_ch = 0u, w_dram_off = 0u, strips_per_batch = my_n_strips, n_batches = 1u;
        bool w_single_loaded = false;
        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
            if (w_in_dram) {
                const AtDramShard ds = at_dram_shard(lyr, tile);
                w_ch = ds.dram_bytes_and_ch >> 28;
                w_dram_off = ds.dram_offset + my_ns0 * lyr.strip_bytes;
                const uint32_t max_b = (ping_cap >= lyr.strip_bytes && lyr.strip_bytes > 0u)
                                           ? (ping_cap / lyr.strip_bytes)
                                           : 1u;
                strips_per_batch = (max_b < my_n_strips) ? max_b : my_n_strips;
                n_batches = (my_n_strips + strips_per_batch - 1u) / strips_per_batch;
                if (n_batches == 1u) {
                    const uint32_t raw_b = my_n_strips * lyr.strip_bytes;
                    const uint32_t read_b = at_align64((raw_b >= 2048u) ? raw_b : 2048u);
                    const uint32_t seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[w_ch],
                                                       w_dram_off, AT_MODEL_DRAM_PING_A, read_b);
                    ncrisc_wait(seq);
                    w_single_loaded = true;
                }
            }
        }

        Tier3StripeCache in_cache{};
        if (in_dram) {
            tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes,
                             lyr.in_dram_base, in_stride);
        }
        uint32_t cached_res_s = 0xFFFFFFFFu;
        const uint32_t max_b_kh = (in_dram && in_cache.n_slots < 16u) ? in_cache.n_slots : 16u;
        const bool all_kh_cached = (kh <= max_b_kh);
        const uint32_t k_valid_tiles = cin_aligned16 ? ((kh * kw * c_in) >> 4) : 0u;
        const uint32_t scatter_act_flags =
            (lyr.activation & 0xFFu) |
            (use_hw_bf16 ? (1u << 8) : 0u) |
            (out_dram ? (1u << 9) : 0u) |
            (res_dram ? (1u << 10) : 0u) |
            (hw_sfpu_act ? (1u << 11) : 0u) |
            ((!res_dram && lyr.residual_l1_addr != 0u) ? (1u << 12) : 0u) |
            ((lyr.post_res_act != 0u) ? (1u << 13) : 0u);
        const uint32_t w_base_fixed = w_single_loaded
                                          ? AT_MODEL_DRAM_PING_A
                                          : (lyr.pin_l1_addr + my_ns0 * lyr.strip_bytes);

        // Fast multi-row batched 1x1 height-sharded path (w_in==w_out==1, kh==kw==1):
        // packs up to 64 contiguous rows into x_tiled and runs 1 FPU strip matmul per batch.
        const bool fast_1x1_flat =
            in_dram && out_dram && (conv_split_mode == 0u) && (n_batches == 1u) &&
            (kh == 1u) && (kw == 1u) && (w_in == 1u) && (w_out == 1u) &&
            (sh == 1u) && (sw == 1u) && (ph == 0u) && (pw == 0u) &&
            cin_aligned16 && (lyr.bias_l1_addr == 0u) &&
            (!has_res || (res_dram && res_rps == out_rps));
        if (fast_1x1_flat && my_n_strips > 0u) {
            const uint32_t so_mb_cap = (AT_MODEL_STRIP_OUT_BYTES / (my_n_strips * so_row_b)) & ~7u;
            uint32_t flat_mb_cap = (so_mb_cap < max_mb) ? so_mb_cap : max_mb;
            if (flat_mb_cap >= 8u && out_rps <= flat_mb_cap) {
                const uint32_t batch_s_cap = flat_mb_cap / out_rps;
                const uint32_t c_tiles = c_in >> 4;
                for (uint32_t os = s0; os < s1; ) {
                    const uint32_t os_cnt = (s1 - os < batch_s_cap) ? (s1 - os) : batch_s_cap;
                    const uint32_t ho0 = os * out_rps;
                    const uint32_t ho1 = ((os + os_cnt) * out_rps < h_out) ? ((os + os_cnt) * out_rps) : h_out;
                    const uint32_t mb = ho1 - ho0;
                    const uint32_t nt = (mb + 7u) & ~7u;
                    auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                    for (uint32_t r = 0u; r < mb; ++r) {
                        const uint32_t hi = ho0 + r;
                        const uint32_t si = hi / in_rps;
                        const uint32_t lri = hi - si * in_rps;
                        const auto *s32 = (const uint32_t *)(tier3_cache_get(c, in_cache, si) + lri * in_row_bytes);
                        for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                            const uint32_t *sf = s32 + ct * 8u;
                            uint32_t *df = xt32 + (ct * nt + r) * 8u;
                            df[0] = sf[0]; df[1] = sf[1]; df[2] = sf[2]; df[3] = sf[3];
                            df[4] = sf[4]; df[5] = sf[5]; df[6] = sf[6]; df[7] = sf[7];
                        }
                    }
                    if (mb < nt) {
                        for (uint32_t ct = 0u; ct < c_tiles; ++ct) {
                            for (uint32_t r = mb; r < nt; ++r) {
                                uint32_t *df = xt32 + (ct * nt + r) * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                            }
                        }
                    }
                    for (uint32_t kt = c_tiles; kt < k_tiles; ++kt) {
                        uint32_t *df = xt32 + (kt * nt) * 8u;
                        const uint32_t nz = nt * 8u;
                        for (uint32_t w = 0u; w < nz; ++w) df[w] = 0u;
                    }
                    if (lyr.bias_in_k != 0u) {
                        stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, mb, nt, c_in, k_tiles * 16u, 1u);
                    }
                    FENCE_L1();
                    AuturboStripDesc sd{};
                    sd.x_addr = AT_MODEL_X_TILED_ADDR;
                    sd.w_base = w_base_fixed;
                    sd.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                    sd.w_strip_bytes = lyr.strip_bytes;
                    sd.n_strips = my_n_strips;
                    sd.k_tiles = k_tiles;
                    sd.nt = nt;
                    sd.phases = lyr.fidelity;
                    sd.w_format = lyr.weight_format;
                    sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                    sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
                    run_strip_local(sd);

                    const auto *so16 = (const uint16_t *)AT_MODEL_STRIP_OUT_ADDR;
                    const auto *so32 = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                    for (uint32_t oi = 0u; oi < os_cnt; ++oi) {
                        const uint32_t os_cur = os + oi;
                        const uint32_t s_r0 = oi * out_rps;
                        const uint32_t s_r1 = (s_r0 + out_rps < mb) ? (s_r0 + out_rps) : mb;
                        const uint32_t s_cnt = s_r1 - s_r0;
                        tier3_zero_tail(t3_out_addr, s_cnt * out_row_bytes, out_stride);
                        if (has_res) {
                            tier3_read_stripe(c, lyr.res_dram_base, res_stride, os_cur, t3_res_addr);
                        }
                        for (uint32_t lr = 0u; lr < s_cnt; ++lr) {
                            const uint32_t r_loc = s_r0 + lr;
                            auto *dst16 = (uint16_t *)(t3_out_addr + lr * out_row_bytes);
                            const auto *res16 = has_res ? (const uint16_t *)(t3_res_addr + lr * out_row_bytes) : nullptr;
                            for (uint32_t s = 0u; s < my_n_strips; ++s) {
                                const uint32_t c_base = s * 16u;
                                if (c_base >= c_out) break;
                                const uint32_t cv = (c_base + 16u <= c_out) ? 16u : (c_out - c_base);
                                if (use_hw_bf16) {
                                    const uint16_t *sr = so16 + (s * nt + r_loc) * 16u;
                                    if (cv == 16u && ((uintptr_t(dst16 + c_base) & 3u) == 0u)) {
                                        const auto *sr32 = reinterpret_cast<const uint32_t *>(sr);
                                        auto *d32 = reinterpret_cast<uint32_t *>(dst16 + c_base);
                                        for (uint32_t w = 0u; w < 8u; ++w) d32[w] = sr32[w];
                                    } else {
                                        for (uint32_t i = 0u; i < cv; ++i) dst16[c_base + i] = sr[i];
                                    }
                                } else {
                                    const float *sr = so32 + (s * nt + r_loc) * 16u;
                                    for (uint32_t i = 0u; i < cv; ++i) {
                                        float v = sr[i];
                                        if (!hw_sfpu_act && lyr.post_res_act == 0u) v = at_t3_apply_act(v, lyr.activation);
                                        if (res16) v = q4_add(v, at_bf16_to_f32(res16[c_base + i]));
                                        if (lyr.post_res_act != 0u) v = at_t3_apply_act(v, lyr.activation);
                                        dst16[c_base + i] = at_bh_pack_bf16(v);
                                    }
                                }
                            }
                        }
                        tier3_write_stripe(c, lyr.out_dram_base, out_stride, os_cur, t3_out_addr);
                    }
                    os += os_cnt;
                }
                if (active > 1u) at_sync_active();
                return true;
            }
        }

        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (conv_split_mode != 0u) ? my_ho0 : ho_start;
            const uint32_t r_ho1 = (conv_split_mode != 0u) ? my_ho1 : ho_end;
            const uint32_t r_wo0 = (conv_split_mode != 0u) ? my_wo0 : 0u;
            const uint32_t r_wo1 = (conv_split_mode != 0u) ? my_wo1 : w_out;

            if (out_dram && conv_split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }

            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                const uint16_t *res_row16 = nullptr;
                const float *res_row32 = nullptr;
                if (res_dram) {
                    const uint32_t rs = ho / res_rps;
                    if (rs != cached_res_s) {
                        tier3_read_stripe(c, lyr.res_dram_base, res_stride, rs, t3_res_addr);
                        cached_res_s = rs;
                    }
                    const uint32_t rlr = ho - rs * res_rps;
                    res_row16 = (const uint16_t *)(t3_res_addr + rlr * res_row_elems * 2u);
                } else if (lyr.residual_l1_addr != 0u) {
                    res_row32 = (const float *)lyr.residual_l1_addr + ho * res_row_elems;
                }
                uint16_t *out_row16 = out_dram
                                          ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                          : nullptr;

                // Resolve all kh row pointers once per output row when they fit in in_cache.
                uint32_t kh_row_ptrs[16];
                if (all_kh_cached) {
                    for (uint32_t kr = 0u; kr < kh; ++kr) {
                        const int32_t hi = int32_t(ho * sh + kr * dh) - int32_t(ph);
                        if (hi < 0 || hi >= int32_t(h_in)) {
                            kh_row_ptrs[kr] = 0u;
                        } else if (in_dram) {
                            const uint32_t si = uint32_t(hi) / in_rps;
                            const uint32_t lri = uint32_t(hi) - si * in_rps;
                            kh_row_ptrs[kr] = tier3_cache_get(c, in_cache, si) + lri * in_row_bytes;
                        } else {
                            kh_row_ptrs[kr] = lyr.input_l1_addr + uint32_t(hi) * w_in * c_in * 4u;
                        }
                    }
                }

                const bool allow_multi_xchunk =
                    out_dram && w_in_dram && (!w_single_loaded) && (n_batches > 1u) &&
                    all_kh_cached && ((r_wo1 - r_wo0) > max_mb);

                uint32_t wo_cur = r_wo0;
                while (wo_cur < r_wo1) {
                    uint32_t xc_wo0[8], xc_mb[8], xc_nt[8], xc_xaddr[8];
                    uint32_t n_xc = 0u;
                    uint32_t x_off_acc = 0u;
                    while (wo_cur < r_wo1 && n_xc < 8u) {
                        const uint32_t mb = (r_wo1 - wo_cur < max_mb) ? (r_wo1 - wo_cur) : max_mb;
                        const uint32_t nt = (mb + 7u) & ~7u;
                        const uint32_t x_b = k_tiles * nt * 32u;
                        if (n_xc > 0u && (!allow_multi_xchunk || x_off_acc + x_b > AT_MODEL_X_TILED_BYTES)) {
                            break;
                        }
                        xc_wo0[n_xc] = wo_cur;
                        xc_mb[n_xc] = mb;
                        xc_nt[n_xc] = nt;
                        xc_xaddr[n_xc] = AT_MODEL_X_TILED_ADDR + x_off_acc;
                        x_off_acc += x_b;
                        wo_cur += mb;
                        ++n_xc;
                        if (!allow_multi_xchunk) break;
                    }

                    // Overlap NCRISC Weight Batch 0 GDDR6 prefetch with 4-CPU x_tiled packing.
                    [[maybe_unused]] bool prefetched_b0 = false;
                    [[maybe_unused]] uint32_t nseq0 = 0u;
                    if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
                        if (w_in_dram && (!w_single_loaded) && all_kh_cached) {
                            const uint32_t bs0 = (my_n_strips < strips_per_batch) ? my_n_strips : strips_per_batch;
                            const uint32_t raw_b0 = bs0 * lyr.strip_bytes;
                            const uint32_t read_b0 = at_align64((raw_b0 >= 2048u) ? raw_b0 : 2048u);
                            nseq0 = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[w_ch],
                                                  w_dram_off, AT_MODEL_DRAM_PING_A, read_b0);
                            prefetched_b0 = true;
                        }
                    }

                    // Pack x_tiled for all chunks in this super-batch.
                    for (uint32_t ci = 0u; ci < n_xc; ++ci) {
                        const uint32_t wo0 = xc_wo0[ci];
                        const uint32_t mb = xc_mb[ci];
                        const uint32_t nt = xc_nt[ci];
                        const uint32_t x_addr = xc_xaddr[ci];
                        if (all_kh_cached && kh == 1u && kw == 1u && sw == 1u && ph == 0u && pw == 0u &&
                            in_dram && cin_aligned16 && c_tiles == 1u && lyr.k_logical == 16u &&
                            kh_row_ptrs[0] != 0u && (wo0 + mb <= w_in)) {
                            // 1x1 stride-1 C_in=16 contiguous hardware NoC self-DMA fast path.
                            noc_write_sync(c->my_coord, x_addr, kh_row_ptrs[0] + wo0 * 32u, mb * 32u);
                            auto *xt32 = (uint32_t *)x_addr;
                            for (uint32_t p = mb; p < nt; ++p) {
                                uint32_t *df = xt32 + p * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                            }
                            if (k_tiles > 1u) {
                                const uint32_t tail_w = (k_tiles - 1u) * nt * 8u;
                                uint32_t *dt = xt32 + nt * 8u;
                                for (uint32_t w = 0u; w < tail_w; ++w) dt[w] = 0u;
                            }
                        } else if (all_kh_cached) {
                            AtT3PackDesc pd{};
                            pd.x_addr = x_addr;
                            pd.w_in = w_in;
                            pd.c_in = c_in;
                            pd.k_padded = lyr.k_padded;
                            pd.k_valid_tiles = k_valid_tiles;
                            pd.wo0 = wo0;
                            pd.mb = mb;
                            pd.nt = nt;
                            pd.kh_count = kh;
                            pd.kr_base = 0u;
                            pd.kw = kw;
                            pd.sw = sw;
                            pd.pw = pw;
                            pd.dw = dw;
                            pd.flags = (in_dram ? 1u : 0u) | 2u;
                            for (uint32_t kr = 0u; kr < kh; ++kr) pd.row_ptrs[kr] = kh_row_ptrs[kr];
                            at_t3_run_pack_xt(pd, mb >= 4u);
                        } else {
                            for (uint32_t kr0 = 0u; kr0 < kh; kr0 += max_b_kh) {
                                const uint32_t b_kh = (kh - kr0 < max_b_kh) ? (kh - kr0) : max_b_kh;
                                AtT3PackDesc pd{};
                                pd.x_addr = x_addr;
                                pd.w_in = w_in;
                                pd.c_in = c_in;
                                pd.k_padded = lyr.k_padded;
                                pd.k_valid_tiles = k_valid_tiles;
                                pd.wo0 = wo0;
                                pd.mb = mb;
                                pd.nt = nt;
                                pd.kh_count = b_kh;
                                pd.kr_base = kr0;
                                pd.kw = kw;
                                pd.sw = sw;
                                pd.pw = pw;
                                pd.dw = dw;
                                pd.flags = (in_dram ? 1u : 0u) | (kr0 == 0u ? 2u : 0u);
                                for (uint32_t r = 0u; r < b_kh; ++r) {
                                    const int32_t hi = int32_t(ho * sh + (kr0 + r) * dh) - int32_t(ph);
                                    if (hi < 0 || hi >= int32_t(h_in)) {
                                        pd.row_ptrs[r] = 0u;
                                    } else if (in_dram) {
                                        const uint32_t si = uint32_t(hi) / in_rps;
                                        const uint32_t lri = uint32_t(hi) - si * in_rps;
                                        pd.row_ptrs[r] = tier3_cache_get(c, in_cache, si) + lri * in_row_bytes;
                                    } else {
                                        pd.row_ptrs[r] = lyr.input_l1_addr + uint32_t(hi) * w_in * c_in * 4u;
                                    }
                                }
                                at_t3_run_pack_xt(pd, mb >= 4u);
                            }
                        }
                        if (lyr.bias_in_k != 0u) {
                            stamp_bias_one_xt(x_addr, mb, nt, lyr.k_logical, lyr.k_padded, 1u);
                        }
                    }
                    FENCE_L1();

                    const auto run_w_strips_chunk = [&](uint32_t w_base_addr, uint32_t g_s0, uint32_t b_cnt, uint32_t ci) {
                        const uint32_t wo0 = xc_wo0[ci];
                        const uint32_t mb = xc_mb[ci];
                        const uint32_t nt = xc_nt[ci];
                        const uint32_t x_addr = xc_xaddr[ci];
                        const uint32_t so_strip_b = nt * (use_hw_bf16 ? 32u : 64u);
                        uint32_t max_so_strips = (so_strip_b > 0u) ? (AT_MODEL_STRIP_OUT_BYTES / so_strip_b) : 1u;
                        if (max_so_strips == 0u) max_so_strips = 1u;
                        const uint32_t dst_base_addr =
                            out_dram
                                ? uint32_t(out_row16 + wo0 * c_out)
                                : ((tile == 0u) ? (lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u)
                                                : local_stage_addr);
                        const uint32_t res_base_addr =
                            res_dram ? uint32_t(res_row16 + wo0 * c_out)
                                     : (res_row32 ? uint32_t(res_row32 + wo0 * c_out) : 0u);

                        for (uint32_t loc = 0u; loc < b_cnt; loc += max_so_strips) {
                            const uint32_t cnt = (b_cnt - loc < max_so_strips) ? (b_cnt - loc) : max_so_strips;
                            AuturboStripDesc sd{};
                            sd.x_addr = x_addr;
                            sd.w_base = w_base_addr + loc * lyr.strip_bytes;
                            sd.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                            sd.w_strip_bytes = lyr.strip_bytes;
                            sd.n_strips = cnt;
                            sd.k_tiles = k_tiles;
                            sd.nt = nt;
                            sd.phases = lyr.fidelity;
                            sd.w_format = lyr.weight_format;
                            sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                            sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
                            run_strip_local(sd);

                            if (use_hw_bf16 && out_dram && c_out == 16u && cnt == 1u && (g_s0 + loc) == 0u) {
                                noc_write_sync(c->my_coord, dst_base_addr, AT_MODEL_STRIP_OUT_ADDR, mb * 32u);
                            } else {
                                AtT3ScatterDesc scd{};
                                scd.src_addr = AT_MODEL_STRIP_OUT_ADDR;
                                scd.dst_addr = dst_base_addr;
                                scd.bias_addr = lyr.bias_l1_addr;
                                scd.res_addr = res_base_addr;
                                scd.g_s0 = g_s0 + loc;
                                scd.step_strips = cnt;
                                scd.mb = mb;
                                scd.nt = nt;
                                scd.c_out = c_out;
                                scd.act_flags = scatter_act_flags;
                                const bool use_4cpu = (mb >= 4u) || ((cnt >= 4u) && cout_aligned16);
                                at_t3_run_scatter(scd, use_4cpu);
                            }
                        }
                    };

                    if (!w_in_dram || w_single_loaded) {
                        for (uint32_t ci = 0u; ci < n_xc; ++ci) {
                            run_w_strips_chunk(w_base_fixed, my_ns0, my_n_strips, ci);
                        }
                    } else if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
                        const auto issue_w = [&](uint32_t b, uint32_t dst_buf) -> uint32_t {
                            const uint32_t s_off = b * strips_per_batch;
                            const uint32_t bs =
                                (my_n_strips - s_off < strips_per_batch) ? (my_n_strips - s_off) : strips_per_batch;
                            const uint32_t raw_b = bs * lyr.strip_bytes;
                            const uint32_t read_b = at_align64((raw_b >= 2048u) ? raw_b : 2048u);
                            return ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ, c->dram_noc0[w_ch],
                                                 w_dram_off + s_off * lyr.strip_bytes, dst_buf, read_b);
                        };
                        uint32_t nseq = prefetched_b0 ? nseq0 : issue_w(0u, AT_MODEL_DRAM_PING_A);
                        for (uint32_t b = 0u; b < n_batches; ++b) {
                            const uint32_t cur_buf = (b & 1u) ? AT_MODEL_DRAM_PING_B : AT_MODEL_DRAM_PING_A;
                            const uint32_t nxt_buf = (b & 1u) ? AT_MODEL_DRAM_PING_A : AT_MODEL_DRAM_PING_B;
                            ncrisc_wait(nseq);
                            if (b + 1u < n_batches) {
                                nseq = issue_w(b + 1u, nxt_buf);
                            }
                            const uint32_t b_s0 = b * strips_per_batch;
                            const uint32_t b_cnt =
                                (my_n_strips - b_s0 < strips_per_batch) ? (my_n_strips - b_s0) : strips_per_batch;
                            for (uint32_t ci = 0u; ci < n_xc; ++ci) {
                                run_w_strips_chunk(cur_buf, my_ns0 + b_s0, b_cnt, ci);
                            }
                        }
                    }

                    if (!out_dram) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + xc_wo0[0]) * c_out * 4u,
                                           local_stage_addr, xc_mb[0] * c_out * 4u);
                        }
                    }
                }
            }

            if (out_dram && conv_split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }

    if (conv_split_mode == 1u) {
        if (has_work && sub > 0u) {
            const uint32_t leader_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * (my_os * t_per_s));
            const uint32_t c_lo_b = my_ns0 * 32u;
            const uint32_t c_sz_b = my_n_strips * 32u;
            FENCE_L1();
            const uint32_t base_acks = noc_write_acks();
            uint32_t exp_acks = 0u;
            for (uint32_t ho = ho_start_sub; ho < ho_end_sub; ++ho) {
                const uint32_t row_off = (ho - ho_start_sub) * out_row_bytes;
                for (uint32_t wo = 0u; wo < w_out; ++wo) {
                    const uint32_t off = row_off + wo * c_out * 2u + c_lo_b;
                    exp_acks += noc_write_async(leader_coord, t3_out_addr + off, t3_out_addr + off, c_sz_b);
                }
            }
            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
        at_sync_active();
        if (tile < used_tiles && sub == 0u) {
            tier3_zero_tail(t3_out_addr, (ho_end_sub - ho_start_sub) * out_row_bytes, out_stride);
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, my_os, t3_out_addr);
        }
        at_sync_active();
        return true;
    }
    if (conv_split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, used_tiles, t_per_s, (conv_split_mode == 3u) ? 1u : 2u,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_out * 2u,
                                  my_os, sub, ho_start_sub, ho_end_sub, my_ho0, my_ho1, my_wo0, my_wo1);
        return true;
    }

    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 Space-to-Depth (Focus 2x2) streaming kernel in BF16/FP32:
// interleaves quadrants (even_h, even_w), (odd_h, even_w), (even_h, odd_w), (odd_h, odd_w).
[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static bool run_focus_s2d_stream(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t w_in = lyr.im2col_w_in;
    const uint32_t c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out;
    const uint32_t w_out = lyr.im2col_w_out;
    const uint32_t c_out = 4u * c_in;
    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t in_row_bytes = w_in * c_in * 2u;

    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * c_out * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_out * 2u, true);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_aux_addr;
    (void)t3_aux_bytes;

    if (sp.s1 > sp.s0) {
        Tier3StripeCache in_cache{};
        if (in_dram) {
            tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes,
                             lyr.in_dram_base, in_stride);
        }

        for (uint32_t os = sp.s0; os < sp.s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (sp.split_mode != 0u) ? sp.my_ho0 : ho_start;
            const uint32_t r_ho1 = (sp.split_mode != 0u) ? sp.my_ho1 : ho_end;
            const uint32_t r_wo0 = (sp.split_mode != 0u) ? sp.my_wo0 : 0u;
            const uint32_t r_wo1 = (sp.split_mode != 0u) ? sp.my_wo1 : w_out;

            if (out_dram && sp.split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                if (r_wo1 <= r_wo0) continue;
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;
                const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                            ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                            : (r_wo1 - r_wo0);
                for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                    const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                    float *out32 = (!out_dram)
                                       ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_out)
                                                       : (float *)local_stage_addr)
                                       : nullptr;
                    for (uint32_t qh = 0u; qh < 2u; ++qh) {
                        const uint32_t hi = 2u * ho + qh;
                        const uint16_t *r16 = nullptr;
                        const float *r32 = nullptr;
                        if (in_dram) {
                            const uint32_t si = hi / in_rps;
                            const uint32_t lri = hi - si * in_rps;
                            r16 = (const uint16_t *)(tier3_cache_get(c, in_cache, si) + lri * in_row_bytes);
                        } else {
                            r32 = (const float *)lyr.input_l1_addr + hi * w_in * c_in;
                        }
                        const uint32_t c_even_w = qh * c_in;
                        const uint32_t c_odd_w = (qh + 2u) * c_in;
                        if (out_dram && in_dram && ((c_in & 1u) == 0u) &&
                            ((uintptr_t(r16) & 3u) == 0u) && ((uintptr_t(out16) & 3u) == 0u)) {
                            const uint32_t ci2 = c_in >> 1;
                            const auto *r32p = (const uint32_t *)r16;
                            auto *o32p = (uint32_t *)out16;
                            for (uint32_t p = 0u; p < wb; ++p) {
                                const uint32_t wo = wo0 + p;
                                uint32_t *dp = o32p + wo * (ci2 * 4u);
                                const uint32_t *s0p = r32p + (2u * wo) * ci2;
                                const uint32_t *s1p = s0p + ci2;
                                for (uint32_t i = 0u; i < ci2; ++i) {
                                    dp[qh * ci2 + i] = s0p[i];
                                    dp[(qh + 2u) * ci2 + i] = s1p[i];
                                }
                            }
                            continue;
                        }
                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            const uint32_t wi0 = 2u * wo;
                            const uint32_t wi1 = wi0 + 1u;
                            if (out_dram) {
                                uint16_t *dp = out16 + wo * c_out;
                                if (in_dram) {
                                    const uint16_t *s0p = r16 + wi0 * c_in;
                                    const uint16_t *s1p = r16 + wi1 * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        dp[c_even_w + ci] = s0p[ci];
                                        dp[c_odd_w + ci] = s1p[ci];
                                    }
                                } else {
                                    const float *s0p = r32 + wi0 * c_in;
                                    const float *s1p = r32 + wi1 * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        dp[c_even_w + ci] = at_bh_pack_bf16(s0p[ci]);
                                        dp[c_odd_w + ci] = at_bh_pack_bf16(s1p[ci]);
                                    }
                                }
                            } else {
                                float *dp = out32 + p * c_out;
                                if (in_dram) {
                                    const uint16_t *s0p = r16 + wi0 * c_in;
                                    const uint16_t *s1p = r16 + wi1 * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        dp[c_even_w + ci] = at_bf16_to_f32(s0p[ci]);
                                        dp[c_odd_w + ci] = at_bf16_to_f32(s1p[ci]);
                                    }
                                } else {
                                    const float *s0p = r32 + wi0 * c_in;
                                    const float *s1p = r32 + wi1 * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        dp[c_even_w + ci] = s0p[ci];
                                        dp[c_odd_w + ci] = s1p[ci];
                                    }
                                }
                            }
                        }
                    }
                    if (!out_dram) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u,
                                           local_stage_addr, wb * c_out * 4u);
                        }
                    }
                }
            }
            if (out_dram && sp.split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }
    if (sp.split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, sp.used_tiles, sp.t_per_s, sp.split_mode,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_out * 2u,
                                  sp.my_os, sp.sub, sp.ho_start, sp.ho_end,
                                  sp.my_ho0, sp.my_ho1, sp.my_wo0, sp.my_wo1);
        return true;
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 Pool2d (Separable 1D-V -> 1D-H 4-CPU BF16 MaxPool2d + 1-cycle SRAM
// accumulators + full 120-tile sub-stripe parallelism for arbitrary kh/kw/sh/sw/ph/pw).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_pool2d_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t h_in = lyr.im2col_h_in;
    const uint32_t w_in = lyr.im2col_w_in;
    const uint32_t c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out;
    const uint32_t w_out = lyr.im2col_w_out;
    const uint32_t kh = lyr.im2col_kh;
    const uint32_t kw = lyr.im2col_kw;
    const uint32_t sh = lyr.im2col_sh;
    const uint32_t sw = lyr.im2col_sw;
    const uint32_t ph = lyr.im2col_ph;
    const uint32_t pw = lyr.im2col_pw;
    const uint32_t mode = lyr.gated_mode;
    const float init_val = (mode == 0u) ? -3.40282347e+38f : 0.0f;

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t in_row_bytes = w_in * c_in * 2u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * c_in * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_in * 2u, true);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_aux_addr;
    (void)t3_aux_bytes;

    if (sp.s1 > sp.s0) {
        Tier3StripeCache in_cache{};
        if (in_dram) {
            tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes,
                             lyr.in_dram_base, in_stride);
        }
        const bool sep_max_ok = (mode == 0u) && in_dram && out_dram && ((c_in & 1u) == 0u) && (c_in > 0u);
        const bool fast_1d_reduce = in_dram && out_dram && (sp.split_mode == 0u) &&
                                    (kh == 1u) && (ph == 0u) && (pw == 0u) && (c_in == 1u) &&
                                    (w_out == 1u) && (sh == 1u) && (sw == kw) && (w_in == kw);
        const uint32_t max_cb = (c_in * 4u <= 48u * 1024u) ? c_in : (12u * 1024u);
        const uint32_t max_wb = (max_cb * 4u > 0u) ? ((48u * 1024u) / (max_cb * 4u)) : 1u;
        const float inv_area_fixed = (lyr.attn_scale > 0.0f) ? lyr.attn_scale : q4_recip(float(kh * kw));

        if (fast_1d_reduce) {
            uint32_t cached_si = 0xFFFFFFFFu;
            for (uint32_t os = sp.s0; os < sp.s1; ++os) {
                const uint32_t ho_start = os * out_rps;
                const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * 2u, out_stride);
                auto *out16 = (uint16_t *)t3_out_addr;
                uint32_t ho = ho_start;
                uint32_t si = ho / in_rps;
                uint32_t lri = ho - si * in_rps;
                while (ho < ho_end) {
                    if (si != cached_si) {
                        tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, t3_in_addr);
                        cached_si = si;
                    }
                    uint32_t run = in_rps - lri;
                    if (ho + run > ho_end) run = ho_end - ho;
                    const auto *src16 = (const uint16_t *)(t3_in_addr + lri * kw * 2u);
                    for (uint32_t r = 0u; r < run; ++r) {
                        const uint16_t *row_p = src16 + r * kw;
                        float acc = init_val;
                        if (mode == 0u) {
                            for (uint32_t k = 0u; k < kw; ++k) {
                                const float v = at_bf16_to_f32(row_p[k]);
                                if (v > acc) acc = v;
                            }
                        } else {
                            uint32_t k = 0u;
                            if ((kw & 1u) == 0u && ((uintptr_t(row_p) & 3u) == 0u)) {
                                const auto *r32 = reinterpret_cast<const uint32_t *>(row_p);
                                for (; k < kw; k += 2u) {
                                    const uint32_t pw32 = r32[k >> 1];
                                    acc = q4_add(acc, at_bf16_to_f32(uint16_t(pw32)));
                                    acc = q4_add(acc, at_bf16_to_f32(uint16_t(pw32 >> 16)));
                                }
                            } else {
                                for (; k < kw; ++k) acc = q4_add(acc, at_bf16_to_f32(row_p[k]));
                            }
                            if (inv_area_fixed != 1.0f) acc = q4_mul(acc, inv_area_fixed);
                        }
                        out16[(ho - ho_start) + r] = at_bh_pack_bf16(acc);
                    }
                    ho += run;
                    ++si;
                    lri = 0u;
                }
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
            if (active > 1u) at_sync_active();
            return true;
        }

        for (uint32_t os = sp.s0; os < sp.s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (sp.split_mode != 0u) ? sp.my_ho0 : ho_start;
            const uint32_t r_ho1 = (sp.split_mode != 0u) ? sp.my_ho1 : ho_end;
            const uint32_t r_wo0 = (sp.split_mode != 0u) ? sp.my_wo0 : 0u;
            const uint32_t r_wo1 = (sp.split_mode != 0u) ? sp.my_wo1 : w_out;

            if (out_dram && sp.split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }

            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                if (r_wo1 <= r_wo0) continue;
                const int32_t y_lo = int32_t(ho * sh) - int32_t(ph);
                const int32_t y_hi = y_lo + int32_t(kh);
                const int32_t cy0 = (y_lo > 0) ? y_lo : 0;
                const int32_t cy1 = (y_hi < int32_t(h_in)) ? y_hi : int32_t(h_in);
                const uint32_t valid_h = (cy1 > cy0) ? uint32_t(cy1 - cy0) : 0u;
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;

                if (sep_max_ok) {
                    const int32_t wi_lo_i = int32_t(r_wo0 * sw) - int32_t(pw);
                    const int32_t wi_hi_i = int32_t((r_wo1 - 1u) * sw) - int32_t(pw) + int32_t(kw);
                    const uint32_t wi_min = (wi_lo_i > 0) ? uint32_t(wi_lo_i) : 0u;
                    const uint32_t wi_max_excl =
                        (wi_hi_i < int32_t(w_in)) ? ((wi_hi_i > 0) ? uint32_t(wi_hi_i) : 0u) : w_in;
                    const uint32_t n_wi = (wi_max_excl > wi_min) ? (wi_max_excl - wi_min) : 0u;
                    uint32_t max_cb_sep = (n_wi > 0u) ? (((48u * 1024u) / (n_wi * 2u)) & ~1u) : 1024u;
                    if (max_cb_sep > 1024u) max_cb_sep = 1024u;
                    if (max_cb_sep >= 2u) {
                        const uint32_t max_b_rows = (in_cache.n_slots < 16u) ? in_cache.n_slots : 16u;
                        for (uint32_t c0 = 0u; c0 < c_in; c0 += max_cb_sep) {
                            uint32_t cb = (c_in - c0 < max_cb_sep) ? (c_in - c0) : max_cb_sep;
                            const bool use_4cpu = (cb >= 8u);
                            if (!use_4cpu && cb > 256u) cb = 256u;
                            AtT3PoolMaxDesc pd{};
                            pd.vpool_addr = local_stage_addr;
                            pd.out_row_addr = uint32_t(out16) + c0 * 2u;
                            pd.w_in = w_in;
                            pd.c_in = c_in;
                            pd.c0 = c0;
                            pd.cb = cb;
                            pd.wi_min = wi_min;
                            pd.n_wi = n_wi;
                            pd.wo_lo = r_wo0;
                            pd.wo_hi = r_wo1;
                            pd.kw = kw;
                            pd.sw = sw;
                            pd.pw = pw;
                            if (valid_h == 0u || n_wi == 0u) {
                                pd.nb = 0u;
                                pd.flags = 1u | 2u | (valid_h > 0u ? 4u : 0u);
                                at_t3_run_pool_max(pd, use_4cpu);
                            } else {
                                for (uint32_t hi0 = uint32_t(cy0); hi0 < uint32_t(cy1); hi0 += max_b_rows) {
                                    const uint32_t nb =
                                        (uint32_t(cy1) - hi0 < max_b_rows) ? (uint32_t(cy1) - hi0) : max_b_rows;
                                    for (uint32_t b = 0u; b < nb; ++b) {
                                        const uint32_t hi = hi0 + b;
                                        const uint32_t si = hi / in_rps;
                                        const uint32_t lri = hi - si * in_rps;
                                        pd.row_ptrs[b] = tier3_cache_get(c, in_cache, si) + lri * in_row_bytes;
                                    }
                                    pd.nb = nb;
                                    pd.flags = (hi0 == uint32_t(cy0) ? 1u : 0u) |
                                               (hi0 + nb >= uint32_t(cy1) ? 2u : 0u) | 4u;
                                    at_t3_run_pool_max(pd, use_4cpu);
                                }
                            }
                        }
                        continue;
                    }
                }

                for (uint32_t c0 = 0u; c0 < c_in; c0 += max_cb) {
                    const uint32_t cb = (c_in - c0 < max_cb) ? (c_in - c0) : max_cb;
                    for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                        const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                        auto *acc_base = (float *)local_stage_addr;
                        const uint32_t total_acc = wb * cb;
                        for (uint32_t i = 0u; i < total_acc; ++i) acc_base[i] = init_val;

                        for (uint32_t ky = 0u; ky < kh; ++ky) {
                            const int32_t hi = y_lo + int32_t(ky);
                            if (hi < 0 || hi >= int32_t(h_in)) continue;
                            const uint16_t *r16 = nullptr;
                            const float *r32 = nullptr;
                            if (in_dram) {
                                const uint32_t si = uint32_t(hi) / in_rps;
                                const uint32_t lri = uint32_t(hi) - si * in_rps;
                                r16 = (const uint16_t *)(tier3_cache_get(c, in_cache, si) + lri * in_row_bytes);
                            } else {
                                r32 = (const float *)lyr.input_l1_addr + uint32_t(hi) * w_in * c_in;
                            }
                            for (uint32_t p = 0u; p < wb; ++p) {
                                const uint32_t wo = wo0 + p;
                                float *a = acc_base + p * cb;
                                for (uint32_t kx = 0u; kx < kw; ++kx) {
                                    const int32_t wi = int32_t(wo * sw + kx) - int32_t(pw);
                                    if (wi < 0 || wi >= int32_t(w_in)) continue;
                                    if (in_dram) {
                                        const uint16_t *sp_in = r16 + uint32_t(wi) * c_in + c0;
                                        if (mode == 0u) {
                                            for (uint32_t i = 0u; i < cb; ++i) {
                                                const float v = at_bf16_to_f32(sp_in[i]);
                                                if (v > a[i]) a[i] = v;
                                            }
                                        } else {
                                            for (uint32_t i = 0u; i < cb; ++i) {
                                                a[i] = q4_add(a[i], at_bf16_to_f32(sp_in[i]));
                                            }
                                        }
                                    } else {
                                        const float *sp_in = r32 + uint32_t(wi) * c_in + c0;
                                        if (mode == 0u) {
                                            for (uint32_t i = 0u; i < cb; ++i) {
                                                const float v = sp_in[i];
                                                if (v > a[i]) a[i] = v;
                                            }
                                        } else {
                                            for (uint32_t i = 0u; i < cb; ++i) a[i] = q4_add(a[i], sp_in[i]);
                                        }
                                    }
                                }
                            }
                        }

                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            const int32_t x_lo = int32_t(wo * sw) - int32_t(pw);
                            const int32_t x_hi = x_lo + int32_t(kw);
                            const int32_t cx0 = (x_lo > 0) ? x_lo : 0;
                            const int32_t cx1 = (x_hi < int32_t(w_in)) ? x_hi : int32_t(w_in);
                            const uint32_t valid_w = (cx1 > cx0) ? uint32_t(cx1 - cx0) : 0u;
                            const uint32_t valid_cnt = valid_h * valid_w;
                            float *a = acc_base + p * cb;
                            if (mode == 0u) {
                                if (valid_cnt == 0u) {
                                    for (uint32_t i = 0u; i < cb; ++i) a[i] = 0.0f;
                                }
                            } else {
                                const float inv = (mode == 2u)
                                                      ? ((valid_cnt > 0u) ? q4_recip(float(valid_cnt)) : 0.0f)
                                                      : inv_area_fixed;
                                for (uint32_t i = 0u; i < cb; ++i) a[i] = q4_mul(a[i], inv);
                            }
                            if (out_dram) {
                                uint16_t *dp = out16 + wo * c_in + c0;
                                for (uint32_t i = 0u; i < cb; ++i) dp[i] = at_bh_pack_bf16(a[i]);
                            } else if (tile == 0u) {
                                float *dp = (float *)lyr.output_l1_addr + (ho * w_out + wo) * c_in + c0;
                                for (uint32_t i = 0u; i < cb; ++i) dp[i] = a[i];
                            }
                        }
                        if (!out_dram) {
                            FENCE_L1();
                            if (tile != 0u) {
                                if (cb == c_in) {
                                    noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_in * 4u,
                                                   local_stage_addr, wb * c_in * 4u);
                                } else {
                                    for (uint32_t p = 0u; p < wb; ++p) {
                                        noc_write_sync(c->root_coord,
                                                       lyr.output_l1_addr + ((ho * w_out + wo0 + p) * c_in + c0) * 4u,
                                                       local_stage_addr + p * cb * 4u, cb * 4u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (out_dram && sp.split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }

    if (sp.split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, sp.used_tiles, sp.t_per_s, sp.split_mode,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_in * 2u,
                                  sp.my_os, sp.sub, sp.ho_start, sp.ho_end,
                                  sp.my_ho0, sp.my_ho1, sp.my_wo0, sp.my_wo1);
        return true;
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 Resize (Nearest / Bilinear align_corners=false|true)
// with 32-bit paired unrolled Nearest copy and full 120-tile sub-stripe parallelism.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_resize_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t h_in = lyr.im2col_h_in;
    const uint32_t w_in = lyr.im2col_w_in;
    const uint32_t c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out;
    const uint32_t w_out = lyr.im2col_w_out;
    const uint32_t mode = lyr.gated_mode;
    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t in_row_bytes = w_in * c_in * 2u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * c_in * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_in * 2u, true);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);

    if (sp.s1 > sp.s0) {
        Tier3StripeCache in_cache{};
        if (in_dram) {
            tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes,
                             lyr.in_dram_base, in_stride);
        }
        const float sy = (mode == 2u)
                             ? ((lyr.attn_scale > 0.0f)
                                    ? lyr.attn_scale
                                    : ((h_out > 1u) ? q4_mul(float(h_in - 1u), q4_recip(float(h_out - 1u))) : 0.0f))
                             : ((lyr.attn_scale > 0.0f) ? lyr.attn_scale : q4_mul(float(h_in), q4_recip(float(h_out))));
        const float sx = (mode == 2u)
                             ? ((lyr.norm_eps > 0.0f)
                                    ? lyr.norm_eps
                                    : ((w_out > 1u) ? q4_mul(float(w_in - 1u), q4_recip(float(w_out - 1u))) : 0.0f))
                             : ((lyr.norm_eps > 0.0f) ? lyr.norm_eps : q4_mul(float(w_in), q4_recip(float(w_out))));
        const float max_y = float(h_in - 1u);
        const float max_x = float(w_in - 1u);

        for (uint32_t os = sp.s0; os < sp.s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (sp.split_mode != 0u) ? sp.my_ho0 : ho_start;
            const uint32_t r_ho1 = (sp.split_mode != 0u) ? sp.my_ho1 : ho_end;
            const uint32_t r_wo0 = (sp.split_mode != 0u) ? sp.my_wo0 : 0u;
            const uint32_t r_wo1 = (sp.split_mode != 0u) ? sp.my_wo1 : w_out;

            if (out_dram && sp.split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                if (r_wo1 <= r_wo0) continue;
                const uint32_t max_wb = (!out_dram && tile != 0u && c_in > 0u)
                                            ? ((48u * 1024u >= c_in * 4u) ? ((48u * 1024u) / (c_in * 4u)) : 1u)
                                            : (r_wo1 - r_wo0);
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;
                if (mode == 0u) {
                    uint32_t iy = (ho * h_in) / h_out;
                    if (iy >= h_in) iy = h_in - 1u;
                    const uint16_t *r16 = nullptr;
                    const float *r32 = nullptr;
                    if (in_dram) {
                        const uint32_t si = iy / in_rps;
                        const uint32_t lri = iy - si * in_rps;
                        r16 = (const uint16_t *)(tier3_cache_get(c, in_cache, si) + lri * in_row_bytes);
                    } else {
                        r32 = (const float *)lyr.input_l1_addr + iy * w_in * c_in;
                    }
                    if (out_dram && in_dram && ((c_in & 1u) == 0u) &&
                        ((uintptr_t(r16) & 3u) == 0u) && ((uintptr_t(out16) & 3u) == 0u)) {
                        const uint32_t ci2 = c_in >> 1;
                        const auto *r32p = (const uint32_t *)r16;
                        auto *o32p = (uint32_t *)out16;
                        for (uint32_t wo = r_wo0; wo < r_wo1; ++wo) {
                            uint32_t ix = (wo * w_in) / w_out;
                            if (ix >= w_in) ix = w_in - 1u;
                            const uint32_t *sp32 = r32p + ix * ci2;
                            uint32_t *dp32 = o32p + wo * ci2;
                            uint32_t i = 0u;
                            for (; i + 3u < ci2; i += 4u) {
                                const uint32_t v0 = sp32[i], v1 = sp32[i + 1u], v2 = sp32[i + 2u], v3 = sp32[i + 3u];
                                dp32[i] = v0; dp32[i + 1u] = v1; dp32[i + 2u] = v2; dp32[i + 3u] = v3;
                            }
                            for (; i < ci2; ++i) dp32[i] = sp32[i];
                        }
                        continue;
                    }
                    for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                        const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                        float *out32 = (!out_dram)
                                           ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_in)
                                                           : (float *)local_stage_addr)
                                           : nullptr;
                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            uint32_t ix = (wo * w_in) / w_out;
                            if (ix >= w_in) ix = w_in - 1u;
                            if (out_dram) {
                                uint16_t *dp = out16 + wo * c_in;
                                if (in_dram) {
                                    const uint16_t *sp_in = r16 + ix * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dp[ci] = sp_in[ci];
                                } else {
                                    const float *sp_in = r32 + ix * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dp[ci] = at_bh_pack_bf16(sp_in[ci]);
                                }
                            } else {
                                float *dp = out32 + p * c_in;
                                if (in_dram) {
                                    const uint16_t *sp_in = r16 + ix * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dp[ci] = at_bf16_to_f32(sp_in[ci]);
                                } else {
                                    const float *sp_in = r32 + ix * c_in;
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dp[ci] = sp_in[ci];
                                }
                            }
                        }
                        if (!out_dram) {
                            FENCE_L1();
                            if (tile != 0u) {
                                noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_in * 4u,
                                               local_stage_addr, wb * c_in * 4u);
                            }
                        }
                    }
                } else {
                    float fy = (mode == 2u) ? q4_mul(float(ho), sy)
                                            : q4_sub(q4_mul(q4_add(float(ho), 0.5f), sy), 0.5f);
                    if (fy < 0.0f) fy = 0.0f;
                    if (fy > max_y) fy = max_y;
                    const int32_t y0 = at_f32_floor_to_i32(fy);
                    const int32_t y1 = (y0 + 1 < int32_t(h_in)) ? (y0 + 1) : (int32_t(h_in) - 1);
                    const float wy = q4_sub(fy, float(y0));
                    const float oy_w = q4_sub(1.0f, wy);

                    const uint16_t *r0_16 = nullptr, *r1_16 = nullptr;
                    const float *r0_32 = nullptr, *r1_32 = nullptr;
                    if (in_dram) {
                        const uint32_t s_y0 = uint32_t(y0) / in_rps;
                        const uint32_t lr_y0 = uint32_t(y0) - s_y0 * in_rps;
                        const uint32_t s_y1 = uint32_t(y1) / in_rps;
                        const uint32_t lr_y1 = uint32_t(y1) - s_y1 * in_rps;
                        const uint32_t a0 = tier3_cache_get(c, in_cache, s_y0);
                        r0_16 = (const uint16_t *)(a0 + lr_y0 * in_row_bytes);
                        if (s_y1 == s_y0) {
                            r1_16 = (const uint16_t *)(a0 + lr_y1 * in_row_bytes);
                        } else if (in_cache.n_slots >= 2u) {
                            r1_16 = (const uint16_t *)(tier3_cache_get(c, in_cache, s_y1) + lr_y1 * in_row_bytes);
                        } else {
                            const uint32_t alt_buf =
                                (t3_aux_bytes >= in_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
                            tier3_read_stripe(c, lyr.in_dram_base, in_stride, s_y1, alt_buf);
                            r1_16 = (const uint16_t *)(alt_buf + lr_y1 * in_row_bytes);
                        }
                    } else {
                        r0_32 = (const float *)lyr.input_l1_addr + uint32_t(y0) * w_in * c_in;
                        r1_32 = (const float *)lyr.input_l1_addr + uint32_t(y1) * w_in * c_in;
                    }

                    for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                        const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                        float *out32 = (!out_dram)
                                           ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_in)
                                                           : (float *)local_stage_addr)
                                           : nullptr;
                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            float fx = (mode == 2u) ? q4_mul(float(wo), sx)
                                                    : q4_sub(q4_mul(q4_add(float(wo), 0.5f), sx), 0.5f);
                            if (fx < 0.0f) fx = 0.0f;
                            if (fx > max_x) fx = max_x;
                            const int32_t x0 = at_f32_floor_to_i32(fx);
                            const int32_t x1 = (x0 + 1 < int32_t(w_in)) ? (x0 + 1) : (int32_t(w_in) - 1);
                            const float wx = q4_sub(fx, float(x0));
                            const float ox_w = q4_sub(1.0f, wx);
                            const float w00 = q4_mul(oy_w, ox_w);
                            const float w01 = q4_mul(oy_w, wx);
                            const float w10 = q4_mul(wy, ox_w);
                            const float w11 = q4_mul(wy, wx);
                            const uint32_t ox0 = uint32_t(x0) * c_in;
                            const uint32_t ox1 = uint32_t(x1) * c_in;
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                const float p00 = in_dram ? at_bf16_to_f32(r0_16[ox0 + ci]) : r0_32[ox0 + ci];
                                const float p01 = in_dram ? at_bf16_to_f32(r0_16[ox1 + ci]) : r0_32[ox1 + ci];
                                const float p10 = in_dram ? at_bf16_to_f32(r1_16[ox0 + ci]) : r1_32[ox0 + ci];
                                const float p11 = in_dram ? at_bf16_to_f32(r1_16[ox1 + ci]) : r1_32[ox1 + ci];
                                const float t0 = q4_fma(w00, p00, q4_mul(w01, p01));
                                const float t1 = q4_fma(w10, p10, q4_mul(w11, p11));
                                const float v = q4_add(t0, t1);
                                if (out_dram) out16[wo * c_in + ci] = at_bh_pack_bf16(v);
                                else out32[p * c_in + ci] = v;
                            }
                        }
                        if (!out_dram) {
                            FENCE_L1();
                            if (tile != 0u) {
                                noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_in * 4u,
                                               local_stage_addr, wb * c_in * 4u);
                            }
                        }
                    }
                }
            }
            if (out_dram && sp.split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }
    if (sp.split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, sp.used_tiles, sp.t_per_s, sp.split_mode,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_in * 2u,
                                  sp.my_os, sp.sub, sp.ho_start, sp.ho_end,
                                  sp.my_ho0, sp.my_ho1, sp.my_wo0, sp.my_wo1);
        return true;
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 Concat_C ([C0 | C1]) across all 8 DRAM/L1 combinations
// with 4-CPU paired 32-bit copy and full 120-tile sub-stripe parallelism.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_concat_c_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t c0 = lyr.concat_c0;
    const uint32_t c1 = lyr.concat_c1;
    const uint32_t c_out = c0 + c1;
    const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : (lyr.im2col_w_in ? lyr.im2col_w_in : 1u);
    const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);

    const bool a_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool b_dram = (lyr.src1_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t a_rps = (a_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t a_stride = a_dram ? lyr.in_row_stride() : 0u;
    const uint32_t b_rps = (b_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t b_stride = b_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * c_out * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_out * 2u, true);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, b_dram ? b_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;

    if (sp.s1 > sp.s0) {
        const bool b_uses_res = b_dram && (t3_aux_bytes >= b_stride);
        const uint32_t b_buf = b_uses_res ? t3_aux_addr : t3_in_addr;
        uint32_t cached_a_s = 0xFFFFFFFFu;
        uint32_t cached_b_s = 0xFFFFFFFFu;

        for (uint32_t os = sp.s0; os < sp.s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (sp.split_mode != 0u) ? sp.my_ho0 : ho_start;
            const uint32_t r_ho1 = (sp.split_mode != 0u) ? sp.my_ho1 : ho_end;
            const uint32_t r_wo0 = (sp.split_mode != 0u) ? sp.my_wo0 : 0u;
            const uint32_t r_wo1 = (sp.split_mode != 0u) ? sp.my_wo1 : w_out;

            if (out_dram && sp.split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                if (r_wo1 <= r_wo0) continue;
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;

                if (out_dram && a_dram && b_dram && b_uses_res) {
                    const uint32_t sa = ho / a_rps;
                    const uint32_t lra = ho - sa * a_rps;
                    if (sa != cached_a_s) {
                        tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                        cached_a_s = sa;
                    }
                    const uint32_t sb = ho / b_rps;
                    const uint32_t lrb = ho - sb * b_rps;
                    if (sb != cached_b_s) {
                        tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                        cached_b_s = sb;
                    }
                    const uint16_t *a16 = (const uint16_t *)(t3_in_addr + lra * w_out * c0 * 2u);
                    const uint16_t *b16 = (const uint16_t *)(b_buf + lrb * w_out * c1 * 2u);
                    const uint32_t w_cnt = r_wo1 - r_wo0;
                    AtT3EltDesc ed{};
                    ed.a_addr = uint32_t(a16 + r_wo0 * c0);
                    ed.b_addr = uint32_t(b16 + r_wo0 * c1);
                    ed.out_addr = uint32_t(out16 + r_wo0 * c_out);
                    ed.count = w_cnt;
                    ed.c0 = c0;
                    ed.c1 = c1;
                    ed.kind = 0u;
                    ed.flags = 7u;
                    at_t3_run_eltwise(ed, w_cnt >= 8u);
                    continue;
                }

                const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                            ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                            : (r_wo1 - r_wo0);
                for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                    const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                    float *out32 = (!out_dram)
                                       ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_out)
                                                       : (float *)local_stage_addr)
                                       : nullptr;
                    const uint16_t *a16 = nullptr;
                    const float *a32 = nullptr;
                    if (a_dram) {
                        const uint32_t sa = ho / a_rps;
                        const uint32_t lra = ho - sa * a_rps;
                        if (sa != cached_a_s) {
                            tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                            cached_a_s = sa;
                        }
                        a16 = (const uint16_t *)(t3_in_addr + lra * w_out * c0 * 2u);
                    } else {
                        a32 = (const float *)lyr.input_l1_addr + ho * w_out * c0;
                    }
                    for (uint32_t p = 0u; p < wb; ++p) {
                        const uint32_t wo = wo0 + p;
                        if (out_dram) {
                            uint16_t *dp = out16 + wo * c_out;
                            if (a_dram) {
                                const uint16_t *sp_in = a16 + wo * c0;
                                for (uint32_t i = 0u; i < c0; ++i) dp[i] = sp_in[i];
                            } else {
                                const float *sp_in = a32 + wo * c0;
                                for (uint32_t i = 0u; i < c0; ++i) dp[i] = at_bh_pack_bf16(sp_in[i]);
                            }
                        } else {
                            float *dp = out32 + p * c_out;
                            if (a_dram) {
                                const uint16_t *sp_in = a16 + wo * c0;
                                for (uint32_t i = 0u; i < c0; ++i) dp[i] = at_bf16_to_f32(sp_in[i]);
                            } else {
                                const float *sp_in = a32 + wo * c0;
                                for (uint32_t i = 0u; i < c0; ++i) dp[i] = sp_in[i];
                            }
                        }
                    }
                    const uint16_t *b16 = nullptr;
                    const float *b32 = nullptr;
                    if (b_dram) {
                        const uint32_t sb = ho / b_rps;
                        const uint32_t lrb = ho - sb * b_rps;
                        if (sb != cached_b_s || !b_uses_res) {
                            tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                            cached_b_s = sb;
                            if (!b_uses_res) cached_a_s = 0xFFFFFFFFu;
                        }
                        b16 = (const uint16_t *)(b_buf + lrb * w_out * c1 * 2u);
                    } else {
                        b32 = (const float *)lyr.src1_l1_addr + ho * w_out * c1;
                    }
                    for (uint32_t p = 0u; p < wb; ++p) {
                        const uint32_t wo = wo0 + p;
                        if (out_dram) {
                            uint16_t *dp = out16 + wo * c_out + c0;
                            if (b_dram) {
                                const uint16_t *sp_in = b16 + wo * c1;
                                for (uint32_t i = 0u; i < c1; ++i) dp[i] = sp_in[i];
                            } else {
                                const float *sp_in = b32 + wo * c1;
                                for (uint32_t i = 0u; i < c1; ++i) dp[i] = at_bh_pack_bf16(sp_in[i]);
                            }
                        } else {
                            float *dp = out32 + p * c_out + c0;
                            if (b_dram) {
                                const uint16_t *sp_in = b16 + wo * c1;
                                for (uint32_t i = 0u; i < c1; ++i) dp[i] = at_bf16_to_f32(sp_in[i]);
                            } else {
                                const float *sp_in = b32 + wo * c1;
                                for (uint32_t i = 0u; i < c1; ++i) dp[i] = sp_in[i];
                            }
                        }
                    }
                    if (!out_dram) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u,
                                           local_stage_addr, wb * c_out * 4u);
                        }
                    }
                }
            }
            if (out_dram && sp.split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }
    if (sp.split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, sp.used_tiles, sp.t_per_s, sp.split_mode,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_out * 2u,
                                  sp.my_os, sp.sub, sp.ho_start, sp.ho_end,
                                  sp.my_ho0, sp.my_ho1, sp.my_wo0, sp.my_wo1);
        return true;
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 GatedAct / Elementwise (Add, Mul, SiLU, ReLU, GELU, Sigmoid, Softmax, Concat_M, SwiGLU, GeGLU)
// with 4-CPU paired 32-bit workers and full 120-tile sub-stripe parallelism.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_gated_act_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t c_out = lyr.n_logical;
    const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : (lyr.im2col_w_in ? lyr.im2col_w_in : 1u);
    const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);
    const uint32_t row_elems = w_out * c_out;
    const uint32_t mode = lyr.gated_mode;
    const bool is_concat_m = (mode == AT_GATED_CONCAT_M);
    const bool is_binary =
        (mode >= 1u && mode <= 4u) || is_concat_m || (mode == AT_GATED_DIV) || (mode == AT_GATED_SUB);

    const bool a_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool b_dram = is_binary && (lyr.src1_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t a_rps = (a_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t a_stride = a_dram ? lyr.in_row_stride() : 0u;
    const uint32_t b_rps = (b_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t b_stride = b_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = row_elems * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, b_dram ? b_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    const uint32_t b_buf = (t3_aux_bytes >= b_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
    uint32_t cached_a_s = 0xFFFFFFFFu;
    uint32_t cached_b_s = 0xFFFFFFFFu;

    if (AT_MODEL_HAS_CONCAT_M != 0u && is_concat_m) {
        const uint32_t s0 = (tile * num_out_stripes) / active;
        const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
        if (s1 <= s0) {
            if (out_dram && active > 1u) at_sync_active();
            return out_dram;
        }
        const uint32_t w_a = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
        const uint32_t h_a = lyr.im2col_h_in ? lyr.im2col_h_in : 0u;
        const uint32_t m_a = (h_a > 0u)
                                 ? (h_a * w_a)
                                 : ((lyr.src1_rows > 0u && lyr.m_logical >= lyr.src1_rows)
                                        ? (lyr.m_logical - lyr.src1_rows)
                                        : 0u);
        const uint32_t w_b = lyr.concat_c1 ? lyr.concat_c1 : 1u;
        // Batched zero-copy stripe CONCAT_M fast path (16-deep T3_BATCH A/B reads + pipelined async writes!).
        const uint32_t max_cm_b = (out_stride > 0u) ? (AT_MODEL_X_TILED_BYTES / out_stride) : 0u;
        if (out_dram && a_dram && b_dram && w_a == 1u && w_b == 1u && w_out == 1u &&
            a_rps == out_rps && b_rps == out_rps && a_stride == out_stride && b_stride == out_stride &&
            (m_a % out_rps) == 0u && s1 <= 65535u && max_cm_b >= 1u) {
            const uint32_t sa_cnt = m_a / out_rps;
            for (uint32_t os_lo = s0; os_lo < s1; os_lo += max_cm_b) {
                const uint32_t os_hi = (s1 - os_lo < max_cm_b) ? s1 : (os_lo + max_cm_b);
                const uint32_t mid = (sa_cnt < os_lo) ? os_lo : ((sa_cnt > os_hi) ? os_hi : sa_cnt);
                const uint32_t na = mid - os_lo;
                const uint32_t nb = os_hi - mid;
                if (na > 0u) {
                    const uint32_t rseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH,
                                                        (os_lo & 0xFFFFu) | (na << 16),
                                                        lyr.in_dram_base, AT_MODEL_X_TILED_ADDR, out_stride);
                    ncrisc_wait(rseq);
                }
                if (nb > 0u) {
                    const uint32_t rseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH,
                                                        ((mid - sa_cnt) & 0xFFFFu) | (nb << 16),
                                                        lyr.src1_dram_base, AT_MODEL_X_TILED_ADDR + na * out_stride,
                                                        out_stride);
                    ncrisc_wait(rseq);
                }
                const uint32_t wb_base = noc_write_acks();
                uint32_t wb_exp = 0u;
                const uint32_t n_tot = os_hi - os_lo;
                for (uint32_t i = 0u; i < n_tot; ++i) {
                    const uint32_t os = os_lo + i;
                    const uint32_t s_a = AT_MODEL_X_TILED_ADDR + i * out_stride;
                    if ((os + 1u) * out_rps > h_out) {
                        tier3_zero_tail(s_a, (h_out - os * out_rps) * out_row_bytes, out_stride);
                    }
                    wb_exp += tier3_write_stripe_async(c, lyr.out_dram_base, out_stride, os, s_a);
                }
                if (wb_exp > 0u) {
                    AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
            }
            if (active > 1u) at_sync_active();
            return true;
        }
        const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                    ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                    : w_out;
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            // Zero-CPU-copy fast path for full-stripe prefix copy in CONCAT_M.
            if (out_dram && a_dram && w_a == 1u && w_out == 1u && a_rps == out_rps && a_stride == out_stride &&
                ho_end <= m_a && ho_end - ho_start == out_rps) {
                tier3_read_stripe(c, lyr.in_dram_base, a_stride, os, t3_out_addr);
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
                continue;
            }
            if (out_dram) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;
                for (uint32_t wo0 = 0u; wo0 < w_out; wo0 += max_wb) {
                    const uint32_t wb = (w_out - wo0 < max_wb) ? (w_out - wo0) : max_wb;
                    float *out32 = (!out_dram)
                                       ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_out)
                                                       : (float *)local_stage_addr)
                                       : nullptr;
                    for (uint32_t p = 0u; p < wb; ++p) {
                        const uint32_t wo = wo0 + p;
                        const uint32_t idx = ho * w_out + wo;
                        const bool from_a = (idx < m_a);
                        const bool src_dram = from_a ? a_dram : b_dram;
                        const uint16_t *s16 = nullptr;
                        const float *s32 = nullptr;
                        if (from_a) {
                            if (a_dram) {
                                const uint32_t ha = idx / w_a;
                                const uint32_t wa = idx - ha * w_a;
                                const uint32_t sa = ha / a_rps;
                                const uint32_t lra = ha - sa * a_rps;
                                if (sa != cached_a_s) {
                                    tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                                    cached_a_s = sa;
                                }
                                s16 = (const uint16_t *)(t3_in_addr + (lra * w_a + wa) * c_out * 2u);
                            } else {
                                s32 = (const float *)lyr.input_l1_addr + idx * c_out;
                            }
                        } else {
                            const uint32_t bi = idx - m_a;
                            if (b_dram) {
                                const uint32_t hb = bi / w_b;
                                const uint32_t wb_i = bi - hb * w_b;
                                const uint32_t sb = hb / b_rps;
                                const uint32_t lrb = hb - sb * b_rps;
                                if (sb != cached_b_s) {
                                    tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                                    cached_b_s = sb;
                                }
                                s16 = (const uint16_t *)(b_buf + (lrb * w_b + wb_i) * c_out * 2u);
                            } else {
                                s32 = (const float *)lyr.src1_l1_addr + bi * c_out;
                            }
                        }
                        if (out_dram) {
                            uint16_t *dp = out16 + wo * c_out;
                            if (src_dram) {
                                if (((c_out & 1u) == 0u) && ((uintptr_t(s16) & 3u) == 0u) && ((uintptr_t(dp) & 3u) == 0u)) {
                                    const auto *s32p = (const uint32_t *)s16;
                                    auto *d32p = (uint32_t *)dp;
                                    const uint32_t n2 = c_out >> 1;
                                    for (uint32_t ci = 0u; ci < n2; ++ci) d32p[ci] = s32p[ci];
                                } else {
                                    for (uint32_t ci = 0u; ci < c_out; ++ci) dp[ci] = s16[ci];
                                }
                            } else {
                                for (uint32_t ci = 0u; ci < c_out; ++ci) dp[ci] = at_bh_pack_bf16(s32[ci]);
                            }
                        } else {
                            float *dp = out32 + p * c_out;
                            if (src_dram) {
                                for (uint32_t ci = 0u; ci < c_out; ++ci) dp[ci] = at_bf16_to_f32(s16[ci]);
                            } else {
                                for (uint32_t ci = 0u; ci < c_out; ++ci) dp[ci] = s32[ci];
                            }
                        }
                    }
                    if (!out_dram) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u,
                                           local_stage_addr, wb * c_out * 4u);
                        }
                    }
                }
            }
            if (out_dram) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const bool has_nd_bcast = (AT_MODEL_HAS_ND_BCAST != 0u) && is_binary && (lyr.slice_start == 1u);
    const bool has_bcast = is_binary && (lyr.src1_rows > 0u) && (lyr.src1_cols > 0u) &&
                           (has_nd_bcast || (lyr.src1_rows != lyr.m_logical) || (lyr.src1_cols != c_out));
    const uint32_t b_w = (has_bcast && !has_nd_bcast && h_out > 1u && w_out > 1u && lyr.src1_rows == lyr.m_logical &&
                          (!b_dram || b_rps * w_out * lyr.src1_cols * 2u <= b_stride))
                             ? w_out
                             : 1u;
    const uint32_t b_row_elems_bc = b_w * lyr.src1_cols;

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_out * 2u, true);

    if (sp.s1 > sp.s0) {
        // Batched HW 32-lane SFPU BF16 ADD/SUB/MUL fast path (T3_BATCH A/B + 1-shot SFPU + async writeback!).
        const uint32_t n_os_g = sp.s1 - sp.s0;
        const bool fast_batch_binop =
            (!has_bcast) && a_dram && b_dram && out_dram && (sp.split_mode == 0u) && (w_out == 1u) &&
            (mode == AT_GATED_ADD || mode == AT_GATED_SUB || mode == AT_GATED_MUL) &&
            (a_rps == out_rps) && (b_rps == out_rps) &&
            (a_stride == out_stride) && (b_stride == out_stride) &&
            (out_stride == out_rps * out_row_bytes) && ((out_stride & 255u) == 0u) && (out_stride >= 512u) &&
            (n_os_g >= 2u) && (sp.s0 < 65536u) && (n_os_g <= 65535u) &&
            (n_os_g * 2u * out_stride <= AT_MODEL_X_TILED_BYTES);
        if (fast_batch_binop) {
            const uint32_t a_b = AT_MODEL_X_TILED_ADDR;
            const uint32_t b_b = a_b + n_os_g * out_stride;
            const uint32_t sa = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH, (sp.s0 & 0xFFFFu) | (n_os_g << 16),
                                              lyr.in_dram_base, a_b, out_stride);
            ncrisc_wait(sa);
            const uint32_t sb = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH, (sp.s0 & 0xFFFFu) | (n_os_g << 16),
                                              lyr.src1_dram_base, b_b, out_stride);
            ncrisc_wait(sb);
            const uint32_t bop = (mode == AT_GATED_ADD) ? 0u : ((mode == AT_GATED_SUB) ? 1u : 2u);
            run_bf16_binop_local(a_b, b_b, a_b, (n_os_g * out_stride) >> 1, bop);
            const uint32_t wb_base = noc_write_acks();
            uint32_t wb_exp = 0u;
            for (uint32_t i = 0u; i < n_os_g; ++i) {
                const uint32_t os = sp.s0 + i;
                const uint32_t ho0 = os * out_rps;
                const uint32_t ho1 = (ho0 + out_rps < h_out) ? (ho0 + out_rps) : h_out;
                const uint32_t s_a = a_b + i * out_stride;
                tier3_zero_tail(s_a, (ho1 - ho0) * out_row_bytes, out_stride);
                wb_exp += tier3_write_stripe_async(c, lyr.out_dram_base, out_stride, os, s_a);
            }
            if (wb_exp > 0u) {
                AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
            if (active > 1u) at_sync_active();
            return true;
        }
        // 4-CPU contiguous-run fast path for middle-axis ND broadcast MUL/ADD (e.g. [O, R, I, C] * [O, 1, I, C]).
        const bool fast_4cpu_nd =
            has_nd_bcast && a_dram && b_dram && out_dram && (w_out == 1u) && (sp.split_mode == 0u) &&
            (lyr.src1_cols == c_out) && ((c_out & 1u) == 0u) &&
            (mode == AT_GATED_MUL || mode == AT_GATED_ADD) &&
            (lyr.transpose_in_shape[0] == 1u) && (lyr.transpose_perm[1] == 0u) &&
            (lyr.transpose_perm[2] == 1u) && (lyr.transpose_perm[3] == 0u);
        if (fast_4cpu_nd) {
            const uint32_t nd_d3 = lyr.transpose_in_shape[3];
            const uint32_t nd_d23 = lyr.transpose_in_shape[2] * nd_d3;
            for (uint32_t os = sp.s0; os < sp.s1; ++os) {
                const uint32_t ho_start = os * out_rps;
                const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
                uint32_t ho = ho_start;
                while (ho < ho_end) {
                    const uint32_t sa = ho / a_rps;
                    const uint32_t lra = ho - sa * a_rps;
                    if (sa != cached_a_s) {
                        tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                        cached_a_s = sa;
                    }
                    const uint32_t q_o = ho / nd_d23;
                    const uint32_t rem_o = ho - q_o * nd_d23;
                    const uint32_t r_in = (rem_o >= nd_d3) ? (rem_o % nd_d3) : rem_o;
                    const uint32_t r_b = q_o * nd_d3 + r_in;
                    const uint32_t sb = r_b / b_rps;
                    const uint32_t lrb = r_b - sb * b_rps;
                    if (sb != cached_b_s) {
                        tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                        cached_b_s = sb;
                    }
                    uint32_t run = ho_end - ho;
                    if (a_rps - lra < run) run = a_rps - lra;
                    if (b_rps - lrb < run) run = b_rps - lrb;
                    if (nd_d3 - r_in < run) run = nd_d3 - r_in;
                    const uint32_t n_el = run * c_out;
                    AtT3EltDesc ed{};
                    ed.a_addr = t3_in_addr + lra * out_row_bytes;
                    ed.b_addr = b_buf + lrb * out_row_bytes;
                    ed.out_addr = t3_out_addr + (ho - ho_start) * out_row_bytes;
                    ed.count = n_el;
                    ed.kind = 1u;
                    ed.flags = (mode << 8);
                    at_t3_run_eltwise(ed, n_el >= 128u);
                    ho += run;
                }
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
            if (active > 1u) at_sync_active();
            return true;
        }

        for (uint32_t os = sp.s0; os < sp.s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
            const uint32_t r_ho0 = (sp.split_mode != 0u) ? sp.my_ho0 : ho_start;
            const uint32_t r_ho1 = (sp.split_mode != 0u) ? sp.my_ho1 : ho_end;
            const uint32_t r_wo0 = (sp.split_mode != 0u) ? sp.my_wo0 : 0u;
            const uint32_t r_wo1 = (sp.split_mode != 0u) ? sp.my_wo1 : w_out;

            if (out_dram && sp.split_mode == 0u) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            for (uint32_t ho = r_ho0; ho < r_ho1; ++ho) {
                if (r_wo1 <= r_wo0) continue;
                const uint16_t *a16 = nullptr;
                const float *a32 = nullptr;
                if (a_dram) {
                    const uint32_t sa = ho / a_rps;
                    const uint32_t lra = ho - sa * a_rps;
                    if (sa != cached_a_s) {
                        tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                        cached_a_s = sa;
                    }
                    a16 = (const uint16_t *)(t3_in_addr + lra * row_elems * 2u);
                } else {
                    a32 = (const float *)lyr.input_l1_addr + ho * row_elems;
                }
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;

                if (has_bcast) {
                    const bool bcast_2d_h = (!has_nd_bcast) && (b_w == 1u) && (h_out > 1u) && (w_out > 1u) &&
                                            (lyr.src1_rows == h_out) && (lyr.src1_rows != w_out) &&
                                            (lyr.src1_cols <= c_out);
                    const bool bcast_2d_wflat = (!has_nd_bcast) && (b_w == 1u) && (h_out > 1u) && (w_out > 1u) &&
                                                (lyr.src1_rows == 1u) && (lyr.src1_cols == w_out * c_out);
                    const bool nd_mid_fast = has_nd_bcast && (lyr.transpose_in_shape[0] == 1u) &&
                                             (lyr.transpose_perm[1] == 0u) && (lyr.transpose_perm[2] == 1u) &&
                                             (lyr.transpose_perm[3] == 0u);
                    const uint32_t nd_d2 = lyr.transpose_in_shape[2];
                    const uint32_t nd_d3 = lyr.transpose_in_shape[3];
                    const uint32_t nd_d23 = nd_d2 * nd_d3;
                    const bool fast_pair_bc = a_dram && b_dram && out_dram && (b_w == 1u) && (!bcast_2d_wflat) &&
                                              (lyr.src1_cols == c_out) && ((c_out & 1u) == 0u) &&
                                              (mode == AT_GATED_MUL || mode == AT_GATED_ADD || mode == AT_GATED_SUB);
                    const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                                ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                                : (r_wo1 - r_wo0);
                    for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                        const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                        float *out32 = (!out_dram)
                                           ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_out)
                                                           : (float *)local_stage_addr)
                                           : nullptr;
                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            const uint32_t r_out = ho * w_out + wo;
                            uint32_t r_b = 0u;
                            if (nd_mid_fast) {
                                const uint32_t q_o = r_out / nd_d23;
                                const uint32_t rem_o = r_out - q_o * nd_d23;
                                const uint32_t r_in = (rem_o >= nd_d3) ? (rem_o % nd_d3) : rem_o;
                                r_b = q_o * nd_d3 + r_in;
                            } else if (has_nd_bcast) {
                                uint32_t tmp = r_out, rb = 0u, bmul = 1u;
                                for (int k = 3; k >= 0; --k) {
                                    const uint32_t dk = lyr.transpose_in_shape[k];
                                    const uint32_t coord = (dk > 1u) ? (tmp % dk) : 0u;
                                    if (dk > 1u) tmp /= dk;
                                    if (lyr.transpose_perm[k] == 0u) {
                                        rb += coord * bmul;
                                        bmul *= dk;
                                    }
                                }
                                r_b = rb;
                            } else if (b_w > 1u || bcast_2d_h) r_b = ho;
                            else if (bcast_2d_wflat) r_b = 0u;
                            else r_b = r_out % lyr.src1_rows;

                            const uint16_t *b16_row = nullptr;
                            const float *b32_row = nullptr;
                            if (b_dram) {
                                const uint32_t sb = r_b / b_rps;
                                const uint32_t lrb = r_b - sb * b_rps;
                                if (sb != cached_b_s) {
                                    tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                                    cached_b_s = sb;
                                }
                                b16_row = (const uint16_t *)(b_buf + lrb * b_row_elems_bc * 2u);
                            } else {
                                b32_row = (const float *)lyr.src1_l1_addr + r_b * b_row_elems_bc;
                            }
                            if (fast_pair_bc &&
                                (((uintptr_t(a16 + wo * c_out) | uintptr_t(b16_row) | uintptr_t(out16 + wo * c_out)) & 3u) == 0u)) {
                                if (c_out >= 256u && ((c_out & 127u) == 0u) &&
                                    (((uintptr_t(a16 + wo * c_out) | uintptr_t(b16_row) | uintptr_t(out16 + wo * c_out)) & 15u) == 0u)) {
                                    const uint32_t bop = (mode == AT_GATED_ADD) ? 0u : ((mode == AT_GATED_SUB) ? 1u : 2u);
                                    run_bf16_binop_local(uint32_t(uintptr_t(a16 + wo * c_out)),
                                                         uint32_t(uintptr_t(b16_row)),
                                                         uint32_t(uintptr_t(out16 + wo * c_out)), c_out, bop);
                                } else if (c_out >= 128u) {
                                    AtT3EltDesc ed{};
                                    ed.a_addr = uint32_t(uintptr_t(a16 + wo * c_out));
                                    ed.b_addr = uint32_t(uintptr_t(b16_row));
                                    ed.out_addr = uint32_t(uintptr_t(out16 + wo * c_out));
                                    ed.count = c_out;
                                    ed.kind = 1u;
                                    ed.flags = (mode << 8);
                                    at_t3_run_eltwise(ed, true);
                                } else {
                                    const auto *pa32 = reinterpret_cast<const uint32_t *>(a16 + wo * c_out);
                                    const auto *pb32 = reinterpret_cast<const uint32_t *>(b16_row);
                                    auto *po32 = reinterpret_cast<uint32_t *>(out16 + wo * c_out);
                                    const uint32_t nw = c_out >> 1;
                                    if (mode == AT_GATED_MUL) {
                                        for (uint32_t wi = 0u; wi < nw; ++wi) {
                                            const uint32_t wa = pa32[wi], wb32 = pb32[wi];
                                            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb32)));
                                            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb32 >> 16)));
                                            po32[wi] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
                                        }
                                    } else if (mode == AT_GATED_ADD) {
                                        for (uint32_t wi = 0u; wi < nw; ++wi) {
                                            const uint32_t wa = pa32[wi], wb32 = pb32[wi];
                                            const float y0 = q4_add(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb32)));
                                            const float y1 = q4_add(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb32 >> 16)));
                                            po32[wi] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
                                        }
                                    } else {
                                        for (uint32_t wi = 0u; wi < nw; ++wi) {
                                            const uint32_t wa = pa32[wi], wb32 = pb32[wi];
                                            const float y0 = q4_sub(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb32)));
                                            const float y1 = q4_sub(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb32 >> 16)));
                                            po32[wi] = uint32_t(at_bh_pack_bf16(y0)) | (uint32_t(at_bh_pack_bf16(y1)) << 16);
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                    uint32_t c_b = 0u;
                                    if (b_w > 1u) c_b = wo * lyr.src1_cols + (ci % lyr.src1_cols);
                                    else if (bcast_2d_wflat) c_b = wo * c_out + ci;
                                    else c_b = ci % lyr.src1_cols;
                                    const uint32_t idx = wo * c_out + ci;
                                    const float va = a_dram ? at_bf16_to_f32(a16[idx]) : a32[idx];
                                    const float vb = b_dram ? at_bf16_to_f32(b16_row[c_b]) : b32_row[c_b];
                                    const float y = at_t3_eval_gated(va, vb, mode, lyr.scalar_const, lyr.scalar_const2);
                                    if (out_dram) out16[idx] = at_bh_pack_bf16(y);
                                    else out32[p * c_out + ci] = y;
                                }
                            }
                        }
                        if (!out_dram) {
                            FENCE_L1();
                            if (tile != 0u) {
                                noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u,
                                               local_stage_addr, wb * c_out * 4u);
                            }
                        }
                    }
                    continue;
                }

                const uint16_t *b16 = nullptr;
                const float *b32 = nullptr;
                if (is_binary) {
                    if (b_dram) {
                        const uint32_t sb = ho / b_rps;
                        const uint32_t lrb = ho - sb * b_rps;
                        if (sb != cached_b_s) {
                            tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                            cached_b_s = sb;
                        }
                        b16 = (const uint16_t *)(b_buf + lrb * row_elems * 2u);
                    } else {
                        b32 = (const float *)lyr.src1_l1_addr + ho * row_elems;
                    }
                }
                if (mode == AT_GATED_SOFTMAX) {
                    const uint32_t n_pix = r_wo1 - r_wo0;
                    if (out_dram && a_dram && c_out > 0u && c_out <= 256u && n_pix > 0u) {
                        const uint32_t a_ptr = uint32_t(a16 + r_wo0 * c_out);
                        const uint32_t o_ptr = uint32_t(out16 + r_wo0 * c_out);
                        AtT3EltDesc ed{};
                        ed.a_addr = a_ptr;
                        ed.b_addr = 0u;
                        ed.out_addr = o_ptr;
                        ed.count = n_pix;
                        ed.c0 = c_out;
                        ed.c1 = 0u;
                        ed.kind = 2u;
                        ed.flags = 0u;
                        const bool use_4cpu =
                            (n_pix >= 4u) && (((c_out & 1u) == 0u) || ((o_ptr & 3u) == 0u));
                        at_t3_run_eltwise(ed, use_4cpu);
                        continue;
                    }
                    const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                                ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                                : (r_wo1 - r_wo0);
                    for (uint32_t wo0 = r_wo0; wo0 < r_wo1; wo0 += max_wb) {
                        const uint32_t wb = (r_wo1 - wo0 < max_wb) ? (r_wo1 - wo0) : max_wb;
                        float *out32 = (!out_dram)
                                           ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_out)
                                                           : (float *)local_stage_addr)
                                           : nullptr;
                        for (uint32_t p = 0u; p < wb; ++p) {
                            const uint32_t wo = wo0 + p;
                            const uint32_t base = wo * c_out;
                            float mx = -3.40282347e+38f;
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                if (v > mx) mx = v;
                            }
                            float sum = 0.0f;
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                sum = q4_add(sum, q4_exp(q4_sub(v, mx)));
                            }
                            const float inv_s = q4_recip(sum);
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                const float y = q4_mul(q4_exp(q4_sub(v, mx)), inv_s);
                                if (out_dram) out16[base + ci] = at_bh_pack_bf16(y);
                                else out32[p * c_out + ci] = y;
                            }
                        }
                        if (!out_dram) {
                            FENCE_L1();
                            if (tile != 0u) {
                                noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_out * 4u,
                                               local_stage_addr, wb * c_out * 4u);
                            }
                        }
                    }
                    continue;
                }

                const uint32_t e_lo = r_wo0 * c_out;
                const uint32_t e_hi = r_wo1 * c_out;
                const uint32_t e_cnt = e_hi - e_lo;
                const bool elt_fast_mode = (mode < AT_GATED_DIV) || (mode == AT_GATED_SUB) ||
                                           (mode == AT_GATED_SCALE) || (mode == AT_GATED_ADD_CONST);
                if (elt_fast_mode && out_dram && a_dram && (!is_binary || b_dram) && e_cnt >= 2u && ((e_cnt & 1u) == 0u)) {
                    const uint32_t a_ptr = uint32_t(a16 + e_lo);
                    const uint32_t b_ptr = is_binary ? uint32_t(b16 + e_lo) : 0u;
                    const uint32_t o_ptr = uint32_t(out16 + e_lo);
                    if ((mode == AT_GATED_ADD || mode == AT_GATED_SUB || mode == AT_GATED_MUL) &&
                        e_cnt >= 256u && ((e_cnt & 127u) == 0u) &&
                        (((a_ptr | b_ptr | o_ptr) & 15u) == 0u)) {
                        const uint32_t bop = (mode == AT_GATED_ADD) ? 0u : ((mode == AT_GATED_SUB) ? 1u : 2u);
                        run_bf16_binop_local(a_ptr, b_ptr, o_ptr, e_cnt, bop);
                        continue;
                    }
                    if (((a_ptr & 3u) == 0u) && ((o_ptr & 3u) == 0u) && (!is_binary || ((b_ptr & 3u) == 0u))) {
                        AtT3EltDesc ed{};
                        ed.a_addr = a_ptr;
                        ed.b_addr = b_ptr;
                        ed.out_addr = o_ptr;
                        ed.count = e_cnt;
                        ed.c0 = q4_bits(lyr.scalar_const);
                        ed.c1 = 0u;
                        ed.kind = 1u;
                        ed.flags = 7u | (mode << 8);
                        at_t3_run_eltwise(ed, e_cnt >= 32u);
                        continue;
                    }
                }

                const uint32_t max_eb = (!out_dram && tile != 0u) ? (12u * 1024u) : e_cnt;
                for (uint32_t e0 = e_lo; e0 < e_hi; e0 += max_eb) {
                    const uint32_t eb = (e_hi - e0 < max_eb) ? (e_hi - e0) : max_eb;
                    float *out32 = (!out_dram)
                                       ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + ho * row_elems + e0)
                                                       : (float *)local_stage_addr)
                                       : nullptr;
                    for (uint32_t i = 0u; i < eb; ++i) {
                        const uint32_t idx = e0 + i;
                        const float va = a_dram ? at_bf16_to_f32(a16[idx]) : a32[idx];
                        const float vb = is_binary ? (b_dram ? at_bf16_to_f32(b16[idx]) : b32[idx]) : 0.0f;
                        const float y = at_t3_eval_gated(va, vb, mode, lyr.scalar_const, lyr.scalar_const2);
                        if (out_dram) out16[idx] = at_bh_pack_bf16(y);
                        else out32[i] = y;
                    }
                    if (!out_dram) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * row_elems + e0) * 4u,
                                           local_stage_addr, eb * 4u);
                        }
                    }
                }
            }
            if (out_dram && sp.split_mode == 0u) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
    }
    if (sp.split_mode != 0u) {
        tier3_sub_commit_ho_or_wo(c, tile, sp.used_tiles, sp.t_per_s, sp.split_mode,
                                  t3_out_addr, lyr.out_dram_base, out_stride, out_row_bytes, c_out * 2u,
                                  sp.my_os, sp.sub, sp.ho_start, sp.ho_end,
                                  sp.my_ho0, sp.my_ho1, sp.my_wo0, sp.my_wo1);
        return true;
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Tier-3 GridSample (zeros/border padding, align_corners=false|true).
[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_gs_nchw_row_fast_o2(
    const uint16_t *p0_base, const uint16_t *p1_base, uint32_t s_p0_row0, uint32_t split_row,
    uint32_t in_plane_row0, uint32_t h_in, uint32_t w_in,
    const uint32_t *g32_base, uint32_t w_out_n, uint16_t *o16,
    bool border_pad, bool align_corners) {
    const float max_x = float(w_in - 1u), max_y = float(h_in - 1u);
    const float fw = float(w_in), fh = float(h_in);
    for (uint32_t wo = 0u; wo < w_out_n; ++wo) {
        const uint32_t gp32 = g32_base[wo];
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
            const uint32_t sy0 = in_plane_row0 + uint32_t(y0);
            const uint16_t *r0 = (sy0 < split_row) ? (p0_base + (sy0 - s_p0_row0) * w_in)
                                                   : (p1_base + (sy0 - split_row) * w_in);
            if (x0_ok) acc = q4_fma(w00, at_bf16_to_f32(r0[x0]), acc);
            if (x1_ok) acc = q4_fma(w01, at_bf16_to_f32(r0[x1]), acc);
        }
        if (y1_ok && (x0_ok || x1_ok)) {
            const uint32_t sy1 = in_plane_row0 + uint32_t(y1);
            const uint16_t *r1 = (sy1 < split_row) ? (p0_base + (sy1 - s_p0_row0) * w_in)
                                                   : (p1_base + (sy1 - split_row) * w_in);
            if (x0_ok) acc = q4_fma(w10, at_bf16_to_f32(r1[x0]), acc);
            if (x1_ok) acc = q4_fma(w11, at_bf16_to_f32(r1[x1]), acc);
        }
        o16[wo] = at_bh_pack_bf16(acc);
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_grid_sample_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out;
    const uint32_t mode = lyr.gated_mode;
    const bool border_pad = (mode & 1u) != 0u;
    const bool align_corners = (mode & 2u) != 0u;
    const bool nchw_layout = (mode & 4u) != 0u;
    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool grid_dram = (lyr.src1_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t g_rps = (grid_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t g_stride = grid_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;

    if (nchw_layout) {
        // Native NCHW GridSample: input [N, C, H_in, W_in] (row = W_in),
        // grid [N, H_out, W_out, 2] (row = 2), output [N, C, H_out, W_out] (row = W_out).
        const uint32_t c_ch = c_in;
        const uint32_t h_out_n = w_out;
        const uint32_t w_out_n = lyr.n_logical;
        const uint32_t m_rows = lyr.m_logical;
        const uint32_t in_row_b_n = w_in * 2u;
        const uint32_t out_row_b_n = w_out_n * 2u;
        const uint32_t num_out_s_n = out_dram ? ((m_rows + out_rps - 1u) / out_rps) : m_rows;
        const uint32_t s0 = (tile * num_out_s_n) / active;
        const uint32_t s1 = ((tile + 1u) * num_out_s_n) / active;
        if (s1 <= s0) {
            if (out_dram && active > 1u) at_sync_active();
            return out_dram;
        }
        const uint32_t out_need = out_dram ? out_stride : 0u;
        const uint32_t in_need = in_dram ? in_stride : 0u;
        uint32_t g_req = 0u;
        if (grid_dram && AT_MODEL_TIER3_BUF_BYTES > in_need + out_need &&
            (AT_MODEL_TIER3_BUF_BYTES - in_need - out_need) >= g_stride) {
            g_req = g_stride;
        }
        uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
        tier3_partition_buf(out_need, g_req, t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
        const uint32_t g_buf = (t3_aux_bytes >= g_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
        Tier3StripeCache in_cache{};
        if (in_dram) {
            tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes, lyr.in_dram_base, in_stride);
        }
        uint32_t cached_g_s = 0xFFFFFFFFu;
        const float max_x = float(w_in - 1u), max_y = float(h_in - 1u);
        const uint32_t r_init = s0 * out_rps;
        uint32_t ho = r_init % h_out_n;
        uint32_t nc = r_init / h_out_n;
        uint32_t ni = nc / c_ch;
        uint32_t ci_cnt = nc - ni * c_ch;
        const bool two_stripe_plane_ok = in_dram && out_dram && grid_dram && (h_in <= in_rps) && (in_cache.n_slots >= 2u);
        uint32_t cached_plane_nc = 0xFFFFFFFFu;
        const uint16_t *plane_p0 = nullptr, *plane_p1 = nullptr;
        uint32_t plane_s0_row0 = 0u, plane_split_row = 0u;
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t r_start = os * out_rps;
            const uint32_t r_end = (r_start + out_rps < m_rows) ? (r_start + out_rps) : m_rows;
            if (out_dram) {
                tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_b_n, out_stride);
            }
            for (uint32_t r = r_start; r < r_end; ++r) {
                const uint32_t in_plane_row0 = nc * h_in;
                const uint32_t g_base_row = (ni * h_out_n + ho) * w_out_n;
                uint16_t *o16 = out_dram ? (uint16_t *)(t3_out_addr + (r - r_start) * out_row_b_n) : nullptr;
                const uint32_t dst_a = lyr.output_l1_addr + r * w_out_n * 4u;
                float *o32 = (!out_dram) ? ((tile == 0u) ? (float *)dst_a : (float *)(local_stage_addr + (dst_a & 15u))) : nullptr;
                uint32_t sg = grid_dram ? (g_base_row / g_rps) : 0u;
                uint32_t lrg = grid_dram ? (g_base_row - sg * g_rps) : 0u;
                if (two_stripe_plane_ok && (lrg + w_out_n <= g_rps)) {
                    if (nc != cached_plane_nc) {
                        const uint32_t sp0 = in_plane_row0 / in_rps;
                        plane_s0_row0 = sp0 * in_rps;
                        plane_split_row = plane_s0_row0 + in_rps;
                        plane_p0 = (const uint16_t *)tier3_cache_get(c, in_cache, sp0);
                        plane_p1 = (in_plane_row0 + h_in > plane_split_row)
                                       ? (const uint16_t *)tier3_cache_get(c, in_cache, sp0 + 1u)
                                       : plane_p0;
                        cached_plane_nc = nc;
                    }
                    if (sg != cached_g_s) {
                        tier3_read_stripe(c, lyr.src1_dram_base, g_stride, sg, g_buf);
                        cached_g_s = sg;
                    }
                    // Batch consecutive rows within the same (nc plane, grid stripe) across all 4 CPUs!
                    uint32_t g_run = r_end - r;
                    const uint32_t rem_plane = h_out_n - ho;
                    if (rem_plane < g_run) g_run = rem_plane;
                    const uint32_t rem_g = (g_rps - lrg) / w_out_n;
                    if (rem_g < g_run) g_run = rem_g;
                    if (g_run >= 8u) {
                        AtT3FaDesc fd{};
                        fd.src_addr = uint32_t(uintptr_t(plane_p0));
                        fd.dst_addr = uint32_t(uintptr_t(o16));
                        fd.aux_addr = uint32_t(uintptr_t(((const uint32_t *)g_buf) + lrg));
                        fd.mode = 4u;
                        fd.p0 = uint32_t(uintptr_t(plane_p1));
                        fd.p1 = in_plane_row0 - plane_s0_row0;
                        fd.p2 = in_rps;
                        fd.p3 = h_in;
                        fd.p4 = w_in;
                        fd.p5 = g_run;
                        fd.p6 = (w_out_n & 0xFFFFu) | ((border_pad ? 1u : 0u) << 16) | ((align_corners ? 1u : 0u) << 17);
                        at_t3_run_fa_work(fd);
                        r += (g_run - 1u);
                        ho += g_run;
                        if (ho == h_out_n) {
                            ho = 0u;
                            ++nc;
                            if (++ci_cnt == c_ch) { ci_cnt = 0u; ++ni; }
                        }
                        continue;
                    }
                    t3_gs_nchw_row_fast_o2(plane_p0, plane_p1, plane_s0_row0, plane_split_row,
                                           in_plane_row0, h_in, w_in,
                                           ((const uint32_t *)g_buf) + lrg, w_out_n, o16,
                                           border_pad, align_corners);
                    if (++ho == h_out_n) {
                        ho = 0u;
                        ++nc;
                        if (++ci_cnt == c_ch) { ci_cnt = 0u; ++ni; }
                    }
                    continue;
                }
                for (uint32_t wo = 0u; wo < w_out_n; ++wo) {
                    float gx = 0.0f, gy = 0.0f;
                    if (grid_dram) {
                        if (sg != cached_g_s) {
                            tier3_read_stripe(c, lyr.src1_dram_base, g_stride, sg, g_buf);
                            cached_g_s = sg;
                        }
                        const uint32_t gp32 = ((const uint32_t *)g_buf)[lrg];
                        gx = at_bf16_to_f32(uint16_t(gp32));
                        gy = at_bf16_to_f32(uint16_t(gp32 >> 16));
                        if (++lrg == g_rps) { lrg = 0u; ++sg; }
                    } else {
                        const auto *gp32 = (const float *)lyr.src1_l1_addr + (g_base_row + wo) * 2u;
                        gx = gp32[0];
                        gy = gp32[1];
                    }
                    float ix = align_corners ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), max_x)
                                             : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), float(w_in)), 0.5f), 0.5f);
                    float iy = align_corners ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), max_y)
                                             : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), float(h_in)), 0.5f), 0.5f);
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
                        const uint32_t sy0 = in_plane_row0 + uint32_t(y0);
                        if (in_dram) {
                            const uint32_t s_y0 = sy0 / in_rps;
                            const uint32_t lr0 = sy0 - s_y0 * in_rps;
                            const auto *r0 = (const uint16_t *)(tier3_cache_get(c, in_cache, s_y0) + lr0 * in_row_b_n);
                            if (x0_ok) acc = q4_fma(w00, at_bf16_to_f32(r0[x0]), acc);
                            if (x1_ok) acc = q4_fma(w01, at_bf16_to_f32(r0[x1]), acc);
                        } else {
                            const auto *r0 = (const float *)lyr.input_l1_addr + sy0 * w_in;
                            if (x0_ok) acc = q4_fma(w00, r0[x0], acc);
                            if (x1_ok) acc = q4_fma(w01, r0[x1], acc);
                        }
                    }
                    if (y1_ok && (x0_ok || x1_ok)) {
                        const uint32_t sy1 = in_plane_row0 + uint32_t(y1);
                        if (in_dram) {
                            const uint32_t s_y1 = sy1 / in_rps;
                            const uint32_t lr1 = sy1 - s_y1 * in_rps;
                            const auto *r1 = (const uint16_t *)(tier3_cache_get(c, in_cache, s_y1) + lr1 * in_row_b_n);
                            if (x0_ok) acc = q4_fma(w10, at_bf16_to_f32(r1[x0]), acc);
                            if (x1_ok) acc = q4_fma(w11, at_bf16_to_f32(r1[x1]), acc);
                        } else {
                            const auto *r1 = (const float *)lyr.input_l1_addr + sy1 * w_in;
                            if (x0_ok) acc = q4_fma(w10, r1[x0], acc);
                            if (x1_ok) acc = q4_fma(w11, r1[x1], acc);
                        }
                    }
                    if (out_dram) o16[wo] = at_bh_pack_bf16(acc);
                    else o32[wo] = acc;
                }
                if (!out_dram) {
                    FENCE_L1();
                    if (tile != 0u) noc_write_sync(c->root_coord, dst_a, uint32_t(o32), w_out_n * 4u);
                }
                if (++ho == h_out_n) {
                    ho = 0u;
                    ++nc;
                    if (++ci_cnt == c_ch) { ci_cnt = 0u; ++ni; }
                }
            }
            if (out_dram) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const uint32_t in_row_bytes = w_in * c_in * 2u;
    const uint32_t out_row_bytes = w_out * c_in * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, grid_dram ? g_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    const uint32_t g_buf = (t3_aux_bytes >= g_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
    Tier3StripeCache in_cache{};
    if (in_dram) {
        tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes, lyr.in_dram_base, in_stride);
    }
    uint32_t cached_g_s = 0xFFFFFFFFu;
    const uint32_t bviews = (lyr.batch_views > 1u) ? lyr.batch_views : 1u;
    const uint32_t h_in_view = (bviews > 1u) ? (h_in / bviews) : h_in;
    const uint32_t h_out_view = (bviews > 1u) ? (h_out / bviews) : h_out;
    const float max_x = float(w_in - 1u), max_y = float(h_in_view - 1u);
    const uint32_t max_wb = (!out_dram && tile != 0u && c_in > 0u)
                                ? ((48u * 1024u >= c_in * 4u) ? ((48u * 1024u) / (c_in * 4u)) : 1u)
                                : w_out;

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t ho_start = os * out_rps;
        const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
        }
        for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
            const uint32_t v_idx = (bviews > 1u) ? (ho / h_out_view) : 0u;
            const uint32_t v_in_base = v_idx * h_in_view;
            const uint16_t *g16 = nullptr;
            const float *g32 = nullptr;
            if (grid_dram) {
                const uint32_t sg = ho / g_rps;
                const uint32_t lrg = ho - sg * g_rps;
                if (sg != cached_g_s) {
                    tier3_read_stripe(c, lyr.src1_dram_base, g_stride, sg, g_buf);
                    cached_g_s = sg;
                }
                g16 = (const uint16_t *)(g_buf + lrg * w_out * 4u);
            } else {
                g32 = (const float *)lyr.src1_l1_addr + ho * w_out * 2u;
            }
            uint16_t *out16 = out_dram
                                  ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                  : nullptr;
            for (uint32_t wo0 = 0u; wo0 < w_out; wo0 += max_wb) {
                const uint32_t wb = (w_out - wo0 < max_wb) ? (w_out - wo0) : max_wb;
                float *out32 = (!out_dram)
                                   ? ((tile == 0u) ? ((float *)lyr.output_l1_addr + (ho * w_out + wo0) * c_in)
                                                   : (float *)local_stage_addr)
                                   : nullptr;
                for (uint32_t p = 0u; p < wb; ++p) {
                    const uint32_t wo = wo0 + p;
                    const float gx = grid_dram ? at_bf16_to_f32(g16[wo * 2u + 0u]) : g32[wo * 2u + 0u];
                    const float gy = grid_dram ? at_bf16_to_f32(g16[wo * 2u + 1u]) : g32[wo * 2u + 1u];
                    float ix = align_corners ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), max_x)
                                             : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), float(w_in)), 0.5f), 0.5f);
                    float iy = align_corners ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), max_y)
                                             : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), float(h_in_view)), 0.5f), 0.5f);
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
                        if (y0 >= int32_t(h_in_view)) y0 = int32_t(h_in_view) - 1;
                        if (y1 < 0) y1 = 0;
                        if (y1 >= int32_t(h_in_view)) y1 = int32_t(h_in_view) - 1;
                    }
                    const bool y0_ok = (y0 >= 0 && y0 < int32_t(h_in_view));
                    const bool y1_ok = (y1 >= 0 && y1 < int32_t(h_in_view));
                    const bool x0_ok = (x0 >= 0 && x0 < int32_t(w_in));
                    const bool x1_ok = (x1 >= 0 && x1 < int32_t(w_in));
                    const uint16_t *r0_16 = nullptr, *r1_16 = nullptr;
                    const float *r0_32 = nullptr, *r1_32 = nullptr;
                    if (in_dram) {
                        uint32_t s_y0 = 0xFFFFFFFFu;
                        uint32_t a0 = 0u;
                        if (y0_ok) {
                            const uint32_t sy0 = v_in_base + uint32_t(y0);
                            s_y0 = sy0 / in_rps;
                            const uint32_t lr0 = sy0 - s_y0 * in_rps;
                            a0 = tier3_cache_get(c, in_cache, s_y0);
                            r0_16 = (const uint16_t *)(a0 + lr0 * in_row_bytes);
                        }
                        if (y1_ok) {
                            const uint32_t sy1 = v_in_base + uint32_t(y1);
                            const uint32_t s_y1 = sy1 / in_rps;
                            const uint32_t lr1 = sy1 - s_y1 * in_rps;
                            if (s_y1 == s_y0) {
                                r1_16 = (const uint16_t *)(a0 + lr1 * in_row_bytes);
                            } else if (in_cache.n_slots >= 2u || !y0_ok) {
                                r1_16 = (const uint16_t *)(tier3_cache_get(c, in_cache, s_y1) + lr1 * in_row_bytes);
                            } else {
                                tier3_read_stripe(c, lyr.in_dram_base, in_stride, s_y1, AT_MODEL_X_TILED_ADDR);
                                r1_16 = (const uint16_t *)(AT_MODEL_X_TILED_ADDR + lr1 * in_row_bytes);
                            }
                        }
                    } else {
                        if (y0_ok) r0_32 = (const float *)lyr.input_l1_addr + (v_in_base + uint32_t(y0)) * w_in * c_in;
                        if (y1_ok) r1_32 = (const float *)lyr.input_l1_addr + (v_in_base + uint32_t(y1)) * w_in * c_in;
                    }
                    if (in_dram && out_dram && ((c_in & 1u) == 0u) &&
                        (((uintptr_t(out16 + wo * c_in) & 3u) == 0u))) {
                        const uint32_t *p00 = (y0_ok && x0_ok) ? reinterpret_cast<const uint32_t *>(r0_16 + uint32_t(x0) * c_in) : nullptr;
                        const uint32_t *p01 = (y0_ok && x1_ok) ? reinterpret_cast<const uint32_t *>(r0_16 + uint32_t(x1) * c_in) : nullptr;
                        const uint32_t *p10 = (y1_ok && x0_ok) ? reinterpret_cast<const uint32_t *>(r1_16 + uint32_t(x0) * c_in) : nullptr;
                        const uint32_t *p11 = (y1_ok && x1_ok) ? reinterpret_cast<const uint32_t *>(r1_16 + uint32_t(x1) * c_in) : nullptr;
                        auto *po32 = reinterpret_cast<uint32_t *>(out16 + wo * c_in);
                        const uint32_t nw = c_in >> 1;
                        if (p00 && p01 && p10 && p11) {
                            for (uint32_t wi = 0u; wi < nw; ++wi) {
                                const uint32_t u00 = p00[wi], u01 = p01[wi], u10 = p10[wi], u11 = p11[wi];
                                float a0 = q4_fma(w00, at_bf16_to_f32(uint16_t(u00)), 0.0f);
                                a0 = q4_fma(w01, at_bf16_to_f32(uint16_t(u01)), a0);
                                a0 = q4_fma(w10, at_bf16_to_f32(uint16_t(u10)), a0);
                                a0 = q4_fma(w11, at_bf16_to_f32(uint16_t(u11)), a0);
                                float a1 = q4_fma(w00, at_bf16_to_f32(uint16_t(u00 >> 16)), 0.0f);
                                a1 = q4_fma(w01, at_bf16_to_f32(uint16_t(u01 >> 16)), a1);
                                a1 = q4_fma(w10, at_bf16_to_f32(uint16_t(u10 >> 16)), a1);
                                a1 = q4_fma(w11, at_bf16_to_f32(uint16_t(u11 >> 16)), a1);
                                po32[wi] = uint32_t(at_bh_pack_bf16(a0)) | (uint32_t(at_bh_pack_bf16(a1)) << 16);
                            }
                        } else {
                            for (uint32_t wi = 0u; wi < nw; ++wi) {
                                float a0 = 0.0f, a1 = 0.0f;
                                if (p00) { const uint32_t u = p00[wi]; a0 = q4_fma(w00, at_bf16_to_f32(uint16_t(u)), a0); a1 = q4_fma(w00, at_bf16_to_f32(uint16_t(u >> 16)), a1); }
                                if (p01) { const uint32_t u = p01[wi]; a0 = q4_fma(w01, at_bf16_to_f32(uint16_t(u)), a0); a1 = q4_fma(w01, at_bf16_to_f32(uint16_t(u >> 16)), a1); }
                                if (p10) { const uint32_t u = p10[wi]; a0 = q4_fma(w10, at_bf16_to_f32(uint16_t(u)), a0); a1 = q4_fma(w10, at_bf16_to_f32(uint16_t(u >> 16)), a1); }
                                if (p11) { const uint32_t u = p11[wi]; a0 = q4_fma(w11, at_bf16_to_f32(uint16_t(u)), a0); a1 = q4_fma(w11, at_bf16_to_f32(uint16_t(u >> 16)), a1); }
                                po32[wi] = uint32_t(at_bh_pack_bf16(a0)) | (uint32_t(at_bh_pack_bf16(a1)) << 16);
                            }
                        }
                    } else {
                        for (uint32_t ci = 0u; ci < c_in; ++ci) {
                            float acc = 0.0f;
                            if (y0_ok && x0_ok) acc = q4_fma(w00, in_dram ? at_bf16_to_f32(r0_16[uint32_t(x0) * c_in + ci]) : r0_32[uint32_t(x0) * c_in + ci], acc);
                            if (y0_ok && x1_ok) acc = q4_fma(w01, in_dram ? at_bf16_to_f32(r0_16[uint32_t(x1) * c_in + ci]) : r0_32[uint32_t(x1) * c_in + ci], acc);
                            if (y1_ok && x0_ok) acc = q4_fma(w10, in_dram ? at_bf16_to_f32(r1_16[uint32_t(x0) * c_in + ci]) : r1_32[uint32_t(x0) * c_in + ci], acc);
                            if (y1_ok && x1_ok) acc = q4_fma(w11, in_dram ? at_bf16_to_f32(r1_16[uint32_t(x1) * c_in + ci]) : r1_32[uint32_t(x1) * c_in + ci], acc);
                            if (out_dram) out16[wo * c_in + ci] = at_bh_pack_bf16(acc);
                            else out32[p * c_in + ci] = acc;
                        }
                    }
                }
                if (!out_dram) {
                    FENCE_L1();
                    if (tile != 0u) {
                        noc_write_sync(c->root_coord, lyr.output_l1_addr + (ho * w_out + wo0) * c_in * 4u,
                                       local_stage_addr, wb * c_in * 4u);
                    }
                }
            }
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) {
        at_sync_active();
    }
    return out_dram;
}

// Model-agnostic Weight-Stationary Tier-3 Linear (1x GDDR6 weight read per chunk,
// L1-pinned or DRAM-streamed weights, pre_norm, bias_in_k or bias_l1_addr, HW SFPU + PACR BF16,
// optional res_in_dram + post_res_act, and automatic 256-k_tile splitting for arbitrary K > 4096).
[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void at_norm_bf16_row_4cpu(
    const uint16_t *in_bf16, uint16_t *out_bf16, uint32_t dim, uint32_t norm_kind,
    float eps, const float *gamma, const float *beta) {
    if (dim <= 512u || (dim & 1u) != 0u || (((uintptr_t(in_bf16) | uintptr_t(out_bf16)) & 3u) != 0u)) {
        at_norm_bf16_row(in_bf16, out_bf16, dim, norm_kind, eps, gamma, beta);
        return;
    }
    const float inv_d = q4_recip(float(dim));
    float mean = 0.0f;
    float rstd = 1.0f;
    const uint32_t stat_addr = AT_MM_DESC_ADDR + 0x100u;
    const volatile float *sp = (const volatile float *)stat_addr;
    if ((dim & 7u) == 0u) {
        if (norm_kind == 1u) {
            AtT3FaDesc sd0{};
            sd0.src_addr = uint32_t(uintptr_t(in_bf16));
            sd0.dst_addr = stat_addr;
            sd0.mode = 12u;
            sd0.p0 = dim;
            sd0.p1 = 0u;
            at_t3_run_fa_work(sd0);
            const float sum = q4_add(q4_add(sp[0], sp[1]), q4_add(sp[2], sp[3]));
            mean = q4_mul(sum, inv_d);
            sd0.p1 = 1u;
            sd0.p2 = q4_bits(mean);
            at_t3_run_fa_work(sd0);
            const float var_sum = q4_add(q4_add(sp[0], sp[1]), q4_add(sp[2], sp[3]));
            rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_d), eps));
        } else {
            AtT3FaDesc sd0{};
            sd0.src_addr = uint32_t(uintptr_t(in_bf16));
            sd0.dst_addr = stat_addr;
            sd0.mode = 12u;
            sd0.p0 = dim;
            sd0.p1 = 2u;
            at_t3_run_fa_work(sd0);
            const float sq_sum = q4_add(q4_add(sp[0], sp[1]), q4_add(sp[2], sp[3]));
            rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_d), eps));
        }
    } else if (norm_kind == 1u) {
        float sum = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) sum = q4_add(sum, at_bf16_to_f32(in_bf16[i]));
        mean = q4_mul(sum, inv_d);
        float var_sum = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const float d = q4_sub(at_bf16_to_f32(in_bf16[i]), mean);
            var_sum = q4_fma(d, d, var_sum);
        }
        rstd = q4_rsqrt(q4_add(q4_mul(var_sum, inv_d), eps));
    } else {
        float sq_sum = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const float v = at_bf16_to_f32(in_bf16[i]);
            sq_sum = q4_fma(v, v, sq_sum);
        }
        rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_d), eps));
    }
    AtT3FaDesc nd{};
    nd.src_addr = uint32_t(uintptr_t(in_bf16));
    nd.dst_addr = uint32_t(uintptr_t(out_bf16));
    nd.aux_addr = uint32_t(uintptr_t(gamma));
    nd.mode = 8u;
    nd.p0 = dim;
    nd.p1 = norm_kind;
    nd.p2 = q4_bits(mean);
    nd.p3 = q4_bits(rstd);
    nd.p4 = uint32_t(uintptr_t(beta));
    at_t3_run_fa_work(nd);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void t3_add_res_bf16_row(
    uint16_t *o16, const uint16_t *r16, uint32_t n, uint32_t post_res_act, uint32_t act) {
    if (post_res_act == 0u && n >= 256u && ((n & 127u) == 0u) && (((uintptr_t(o16) | uintptr_t(r16)) & 15u) == 0u)) {
        run_bf16_binop_local(uint32_t(uintptr_t(o16)), uint32_t(uintptr_t(r16)),
                             uint32_t(uintptr_t(o16)), n, 0u);
        return;
    }
    if (post_res_act == 0u && n >= 256u && ((n & 1u) == 0u) && (((uintptr_t(o16) | uintptr_t(r16)) & 3u) == 0u)) {
        AtT3FaDesc rd{};
        rd.src_addr = uint32_t(uintptr_t(r16));
        rd.dst_addr = uint32_t(uintptr_t(o16));
        rd.mode = 7u;
        rd.p0 = n;
        at_t3_run_fa_work(rd);
        return;
    }
    uint32_t i = 0u;
    if (post_res_act == 0u && (((uintptr_t(o16) | uintptr_t(r16)) & 3u) == 0u)) {
        auto *o32 = reinterpret_cast<uint32_t *>(o16);
        const auto *r32 = reinterpret_cast<const uint32_t *>(r16);
        for (; i + 8u <= n; i += 8u) {
            const uint32_t oa0 = o32[(i >> 1) + 0u], oa1 = o32[(i >> 1) + 1u];
            const uint32_t oa2 = o32[(i >> 1) + 2u], oa3 = o32[(i >> 1) + 3u];
            const uint32_t ra0 = r32[(i >> 1) + 0u], ra1 = r32[(i >> 1) + 1u];
            const uint32_t ra2 = r32[(i >> 1) + 2u], ra3 = r32[(i >> 1) + 3u];
            o32[(i >> 1) + 0u] = uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa0)), at_bf16_to_f32(uint16_t(ra0))))) |
                                 (uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa0 >> 16)), at_bf16_to_f32(uint16_t(ra0 >> 16))))) << 16);
            o32[(i >> 1) + 1u] = uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa1)), at_bf16_to_f32(uint16_t(ra1))))) |
                                 (uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa1 >> 16)), at_bf16_to_f32(uint16_t(ra1 >> 16))))) << 16);
            o32[(i >> 1) + 2u] = uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa2)), at_bf16_to_f32(uint16_t(ra2))))) |
                                 (uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa2 >> 16)), at_bf16_to_f32(uint16_t(ra2 >> 16))))) << 16);
            o32[(i >> 1) + 3u] = uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa3)), at_bf16_to_f32(uint16_t(ra3))))) |
                                 (uint32_t(at_bh_pack_bf16(q4_add(at_bf16_to_f32(uint16_t(oa3 >> 16)), at_bf16_to_f32(uint16_t(ra3 >> 16))))) << 16);
        }
    }
    for (; i < n; ++i) {
        float v = q4_add(at_bf16_to_f32(o16[i]), at_bf16_to_f32(r16[i]));
        if (post_res_act != 0u) v = at_t3_apply_act(v, act);
        o16[i] = at_bh_pack_bf16(v);
    }
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_linear_tier3_ws(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const bool res_dram = (lyr.res_in_dram != 0u);
    const bool has_res = res_dram || (lyr.residual_l1_addr != 0u);
    const bool w_in_dram = (lyr.dram_base_offset != 0xFFFFFFFFu);
    const bool is_gu = (AT_MODEL_HAS_GU_LINEAR != 0u) &&
                       (lyr.activation == AT_ACT_SWIGLU_GU || lyr.activation == AT_ACT_GEGLU_GU ||
                        lyr.activation >= AT_ACT_CUSTOM_DUAL_BASE);
    const uint32_t slot_stride = is_gu ? (2u * lyr.strip_bytes) : lyr.strip_bytes;
    const uint32_t k_tiles = lyr.k_padded >> 4;
    const uint32_t n_strips = lyr.n_padded >> 4;
    const uint32_t w_face_bytes = (lyr.weight_format == AT_FMT_BF16)
                                      ? 512u
                                      : ((lyr.weight_format == AT_FMT_BFP8) ? 272u : 144u);

    const uint32_t in_w_pix = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
    const uint32_t out_w_pix = lyr.im2col_w_out ? lyr.im2col_w_out : 1u;
    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t out_cnt = (AT_MODEL_HAS_MULTI_OUT_LINEAR != 0u && lyr.out_count > 0u) ? uint32_t(lyr.out_count) : 1u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_h = out_dram ? (lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / out_w_pix)) : lyr.m_logical;
    const uint32_t out_stripe_rows = out_dram ? (out_rps * out_w_pix) : 1u;
    uint32_t b_out_base[4] = {};
    uint32_t b_out_stride[4] = {};
    uint32_t b_out_rps[4] = {1u, 1u, 1u, 1u};
    uint32_t b_out_n[4] = {};
    uint32_t out_total_bytes = 0u;
    uint32_t min_rps = 0xFFFFFFFFu;
    uint32_t lcm_rps = 1u;
    for (uint32_t b = 0u; b < out_cnt; ++b) {
        b_out_base[b] = out_dram ? lyr.branch_out_dram_base(b) : 0u;
        b_out_stride[b] = out_dram ? lyr.branch_out_row_stride(b) : 0u;
        const uint32_t rps_b = (out_dram && lyr.branch_out_rps(b) > 0u) ? lyr.branch_out_rps(b) : 1u;
        b_out_rps[b] = rps_b;
        b_out_n[b] = (out_cnt > 1u) ? lyr.out_n_logical[b] : lyr.n_logical;
        out_total_bytes += b_out_stride[b];
        if (rps_b < min_rps) min_rps = rps_b;
        uint32_t ga = lcm_rps, gb = rps_b;
        while (gb != 0u) {
            const uint32_t t = ga % gb;
            ga = gb;
            gb = t;
        }
        lcm_rps = (ga > 0u) ? ((lcm_rps / ga) * rps_b) : rps_b;
    }
    if (min_rps == 0xFFFFFFFFu) min_rps = 1u;
    const uint32_t res_rps = (res_dram && lyr.res_rows_per_stripe > 0u) ? lyr.res_rows_per_stripe : 1u;
    const uint32_t res_stride = res_dram ? lyr.res_row_stride() : 0u;

    const bool row_2d =
        (AT_MODEL_HAS_2D_LINEAR != 0u) && (lyr.m_groups > 1u) && (lyr.m_groups == c->active_rows) && (lyr.n_groups == c->row_tiles) &&
        (active == lyr.m_groups * lyr.n_groups) && (c->row_tiles > 1u) && out_dram && in_dram;
    const bool pair_2d =
        (AT_MODEL_HAS_2D_LINEAR != 0u) && (!row_2d) && (lyr.m_groups > 1u) && (lyr.m_groups == c->active_pairs) && (lyr.n_groups == c->pair_tiles) &&
        (active == lyr.m_groups * lyr.n_groups) && (c->pair_tiles > 1u) && out_dram && in_dram;
    const bool grp_2d = row_2d || pair_2d;
    const uint32_t g_sz = row_2d ? c->row_tiles : (pair_2d ? c->pair_tiles : ((active > 0u) ? active : 1u));
    const uint32_t g_base_tile = row_2d ? (c->row * c->grid_cols)
                                        : (pair_2d ? ((c->row & ~1u) * c->grid_cols) : 0u);
    const uint32_t g_ldr_tile = row_2d ? c->row_leader_tile : (pair_2d ? c->pair_leader_tile : 0u);
    const uint32_t g_rank = grp_2d ? (tile - g_base_tile) : tile;
    const bool is_g_ldr = (tile == g_ldr_tile);
    const uint32_t g_ldr_coord = row_2d ? c->row_leader_coord : (pair_2d ? c->pair_leader_coord : c->root_coord);
    const auto g_sync = [&]() {
        if (row_2d) {
            at_sync_row();
        } else if (pair_2d) {
            at_sync_pair();
        } else if (active > 1u) {
            at_sync_active();
        }
    };
    const auto g_mcast = [&](uint32_t addr, uint32_t bytes) {
        if (row_2d) {
            mcast_write_row(addr, addr, bytes);
        } else if (pair_2d) {
            mcast_write_pair(addr, addr, bytes);
        } else {
            mcast_write_active(addr, addr, bytes);
        }
    };

    const bool tile_active_w = grp_2d ? (tile < lyr.m_groups * lyr.n_groups) : ((lyr.m_groups <= 1u) || (tile < lyr.n_groups));
    const AtTileShard sh = at_tile_shard(lyr, tile);
    const uint32_t my_strips = tile_active_w ? uint32_t(sh.strip_count) : 0u;
    const uint32_t my_s0 = uint32_t(sh.strip_start);

    const uint32_t w_n_tiles = (lyr.m_groups > 1u) ? lyr.n_groups : active;
    const uint32_t max_tile_strips = (w_n_tiles > 0u) ? ((n_strips + w_n_tiles - 1u) / w_n_tiles) : 0u;
    const uint32_t w_buf_addr = AT_MODEL_DRAM_PING_A;
    const uint32_t w_buf_cap = (AT_MODEL_DRAM_PING_B == AT_MODEL_DRAM_PING_A + AT_MODEL_DRAM_PING_BYTES)
                                   ? (2u * AT_MODEL_DRAM_PING_BYTES)
                                   : AT_MODEL_DRAM_PING_BYTES;
    uint32_t max_w_strips = max_tile_strips;
    if (w_in_dram) {
        max_w_strips = (w_buf_cap >= slot_stride && slot_stride > 0u) ? (w_buf_cap / slot_stride) : 1u;
        if (max_tile_strips > 0u && max_w_strips > max_tile_strips) max_w_strips = max_tile_strips;
    }
    if (max_w_strips == 0u) max_w_strips = 1u;
    const uint32_t n_w_chunks = (max_tile_strips > 0u) ? ((max_tile_strips + max_w_strips - 1u) / max_w_strips) : 1u;
    const uint32_t w_raw_used = max_w_strips * slot_stride;
    const uint32_t w_used_b = w_in_dram ? at_align64((w_raw_used >= 2048u) ? w_raw_used : 2048u) : 0u;
    const uint32_t w_tail_addr = w_buf_addr + w_used_b;
    const uint32_t w_tail_cap = (n_w_chunks == 1u && w_buf_cap > w_used_b) ? (w_buf_cap - w_used_b) : 0u;

    const bool split_k = (AT_MODEL_HAS_SPLIT_K_LINEAR != 0u) && (k_tiles > 256u) &&
                         ((k_tiles * 8u * 32u > AT_MODEL_X_TILED_BYTES) ||
                          (in_dram && k_tiles * 16u * 64u > AT_MODEL_X_TILED_BYTES));
    const uint32_t k_blk_cap = split_k ? 256u : k_tiles;
    const bool hw_sfpu_act = (!split_k) && (lyr.bias_l1_addr == 0u) && (lyr.post_res_act == 0u) &&
                             (lyr.activation != AT_ACT_NONE);
    const bool use_hw_bf16 = out_dram && (!split_k) && (lyr.bias_l1_addr == 0u) &&
                             (lyr.activation == AT_ACT_NONE || hw_sfpu_act || (lyr.post_res_act != 0u));
    const uint32_t so_mult = (split_k && is_gu) ? 2u : 1u;
    const uint32_t so_row_b = (use_hw_bf16 ? 32u : 64u) * so_mult;
    uint32_t max_nt = (k_blk_cap > 0u) ? ((AT_MODEL_X_TILED_BYTES / (k_blk_cap * 32u)) & ~7u) : 16u;
    const uint32_t max_nt_so = (AT_MODEL_STRIP_OUT_BYTES / so_row_b) & ~7u;
    if (max_nt_so < max_nt) max_nt = max_nt_so;
    if (max_nt > 64u) max_nt = 64u;
    if (max_nt < 8u) max_nt = 8u;
    uint32_t m_chunk_cap = max_nt;
    if (in_dram && k_blk_cap > 0u) {
        // Keep m_chunk_cap within compact-broadcast + HW-tilize capacity (using unused w_buf tail when larger!)
        // to avoid 32B per-ktile scatter storms while maximizing M-chunk size on wide-K layers.
        uint32_t max_m_compact = (AT_MODEL_X_TILED_BYTES / (k_blk_cap * 64u)) & ~7u;
        if (w_tail_cap > 0u) {
            const uint32_t eff_wt = (w_tail_cap < AT_MODEL_X_TILED_BYTES) ? w_tail_cap : AT_MODEL_X_TILED_BYTES;
            const uint32_t m_wt = (eff_wt / (k_blk_cap * 32u)) & ~7u;
            if (m_wt > max_m_compact) max_m_compact = m_wt;
        }
        if (max_m_compact >= 16u && m_chunk_cap > max_m_compact) {
            m_chunk_cap = max_m_compact;
        }
    }
    if (out_dram && out_stripe_rows > m_chunk_cap && out_stripe_rows <= max_nt) {
        m_chunk_cap = out_stripe_rows;
    }

    // Disjoint lcm_rps-aligned height slice per row/pair group in BLOCK_2D mode.
    uint32_t grp_h0 = 0u;
    uint32_t grp_h1 = out_dram ? out_h : 1u;
    if (grp_2d) {
        const uint32_t n_h_units = (out_h + lcm_rps - 1u) / lcm_rps;
        const uint32_t mg = tile / lyr.n_groups;
        const uint32_t u0 = (mg * n_h_units) / lyr.m_groups;
        const uint32_t u1 = ((mg + 1u) * n_h_units) / lyr.m_groups;
        grp_h0 = u0 * lcm_rps;
        grp_h1 = (u1 * lcm_rps < out_h) ? (u1 * lcm_rps) : out_h;
    }

    const uint32_t aux_need = (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes > 0u)
                                  ? at_align64((lyr.aux_dram_bytes >= 2048u) ? lyr.aux_dram_bytes : 2048u)
                                  : 0u;
    uint32_t os_per_tile = 1u;
    if (grp_2d && out_dram && out_total_bytes > 0u) {
        const uint32_t k_rem_elem = (k_blk_cap > 0u) ? (lyr.k_logical % (k_blk_cap * 16u)) : 0u;
        const bool k_rem_win_ok =
            (k_rem_elem == 0u) ||
            (((k_rem_elem & 15u) == 0u) && (k_rem_elem * 2u >= 2048u) && (((k_rem_elem * 2u) & 63u) == 0u));
        const uint32_t in_need =
            (split_k && lyr.pre_norm == AT_NORM_NONE && in_rps == 1u && in_w_pix == 1u &&
             k_blk_cap * 32u >= 2048u && k_blk_cap * 32u <= in_stride && k_rem_win_ok)
                ? (k_blk_cap * 32u)
                : in_stride;
        const uint32_t fixed_need = in_need + (res_dram ? res_stride : 0u) + aux_need;
        if (AT_MODEL_TIER3_BUF_BYTES > fixed_need) {
            uint32_t cand_os = (AT_MODEL_TIER3_BUF_BYTES - fixed_need) / out_total_bytes;
            const uint32_t unit_m = g_sz * min_rps * out_w_pix;
            const uint32_t max_spt = (unit_m > 0u) ? ((m_chunk_cap + unit_m - 1u) / unit_m) : 1u;
            if (max_spt >= 1u && cand_os > max_spt) cand_os = max_spt;
            if (cand_os >= 4u) os_per_tile = 4u;
            else if (cand_os >= 2u) os_per_tile = 2u;
            else os_per_tile = 1u;
        }
    }
    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? (os_per_tile * out_total_bytes) : 0u, (res_dram ? res_stride : 0u) + aux_need,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    (void)t3_aux_bytes;
    uint32_t b_t3_out[4] = {};
    uint32_t b_off_acc = t3_out_addr;
    for (uint32_t b = 0u; b < out_cnt; ++b) {
        b_t3_out[b] = b_off_acc;
        b_off_acc += os_per_tile * b_out_stride[b];
    }
    const uint32_t t3_res_addr = t3_aux_addr;
    const uint32_t norm_aux_addr = t3_aux_addr + (res_dram ? res_stride : 0u);
    const float *norm_gamma = nullptr;
    const float *norm_beta = nullptr;
    if (aux_need > 0u) {
        tier3_read_aux(c, tile, lyr.aux_dram_base, 0u, aux_need, norm_aux_addr);
        if (lyr.aux_dram_bytes >= lyr.k_logical * 4u) {
            norm_gamma = (const float *)norm_aux_addr;
        }
        if (lyr.aux_dram_bytes >= 2u * lyr.k_logical * 4u) {
            norm_beta = (const float *)norm_aux_addr + lyr.k_logical;
        }
    } else if (lyr.aux_l1_addr != 0u) {
        norm_gamma = (const float *)lyr.aux_l1_addr;
    }

    struct AtWPrefetch {
        uint32_t cmd = 0u, a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, seq = 0u;
        inline void fire() {
            if (cmd == AT_NCRISC_CMD_DRAM_READ_STRIDED) {
                seq = ncrisc_issue5(cmd, a0, a1, a2, a3, a4);
                cmd = 0u;
            } else if (cmd != 0u) {
                seq = ncrisc_issue4(cmd, a0, a1, a2, a3);
                cmd = 0u;
            }
        }
        inline void wait() {
            if (cmd != 0u) fire();
            if (seq != 0u) { ncrisc_wait(seq); seq = 0u; }
        }
    };

    const auto pack_and_bcast_x = [&](uint32_t m_lo, uint32_t mb, uint32_t nt, uint32_t kb, uint32_t kc,
                                      bool pre_sync, AtWPrefetch *wp = nullptr) __attribute__((optimize("Os"))) {
        const uint32_t k_off = kb * 16u;
        const uint32_t k_cnt = kc * 16u;
        if (in_dram) {
            if (g_sz > 1u && pre_sync) {
                g_sync();
            }
            const uint32_t h_lo = m_lo / in_w_pix;
            const uint32_t h_hi = (m_lo + mb - 1u) / in_w_pix;
            const uint32_t is_start = h_lo / in_rps;
            const uint32_t is_end = (h_hi / in_rps) + 1u;
            const uint32_t n_in_s = is_end - is_start;
            const uint32_t row_bytes_k = k_cnt * 2u;
            const uint32_t norm_off = at_align64(row_bytes_k);
            const uint32_t xt_bytes_k = at_align64(kc * nt * 32u);
            const uint32_t valid_k_blk =
                (lyr.k_logical > k_off)
                    ? ((lyr.k_logical - k_off < k_cnt) ? (lyr.k_logical - k_off) : k_cnt)
                    : 0u;
            const uint32_t win_k_bytes = valid_k_blk * 2u;
            const bool zero_copy_full_ok =
                (lyr.pre_norm == AT_NORM_NONE) && (k_off == 0u) && ((lyr.k_logical & 15u) == 0u) &&
                (lyr.k_logical <= k_cnt) && (((lyr.k_logical * 2u) & 15u) == 0u);
            const bool zero_copy_win_ok =
                (!zero_copy_full_ok) && (lyr.pre_norm == AT_NORM_NONE) && (in_rps == 1u) && (in_w_pix == 1u) &&
                ((k_off & 31u) == 0u) && (valid_k_blk > 0u) && ((valid_k_blk & 15u) == 0u) &&
                (win_k_bytes >= 2048u) && ((win_k_bytes & 63u) == 0u) &&
                (k_off * 2u + win_k_bytes <= in_stride);
            const bool zero_copy_shape_ok = zero_copy_full_ok || zero_copy_win_ok;
            const uint32_t compact_row_b = zero_copy_shape_ok ? win_k_bytes : row_bytes_k;
            const bool compact_in_xt = (xt_bytes_k + mb * compact_row_b <= AT_MODEL_X_TILED_BYTES);
            const bool compact_in_wt =
                (!compact_in_xt) && (w_tail_cap > 0u) && (nt * compact_row_b <= w_tail_cap) &&
                (xt_bytes_k <= AT_MODEL_X_TILED_BYTES);
            const bool use_compact_bcast = (compact_in_xt || compact_in_wt) && ((compact_row_b & 15u) == 0u);
            const bool zero_copy_compact = use_compact_bcast && zero_copy_shape_ok;
            const uint32_t compact_base = compact_in_wt ? w_tail_addr : (AT_MODEL_X_TILED_ADDR + xt_bytes_k);
            const uint32_t zc_read_b = zero_copy_win_ok ? win_k_bytes : in_stride;
            const bool zc_pp = zero_copy_compact && (t3_in_bytes >= 2u * zc_read_b);
            uint32_t zc_slot = 0u, zc_base = 0u, zc_exp = 0u;
            for (uint32_t ki = g_rank; ki < n_in_s; ki += g_sz) {
                const uint32_t si = is_start + ki;
                if (zero_copy_compact && !zc_pp && zc_exp > 0u) {
                    AT_WAIT(noc_write_acks() - zc_base >= zc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                    zc_exp = 0u;
                }
                const uint32_t cur_in = zc_pp ? (t3_in_addr + zc_slot * zc_read_b) : t3_in_addr;
                if (valid_k_blk > 0u) {
                    if (zero_copy_compact && zero_copy_win_ok) {
                        tier3_read_stripe_win(c, lyr.in_dram_base, in_stride, si, k_off * 2u, win_k_bytes, cur_in);
                    } else {
                        tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, cur_in);
                    }
                }
                if (zero_copy_compact) {
                    if (zc_pp && zc_exp > 0u) {
                        AT_WAIT(noc_write_acks() - zc_base >= zc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        zc_exp = 0u;
                    }
                    const uint32_t s_r0 = si * in_rps * in_w_pix;
                    const uint32_t s_r1 = s_r0 + in_rps * in_w_pix;
                    const uint32_t lo = (s_r0 > m_lo) ? s_r0 : m_lo;
                    const uint32_t hi = (s_r1 < m_lo + mb) ? s_r1 : (m_lo + mb);
                    if (hi > lo) {
                        const uint32_t src_a = cur_in + (lo - s_r0) * compact_row_b;
                        const uint32_t dst_a = compact_base + (lo - m_lo) * compact_row_b;
                        const uint32_t cp_b = (hi - lo) * compact_row_b;
                        zc_base = noc_write_acks();
                        zc_exp = noc_write_async(is_g_ldr ? c->my_coord : g_ldr_coord, dst_a, src_a, cp_b);
                    }
                    zc_slot ^= 1u;
                    continue;
                }
                for (uint32_t r_loc = 0u; r_loc < mb; ++r_loc) {
                    const uint32_t r_abs = m_lo + r_loc;
                    const uint32_t h_r = r_abs / in_w_pix;
                    if (h_r / in_rps != si) continue;
                    const uint32_t w_r = r_abs - h_r * in_w_pix;
                    const uint32_t lri = h_r - si * in_rps;
                    const uint32_t raw_addr = t3_in_addr + (lri * in_w_pix + w_r) * lyr.k_logical * 2u;
                    const uint16_t *raw16 = (const uint16_t *)raw_addr;
                    auto *pack16 = (uint16_t *)local_stage_addr;
                    const uint32_t valid_k =
                        (lyr.k_logical > k_off)
                            ? ((lyr.k_logical - k_off < k_cnt) ? (lyr.k_logical - k_off) : k_cnt)
                            : 0u;
                    const bool direct_norm_pack =
                        (lyr.pre_norm != AT_NORM_NONE) && (k_off == 0u) && (lyr.k_logical <= k_cnt);
                    if (direct_norm_pack) {
                        if (use_compact_bcast && is_g_ldr && lyr.k_logical == k_cnt && lyr.bias_in_k == 0u) {
                            auto *dst_direct = (uint16_t *)(compact_base + r_loc * compact_row_b);
                            at_norm_bf16_row_4cpu(raw16, dst_direct, lyr.k_logical, lyr.pre_norm, lyr.norm_eps,
                                                  norm_gamma, norm_beta);
                            continue;
                        }
                        at_norm_bf16_row_4cpu(raw16, pack16, lyr.k_logical, lyr.pre_norm, lyr.norm_eps,
                                              norm_gamma, norm_beta);
                    } else {
                        const uint16_t *src16 = raw16;
                        if (lyr.pre_norm != AT_NORM_NONE) {
                            auto *norm16 = (uint16_t *)(local_stage_addr + norm_off);
                            at_norm_bf16_row_4cpu(raw16, norm16, lyr.k_logical, lyr.pre_norm, lyr.norm_eps,
                                                  norm_gamma, norm_beta);
                            src16 = norm16;
                        }
                        if (((uintptr_t(src16 + k_off) | uintptr_t(pack16)) & 3u) == 0u) {
                            const uint32_t n32 = valid_k >> 1;
                            const auto *s32 = reinterpret_cast<const uint32_t *>(src16 + k_off);
                            auto *d32 = reinterpret_cast<uint32_t *>(pack16);
                            for (uint32_t w = 0u; w < n32; ++w) d32[w] = s32[w];
                            for (uint32_t j = n32 << 1; j < valid_k; ++j) pack16[j] = src16[k_off + j];
                        } else {
                            for (uint32_t j = 0u; j < valid_k; ++j) pack16[j] = src16[k_off + j];
                        }
                    }
                    for (uint32_t j = valid_k; j < k_cnt; ++j) pack16[j] = 0u;
                    if (lyr.bias_in_k != 0u && lyr.k_logical >= k_off && lyr.k_logical < k_off + k_cnt) {
                        pack16[lyr.k_logical - k_off] = 0x3F80u;
                    }
                    if (use_compact_bcast) {
                        const uint32_t dst_row = compact_base + r_loc * compact_row_b;
                        if (is_g_ldr) {
                            noc_write_sync(c->my_coord, dst_row, local_stage_addr, compact_row_b);
                        } else {
                            FENCE_L1();
                            noc_write_sync(g_ldr_coord, dst_row, local_stage_addr, compact_row_b);
                        }
                    } else if (is_g_ldr) {
                        const auto *s32 = (const uint32_t *)local_stage_addr;
                        auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                        for (uint32_t kt = 0u; kt < kc; ++kt) {
                            uint32_t *df = xt32 + (kt * nt + r_loc) * 8u;
                            const uint32_t *sf = s32 + kt * 8u;
                            for (uint32_t w = 0u; w < 8u; ++w) df[w] = sf[w];
                        }
                    } else {
                        FENCE_L1();
                        const uint32_t base_acks = noc_write_acks();
                        uint32_t exp_acks = 0u;
                        for (uint32_t kt = 0u; kt < kc; ++kt) {
                            exp_acks += noc_write_async(g_ldr_coord,
                                                        AT_MODEL_X_TILED_ADDR + (kt * nt + r_loc) * 32u,
                                                        local_stage_addr + kt * 32u, 32u);
                        }
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                    }
                }
            }
            if (wp != nullptr) wp->fire();
            if (zc_exp > 0u) {
                AT_WAIT(noc_write_acks() - zc_base >= zc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
            }
            if (use_compact_bcast) {
                if (g_sz > 1u) {
                    if (is_g_ldr) FENCE_L1();
                    g_sync();
                    if (is_g_ldr) {
                        FENCE_L1();
                        g_mcast(compact_base, mb * compact_row_b);
                    }
                    g_sync();
                } else {
                    FENCE_L1();
                }
                // Hardware Tensix UNP0 tileize -> MOVA2D -> PACR (10x faster than 4-CPU scalar transpose!).
                const uint32_t c_in_eff = zero_copy_compact ? valid_k_blk : k_cnt;
                const uint32_t kv_tiles = zero_copy_compact ? (valid_k_blk >> 4) : kc;
                const bool compact_pad_ok = compact_in_wt
                                                ? (nt * compact_row_b <= w_tail_cap)
                                                : (xt_bytes_k + nt * compact_row_b <= AT_MODEL_X_TILED_BYTES);
                const bool use_hw_tilize =
                    ((c_in_eff & 31u) == 0u) && (kv_tiles >= 2u) && (mb >= 8u) && (nt <= 64u) &&
                    (compact_row_b <= 65520u) && ((compact_row_b & 15u) == 0u) && compact_pad_ok;
                if (use_hw_tilize) {
                    if (mb < nt) {
                        auto *pad32 = (uint32_t *)(compact_base + mb * compact_row_b);
                        const uint32_t pad_w = ((nt - mb) * compact_row_b) >> 2;
                        for (uint32_t w = 0u; w < pad_w; ++w) pad32[w] = 0u;
                        FENCE_L1();
                    }
                    run_tilize_local(compact_base, AT_MODEL_X_TILED_ADDR, compact_row_b, kv_tiles, nt);
                    if (kv_tiles < kc) {
                        auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                        const uint32_t z_start = kv_tiles * nt * 8u;
                        const uint32_t z_end = kc * nt * 8u;
                        for (uint32_t w = z_start; w < z_end; ++w) xt32[w] = 0u;
                    }
                } else {
                    AtT3PackDesc pd{};
                    pd.x_addr = AT_MODEL_X_TILED_ADDR;
                    pd.w_in = mb;
                    pd.c_in = c_in_eff;
                    pd.k_padded = k_cnt;
                    pd.k_valid_tiles = kv_tiles;
                    pd.wo0 = 0u;
                    pd.mb = mb;
                    pd.nt = nt;
                    pd.kh_count = 1u;
                    pd.kr_base = 0u;
                    pd.kw = 1u;
                    pd.sw = 1u;
                    pd.pw = 0u;
                    pd.dw = 1u;
                    pd.flags = 1u | 2u;
                    pd.row_ptrs[0] = compact_base;
                    at_t3_run_pack_xt(pd, mb >= 4u);
                }
                if (zero_copy_compact && lyr.bias_in_k != 0u && lyr.k_logical >= k_off && lyr.k_logical < k_off + k_cnt) {
                    stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, mb, nt, lyr.k_logical - k_off, k_cnt, 1u);
                }
                FENCE_L1();
            } else {
                if (is_g_ldr && mb < nt) {
                    auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                    for (uint32_t kt = 0u; kt < kc; ++kt) {
                        for (uint32_t r = mb; r < nt; ++r) {
                            uint32_t *df = xt32 + (kt * nt + r) * 8u;
                            for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                        }
                    }
                }
                if (g_sz > 1u) {
                    if (is_g_ldr) FENCE_L1();
                    g_sync();
                    if (is_g_ldr) {
                        FENCE_L1();
                        g_mcast(AT_MODEL_X_TILED_ADDR, kc * nt * 32u);
                    }
                    g_sync();
                } else {
                    FENCE_L1();
                }
            }
        } else {
            if constexpr (AT_MODEL_L1_OP_MASK != 0u) {
            const float *in_f32 = (const float *)lyr.input_l1_addr;
            auto *row16 = (uint16_t *)local_stage_addr;
            auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
            for (uint32_t r_loc = 0u; r_loc < mb; ++r_loc) {
                const float *sr = in_f32 + (m_lo + r_loc) * lyr.k_logical;
                if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                    at_layernorm_pack_bf16(sr, row16, lyr.k_logical, lyr.norm_eps);
                } else if (lyr.pre_norm == AT_NORM_RMSNORM) {
                    at_rmsnorm_pack_bf16(sr, row16, lyr.k_logical, lyr.norm_eps);
                } else {
                    for (uint32_t k = 0u; k < lyr.k_logical; ++k) row16[k] = at_pack_bf16(sr[k]);
                }
                for (uint32_t kt = 0u; kt < kc; ++kt) {
                    auto *df16 = (uint16_t *)(AT_MODEL_X_TILED_ADDR + (kt * nt + r_loc) * 32u);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t kg = k_off + kt * 16u + i;
                        df16[i] = (kg < lyr.k_logical) ? row16[kg] : 0u;
                    }
                }
                if (lyr.bias_in_k != 0u && lyr.k_logical >= k_off && lyr.k_logical < k_off + k_cnt) {
                    const uint32_t kl = lyr.k_logical - k_off;
                    ((uint16_t *)AT_MODEL_X_TILED_ADDR)[((kl >> 4) * nt + r_loc) * 16u + (kl & 15u)] = 0x3F80u;
                }
            }
            for (uint32_t kt = 0u; kt < kc; ++kt) {
                for (uint32_t r = mb; r < nt; ++r) {
                    uint32_t *df = xt32 + (kt * nt + r) * 8u;
                    for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                }
            }
            FENCE_L1();
            }
        }
    };

    const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
    uint32_t cached_res_s = 0xFFFFFFFFu;

    const uint32_t raw_h_step = out_dram ? (g_sz * os_per_tile * min_rps) : 1u;
    const uint32_t batch_h_step =
        (out_dram && out_cnt > 1u && lcm_rps > 0u && raw_h_step >= lcm_rps)
            ? ((raw_h_step / lcm_rps) * lcm_rps)
            : raw_h_step;

    const auto scatter_from = [&](uint32_t batch_h0, uint32_t m_lo, uint32_t mb, uint32_t nt,
                                  uint32_t wc_s0, uint32_t loc, uint32_t cnt,
                                  uint32_t res_g_addr, uint32_t res_u_addr, bool force_bf16 = false) __attribute__((optimize("Os"))) {
        const bool src_bf16 = use_hw_bf16 || force_bf16;
        uint32_t sub_off = 0u;
        while (sub_off < cnt) {
            const uint32_t g_s = my_s0 + wc_s0 + loc + sub_off;
            uint32_t br = 0u;
            uint32_t base_s = 0u;
            uint32_t end_s = n_strips;
            if (out_cnt > 1u) {
                while (br + 1u < out_cnt && g_s >= lyr.out_strip_end[br]) {
                    base_s = lyr.out_strip_end[br];
                    ++br;
                }
                end_s = lyr.out_strip_end[br];
            }
            if (g_s >= end_s) break;
            const uint32_t sub_cnt =
                (cnt - sub_off < end_s - g_s) ? (cnt - sub_off) : (end_s - g_s);
            const uint32_t b_n_log = b_out_n[br];
            const uint32_t col0 = (g_s - base_s) * 16u;
            const uint32_t g_col0 = g_s * 16u;
            if (col0 < b_n_log) {
                const uint32_t col_cnt =
                    (col0 + sub_cnt * 16u <= b_n_log) ? (sub_cnt * 16u) : (b_n_log - col0);
                const auto *so16 = (const uint16_t *)res_g_addr + sub_off * nt * 16u;
                const auto *so32 = (const float *)res_g_addr + sub_off * nt * 16u;
                const auto *su32 = res_u_addr ? ((const float *)res_u_addr + sub_off * nt * 16u) : nullptr;
                const uint32_t b_rps = b_out_rps[br];
                const uint32_t b_os0 = batch_h0 / b_rps;
                const uint32_t row_stg_stride = at_align64(col_cnt * 2u + 16u);
                const bool batch_async = out_dram && (mb * row_stg_stride <= 49152u);
                const uint32_t base_acks = batch_async ? noc_write_acks() : 0u;
                uint32_t exp_acks = 0u;
                const uint32_t r_off_tile = (mb > 0u) ? (g_rank % mb) : 0u;
                // 4-CPU parallel BF16 strip-to-row transpose pack into local_stage_addr, then burst NoC writes!
                if (out_dram && src_bf16 && batch_async && mb >= 8u && sub_cnt >= 2u &&
                    (((b_n_log * 2u) & 15u) == 0u) && (((col0 * 2u) & 15u) == 0u)) {
                    AtT3FaDesc pd{};
                    pd.src_addr = uint32_t(uintptr_t(so16));
                    pd.dst_addr = local_stage_addr;
                    pd.mode = 13u;
                    pd.p0 = mb;
                    pd.p1 = nt;
                    pd.p2 = sub_cnt;
                    pd.p3 = col_cnt;
                    pd.p4 = row_stg_stride;
                    pd.p5 = 0u;
                    pd.p6 = 1u;
                    at_t3_run_fa_work(pd);
                    FENCE_L1();
                    for (uint32_t r_i = 0u; r_i < mb; ++r_i) {
                        const uint32_t r_loc = (r_i + r_off_tile < mb) ? (r_i + r_off_tile) : (r_i + r_off_tile - mb);
                        const uint32_t r_abs = m_lo + r_loc;
                        const uint32_t h_abs = r_abs / out_w_pix;
                        const uint32_t w_abs = r_abs - h_abs * out_w_pix;
                        const uint32_t os_abs = h_abs / b_rps;
                        const uint32_t rel_os = os_abs - b_os0;
                        const uint32_t owner_rank = (os_per_tile > 1u) ? (rel_os % g_sz) : rel_os;
                        const uint32_t slot_i = (os_per_tile > 1u) ? (rel_os / g_sz) : 0u;
                        const uint32_t owner_tile = g_base_tile + owner_rank;
                        const uint32_t lr = h_abs - os_abs * b_rps;
                        const uint32_t dst_a =
                            b_t3_out[br] + slot_i * b_out_stride[br] + ((lr * out_w_pix + w_abs) * b_n_log + col0) * 2u;
                        const uint32_t stg_a = local_stage_addr + r_loc * row_stg_stride;
                        if (tile == owner_tile) {
                            exp_acks += noc_write_async(c->my_coord, dst_a, stg_a, col_cnt * 2u);
                        } else {
                            const uint32_t owner_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * owner_tile);
                            exp_acks += noc_write_async(owner_coord, dst_a, stg_a, col_cnt * 2u);
                        }
                    }
                    if (exp_acks > 0u) {
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                    }
                    sub_off += sub_cnt;
                    continue;
                }
                for (uint32_t r_i = 0u; r_i < mb; ++r_i) {
                    const uint32_t r_loc = (r_i + r_off_tile < mb) ? (r_i + r_off_tile) : (r_i + r_off_tile - mb);
                    const uint32_t r_abs = m_lo + r_loc;
                    if (out_dram) {
                        const uint32_t h_abs = r_abs / out_w_pix;
                        const uint32_t w_abs = r_abs - h_abs * out_w_pix;
                        const uint32_t os_abs = h_abs / b_rps;
                        const uint32_t rel_os = os_abs - b_os0;
                        const uint32_t owner_rank = (os_per_tile > 1u) ? (rel_os % g_sz) : rel_os;
                        const uint32_t slot_i = (os_per_tile > 1u) ? (rel_os / g_sz) : 0u;
                        const uint32_t owner_tile = g_base_tile + owner_rank;
                        const uint32_t lr = h_abs - os_abs * b_rps;
                        const uint32_t dst_a =
                            b_t3_out[br] + slot_i * b_out_stride[br] + ((lr * out_w_pix + w_abs) * b_n_log + col0) * 2u;
                        const uint32_t stg_base =
                            batch_async ? (local_stage_addr + r_loc * row_stg_stride) : local_stage_addr;
                        const uint32_t stg_a = (tile == owner_tile) ? dst_a : (stg_base + (dst_a & 15u));
                        auto *dst16 = (uint16_t *)stg_a;
                        if (src_bf16) {
                            for (uint32_t s = 0u; s < sub_cnt; ++s) {
                                const uint32_t c_base = s * 16u;
                                const uint32_t cv = (c_base + 16u <= col_cnt) ? 16u : (col_cnt - c_base);
                                const uint16_t *sr = so16 + (s * nt + r_loc) * 16u;
                                if (cv == 16u && ((uintptr_t(dst16 + c_base) & 3u) == 0u)) {
                                    const auto *sr32 = reinterpret_cast<const uint32_t *>(sr);
                                    auto *d32 = reinterpret_cast<uint32_t *>(dst16 + c_base);
                                    d32[0] = sr32[0]; d32[1] = sr32[1]; d32[2] = sr32[2]; d32[3] = sr32[3];
                                    d32[4] = sr32[4]; d32[5] = sr32[5]; d32[6] = sr32[6]; d32[7] = sr32[7];
                                } else {
                                    for (uint32_t i = 0u; i < cv; ++i) dst16[c_base + i] = sr[i];
                                }
                            }
                        } else {
                            for (uint32_t s = 0u; s < sub_cnt; ++s) {
                                const uint32_t c_base = s * 16u;
                                const uint32_t cv = (c_base + 16u <= col_cnt) ? 16u : (col_cnt - c_base);
                                const float *sr = so32 + (s * nt + r_loc) * 16u;
                                const float *sru = su32 ? (su32 + (s * nt + r_loc) * 16u) : nullptr;
                                if (cv == 16u && (!split_k || !is_gu) && !bias_ptr &&
                                    (hw_sfpu_act || lyr.post_res_act != 0u || lyr.activation == AT_ACT_NONE) &&
                                    ((uintptr_t(dst16 + c_base) & 3u) == 0u)) {
                                    auto *d32 = reinterpret_cast<uint32_t *>(dst16 + c_base);
                                    for (uint32_t i = 0u; i < 16u; i += 2u) {
                                        d32[i >> 1] = uint32_t(at_bh_pack_bf16(sr[i])) |
                                                      (uint32_t(at_bh_pack_bf16(sr[i + 1u])) << 16);
                                    }
                                } else {
                                    for (uint32_t i = 0u; i < cv; ++i) {
                                        float v = sr[i];
                                        if (split_k && is_gu && sru) {
                                            const uint32_t gm = (lyr.activation == AT_ACT_SWIGLU_GU) ? 1u : 2u;
                                            v = at_t3_eval_gated(v, sru[i], gm);
                                        } else {
                                            if (bias_ptr) v = q4_add(v, bias_ptr[g_col0 + c_base + i]);
                                            if (!hw_sfpu_act && lyr.post_res_act == 0u) {
                                                v = at_t3_apply_act(v, lyr.activation);
                                            }
                                        }
                                        dst16[c_base + i] = at_bh_pack_bf16(v);
                                    }
                                }
                            }
                        }
                        if (tile != owner_tile && !batch_async) {
                            FENCE_L1();
                            const uint32_t owner_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * owner_tile);
                            noc_write_sync(owner_coord, dst_a, stg_a, col_cnt * 2u);
                        }
                    } else {
                        const uint32_t dst_l1_base = (out_cnt > 1u) ? lyr.out_l1_addrs[br] : lyr.output_l1_addr;
                        const uint32_t dst_a = dst_l1_base + (r_abs * b_n_log + col0) * 4u;
                        const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                        auto *dst32 = (float *)stg_a;
                        const uint16_t *res16 = nullptr;
                        const float *res32 = nullptr;
                        if (br == 0u && res_dram) {
                            const uint32_t h_r = r_abs / out_w_pix;
                            const uint32_t w_r = r_abs - h_r * out_w_pix;
                            const uint32_t rs = h_r / res_rps;
                            if (rs != cached_res_s) {
                                tier3_read_stripe(c, lyr.res_dram_base, res_stride, rs, t3_res_addr);
                                cached_res_s = rs;
                            }
                            const uint32_t rlr = h_r - rs * res_rps;
                            res16 = (const uint16_t *)(t3_res_addr +
                                                       ((rlr * out_w_pix + w_r) * b_n_log + col0) * 2u);
                        } else if (br == 0u && lyr.residual_l1_addr != 0u) {
                            res32 = (const float *)lyr.residual_l1_addr + r_abs * b_n_log + col0;
                        }
                        for (uint32_t s = 0u; s < sub_cnt; ++s) {
                            const uint32_t c_base = s * 16u;
                            const uint32_t cv = (c_base + 16u <= col_cnt) ? 16u : (col_cnt - c_base);
                            const float *sr = so32 + (s * nt + r_loc) * 16u;
                            const float *sru = su32 ? (su32 + (s * nt + r_loc) * 16u) : nullptr;
                            for (uint32_t i = 0u; i < cv; ++i) {
                                float v = sr[i];
                                if (split_k && is_gu && sru) {
                                    const uint32_t gm = (lyr.activation == AT_ACT_SWIGLU_GU) ? 1u : 2u;
                                    v = at_t3_eval_gated(v, sru[i], gm);
                                } else {
                                    if (bias_ptr) v = q4_add(v, bias_ptr[g_col0 + c_base + i]);
                                    if (!hw_sfpu_act && lyr.post_res_act == 0u) {
                                        v = at_t3_apply_act(v, lyr.activation);
                                    }
                                }
                                if (res16) v = q4_add(v, at_bf16_to_f32(res16[c_base + i]));
                                else if (res32) v = q4_add(v, res32[c_base + i]);
                                if (lyr.post_res_act != 0u) v = at_t3_apply_act(v, lyr.activation);
                                dst32[c_base + i] = v;
                            }
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, dst_a, stg_a, col_cnt * 4u);
                        }
                    }
                }
                if (batch_async) {
                    FENCE_L1();
                    for (uint32_t r_i = 0u; r_i < mb; ++r_i) {
                        const uint32_t r_loc = (r_i + r_off_tile < mb) ? (r_i + r_off_tile) : (r_i + r_off_tile - mb);
                        const uint32_t r_abs = m_lo + r_loc;
                        const uint32_t h_abs = r_abs / out_w_pix;
                        const uint32_t w_abs = r_abs - h_abs * out_w_pix;
                        const uint32_t os_abs = h_abs / b_rps;
                        const uint32_t rel_os = os_abs - b_os0;
                        const uint32_t owner_rank = (os_per_tile > 1u) ? (rel_os % g_sz) : rel_os;
                        const uint32_t owner_tile = g_base_tile + owner_rank;
                        if (tile != owner_tile) {
                            const uint32_t slot_i = (os_per_tile > 1u) ? (rel_os / g_sz) : 0u;
                            const uint32_t lr = h_abs - os_abs * b_rps;
                            const uint32_t dst_a =
                                b_t3_out[br] + slot_i * b_out_stride[br] + ((lr * out_w_pix + w_abs) * b_n_log + col0) * 2u;
                            const uint32_t stg_a = local_stage_addr + r_loc * row_stg_stride + (dst_a & 15u);
                            const uint32_t owner_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * owner_tile);
                            exp_acks += noc_write_async(owner_coord, dst_a, stg_a, col_cnt * 2u);
                        }
                    }
                    if (exp_acks > 0u) {
                        AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                    }
                }
                if (!out_dram && tile == 0u) FENCE_L1();
            }
            sub_off += sub_cnt;
        }
    };

    const auto writeback_batch = [&](uint32_t batch_h0, uint32_t batch_h1, bool is_last_wc) __attribute__((optimize("Os"))) {
        if (!out_dram) return;
        if (g_sz > 1u) g_sync();
        const uint32_t wb_base = noc_write_acks();
        uint32_t wb_exp = 0u;
        for (uint32_t b = 0u; b < out_cnt; ++b) {
            const uint32_t b_rps = b_out_rps[b];
            const uint32_t b_os0 = batch_h0 / b_rps;
            const uint32_t b_os1 = (batch_h1 - 1u) / b_rps + 1u;
            const uint32_t b_os_cnt = b_os1 - b_os0;
            for (uint32_t slot_i = 0u, rel = g_rank; rel < b_os_cnt; ++slot_i, rel += g_sz) {
                const uint32_t os_abs = b_os0 + rel;
                const uint32_t ho_start = os_abs * b_rps;
                const uint32_t ho_end = (ho_start + b_rps < out_h) ? (ho_start + b_rps) : out_h;
                const uint32_t row_elems = out_w_pix * b_out_n[b];
                const uint32_t buf_a = b_t3_out[b] + slot_i * b_out_stride[b];
                if (b == 0u && is_last_wc && has_res) {
                    for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
                        auto *o16 = (uint16_t *)(buf_a + (ho - ho_start) * row_elems * 2u);
                        const uint16_t *r16 = nullptr;
                        const float *r32 = nullptr;
                        if (res_dram) {
                            const uint32_t res_tok_ps =
                                (out_w_pix == 1u && res_rps == 1u && res_stride >= 2u * row_elems * 2u)
                                    ? (res_stride / (row_elems * 2u))
                                    : res_rps;
                            const uint32_t rs = ho / res_tok_ps;
                            if (rs != cached_res_s) {
                                tier3_read_stripe(c, lyr.res_dram_base, res_stride, rs, t3_res_addr);
                                cached_res_s = rs;
                            }
                            const uint32_t rlr = ho - rs * res_tok_ps;
                            r16 = (const uint16_t *)(t3_res_addr + rlr * row_elems * 2u);
                        } else {
                            r32 = (const float *)lyr.residual_l1_addr + ho * row_elems;
                        }
                        if (res_dram) {
                            t3_add_res_bf16_row(o16, r16, row_elems, lyr.post_res_act, lyr.activation);
                        } else {
                            for (uint32_t i = 0u; i < row_elems; ++i) {
                                float v = q4_add(at_bf16_to_f32(o16[i]), r32[i]);
                                if (lyr.post_res_act != 0u) v = at_t3_apply_act(v, lyr.activation);
                                o16[i] = at_bh_pack_bf16(v);
                            }
                        }
                    }
                }
                tier3_zero_tail(buf_a, (ho_end - ho_start) * row_elems * 2u, b_out_stride[b]);
                wb_exp += tier3_write_stripe_async(c, b_out_base[b], b_out_stride[b], os_abs, buf_a);
            }
        }
        if (wb_exp > 0u) {
            AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
        if (g_sz > 1u) g_sync();
    };

    // Wide-K K-block weight streaming fast path: reads 1x weights per row-group across all M-chunks
    // when split_k && w_in_dram && n_w_chunks > 1 (e.g. K=16384 down_proj in 5x24 BLOCK_2D!).
    const uint32_t swk_h_cap = (out_w_pix > 0u) ? (m_chunk_cap / out_w_pix) : m_chunk_cap;
    const uint32_t swk_h_step =
        (swk_h_cap > 0u && swk_h_cap < batch_h_step && (lcm_rps == 1u || (swk_h_cap % lcm_rps) == 0u))
            ? swk_h_cap
            : batch_h_step;
    uint32_t acc_rows_tot = 0u;
    if (out_dram && grp_h1 > grp_h0 && swk_h_step > 0u && swk_h_step * out_w_pix <= m_chunk_cap && swk_h_step <= batch_h_step) {
        for (uint32_t bh0 = grp_h0; bh0 < grp_h1; bh0 += swk_h_step) {
            const uint32_t bh1 = (bh0 + swk_h_step < grp_h1) ? (bh0 + swk_h_step) : grp_h1;
            const uint32_t m0 = bh0 * out_w_pix;
            const uint32_t m1 = (bh1 * out_w_pix < lyr.m_logical) ? (bh1 * out_w_pix) : lyr.m_logical;
            acc_rows_tot += ((m1 - m0) + 7u) & ~7u;
        }
    }
    const uint32_t w_kblk_b = at_align64(k_blk_cap * w_face_bytes);
    const uint32_t k_tail = (k_blk_cap > 0u) ? (k_tiles % k_blk_cap) : 0u;
    const bool k_tail_ok = (k_tail == 0u) || (k_tail * w_face_bytes >= 2048u);
    const uint32_t acc_full_bytes = max_tile_strips * acc_rows_tot * 64u;
    const uint32_t sw_cap = (w_buf_cap > acc_full_bytes && w_kblk_b > 0u)
                                ? ((w_buf_cap - acc_full_bytes) / w_kblk_b)
                                : 0u;
    const bool stream_w_k =
        split_k && w_in_dram && (!is_gu) && out_dram && (n_w_chunks > 1u) &&
        (max_tile_strips > 0u) && (acc_rows_tot > 0u) && k_tail_ok && (sw_cap >= 2u);

    if (stream_w_k) {
        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
            const uint32_t sw_eff = (sw_cap < max_tile_strips) ? sw_cap : max_tile_strips;
            const uint32_t acc_full_addr = w_buf_addr + sw_eff * w_kblk_b;
            const AtDramShard ds = at_dram_shard(lyr, tile);
            const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
            bool need_pre_sync = false;
            for (uint32_t sw_loc = 0u; sw_loc < max_tile_strips; sw_loc += sw_eff) {
                const uint32_t sw_cnt = (my_strips > sw_loc)
                                            ? ((my_strips - sw_loc < sw_eff) ? (my_strips - sw_loc) : sw_eff)
                                            : 0u;
                for (uint32_t kb = 0u; kb < k_tiles; kb += k_blk_cap) {
                    const uint32_t kc = (k_tiles - kb < k_blk_cap) ? (k_tiles - kb) : k_blk_cap;
                    const uint32_t kc_bytes = at_align64(kc * w_face_bytes);
                    AtWPrefetch wp{};
                    if (sw_cnt > 0u) {
                        wp.cmd = AT_NCRISC_CMD_DRAM_READ_STRIDED;
                        wp.a0 = (c->dram_noc0[d_ch] & 0xFFFFu) | (sw_cnt << 16);
                        wp.a1 = ds.dram_offset + sw_loc * slot_stride + kb * w_face_bytes;
                        wp.a2 = w_buf_addr;
                        wp.a3 = kc_bytes;
                        wp.a4 = slot_stride;
                    }
                    uint32_t acc_row_off = 0u;
                    for (uint32_t bh0 = grp_h0; bh0 < grp_h1; bh0 += swk_h_step) {
                        const uint32_t bh1 = (bh0 + swk_h_step < grp_h1) ? (bh0 + swk_h_step) : grp_h1;
                        const uint32_t m_lo = bh0 * out_w_pix;
                        const uint32_t m_hi = (bh1 * out_w_pix < lyr.m_logical) ? (bh1 * out_w_pix) : lyr.m_logical;
                        const uint32_t mb = m_hi - m_lo;
                        const uint32_t nt = (mb + 7u) & ~7u;
                        pack_and_bcast_x(m_lo, mb, nt, kb, kc, need_pre_sync, (bh0 == grp_h0) ? &wp : nullptr);
                        need_pre_sync = true;
                        const uint32_t chunk_acc_base = acc_full_addr + acc_row_off * my_strips * 64u;
                        if (sw_cnt > 0u) {
                            wp.wait();
                            AuturboStripDesc sd{};
                            sd.x_addr = AT_MODEL_X_TILED_ADDR;
                            sd.w_base = w_buf_addr;
                            sd.out_addr = chunk_acc_base + sw_loc * nt * 64u;
                            sd.w_strip_bytes = kc_bytes;
                            sd.n_strips = sw_cnt;
                            sd.k_tiles = kc;
                            sd.nt = nt;
                            sd.phases = lyr.fidelity;
                            sd.w_format = lyr.weight_format;
                            sd.sfpu_act = AT_ACT_NONE;
                            sd.out_format = (kb == 0u) ? AT_FMT_FP32 : (AT_FMT_FP32 | AT_FMT_L1_ACC_FLAG);
                            run_strip_local(sd);
                        }
                        acc_row_off += nt;
                    }
                }
            }
            uint32_t acc_row_off = 0u;
            const bool swk_hw_bf16 =
                (!bias_ptr) && (lyr.activation == AT_ACT_NONE || lyr.post_res_act != 0u);
            if (swk_hw_bf16 && my_strips > 0u) {
                auto *ones = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                for (uint32_t w = 0u; w < 64u * 16u; ++w) ones[w] = 0x3F800000u;
                FENCE_L1();
            }
            for (uint32_t bh0 = grp_h0; bh0 < grp_h1; bh0 += swk_h_step) {
                const uint32_t bh1 = (bh0 + swk_h_step < grp_h1) ? (bh0 + swk_h_step) : grp_h1;
                const uint32_t m_lo = bh0 * out_w_pix;
                const uint32_t m_hi = (bh1 * out_w_pix < lyr.m_logical) ? (bh1 * out_w_pix) : lyr.m_logical;
                const uint32_t mb = m_hi - m_lo;
                const uint32_t nt = (mb + 7u) & ~7u;
                if (my_strips > 0u) {
                    const uint32_t src_acc = acc_full_addr + acc_row_off * my_strips * 64u;
                    if (swk_hw_bf16 && my_strips * nt * 32u <= AT_MODEL_STRIP_OUT_BYTES && nt <= 64u) {
                        run_axpby_local(src_acc, 0u, AT_MODEL_X_TILED_ADDR, AT_MODEL_STRIP_OUT_ADDR,
                                        my_strips, nt, true);
                        scatter_from(bh0, m_lo, mb, nt, 0u, 0u, my_strips, AT_MODEL_STRIP_OUT_ADDR, 0u, true);
                    } else {
                        scatter_from(bh0, m_lo, mb, nt, 0u, 0u, my_strips, src_acc, 0u, false);
                    }
                }
                writeback_batch(bh0, bh1, true);
                acc_row_off += nt;
            }
        }
        if (grp_2d && active > 1u) at_sync_active();
        return out_dram;
    }

    for (uint32_t wc = 0u; wc < n_w_chunks; ++wc) {
        const uint32_t wc_s0 = wc * max_w_strips;
        const uint32_t wc_cnt = (my_strips > wc_s0)
                                    ? ((my_strips - wc_s0 < max_w_strips) ? (my_strips - wc_s0) : max_w_strips)
                                    : 0u;
        const uint32_t wc_max_strips =
            (max_tile_strips > wc_s0)
                ? ((max_tile_strips - wc_s0 < max_w_strips) ? (max_tile_strips - wc_s0) : max_w_strips)
                : 0u;
        uint32_t w_cur_base = sh.pin_l1_addr + wc_s0 * slot_stride;
        AtWPrefetch wp_wc{};
        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
            if (w_in_dram && wc_cnt > 0u) {
                const AtDramShard ds = at_dram_shard(lyr, tile);
                const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
                const uint32_t raw_b = wc_cnt * slot_stride;
                const uint32_t read_b = at_align64((raw_b >= 2048u) ? raw_b : 2048u);
                wp_wc.cmd = AT_NCRISC_CMD_DRAM_READ;
                wp_wc.a0 = c->dram_noc0[d_ch];
                wp_wc.a1 = ds.dram_offset + wc_s0 * slot_stride;
                wp_wc.a2 = w_buf_addr;
                wp_wc.a3 = read_b;
                w_cur_base = w_buf_addr;
            }
        }

        for (uint32_t batch_h0 = grp_h0; batch_h0 < grp_h1; batch_h0 += batch_h_step) {
            const uint32_t batch_h1 =
                out_dram ? ((batch_h0 + batch_h_step < grp_h1) ? (batch_h0 + batch_h_step) : grp_h1) : 1u;
            if (out_dram && wc > 0u) {
                for (uint32_t b = 0u; b < out_cnt; ++b) {
                    const uint32_t b_os0 = batch_h0 / b_out_rps[b];
                    const uint32_t b_os1 = (batch_h1 - 1u) / b_out_rps[b] + 1u;
                    const uint32_t b_os_cnt = b_os1 - b_os0;
                    for (uint32_t slot_i = 0u, rel = g_rank; rel < b_os_cnt; ++slot_i, rel += g_sz) {
                        tier3_read_stripe(c, b_out_base[b], b_out_stride[b], b_os0 + rel,
                                          b_t3_out[b] + slot_i * b_out_stride[b]);
                    }
                }
            }
            if (out_dram && !in_dram && wc > 0u && g_sz > 1u) {
                g_sync();
            }
            const uint32_t batch_m0 = out_dram ? (batch_h0 * out_w_pix) : 0u;
            const uint32_t batch_m1 =
                out_dram ? ((batch_h1 * out_w_pix < lyr.m_logical) ? (batch_h1 * out_w_pix) : lyr.m_logical)
                         : lyr.m_logical;

            for (uint32_t m_lo = batch_m0; m_lo < batch_m1; m_lo += m_chunk_cap) {
                const uint32_t mb = (batch_m1 - m_lo < m_chunk_cap) ? (batch_m1 - m_lo) : m_chunk_cap;
                const uint32_t nt = (mb + 7u) & ~7u;
                const uint32_t so_strip_b = nt * (use_hw_bf16 ? 32u : 64u) * so_mult;
                uint32_t max_so_strips = (so_strip_b > 0u) ? (AT_MODEL_STRIP_OUT_BYTES / so_strip_b) : 1u;
                if (max_so_strips == 0u) max_so_strips = 1u;

                if (!split_k) {
                    pack_and_bcast_x(m_lo, mb, nt, 0u, k_tiles, m_lo > batch_m0, &wp_wc);
                    wp_wc.wait();
                    for (uint32_t loc = 0u; loc < wc_cnt; loc += max_so_strips) {
                        const uint32_t cnt = (wc_cnt - loc < max_so_strips) ? (wc_cnt - loc) : max_so_strips;
                        AuturboStripDesc sd{};
                        sd.x_addr = AT_MODEL_X_TILED_ADDR;
                        sd.w_base = w_cur_base + loc * slot_stride;
                        sd.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                        sd.w_strip_bytes = lyr.strip_bytes;
                        sd.n_strips = cnt;
                        sd.k_tiles = k_tiles;
                        sd.nt = nt;
                        sd.phases = lyr.fidelity;
                        sd.w_format = lyr.weight_format;
                        sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                        sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
                        run_strip_local(sd);
                        scatter_from(batch_h0, m_lo, mb, nt, wc_s0, loc, cnt, AT_MODEL_STRIP_OUT_ADDR, 0u);
                    }
                } else {
                    const uint32_t part_bytes = max_so_strips * nt * 64u;
                    const uint32_t acc_g_addr = AT_MODEL_STRIP_OUT_ADDR;
                    const uint32_t acc_u_addr = acc_g_addr + part_bytes;
                    const uint32_t sc_passes =
                        (wc_max_strips > 0u) ? ((wc_max_strips + max_so_strips - 1u) / max_so_strips) : 1u;
                    for (uint32_t scp = 0u; scp < sc_passes; ++scp) {
                        const uint32_t loc = scp * max_so_strips;
                        const uint32_t cnt = (wc_cnt > loc)
                                                 ? ((wc_cnt - loc < max_so_strips) ? (wc_cnt - loc) : max_so_strips)
                                                 : 0u;
                        for (uint32_t kb = 0u; kb < k_tiles; kb += k_blk_cap) {
                            const uint32_t kc = (k_tiles - kb < k_blk_cap) ? (k_tiles - kb) : k_blk_cap;
                            pack_and_bcast_x(m_lo, mb, nt, kb, kc, kb > 0u || m_lo > batch_m0 || scp > 0u, &wp_wc);
                            wp_wc.wait();
                            if (cnt == 0u) continue;
                            AuturboStripDesc sd{};
                            sd.x_addr = AT_MODEL_X_TILED_ADDR;
                            sd.w_base = w_cur_base + loc * slot_stride + kb * w_face_bytes;
                            sd.out_addr = acc_g_addr;
                            sd.w_strip_bytes = slot_stride;
                            sd.n_strips = cnt;
                            sd.k_tiles = kc;
                            sd.nt = nt;
                            sd.phases = lyr.fidelity;
                            sd.w_format = lyr.weight_format;
                            sd.sfpu_act = AT_ACT_NONE;
                            sd.out_format = (kb == 0u) ? AT_FMT_FP32 : (AT_FMT_FP32 | AT_FMT_L1_ACC_FLAG);
                            run_strip_local(sd);
                            if (is_gu) {
                                sd.w_base = w_cur_base + loc * slot_stride + lyr.strip_bytes + kb * w_face_bytes;
                                sd.out_addr = acc_u_addr;
                                run_strip_local(sd);
                            }
                        }
                        if (cnt > 0u) {
                            const bool sk_hw_bf16 =
                                out_dram && (!is_gu) && (!bias_ptr) &&
                                (lyr.activation == AT_ACT_NONE || lyr.post_res_act != 0u) && (nt <= 64u);
                            if (sk_hw_bf16) {
                                auto *ones = (uint32_t *)local_stage_addr;
                                for (uint32_t w = 0u; w < nt * 16u; ++w) ones[w] = 0x3F800000u;
                                FENCE_L1();
                                // Convert FP32 acc_g_addr -> BF16 in-place (BF16 is half the size of FP32!).
                                run_axpby_local(acc_g_addr, 0u, local_stage_addr, acc_g_addr, cnt, nt, true);
                                scatter_from(batch_h0, m_lo, mb, nt, wc_s0, loc, cnt, acc_g_addr, 0u, true);
                            } else {
                                scatter_from(batch_h0, m_lo, mb, nt, wc_s0, loc, cnt, acc_g_addr, is_gu ? acc_u_addr : 0u);
                            }
                        }
                    }
                }
            }

            writeback_batch(batch_h0, batch_h1, wc + 1u == n_w_chunks);
        }
    }
    if (grp_2d && active > 1u) at_sync_active();
    return out_dram;
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_fa_pack_k_head(
    uint32_t kv_mcast_buf, uint32_t kv_w_addr, uint32_t k_valid, uint32_t k_strips,
    uint32_t kv_row_elems, uint32_t kvh, uint32_t dh, uint32_t dh_kt) {
    const uint32_t row_stride = kv_row_elems * 2u;
    const uint32_t src_head = kv_mcast_buf + kvh * dh * 2u;
    const uint32_t d_even = (dh >> 5) << 1;
    if ((d_even >= 2u) && (d_even <= dh_kt) &&
        ((src_head & 15u) == 0u) && (row_stride <= 65520u) && ((row_stride & 15u) == 0u) &&
        (d_even * 2048u <= AT_MODEL_STRIP_OUT_BYTES)) {
        run_tilize_local(src_head, AT_MODEL_STRIP_OUT_ADDR, row_stride, d_even, 64u);
        run_transpose16_local(AT_MODEL_STRIP_OUT_ADDR, kv_w_addr, d_even, k_strips, dh_kt);
        if (d_even < dh_kt) {
            AtT3FaDesc td{};
            td.src_addr = kv_mcast_buf;
            td.dst_addr = kv_w_addr;
            td.mode = 0u;
            td.p0 = k_valid;
            td.p1 = k_strips;
            td.p2 = kv_row_elems;
            td.p3 = kvh * dh;
            td.p4 = dh;
            td.p5 = dh_kt;
            td.p6 = d_even;
            at_t3_run_fa_work(td);
        }
        return;
    }
    AtT3FaDesc d{};
    d.src_addr = kv_mcast_buf;
    d.dst_addr = kv_w_addr;
    d.mode = 0u;
    d.p0 = k_valid;
    d.p1 = k_strips;
    d.p2 = kv_row_elems;
    d.p3 = kvh * dh;
    d.p4 = dh;
    d.p5 = dh_kt;
    d.p6 = 0u;
    at_t3_run_fa_work(d);
}

[[gnu::noinline, gnu::optimize("O2"), maybe_unused]] static void t3_fa_pack_v_head(
    uint32_t kv_mcast_buf, uint32_t kv_w_addr, uint32_t k_valid, uint32_t d_strips,
    uint32_t kv_row_elems, uint32_t kvh, uint32_t dh) {
    const uint32_t row_stride = kv_row_elems * 2u;
    const uint32_t src_head = kv_mcast_buf + kvh * dh * 2u;
    const uint32_t d_even = (dh >> 5) << 1;
    if ((d_even >= 2u) && (d_even <= d_strips) && ((src_head & 15u) == 0u) &&
        (row_stride <= 65520u) && ((row_stride & 15u) == 0u)) {
        run_tilize_local(src_head, kv_w_addr, row_stride, d_even, 64u);
        if (k_valid < 64u) {
            auto *vw32 = (uint32_t *)kv_w_addr;
            for (uint32_t dt = 0u; dt < d_even; ++dt) {
                uint32_t *base32 = vw32 + (dt << 9);
                for (uint32_t k = k_valid; k < 64u; ++k) {
                    uint32_t *dr32 = base32 + (k << 3);
                    for (uint32_t w = 0u; w < 8u; ++w) dr32[w] = 0u;
                }
            }
        }
        if (d_even < d_strips) {
            auto *vw32 = (uint32_t *)kv_w_addr;
            auto *vw16 = (uint16_t *)kv_w_addr;
            const uint32_t d0 = d_even << 4;
            const uint32_t rem = dh - d0;
            if (d_even + 1u == d_strips && ((rem & 1u) == 0u) && rem <= 16u) {
                const uint32_t rem32 = rem >> 1;
                uint32_t *base32 = vw32 + (d_even << 9);
                for (uint32_t k = 0u; k < k_valid; ++k) {
                    const auto *vr32 = (const uint32_t *)(src_head + k * row_stride + d0 * 2u);
                    uint32_t *dr32 = base32 + (k << 3);
                    for (uint32_t w = 0u; w < rem32; ++w) dr32[w] = vr32[w];
                    for (uint32_t w = rem32; w < 8u; ++w) dr32[w] = 0u;
                }
                for (uint32_t k = k_valid; k < 64u; ++k) {
                    uint32_t *dr32 = base32 + (k << 3);
                    for (uint32_t w = 0u; w < 8u; ++w) dr32[w] = 0u;
                }
            } else {
                for (uint32_t dt = d_even; dt < d_strips; ++dt) {
                    uint32_t *z = vw32 + (dt << 9);
                    for (uint32_t w = 0u; w < 512u; ++w) z[w] = 0u;
                }
                for (uint32_t k = 0u; k < k_valid; ++k) {
                    const auto *vr = (const uint16_t *)(src_head + k * row_stride);
                    for (uint32_t dd = d0; dd < dh; ++dd) {
                        vw16[(((dd >> 4) << 6) + k) * 16u + (dd & 15u)] = vr[dd];
                    }
                }
            }
        }
        return;
    }
    AtT3FaDesc d{};
    d.src_addr = kv_mcast_buf;
    d.dst_addr = kv_w_addr;
    d.mode = 1u;
    d.p0 = k_valid;
    d.p1 = d_strips;
    d.p2 = kv_row_elems;
    d.p3 = kvh * dh;
    d.p4 = dh;
    at_t3_run_fa_work(d);
}

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void t3_fa_merge_pv(
    float *oa, const float *pv_f32, const float *ml,
    uint32_t bq, uint32_t bq_step, uint32_t nt, uint32_t d_pad, uint32_t dh, uint32_t ds0, uint32_t ds_cnt) {
    if (bq >= 8u) {
        AtT3FaDesc d{};
        d.src_addr = uint32_t(uintptr_t(pv_f32));
        d.dst_addr = uint32_t(uintptr_t(oa));
        d.aux_addr = uint32_t(uintptr_t(ml));
        d.mode = 2u;
        d.p0 = bq;
        d.p1 = bq_step;
        d.p2 = nt;
        d.p3 = d_pad;
        d.p4 = dh;
        d.p5 = ds0;
        d.p6 = ds_cnt;
        at_t3_run_fa_work(d);
        return;
    }
    for (uint32_t r = 0u; r < bq; ++r) {
        const float ar = ml[2u * bq_step + r];
        const float br = ml[3u * bq_step + r];
        for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
            const uint32_t d_base = (ds0 + ds) * 16u;
            const uint32_t dv = (d_base + 16u <= dh) ? 16u : (dh - d_base);
            const float *pvr = pv_f32 + (ds * nt + r) * 16u;
            float *oar = oa + r * d_pad + d_base;
            for (uint32_t i = 0u; i < dv; ++i) oar[i] = q4_fma(oar[i], ar, q4_mul(pvr[i], br));
        }
    }
}

// Chip-wide 1x-DRAM-read K/V-multicast + 2D (q_block, head_group) FPU Tier-3 FlashAttention.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_flash_attn_tier3_mcast(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    if (active <= 1u || !lyr.in_in_dram || !lyr.src1_in_dram || !lyr.src2_in_dram || !lyr.out_in_dram) {
        return false;
    }
    const uint32_t seq_q = lyr.m_logical;
    const uint32_t seq_kv = (lyr.src1_rows > 0u)
                                ? lyr.src1_rows
                                : ((lyr.k_logical > 0u) ? lyr.k_logical
                                                        : ((lyr.im2col_h_in > 0u) ? lyr.im2col_h_in : lyr.m_logical));
    const uint32_t hq = lyr.num_q_heads ? lyr.num_q_heads : 1u;
    const uint32_t hkv = lyr.num_kv_heads ? lyr.num_kv_heads : hq;
    const uint32_t dh = lyr.head_dim ? lyr.head_dim : (lyr.n_logical / hq);
    const uint32_t q_row_elems = hq * dh;
    const uint32_t kv_row_elems = hkv * dh;
    const uint32_t kv_row_bytes = kv_row_elems * 2u;
    const uint32_t out_row_bytes = q_row_elems * 2u;
    const uint32_t dh_bytes = dh * 2u;
    const bool causal = (AT_MODEL_HAS_FA_CAUSAL != 0u) && (lyr.causal != 0u);
    const float scale = lyr.attn_scale;

    const uint32_t q_rps = lyr.in_rows_per_stripe ? lyr.in_rows_per_stripe : 1u;
    const uint32_t q_stride = lyr.in_row_stride();
    const uint32_t k_rps = lyr.src1_rows_per_stripe ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t k_stride = lyr.src1_row_stride();
    const uint32_t v_rps = lyr.src2_rows_per_stripe ? lyr.src2_rows_per_stripe : 1u;
    const uint32_t v_stride = lyr.src2_row_stride();
    const uint32_t out_rps = lyr.out_rows_per_stripe ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = lyr.out_row_stride();

    const uint32_t dh_kt = ((dh + 63u) / 64u) * 4u;
    const uint32_t d_strips = (dh + 15u) >> 4;
    const uint32_t d_pad = d_strips << 4;
    if (dh == 0u || dh > 256u || seq_kv < 16u || ((kv_row_bytes & 15u) != 0u) || ((dh_bytes & 15u) != 0u)) {
        return false;
    }
    if (AT_MODEL_X_TILED_BYTES < dh_kt * 8u * 32u || AT_MODEL_STRIP_OUT_BYTES < 4u * 8u * 64u) {
        return false;
    }

    const bool use_hw_sfpu = (lyr.attn_fpu != 0u) && (AT_MODEL_STRIP_OUT_BYTES >= 6u * 8u * 64u);
    const uint32_t so_need_mult = use_hw_sfpu ? 6u : 4u;
    const uint32_t scale_bits = q4_bits(scale);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_stride, 0u, t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_aux_addr;
    (void)t3_aux_bytes;
    uint32_t max_in_s = q_stride;
    if (k_stride > max_in_s) max_in_s = k_stride;
    if (v_stride > max_in_s) max_in_s = v_stride;
    if (t3_in_bytes < max_in_s) {
        return false;
    }

    uint32_t w_buf_base = AT_MODEL_DRAM_PING_A;
    uint32_t w_buf_cap = (AT_MODEL_DRAM_PING_B == AT_MODEL_DRAM_PING_A + AT_MODEL_DRAM_PING_BYTES)
                             ? (2u * AT_MODEL_DRAM_PING_BYTES)
                             : AT_MODEL_DRAM_PING_BYTES;
    // Q_h is stored pre-tiled directly in q_local_buf, so the entire x_tiled arena can be used when larger.
    if (AT_MODEL_X_TILED_BYTES > w_buf_cap) {
        w_buf_base = AT_MODEL_X_TILED_ADDR;
        w_buf_cap = AT_MODEL_X_TILED_BYTES;
    }
    if (w_buf_base == 0u || w_buf_cap == 0u) {
        return false;
    }

    const uint32_t kv_mcast_sz = at_align64(64u * kv_row_bytes);
    const uint32_t head_blk_sz = at_align64(64u * dh_bytes);
    const uint32_t n_kv_blks_all = (seq_kv + 63u) >> 6;
    const uint32_t g_rows = c->grid_rows;
    const uint32_t g_cols = c->grid_cols;
    const bool full_grid = (g_rows >= 2u) && (g_cols >= 2u) && (active == g_rows * g_cols);

    // kv_split_mode: 0=1x chip mcast, 1=2x chip-quad FlashDecoding, 2=10x12 row-split, 3=5x24 pair-split.
    uint32_t kv_split_mode = 0u;
    uint32_t kv_splits = 1u;
    uint32_t split_stride = 0u;
    uint32_t bq_step = 0u;
    uint32_t h_groups = 1u;
    uint32_t max_hc = 0u, q_head_stride = 0u, q_local_sz = 0u, o_acc_sz = 0u, p_local_sz = 0u, ml_sz = 0u, total_w = 0u;

    const auto calc_max_kvhc = [&](uint32_t hg_c) -> uint32_t {
        uint32_t mk = 0u;
        for (uint32_t hg = 0u; hg < hg_c; ++hg) {
            const uint32_t h0 = (hg * hq) / hg_c;
            const uint32_t h1 = ((hg + 1u) * hq) / hg_c;
            if (h1 <= h0) continue;
            const uint32_t kh0 = (h0 * hkv) / hq;
            const uint32_t kh1 = ((h1 - 1u) * hkv) / hq + 1u;
            if (kh1 - kh0 > mk) mk = kh1 - kh0;
        }
        return mk ? mk : 1u;
    };

    const auto try_grp_split = [&](uint32_t mode_id, uint32_t grp_sz, uint32_t max_s, uint32_t cand_bq) -> bool {
        if (so_need_mult * cand_bq * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps > 1u && (cand_bq % out_rps) != 0u)) {
            return false;
        }
        const uint32_t n_qb_c = (seq_q + cand_bq - 1u) / cand_bq;
        if (n_qb_c == 0u || n_qb_c > grp_sz) return false;
        const uint32_t max_hg = grp_sz / n_qb_c;
        if (max_hg == 0u) return false;
        const uint32_t mhc_c = (hq + max_hg - 1u) / max_hg;
        const uint32_t hg_c = (hq + mhc_c - 1u) / mhc_c;
        if (hg_c == 0u || hg_c > max_hg) return false;
        const uint32_t qhs_c = at_align64(dh_kt * cand_bq * 32u);
        const uint32_t qsz_c = mhc_c * qhs_c;
        const uint32_t osz_c = at_align64(mhc_c * cand_bq * d_pad * 4u);
        const uint32_t psz_c = at_align64(mhc_c * 4u * cand_bq * 16u * 2u);
        const uint32_t msz_c = at_align64(mhc_c * 4u * cand_bq * 4u);
        const bool hl_ok_c = (hkv >= 4u && hkv <= 64u && hg_c <= 64u);
        const uint32_t mk_c = hl_ok_c ? calc_max_kvhc(hg_c) : hkv;
        const uint32_t kv_pair_need =
            (hl_ok_c && (2u * mk_c * head_blk_sz < 2u * kv_mcast_sz)) ? (2u * mk_c * head_blk_sz) : (2u * kv_mcast_sz);
        const uint32_t tot_c = kv_pair_need + qsz_c + osz_c + psz_c + msz_c;
        const uint32_t rx_dead_c = kv_pair_need + qsz_c;
        const uint32_t rx_cap_c = (rx_dead_c > 49152u) ? rx_dead_c : 49152u;
        if (tot_c > w_buf_cap || osz_c + msz_c > rx_cap_c) return false;
        kv_split_mode = mode_id;
        kv_splits = (max_s < n_kv_blks_all) ? max_s : n_kv_blks_all;
        split_stride = grp_sz;
        bq_step = cand_bq;
        h_groups = hg_c;
        max_hc = mhc_c;
        q_head_stride = qhs_c;
        q_local_sz = qsz_c;
        o_acc_sz = osz_c;
        p_local_sz = psz_c;
        ml_sz = msz_c;
        total_w = kv_mcast_sz + qsz_c + osz_c + psz_c + msz_c;
        return true;
    };

    if (AT_MODEL_HAS_FA_GRP_SPLIT != 0u && use_hw_sfpu && (!causal) && full_grid && seq_q <= 64u && n_kv_blks_all >= 4u) {
        const uint32_t half_r = g_rows >> 1;
        const uint32_t b2 = (n_kv_blks_all + g_rows - 1u) / g_rows;
        const uint32_t b3 = (half_r > 0u) ? ((n_kv_blks_all + half_r - 1u) / half_r) : n_kv_blks_all;
        const uint32_t mhc2 = (hq + g_cols - 1u) / g_cols;
        const uint32_t mhc3_64 = (hq + 2u * g_cols - 1u) / (2u * g_cols);
        if (seq_q <= 32u) {
            try_grp_split(2u, g_cols, g_rows, 32u);
        } else if (b2 == 1u && b3 > 1u && b2 * mhc2 < b3 * mhc3_64) {
            try_grp_split(2u, g_cols, g_rows, 64u);
        }
        if (kv_split_mode == 0u && ((g_rows & 1u) == 0u) && g_rows >= 4u) {
            if (seq_q > 32u && hq <= g_cols) {
                try_grp_split(3u, 2u * g_cols, half_r, 32u);
            }
            if (kv_split_mode == 0u && n_kv_blks_all >= 6u) {
                try_grp_split(3u, 2u * g_cols, half_r, 64u);
            }
        }
        if (kv_split_mode == 0u) {
            try_grp_split(2u, g_cols, g_rows, 64u);
        }
    }

    if (kv_split_mode == 0u) {
        bq_step = (seq_q >= 128u) ? 64u : ((seq_q >= 64u) ? 32u : 16u);
        if (so_need_mult * bq_step * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps > 1u && (bq_step % out_rps) != 0u)) {
            bq_step = 32u;
        }
        if (so_need_mult * bq_step * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps > 1u && (bq_step % out_rps) != 0u)) {
            bq_step = 16u;
        }
        if (so_need_mult * bq_step * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps > 1u && (bq_step % out_rps) != 0u)) {
            bq_step = 8u;
        }
        if (so_need_mult * bq_step * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps > 1u && (bq_step % out_rps) != 0u)) {
            return false;
        }
        while (bq_step > 8u) {
            const uint32_t next_bq = bq_step >> 1;
            if (out_rps > 1u && (next_bq % out_rps) != 0u) break;
            const uint32_t n_qb_cur = (seq_q + bq_step - 1u) / bq_step;
            const uint32_t n_qb_next = (seq_q + next_bq - 1u) / next_bq;
            if (n_qb_next > active) break;
            uint32_t hg_cur = (n_qb_cur > 0u) ? (active / n_qb_cur) : 1u;
            if (hg_cur > hq) hg_cur = hq;
            uint32_t hg_next = (n_qb_next > 0u) ? (active / n_qb_next) : 1u;
            if (hg_next > hq) hg_next = hq;
            const uint32_t mhc_cur = (hq + hg_cur - 1u) / hg_cur;
            const uint32_t mhc_next = (hq + hg_next - 1u) / hg_next;
            if ((n_qb_next * hq <= active) ||
                (mhc_next * next_bq < mhc_cur * bq_step && mhc_next <= mhc_cur + 1u)) {
                bq_step = next_bq;
            } else {
                break;
            }
        }
        const uint32_t n_qb = (seq_q + bq_step - 1u) / bq_step;
        h_groups = (n_qb > 0u) ? (active / n_qb) : 1u;
        if (h_groups < 1u) h_groups = 1u;
        if (h_groups > hq) h_groups = hq;
        while (true) {
            max_hc = (hq + h_groups - 1u) / h_groups;
            q_head_stride = at_align64(dh_kt * bq_step * 32u);
            q_local_sz = max_hc * q_head_stride;
            o_acc_sz = at_align64(max_hc * bq_step * d_pad * 4u);
            p_local_sz = at_align64(max_hc * 4u * bq_step * 16u * 2u);
            ml_sz = at_align64(max_hc * 4u * bq_step * 4u);
            total_w = kv_mcast_sz + q_local_sz + o_acc_sz + p_local_sz + ml_sz;
            if (total_w <= w_buf_cap) break;
            if (h_groups >= hq || h_groups >= active) {
                if (bq_step > 8u) {
                    const uint32_t next_bq = bq_step >> 1;
                    if (out_rps == 1u || (next_bq % out_rps) == 0u) {
                        bq_step = next_bq;
                        const uint32_t n_qbn = (seq_q + bq_step - 1u) / bq_step;
                        h_groups = (n_qbn > 0u) ? (active / n_qbn) : 1u;
                        if (h_groups < 1u) h_groups = 1u;
                        if (h_groups > hq) h_groups = hq;
                        continue;
                    }
                }
                return false;
            }
            ++h_groups;
        }
    }

    const uint32_t n_qb_eff = (seq_q + bq_step - 1u) / bq_step;
    const uint32_t qb_per_wave = (kv_split_mode >= 2u) ? n_qb_eff : (active / h_groups);
    if (qb_per_wave == 0u) return false;

    const uint32_t n_base_tiles = n_qb_eff * h_groups;
    if (AT_MODEL_HAS_FA_SPLIT2 != 0u && kv_split_mode == 0u) {
        const uint32_t rx_cap_2 = (4u * kv_mcast_sz + q_local_sz > 49152u) ? (4u * kv_mcast_sz + q_local_sz) : 49152u;
        if ((!causal) && (seq_kv >= 256u) && (n_base_tiles * 2u <= active) &&
            (o_acc_sz + ml_sz <= rx_cap_2) && (total_w + 3u * kv_mcast_sz <= w_buf_cap)) {
            kv_split_mode = 1u;
            kv_splits = 2u;
            split_stride = n_base_tiles;
        }
    }
    const bool kv_split2 = (kv_split_mode == 1u);
    const bool is_grp_split = (kv_split_mode == 2u || kv_split_mode == 3u);
    bool kv_head_local = false;
    uint32_t max_kvhc = hkv;
    uint8_t kvh_ldr_hg[64] = {};
    uint8_t kvh_ldr_slot[64] = {};
    uint8_t hg_kvh0[64] = {};
    uint8_t hg_kvh1[64] = {};
    bool hl_need_fanout = false;
    if (AT_MODEL_HAS_FA_HEAD_LOCAL != 0u && !kv_split2 && hkv >= 4u && hkv <= 64u && h_groups <= 64u) {
        max_kvhc = 0u;
        uint8_t ldr_cnt[64] = {};
        uint16_t ldr_fan[64] = {};
        for (uint32_t hg = 0u; hg < h_groups; ++hg) {
            const uint32_t h0 = (hg * hq) / h_groups;
            const uint32_t h1 = ((hg + 1u) * hq) / h_groups;
            const uint32_t kh0 = (h1 > h0) ? ((h0 * hkv) / hq) : 0u;
            const uint32_t kh1 = (h1 > h0) ? (((h1 - 1u) * hkv) / hq + 1u) : 0u;
            hg_kvh0[hg] = uint8_t(kh0);
            hg_kvh1[hg] = uint8_t(kh1);
            if (kh1 - kh0 > max_kvhc) max_kvhc = kh1 - kh0;
        }
        const uint32_t max_qb_w = (n_qb_eff < qb_per_wave) ? n_qb_eff : qb_per_wave;
        for (uint32_t h = 0u; h < hkv; ++h) {
            uint32_t first_hg = 0xFFFFFFFFu;
            uint32_t n_hgs_h = 0u;
            for (uint32_t hg = 0u; hg < h_groups; ++hg) {
                if (h >= hg_kvh0[hg] && h < hg_kvh1[hg]) {
                    if (first_hg == 0xFFFFFFFFu) {
                        first_hg = hg;
                        kvh_ldr_hg[h] = uint8_t(hg);
                        kvh_ldr_slot[h] = uint8_t(h - hg_kvh0[hg]);
                    }
                    ++n_hgs_h;
                }
            }
            if (first_hg != 0xFFFFFFFFu) {
                ++ldr_cnt[first_hg];
                const uint32_t sibs = n_hgs_h * max_qb_w;
                if (sibs > 1u) {
                    hl_need_fanout = true;
                    ldr_fan[first_hg] = uint16_t(ldr_fan[first_hg] + sibs - 1u);
                }
            }
        }
        uint32_t max_ldr_work = 0u;
        for (uint32_t hg = 0u; hg < h_groups; ++hg) {
            const uint32_t eff_f = causal ? ((uint32_t(ldr_fan[hg]) + 1u) >> 1) : uint32_t(ldr_fan[hg]);
            const uint32_t w = uint32_t(ldr_cnt[hg]) + eff_f;
            if (w > max_ldr_work) max_ldr_work = w;
        }
        const uint32_t hl_kv_arena = 2u * max_kvhc * head_blk_sz;
        const uint32_t hl_noc_b = max_ldr_work * 2u * head_blk_sz;
        const bool pair_fits_trad = (2u * kv_mcast_sz + q_local_sz + o_acc_sz + p_local_sz + ml_sz <= w_buf_cap);
        if ((hl_kv_arena + q_local_sz + o_acc_sz + p_local_sz + ml_sz <= w_buf_cap) &&
            ((!pair_fits_trad) || (hl_noc_b < 3u * kv_mcast_sz))) {
            kv_head_local = true;
        }
    }
    const bool kv_pair_mcast = kv_head_local || (kv_split_mode != 0u) || (total_w + kv_mcast_sz <= w_buf_cap);
    const uint32_t kv_mcast_buf = w_buf_base;
    const uint32_t v_mcast_buf = kv_pair_mcast ? (kv_mcast_buf + kv_mcast_sz) : kv_mcast_buf;
    const uint32_t k1_mcast_buf = kv_split2 ? (v_mcast_buf + kv_mcast_sz) : kv_mcast_buf;
    const uint32_t v1_mcast_buf = kv_split2 ? (k1_mcast_buf + kv_mcast_sz) : v_mcast_buf;
    const uint32_t q_local_buf =
        kv_head_local ? (kv_mcast_buf + 2u * max_kvhc * head_blk_sz)
                      : ((kv_split2 ? v1_mcast_buf : v_mcast_buf) + kv_mcast_sz);
    const uint32_t o_acc_buf = q_local_buf + q_local_sz;
    const uint32_t p_local_buf = o_acc_buf + o_acc_sz;
    const uint32_t ml_buf = p_local_buf + p_local_sz;
    const uint32_t kv_w_addr = local_stage_addr;
    const uint32_t ab_buf_local = local_stage_addr + 32768u;

    const uint32_t g_sz = (kv_split_mode == 2u) ? g_cols : ((kv_split_mode == 3u) ? (2u * g_cols) : active);
    const uint32_t g_rank = is_grp_split ? (tile % g_sz) : tile;
    const uint32_t g_ldr_tile =
        (kv_split_mode == 2u) ? c->row_leader_tile : ((kv_split_mode == 3u) ? c->pair_leader_tile : 0u);
    const uint32_t g_ldr_coord =
        (kv_split_mode == 2u) ? c->row_leader_coord : ((kv_split_mode == 3u) ? c->pair_leader_coord : c->root_coord);
    const bool is_g_ldr = (tile == g_ldr_tile);
    const auto g_sync = [&]() {
        if (kv_split_mode == 2u) at_sync_row();
        else if (kv_split_mode == 3u) at_sync_pair();
        else at_sync_active();
    };
    const auto g_mcast = [&](uint32_t buf, uint32_t bytes) {
        if (kv_split_mode == 2u) mcast_write_row(buf, buf, bytes);
        else if (kv_split_mode == 3u) mcast_write_pair(buf, buf, bytes);
        else mcast_write_active(buf, buf, bytes);
    };

    const auto mcast_kv_block = [&](uint32_t dram_base, uint32_t stride, uint32_t rps,
                                    uint32_t dst_buf, uint32_t kb, uint32_t k_valid) __attribute__((optimize("Os"))) {
        at_sync_active();
        const uint32_t ks0 = kb / rps;
        const uint32_t ks1 = (kb + k_valid - 1u) / rps + 1u;
        const uint32_t n_ks = ks1 - ks0;
        for (uint32_t ki = tile; ki < n_ks; ki += active) {
            const uint32_t s_abs = ks0 + ki;
            tier3_read_stripe(c, dram_base, stride, s_abs, t3_in_addr);
            const uint32_t s_r0 = s_abs * rps;
            const uint32_t s_r1 = s_r0 + rps;
            const uint32_t lo = (s_r0 > kb) ? s_r0 : kb;
            const uint32_t hi = (s_r1 < kb + k_valid) ? s_r1 : (kb + k_valid);
            if (hi > lo) {
                const uint32_t src_a = t3_in_addr + (lo - s_r0) * kv_row_bytes;
                const uint32_t dst_a = dst_buf + (lo - kb) * kv_row_bytes;
                const uint32_t cp_b = (hi - lo) * kv_row_bytes;
                if (tile == 0u) {
                    const auto *s32 = (const uint32_t *)src_a;
                    auto *d32 = (uint32_t *)dst_a;
                    const uint32_t nw = cp_b >> 2;
                    for (uint32_t w = 0u; w < nw; ++w) d32[w] = s32[w];
                } else {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, dst_a, src_a, cp_b);
                }
            }
        }
        if (tile == 0u) FENCE_L1();
        at_sync_active();
        if (!tile) {
            FENCE_L1();
            mcast_write_active(dst_buf, dst_buf, k_valid * kv_row_bytes);
        }
        at_sync_active();
    };

    const auto mcast_kv_pair = [&](uint32_t kb, uint32_t k_valid) __attribute__((optimize("Os"))) {
        g_sync();
        const uint32_t ks0_k = kb / k_rps;
        const uint32_t n_ks_k = ((kb + k_valid - 1u) / k_rps + 1u) - ks0_k;
        const uint32_t ks0_v = kb / v_rps;
        const uint32_t n_ks_v = ((kb + k_valid - 1u) / v_rps + 1u) - ks0_v;
        const uint32_t tot_ks = n_ks_k + n_ks_v;
        for (uint32_t ki = g_rank; ki < tot_ks; ki += g_sz) {
            const bool is_v = (ki >= n_ks_k);
            const uint32_t rps = is_v ? v_rps : k_rps;
            const uint32_t s_abs = is_v ? (ks0_v + (ki - n_ks_k)) : (ks0_k + ki);
            tier3_read_stripe(c, is_v ? lyr.src2_dram_base : lyr.src1_dram_base,
                              is_v ? v_stride : k_stride, s_abs, t3_in_addr);
            const uint32_t s_r0 = s_abs * rps;
            const uint32_t s_r1 = s_r0 + rps;
            const uint32_t lo = (s_r0 > kb) ? s_r0 : kb;
            const uint32_t hi = (s_r1 < kb + k_valid) ? s_r1 : (kb + k_valid);
            if (hi > lo) {
                const uint32_t src_a = t3_in_addr + (lo - s_r0) * kv_row_bytes;
                const uint32_t dst_a = (is_v ? v_mcast_buf : kv_mcast_buf) + (lo - kb) * kv_row_bytes;
                const uint32_t cp_b = (hi - lo) * kv_row_bytes;
                if (is_g_ldr) {
                    const auto *s32 = (const uint32_t *)src_a;
                    auto *d32 = (uint32_t *)dst_a;
                    const uint32_t nw = cp_b >> 2;
                    for (uint32_t w = 0u; w < nw; ++w) d32[w] = s32[w];
                } else {
                    FENCE_L1();
                    noc_write_sync(g_ldr_coord, dst_a, src_a, cp_b);
                }
            }
        }
        if (is_g_ldr) FENCE_L1();
        g_sync();
        if (is_g_ldr) {
            FENCE_L1();
            if (k_valid == 64u && v_mcast_buf == kv_mcast_buf + kv_mcast_sz) {
                g_mcast(kv_mcast_buf, 2u * kv_mcast_sz);
            } else {
                g_mcast(kv_mcast_buf, k_valid * kv_row_bytes);
                g_mcast(v_mcast_buf, k_valid * kv_row_bytes);
            }
        }
        g_sync();
    };

    const auto mcast_kv_head_local = [&](uint32_t kb, uint32_t k_valid, uint32_t grp_base, uint32_t qb_wave_cur,
                                         uint32_t active_qb_cur, bool is_hl_ldr, uint32_t my_hg_cur,
                                         uint32_t my_kvh0_cur, uint32_t my_kvh1_cur) __attribute__((optimize("Os"))) {
        g_sync();
        const uint32_t ks0_k = kb / k_rps;
        const uint32_t n_ks_k = ((kb + k_valid - 1u) / k_rps + 1u) - ks0_k;
        const uint32_t ks0_v = kb / v_rps;
        const uint32_t n_ks_v = ((kb + k_valid - 1u) / v_rps + 1u) - ks0_v;
        const uint32_t tot_ks = n_ks_k + n_ks_v;
        const uint32_t max_kv_s = (k_stride > v_stride) ? k_stride : v_stride;
        const bool kv_pp = (t3_in_bytes >= 2u * max_kv_s);
        uint32_t pp_slot = 0u, sc_base = 0u, sc_exp = 0u;
        for (uint32_t ki = g_rank; ki < tot_ks; ki += g_sz) {
            if (!kv_pp && sc_exp > 0u) {
                AT_WAIT(noc_write_acks() - sc_base >= sc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                sc_exp = 0u;
            }
            const bool is_v = (ki >= n_ks_k);
            const uint32_t rps = is_v ? v_rps : k_rps;
            const uint32_t s_abs = is_v ? (ks0_v + (ki - n_ks_k)) : (ks0_k + ki);
            const uint32_t cur_buf = kv_pp ? (t3_in_addr + pp_slot * max_kv_s) : t3_in_addr;
            tier3_read_stripe(c, is_v ? lyr.src2_dram_base : lyr.src1_dram_base,
                              is_v ? v_stride : k_stride, s_abs, cur_buf);
            if (kv_pp && sc_exp > 0u) {
                AT_WAIT(noc_write_acks() - sc_base >= sc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                sc_exp = 0u;
            }
            const uint32_t s_r0 = s_abs * rps;
            const uint32_t s_r1 = s_r0 + rps;
            const uint32_t lo = (s_r0 > kb) ? s_r0 : kb;
            const uint32_t hi = (s_r1 < kb + k_valid) ? s_r1 : (kb + k_valid);
            if (hi > lo) {
                sc_base = noc_write_acks();
                sc_exp = 0u;
                for (uint32_t r = lo; r < hi; ++r) {
                    const uint32_t r_src = cur_buf + (r - s_r0) * kv_row_bytes;
                    const uint32_t r_dst_off = (is_v ? head_blk_sz : 0u) + (r - kb) * dh_bytes;
                    for (uint32_t h = 0u; h < hkv; ++h) {
                        const uint32_t dst_tile = grp_base + uint32_t(kvh_ldr_hg[h]);
                        const uint32_t dst_coord =
                            (dst_tile == tile) ? c->my_coord : PHYS_RD32(AT_COORDS_ADDR + 4u * dst_tile);
                        const uint32_t dst_a =
                            kv_mcast_buf + uint32_t(kvh_ldr_slot[h]) * 2u * head_blk_sz + r_dst_off;
                        sc_exp += noc_write_async(dst_coord, dst_a, r_src + h * dh_bytes, dh_bytes);
                    }
                }
            }
            pp_slot ^= 1u;
        }
        if (sc_exp > 0u) {
            AT_WAIT(noc_write_acks() - sc_base >= sc_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
        g_sync();
        if (hl_need_fanout) {
            if (is_hl_ldr) {
                const uint32_t f_base = noc_write_acks();
                uint32_t f_exp = 0u;
                const bool full_kv = (k_valid == 64u);
                const uint32_t part_b = k_valid * dh_bytes;
                for (uint32_t h = my_kvh0_cur; h < my_kvh1_cur; ++h) {
                    if (uint32_t(kvh_ldr_hg[h]) != my_hg_cur) continue;
                    const uint32_t src_k = kv_mcast_buf + (h - my_kvh0_cur) * 2u * head_blk_sz;
                    const uint32_t src_v = src_k + head_blk_sz;
                    for (uint32_t hg = 0u; hg < h_groups; ++hg) {
                        if (h < hg_kvh0[hg] || h >= hg_kvh1[hg]) continue;
                        const uint32_t dst_k = kv_mcast_buf + (h - hg_kvh0[hg]) * 2u * head_blk_sz;
                        const uint32_t dst_v = dst_k + head_blk_sz;
                        for (uint32_t qb = 0u; qb < active_qb_cur; ++qb) {
                            if (qb == 0u && hg == my_hg_cur) continue;
                            if (causal && ((qb_wave_cur + qb + 1u) * bq_step <= kb)) continue;
                            const uint32_t dst_tile = grp_base + qb * h_groups + hg;
                            const uint32_t dst_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * dst_tile);
                            if (full_kv) {
                                f_exp += noc_write_async(dst_coord, dst_k, src_k, 2u * head_blk_sz);
                            } else {
                                f_exp += noc_write_async(dst_coord, dst_k, src_k, part_b);
                                f_exp += noc_write_async(dst_coord, dst_v, src_v, part_b);
                            }
                        }
                    }
                }
                if (f_exp > 0u) {
                    AT_WAIT(noc_write_acks() - f_base >= f_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
            }
            g_sync();
        }
    };

    const auto mcast_kv_quad = [&](uint32_t kb0, uint32_t v0, uint32_t kb1, uint32_t v1) __attribute__((optimize("Os"))) {
        at_sync_active();
        const uint32_t ks0_k0 = (v0 > 0u) ? (kb0 / k_rps) : 0u;
        const uint32_t n_k0 = (v0 > 0u) ? (((kb0 + v0 - 1u) / k_rps + 1u) - ks0_k0) : 0u;
        const uint32_t ks0_v0 = (v0 > 0u) ? (kb0 / v_rps) : 0u;
        const uint32_t n_v0 = (v0 > 0u) ? (((kb0 + v0 - 1u) / v_rps + 1u) - ks0_v0) : 0u;
        const uint32_t ks0_k1 = (v1 > 0u) ? (kb1 / k_rps) : 0u;
        const uint32_t n_k1 = (v1 > 0u) ? (((kb1 + v1 - 1u) / k_rps + 1u) - ks0_k1) : 0u;
        const uint32_t ks0_v1 = (v1 > 0u) ? (kb1 / v_rps) : 0u;
        const uint32_t n_v1 = (v1 > 0u) ? (((kb1 + v1 - 1u) / v_rps + 1u) - ks0_v1) : 0u;
        const uint32_t tot_ks = n_k0 + n_v0 + n_k1 + n_v1;
        for (uint32_t ki = tile; ki < tot_ks; ki += active) {
            uint32_t s_abs = 0u, dram_b = 0u, strd = 0u, rps = 1u, kb_s = 0u, kv_s = 0u, dst_buf = 0u;
            if (ki < n_k0) {
                s_abs = ks0_k0 + ki; dram_b = lyr.src1_dram_base; strd = k_stride; rps = k_rps;
                kb_s = kb0; kv_s = v0; dst_buf = kv_mcast_buf;
            } else if (ki < n_k0 + n_v0) {
                s_abs = ks0_v0 + (ki - n_k0); dram_b = lyr.src2_dram_base; strd = v_stride; rps = v_rps;
                kb_s = kb0; kv_s = v0; dst_buf = v_mcast_buf;
            } else if (ki < n_k0 + n_v0 + n_k1) {
                s_abs = ks0_k1 + (ki - n_k0 - n_v0); dram_b = lyr.src1_dram_base; strd = k_stride; rps = k_rps;
                kb_s = kb1; kv_s = v1; dst_buf = k1_mcast_buf;
            } else {
                s_abs = ks0_v1 + (ki - n_k0 - n_v0 - n_k1); dram_b = lyr.src2_dram_base; strd = v_stride; rps = v_rps;
                kb_s = kb1; kv_s = v1; dst_buf = v1_mcast_buf;
            }
            tier3_read_stripe(c, dram_b, strd, s_abs, t3_in_addr);
            const uint32_t s_r0 = s_abs * rps, s_r1 = s_r0 + rps;
            const uint32_t lo = (s_r0 > kb_s) ? s_r0 : kb_s;
            const uint32_t hi = (s_r1 < kb_s + kv_s) ? s_r1 : (kb_s + kv_s);
            if (hi > lo) {
                const uint32_t src_a = t3_in_addr + (lo - s_r0) * kv_row_bytes;
                const uint32_t dst_a = dst_buf + (lo - kb_s) * kv_row_bytes;
                const uint32_t cp_b = (hi - lo) * kv_row_bytes;
                if (tile == 0u) {
                    const auto *s32 = (const uint32_t *)src_a;
                    auto *d32 = (uint32_t *)dst_a;
                    const uint32_t nw = cp_b >> 2;
                    for (uint32_t w = 0u; w < nw; ++w) d32[w] = s32[w];
                } else {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, dst_a, src_a, cp_b);
                }
            }
        }
        if (tile == 0u) FENCE_L1();
        at_sync_active();
        if (!tile) {
            FENCE_L1();
            if (v0 > 0u) {
                mcast_write_active(kv_mcast_buf, kv_mcast_buf, v0 * kv_row_bytes);
                mcast_write_active(v_mcast_buf, v_mcast_buf, v0 * kv_row_bytes);
            }
            if (v1 > 0u) {
                mcast_write_active(k1_mcast_buf, k1_mcast_buf, v1 * kv_row_bytes);
                mcast_write_active(v1_mcast_buf, v1_mcast_buf, v1 * kv_row_bytes);
            }
        }
        at_sync_active();
    };

    float s_row[64];
    for (uint32_t qb_wave = 0u; qb_wave < n_qb_eff; qb_wave += qb_per_wave) {
        const uint32_t active_qb =
            (n_qb_eff - qb_wave < qb_per_wave) ? (n_qb_eff - qb_wave) : qb_per_wave;
        const uint32_t my_split =
            is_grp_split ? (tile / g_sz) : ((kv_split2 && tile >= n_base_tiles) ? 1u : 0u);
        const uint32_t base_tile =
            is_grp_split ? g_rank : (kv_split2 ? (tile - my_split * n_base_tiles) : tile);
        const uint32_t my_qb_rel = base_tile / h_groups;
        const uint32_t my_hg = base_tile - my_qb_rel * h_groups;
        const bool has_work = is_grp_split
                                  ? (my_split < kv_splits && base_tile < n_base_tiles)
                                  : (kv_split2 ? (tile < 2u * n_base_tiles) : (my_qb_rel < active_qb));
        const uint32_t q_lo = has_work ? ((qb_wave + my_qb_rel) * bq_step) : 0u;
        const uint32_t q_hi = has_work ? ((q_lo + bq_step < seq_q) ? (q_lo + bq_step) : seq_q) : 0u;
        const uint32_t bq = q_hi - q_lo;
        const uint32_t nt = (bq + 7u) & ~7u;
        const uint32_t my_h0 = (my_hg * hq) / h_groups;
        const uint32_t my_h1 = ((my_hg + 1u) * hq) / h_groups;
        const uint32_t my_hc = my_h1 - my_h0;
        const uint32_t my_kvh0 = (my_hc > 0u) ? ((my_h0 * hkv) / hq) : 0u;
        const uint32_t my_kvh1 = (my_hc > 0u) ? (((my_h1 - 1u) * hkv) / hq + 1u) : 0u;
        const uint32_t grp_base_cur = is_grp_split ? (my_split * g_sz) : 0u;

        // 1. Load & pre-tile Q into q_local_buf [hl][dh_kt][nt][16] (1x DRAM + mcast + HW Tilize when wave Q fits!).
        const uint32_t wave_q0_ld = qb_wave * bq_step;
        const uint32_t wave_q1_ld =
            ((qb_wave + active_qb) * bq_step < seq_q) ? ((qb_wave + active_qb) * bq_step) : seq_q;
        const uint32_t wave_q_rows = wave_q1_ld - wave_q0_ld;
        const uint32_t wave_q_pad_rows = (wave_q_rows + 7u) & ~7u;
        const uint32_t q_row_bytes = q_row_elems * 2u;
        const uint32_t q_mcast_cap = (w_buf_base + w_buf_cap > o_acc_buf) ? (w_buf_base + w_buf_cap - o_acc_buf) : 0u;
        const uint32_t d_even_q = (dh >> 5) << 1;
        const bool q_mcast_tilize =
            (active > 1u) && (d_even_q >= 2u) && (wave_q_pad_rows * q_row_bytes <= q_mcast_cap) &&
            ((q_row_bytes & 15u) == 0u) && (q_row_bytes <= 65520u);
        if (q_mcast_tilize) {
            at_sync_active();
            const uint32_t qs0 = wave_q0_ld / q_rps;
            const uint32_t qs1 = (wave_q1_ld - 1u) / q_rps + 1u;
            const uint32_t n_qs = qs1 - qs0;
            for (uint32_t ki = tile; ki < n_qs; ki += active) {
                const uint32_t s_abs = qs0 + ki;
                tier3_read_stripe(c, lyr.in_dram_base, q_stride, s_abs, t3_in_addr);
                const uint32_t s_r0 = s_abs * q_rps, s_r1 = s_r0 + q_rps;
                const uint32_t lo = (s_r0 > wave_q0_ld) ? s_r0 : wave_q0_ld;
                const uint32_t hi = (s_r1 < wave_q1_ld) ? s_r1 : wave_q1_ld;
                if (hi > lo) {
                    const uint32_t src_a = t3_in_addr + (lo - s_r0) * q_row_bytes;
                    const uint32_t dst_a = o_acc_buf + (lo - wave_q0_ld) * q_row_bytes;
                    const uint32_t cp_b = (hi - lo) * q_row_bytes;
                    if (tile == 0u) {
                        const auto *s32 = (const uint32_t *)src_a;
                        auto *d32 = (uint32_t *)dst_a;
                        const uint32_t nw = cp_b >> 2;
                        for (uint32_t w = 0u; w < nw; ++w) d32[w] = s32[w];
                    } else {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, dst_a, src_a, cp_b);
                    }
                }
            }
            if (tile == 0u) FENCE_L1();
            at_sync_active();
            if (!tile) {
                FENCE_L1();
                mcast_write_active(o_acc_buf, o_acc_buf, wave_q_rows * q_row_bytes);
            }
            at_sync_active();
            if (has_work && my_hc > 0u) {
                if (wave_q_rows < wave_q_pad_rows) {
                    auto *z32 = (uint32_t *)(o_acc_buf + wave_q_rows * q_row_bytes);
                    const uint32_t zw = ((wave_q_pad_rows - wave_q_rows) * q_row_bytes) >> 2;
                    for (uint32_t w = 0u; w < zw; ++w) z32[w] = 0u;
                    FENCE_L1();
                }
                const uint32_t q_src_base = o_acc_buf + (q_lo - wave_q0_ld) * q_row_bytes;
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    const uint32_t qh = my_h0 + hl;
                    const uint32_t q_dst_base = q_local_buf + hl * q_head_stride;
                    run_tilize_local(q_src_base + qh * dh * 2u, q_dst_base, q_row_bytes, d_even_q, nt);
                    if (d_even_q < dh_kt) {
                        auto *qxt32 = (uint32_t *)q_dst_base;
                        const uint32_t z0 = d_even_q * nt * 8u, z1 = dh_kt * nt * 8u;
                        for (uint32_t w = z0; w < z1; ++w) qxt32[w] = 0u;
                        const uint32_t d0 = d_even_q << 4;
                        if (d0 < dh) {
                            auto *qxt16 = (uint16_t *)q_dst_base;
                            for (uint32_t r = 0u; r < bq; ++r) {
                                const auto *qr16 = (const uint16_t *)(q_src_base + r * q_row_bytes + qh * dh * 2u);
                                for (uint32_t d = d0; d < dh; ++d) {
                                    qxt16[((d >> 4) * nt + r) * 16u + (d & 15u)] = qr16[d];
                                }
                            }
                        }
                    }
                }
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    auto *ml = (float *)(ml_buf + hl * 4u * bq_step * 4u);
                    for (uint32_t r = 0u; r < bq; ++r) { ml[r] = -1.0e30f; ml[bq_step + r] = 0.0f; }
                }
                if (!use_hw_sfpu) {
                    for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                        auto *oa = (float *)(o_acc_buf + hl * bq_step * d_pad * 4u);
                        for (uint32_t r = 0u; r < bq; ++r) {
                            for (uint32_t d = 0u; d < d_pad; ++d) oa[r * d_pad + d] = 0.0f;
                        }
                    }
                }
            }
        } else if (has_work && my_hc > 0u) {
            const uint32_t hc_row_bytes = my_hc * dh * 2u;
            const bool direct_q_dma =
                (q_rps == 1u) && (d_even_q >= 2u) && (nt * q_stride <= q_mcast_cap) &&
                ((q_stride & 15u) == 0u) && (q_stride <= 65520u);
            const bool compact_q_tilize =
                (!direct_q_dma) && (d_even_q >= 2u) && (nt * hc_row_bytes <= q_mcast_cap) &&
                ((hc_row_bytes & 15u) == 0u) && (hc_row_bytes <= 65520u);
            if (direct_q_dma || compact_q_tilize) {
                const uint32_t q_buf_stride = direct_q_dma ? q_stride : hc_row_bytes;
                if (direct_q_dma) {
                    // Zero-copy 8-channel 16-deep pipelined DRAM->L1 batch DMA straight into dead o_acc_buf!
                    if (q_lo < 65536u && bq <= 65535u) {
                        const uint32_t qseq = ncrisc_issue4(
                            AT_NCRISC_CMD_DRAM_READ_T3_BATCH, (q_lo & 0xFFFFu) | (bq << 16),
                            lyr.in_dram_base, o_acc_buf, q_stride);
                        ncrisc_wait(qseq);
                    } else {
                        for (uint32_t r = 0u; r < bq; ++r) {
                            tier3_read_stripe(c, lyr.in_dram_base, q_stride, q_lo + r, o_acc_buf + r * q_stride);
                        }
                    }
                } else {
                    uint32_t cached_qs = 0xFFFFFFFFu;
                    const uint32_t head_off_b = my_h0 * dh * 2u;
                    const uint32_t nw = hc_row_bytes >> 2;
                    for (uint32_t r = 0u; r < bq; ++r) {
                        const uint32_t qi = q_lo + r;
                        const uint32_t sq = qi / q_rps;
                        const uint32_t lrq = qi - sq * q_rps;
                        if (sq != cached_qs) {
                            tier3_read_stripe(c, lyr.in_dram_base, q_stride, sq, t3_in_addr);
                            cached_qs = sq;
                        }
                        const auto *s32 = (const uint32_t *)(t3_in_addr + lrq * q_row_bytes + head_off_b);
                        auto *d32 = (uint32_t *)(o_acc_buf + r * hc_row_bytes);
                        for (uint32_t w = 0u; w < nw; ++w) d32[w] = s32[w];
                    }
                }
                if (bq < nt) {
                    auto *z32 = (uint32_t *)(o_acc_buf + bq * q_buf_stride);
                    const uint32_t zw = ((nt - bq) * q_buf_stride) >> 2;
                    for (uint32_t w = 0u; w < zw; ++w) z32[w] = 0u;
                }
                FENCE_L1();
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    const uint32_t qh = my_h0 + hl;
                    const uint32_t h_off = (direct_q_dma ? qh : hl) * dh * 2u;
                    const uint32_t q_dst_base = q_local_buf + hl * q_head_stride;
                    run_tilize_local(o_acc_buf + h_off, q_dst_base, q_buf_stride, d_even_q, nt);
                    if (d_even_q < dh_kt) {
                        auto *qxt32 = (uint32_t *)q_dst_base;
                        const uint32_t z0 = d_even_q * nt * 8u, z1 = dh_kt * nt * 8u;
                        for (uint32_t w = z0; w < z1; ++w) qxt32[w] = 0u;
                        const uint32_t d0 = d_even_q << 4;
                        if (d0 < dh) {
                            auto *qxt16 = (uint16_t *)q_dst_base;
                            for (uint32_t r = 0u; r < bq; ++r) {
                                const auto *qr16 = (const uint16_t *)(o_acc_buf + r * q_buf_stride + h_off);
                                for (uint32_t d = d0; d < dh; ++d) {
                                    qxt16[((d >> 4) * nt + r) * 16u + (d & 15u)] = qr16[d];
                                }
                            }
                        }
                    }
                }
            } else {
                const uint32_t d_full_t = dh >> 4;
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    auto *qxt32 = (uint32_t *)(q_local_buf + hl * q_head_stride);
                    const uint32_t qz = dh_kt * nt * 8u;
                    for (uint32_t w = 0u; w < qz; ++w) qxt32[w] = 0u;
                }
                uint32_t cached_qs = 0xFFFFFFFFu;
                for (uint32_t r = 0u; r < bq; ++r) {
                    const uint32_t qi = q_lo + r;
                    const uint32_t sq = qi / q_rps;
                    const uint32_t lrq = qi - sq * q_rps;
                    if (sq != cached_qs) {
                        tier3_read_stripe(c, lyr.in_dram_base, q_stride, sq, t3_in_addr);
                        cached_qs = sq;
                    }
                    for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                        const uint32_t qh = my_h0 + hl;
                        const uint32_t q_dst_base = q_local_buf + hl * q_head_stride;
                        const auto *qr16 = (const uint16_t *)(t3_in_addr + (lrq * q_row_elems + qh * dh) * 2u);
                        const auto *qr32 = reinterpret_cast<const uint32_t *>(qr16);
                        auto *qxt32 = (uint32_t *)q_dst_base;
                        for (uint32_t dt = 0u; dt < d_full_t; ++dt) {
                            uint32_t *df = qxt32 + (dt * nt + r) * 8u;
                            const uint32_t *sf = qr32 + dt * 8u;
                            df[0] = sf[0]; df[1] = sf[1]; df[2] = sf[2]; df[3] = sf[3];
                            df[4] = sf[4]; df[5] = sf[5]; df[6] = sf[6]; df[7] = sf[7];
                        }
                        if ((dh & 15u) != 0u) {
                            auto *qxt16 = (uint16_t *)q_dst_base;
                            for (uint32_t d = d_full_t << 4; d < dh; ++d) {
                                qxt16[((d >> 4) * nt + r) * 16u + (d & 15u)] = qr16[d];
                            }
                        }
                    }
                }
            }
            for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                auto *ml = (float *)(ml_buf + hl * 4u * bq_step * 4u);
                for (uint32_t r = 0u; r < bq; ++r) {
                    ml[r] = -1.0e30f;
                    ml[bq_step + r] = 0.0f;
                }
                if (!use_hw_sfpu) {
                    auto *oa = (float *)(o_acc_buf + hl * bq_step * d_pad * 4u);
                    for (uint32_t r = 0u; r < bq; ++r) {
                        for (uint32_t d = 0u; d < d_pad; ++d) oa[r * d_pad + d] = 0.0f;
                    }
                }
            }
        }

        const uint32_t wave_q0 = qb_wave * bq_step;
        const uint32_t wave_q1 =
            ((qb_wave + active_qb) * bq_step < seq_q) ? ((qb_wave + active_qb) * bq_step) : seq_q;
        const uint32_t wave_kv_lim = causal ? ((wave_q1 < seq_kv) ? wave_q1 : seq_kv) : seq_kv;
        uint32_t max_pv_strips = (nt > 0u) ? (AT_MODEL_STRIP_OUT_BYTES / (nt * 64u)) : 1u;
        if (max_pv_strips == 0u) max_pv_strips = 1u;

        // 2. Stream K and V in 64-row broadcast blocks (with 10x12 row-split / 5x24 pair-split / 2x quad FlashDecoding).
        const uint32_t n_kv_blks = (wave_kv_lim + 63u) >> 6;
        const uint32_t mid_blk = kv_split2 ? (n_kv_blks >> 1) : 0u;
        const uint32_t mid_kv = mid_blk << 6;
        const uint32_t bi_start = is_grp_split ? ((my_split < kv_splits) ? ((my_split * n_kv_blks) / kv_splits) : 0u) : 0u;
        const uint32_t bi_end = is_grp_split
                                    ? ((my_split < kv_splits) ? (((my_split + 1u) * n_kv_blks) / kv_splits) : 0u)
                                    : (kv_split2 ? (n_kv_blks - mid_blk) : n_kv_blks);
        for (uint32_t bi = bi_start; bi < bi_end; ++bi) {
            uint32_t kb = 0u, k_valid = 0u, cur_k_buf = kv_mcast_buf, cur_v_buf = v_mcast_buf;
            if (kv_split2) {
                const uint32_t kb0 = bi << 6;
                const uint32_t v0 = (kb0 < mid_kv) ? ((mid_kv - kb0 < 64u) ? (mid_kv - kb0) : 64u) : 0u;
                const uint32_t kb1 = mid_kv + (bi << 6);
                const uint32_t v1 = (kb1 < wave_kv_lim) ? ((wave_kv_lim - kb1 < 64u) ? (wave_kv_lim - kb1) : 64u) : 0u;
                mcast_kv_quad(kb0, v0, kb1, v1);
                if (my_split == 0u) {
                    kb = kb0; k_valid = v0; cur_k_buf = kv_mcast_buf; cur_v_buf = v_mcast_buf;
                } else {
                    kb = kb1; k_valid = v1; cur_k_buf = k1_mcast_buf; cur_v_buf = v1_mcast_buf;
                }
            } else {
                kb = bi << 6;
                k_valid = (wave_kv_lim - kb < 64u) ? (wave_kv_lim - kb) : 64u;
                if (kv_head_local) {
                    mcast_kv_head_local(kb, k_valid, grp_base_cur, qb_wave, active_qb,
                                        has_work && (my_qb_rel == 0u) && (my_hc > 0u), my_hg, my_kvh0, my_kvh1);
                } else if (kv_pair_mcast) {
                    mcast_kv_pair(kb, k_valid);
                } else {
                    mcast_kv_block(lyr.src1_dram_base, k_stride, k_rps, kv_mcast_buf, kb, k_valid);
                }
            }
            const bool is_first_blk = (bi == bi_start);
            const uint32_t k_strips = (k_valid + 15u) >> 4;
            const bool tile_needs_kb = (k_valid > 0u) && has_work && my_hc > 0u && ((!causal) || (q_hi > kb));

            // 2b. Q_h @ K_h^T + online softmax (HW 32-lane SFPU + direct HW BF16 P_blk when full_unmasked).
            if (tile_needs_kb) {
                const bool full_unmasked =
                    use_hw_sfpu && (k_valid == 64u || (!causal && (k_valid & 15u) == 0u)) &&
                    (!causal || (kb + 64u <= q_lo));
                const uint32_t ml_aux_addr = AT_MODEL_STRIP_OUT_ADDR;
                uint32_t prev_kvh = 0xFFFFFFFFu;
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    const uint32_t qh = my_h0 + hl;
                    const uint32_t kvh = (qh * hkv) / hq;

                    // Pack K_kvh from cur_k_buf -> kv_w_addr (reused across GQA/MQA heads!).
                    if (kvh != prev_kvh) {
                        if (kv_head_local) {
                            t3_fa_pack_k_head(kv_mcast_buf + (kvh - my_kvh0) * 2u * head_blk_sz,
                                              kv_w_addr, k_valid, k_strips, dh, 0u, dh, dh_kt);
                        } else {
                            t3_fa_pack_k_head(cur_k_buf, kv_w_addr, k_valid, k_strips, kv_row_elems, kvh, dh, dh_kt);
                        }
                        prev_kvh = kvh;
                    }
                    FENCE_L1();

                    const uint32_t p_addr = p_local_buf + hl * 4u * bq_step * 16u * 2u;
                    auto *p_xt32 = (uint32_t *)p_addr;
                    auto *ml = (float *)(ml_buf + hl * 4u * bq_step * 4u);

                    AuturboStripDesc sd_qk{};
                    sd_qk.x_addr = q_local_buf + hl * q_head_stride;
                    sd_qk.w_base = kv_w_addr;
                    sd_qk.out_addr = full_unmasked ? p_addr : AT_MODEL_STRIP_OUT_ADDR;
                    sd_qk.w_strip_bytes = dh_kt * 512u;
                    sd_qk.n_strips = k_strips;
                    sd_qk.k_tiles = dh_kt;
                    sd_qk.nt = nt;
                    sd_qk.phases = 2u;
                    sd_qk.w_format = AT_FMT_BF16;
                    sd_qk.sfpu_act = AT_ACT_NONE;
                    sd_qk.sfpu_scale_bits = full_unmasked ? scale_bits : 0u;
                    sd_qk.aux_out_addr = full_unmasked ? ml_aux_addr : 0u;
                    sd_qk.mode = full_unmasked ? AT_STRIP_MODE_ATTN_QK : AT_STRIP_MODE_STD;
                    sd_qk.out_format = full_unmasked ? AT_FMT_BF16 : AT_FMT_FP32;
                    run_strip_local(sd_qk);

                    const auto *s_f32 = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                    const bool hw_masked_softmax =
                        use_hw_sfpu && (!full_unmasked) && (!causal || q_lo >= kb);
                    if (full_unmasked || hw_masked_softmax) {
                        if (hw_masked_softmax) {
                            // Stamp -1e20f into masked/tail lanes via 4-CPU mode 6u, then HW 32-lane SFPU softmax!
                            AtT3FaDesc sm_d{};
                            sm_d.src_addr = AT_MODEL_STRIP_OUT_ADDR;
                            sm_d.dst_addr = k_strips * 16u;
                            sm_d.mode = 6u;
                            sm_d.p0 = bq;
                            sm_d.p2 = nt;
                            sm_d.p3 = q_lo;
                            sm_d.p4 = kb;
                            sm_d.p5 = (seq_kv & 0x3FFFFFFFu) | (causal ? 0x80000000u : 0u);
                            at_t3_run_fa_work(sm_d);
                            FENCE_L1();
                            run_softmax_local(AT_MODEL_STRIP_OUT_ADDR, p_addr, ml_aux_addr, k_strips, nt, scale_bits);
                        }
                        for (uint32_t s = k_strips; s < 4u; ++s) {
                            for (uint32_t r = 0u; r < bq; ++r) {
                                uint32_t *dr = p_xt32 + (s * nt + r) * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) dr[w] = 0u;
                            }
                        }
                        AtT3FaDesc md{};
                        md.src_addr = ml_aux_addr;
                        md.dst_addr = uint32_t(uintptr_t(ml));
                        md.aux_addr = (my_hc == 1u && !is_first_blk) ? ab_buf_local : 0u;
                        md.mode = 9u;
                        md.p0 = bq;
                        md.p1 = bq_step;
                        md.p2 = nt;
                        md.p3 = is_first_blk ? 1u : 0u;
                        at_t3_run_fa_work(md);
                    } else {
                        const uint32_t pz = 4u * nt * 8u;
                        for (uint32_t w = 0u; w < pz; ++w) p_xt32[w] = 0u;
                        auto *p_xt16 = (uint16_t *)p_addr;
                        for (uint32_t r = 0u; r < bq; ++r) {
                            const uint32_t qi = q_lo + r;
                            const uint32_t lim = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
                            const uint32_t vk = (lim > kb) ? ((lim - kb < 64u) ? (lim - kb) : 64u) : 0u;
                            if (vk == 0u) {
                                ml[2u * bq_step + r] = 1.0f;
                                ml[3u * bq_step + r] = 0.0f;
                                continue;
                            }
                            float mb = -1.0e30f;
                            for (uint32_t ci = 0u; ci < vk; ++ci) {
                                const float sc = q4_mul(s_f32[((ci >> 4) * nt + r) * 16u + (ci & 15u)], scale);
                                s_row[ci] = sc;
                                if (sc > mb) mb = sc;
                            }
                            float lb = 0.0f;
                            for (uint32_t ci = 0u; ci < vk; ++ci) {
                                const float pv = q4_exp(q4_sub(s_row[ci], mb));
                                lb = q4_add(lb, pv);
                                p_xt16[((ci >> 4) * nt + r) * 16u + (ci & 15u)] = at_pack_bf16(pv);
                            }
                            if (is_first_blk) {
                                ml[r] = mb;
                                ml[bq_step + r] = lb;
                                ml[2u * bq_step + r] = 0.0f;
                                ml[3u * bq_step + r] = 1.0f;
                            } else {
                                const float m_old = ml[r];
                                const float m_new = (mb > m_old) ? mb : m_old;
                                const float alpha = q4_exp(q4_sub(m_old, m_new));
                                const float beta = q4_exp(q4_sub(mb, m_new));
                                ml[bq_step + r] = q4_fma(ml[bq_step + r], alpha, q4_mul(lb, beta));
                                ml[r] = m_new;
                                ml[2u * bq_step + r] = alpha;
                                ml[3u * bq_step + r] = beta;
                            }
                        }
                    }
                }
            }

            // 2c. Broadcast V[kb..kb+k_valid) once to all active tiles (skipped when fused above!).
            if (!kv_pair_mcast) {
                mcast_kv_block(lyr.src2_dram_base, v_stride, v_rps, v_mcast_buf, kb, k_valid);
            }

            // 2d. P_h @ V_h + online FlashAttention merge (HW 32-lane SFPU AXPBY when use_hw_sfpu!).
            if (tile_needs_kb) {
                uint32_t prev_kvh = 0xFFFFFFFFu;
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    const uint32_t qh = my_h0 + hl;
                    const uint32_t kvh = (qh * hkv) / hq;
                    if (kvh != prev_kvh) {
                        if (kv_head_local) {
                            t3_fa_pack_v_head(kv_mcast_buf + (kvh - my_kvh0) * 2u * head_blk_sz + head_blk_sz,
                                              kv_w_addr, k_valid, d_strips, dh, 0u, dh);
                        } else {
                            t3_fa_pack_v_head(cur_v_buf, kv_w_addr, k_valid, d_strips, kv_row_elems, kvh, dh);
                        }
                        prev_kvh = kvh;
                    }
                    FENCE_L1();

                    const uint32_t p_addr = p_local_buf + hl * 4u * bq_step * 16u * 2u;
                    const auto *ml = (const float *)(ml_buf + hl * 4u * bq_step * 4u);
                    const uint32_t oa_a = o_acc_buf + hl * bq_step * d_pad * 4u;
                    if (use_hw_sfpu) {
                        if (is_first_blk) {
                            // First KV block: P @ V packs ALL d_strips directly into strip-major o_acc (0 merge cycles!).
                            AuturboStripDesc sd_pv{};
                            sd_pv.x_addr = p_addr;
                            sd_pv.w_base = kv_w_addr;
                            sd_pv.out_addr = oa_a;
                            sd_pv.w_strip_bytes = 4u * 512u;
                            sd_pv.n_strips = d_strips;
                            sd_pv.k_tiles = 4u;
                            sd_pv.nt = nt;
                            sd_pv.phases = 2u;
                            sd_pv.w_format = AT_FMT_BF16;
                            sd_pv.sfpu_act = AT_ACT_NONE;
                            sd_pv.mode = AT_STRIP_MODE_STD;
                            sd_pv.out_format = AT_FMT_FP32;
                            run_strip_local(sd_pv);
                        } else {
                            // ab_buf_local is already 4-CPU pre-filled by mode 9u when my_hc == 1u!
                            if (my_hc > 1u) {
                                auto *ab_a = (uint32_t *)ab_buf_local;
                                auto *ab_b = (uint32_t *)(ab_buf_local + nt * 64u);
                                for (uint32_t r = 0u; r < nt; ++r) {
                                    const uint32_t va = (r < bq) ? q4_bits(ml[2u * bq_step + r]) : 0u;
                                    const uint32_t vb = (r < bq) ? q4_bits(ml[3u * bq_step + r]) : 0u;
                                    uint32_t *ra = ab_a + r * 16u;
                                    uint32_t *rb = ab_b + r * 16u;
                                    for (uint32_t i = 0u; i < 16u; ++i) { ra[i] = va; rb[i] = vb; }
                                }
                            }
                            FENCE_L1();
                            for (uint32_t ds0 = 0u; ds0 < d_strips; ds0 += max_pv_strips) {
                                const uint32_t ds_cnt =
                                    (d_strips - ds0 < max_pv_strips) ? (d_strips - ds0) : max_pv_strips;
                                AuturboStripDesc sd_pv{};
                                sd_pv.x_addr = p_addr;
                                sd_pv.w_base = kv_w_addr + ds0 * 4u * 512u;
                                sd_pv.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                                sd_pv.w_strip_bytes = 4u * 512u;
                                sd_pv.n_strips = ds_cnt;
                                sd_pv.k_tiles = 4u;
                                sd_pv.nt = nt;
                                sd_pv.phases = 2u;
                                sd_pv.w_format = AT_FMT_BF16;
                                sd_pv.sfpu_act = AT_ACT_NONE;
                                sd_pv.mode = AT_STRIP_MODE_STD;
                                sd_pv.out_format = AT_FMT_FP32;
                                run_strip_local(sd_pv);
                                run_axpby_local(oa_a + ds0 * nt * 64u, AT_MODEL_STRIP_OUT_ADDR, ab_buf_local,
                                                oa_a + ds0 * nt * 64u, ds_cnt, nt, false);
                            }
                        }
                    } else {
                        auto *oa = (float *)oa_a;
                        for (uint32_t ds0 = 0u; ds0 < d_strips; ds0 += max_pv_strips) {
                            const uint32_t ds_cnt =
                                (d_strips - ds0 < max_pv_strips) ? (d_strips - ds0) : max_pv_strips;
                            AuturboStripDesc sd_pv{};
                            sd_pv.x_addr = p_addr;
                            sd_pv.w_base = kv_w_addr + ds0 * 4u * 512u;
                            sd_pv.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                            sd_pv.w_strip_bytes = 4u * 512u;
                            sd_pv.n_strips = ds_cnt;
                            sd_pv.k_tiles = 4u;
                            sd_pv.nt = nt;
                            sd_pv.phases = 2u;
                            sd_pv.w_format = AT_FMT_BF16;
                            sd_pv.sfpu_act = AT_ACT_NONE;
                            sd_pv.mode = AT_STRIP_MODE_STD;
                            sd_pv.out_format = AT_FMT_FP32;
                            run_strip_local(sd_pv);
                            const auto *pv_f32 = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                            t3_fa_merge_pv(oa, pv_f32, ml, bq, bq_step, nt, d_pad, dh, ds0, ds_cnt);
                        }
                    }
                }
            }
        }

        // 2e. Binary-tree FlashDecoding reduction across kv_splits (HW 32-lane SFPU AXPBY!).
        if ((AT_MODEL_HAS_FA_GRP_SPLIT != 0u || AT_MODEL_HAS_FA_SPLIT2 != 0u) && kv_splits > 1u) {
            if (is_grp_split) at_sync_active();
            const uint32_t rx_dead_cap = o_acc_buf - kv_mcast_buf;
            const uint32_t rx_buf = (o_acc_sz + ml_sz <= rx_dead_cap) ? kv_mcast_buf : local_stage_addr;
            const uint32_t ab_buf_red = AT_MODEL_STRIP_OUT_ADDR;
            for (uint32_t step = 1u; step < kv_splits; step <<= 1) {
                const uint32_t mask = (step << 1) - 1u;
                const bool is_sender = has_work && my_hc > 0u && my_split < kv_splits && ((my_split & mask) == step);
                const bool is_recver = has_work && my_hc > 0u && ((my_split & mask) == 0u) && (my_split + step < kv_splits);
                if (is_sender) {
                    FENCE_L1();
                    const uint32_t dst_tile = (my_split - step) * split_stride + base_tile;
                    const uint32_t p_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * dst_tile);
                    noc_write_sync(p_coord, rx_buf, o_acc_buf, o_acc_sz);
                    noc_write_sync(p_coord, rx_buf + o_acc_sz, ml_buf, ml_sz);
                }
                at_sync_active();
                if (is_recver) {
                    for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                        auto *ml0 = (float *)(ml_buf + hl * 4u * bq_step * 4u);
                        const auto *ml1 = (const float *)(rx_buf + o_acc_sz + hl * 4u * bq_step * 4u);
                        const uint32_t oa0_a = o_acc_buf + hl * bq_step * d_pad * 4u;
                        const uint32_t oa1_a = rx_buf + hl * bq_step * d_pad * 4u;
                        if (use_hw_sfpu) {
                            if (bq >= 8u) {
                                AtT3FaDesc rd{};
                                rd.src_addr = uint32_t(uintptr_t(ml0));
                                rd.aux_addr = uint32_t(uintptr_t(ml1));
                                rd.dst_addr = ab_buf_red;
                                rd.mode = 13u;
                                rd.p0 = bq;
                                rd.p1 = bq_step;
                                rd.p2 = nt;
                                rd.p6 = 0u;
                                at_t3_run_fa_work(rd);
                            } else {
                                auto *ab_a = (uint32_t *)ab_buf_red;
                                auto *ab_b = (uint32_t *)(ab_buf_red + nt * 64u);
                                for (uint32_t r = 0u; r < nt; ++r) {
                                    uint32_t a0_b = 0u, a1_b = 0u;
                                    if (r < bq) {
                                        const float m0 = ml0[r], m1 = ml1[r];
                                        const float m_new = (m1 > m0) ? m1 : m0;
                                        const float a0 = q4_exp(q4_sub(m0, m_new));
                                        const float a1 = q4_exp(q4_sub(m1, m_new));
                                        ml0[r] = m_new;
                                        ml0[bq_step + r] = q4_fma(ml0[bq_step + r], a0, q4_mul(ml1[bq_step + r], a1));
                                        a0_b = q4_bits(a0);
                                        a1_b = q4_bits(a1);
                                    }
                                    uint32_t *ra = ab_a + r * 16u;
                                    uint32_t *rb = ab_b + r * 16u;
                                    for (uint32_t i = 0u; i < 16u; ++i) { ra[i] = a0_b; rb[i] = a1_b; }
                                }
                            }
                            FENCE_L1();
                            run_axpby_local(oa0_a, oa1_a, ab_buf_red, oa0_a, d_strips, nt, false);
                        } else {
                            auto *oa0 = (float *)oa0_a;
                            const auto *oa1 = (const float *)oa1_a;
                            for (uint32_t r = 0u; r < bq; ++r) {
                                const float m0 = ml0[r], m1 = ml1[r];
                                const float m_new = (m1 > m0) ? m1 : m0;
                                const float a0 = q4_exp(q4_sub(m0, m_new));
                                const float a1 = q4_exp(q4_sub(m1, m_new));
                                ml0[r] = m_new;
                                ml0[bq_step + r] = q4_fma(ml0[bq_step + r], a0, q4_mul(ml1[bq_step + r], a1));
                                float *o0r = oa0 + r * d_pad;
                                const float *o1r = oa1 + r * d_pad;
                                for (uint32_t d = 0u; d < dh; ++d) {
                                    o0r[d] = q4_fma(o0r[d], a0, q4_mul(o1r[d], a1));
                                }
                            }
                        }
                    }
                }
                if ((step << 1) < kv_splits) at_sync_active();
            }
        }

        // 3. Hardware 32-lane SFPU O-normalize + HW BF16 PACR into dead q_local_buf, then pure NoC scatter!
        const bool out_owner = has_work && (my_split == 0u) && my_hc > 0u;
        const uint32_t wave_os0 = wave_q0 / out_rps;
        const uint32_t wave_os1 = ((wave_q1 - 1u) / out_rps) + 1u;
        const uint32_t head_slice_bytes = my_hc * dh * 2u;
        const uint32_t o_bf16_buf = q_local_buf;
        if (out_owner) {
            if (use_hw_sfpu) {
                uint32_t bf_step = (nt > 0u) ? (AT_MODEL_STRIP_OUT_BYTES / (nt * 32u)) : 1u;
                if (bf_step == 0u) bf_step = 1u;
                for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                    const auto *ml = (const float *)(ml_buf + hl * 4u * bq_step * 4u);
                    auto *ab_a = (uint32_t *)ab_buf_local;
                    for (uint32_t r = 0u; r < nt; ++r) {
                        const float inv_l = (r < bq && ml[bq_step + r] > 0.0f) ? q4_recip(ml[bq_step + r]) : 0.0f;
                        const uint32_t iv = q4_bits(inv_l);
                        uint32_t *ra = ab_a + r * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) ra[i] = iv;
                    }
                    FENCE_L1();
                    const uint32_t oa_a = o_acc_buf + hl * bq_step * d_pad * 4u;
                    for (uint32_t ds0 = 0u; ds0 < d_strips; ds0 += bf_step) {
                        const uint32_t ds_cnt = (d_strips - ds0 < bf_step) ? (d_strips - ds0) : bf_step;
                        run_axpby_local(oa_a + ds0 * nt * 64u, 0u, ab_buf_local, AT_MODEL_STRIP_OUT_ADDR,
                                        ds_cnt, nt, true);
                        const uint32_t d_start = ds0 * 16u;
                        const uint32_t col_cnt_ds = (d_start + ds_cnt * 16u <= dh) ? (ds_cnt * 16u) : (dh - d_start);
                        if (bq >= 8u) {
                            AtT3FaDesc cd{};
                            cd.src_addr = AT_MODEL_STRIP_OUT_ADDR;
                            cd.dst_addr = o_bf16_buf;
                            cd.mode = 13u;
                            cd.p0 = bq;
                            cd.p1 = nt;
                            cd.p2 = ds_cnt;
                            cd.p3 = col_cnt_ds;
                            cd.p4 = head_slice_bytes;
                            cd.p5 = (hl * dh + d_start) * 2u;
                            cd.p6 = 1u;
                            at_t3_run_fa_work(cd);
                        } else {
                            const auto *sb16 = (const uint16_t *)AT_MODEL_STRIP_OUT_ADDR;
                            for (uint32_t r = 0u; r < bq; ++r) {
                                auto *dst_h = (uint16_t *)(o_bf16_buf + r * head_slice_bytes) + hl * dh;
                                for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
                                    const uint32_t d_base = (ds0 + ds) * 16u;
                                    const uint32_t dv = (d_base + 16u <= dh) ? 16u : (dh - d_base);
                                    const uint16_t *sr = sb16 + (ds * nt + r) * 16u;
                                    for (uint32_t i = 0u; i < dv; ++i) dst_h[d_base + i] = sr[i];
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint32_t r = 0u; r < bq; ++r) {
                    auto *out16 = (uint16_t *)(o_bf16_buf + r * head_slice_bytes);
                    for (uint32_t hl = 0u; hl < my_hc; ++hl) {
                        const auto *ml = (const float *)(ml_buf + hl * 4u * bq_step * 4u);
                        const auto *oa = (const float *)(o_acc_buf + hl * bq_step * d_pad * 4u);
                        const float inv_l = (ml[bq_step + r] > 0.0f) ? q4_recip(ml[bq_step + r]) : 0.0f;
                        const float *oar = oa + r * d_pad;
                        uint16_t *o_h = out16 + hl * dh;
                        for (uint32_t d = 0u; d < dh; ++d) o_h[d] = at_bh_pack_bf16(q4_mul(oar[d], inv_l));
                    }
                }
            }
            FENCE_L1();
        }
        const uint32_t dead_kv_cap = (q_local_buf > kv_mcast_buf) ? (q_local_buf - kv_mcast_buf) : 0u;
        const uint32_t dead_tail_cap = (w_buf_base + w_buf_cap > o_acc_buf) ? (w_buf_base + w_buf_cap - o_acc_buf) : 0u;
        const uint32_t fa_out_cap = (dead_tail_cap > dead_kv_cap) ? dead_tail_cap : dead_kv_cap;
        const uint32_t fa_out_base = (dead_tail_cap > dead_kv_cap) ? o_acc_buf : kv_mcast_buf;
        const uint32_t fa_out_slots =
            (fa_out_cap >= 2u * out_stride && out_stride > 0u) ? (fa_out_cap / out_stride) : 1u;
        const uint32_t fa_out_buf = (fa_out_slots > 1u) ? fa_out_base : t3_out_addr;
        const uint32_t os_step = active * fa_out_slots;
        if (fa_out_slots > 1u && active > 1u) at_sync_active();
        for (uint32_t os_b = wave_os0; os_b < wave_os1; os_b += os_step) {
            const uint32_t os_n = (wave_os1 - os_b < os_step) ? (wave_os1 - os_b) : os_step;
            const uint32_t b_r0 = os_b * out_rps;
            const uint32_t b_r1 = ((os_b + os_n) * out_rps < seq_q) ? ((os_b + os_n) * out_rps) : seq_q;
            if (out_owner && q_hi > b_r0 && q_lo < b_r1) {
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t r = 0u; r < bq; ++r) {
                    const uint32_t qi = q_lo + r;
                    if (qi < b_r0 || qi >= b_r1) continue;
                    const uint32_t os_abs = qi / out_rps;
                    const uint32_t lr = qi - os_abs * out_rps;
                    const uint32_t rel_os = os_abs - os_b;
                    const uint32_t owner = (fa_out_slots > 1u) ? (rel_os % active) : rel_os;
                    const uint32_t slot_i = (fa_out_slots > 1u) ? (rel_os / active) : 0u;
                    const uint32_t dst_a =
                        fa_out_buf + slot_i * out_stride + (lr * q_row_elems + my_h0 * dh) * 2u;
                    const uint32_t src_a = o_bf16_buf + r * head_slice_bytes;
                    if (tile == owner) {
                        exp_acks += noc_write_async(c->my_coord, dst_a, src_a, head_slice_bytes);
                    } else {
                        const uint32_t owner_coord = PHYS_RD32(AT_COORDS_ADDR + 4u * owner);
                        exp_acks += noc_write_async(owner_coord, dst_a, src_a, head_slice_bytes);
                    }
                }
                if (exp_acks > 0u) {
                    AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
            }
            if (tile < os_n) FENCE_L1();
            at_sync_active();
            {
                const uint32_t wb_base = noc_write_acks();
                uint32_t wb_exp = 0u;
                for (uint32_t slot_i = 0u, rel = tile; rel < os_n; ++slot_i, rel += active) {
                    const uint32_t os_abs = os_b + rel;
                    const uint32_t h0 = os_abs * out_rps;
                    const uint32_t h1 = (h0 + out_rps < seq_q) ? (h0 + out_rps) : seq_q;
                    const uint32_t s_buf = fa_out_buf + slot_i * out_stride;
                    tier3_zero_tail(s_buf, (h1 - h0) * out_row_bytes, out_stride);
                    wb_exp += tier3_write_stripe_async(c, lyr.out_dram_base, out_stride, os_abs, s_buf);
                }
                if (wb_exp > 0u) {
                    AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
            }
            at_sync_active();
        }
    }
    return true;
}

// Model-agnostic Tier-3 FlashAttention (Self & Cross, MHA/GQA/MQA, arbitrary head_dim, causal/bidir).
// Uses Tensix FPU BF16 strip matmul (Q@K^T and P@V) whenever dh <= 256 && seq_kv >= 16, with scalar fallback.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_flash_attn_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    if (run_flash_attn_tier3_mcast(tile, active, c, lyr, local_stage_addr)) {
        return true;
    }
    if constexpr (AT_MODEL_ALL_FA_MCAST != 0u) {
        return false;
    }
    const uint32_t seq_q = lyr.m_logical;
    const uint32_t seq_kv = (lyr.src1_rows > 0u)
                                ? lyr.src1_rows
                                : ((lyr.k_logical > 0u) ? lyr.k_logical
                                                        : ((lyr.im2col_h_in > 0u) ? lyr.im2col_h_in : lyr.m_logical));
    const uint32_t hq = lyr.num_q_heads ? lyr.num_q_heads : 1u;
    const uint32_t hkv = lyr.num_kv_heads ? lyr.num_kv_heads : hq;
    const uint32_t dh = lyr.head_dim ? lyr.head_dim : (lyr.n_logical / hq);
    const uint32_t q_row_elems = hq * dh;
    const uint32_t kv_row_elems = hkv * dh;
    const bool causal = (AT_MODEL_HAS_FA_CAUSAL != 0u) && (lyr.causal != 0u);
    const float scale = lyr.attn_scale;

    const bool q_dram = (lyr.in_in_dram != 0u);
    const bool k_dram = (lyr.src1_in_dram != 0u);
    const bool v_dram = (lyr.src2_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t q_rps = (q_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t q_stride = q_dram ? lyr.in_row_stride() : 0u;
    const uint32_t k_rps = (k_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t k_stride = k_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t v_rps = (v_dram && lyr.src2_rows_per_stripe > 0u) ? lyr.src2_rows_per_stripe : 1u;
    const uint32_t v_stride = v_dram ? lyr.src2_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = q_row_elems * 2u;
    const uint32_t num_out_stripes = out_dram ? ((seq_q + out_rps - 1u) / out_rps) : seq_q;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const uint32_t dh_kt = ((dh + 63u) / 64u) * 4u;
    const uint32_t d_strips = (dh + 15u) >> 4;
    const uint32_t d_pad = d_strips << 4;
    const bool fpu_ok = (dh > 0u) && (dh <= 256u) && (seq_kv >= 16u) &&
                        (AT_MODEL_X_TILED_BYTES >= dh_kt * 8u * 32u) &&
                        (AT_MODEL_STRIP_OUT_BYTES >= 4u * 8u * 64u);
    const uint32_t so_need_fb = (lyr.attn_fpu != 0u && AT_MODEL_STRIP_OUT_BYTES >= 6u * 8u * 64u) ? 6u : 4u;
    uint32_t bq_cap = 16u;
    if (16u * d_pad * 4u > 12u * 1024u || dh_kt * 16u * 32u > AT_MODEL_X_TILED_BYTES ||
        so_need_fb * 16u * 64u > AT_MODEL_STRIP_OUT_BYTES) {
        bq_cap = 8u;
    }

    if constexpr (AT_MODEL_ACTIVE_TILES <= 8u || AT_MODEL_L1_OP_MASK != 0u) {
    if (fpu_ok) {
        uint32_t need_in = q_stride;
        if (k_stride > need_in) need_in = k_stride;
        if (v_stride > need_in) need_in = v_stride;
        if (need_in < 2048u) need_in = 2048u;
        uint32_t max_os_batch = 1u;
        uint32_t t3_in_addr = AT_MODEL_TIER3_IN_ADDR;
        uint32_t t3_out_addr = AT_MODEL_TIER3_OUT_ADDR;
        if constexpr (AT_MODEL_TIER3_SPLIT_BUF != 0u) {
            if (out_dram && out_stride > 0u) {
                const uint32_t avail_out =
                    (AT_MODEL_TIER3_BUF_BYTES > need_in) ? (AT_MODEL_TIER3_BUF_BYTES - need_in) : out_stride;
                max_os_batch = avail_out / out_stride;
                const uint32_t rps_cap = (out_rps <= bq_cap) ? (bq_cap / out_rps) : 1u;
                if (max_os_batch > rps_cap) max_os_batch = rps_cap;
                if (max_os_batch == 0u) max_os_batch = 1u;
                t3_out_addr = AT_MODEL_TIER3_BUF_ADDR + AT_MODEL_TIER3_BUF_BYTES - max_os_batch * out_stride;
            } else {
                t3_out_addr = AT_MODEL_TIER3_BUF_ADDR + AT_MODEL_TIER3_BUF_BYTES;
            }
            t3_in_addr = AT_MODEL_TIER3_BUF_ADDR;
        }

        const uint32_t kv_w_addr = local_stage_addr;
        const uint32_t p_xt_addr = local_stage_addr + 32768u;
        const uint32_t o_acc_addr = local_stage_addr + 34816u;
        auto *o_acc = (float *)o_acc_addr;
        float m_acc[16];
        float l_acc[16];
        float s_row[64];

        uint32_t os = s0;
        while (os < s1) {
            const uint32_t n_os =
                out_dram ? (((s1 - os < max_os_batch) ? (s1 - os) : max_os_batch))
                         : (((s1 - os < bq_cap) ? (s1 - os) : bq_cap));
            const uint32_t batch_q0 = os * out_rps;
            const uint32_t batch_q1 =
                ((os + n_os) * out_rps < seq_q) ? ((os + n_os) * out_rps) : seq_q;

            if (out_dram) {
                for (uint32_t oi = 0u; oi < n_os; ++oi) {
                    const uint32_t o_s = os + oi;
                    const uint32_t h0 = o_s * out_rps;
                    const uint32_t h1 = (h0 + out_rps < seq_q) ? (h0 + out_rps) : seq_q;
                    tier3_zero_tail(t3_out_addr + oi * out_stride, (h1 - h0) * out_row_bytes, out_stride);
                }
            }

            for (uint32_t q_lo = batch_q0; q_lo < batch_q1; q_lo += bq_cap) {
                const uint32_t q_hi = (q_lo + bq_cap < batch_q1) ? (q_lo + bq_cap) : batch_q1;
                const uint32_t bq = q_hi - q_lo;
                const uint32_t nt = (bq + 7u) & ~7u;
                const uint32_t kv_max = causal ? ((q_hi < seq_kv) ? q_hi : seq_kv) : seq_kv;
                uint32_t max_pv_strips = AT_MODEL_STRIP_OUT_BYTES / (nt * 64u);
                if (max_pv_strips == 0u) max_pv_strips = 1u;

                for (uint32_t qh = 0u; qh < hq; ++qh) {
                    const uint32_t kvh = (qh * hkv) / hq;
                    // 1. Pack Q[q_lo..q_hi, qh*dh..+dh) -> AT_MODEL_X_TILED_ADDR [dh_kt][nt][16] BF16.
                    {
                        auto *qxt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                        const uint32_t qz = dh_kt * nt * 8u;
                        for (uint32_t w = 0u; w < qz; ++w) qxt32[w] = 0u;
                        auto *qxt16 = (uint16_t *)AT_MODEL_X_TILED_ADDR;
                        uint32_t cached_qs = 0xFFFFFFFFu;
                        for (uint32_t r = 0u; r < bq; ++r) {
                            const uint32_t qi = q_lo + r;
                            if (q_dram) {
                                const uint32_t sq = qi / q_rps;
                                const uint32_t lrq = qi - sq * q_rps;
                                if (sq != cached_qs) {
                                    tier3_read_stripe(c, lyr.in_dram_base, q_stride, sq, t3_in_addr);
                                    cached_qs = sq;
                                }
                                const auto *qr16 =
                                    (const uint16_t *)(t3_in_addr + (lrq * q_row_elems + qh * dh) * 2u);
                                for (uint32_t d = 0u; d < dh; ++d) {
                                    qxt16[((d >> 4) * nt + r) * 16u + (d & 15u)] = qr16[d];
                                }
                            } else {
                                const float *qr32 = (const float *)lyr.input_l1_addr + qi * q_row_elems + qh * dh;
                                for (uint32_t d = 0u; d < dh; ++d) {
                                    qxt16[((d >> 4) * nt + r) * 16u + (d & 15u)] = at_pack_bf16(qr32[d]);
                                }
                            }
                        }
                        FENCE_L1();
                    }

                    for (uint32_t r = 0u; r < bq; ++r) {
                        m_acc[r] = -1.0e30f;
                        l_acc[r] = 0.0f;
                        for (uint32_t d = 0u; d < d_pad; ++d) o_acc[r * d_pad + d] = 0.0f;
                    }

                    for (uint32_t kb = 0u; kb < kv_max; kb += 64u) {
                        const uint32_t k_valid = (kv_max - kb < 64u) ? (kv_max - kb) : 64u;
                        const uint32_t k_strips = (k_valid + 15u) >> 4;

                        // 2. Pack K[kb..kb+k_valid, kvh*dh..+dh) transposed into kv_w_addr.
                        {
                            auto *kw32 = (uint32_t *)kv_w_addr;
                            const uint32_t kz = k_strips * dh_kt * 128u;
                            for (uint32_t w = 0u; w < kz; ++w) kw32[w] = 0u;
                            auto *kw16 = (uint16_t *)kv_w_addr;
                            uint32_t cached_ks = 0xFFFFFFFFu;
                            for (uint32_t n = 0u; n < k_valid; ++n) {
                                const uint32_t ki = kb + n;
                                const uint32_t ks = n >> 4;
                                const uint32_t n_loc = n & 15u;
                                if (k_dram) {
                                    const uint32_t sk = ki / k_rps;
                                    const uint32_t lrk = ki - sk * k_rps;
                                    if (sk != cached_ks) {
                                        tier3_read_stripe(c, lyr.src1_dram_base, k_stride, sk, t3_in_addr);
                                        cached_ks = sk;
                                    }
                                    const auto *kr16 =
                                        (const uint16_t *)(t3_in_addr + (lrk * kv_row_elems + kvh * dh) * 2u);
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        kw16[((ks * dh_kt + (d >> 4)) << 8) + ((d & 15u) << 4) + n_loc] = kr16[d];
                                    }
                                } else {
                                    const float *kr32 =
                                        (const float *)lyr.src1_l1_addr + ki * kv_row_elems + kvh * dh;
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        kw16[((ks * dh_kt + (d >> 4)) << 8) + ((d & 15u) << 4) + n_loc] =
                                            at_pack_bf16(kr32[d]);
                                    }
                                }
                            }
                            FENCE_L1();
                        }

                        // 3. FPU Q_blk @ K_blk^T (+ HW 32-lane SFPU softmax when full_unmasked).
                        const bool fb_hw_sfpu =
                            (lyr.attn_fpu != 0u) && (AT_MODEL_STRIP_OUT_BYTES >= 6u * nt * 64u) &&
                            (k_valid == 64u || (!causal && (k_valid & 15u) == 0u)) &&
                            (!causal || (kb + 64u <= q_lo));
                        const uint32_t ml_aux_fb = AT_MODEL_STRIP_OUT_ADDR + 4u * nt * 64u;
                        AuturboStripDesc sd_qk{};
                        sd_qk.x_addr = AT_MODEL_X_TILED_ADDR;
                        sd_qk.w_base = kv_w_addr;
                        sd_qk.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                        sd_qk.w_strip_bytes = dh_kt * 512u;
                        sd_qk.n_strips = k_strips;
                        sd_qk.k_tiles = dh_kt;
                        sd_qk.nt = nt;
                        sd_qk.phases = 2u;
                        sd_qk.w_format = AT_FMT_BF16;
                        sd_qk.sfpu_act = AT_ACT_NONE;
                        sd_qk.sfpu_scale_bits = fb_hw_sfpu ? q4_bits(scale) : 0u;
                        sd_qk.aux_out_addr = fb_hw_sfpu ? ml_aux_fb : 0u;
                        sd_qk.mode = fb_hw_sfpu ? AT_STRIP_MODE_ATTN_QK : AT_STRIP_MODE_STD;
                        sd_qk.out_format = AT_FMT_FP32;
                        run_strip_local(sd_qk);

                        // 4. Online block softmax -> BF16 P_blk in p_xt_addr [4][nt][16].
                        const auto *s_f32 = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                        auto *p_xt16 = (uint16_t *)p_xt_addr;
                        {
                            auto *p_xt32 = (uint32_t *)p_xt_addr;
                            const uint32_t pz = 4u * nt * 8u;
                            for (uint32_t w = 0u; w < pz; ++w) p_xt32[w] = 0u;
                        }
                        float m_blk[16];
                        float l_blk[16];
                        uint32_t r_valid_k[16];
                        if (fb_hw_sfpu) {
                            const auto *ml_hw = (const float *)ml_aux_fb;
                            for (uint32_t s = 0u; s < k_strips; ++s) {
                                for (uint32_t r = 0u; r < bq; ++r) {
                                    const float *sr = s_f32 + (s * nt + r) * 16u;
                                    uint16_t *dr = p_xt16 + (s * nt + r) * 16u;
                                    for (uint32_t i = 0u; i < 16u; ++i) dr[i] = at_pack_bf16(sr[i]);
                                }
                            }
                            for (uint32_t r = 0u; r < bq; ++r) {
                                r_valid_k[r] = k_valid;
                                m_blk[r] = ml_hw[r * 16u];
                                l_blk[r] = ml_hw[(nt + r) * 16u];
                            }
                        } else {
                            for (uint32_t r = 0u; r < bq; ++r) {
                                const uint32_t qi = q_lo + r;
                                const uint32_t lim = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
                                const uint32_t vk = (lim > kb) ? ((lim - kb < 64u) ? (lim - kb) : 64u) : 0u;
                                r_valid_k[r] = vk;
                                if (vk == 0u) {
                                    m_blk[r] = -1.0e30f;
                                    l_blk[r] = 0.0f;
                                    continue;
                                }
                                float mb = -1.0e30f;
                                for (uint32_t ci = 0u; ci < vk; ++ci) {
                                    const float sc = q4_mul(s_f32[((ci >> 4) * nt + r) * 16u + (ci & 15u)], scale);
                                    s_row[ci] = sc;
                                    if (sc > mb) mb = sc;
                                }
                                m_blk[r] = mb;
                                float lb = 0.0f;
                                for (uint32_t ci = 0u; ci < vk; ++ci) {
                                    const float pv = q4_exp(q4_sub(s_row[ci], mb));
                                    lb = q4_add(lb, pv);
                                    p_xt16[((ci >> 4) * nt + r) * 16u + (ci & 15u)] = at_pack_bf16(pv);
                                }
                                l_blk[r] = lb;
                            }
                        }
                        FENCE_L1();

                        // 5. Pack V[kb..kb+k_valid, kvh*dh..+dh) non-transposed into kv_w_addr [d_strips][4][256].
                        {
                            auto *vw32 = (uint32_t *)kv_w_addr;
                            const uint32_t vz = d_strips * 4u * 128u;
                            for (uint32_t w = 0u; w < vz; ++w) vw32[w] = 0u;
                            auto *vw16 = (uint16_t *)kv_w_addr;
                            uint32_t cached_vs = 0xFFFFFFFFu;
                            for (uint32_t k = 0u; k < k_valid; ++k) {
                                const uint32_t ki = kb + k;
                                const uint32_t kt_v = k >> 4;
                                const uint32_t k_loc = k & 15u;
                                if (v_dram) {
                                    const uint32_t sv = ki / v_rps;
                                    const uint32_t lrv = ki - sv * v_rps;
                                    if (sv != cached_vs) {
                                        tier3_read_stripe(c, lyr.src2_dram_base, v_stride, sv, t3_in_addr);
                                        cached_vs = sv;
                                    }
                                    const auto *vr16 =
                                        (const uint16_t *)(t3_in_addr + (lrv * kv_row_elems + kvh * dh) * 2u);
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        vw16[(((d >> 4) * 4u + kt_v) << 8) + (k_loc << 4) + (d & 15u)] = vr16[d];
                                    }
                                } else {
                                    const float *vr32 =
                                        (const float *)lyr.src2_l1_addr + ki * kv_row_elems + kvh * dh;
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        vw16[(((d >> 4) * 4u + kt_v) << 8) + (k_loc << 4) + (d & 15u)] =
                                            at_pack_bf16(vr32[d]);
                                    }
                                }
                            }
                            FENCE_L1();
                        }

                        // 6. FPU P_blk @ V_blk + Online FlashAttention merge (chunked by max_pv_strips).
                        float alpha_r[16];
                        float beta_r[16];
                        for (uint32_t r = 0u; r < bq; ++r) {
                            if (r_valid_k[r] == 0u) {
                                alpha_r[r] = 1.0f;
                                beta_r[r] = 0.0f;
                            } else if (kb == 0u) {
                                m_acc[r] = m_blk[r];
                                l_acc[r] = l_blk[r];
                                alpha_r[r] = 0.0f;
                                beta_r[r] = 1.0f;
                            } else {
                                const float m_old = m_acc[r];
                                const float m_new = (m_blk[r] > m_old) ? m_blk[r] : m_old;
                                const float alpha = q4_exp(q4_sub(m_old, m_new));
                                const float beta = q4_exp(q4_sub(m_blk[r], m_new));
                                l_acc[r] = q4_fma(l_acc[r], alpha, q4_mul(l_blk[r], beta));
                                m_acc[r] = m_new;
                                alpha_r[r] = alpha;
                                beta_r[r] = beta;
                            }
                        }

                        for (uint32_t ds0 = 0u; ds0 < d_strips; ds0 += max_pv_strips) {
                            const uint32_t ds_cnt =
                                (d_strips - ds0 < max_pv_strips) ? (d_strips - ds0) : max_pv_strips;
                            AuturboStripDesc sd_pv{};
                            sd_pv.x_addr = p_xt_addr;
                            sd_pv.w_base = kv_w_addr + ds0 * 4u * 512u;
                            sd_pv.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                            sd_pv.w_strip_bytes = 4u * 512u;
                            sd_pv.n_strips = ds_cnt;
                            sd_pv.k_tiles = 4u;
                            sd_pv.nt = nt;
                            sd_pv.phases = 2u;
                            sd_pv.w_format = AT_FMT_BF16;
                            sd_pv.sfpu_act = AT_ACT_NONE;
                            sd_pv.mode = AT_STRIP_MODE_STD;
                            sd_pv.out_format = AT_FMT_FP32;
                            run_strip_local(sd_pv);

                            const auto *o_blk = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                            for (uint32_t r = 0u; r < bq; ++r) {
                                if (r_valid_k[r] == 0u) continue;
                                const float alpha = alpha_r[r];
                                const float beta = beta_r[r];
                                for (uint32_t ds = 0u; ds < ds_cnt; ++ds) {
                                    const float *sr = o_blk + (ds * nt + r) * 16u;
                                    float *dr = o_acc + r * d_pad + (ds0 + ds) * 16u;
                                    if (kb == 0u) {
                                        for (uint32_t i = 0u; i < 16u; ++i) dr[i] = sr[i];
                                    } else {
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            dr[i] = q4_fma(dr[i], alpha, q4_mul(sr[i], beta));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 7. Normalize O[q_lo..q_hi, qh*dh..+dh) and write to output stripe / L1.
                    for (uint32_t r = 0u; r < bq; ++r) {
                        const uint32_t qi = q_lo + r;
                        const float inv_l = (l_acc[r] > 0.0f) ? q4_recip(l_acc[r]) : 0.0f;
                        const float *sr = o_acc + r * d_pad;
                        if (out_dram) {
                            const uint32_t o_s = qi / out_rps;
                            const uint32_t oi = o_s - os;
                            const uint32_t lro = qi - o_s * out_rps;
                            auto *o16 = (uint16_t *)(t3_out_addr + oi * out_stride +
                                                     (lro * q_row_elems + qh * dh) * 2u);
                            for (uint32_t d = 0u; d < dh; ++d) {
                                o16[d] = at_bh_pack_bf16(q4_mul(sr[d], inv_l));
                            }
                        } else {
                            const uint32_t dst_a = lyr.output_l1_addr + (qi * q_row_elems + qh * dh) * 4u;
                            const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                            auto *dst32 = (float *)stg_a;
                            for (uint32_t d = 0u; d < dh; ++d) dst32[d] = q4_mul(sr[d], inv_l);
                            if (tile != 0u) {
                                FENCE_L1();
                                noc_write_sync(c->root_coord, dst_a, stg_a, dh * 4u);
                            }
                        }
                    }
                    if (!out_dram && tile == 0u) FENCE_L1();
                }
            }

            if (out_dram) {
                for (uint32_t oi = 0u; oi < n_os; ++oi) {
                    tier3_write_stripe(c, lyr.out_dram_base, out_stride, os + oi, t3_out_addr + oi * out_stride);
                }
            }
            os += n_os;
        }
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }
    } // end if constexpr non-mcast FPU fallback

    // Scalar online-streaming fallback (seq_kv < 16 or dh > 256).
    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, v_dram ? v_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    const bool v_has_aux = v_dram && (t3_aux_bytes >= v_stride);
    const uint32_t v_buf = v_has_aux ? t3_aux_addr : t3_in_addr;
    auto *q_loc = (float *)local_stage_addr;
    auto *o_acc = (float *)(local_stage_addr + 24576u);

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t q_start = os * out_rps;
        const uint32_t q_end = (q_start + out_rps < seq_q) ? (q_start + out_rps) : seq_q;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (q_end - q_start) * out_row_bytes, out_stride);
        }
        uint32_t cached_ks = 0xFFFFFFFFu;
        uint32_t cached_vs = 0xFFFFFFFFu;
        for (uint32_t qi = q_start; qi < q_end; ++qi) {
            const uint32_t k_end = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
            for (uint32_t qh = 0u; qh < hq; ++qh) {
                const uint32_t kvh = (qh * hkv) / hq;
                if (q_dram) {
                    const uint32_t sq = qi / q_rps;
                    const uint32_t lrq = qi - sq * q_rps;
                    tier3_read_stripe(c, lyr.in_dram_base, q_stride, sq, t3_in_addr);
                    cached_ks = 0xFFFFFFFFu;
                    if (!v_has_aux) cached_vs = 0xFFFFFFFFu;
                    const auto *qr16 = (const uint16_t *)(t3_in_addr + (lrq * q_row_elems + qh * dh) * 2u);
                    for (uint32_t d = 0u; d < dh; ++d) q_loc[d] = at_bf16_to_f32(qr16[d]);
                } else {
                    const float *qr32 = (const float *)lyr.input_l1_addr + qi * q_row_elems + qh * dh;
                    for (uint32_t d = 0u; d < dh; ++d) q_loc[d] = qr32[d];
                }
                float m = -1.0e30f;
                float l = 0.0f;
                for (uint32_t d = 0u; d < dh; ++d) o_acc[d] = 0.0f;
                for (uint32_t ki = 0u; ki < k_end; ++ki) {
                    float dot = 0.0f;
                    if (k_dram) {
                        const uint32_t sk = ki / k_rps;
                        const uint32_t lrk = ki - sk * k_rps;
                        if (sk != cached_ks) {
                            tier3_read_stripe(c, lyr.src1_dram_base, k_stride, sk, t3_in_addr);
                            cached_ks = sk;
                            if (!v_has_aux) cached_vs = 0xFFFFFFFFu;
                        }
                        const auto *kr16 = (const uint16_t *)(t3_in_addr + (lrk * kv_row_elems + kvh * dh) * 2u);
                        for (uint32_t d = 0u; d < dh; ++d) dot = q4_fma(q_loc[d], at_bf16_to_f32(kr16[d]), dot);
                    } else {
                        const float *kr32 = (const float *)lyr.src1_l1_addr + ki * kv_row_elems + kvh * dh;
                        for (uint32_t d = 0u; d < dh; ++d) dot = q4_fma(q_loc[d], kr32[d], dot);
                    }
                    const float score = q4_mul(dot, scale);
                    const float m_new = (score > m) ? score : m;
                    const float alpha = (ki == 0u) ? 0.0f : q4_exp(q4_sub(m, m_new));
                    const float pv = q4_exp(q4_sub(score, m_new));
                    l = q4_fma(l, alpha, pv);
                    if (v_dram) {
                        const uint32_t sv = ki / v_rps;
                        const uint32_t lrv = ki - sv * v_rps;
                        if (sv != cached_vs) {
                            tier3_read_stripe(c, lyr.src2_dram_base, v_stride, sv, v_buf);
                            cached_vs = sv;
                            if (!v_has_aux) cached_ks = 0xFFFFFFFFu;
                        }
                        const auto *vr16 = (const uint16_t *)(v_buf + (lrv * kv_row_elems + kvh * dh) * 2u);
                        for (uint32_t d = 0u; d < dh; ++d) {
                            o_acc[d] = q4_fma(o_acc[d], alpha, q4_mul(pv, at_bf16_to_f32(vr16[d])));
                        }
                    } else {
                        const float *vr32 = (const float *)lyr.src2_l1_addr + ki * kv_row_elems + kvh * dh;
                        for (uint32_t d = 0u; d < dh; ++d) {
                            o_acc[d] = q4_fma(o_acc[d], alpha, q4_mul(pv, vr32[d]));
                        }
                    }
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? q4_recip(l) : 0.0f;
                if (out_dram) {
                    auto *o16 = (uint16_t *)(t3_out_addr + ((qi - q_start) * q_row_elems + qh * dh) * 2u);
                    for (uint32_t d = 0u; d < dh; ++d) o16[d] = at_bh_pack_bf16(q4_mul(o_acc[d], inv_l));
                } else {
                    const uint32_t dst_a = lyr.output_l1_addr + (qi * q_row_elems + qh * dh) * 4u;
                    const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                    auto *dst32 = (float *)stg_a;
                    for (uint32_t d = 0u; d < dh; ++d) dst32[d] = q4_mul(o_acc[d], inv_l);
                    if (tile != 0u) {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, dst_a, stg_a, dh * 4u);
                    }
                }
            }
            if (!out_dram && tile == 0u) FENCE_L1();
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 LayerNorm / RMSNorm / QKNorm with optional FP32 gamma/beta from aux_dram.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_norm_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t c_dim = lyr.k_logical;
    const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : 1u;
    const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);
    const uint32_t row_elems = w_out * c_dim;
    const bool is_qknorm = (lyr.head_dim > 0u) && (lyr.head_dim < c_dim);
    const uint32_t norm_dim = is_qknorm ? lyr.head_dim : c_dim;
    const uint32_t n_heads = is_qknorm ? (c_dim / norm_dim) : 1u;

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = row_elems * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const uint32_t aux_read_b = (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes > 0u)
                                    ? at_align64((lyr.aux_dram_bytes >= 2048u) ? lyr.aux_dram_bytes : 2048u)
                                    : 0u;
    const uint32_t in_need = in_dram ? in_stride : 0u;
    const uint32_t out_need = out_dram ? out_stride : 0u;
    const uint32_t aux_req =
        (aux_read_b > 0u && AT_MODEL_TIER3_BUF_BYTES >= in_need + out_need + aux_read_b) ? aux_read_b : 0u;
    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_need, aux_req,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;

    const float *gamma = nullptr;
    const float *beta = nullptr;
    if (aux_read_b > 0u) {
        const uint32_t abuf = (t3_aux_bytes >= aux_read_b) ? t3_aux_addr : local_stage_addr;
        tier3_read_aux(c, tile, lyr.aux_dram_base, 0u, aux_read_b, abuf);
        if (lyr.aux_dram_bytes >= norm_dim * 4u) gamma = (const float *)abuf;
        if (lyr.aux_dram_bytes >= 2u * norm_dim * 4u) beta = (const float *)abuf + norm_dim;
    } else if (lyr.aux_l1_addr != 0u) {
        gamma = (const float *)lyr.aux_l1_addr;
    }

    uint32_t cached_in_s = 0xFFFFFFFFu;
    const uint32_t tmp_bf16_off = (aux_read_b > 0u && t3_aux_bytes < aux_read_b) ? aux_read_b : 0u;
    const uint32_t n_os_tile = s1 - s0;
    const uint32_t in_w_eff_chk = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
    const bool batch_qknorm =
        is_qknorm && in_dram && out_dram && (w_out == 1u) && (in_w_eff_chk == 1u) &&
        (in_rps == 1u) && (out_rps == 1u) && (in_stride == out_row_bytes) && (out_stride == out_row_bytes) &&
        (n_heads >= 4u) && (lyr.pre_norm != 1u) && (norm_dim <= 128u) && ((norm_dim & 1u) == 0u) && (beta == nullptr) &&
        (s0 < 65536u) && (n_os_tile <= 65535u) && (n_os_tile * (in_stride + out_stride) <= AT_MODEL_X_TILED_BYTES);
    if (batch_qknorm) {
        const uint32_t in_b = AT_MODEL_X_TILED_ADDR;
        const uint32_t out_b = in_b + n_os_tile * in_stride;
        const uint32_t rseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH, (s0 & 0xFFFFu) | (n_os_tile << 16),
                                            lyr.in_dram_base, in_b, in_stride);
        ncrisc_wait(rseq);
        AtT3FaDesc qkd{};
        qkd.src_addr = in_b;
        qkd.dst_addr = out_b;
        qkd.aux_addr = uint32_t(uintptr_t(gamma));
        qkd.mode = 12u;
        qkd.p0 = n_os_tile * n_heads;
        qkd.p1 = 3u;
        qkd.p2 = norm_dim;
        qkd.p3 = q4_bits(lyr.norm_eps);
        qkd.p4 = q4_bits(q4_recip(float(norm_dim)));
        at_t3_run_fa_work(qkd);
        const uint32_t wb_base = noc_write_acks();
        uint32_t wb_exp = 0u;
        for (uint32_t i = 0u; i < n_os_tile; ++i) {
            wb_exp += tier3_write_stripe_async(c, lyr.out_dram_base, out_stride, s0 + i, out_b + i * out_stride);
        }
        if (wb_exp > 0u) {
            AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
        }
        if (active > 1u) at_sync_active();
        return true;
    }
    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t ho_start = os * out_rps;
        const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
        }
        for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
            const uint16_t *in16_row = nullptr;
            const float *in32_row = nullptr;
            if (in_dram) {
                const uint32_t in_w_eff = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
                const uint32_t in_tok_ps = (w_out == 1u) ? (in_rps * in_w_eff) : in_rps;
                const uint32_t si = ho / in_tok_ps;
                const uint32_t lri = ho - si * in_tok_ps;
                if (si != cached_in_s) {
                    tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, t3_in_addr);
                    cached_in_s = si;
                }
                in16_row = (const uint16_t *)(t3_in_addr + lri * row_elems * 2u);
            } else {
                in32_row = (const float *)lyr.input_l1_addr + ho * row_elems;
            }
            for (uint32_t wo = 0u; wo < w_out; ++wo) {
                if (is_qknorm && in_dram && out_dram && n_heads >= 4u && lyr.pre_norm != 1u &&
                    norm_dim <= 128u && ((norm_dim & 1u) == 0u) && beta == nullptr &&
                    (((uintptr_t(in16_row + wo * c_dim) | (t3_out_addr + ((ho - ho_start) * row_elems + wo * c_dim) * 2u)) & 3u) == 0u)) {
                    const uint32_t base_off = wo * c_dim;
                    AtT3FaDesc qkd{};
                    qkd.src_addr = uint32_t(uintptr_t(in16_row + base_off));
                    qkd.dst_addr = t3_out_addr + ((ho - ho_start) * row_elems + base_off) * 2u;
                    qkd.aux_addr = uint32_t(uintptr_t(gamma));
                    qkd.mode = 12u;
                    qkd.p0 = n_heads;
                    qkd.p1 = 3u;
                    qkd.p2 = norm_dim;
                    qkd.p3 = q4_bits(lyr.norm_eps);
                    qkd.p4 = q4_bits(q4_recip(float(norm_dim)));
                    at_t3_run_fa_work(qkd);
                    continue;
                }
                for (uint32_t h = 0u; h < n_heads; ++h) {
                    const uint32_t v_off = wo * c_dim + h * norm_dim;
                    if (in_dram && out_dram) {
                        auto *o16 = (uint16_t *)(t3_out_addr + ((ho - ho_start) * row_elems + v_off) * 2u);
                        at_norm_bf16_row_4cpu(in16_row + v_off, o16, norm_dim, lyr.pre_norm, lyr.norm_eps, gamma, beta);
                    } else {
                        auto *tmp_in = (uint16_t *)(local_stage_addr + tmp_bf16_off);
                        auto *tmp_out = tmp_in + at_align64(norm_dim * 2u) / 2u;
                        const uint16_t *src_b = in_dram ? (in16_row + v_off) : tmp_in;
                        if (!in_dram) {
                            for (uint32_t i = 0u; i < norm_dim; ++i) tmp_in[i] = at_bh_pack_bf16(in32_row[v_off + i]);
                        }
                        if (out_dram) {
                            auto *o16 = (uint16_t *)(t3_out_addr + ((ho - ho_start) * row_elems + v_off) * 2u);
                            at_norm_bf16_row(src_b, o16, norm_dim, lyr.pre_norm, lyr.norm_eps, gamma, beta);
                        } else {
                            at_norm_bf16_row(src_b, tmp_out, norm_dim, lyr.pre_norm, lyr.norm_eps, gamma, beta);
                            const uint32_t dst_a = lyr.output_l1_addr + (ho * row_elems + v_off) * 4u;
                            const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + tmp_bf16_off + at_align64(norm_dim * 4u) + (dst_a & 15u));
                            auto *dst32 = (float *)stg_a;
                            for (uint32_t i = 0u; i < norm_dim; ++i) dst32[i] = at_bf16_to_f32(tmp_out[i]);
                            if (tile != 0u) {
                                FENCE_L1();
                                noc_write_sync(c->root_coord, dst_a, stg_a, norm_dim * 4u);
                            }
                        }
                    }
                }
            }
            if (!out_dram && tile == 0u) FENCE_L1();
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 AdaRMSNorm: y = (1 + scale) * (gamma * RMSNorm(x)) + shift.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_adarms_norm_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t c_dim = lyr.k_logical;
    const uint32_t m_rows = lyr.m_logical;
    const bool per_row = (lyr.gated_mode != 0u);
    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool sc_dram = (lyr.src1_in_dram != 0u);
    const bool sh_dram = (lyr.src2_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t sc_rps = (sc_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t sc_stride = sc_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t sh_rps = (sh_dram && lyr.src2_rows_per_stripe > 0u) ? lyr.src2_rows_per_stripe : 1u;
    const uint32_t sh_stride = sh_dram ? lyr.src2_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = c_dim * 2u;
    const uint32_t num_out_stripes = out_dram ? ((m_rows + out_rps - 1u) / out_rps) : m_rows;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const uint32_t aux_read_b = (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes > 0u)
                                    ? at_align64((lyr.aux_dram_bytes >= 2048u) ? lyr.aux_dram_bytes : 2048u)
                                    : 0u;
    const uint32_t aux_tot = aux_read_b + (sc_dram ? sc_stride : 0u) + (sh_dram ? sh_stride : 0u);
    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, aux_tot,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    const uint32_t gm_buf = t3_aux_addr;
    const uint32_t sc_buf = gm_buf + aux_read_b;
    const uint32_t sh_buf = sc_buf + (sc_dram ? sc_stride : 0u);
    const bool split_ok = (t3_aux_bytes >= aux_tot);

    const float *gm = nullptr;
    if (aux_read_b > 0u) {
        const uint32_t g_dst = split_ok ? gm_buf : local_stage_addr;
        tier3_read_aux(c, tile, lyr.aux_dram_base, 0u, aux_read_b, g_dst);
        if (lyr.aux_dram_bytes >= c_dim * 4u) gm = (const float *)g_dst;
    } else if (lyr.aux_l1_addr != 0u) {
        gm = (const float *)lyr.aux_l1_addr;
    }

    uint32_t cached_in_s = 0xFFFFFFFFu;
    uint32_t cached_sc_s = 0xFFFFFFFFu;
    uint32_t cached_sh_s = 0xFFFFFFFFu;
    const uint32_t sc_l1 = split_ok ? sc_buf : AT_MODEL_X_TILED_ADDR;
    const uint32_t sh_l1 = split_ok ? sh_buf : (AT_MODEL_X_TILED_ADDR + (sc_dram ? sc_stride : 0u));

    if (!per_row) {
        if (sc_dram) {
            tier3_read_stripe(c, lyr.src1_dram_base, sc_stride, 0u, sc_l1);
            cached_sc_s = 0u;
        }
        if (sh_dram) {
            tier3_read_stripe(c, lyr.src2_dram_base, sh_stride, 0u, sh_l1);
            cached_sh_s = 0u;
        }
    }

    const float inv_c = (c_dim > 0u) ? q4_recip(float(c_dim)) : 0.0f;
    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t r_start = os * out_rps;
        const uint32_t r_end = (r_start + out_rps < m_rows) ? (r_start + out_rps) : m_rows;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_bytes, out_stride);
        }
        for (uint32_t r = r_start; r < r_end; ++r) {
            const uint16_t *x16 = nullptr;
            const float *x32 = nullptr;
            if (in_dram) {
                const uint32_t si = r / in_rps;
                const uint32_t lri = r - si * in_rps;
                if (si != cached_in_s) {
                    tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, t3_in_addr);
                    cached_in_s = si;
                }
                x16 = (const uint16_t *)(t3_in_addr + lri * c_dim * 2u);
            } else {
                x32 = (const float *)lyr.input_l1_addr + r * c_dim;
            }
            const uint32_t cond_r = per_row ? r : 0u;
            const uint16_t *sc16 = nullptr;
            const float *sc32 = nullptr;
            if (sc_dram) {
                const uint32_t s_sc = cond_r / sc_rps;
                const uint32_t lr_sc = cond_r - s_sc * sc_rps;
                if (s_sc != cached_sc_s) {
                    tier3_read_stripe(c, lyr.src1_dram_base, sc_stride, s_sc, sc_l1);
                    cached_sc_s = s_sc;
                }
                sc16 = (const uint16_t *)(sc_l1 + lr_sc * c_dim * 2u);
            } else if (lyr.src1_l1_addr != 0u) {
                sc32 = (const float *)lyr.src1_l1_addr + cond_r * c_dim;
            }
            const uint16_t *sh16 = nullptr;
            const float *sh32 = nullptr;
            if (sh_dram) {
                const uint32_t s_sh = cond_r / sh_rps;
                const uint32_t lr_sh = cond_r - s_sh * sh_rps;
                if (s_sh != cached_sh_s) {
                    tier3_read_stripe(c, lyr.src2_dram_base, sh_stride, s_sh, sh_l1);
                    cached_sh_s = s_sh;
                }
                sh16 = (const uint16_t *)(sh_l1 + lr_sh * c_dim * 2u);
            } else if (lyr.src2_l1_addr != 0u) {
                sh32 = (const float *)lyr.src2_l1_addr + cond_r * c_dim;
            }

            float sq_sum = 0.0f;
            if (in_dram && c_dim > 512u && (c_dim & 7u) == 0u && ((uintptr_t(x16) & 3u) == 0u)) {
                const uint32_t stat_addr = AT_MM_DESC_ADDR + 0x100u;
                AtT3FaDesc sd0{};
                sd0.src_addr = uint32_t(uintptr_t(x16));
                sd0.dst_addr = stat_addr;
                sd0.mode = 12u;
                sd0.p0 = c_dim;
                sd0.p1 = 2u;
                at_t3_run_fa_work(sd0);
                const volatile float *sp = (const volatile float *)stat_addr;
                sq_sum = q4_add(q4_add(sp[0], sp[1]), q4_add(sp[2], sp[3]));
            } else if (in_dram && (c_dim & 1u) == 0u && ((uintptr_t(x16) & 3u) == 0u)) {
                const auto *x32p = reinterpret_cast<const uint32_t *>(x16);
                const uint32_t np = c_dim >> 1;
                for (uint32_t j = 0u; j < np; ++j) {
                    const uint32_t w = x32p[j];
                    const float v0 = at_bf16_to_f32(uint16_t(w));
                    const float v1 = at_bf16_to_f32(uint16_t(w >> 16));
                    sq_sum = q4_fma(v0, v0, sq_sum);
                    sq_sum = q4_fma(v1, v1, sq_sum);
                }
            } else {
                for (uint32_t i = 0u; i < c_dim; ++i) {
                    const float v = in_dram ? at_bf16_to_f32(x16[i]) : x32[i];
                    sq_sum = q4_fma(v, v, sq_sum);
                }
            }
            const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_c), lyr.norm_eps));

            if (out_dram) {
                auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                if (in_dram && c_dim >= 256u && ((c_dim & 1u) == 0u) &&
                    (((uintptr_t(x16) | uintptr_t(o16)) & 3u) == 0u) &&
                    (!sc32) && (!sh32) &&
                    ((!sc16) || ((uintptr_t(sc16) & 3u) == 0u)) &&
                    ((!sh16) || ((uintptr_t(sh16) & 3u) == 0u))) {
                    AtT3FaDesc ad{};
                    ad.src_addr = uint32_t(uintptr_t(x16));
                    ad.dst_addr = uint32_t(uintptr_t(o16));
                    ad.aux_addr = uint32_t(uintptr_t(gm));
                    ad.mode = 10u;
                    ad.p0 = c_dim;
                    ad.p1 = q4_bits(rstd);
                    ad.p2 = uint32_t(uintptr_t(sc16));
                    ad.p3 = uint32_t(uintptr_t(sh16));
                    at_t3_run_fa_work(ad);
                } else {
                    for (uint32_t i = 0u; i < c_dim; ++i) {
                        float nx = q4_mul(in_dram ? at_bf16_to_f32(x16[i]) : x32[i], rstd);
                        if (gm) nx = q4_mul(nx, gm[i]);
                        const float sc_v = sc16 ? q4_add(1.0f, at_bf16_to_f32(sc16[i]))
                                                : (sc32 ? q4_add(1.0f, sc32[i]) : 1.0f);
                        const float sh_v = sh16 ? at_bf16_to_f32(sh16[i]) : (sh32 ? sh32[i] : 0.0f);
                        o16[i] = at_bh_pack_bf16(q4_fma(sc_v, nx, sh_v));
                    }
                }
            } else {
                const uint32_t dst_a = lyr.output_l1_addr + r * c_dim * 4u;
                const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                auto *dst32 = (float *)stg_a;
                for (uint32_t i = 0u; i < c_dim; ++i) {
                    float nx = q4_mul(in_dram ? at_bf16_to_f32(x16[i]) : x32[i], rstd);
                    if (gm) nx = q4_mul(nx, gm[i]);
                    const float sc_v = sc16 ? q4_add(1.0f, at_bf16_to_f32(sc16[i]))
                                            : (sc32 ? q4_add(1.0f, sc32[i]) : 1.0f);
                    const float sh_v = sh16 ? at_bf16_to_f32(sh16[i]) : (sh32 ? sh32[i] : 0.0f);
                    dst32[i] = q4_fma(sc_v, nx, sh_v);
                }
                if (tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, dst_a, stg_a, c_dim * 4u);
                }
            }
        }
        if (!out_dram && tile == 0u) FENCE_L1();
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 RoPE supporting THETA (0), HALF_SPLIT (1), and ROTATE_HALF (2)
// with chunked SYS-1419-safe aux_dram cos/sin streaming (< 16 KiB L1 scratch for any S).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_rope_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t seq = lyr.m_logical;
    const uint32_t n_heads_q = lyr.num_q_heads ? lyr.num_q_heads : 1u;
    const uint32_t dh = lyr.head_dim;
    const uint32_t style = lyr.rope_style;

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const bool aux_dram = (lyr.aux_in_dram != 0u);
    const bool dual_qk = (lyr.out_count >= 2u) && in_dram && out_dram && (lyr.src1_in_dram != 0u);
    const uint32_t n_heads_k = dual_qk ? (lyr.num_kv_heads ? lyr.num_kv_heads : 1u) : 0u;
    const uint32_t in_rps_q = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride_q = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t out_rps_q = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride_q = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t num_q_stripes = out_dram ? ((seq + out_rps_q - 1u) / out_rps_q) : seq;

    const uint32_t in_rps_k = dual_qk ? (lyr.src1_rows_per_stripe ? lyr.src1_rows_per_stripe : 1u) : 1u;
    const uint32_t in_stride_k = dual_qk ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps_k = dual_qk ? (lyr.branch_out_rps(1u) ? lyr.branch_out_rps(1u) : 1u) : 1u;
    const uint32_t out_stride_k = dual_qk ? lyr.branch_out_row_stride(1u) : 0u;
    const uint32_t num_k_stripes = dual_qk ? ((seq + out_rps_k - 1u) / out_rps_k) : 0u;
    const uint32_t tot_stripes = num_q_stripes + num_k_stripes;

    const bool balanced_dual = dual_qk && (tot_stripes > active);
    const uint32_t s0 = (tile * tot_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * tot_stripes) / active;
    const uint32_t q_s0 = balanced_dual ? ((tile * num_q_stripes) / active) : s0;
    const uint32_t q_s1 = balanced_dual ? (((tile + 1u) * num_q_stripes) / active) : s1;
    const uint32_t k_s0 = balanced_dual ? ((tile * num_k_stripes) / active) : 0u;
    const uint32_t k_s1 = balanced_dual ? (((tile + 1u) * num_k_stripes) / active) : 0u;

    const uint32_t row_floats = (aux_dram && seq > 0u && lyr.aux_dram_bytes > 0u)
                                    ? ((lyr.aux_dram_bytes >> 2) / seq)
                                    : dh;
    const uint32_t tbl_dim = (row_floats >= 2u) ? (row_floats >> 1) : (dh >> 1);
    const uint32_t row_tbl_bytes = 2u * tbl_dim * 4u;
    const uint32_t total_aux_pad =
        aux_dram ? at_align64((lyr.aux_dram_bytes >= 2048u) ? lyr.aux_dram_bytes : 2048u) : 0u;
    const uint32_t aux_chunk_cap = 16384u;

    const uint32_t in_need = in_dram ? ((in_stride_k > in_stride_q) ? in_stride_k : in_stride_q) : 0u;
    const uint32_t out_need = out_dram ? ((out_stride_k > out_stride_q) ? out_stride_k : out_stride_q) : 0u;
    const uint32_t avail_aux =
        (AT_MODEL_TIER3_BUF_BYTES > in_need + out_need) ? (AT_MODEL_TIER3_BUF_BYTES - in_need - out_need) : 0u;
    const uint32_t aux_req = (aux_dram && avail_aux >= 2048u)
                                 ? (((avail_aux < aux_chunk_cap) ? avail_aux : aux_chunk_cap) & ~63u)
                                 : 0u;

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_need, aux_req,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    const uint32_t aux_buf = (aux_dram && t3_aux_bytes >= 2048u) ? t3_aux_addr : local_stage_addr;
    const uint32_t aux_cap = (aux_dram && t3_aux_bytes >= 2048u)
                                 ? ((t3_aux_bytes < aux_chunk_cap) ? (t3_aux_bytes & ~63u) : aux_chunk_cap)
                                 : aux_chunk_cap;

    uint32_t cached_in_s = 0xFFFFFFFFu;
    uint32_t cached_in_br = 0xFFFFFFFFu;
    uint32_t cached_aux_lo = 0xFFFFFFFFu;
    uint32_t cached_aux_hi = 0u;

    const auto load_aux_row = [&](uint32_t r, const float *&cos_row, const float *&sin_row) {
        if (aux_dram) {
            const uint32_t byte_off = r * row_tbl_bytes;
            if (cached_aux_lo == 0xFFFFFFFFu || byte_off < cached_aux_lo ||
                byte_off + row_tbl_bytes > cached_aux_hi) {
                uint32_t blk_off = byte_off & ~63u;
                uint32_t rem = (total_aux_pad > blk_off) ? (total_aux_pad - blk_off) : 0u;
                if (rem < 2048u) {
                    blk_off = (total_aux_pad >= 2048u) ? ((total_aux_pad - 2048u) & ~63u) : 0u;
                    rem = total_aux_pad - blk_off;
                }
                uint32_t chunk_b = (rem < aux_cap) ? rem : aux_cap;
                if (chunk_b < 2048u) chunk_b = 2048u;
                tier3_read_aux(c, tile, lyr.aux_dram_base, blk_off, chunk_b, aux_buf);
                cached_aux_lo = blk_off;
                cached_aux_hi = blk_off + chunk_b;
            }
            cos_row = (const float *)(aux_buf + (byte_off - cached_aux_lo));
            sin_row = cos_row + tbl_dim;
        } else {
            cos_row = (const float *)lyr.aux_l1_addr + r * (2u * tbl_dim);
            sin_row = cos_row + tbl_dim;
        }
    };

    const uint32_t half_r = dh >> 1;
    const bool sep_c2_r = (style != 1u) && (tbl_dim >= dh);
    const bool rope_4cpu_ok = ((dh & 1u) == 0u) && ((half_r & 1u) == 0u) && (half_r <= (sep_c2_r ? 64u : 128u));
    const bool fused_dual_rps1 =
        rope_4cpu_ok && dual_qk && (in_rps_q == 1u) && (out_rps_q == 1u) && (in_rps_k == 1u) && (out_rps_k == 1u) &&
        ((n_heads_q + n_heads_k) * half_r >= 64u);
    if (fused_dual_rps1) {
        const uint32_t r_lo = (tile * seq) / active;
        const uint32_t r_hi = ((tile + 1u) * seq) / active;
        const uint32_t n_r = r_hi - r_lo;
        if (n_r > 0u) {
            const uint32_t q_row_b = n_heads_q * dh * 2u;
            const uint32_t k_row_b = n_heads_k * dh * 2u;
            const uint32_t batch_need = n_r * (in_stride_q + in_stride_k + out_stride_q + out_stride_k);
            if (r_lo < 65536u && n_r <= 65535u && batch_need <= AT_MODEL_X_TILED_BYTES) {
                const uint32_t q_in_b = AT_MODEL_X_TILED_ADDR;
                const uint32_t k_in_b = q_in_b + n_r * in_stride_q;
                const uint32_t q_out_b = k_in_b + n_r * in_stride_k;
                const uint32_t k_out_b = q_out_b + n_r * out_stride_q;
                const uint32_t q_seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH,
                                                     (r_lo & 0xFFFFu) | (n_r << 16),
                                                     lyr.in_dram_base, q_in_b, in_stride_q);
                ncrisc_wait(q_seq);
                const uint32_t k_seq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH,
                                                     (r_lo & 0xFFFFu) | (n_r << 16),
                                                     lyr.src1_dram_base, k_in_b, in_stride_k);
                ncrisc_wait(k_seq);
                for (uint32_t i = 0u; i < n_r; ++i) {
                    const uint32_t r = r_lo + i;
                    const float *cos_row = nullptr, *sin_row = nullptr;
                    load_aux_row(r, cos_row, sin_row);
                    const uint32_t qo_i = q_out_b + i * out_stride_q;
                    const uint32_t ko_i = k_out_b + i * out_stride_k;
                    tier3_zero_tail(qo_i, q_row_b, out_stride_q);
                    tier3_zero_tail(ko_i, k_row_b, out_stride_k);
                    AtT3FaDesc rd{};
                    rd.src_addr = q_in_b + i * in_stride_q;
                    rd.dst_addr = qo_i;
                    rd.aux_addr = uint32_t(uintptr_t(cos_row));
                    rd.mode = 11u;
                    rd.p0 = n_heads_q;
                    rd.p1 = dh;
                    rd.p2 = tbl_dim;
                    rd.p3 = style;
                    rd.p4 = k_in_b + i * in_stride_k;
                    rd.p5 = ko_i;
                    rd.p6 = n_heads_k;
                    at_t3_run_fa_work(rd);
                }
                const uint32_t wb_base = noc_write_acks();
                uint32_t wb_exp = 0u;
                for (uint32_t i = 0u; i < n_r; ++i) {
                    wb_exp += tier3_write_stripe_async(c, lyr.out_dram_base, out_stride_q,
                                                       r_lo + i, q_out_b + i * out_stride_q);
                    wb_exp += tier3_write_stripe_async(c, lyr.branch_out_dram_base(1u), out_stride_k,
                                                       r_lo + i, k_out_b + i * out_stride_k);
                }
                if (wb_exp > 0u) {
                    AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
                if (active > 1u) at_sync_active();
                return true;
            }
        } else {
            if (active > 1u) at_sync_active();
            return true;
        }
    }

    if ((q_s1 <= q_s0) && (k_s1 <= k_s0)) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const uint32_t n_passes = balanced_dual ? 2u : 1u;
    for (uint32_t pass_i = 0u; pass_i < n_passes; ++pass_i) {
      const uint32_t p_s0 = (pass_i == 0u) ? q_s0 : k_s0;
      const uint32_t p_s1 = (pass_i == 0u) ? q_s1 : k_s1;
      if ((balanced_dual || !dual_qk) && in_dram && out_dram && p_s1 > p_s0) {
          const bool is_k = balanced_dual && (pass_i == 1u);
          const uint32_t n_heads = is_k ? n_heads_k : n_heads_q;
          const uint32_t row_elems = n_heads * dh;
          const uint32_t out_row_bytes = row_elems * 2u;
          const uint32_t in_rps = is_k ? in_rps_k : in_rps_q;
          const uint32_t in_stride = is_k ? in_stride_k : in_stride_q;
          const uint32_t in_base = is_k ? lyr.src1_dram_base : lyr.in_dram_base;
          const uint32_t out_rps = is_k ? out_rps_k : out_rps_q;
          const uint32_t out_stride = is_k ? out_stride_k : out_stride_q;
          const uint32_t out_base = is_k ? lyr.branch_out_dram_base(1u) : lyr.out_dram_base;
          const uint32_t n_ps = p_s1 - p_s0;
          if (in_rps == out_rps && p_s0 < 65536u && n_ps <= 65535u &&
              n_ps * (in_stride + out_stride) <= AT_MODEL_X_TILED_BYTES) {
              const uint32_t in_b = AT_MODEL_X_TILED_ADDR;
              const uint32_t out_b = in_b + n_ps * in_stride;
              const uint32_t rseq = ncrisc_issue4(AT_NCRISC_CMD_DRAM_READ_T3_BATCH,
                                                  (p_s0 & 0xFFFFu) | (n_ps << 16),
                                                  in_base, in_b, in_stride);
              ncrisc_wait(rseq);
              for (uint32_t i = 0u; i < n_ps; ++i) {
                  const uint32_t os = p_s0 + i;
                  const uint32_t r_start = os * out_rps;
                  const uint32_t r_end = (r_start + out_rps < seq) ? (r_start + out_rps) : seq;
                  const uint32_t cur_in = in_b + i * in_stride;
                  const uint32_t cur_out = out_b + i * out_stride;
                  tier3_zero_tail(cur_out, (r_end - r_start) * out_row_bytes, out_stride);
                  for (uint32_t r = r_start; r < r_end; ++r) {
                      const float *cos_row = nullptr, *sin_row = nullptr;
                      load_aux_row(r, cos_row, sin_row);
                      const uint32_t off_b = (r - r_start) * out_row_bytes;
                      if (rope_4cpu_ok && n_heads * half_r >= 64u && (((cur_in + off_b) | (cur_out + off_b)) & 3u) == 0u) {
                          AtT3FaDesc rd{};
                          rd.src_addr = cur_in + off_b;
                          rd.dst_addr = cur_out + off_b;
                          rd.aux_addr = uint32_t(uintptr_t(cos_row));
                          rd.mode = 11u;
                          rd.p0 = n_heads;
                          rd.p1 = dh;
                          rd.p2 = tbl_dim;
                          rd.p3 = style;
                          rd.p6 = 0u;
                          at_t3_run_fa_work(rd);
                      } else {
                          at_apply_rope_table_row((const uint16_t *)(cur_in + off_b),
                                                  (uint16_t *)(cur_out + off_b),
                                                  n_heads, dh, cos_row, sin_row, tbl_dim, style);
                      }
                  }
              }
              const uint32_t wb_base = noc_write_acks();
              uint32_t wb_exp = 0u;
              for (uint32_t i = 0u; i < n_ps; ++i) {
                  wb_exp += tier3_write_stripe_async(c, out_base, out_stride, p_s0 + i, out_b + i * out_stride);
              }
              if (wb_exp > 0u) {
                  AT_WAIT(noc_write_acks() - wb_base >= wb_exp, AT_FAM_MCAST, AT_SITE(0x06u), true);
              }
              continue;
          }
      }
      for (uint32_t g_os = p_s0; g_os < p_s1; ++g_os) {
        const bool is_k = balanced_dual ? (pass_i == 1u) : (dual_qk && (g_os >= num_q_stripes));
        const uint32_t os = (balanced_dual || !is_k) ? g_os : (g_os - num_q_stripes);
        const uint32_t n_heads = is_k ? n_heads_k : n_heads_q;
        const uint32_t row_elems = n_heads * dh;
        const uint32_t out_row_bytes = row_elems * 2u;
        const uint32_t in_rps = is_k ? in_rps_k : in_rps_q;
        const uint32_t in_stride = is_k ? in_stride_k : in_stride_q;
        const uint32_t in_base = is_k ? lyr.src1_dram_base : lyr.in_dram_base;
        const uint32_t out_rps = is_k ? out_rps_k : out_rps_q;
        const uint32_t out_stride = is_k ? out_stride_k : out_stride_q;
        const uint32_t out_base = is_k ? lyr.branch_out_dram_base(1u) : lyr.out_dram_base;
        const uint32_t br_id = is_k ? 1u : 0u;

        const uint32_t r_start = os * out_rps;
        const uint32_t r_end = (r_start + out_rps < seq) ? (r_start + out_rps) : seq;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_bytes, out_stride);
        }
        for (uint32_t r = r_start; r < r_end; ++r) {
            const float *cos_row = nullptr;
            const float *sin_row = nullptr;
            load_aux_row(r, cos_row, sin_row);

            const uint16_t *in16 = nullptr;
            const float *in32 = nullptr;
            if (in_dram) {
                const uint32_t si = r / in_rps;
                const uint32_t lri = r - si * in_rps;
                if (si != cached_in_s || br_id != cached_in_br) {
                    tier3_read_stripe(c, in_base, in_stride, si, t3_in_addr);
                    cached_in_s = si;
                    cached_in_br = br_id;
                }
                in16 = (const uint16_t *)(t3_in_addr + lri * row_elems * 2u);
            } else {
                in32 = (const float *)lyr.input_l1_addr + r * row_elems;
            }

            if (in_dram && out_dram) {
                auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                if (rope_4cpu_ok && n_heads * half_r >= 64u && ((uintptr_t(in16) | uintptr_t(o16)) & 3u) == 0u) {
                    AtT3FaDesc rd{};
                    rd.src_addr = uint32_t(uintptr_t(in16));
                    rd.dst_addr = uint32_t(uintptr_t(o16));
                    rd.aux_addr = uint32_t(uintptr_t(cos_row));
                    rd.mode = 11u;
                    rd.p0 = n_heads;
                    rd.p1 = dh;
                    rd.p2 = tbl_dim;
                    rd.p3 = style;
                    rd.p6 = 0u;
                    at_t3_run_fa_work(rd);
                } else {
                    at_apply_rope_table_row(in16, o16, n_heads, dh, cos_row, sin_row, tbl_dim, style);
                }
            } else {
                const uint32_t tmp_base = (aux_buf == local_stage_addr) ? (local_stage_addr + aux_cap) : local_stage_addr;
                auto *tmp_in = (uint16_t *)tmp_base;
                const uint16_t *src_b = in_dram ? in16 : tmp_in;
                if (!in_dram) {
                    for (uint32_t i = 0u; i < row_elems; ++i) tmp_in[i] = at_bh_pack_bf16(in32[i]);
                }
                if (out_dram) {
                    auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                    at_apply_rope_table_row(src_b, o16, n_heads, dh, cos_row, sin_row, tbl_dim, style);
                } else {
                    auto *tmp_out = (uint16_t *)(tmp_base + at_align64(row_elems * 2u));
                    at_apply_rope_table_row(src_b, tmp_out, n_heads, dh, cos_row, sin_row, tbl_dim, style);
                    const uint32_t dst_a = lyr.output_l1_addr + r * row_elems * 4u;
                    const uint32_t stg_a = (tile == 0u) ? dst_a : (tmp_base + at_align64(row_elems * 4u) + (dst_a & 15u));
                    auto *dst32 = (float *)stg_a;
                    for (uint32_t i = 0u; i < row_elems; ++i) dst32[i] = at_bf16_to_f32(tmp_out[i]);
                    if (tile != 0u) {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, dst_a, stg_a, row_elems * 4u);
                    }
                }
            }
        }
        if (!out_dram && tile == 0u) FENCE_L1();
        if (out_dram) {
            tier3_write_stripe(c, out_base, out_stride, os, t3_out_addr);
        }
      }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 Slice (slice_dim == 0 row slice, slice_dim == 1 col slice).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_slice_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t s_dim = lyr.slice_dim;
    const uint32_t s_start = lyr.slice_start;
    const uint32_t src_cols = lyr.slice_src_cols ? lyr.slice_src_cols : lyr.k_logical;
    const uint32_t out_cols = lyr.n_logical;
    const uint32_t w_in = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
    const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : 1u;
    const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = w_out * out_cols * 2u;
    const uint32_t num_out_stripes = out_dram ? ((h_out + out_rps - 1u) / out_rps) : h_out;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    (void)t3_aux_addr;
    (void)t3_aux_bytes;
    uint32_t cached_in_s = 0xFFFFFFFFu;
    const bool direct_row_slice =
        out_dram && in_dram && (s_dim == 0u) && (w_in == 1u) && (w_out == 1u) &&
        (src_cols == out_cols) && (in_rps == out_rps) && (in_stride == out_stride) &&
        ((s_start % in_rps) == 0u);
    const uint32_t direct_s_off = direct_row_slice ? (s_start / in_rps) : 0u;

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t ho_start = os * out_rps;
        const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
        if (direct_row_slice) {
            tier3_read_stripe(c, lyr.in_dram_base, in_stride, direct_s_off + os, t3_out_addr);
            if (ho_end - ho_start < out_rps) {
                tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            }
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            continue;
        }
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
        }
        for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
            for (uint32_t wo = 0u; wo < w_out; ++wo) {
                const uint32_t r_out = ho * w_out + wo;
                const uint32_t r_src = (s_dim == 0u) ? (r_out + s_start) : r_out;
                const uint32_t c_off = (s_dim == 1u) ? s_start : 0u;
                const uint32_t hi = r_src / w_in;
                const uint32_t wi = r_src - hi * w_in;
                const uint16_t *s16 = nullptr;
                const float *s32 = nullptr;
                if (in_dram) {
                    const uint32_t si = hi / in_rps;
                    const uint32_t lri = hi - si * in_rps;
                    if (si != cached_in_s) {
                        tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, t3_in_addr);
                        cached_in_s = si;
                    }
                    s16 = (const uint16_t *)(t3_in_addr + ((lri * w_in + wi) * src_cols + c_off) * 2u);
                } else {
                    s32 = (const float *)lyr.input_l1_addr + r_src * src_cols + c_off;
                }
                if (out_dram) {
                    auto *o16 = (uint16_t *)(t3_out_addr + ((ho - ho_start) * w_out + wo) * out_cols * 2u);
                    if (in_dram) {
                        if (((out_cols & 1u) == 0u) && ((uintptr_t(s16) & 3u) == 0u) && ((uintptr_t(o16) & 3u) == 0u)) {
                            const auto *sp32 = (const uint32_t *)s16;
                            auto *dp32 = (uint32_t *)o16;
                            const uint32_t n2 = out_cols >> 1;
                            for (uint32_t i = 0u; i < n2; ++i) dp32[i] = sp32[i];
                        } else {
                            for (uint32_t i = 0u; i < out_cols; ++i) o16[i] = s16[i];
                        }
                    } else {
                        for (uint32_t i = 0u; i < out_cols; ++i) o16[i] = at_bh_pack_bf16(s32[i]);
                    }
                } else {
                    const uint32_t dst_a = lyr.output_l1_addr + r_out * out_cols * 4u;
                    const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                    auto *dst32 = (float *)stg_a;
                    if (in_dram) {
                        for (uint32_t i = 0u; i < out_cols; ++i) dst32[i] = at_bf16_to_f32(s16[i]);
                    } else {
                        for (uint32_t i = 0u; i < out_cols; ++i) dst32[i] = s32[i];
                    }
                    if (tile != 0u) {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, dst_a, stg_a, out_cols * 4u);
                    }
                }
            }
            if (!out_dram && tile == 0u) FENCE_L1();
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 general <=4D Transpose with 16-slot LRU input stripe cache
// and contiguous inner-dimension copy fast path when perm[3] == 3.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_transpose_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    uint32_t in_sh[4];
    uint32_t perm[4];
    uint32_t out_sh[4];
    for (uint32_t a = 0u; a < 4u; ++a) {
        in_sh[a] = lyr.transpose_in_shape[a] ? lyr.transpose_in_shape[a] : 1u;
        perm[a] = lyr.transpose_perm[a] & 3u;
    }
    for (uint32_t a = 0u; a < 4u; ++a) out_sh[a] = in_sh[perm[a]];

    const uint32_t out_w = lyr.im2col_w_out ? lyr.im2col_w_out : 1u;
    const uint32_t out_h = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / out_w);
    const uint32_t out_row_elems = out_w * lyr.n_logical;
    const uint32_t in_w = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
    const uint32_t in_c = lyr.im2col_c_in ? lyr.im2col_c_in : lyr.k_logical;
    const uint32_t in_row_elems = in_w * in_c;

    const bool in_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = out_row_elems * 2u;
    const uint32_t num_out_stripes = out_dram ? ((out_h + out_rps - 1u) / out_rps) : out_h;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    const uint32_t out_req = (out_dram && out_stride <= AT_MODEL_TIER3_BUF_BYTES) ? out_stride : 0u;
    tier3_partition_buf(out_req, 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_aux_addr;
    (void)t3_aux_bytes;
    if (out_dram && out_req == 0u) {
        // Large output stripe (> AT_MODEL_TIER3_BUF_BYTES): stage in DRAM ping or x_tiled arena.
        const uint32_t ping_cap = (AT_MODEL_DRAM_PING_B == AT_MODEL_DRAM_PING_A + AT_MODEL_DRAM_PING_BYTES)
                                      ? (2u * AT_MODEL_DRAM_PING_BYTES)
                                      : AT_MODEL_DRAM_PING_BYTES;
        if (AT_MODEL_DRAM_PING_A != 0u && ping_cap >= out_stride) {
            t3_out_addr = AT_MODEL_DRAM_PING_A;
        } else {
            t3_out_addr = AT_MODEL_X_TILED_ADDR;
        }
    }
    if (in_dram && t3_in_bytes < in_stride) {
        const uint32_t xt_start = (t3_out_addr == AT_MODEL_X_TILED_ADDR)
                                      ? (AT_MODEL_X_TILED_ADDR + at_align64(out_stride))
                                      : AT_MODEL_X_TILED_ADDR;
        const uint32_t xt_end = AT_MODEL_X_TILED_ADDR + AT_MODEL_X_TILED_BYTES;
        if (xt_end > xt_start && (xt_end - xt_start) >= in_stride) {
            t3_in_addr = xt_start;
            t3_in_bytes = xt_end - xt_start;
        }
    }
    Tier3StripeCache in_cache{};
    if (in_dram) {
        tier3_cache_init(in_cache, t3_in_addr, t3_in_bytes, lyr.in_dram_base, in_stride);
    }

    const uint32_t in_s2 = in_sh[3];
    const uint32_t in_s1 = in_sh[2] * in_s2;
    const uint32_t in_s0 = in_sh[1] * in_s1;
    const bool fast_id_repack = in_dram && out_dram &&
                                (perm[0] == 0u) && (perm[1] == 1u) && (perm[2] == 2u) && (perm[3] == 3u);
    const bool fast_inner = (perm[3] == 3u) && ((out_row_elems % out_sh[3]) == 0u);
    const uint32_t d3 = out_sh[3];
    const float *in32_base = (!in_dram) ? (const float *)lyr.input_l1_addr : nullptr;

    if (fast_id_repack) {
        const uint32_t in_stripe_elems = in_rps * in_row_elems;
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < out_h) ? (ho_start + out_rps) : out_h;
            const uint32_t n_elems = (ho_end - ho_start) * out_row_elems;
            tier3_zero_tail(t3_out_addr, n_elems * 2u, out_stride);
            auto *o16 = (uint16_t *)t3_out_addr;
            uint32_t flat = ho_start * out_row_elems;
            uint32_t dst_i = 0u;
            while (dst_i < n_elems) {
                const uint32_t si = flat / in_stripe_elems;
                const uint32_t s_off = flat - si * in_stripe_elems;
                uint32_t run = n_elems - dst_i;
                const uint32_t s_rem = in_stripe_elems - s_off;
                if (run > s_rem) run = s_rem;
                const auto *s16 = (const uint16_t *)tier3_cache_get(c, in_cache, si) + s_off;
                uint32_t k = 0u;
                for (; k + 1u < run; k += 2u) {
                    o16[dst_i + k] = s16[k];
                    o16[dst_i + k + 1u] = s16[k + 1u];
                }
                if (k < run) o16[dst_i + k] = s16[k];
                dst_i += run;
                flat += run;
            }
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
        if (active > 1u) at_sync_active();
        return true;
    }

    // Detect general batched 2D transpose [B, R, K] -> [B, K, R]:
    //   perm == [0, 1, 3, 2]: B = in_sh[0]*in_sh[1], R = in_sh[2], K = in_sh[3]
    //   perm == [0, 2, 3, 1]: B = in_sh[0], R = in_sh[1], K = in_sh[2]*in_sh[3]
    //   perm == [0, 3, 1, 2]: B = in_sh[0], R = in_sh[1]*in_sh[2], K = in_sh[3]
    bool is_b2d = false;
    uint32_t b2d_B = 1u, b2d_R = 1u, b2d_K = 1u;
    if (in_dram && out_dram && out_w == 1u) {
        if (perm[0] == 0u && perm[1] == 1u && perm[2] == 3u && perm[3] == 2u) {
            is_b2d = true; b2d_B = in_sh[0] * in_sh[1]; b2d_R = in_sh[2]; b2d_K = in_sh[3];
        } else if (perm[0] == 0u && perm[1] == 2u && perm[2] == 3u && perm[3] == 1u) {
            is_b2d = true; b2d_B = in_sh[0]; b2d_R = in_sh[1]; b2d_K = in_sh[2] * in_sh[3];
        } else if (perm[0] == 0u && perm[1] == 3u && perm[2] == 1u && perm[3] == 2u) {
            is_b2d = true; b2d_B = in_sh[0]; b2d_R = in_sh[1] * in_sh[2]; b2d_K = in_sh[3];
        }
    }

    // Fast path B: [B, C, M] -> [B, M, C] where input rows are M (wide) and output rows divide C.
    // Batches multiple output stripes in L1 and reads only a 2 KiB M-window per input row (C reads/batch).
    if (is_b2d && in_row_elems == b2d_K && b2d_R >= out_row_elems && (b2d_R % out_row_elems) == 0u &&
        out_h == b2d_B * b2d_K * (b2d_R / out_row_elems)) {
        const uint32_t C_b = b2d_R, M_b = b2d_K;
        const uint32_t sub_out = C_b / out_row_elems;
        const uint32_t win_bytes = (in_rps == 1u && in_stride > 2048u) ? 2048u : in_stride;
        const uint32_t arena_a = AT_MODEL_TIER3_BUF_ADDR;
        const uint32_t arena_b = AT_MODEL_TIER3_BUF_BYTES;
        if (arena_b >= win_bytes + out_stride) {
            const uint32_t win_buf = arena_a;
            const uint32_t out_batch_buf = arena_a + win_bytes;
            const uint32_t batch_cap = (arena_b - win_bytes) / out_stride;
            uint32_t os = s0;
            while (os < s1) {
                const uint32_t ho0 = os * out_rps;
                const uint32_t b_cur = (ho0 / sub_out) / M_b;
                const uint32_t m_min = (ho0 / sub_out) - b_cur * M_b;
                uint32_t os_end = os + 1u;
                uint32_t m_max = ((os_end * out_rps < out_h ? os_end * out_rps : out_h) - 1u) / sub_out;
                if (m_max / M_b == b_cur) {
                    m_max -= b_cur * M_b;
                    while (os_end < s1 && (os_end - os) < batch_cap) {
                        const uint32_t nxt_ho1 = ((os_end + 1u) * out_rps < out_h) ? ((os_end + 1u) * out_rps) : out_h;
                        const uint32_t nxt_bm = (nxt_ho1 - 1u) / sub_out;
                        if (nxt_bm / M_b != b_cur) break;
                        const uint32_t nxt_m = nxt_bm - b_cur * M_b;
                        if (in_rps == 1u && in_stride > 2048u && (nxt_m - m_min) >= 960u) break;
                        m_max = nxt_m;
                        ++os_end;
                    }
                    const uint32_t ho1 = (os_end * out_rps < out_h) ? (os_end * out_rps) : out_h;
                    for (uint32_t oss = os; oss < os_end; ++oss) {
                        const uint32_t r0 = oss * out_rps;
                        const uint32_t r1 = (r0 + out_rps < out_h) ? (r0 + out_rps) : out_h;
                        tier3_zero_tail(out_batch_buf + (oss - os) * out_stride, (r1 - r0) * out_row_bytes, out_stride);
                    }
                    uint32_t cached_si = 0xFFFFFFFFu;
                    uint32_t byte0 = (m_min * 2u) & ~63u;
                    if (in_rps == 1u && in_stride > 2048u && byte0 + 2048u > in_stride) byte0 = in_stride - 2048u;
                    for (uint32_t ci = 0u; ci < C_b; ++ci) {
                        const uint32_t h_sub = ci / out_row_elems;
                        const uint32_t d_col = ci - h_sub * out_row_elems;
                        const uint32_t rem0 = ho0 % sub_out;
                        const uint32_t first_ho = ho0 + ((h_sub >= rem0) ? (h_sub - rem0) : (sub_out + h_sub - rem0));
                        if (first_ho >= ho1) continue;
                        const uint32_t in_r = b_cur * C_b + ci;
                        const uint32_t si = in_r / in_rps;
                        const uint32_t lri = in_r - si * in_rps;
                        const uint16_t *s16 = nullptr;
                        if (in_rps == 1u && in_stride > 2048u) {
                            tier3_read_stripe_win(c, lyr.in_dram_base, in_stride, si, byte0, 2048u, win_buf);
                            s16 = (const uint16_t *)(win_buf + (m_min * 2u - byte0));
                        } else {
                            if (si != cached_si) {
                                tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, win_buf);
                                cached_si = si;
                            }
                            s16 = (const uint16_t *)(win_buf + lri * M_b * 2u) + m_min;
                        }
                        for (uint32_t ho = first_ho; ho < ho1; ho += sub_out) {
                            const uint32_t m_cur = (ho / sub_out) - b_cur * M_b;
                            const uint32_t oss = ho / out_rps;
                            const uint32_t lro = ho - oss * out_rps;
                            auto *o16 = (uint16_t *)(out_batch_buf + (oss - os) * out_stride + lro * out_row_bytes);
                            o16[d_col] = s16[m_cur - m_min];
                        }
                    }
                    for (uint32_t oss = os; oss < os_end; ++oss) {
                        tier3_write_stripe(c, lyr.out_dram_base, out_stride, oss, out_batch_buf + (oss - os) * out_stride);
                    }
                    os = os_end;
                    continue;
                }
                // Cross-batch single stripe fallback (rare boundary stripe).
                const uint32_t ho1 = (os_end * out_rps < out_h) ? (os_end * out_rps) : out_h;
                tier3_zero_tail(out_batch_buf, (ho1 - ho0) * out_row_bytes, out_stride);
                for (uint32_t ho = ho0; ho < ho1; ++ho) {
                    const uint32_t h_sub = ho % sub_out;
                    const uint32_t bm = ho / sub_out;
                    const uint32_t b_i = bm / M_b;
                    const uint32_t m_i = bm - b_i * M_b;
                    auto *o16 = (uint16_t *)(out_batch_buf + (ho - ho0) * out_row_bytes);
                    uint32_t b0 = (m_i * 2u) & ~63u;
                    if (in_rps == 1u && in_stride > 2048u && b0 + 2048u > in_stride) b0 = in_stride - 2048u;
                    for (uint32_t d_col = 0u; d_col < out_row_elems; ++d_col) {
                        const uint32_t in_r = b_i * C_b + h_sub * out_row_elems + d_col;
                        const uint32_t si = in_r / in_rps;
                        const uint32_t lri = in_r - si * in_rps;
                        if (in_rps == 1u && in_stride > 2048u) {
                            tier3_read_stripe_win(c, lyr.in_dram_base, in_stride, si, b0, 2048u, win_buf);
                            o16[d_col] = *((const uint16_t *)(win_buf + (m_i * 2u - b0)));
                        } else {
                            tier3_read_stripe(c, lyr.in_dram_base, in_stride, si, win_buf);
                            o16[d_col] = ((const uint16_t *)(win_buf + lri * M_b * 2u))[m_i];
                        }
                    }
                }
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, out_batch_buf);
                ++os;
            }
            if (active > 1u) at_sync_active();
            return true;
        }
    }

    // Fast path A: [B, M, C] -> [B, C, M] where output rows are M and C is a multiple or divisor of in_row_elems.
    if (is_b2d && out_row_elems == b2d_R && out_h == b2d_B * b2d_K &&
        ((in_row_elems >= b2d_K && (in_row_elems % b2d_K) == 0u) ||
         (b2d_K > in_row_elems && (b2d_K % in_row_elems) == 0u))) {
        const uint32_t M_a = b2d_R, C_a = b2d_K;
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < out_h) ? (ho_start + out_rps) : out_h;
            tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
            uint32_t ho_cur = ho_start;
            while (ho_cur < ho_end) {
                const uint32_t b_cur = ho_cur / C_a;
                uint32_t ho_grp_end = ho_cur + 1u;
                while (ho_grp_end < ho_end && (ho_grp_end / C_a) == b_cur) ++ho_grp_end;
                if (in_row_elems >= C_a) {
                    const uint32_t pix_per_in_row = in_row_elems / C_a;
                    const uint32_t m_base_global = b_cur * M_a;
                    const uint32_t si0 = (m_base_global / pix_per_in_row) / in_rps;
                    const uint32_t si1 = ((m_base_global + M_a - 1u) / pix_per_in_row) / in_rps + 1u;
                    for (uint32_t si = si0; si < si1; ++si) {
                        const auto *s16 = (const uint16_t *)tier3_cache_get(c, in_cache, si);
                        const uint32_t p0 = si * in_rps * pix_per_in_row;
                        const uint32_t p1 = (si + 1u) * in_rps * pix_per_in_row;
                        const uint32_t m0 = (p0 > m_base_global) ? (p0 - m_base_global) : 0u;
                        const uint32_t m1 = (p1 < m_base_global + M_a) ? (p1 - m_base_global) : M_a;
                        for (uint32_t ho = ho_cur; ho < ho_grp_end; ++ho) {
                            const uint32_t ci = ho - b_cur * C_a;
                            auto *o16 = (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes);
                            for (uint32_t mi = m0; mi < m1; ++mi) {
                                o16[mi] = s16[(m_base_global + mi - p0) * C_a + ci];
                            }
                        }
                    }
                } else {
                    const uint32_t sub_in = C_a / in_row_elems;
                    const uint32_t r_base_b = b_cur * M_a * sub_in;
                    const uint32_t si0 = r_base_b / in_rps;
                    const uint32_t si1 = (r_base_b + M_a * sub_in - 1u) / in_rps + 1u;
                    for (uint32_t si = si0; si < si1; ++si) {
                        const auto *s16 = (const uint16_t *)tier3_cache_get(c, in_cache, si);
                        const uint32_t ir0 = si * in_rps;
                        const uint32_t ir1 = (ir0 + in_rps < r_base_b + M_a * sub_in) ? (ir0 + in_rps) : (r_base_b + M_a * sub_in);
                        const uint32_t lo = (ir0 > r_base_b) ? ir0 : r_base_b;
                        for (uint32_t ho = ho_cur; ho < ho_grp_end; ++ho) {
                            const uint32_t ci = ho - b_cur * C_a;
                            const uint32_t h_sub = ci / in_row_elems;
                            const uint32_t d_col = ci - h_sub * in_row_elems;
                            const uint32_t rem0 = (lo - r_base_b) % sub_in;
                            const uint32_t first_ir = lo + ((h_sub >= rem0) ? (h_sub - rem0) : (sub_in + h_sub - rem0));
                            auto *o16 = (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes);
                            for (uint32_t ir = first_ir; ir < ir1; ir += sub_in) {
                                const uint32_t mi = (ir - r_base_b) / sub_in;
                                o16[mi] = s16[(ir - ir0) * in_row_elems + d_col];
                            }
                        }
                    }
                }
                ho_cur = ho_grp_end;
            }
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
        if (active > 1u) at_sync_active();
        return true;
    }

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t ho_start = os * out_rps;
        const uint32_t ho_end = (ho_start + out_rps < out_h) ? (ho_start + out_rps) : out_h;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (ho_end - ho_start) * out_row_bytes, out_stride);
        }
        for (uint32_t ho = ho_start; ho < ho_end; ++ho) {
            auto *o16_row = out_dram ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes) : nullptr;
            const uint32_t dst_row_a = lyr.output_l1_addr + ho * out_row_elems * 4u;
            auto *o32_row = (!out_dram)
                                ? ((tile == 0u) ? (float *)dst_row_a : (float *)(local_stage_addr + (dst_row_a & 15u)))
                                : nullptr;

            if (fast_inner) {
                for (uint32_t e = 0u; e < out_row_elems; e += d3) {
                    uint32_t tmp = (ho * out_row_elems + e) / d3;
                    const uint32_t o2 = tmp % out_sh[2]; tmp /= out_sh[2];
                    const uint32_t o1 = tmp % out_sh[1]; tmp /= out_sh[1];
                    const uint32_t o0 = tmp;
                    uint32_t ic[4] = {0u, 0u, 0u, 0u};
                    ic[perm[0]] = o0; ic[perm[1]] = o1; ic[perm[2]] = o2;
                    const uint32_t in_flat0 = ic[0] * in_s0 + ic[1] * in_s1 + ic[2] * in_s2;
                    uint32_t j = 0u;
                    while (j < d3) {
                        const uint32_t in_f = in_flat0 + j;
                        const uint32_t hi = in_f / in_row_elems;
                        const uint32_t off = in_f - hi * in_row_elems;
                        const uint32_t run = (d3 - j < in_row_elems - off) ? (d3 - j) : (in_row_elems - off);
                        if (in_dram) {
                            const uint32_t si = hi / in_rps;
                            const uint32_t lri = hi - si * in_rps;
                            const auto *s16 =
                                (const uint16_t *)(tier3_cache_get(c, in_cache, si) + (lri * in_row_elems + off) * 2u);
                            if (out_dram) {
                                for (uint32_t k = 0u; k < run; ++k) o16_row[e + j + k] = s16[k];
                            } else {
                                for (uint32_t k = 0u; k < run; ++k) o32_row[e + j + k] = at_bf16_to_f32(s16[k]);
                            }
                        } else {
                            const float *s32 = in32_base + in_f;
                            if (out_dram) {
                                for (uint32_t k = 0u; k < run; ++k) o16_row[e + j + k] = at_bh_pack_bf16(s32[k]);
                            } else {
                                for (uint32_t k = 0u; k < run; ++k) o32_row[e + j + k] = s32[k];
                            }
                        }
                        j += run;
                    }
                }
            } else {
                for (uint32_t e = 0u; e < out_row_elems; ++e) {
                    uint32_t tmp = ho * out_row_elems + e;
                    const uint32_t o3 = tmp % out_sh[3]; tmp /= out_sh[3];
                    const uint32_t o2 = tmp % out_sh[2]; tmp /= out_sh[2];
                    const uint32_t o1 = tmp % out_sh[1]; tmp /= out_sh[1];
                    const uint32_t o0 = tmp;
                    uint32_t ic[4];
                    ic[perm[0]] = o0; ic[perm[1]] = o1; ic[perm[2]] = o2; ic[perm[3]] = o3;
                    const uint32_t in_flat = ic[0] * in_s0 + ic[1] * in_s1 + ic[2] * in_s2 + ic[3];
                    if (in_dram) {
                        const uint32_t hi = in_flat / in_row_elems;
                        const uint32_t off = in_flat - hi * in_row_elems;
                        const uint32_t si = hi / in_rps;
                        const uint32_t lri = hi - si * in_rps;
                        const uint16_t v16 =
                            *((const uint16_t *)(tier3_cache_get(c, in_cache, si) + (lri * in_row_elems + off) * 2u));
                        if (out_dram) o16_row[e] = v16;
                        else o32_row[e] = at_bf16_to_f32(v16);
                    } else {
                        const float v32 = in32_base[in_flat];
                        if (out_dram) o16_row[e] = at_bh_pack_bf16(v32);
                        else o32_row[e] = v32;
                    }
                }
            }
            if (!out_dram) {
                FENCE_L1();
                if (tile != 0u) {
                    noc_write_sync(c->root_coord, dst_row_a, uint32_t(o32_row), out_row_elems * 4u);
                }
            }
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 BatchedMatMul: A[H_a, M, K] @ B[H_b, K, N] (or B^T when bmm_transpose_b != 0).
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_bmm_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t m_tot = lyr.m_logical;
    const bool row_batched = (lyr.batch_views > 1u);
    const uint32_t bv = row_batched ? lyr.batch_views : 1u;
    const uint32_t m_per_v = (row_batched && bv > 0u) ? (m_tot / bv) : m_tot;
    const uint32_t ha = row_batched ? 1u : (lyr.num_q_heads ? lyr.num_q_heads : 1u);
    const uint32_t hb = row_batched ? 1u : (lyr.num_kv_heads ? lyr.num_kv_heads : ha);
    const uint32_t kh = lyr.head_dim;
    const uint32_t nh = lyr.n_logical / ha;
    const bool tb = (lyr.bmm_transpose_b != 0u);
    const uint32_t b_rows_per_v = row_batched ? (tb ? nh : kh) : 0u;
    const bool has_scale = (lyr.attn_scale != 0.0f && lyr.attn_scale != 1.0f);

    const bool a_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.in_in_dram != 0u);
    const bool b_dram = (lyr.src1_in_dram != 0u);
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t a_rps = (a_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t a_stride = a_dram ? lyr.in_row_stride() : 0u;
    const uint32_t b_rps = (b_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t b_stride = b_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = lyr.n_logical * 2u;
    const uint32_t num_out_stripes = out_dram ? ((m_tot + out_rps - 1u) / out_rps) : m_tot;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, b_dram ? b_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    (void)t3_in_bytes;
    const uint32_t b_buf = (b_dram && t3_aux_bytes >= b_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
    uint32_t cached_a_s = 0xFFFFFFFFu;
    uint32_t cached_b_s = 0xFFFFFFFFu;
    const uint32_t b_row_elems = tb ? (hb * kh) : (hb * nh);
    const uint32_t max_nb = 6144u; // 24 KiB in local_stage_addr + 24 KiB for L1 output stage

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t r_start = os * out_rps;
        const uint32_t r_end = (r_start + out_rps < m_tot) ? (r_start + out_rps) : m_tot;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_bytes, out_stride);
        }
        for (uint32_t r = r_start; r < r_end; ++r) {
            const uint16_t *a16 = nullptr;
            const float *a32 = nullptr;
            if (a_dram) {
                const uint32_t sa = r / a_rps;
                const uint32_t lra = r - sa * a_rps;
                if (sa != cached_a_s) {
                    tier3_read_stripe(c, lyr.in_dram_base, a_stride, sa, t3_in_addr);
                    cached_a_s = sa;
                }
                a16 = (const uint16_t *)(t3_in_addr + lra * (ha * kh) * 2u);
            } else {
                a32 = (const float *)lyr.input_l1_addr + r * (ha * kh);
            }
            const uint32_t b_row_base = (row_batched && m_per_v > 0u) ? ((r / m_per_v) * b_rows_per_v) : 0u;
            for (uint32_t h = 0u; h < ha; ++h) {
                const uint32_t bh = (h * hb) / ha;
                if (tb) {
                    for (uint32_t n = 0u; n < nh; ++n) {
                        const uint32_t b_row = b_row_base + n;
                        const uint16_t *b16 = nullptr;
                        const float *b32 = nullptr;
                        if (b_dram) {
                            const uint32_t sb = b_row / b_rps;
                            const uint32_t lrb = b_row - sb * b_rps;
                            if (sb != cached_b_s) {
                                tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                                cached_b_s = sb;
                            }
                            b16 = (const uint16_t *)(b_buf + (lrb * b_row_elems + bh * kh) * 2u);
                        } else {
                            b32 = (const float *)lyr.src1_l1_addr + b_row * b_row_elems + bh * kh;
                        }
                        float dot = 0.0f;
                        for (uint32_t k = 0u; k < kh; ++k) {
                            const float va = a_dram ? at_bf16_to_f32(a16[h * kh + k]) : a32[h * kh + k];
                            const float vb = b_dram ? at_bf16_to_f32(b16[k]) : b32[k];
                            dot = q4_fma(va, vb, dot);
                        }
                        if (has_scale) dot = q4_mul(dot, lyr.attn_scale);
                        if (out_dram) {
                            ((uint16_t *)t3_out_addr)[(r - r_start) * lyr.n_logical + h * nh + n] = at_bh_pack_bf16(dot);
                        } else {
                            ((float *)local_stage_addr)[n] = dot;
                        }
                    }
                    if (!out_dram) {
                        const uint32_t dst_a = lyr.output_l1_addr + (r * lyr.n_logical + h * nh) * 4u;
                        if (tile == 0u) {
                            auto *d32 = (float *)dst_a;
                            const auto *s32 = (const float *)local_stage_addr;
                            for (uint32_t n = 0u; n < nh; ++n) d32[n] = s32[n];
                            FENCE_L1();
                        } else {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, dst_a, local_stage_addr, nh * 4u);
                        }
                    }
                } else {
                    for (uint32_t n0 = 0u; n0 < nh; n0 += max_nb) {
                        const uint32_t nb = (nh - n0 < max_nb) ? (nh - n0) : max_nb;
                        auto *acc = (float *)local_stage_addr;
                        for (uint32_t j = 0u; j < nb; ++j) acc[j] = 0.0f;
                        for (uint32_t k = 0u; k < kh; ++k) {
                            const float va = a_dram ? at_bf16_to_f32(a16[h * kh + k]) : a32[h * kh + k];
                            const uint32_t b_row = b_row_base + k;
                            const uint16_t *b16 = nullptr;
                            const float *b32 = nullptr;
                            if (b_dram) {
                                const uint32_t sb = b_row / b_rps;
                                const uint32_t lrb = b_row - sb * b_rps;
                                if (sb != cached_b_s) {
                                    tier3_read_stripe(c, lyr.src1_dram_base, b_stride, sb, b_buf);
                                    cached_b_s = sb;
                                }
                                b16 = (const uint16_t *)(b_buf + (lrb * b_row_elems + bh * nh + n0) * 2u);
                            } else {
                                b32 = (const float *)lyr.src1_l1_addr + b_row * b_row_elems + bh * nh + n0;
                            }
                            for (uint32_t j = 0u; j < nb; ++j) {
                                const float vb = b_dram ? at_bf16_to_f32(b16[j]) : b32[j];
                                acc[j] = q4_fma(va, vb, acc[j]);
                            }
                        }
                        if (has_scale) {
                            for (uint32_t j = 0u; j < nb; ++j) acc[j] = q4_mul(acc[j], lyr.attn_scale);
                        }
                        if (out_dram) {
                            auto *o16 = (uint16_t *)(t3_out_addr + ((r - r_start) * lyr.n_logical + h * nh + n0) * 2u);
                            for (uint32_t j = 0u; j < nb; ++j) o16[j] = at_bh_pack_bf16(acc[j]);
                        } else {
                            const uint32_t dst_a = lyr.output_l1_addr + (r * lyr.n_logical + h * nh + n0) * 4u;
                            if (tile == 0u) {
                                auto *d32 = (float *)dst_a;
                                for (uint32_t j = 0u; j < nb; ++j) d32[j] = acc[j];
                                FENCE_L1();
                            } else {
                                FENCE_L1();
                                noc_write_sync(c->root_coord, dst_a, local_stage_addr, nb * 4u);
                            }
                        }
                    }
                }
            }
        }
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

// Model-agnostic Tier-3 Gather / Embedding lookup across DRAM/L1 table & index sources.
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_gather_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t m_rows = lyr.m_logical;
    const uint32_t c_dim = lyr.n_logical;
    const uint32_t vocab = lyr.im2col_h_in ? lyr.im2col_h_in : lyr.k_logical;
    const uint32_t idx_mode = lyr.gated_mode;
    const bool out_dram = (AT_MODEL_ALL_DRAM_ACTS != 0u) || (lyr.out_in_dram != 0u);
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
    const uint32_t out_row_bytes = c_dim * 2u;
    const uint32_t num_out_stripes = out_dram ? ((m_rows + out_rps - 1u) / out_rps) : m_rows;

    const uint32_t s0 = (tile * num_out_stripes) / active;
    const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
    if (s1 <= s0) {
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    if (idx_mode == 2u) {
        // Constant-index Gather along arbitrary axis: input is dynamic table [outer, src_dim, inner],
        // aux holds dst_dim int32 indices.
        const uint32_t src_dim = lyr.im2col_h_in ? lyr.im2col_h_in : 1u;
        const uint32_t dst_dim = lyr.im2col_h_out ? lyr.im2col_h_out : 1u;
        const uint32_t outer = lyr.batch_views ? lyr.batch_views : 1u;
        const uint32_t inner = lyr.im2col_c_in ? lyr.im2col_c_in : 1u;
        const bool last_axis = (inner == 1u) && (m_rows == outer) && (c_dim == dst_dim);
        const uint32_t sub_rows = (!last_axis && c_dim > 0u && inner >= c_dim) ? (inner / c_dim) : 1u;
        const bool tbl_dram = (lyr.in_in_dram != 0u);
        const uint32_t tbl_rps = (tbl_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
        const uint32_t tbl_stride = tbl_dram ? lyr.in_row_stride() : 0u;
        const uint32_t idx_bytes_raw = dst_dim * 4u;
        const uint32_t idx_read_b = at_align64((idx_bytes_raw >= 2048u) ? idx_bytes_raw : 2048u);
        const uint32_t in_need = tbl_dram ? tbl_stride : 0u;
        const uint32_t out_need = out_dram ? out_stride : 0u;
        uint32_t aux_req = 0u;
        if (lyr.aux_in_dram != 0u && AT_MODEL_TIER3_BUF_BYTES > in_need + out_need) {
            const uint32_t avail_aux = AT_MODEL_TIER3_BUF_BYTES - in_need - out_need;
            if (avail_aux >= idx_read_b) aux_req = idx_read_b;
        }
        uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
        tier3_partition_buf(out_need, aux_req, t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
        const uint32_t idx_buf = (lyr.aux_in_dram != 0u)
                                     ? ((t3_aux_bytes >= idx_read_b) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR)
                                     : lyr.aux_l1_addr;
        if (lyr.aux_in_dram != 0u) {
            tier3_read_aux(c, tile, lyr.aux_dram_base, 0u, idx_read_b, idx_buf);
        }
        const auto *cidx = (const int32_t *)idx_buf;
        Tier3StripeCache tbl_cache{};
        if (tbl_dram) {
            tier3_cache_init(tbl_cache, t3_in_addr, t3_in_bytes, lyr.in_dram_base, tbl_stride);
        }
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t r_start = os * out_rps;
            const uint32_t r_end = (r_start + out_rps < m_rows) ? (r_start + out_rps) : m_rows;
            if (out_dram) {
                tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_bytes, out_stride);
            }
            for (uint32_t r = r_start; r < r_end; ++r) {
                if (last_axis) {
                    const uint16_t *t16 = nullptr;
                    const float *t32 = nullptr;
                    if (tbl_dram) {
                        const uint32_t st = r / tbl_rps;
                        const uint32_t lrt = r - st * tbl_rps;
                        t16 = (const uint16_t *)(tier3_cache_get(c, tbl_cache, st) + lrt * src_dim * 2u);
                    } else {
                        t32 = (const float *)lyr.input_l1_addr + r * src_dim;
                    }
                    if (out_dram) {
                        auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                        for (uint32_t d = 0u; d < dst_dim; ++d) {
                            int32_t idx = cidx[d];
                            if (idx < 0) idx = 0;
                            if (uint32_t(idx) >= src_dim) idx = int32_t(src_dim - 1u);
                            o16[d] = t16 ? t16[idx] : at_bh_pack_bf16(t32[idx]);
                        }
                    } else {
                        const uint32_t dst_a = lyr.output_l1_addr + r * c_dim * 4u;
                        const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                        auto *dst32 = (float *)stg_a;
                        for (uint32_t d = 0u; d < dst_dim; ++d) {
                            int32_t idx = cidx[d];
                            if (idx < 0) idx = 0;
                            if (uint32_t(idx) >= src_dim) idx = int32_t(src_dim - 1u);
                            dst32[d] = t16 ? at_bf16_to_f32(t16[idx]) : t32[idx];
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, dst_a, stg_a, c_dim * 4u);
                        }
                    }
                } else {
                    const uint32_t sr = (sub_rows > 1u) ? (r % sub_rows) : 0u;
                    const uint32_t tmp = (sub_rows > 1u) ? (r / sub_rows) : r;
                    const uint32_t o = tmp / dst_dim;
                    const uint32_t d = tmp - o * dst_dim;
                    int32_t idx = cidx[d];
                    if (idx < 0) idx = 0;
                    if (uint32_t(idx) >= src_dim) idx = int32_t(src_dim - 1u);
                    const uint32_t src_r = (o * src_dim + uint32_t(idx)) * sub_rows + sr;
                    const uint16_t *t16 = nullptr;
                    const float *t32 = nullptr;
                    if (tbl_dram) {
                        const uint32_t st = src_r / tbl_rps;
                        const uint32_t lrt = src_r - st * tbl_rps;
                        t16 = (const uint16_t *)(tier3_cache_get(c, tbl_cache, st) + lrt * c_dim * 2u);
                    } else {
                        t32 = (const float *)lyr.input_l1_addr + src_r * c_dim;
                    }
                    if (out_dram) {
                        auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                        if (t16) {
                            for (uint32_t i = 0u; i < c_dim; ++i) o16[i] = t16[i];
                        } else {
                            for (uint32_t i = 0u; i < c_dim; ++i) o16[i] = at_bh_pack_bf16(t32[i]);
                        }
                    } else {
                        const uint32_t dst_a = lyr.output_l1_addr + r * c_dim * 4u;
                        const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                        auto *dst32 = (float *)stg_a;
                        if (t16) {
                            for (uint32_t i = 0u; i < c_dim; ++i) dst32[i] = at_bf16_to_f32(t16[i]);
                        } else {
                            for (uint32_t i = 0u; i < c_dim; ++i) dst32[i] = t32[i];
                        }
                        if (tile != 0u) {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, dst_a, stg_a, c_dim * 4u);
                        }
                    }
                }
            }
            if (!out_dram && tile == 0u) FENCE_L1();
            if (out_dram) {
                tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
            }
        }
        if (out_dram && active > 1u) at_sync_active();
        return out_dram;
    }

    const bool tbl_in_aux_dram = (lyr.aux_in_dram != 0u);
    const bool tbl_in_aux_l1 = (!tbl_in_aux_dram) && (lyr.aux_l1_addr != 0u);
    const bool tbl_from_aux = tbl_in_aux_dram || tbl_in_aux_l1;
    const bool tbl_in_dram = (!tbl_from_aux) && (lyr.in_in_dram != 0u);
    const bool idx_in_dram = tbl_from_aux ? (lyr.in_in_dram != 0u) : (lyr.src1_in_dram != 0u);

    const uint32_t idx_base = tbl_from_aux ? lyr.in_dram_base : lyr.src1_dram_base;
    const uint32_t idx_stride = idx_in_dram ? (tbl_from_aux ? lyr.in_row_stride() : lyr.src1_row_stride()) : 0u;
    const uint32_t idx_rps =
        idx_in_dram ? (tbl_from_aux ? (lyr.in_rows_per_stripe ? lyr.in_rows_per_stripe : 1u)
                                    : (lyr.src1_rows_per_stripe ? lyr.src1_rows_per_stripe : 1u))
                    : 1u;
    const uint32_t idx_l1_addr = tbl_from_aux ? lyr.input_l1_addr : lyr.src1_l1_addr;
    const uint32_t tbl_rps = (tbl_in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t tbl_stride = tbl_in_dram ? lyr.in_row_stride() : 0u;

    const bool aux_tbl_bf16 = tbl_in_aux_dram && (lyr.aux_dram_bytes == vocab * c_dim * 2u);
    const uint32_t aux_row_bytes = c_dim * (aux_tbl_bf16 ? 2u : 4u);
    const uint32_t aux_total_pad =
        tbl_in_aux_dram ? at_align64((lyr.aux_dram_bytes >= 2048u) ? lyr.aux_dram_bytes : 2048u) : 0u;
    const uint32_t aux_chunk_cap = at_align64((aux_row_bytes + 64u > 4096u) ? (aux_row_bytes + 64u) : 4096u);

    uint32_t t3_in_addr = 0u, t3_in_bytes = 0u, t3_out_addr = 0u, t3_aux_addr = 0u, t3_aux_bytes = 0u;
    tier3_partition_buf(out_dram ? out_stride : 0u, idx_in_dram ? idx_stride : 0u,
                        t3_in_addr, t3_in_bytes, t3_out_addr, t3_aux_addr, t3_aux_bytes);
    const uint32_t idx_buf = (idx_in_dram && t3_aux_bytes >= idx_stride) ? t3_aux_addr : AT_MODEL_X_TILED_ADDR;
    uint32_t cached_idx_s = 0xFFFFFFFFu;
    Tier3StripeCache tbl_cache{};
    if (tbl_in_dram) {
        tier3_cache_init(tbl_cache, t3_in_addr, t3_in_bytes, lyr.in_dram_base, tbl_stride);
    }

    for (uint32_t os = s0; os < s1; ++os) {
        const uint32_t r_start = os * out_rps;
        const uint32_t r_end = (r_start + out_rps < m_rows) ? (r_start + out_rps) : m_rows;
        if (out_dram) {
            tier3_zero_tail(t3_out_addr, (r_end - r_start) * out_row_bytes, out_stride);
        }
        for (uint32_t r = r_start; r < r_end; ++r) {
            int32_t idx = 0;
            if (idx_in_dram) {
                const uint32_t si = r / idx_rps;
                const uint32_t lri = r - si * idx_rps;
                if (si != cached_idx_s) {
                    tier3_read_stripe(c, idx_base, idx_stride, si, idx_buf);
                    cached_idx_s = si;
                }
                const uint16_t raw = ((const uint16_t *)idx_buf)[lri];
                idx = (idx_mode == 1u) ? int32_t(raw) : at_f32_floor_to_i32(at_bf16_to_f32(raw));
            } else {
                const uint32_t raw = ((const uint32_t *)idx_l1_addr)[r];
                idx = (idx_mode == 1u) ? int32_t(raw) : at_f32_floor_to_i32(q4_float(raw));
            }
            if (idx < 0) idx = 0;
            if (vocab > 0u && uint32_t(idx) >= vocab) idx = int32_t(vocab - 1u);

            const uint16_t *t16 = nullptr;
            const float *t32 = nullptr;
            if (tbl_in_aux_dram) {
                const uint32_t byte_off = uint32_t(idx) * aux_row_bytes;
                uint32_t blk_off = byte_off & ~63u;
                uint32_t rem = (aux_total_pad > blk_off) ? (aux_total_pad - blk_off) : 0u;
                if (rem < 2048u) {
                    blk_off = (aux_total_pad >= 2048u) ? ((aux_total_pad - 2048u) & ~63u) : 0u;
                    rem = aux_total_pad - blk_off;
                }
                uint32_t chunk_b = (rem < aux_chunk_cap) ? rem : aux_chunk_cap;
                if (chunk_b < 2048u) chunk_b = 2048u;
                tier3_read_aux(c, tile, lyr.aux_dram_base, blk_off, chunk_b, t3_in_addr);
                if (aux_tbl_bf16) t16 = (const uint16_t *)(t3_in_addr + (byte_off - blk_off));
                else t32 = (const float *)(t3_in_addr + (byte_off - blk_off));
            } else if (tbl_in_aux_l1) {
                t32 = (const float *)lyr.aux_l1_addr + uint32_t(idx) * c_dim;
            } else if (tbl_in_dram) {
                const uint32_t st = uint32_t(idx) / tbl_rps;
                const uint32_t lrt = uint32_t(idx) - st * tbl_rps;
                t16 = (const uint16_t *)(tier3_cache_get(c, tbl_cache, st) + lrt * c_dim * 2u);
            } else {
                t32 = (const float *)lyr.input_l1_addr + uint32_t(idx) * c_dim;
            }

            if (out_dram) {
                auto *o16 = (uint16_t *)(t3_out_addr + (r - r_start) * out_row_bytes);
                if (t16) {
                    for (uint32_t i = 0u; i < c_dim; ++i) o16[i] = t16[i];
                } else {
                    for (uint32_t i = 0u; i < c_dim; ++i) o16[i] = at_bh_pack_bf16(t32[i]);
                }
            } else {
                const uint32_t dst_a = lyr.output_l1_addr + r * c_dim * 4u;
                const uint32_t stg_a = (tile == 0u) ? dst_a : (local_stage_addr + (dst_a & 15u));
                auto *dst32 = (float *)stg_a;
                if (t16) {
                    for (uint32_t i = 0u; i < c_dim; ++i) dst32[i] = at_bf16_to_f32(t16[i]);
                } else {
                    for (uint32_t i = 0u; i < c_dim; ++i) dst32[i] = t32[i];
                }
                if (tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, dst_a, stg_a, c_dim * 4u);
                }
            }
        }
        if (!out_dram && tile == 0u) FENCE_L1();
        if (out_dram) {
            tier3_write_stripe(c, lyr.out_dram_base, out_stride, os, t3_out_addr);
        }
    }
    if (out_dram && active > 1u) at_sync_active();
    return out_dram;
}

[[gnu::noinline, gnu::optimize("Os")]] static bool run_tier3_op(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    at_fpu_dyn_dirty = true;
    if constexpr (at_has_op(AT_KOP_LINEAR_FUSED)) {
        if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
            return run_linear_tier3_ws(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_FLASH_ATTN)) {
        if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
            return run_flash_attn_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_NORM)) {
        if (lyr.op_kind == AT_KOP_NORM) {
            return run_norm_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_ADARMS_NORM)) {
        if (lyr.op_kind == AT_KOP_ADARMS_NORM) {
            return run_adarms_norm_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_ROPE)) {
        if (lyr.op_kind == AT_KOP_ROPE) {
            return run_rope_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_SLICE)) {
        if (lyr.op_kind == AT_KOP_SLICE) {
            return run_slice_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_TRANSPOSE)) {
        if (lyr.op_kind == AT_KOP_TRANSPOSE) {
            return run_transpose_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_BMM)) {
        if (lyr.op_kind == AT_KOP_BMM) {
            return run_bmm_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_GATHER)) {
        if (lyr.op_kind == AT_KOP_GATHER) {
            return run_gather_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_CONV2D_STREAM)) {
        if (lyr.op_kind == AT_KOP_CONV2D_STREAM) {
            return run_conv2d_stream(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_FOCUS_S2D)) {
        if (lyr.op_kind == AT_KOP_FOCUS_S2D) {
            return run_focus_s2d_stream(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_POOL2D)) {
        if (lyr.op_kind == AT_KOP_POOL2D) {
            return run_pool2d_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_RESIZE)) {
        if (lyr.op_kind == AT_KOP_RESIZE) {
            return run_resize_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_CONCAT_C)) {
        if (lyr.op_kind == AT_KOP_CONCAT_C) {
            return run_concat_c_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_GATED_ACT)) {
        if (lyr.op_kind == AT_KOP_GATED_ACT) {
            return run_gated_act_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    if constexpr (at_has_op(AT_KOP_GRID_SAMPLE)) {
        if (lyr.op_kind == AT_KOP_GRID_SAMPLE) {
            return run_grid_sample_tier3(tile, active, c, lyr, local_stage_addr);
        }
    }
    return false;
}

#endif // AT_MODEL_HAS_TIER3_ACT

static uint64_t at_last_run_cycles;

[[gnu::noinline]] static void op_run_model(uint32_t dma_in_flag, uint32_t loop_arg) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (tile >= active) {
        return;
    }
    const uint32_t loops = (loop_arg > 0u) ? loop_arg : 1u;
    uint64_t run_cyc64 = 0ULL;
    uint32_t run_last_clk = wall_clock();

    // Optional zero-BAR0 host DMA input fetch on Tile 0 (Design (A) global-landed guarded).
    if constexpr (AT_MODEL_INPUT_IN_DRAM == 0u) {
        if (!tile && dma_in_flag != 0u) {
            const uint64_t host_dma = (uint64_t(c->host_out_hi) << 32) | uint64_t(c->host_out_lo);
            if (host_dma != 0u) {
                at_noc_read_pcie(c->pcie_coord, host_dma + AT_HOST_DMA_IN_OFFSET, AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_BYTES, 0x51u);
                FENCE();
            }
        }

        // Broadcast model input from root tile 0 to active tiles once at inference entry.
        if (active > 1u) {
            if (!tile) {
                FENCE_L1();
                mcast_write_active(AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_BYTES);
            }
            at_sync_active();
        }
    }

    // 48 KiB per-tile non-root staging inside AT_SHARED_ADDR [0x024000..0x030000).
    const uint32_t local_stage_addr = AT_SHARED_ADDR + 0x1000u;

    // Cache last packed x_tiled source (+ m_groups) so fanout branches and out_to_xtiled consumers skip packing.
    uint32_t last_xt_src = 0u;
    uint32_t last_xt_m = 0u;
    uint32_t last_xt_k = 0u;
    uint32_t last_xt_mg = 1u;
    uint32_t last_xt_bias = 0u;

    // Inter-layer asynchronous NCRISC DRAM prefetcher state.
    uint32_t prefetched_dram_layer = 0xFFFFFFFFu;
    uint32_t prefetched_dram_buf = 0u;
    uint32_t prefetched_nseq = 0u;
    const auto maybe_prefetch_dram_layer = [&](uint32_t tgt_l) {
        if constexpr (AT_MODEL_HAS_LINEAR_DRAM > 0u) {
            at_issue_dram_prefetch(tile, c, tgt_l, 0u,
                                   prefetched_dram_layer, prefetched_dram_buf, prefetched_nseq);
        } else {
            (void)tgt_l;
        }
    };

    for (uint32_t loop_i = 0u; loop_i < loops; ++loop_i) {
        if (loop_i > 0u) {
            last_xt_src = 0u;
            last_xt_m = 0u;
            last_xt_k = 0u;
            last_xt_mg = 1u;
            last_xt_bias = 0u;
            if constexpr (AT_MODEL_INPUT_IN_DRAM == 0u && AT_MODEL_OUTPUT_IN_DRAM == 0u) {
                if (!tile) {
                    if constexpr (AT_MODEL_INPUT_BYTES == AT_MODEL_OUTPUT_BYTES &&
                                  AT_MODEL_INPUT_L1_ADDR != AT_MODEL_OUTPUT_L1_ADDR) {
                        constexpr bool overlap =
                            (AT_MODEL_INPUT_L1_ADDR < AT_MODEL_OUTPUT_L1_ADDR + AT_MODEL_OUTPUT_BYTES) &&
                            (AT_MODEL_OUTPUT_L1_ADDR < AT_MODEL_INPUT_L1_ADDR + AT_MODEL_INPUT_BYTES);
                        if constexpr (!overlap) {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, AT_MODEL_INPUT_L1_ADDR, AT_MODEL_OUTPUT_L1_ADDR,
                                           AT_MODEL_INPUT_BYTES);
                            FENCE();
                        } else {
                            auto *dst32 = (uint32_t *)AT_MODEL_INPUT_L1_ADDR;
                            const auto *src32 = (const uint32_t *)AT_MODEL_OUTPUT_L1_ADDR;
                            const uint32_t n32 = AT_MODEL_INPUT_BYTES >> 2;
                            if (AT_MODEL_INPUT_L1_ADDR < AT_MODEL_OUTPUT_L1_ADDR) {
                                for (uint32_t i = 0u; i < n32; ++i) dst32[i] = src32[i];
                            } else {
                                for (uint32_t i = n32; i > 0u; --i) dst32[i - 1u] = src32[i - 1u];
                            }
                            FENCE_L1();
                        }
                    }
                    if (active > 1u) {
                        FENCE_L1();
                        mcast_write_active(AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_BYTES);
                    }
                }
                if (active > 1u) {
                    at_sync_active();
                }
            }
        }

        // Prefetch layer 0 from GDDR6 DRAM on NoC0 immediately if layer 0 is DRAM-streamed.
        maybe_prefetch_dram_layer(0u);
#if AT_MODEL_LAYERS_IN_DRAM
        uint32_t desc_cached_blk = 0xFFFFFFFFu;
        constexpr uint32_t AT_LAYER_DESC_CACHE_ADDR = 0x01F000u;
        static_assert(AT_LAYER_DESC_CACHE_ADDR + 16u * sizeof(AtLayerDesc) <= AT_FAIL_SLOTS_ADDR,
                      "layer desc cache fits in free AT_CTRL tail");
#endif

    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const uint32_t lt0 = wall_clock();
        if (!tile) {
            run_cyc64 += uint64_t(uint32_t(lt0 - run_last_clk));
            run_last_clk = lt0;
        }
#if AT_MODEL_LAYERS_IN_DRAM
        const uint32_t desc_blk = l >> 4;
        if (desc_blk != desc_cached_blk) {
            const uint32_t l0 = desc_blk << 4;
            const uint32_t cnt = (AT_MODEL_NUM_LAYERS - l0 < 16u) ? (AT_MODEL_NUM_LAYERS - l0) : 16u;
            const uint32_t raw_b = cnt * uint32_t(sizeof(AtLayerDesc));
            const uint32_t rd_b = (raw_b >= 2048u) ? raw_b : 2048u;
            tier3_read_aux(c, tile, AT_MODEL_LAYERS_DRAM_BASE, l0 * uint32_t(sizeof(AtLayerDesc)), rd_b,
                           AT_LAYER_DESC_CACHE_ADDR);
            desc_cached_blk = desc_blk;
        }
        const AtLayerDesc &lyr = reinterpret_cast<const AtLayerDesc *>(AT_LAYER_DESC_CACHE_ADDR)[l & 15u];
#else
        const AtLayerDesc &lyr = AT_MODEL_LAYERS[l];
#endif

#if AT_MODEL_HAS_TIER3_ACT
        const bool is_tier3_step =
            (lyr.op_kind == AT_KOP_CONV2D_STREAM) ||
            (lyr.op_kind == AT_KOP_FOCUS_S2D) ||
            (lyr.op_kind == AT_KOP_SLICE) ||
            (lyr.op_kind == AT_KOP_TRANSPOSE) ||
            (lyr.in_in_dram != 0u) || (lyr.out_in_dram != 0u) ||
            (lyr.src1_in_dram != 0u) || (lyr.src2_in_dram != 0u) ||
            (lyr.res_in_dram != 0u) || (lyr.aux_in_dram != 0u);
        if (!is_tier3_step && lyr.dram_base_offset == 0xFFFFFFFFu && lyr.op_kind != AT_KOP_DRAM_LOAD) {
            maybe_prefetch_dram_layer(l + 1u);
        }
        if (is_tier3_step) {
            if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
                if (prefetched_dram_layer != 0xFFFFFFFFu) {
                    ncrisc_wait(prefetched_nseq);
                    prefetched_dram_layer = 0xFFFFFFFFu;
                }
            }
            last_xt_src = 0u;
            last_xt_mg = 0u;
            last_xt_bias = 0u;
            if (run_tier3_op(tile, active, c, lyr, local_stage_addr)) {
                if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                    const uint32_t dt = wall_clock() - lt0;
                    const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                    PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                }
                continue;
            }
        } else
#else
        // While any L1-pinned step executes, asynchronously prefetch the next DRAM layer's batch 0 on NCRISC.
        if (lyr.dram_base_offset == 0xFFFFFFFFu) {
            maybe_prefetch_dram_layer(l + 1u);
        }
#endif
        if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
            if constexpr (at_has_l1_op(AT_KOP_LINEAR_FUSED)) {
            bool ran_dram = false;
            bool row_ag_done = false;
            bool used_hw_bf16_1d = false;
            if constexpr (AT_MODEL_HAS_LINEAR_DRAM > 0u) {
                if (lyr.dram_base_offset != 0xFFFFFFFFu) {
                    run_linear_dram_pipelined(tile, active, c, lyr, local_stage_addr,
                                              last_xt_src, last_xt_m, last_xt_k, last_xt_mg, last_xt_bias,
                                              l, prefetched_dram_layer, prefetched_dram_buf, prefetched_nseq);
                    ran_dram = true;
                }
            }
            if (!ran_dram) {
            if (lyr.m_groups > 1u) {
                row_ag_done = run_linear_block2d(tile, active, c, lyr, local_stage_addr,
                                                 last_xt_src, last_xt_m, last_xt_k, last_xt_mg, last_xt_bias);
            } else {
            const AtTileShard sh = at_tile_shard(lyr, tile);
            const bool single_m_chunk = (lyr.m_logical <= 64u);
            const uint32_t k_tiles = lyr.k_padded / 16u;
            const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.activation != AT_ACT_NONE);
            const bool passthrough = (lyr.bias_l1_addr == 0u) && (lyr.residual_l1_addr == 0u) &&
                                     (lyr.activation == AT_ACT_NONE || hw_sfpu_act);
            const bool use_hw_bf16 = (lyr.native_bf16_out != 0u) && (lyr.out_to_xtiled != 0u) &&
                                     (lyr.out_count == 1u) && passthrough &&
                                     (lyr.next_m_groups == 1u) && single_m_chunk;
            used_hw_bf16_1d = use_hw_bf16;
            const uint32_t sh_n_start = uint32_t(sh.strip_start) * 16u;
            const uint32_t sh_n_count = uint32_t(sh.strip_count) * 16u;

            for (uint32_t m0 = 0u; m0 < lyr.m_logical; m0 += 64u) {
                const uint32_t mb = (lyr.m_logical - m0 < 64u) ? (lyr.m_logical - m0) : 64u;
                const uint32_t nt = (mb + 7u) & ~7u;
                const bool xt_hit = single_m_chunk && (lyr.pre_norm == AT_NORM_NONE) &&
                                    (lyr.input_l1_addr == last_xt_src) &&
                                    (lyr.m_logical == last_xt_m) && (lyr.k_logical == last_xt_k) &&
                                    (last_xt_mg == 1u) && (lyr.bias_in_k == last_xt_bias);

                if (!xt_hit) {
                    const uint32_t chunk_in_addr = lyr.input_l1_addr + m0 * lyr.k_logical * 4u;
                    pack_to_xtiled_parallel(tile, active, c->root_coord, chunk_in_addr, lyr.pre_norm, lyr.norm_eps,
                                            mb, nt, lyr.k_logical, lyr.k_padded, local_stage_addr,
                                            1u, lyr.bias_in_k != 0u);
                    if (single_m_chunk && lyr.pre_norm == AT_NORM_NONE) {
                        last_xt_src = lyr.input_l1_addr;
                        last_xt_m = lyr.m_logical;
                        last_xt_k = lyr.k_logical;
                        last_xt_mg = 1u;
                        last_xt_bias = lyr.bias_in_k;
                    } else {
                        last_xt_src = 0u;
                        last_xt_mg = 0u;
                        last_xt_bias = 0u;
                    }
                }

                if (sh.strip_count > 0u) {
                    const uint32_t strip_xt_bytes = nt * 32u;
                    const uint32_t hw_dst_l1 = AT_MODEL_COMPACT_BF16_ADDR + uint32_t(sh.strip_start) * strip_xt_bytes;
                    AuturboStripDesc sd{};
                    sd.x_addr = AT_MODEL_X_TILED_ADDR;
                    sd.w_base = sh.pin_l1_addr;
                    sd.out_addr = (use_hw_bf16 && tile == 0u) ? hw_dst_l1 : AT_MODEL_STRIP_OUT_ADDR;
                    sd.w_strip_bytes = lyr.strip_bytes;
                    sd.n_strips = sh.strip_count;
                    sd.k_tiles = k_tiles;
                    sd.nt = nt;
                    sd.phases = lyr.fidelity;
                    sd.w_format = lyr.weight_format;
                    sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                    sd.out_format = use_hw_bf16 ? AT_FMT_BF16 : AT_FMT_FP32;
                    run_strip_local(sd);

                    if (use_hw_bf16) {
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, hw_dst_l1, AT_MODEL_STRIP_OUT_ADDR,
                                           uint32_t(sh.strip_count) * strip_xt_bytes);
                        }
                    } else if (lyr.out_to_xtiled != 0u) {
                        // DIRECT STRIP -> x_tiled BF16 FUSION (single_m_chunk guaranteed by scheduler).
                        const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                        const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
                        const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;
                        const uint32_t max_batch = (48u * 1024u) >= strip_xt_bytes ? ((48u * 1024u) / strip_xt_bytes) : 1u;
                        uint32_t s0 = 0u;
                        while (s0 < sh.strip_count) {
                            const uint32_t s1 = (s0 + max_batch < sh.strip_count) ? (s0 + max_batch) : sh.strip_count;
                            const uint32_t base_acks = noc_write_acks();
                            uint32_t exp_acks = 0u;
                            for (uint32_t s = s0; s < s1; ++s) {
                                const uint32_t g_s = uint32_t(sh.strip_start) + s;
                                const uint32_t dst_l1 = AT_MODEL_X_TILED_ADDR + g_s * strip_xt_bytes;
                                const uint32_t stg_l1 = (tile == 0u) ? dst_l1 : (local_stage_addr + (s - s0) * strip_xt_bytes);
                                auto *dst32 = (uint32_t *)stg_l1;
                                for (uint32_t r = 0u; r < mb; ++r) {
                                    const float *sr = strip_out + (s * nt + r) * 16u;
                                    uint32_t *dr = dst32 + r * 8u;
                                    if (passthrough) {
                                        for (uint32_t i = 0u; i < 16u; i += 2u) {
                                            const uint32_t b0 = at_pack_bf16(sr[i]);
                                            const uint32_t b1 = at_pack_bf16(sr[i + 1u]);
                                            dr[i >> 1] = b0 | (b1 << 16);
                                        }
                                    } else {
                                        for (uint32_t i = 0u; i < 16u; i += 2u) {
                                            const uint32_t c0 = g_s * 16u + i;
                                            const uint32_t c1 = c0 + 1u;
                                            float v0 = sr[i];
                                            float v1 = sr[i + 1u];
                                            if (bias_ptr) { v0 = q4_add(v0, bias_ptr[c0]); v1 = q4_add(v1, bias_ptr[c1]); }
                                            if (!hw_sfpu_act) {
                                                v0 = at_apply_activation(v0, lyr.activation);
                                                v1 = at_apply_activation(v1, lyr.activation);
                                            }
                                            if (res_ptr) {
                                                v0 = q4_add(v0, res_ptr[(m0 + r) * lyr.n_logical + c0]);
                                                v1 = q4_add(v1, res_ptr[(m0 + r) * lyr.n_logical + c1]);
                                            }
                                            dr[i >> 1] = uint32_t(at_pack_bf16(v0)) | (uint32_t(at_pack_bf16(v1)) << 16);
                                        }
                                    }
                                }
                                for (uint32_t r = mb; r < nt; ++r) {
                                    uint32_t *dr = dst32 + r * 8u;
                                    for (uint32_t w = 0u; w < 8u; ++w) dr[w] = 0u;
                                }
                                if (tile != 0u) {
                                    FENCE_L1();
                                    exp_acks += noc_write_async(c->root_coord, dst_l1, stg_l1, strip_xt_bytes);
                                }
                            }
                            if (tile == 0u) {
                                FENCE_L1();
                            } else if (exp_acks > 0u) {
                                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            }
                            s0 = s1;
                        }
                    } else if (lyr.out_count > 1u) {
                        gather_fp32_multi_output_coalesced(tile, c->my_coord, c->root_coord, local_stage_addr,
                                                           lyr, sh.strip_start, sh.strip_count, nt, mb, m0);
                    } else if (passthrough && (sh_n_start + sh_n_count <= lyr.n_logical) && ((lyr.n_logical & 3u) == 0u)) {
                        gather_fp32_run_coalesced(tile, c->my_coord, c->root_coord, local_stage_addr,
                                                  0u, sh.strip_count, nt, mb,
                                                  lyr.output_l1_addr, m0, lyr.n_logical, sh_n_start);
                    } else if (lyr.bias_l1_addr == 0u && lyr.residual_l1_addr != 0u &&
                               (lyr.activation == AT_ACT_NONE || hw_sfpu_act) &&
                               sh.strip_count == 1u && (sh_n_start + 16u <= lyr.n_logical)) {
                        const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                        const float *res_ptr = (const float *)lyr.residual_l1_addr;
                        if (tile == 0u) {
                            float *out_f32 = (float *)lyr.output_l1_addr;
                            for (uint32_t r = 0u; r < mb; ++r) {
                                const float *sr = strip_out + r * 16u;
                                const float *rr = res_ptr + (m0 + r) * lyr.n_logical + sh_n_start;
                                float *dr = out_f32 + (m0 + r) * lyr.n_logical + sh_n_start;
                                for (uint32_t i = 0u; i < 16u; i += 4u) {
                                    const float s0 = sr[i], s1 = sr[i + 1u], s2 = sr[i + 2u], s3 = sr[i + 3u];
                                    const float r0 = rr[i], r1 = rr[i + 1u], r2 = rr[i + 2u], r3 = rr[i + 3u];
                                    dr[i] = q4_add(s0, r0);
                                    dr[i + 1u] = q4_add(s1, r1);
                                    dr[i + 2u] = q4_add(s2, r2);
                                    dr[i + 3u] = q4_add(s3, r3);
                                }
                            }
                            FENCE_L1();
                        } else {
                            float *stg = (float *)local_stage_addr;
                            const uint32_t base_acks = noc_write_acks();
                            uint32_t exp_acks = 0u;
                            for (uint32_t r = 0u; r < mb; ++r) {
                                const float *sr = strip_out + r * 16u;
                                const float *rr = res_ptr + (m0 + r) * lyr.n_logical + sh_n_start;
                                float *dr = stg + r * 16u;
                                for (uint32_t i = 0u; i < 16u; i += 4u) {
                                    const float s0 = sr[i], s1 = sr[i + 1u], s2 = sr[i + 2u], s3 = sr[i + 3u];
                                    const float r0 = rr[i], r1 = rr[i + 1u], r2 = rr[i + 2u], r3 = rr[i + 3u];
                                    dr[i] = q4_add(s0, r0);
                                    dr[i + 1u] = q4_add(s1, r1);
                                    dr[i + 2u] = q4_add(s2, r2);
                                    dr[i + 3u] = q4_add(s3, r3);
                                }
                                FENCE_L1();
                                const uint32_t src_a = local_stage_addr + r * 64u;
                                const uint32_t dst_a = lyr.output_l1_addr + ((m0 + r) * lyr.n_logical + sh_n_start) * 4u;
                                exp_acks += noc_write_async(c->root_coord, dst_a, src_a, 64u);
                            }
                            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        }
                    } else {
                        const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                        const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
                        const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;
                        const uint32_t n_valid =
                            (sh_n_start + sh_n_count <= lyr.n_logical) ? sh_n_count : (lyr.n_logical - sh_n_start);
                        const uint32_t row_stg_b = sh_n_count * 4u;
                        const uint32_t max_r_batch = (48u * 1024u >= row_stg_b && row_stg_b > 0u) ? ((48u * 1024u) / row_stg_b) : 1u;
                        uint32_t rb0 = 0u;
                        while (rb0 < mb) {
                            const uint32_t rb1 = (rb0 + max_r_batch < mb) ? (rb0 + max_r_batch) : mb;
                            float *local_stage = (tile == 0u) ? (float *)lyr.output_l1_addr : (float *)local_stage_addr;
                            for (uint32_t r = rb0; r < rb1; ++r) {
                                for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                                    for (uint32_t i = 0u; i < 16u; ++i) {
                                        const uint32_t c_idx = (sh.strip_start + s) * 16u + i;
                                        if (c_idx >= lyr.n_logical) continue;
                                        float v = strip_out[(s * nt + r) * 16u + i];
                                        if (bias_ptr) v = q4_add(v, bias_ptr[c_idx]);
                                        if (!hw_sfpu_act) v = at_apply_activation(v, lyr.activation);
                                        if (res_ptr) v = q4_add(v, res_ptr[(m0 + r) * lyr.n_logical + c_idx]);
                                        if (tile == 0u) {
                                            local_stage[(m0 + r) * lyr.n_logical + c_idx] = v;
                                        } else {
                                            local_stage[(r - rb0) * sh_n_count + s * 16u + i] = v;
                                        }
                                    }
                                }
                            }
                            FENCE_L1();
                            if (tile != 0u) {
                                const uint32_t base_acks = noc_write_acks();
                                uint32_t exp_acks = 0u;
                                for (uint32_t r = rb0; r < rb1; ++r) {
                                    const uint32_t src_a = local_stage_addr + ((r - rb0) * sh_n_count) * 4u;
                                    const uint32_t dst_a = lyr.output_l1_addr + ((m0 + r) * lyr.n_logical + sh_n_start) * 4u;
                                    exp_acks += noc_write_async(c->root_coord, dst_a, src_a, n_valid * 4u);
                                }
                                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            }
                            rb0 = rb1;
                        }
                    }
                }
                if (m0 + 64u < lyr.m_logical && active > 1u) {
                    // Ensure all tiles finish reading x_tiled before next 64-row chunk overwrites it.
                    at_sync_active();
                }
            }
            } // end else (m_groups == 1)
            }

            if (lyr.out_to_xtiled != 0u) {
                const uint32_t nxt_mg = lyr.next_m_groups;
                const uint32_t nxt_max_m = (lyr.m_logical + nxt_mg - 1u) / nxt_mg;
                const uint32_t nxt_nt = (nxt_max_m + 7u) & ~7u;
                const uint32_t nxt_k_pad = (lyr.next_bias_in_k != 0u) ? ((lyr.n_logical + 64u) & ~63u) : lyr.n_padded;
                const uint32_t nxt_kt = nxt_k_pad >> 4;
                const uint32_t xt_out_bytes = nxt_mg * nxt_kt * nxt_nt * 32u;

                if (row_ag_done) {
#if AT_MODEL_LAYERS_IN_DRAM == 0u
                    const bool need_cross_row_fence =
                        (lyr.residual_l1_addr != 0u || lyr.shared_pack == 0u) &&
                        (l + 1u < AT_MODEL_NUM_LAYERS && AT_MODEL_LAYERS[l + 1u].row_local_allgather == 0u);
#else
                    const bool need_cross_row_fence = (lyr.residual_l1_addr != 0u || lyr.shared_pack == 0u);
#endif
                    if (need_cross_row_fence && active > 1u) {
                        at_sync_active();
                    }
                } else {
                    const bool staged_compact = ran_dram || (lyr.m_groups > 1u) || (nxt_mg > 1u) || used_hw_bf16_1d;
                    const auto stamp_next_bias = [&](uint32_t src_buf) {
                        if (lyr.next_bias_in_k == 0u) return;
                        const uint32_t valid_kt = lyr.n_padded >> 4;
                        if (nxt_kt > valid_kt) {
                            const uint32_t slice_u32 = nxt_kt * nxt_nt * 8u;
                            auto *sb32 = (uint32_t *)src_buf;
                            for (uint32_t g = 0u; g < nxt_mg; ++g) {
                                for (uint32_t kt = valid_kt; kt < nxt_kt; ++kt) {
                                    uint32_t *df = sb32 + g * slice_u32 + kt * nxt_nt * 8u;
                                    for (uint32_t w = 0u; w < nxt_nt * 8u; ++w) df[w] = 0u;
                                }
                            }
                        }
                        stamp_bias_one_xt(src_buf, lyr.m_logical, nxt_nt, lyr.n_logical, nxt_k_pad, nxt_mg);
                    };
                    if (active > 1u) {
                        at_sync_active();
                        if (!tile) {
                            if (staged_compact) {
                                // Multicast straight from AT_MODEL_COMPACT_BF16_ADDR -> AT_MODEL_X_TILED_ADDR on remote tiles,
                                // Hardware-DMA self-copy on Tile 0 (~1.5 us for 128 KiB).
                                stamp_next_bias(AT_MODEL_COMPACT_BF16_ADDR);
                                FENCE_L1();
                                mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                                noc_write_sync(c->root_coord, AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                                FENCE_L1();
                            } else {
                                stamp_next_bias(AT_MODEL_X_TILED_ADDR);
                                FENCE_L1();
                                mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_X_TILED_ADDR, xt_out_bytes);
                            }
                        }
                        at_sync_active();
                    } else if (staged_compact) {
                        stamp_next_bias(AT_MODEL_COMPACT_BF16_ADDR);
                        FENCE_L1();
                        noc_write_sync(c->root_coord, AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                        FENCE_L1();
                    } else if (lyr.next_bias_in_k != 0u) {
                        stamp_next_bias(AT_MODEL_X_TILED_ADDR);
                        FENCE_L1();
                    }
                }
                last_xt_src = lyr.output_l1_addr;
                last_xt_m = lyr.m_logical;
                last_xt_k = lyr.n_logical;
                last_xt_mg = nxt_mg;
                last_xt_bias = lyr.next_bias_in_k;
                if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                    const uint32_t dt = wall_clock() - lt0;
                    const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                    PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                }
                continue;
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_LINEAR_FUSED))
        } else if (lyr.op_kind == AT_KOP_NORM) {
            if constexpr (at_has_l1_op(AT_KOP_NORM)) {
            if (lyr.norm_to_xtiled != 0u) {
                // Zero-scatter fast path: row-parallel NORM directly into Tile 0 x_tiled + single mcast.
                pack_to_xtiled_parallel(tile, active, c->root_coord, lyr.input_l1_addr, lyr.pre_norm, lyr.norm_eps,
                                        lyr.m_logical, lyr.m_padded, lyr.k_logical, lyr.k_padded, local_stage_addr,
                                        1u, lyr.next_bias_in_k != 0u);
                last_xt_src = lyr.output_l1_addr;
                last_xt_m = lyr.m_logical;
                last_xt_k = lyr.k_logical;
                last_xt_mg = 1u;
                last_xt_bias = lyr.next_bias_in_k;
                if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                    const uint32_t dt = wall_clock() - lt0;
                    const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                    PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                }
                continue;
            }
            // Standard FP32 row-parallel NORM supporting REPLICATED and zero-NoC HEIGHT_SHARDED.
            const uint32_t r0 = (tile * lyr.m_logical) / active;
            const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
            const float *in_f32 = (const float *)lyr.input_l1_addr;
            const uint32_t row_bytes = lyr.k_logical * 4u;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t sr = (lyr.in_hs != 0u) ? (r - r0) : r;
                float *dst_row = (lyr.out_hs != 0u)
                                     ? ((float *)lyr.output_l1_addr + (r - r0) * lyr.k_logical)
                                     : ((tile == 0u) ? ((float *)lyr.output_l1_addr + r * lyr.k_logical)
                                                     : (float *)local_stage_addr);
                if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                    at_layernorm_folded(in_f32 + sr * lyr.k_logical, dst_row, lyr.k_logical, lyr.norm_eps);
                } else {
                    at_rmsnorm_folded(in_f32 + sr * lyr.k_logical, dst_row, lyr.k_logical, lyr.norm_eps);
                }
                if (lyr.out_hs == 0u && tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                }
            }
            if (lyr.out_hs != 0u || tile == 0u) {
                FENCE_L1();
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_NORM))
        } else if (lyr.op_kind == AT_KOP_ROPE) {
            if constexpr (at_has_l1_op(AT_KOP_ROPE)) {
            if (lyr.in_hs != 0u || lyr.out_hs != 0u) {
                const uint32_t r0 = (tile * lyr.m_logical) / active;
                const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
                const uint32_t dh = lyr.head_dim;
                const float *in_f32 = (const float *)lyr.input_l1_addr;
                const float *cs = (const float *)lyr.aux_l1_addr;
                const uint32_t row_bytes = lyr.n_logical * 4u;
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint32_t sr = (lyr.in_hs != 0u) ? (r - r0) : r;
                    float *dst_row = (lyr.out_hs != 0u)
                                         ? ((float *)lyr.output_l1_addr + (r - r0) * lyr.n_logical)
                                         : ((tile == 0u) ? ((float *)lyr.output_l1_addr + r * lyr.n_logical)
                                                         : (float *)local_stage_addr);
                    for (uint32_t h = 0u; h < lyr.num_q_heads; ++h) {
                        const uint32_t half = dh >> 1;
                        const float *x = in_f32 + sr * lyr.n_logical + h * dh;
                        const float *cp = cs + r * dh;
                        const float *sp = cp + half;
                        float *out_h = dst_row + h * dh;
                        for (uint32_t j = 0u; j < half; ++j) {
                            const float x1 = x[j], x2 = x[j + half];
                            out_h[j] = q4_sub(q4_mul(x1, cp[j]), q4_mul(x2, sp[j]));
                            out_h[j + half] = q4_add(q4_mul(x2, cp[j]), q4_mul(x1, sp[j]));
                        }
                    }
                    if (lyr.out_hs == 0u && tile != 0u) {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                    }
                }
                if (lyr.out_hs != 0u || tile == 0u) FENCE_L1();
            } else {
            // Position-major 2D (pos, head)-sharded split-half Dual-RoPE across active tiles.
            // Grouping by position `r` stages cos/sin[r] once in 1-cycle local SRAM across Q and K heads.
            const uint32_t h_tot = lyr.num_q_heads + ((lyr.out_count > 1u) ? lyr.num_kv_heads : 0u);
            const uint32_t total_work = lyr.m_logical * h_tot;
            const uint32_t w0 = (tile * total_work) / active;
            const uint32_t w1 = ((tile + 1u) * total_work) / active;
            if (w1 > w0) {
                const uint32_t dh = lyr.head_dim;
                const uint32_t half = dh >> 1;
                const uint32_t dh_bytes = dh * 4u;
                const float *in0_f32 = (const float *)lyr.input_l1_addr;
                const float *in1_f32 = (const float *)lyr.src1_l1_addr;
                const float *cs = (const float *)lyr.aux_l1_addr;
                float cs_loc[128];
                uint32_t cached_r = 0xFFFFFFFFu;
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t w = w0; w < w1; ++w) {
                    const uint32_t r = w / h_tot;
                    const uint32_t hi = w - r * h_tot;
                    const bool is_b1 = (lyr.out_count > 1u) && (hi >= lyr.num_q_heads);
                    const uint32_t h = is_b1 ? (hi - lyr.num_q_heads) : hi;
                    const uint32_t n_h = is_b1 ? lyr.num_kv_heads : lyr.num_q_heads;
                    const float *in_p = is_b1 ? in1_f32 : in0_f32;
                    const uint32_t out_base = is_b1 ? lyr.out_l1_addrs[1] : lyr.out_l1_addrs[0];
                    const uint32_t out_n = is_b1 ? lyr.out_n_logical[1] : lyr.out_n_logical[0];
                    if (dh <= 128u && r != cached_r) {
                        const float *csr = cs + r * dh;
                        for (uint32_t d = 0u; d < dh; ++d) cs_loc[d] = csr[d];
                        cached_r = r;
                    }
                    const float *c_ptr = (dh <= 128u) ? cs_loc : (cs + r * dh);
                    const float *s_ptr = c_ptr + half;
                    const float *x = in_p + r * (n_h * dh) + h * dh;
                    float *dst = (tile == 0u) ? ((float *)out_base + r * out_n + h * dh)
                                              : ((float *)local_stage_addr + (w - w0) * dh);
                    for (uint32_t j = 0u; j < half; ++j) {
                        const float x1 = x[j];
                        const float x2 = x[j + half];
                        const float cj = c_ptr[j];
                        const float sj = s_ptr[j];
                        dst[j] = q4_sub(q4_mul(x1, cj), q4_mul(x2, sj));
                        dst[j + half] = q4_add(q4_mul(x2, cj), q4_mul(x1, sj));
                    }
                    if (tile != 0u) {
                        FENCE_L1();
                        const uint32_t src_a = local_stage_addr + (w - w0) * dh_bytes;
                        const uint32_t dst_a = out_base + (r * out_n + h * dh) * 4u;
                        exp_acks += noc_write_async(c->root_coord, dst_a, src_a, dh_bytes);
                    }
                }
                if (tile != 0u && exp_acks > 0u) {
                    AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
                if (tile == 0u) {
                    FENCE_L1();
                }
            }
            } // end else (REPLICATED ROPE)
            } // end if constexpr (at_has_l1_op(AT_KOP_ROPE))
        } else if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
            if constexpr (at_has_l1_op(AT_KOP_FLASH_ATTN)) {
            bool ran_fpu_attn = false;
            if constexpr (AT_MODEL_FPU_DYN_BYTES > 0u) {
                if (lyr.attn_fpu != 0u) {
                    ran_fpu_attn = true;
                    run_fpu_flash_attn(tile, active, c, lyr, local_stage_addr);
                    if (lyr.out_to_xtiled != 0u) {
                        const uint32_t nxt_mg = lyr.next_m_groups;
                        const uint32_t nxt_max_m = (lyr.m_logical + nxt_mg - 1u) / nxt_mg;
                        const uint32_t nxt_nt = (nxt_max_m + 7u) & ~7u;
                        const uint32_t nxt_kt = lyr.n_padded >> 4;
                        const uint32_t xt_out_bytes = nxt_mg * nxt_kt * nxt_nt * 32u;
                        if (active > 1u) {
                            at_sync_active();
                            if (!tile) {
                                FENCE_L1();
                                mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                                noc_write_sync(c->root_coord, AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                                FENCE_L1();
                            }
                            at_sync_active();
                        } else {
                            FENCE_L1();
                            noc_write_sync(c->root_coord, AT_MODEL_X_TILED_ADDR, AT_MODEL_COMPACT_BF16_ADDR, xt_out_bytes);
                            FENCE_L1();
                        }
                        last_xt_src = lyr.output_l1_addr;
                        last_xt_m = lyr.m_logical;
                        last_xt_k = lyr.n_logical;
                        last_xt_mg = nxt_mg;
                        last_xt_bias = 0u;
                        if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                            const uint32_t dt = wall_clock() - lt0;
                            const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                            PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                        }
                        continue;
                    }
                }
            }
            if (!ran_fpu_attn) {
                // Head-aligned 2D (head, query_row)-sharded 2-pass Local-SRAM FlashAttention (self & cross-attn).
                const uint32_t seq_q = lyr.m_logical;
                const uint32_t seq_kv = (lyr.k_logical > 0u) ? lyr.k_logical : lyr.m_logical;
                const uint32_t dh = lyr.head_dim;
                const uint32_t dh_bytes = dh * 4u;
                const float *Q = (const float *)lyr.input_l1_addr;
                const float *K = (const float *)lyr.src1_l1_addr;
                const float *V = (const float *)lyr.src2_l1_addr;

                if (active >= lyr.num_q_heads) {
                    const uint32_t tph = active / lyr.num_q_heads;
                    const uint32_t used = tph * lyr.num_q_heads;
                    if (tile < used) {
                        const uint32_t h = tile / tph;
                        const uint32_t sub = tile - h * tph;
                        const uint32_t qi0 = (sub * seq_q) / tph;
                        const uint32_t qi1 = ((sub + 1u) * seq_q) / tph;
                        if (qi1 > qi0) {
                            if (tile == 0u) {
                                at_flash_attn_rows(Q, K, V,
                                                   (float *)lyr.output_l1_addr + qi0 * lyr.n_logical,
                                                   lyr.n_logical, h * dh, seq_kv,
                                                   lyr.num_q_heads, lyr.num_kv_heads, dh, h, qi0, qi1,
                                                   lyr.attn_scale, lyr.causal != 0u);
                                FENCE_L1();
                            } else {
                                at_flash_attn_rows(Q, K, V, (float *)local_stage_addr, dh, 0u, seq_kv,
                                                   lyr.num_q_heads, lyr.num_kv_heads, dh, h, qi0, qi1,
                                                   lyr.attn_scale, lyr.causal != 0u);
                                FENCE_L1();
                                const uint32_t base_acks = noc_write_acks();
                                uint32_t exp_acks = 0u;
                                for (uint32_t qi = qi0; qi < qi1; ++qi) {
                                    const uint32_t src_a = local_stage_addr + (qi - qi0) * dh_bytes;
                                    const uint32_t dst_a = lyr.output_l1_addr + (qi * lyr.n_logical + h * dh) * 4u;
                                    exp_acks += noc_write_async(c->root_coord, dst_a, src_a, dh_bytes);
                                }
                                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            }
                        }
                    }
                } else {
                    const uint32_t total_work = lyr.num_q_heads * seq_q;
                    const uint32_t w0 = (tile * total_work) / active;
                    const uint32_t w1 = ((tile + 1u) * total_work) / active;
                    if (w1 > w0) {
                        uint32_t w = w0;
                        while (w < w1) {
                            const uint32_t h = w / seq_q;
                            const uint32_t qi0 = w - h * seq_q;
                            const uint32_t head_end = (h + 1u) * seq_q;
                            const uint32_t w_seg = (w1 < head_end) ? w1 : head_end;
                            const uint32_t qi1 = w_seg - h * seq_q;
                            if (tile == 0u) {
                                at_flash_attn_rows(Q, K, V,
                                                   (float *)lyr.output_l1_addr + qi0 * lyr.n_logical,
                                                   lyr.n_logical, h * dh, seq_kv,
                                                   lyr.num_q_heads, lyr.num_kv_heads, dh, h, qi0, qi1,
                                                   lyr.attn_scale, lyr.causal != 0u);
                            } else {
                                at_flash_attn_rows(Q, K, V, (float *)local_stage_addr, dh, 0u, seq_kv,
                                                   lyr.num_q_heads, lyr.num_kv_heads, dh, h, qi0, qi1,
                                                   lyr.attn_scale, lyr.causal != 0u);
                                FENCE_L1();
                                const uint32_t base_acks = noc_write_acks();
                                uint32_t exp_acks = 0u;
                                for (uint32_t qi = qi0; qi < qi1; ++qi) {
                                    const uint32_t src_a = local_stage_addr + (qi - qi0) * dh_bytes;
                                    const uint32_t dst_a = lyr.output_l1_addr + (qi * lyr.n_logical + h * dh) * 4u;
                                    exp_acks += noc_write_async(c->root_coord, dst_a, src_a, dh_bytes);
                                }
                                AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            }
                            w = w_seg;
                        }
                        if (tile == 0u) {
                            FENCE_L1();
                        }
                    }
                }
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_FLASH_ATTN))
        } else if (lyr.op_kind == AT_KOP_BMM) {
            if constexpr (AT_MODEL_FPU_DYN_BYTES > 0u && at_has_l1_op(AT_KOP_BMM)) {
                run_bmm_fpu(tile, active, c->root_coord, lyr, local_stage_addr);
            }
        } else if (lyr.op_kind == AT_KOP_GATED_ACT) {
            if constexpr (at_has_l1_op(AT_KOP_GATED_ACT)) {
            if (lyr.in_hs != 0u || lyr.src1_hs != 0u || lyr.out_hs != 0u || lyr.gated_mode == AT_GATED_SOFTMAX) {
                const uint32_t r0 = (tile * lyr.m_logical) / active;
                const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
                const uint32_t n = lyr.n_logical;
                const float *a = (const float *)lyr.input_l1_addr;
                const float *b = (const float *)lyr.src1_l1_addr;
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint32_t ra = (lyr.in_hs != 0u) ? (r - r0) : r;
                    const uint32_t rb = (lyr.src1_hs != 0u) ? (r - r0) : r;
                    float *dst = (lyr.out_hs != 0u)
                                     ? ((float *)lyr.output_l1_addr + (r - r0) * n)
                                     : ((tile == 0u) ? ((float *)lyr.output_l1_addr + r * n) : (float *)local_stage_addr);
                    at_gated_act_slice(a + ra * n, b + rb * n, dst, 0u, n, lyr.gated_mode);
                    if (lyr.out_hs == 0u && tile != 0u) {
                        FENCE_L1();
                        noc_write_sync(c->root_coord, lyr.output_l1_addr + r * n * 4u, local_stage_addr, n * 4u);
                    }
                }
                if (lyr.out_hs != 0u || tile == 0u) FENCE_L1();
            } else {
                // Element-sharded elementwise op across active tiles (16-byte aligned spans for Blackhole NoC).
                const uint32_t total = lyr.m_logical * lyr.n_logical;
                const uint32_t total4 = total >> 2;
                const uint32_t e0 = ((tile * total4) / active) << 2;
                const uint32_t e1 = (tile + 1u == active) ? total : ((((tile + 1u) * total4) / active) << 2);
                if (e1 > e0) {
                    const uint32_t cnt = e1 - e0;
                    const float *a = (const float *)lyr.input_l1_addr;
                    const float *b = (const float *)lyr.src1_l1_addr;
                    float *dst = (tile == 0u) ? ((float *)lyr.output_l1_addr + e0) : (float *)local_stage_addr;
                    at_gated_act_slice(a, b, dst, e0, cnt, lyr.gated_mode);
                    FENCE_L1();
                    if (tile != 0u) {
                        noc_write_sync(c->root_coord, lyr.output_l1_addr + e0 * 4u, local_stage_addr, cnt * 4u);
                    }
                }
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_GATED_ACT))
        } else if (lyr.op_kind == AT_KOP_IM2COL) {
            if constexpr (at_has_l1_op(AT_KOP_IM2COL)) {
            if (lyr.norm_to_xtiled != 0u) {
                // Direct IM2COL -> BF16 x_tiled fusion (zero FP32 materialization, 120-tile 2D parallel).
                const uint32_t nt = lyr.m_padded;
                const uint32_t k_tiles = lyr.k_padded >> 4;
                const float *in_f32 = (const float *)lyr.input_l1_addr;
                if ((lyr.im2col_c_in & 15u) == 0u && lyr.im2col_c_in > 0u) {
                    const uint32_t c_tiles = lyr.im2col_c_in >> 4;
                    const uint32_t kt_valid = lyr.n_logical >> 4;
                    const uint32_t total_faces = lyr.m_logical * k_tiles;
                    const uint32_t f0 = (tile * total_faces) / active;
                    const uint32_t f1 = ((tile + 1u) * total_faces) / active;
                    if (f1 > f0) {
                        constexpr uint32_t MAX_BF16_FACES = 1536u; // 1536 * 32 B = 48 KiB
                        uint32_t f = f0;
                        while (f < f1) {
                            const uint32_t f_end = (f + MAX_BF16_FACES < f1) ? (f + MAX_BF16_FACES) : f1;
                            const uint32_t base_acks = noc_write_acks();
                            uint32_t exp_acks = 0u;
                            uint32_t fi = f;
                            while (fi < f_end) {
                                const uint32_t kt = fi / lyr.m_logical;
                                const uint32_t r_start = fi - kt * lyr.m_logical;
                                const uint32_t kt_end_fi = (kt + 1u) * lyr.m_logical;
                                const uint32_t run_end = (kt_end_fi < f_end) ? kt_end_fi : f_end;
                                const uint32_t run_rows = run_end - fi;
                                const uint32_t dst_a0 = AT_MODEL_X_TILED_ADDR + (kt * nt + r_start) * 32u;
                                const uint32_t stg_a0 = (tile == 0u) ? dst_a0 : (local_stage_addr + (fi - f) * 32u);
                                if (kt < kt_valid) {
                                    const uint32_t tap = kt / c_tiles;
                                    const uint32_t ci0 = (kt - tap * c_tiles) << 4;
                                    const uint32_t ky = tap / lyr.im2col_kw;
                                    const uint32_t kx = tap - ky * lyr.im2col_kw;
                                    for (uint32_t j = 0u; j < run_rows; ++j) {
                                        const uint32_t rr = r_start + j;
                                        uint32_t *df = (uint32_t *)(stg_a0 + j * 32u);
                                        const uint32_t oy = rr / lyr.im2col_w_out;
                                        const uint32_t ox = rr - oy * lyr.im2col_w_out;
                                        const int32_t iy = int32_t(oy * lyr.im2col_sh + ky) - int32_t(lyr.im2col_ph);
                                        const int32_t ix = int32_t(ox * lyr.im2col_sw + kx) - int32_t(lyr.im2col_pw);
                                        if (iy < 0 || iy >= int32_t(lyr.im2col_h_in) || ix < 0 || ix >= int32_t(lyr.im2col_w_in)) {
                                            for (uint32_t w = 0u; w < 8u; ++w) df[w] = 0u;
                                        } else {
                                            const float *sf = in_f32 + (uint32_t(iy) * lyr.im2col_w_in + uint32_t(ix)) * lyr.im2col_c_in + ci0;
                                            for (uint32_t w = 0u; w < 8u; ++w) {
                                                df[w] = uint32_t(at_pack_bf16(sf[w * 2u])) | (uint32_t(at_pack_bf16(sf[w * 2u + 1u])) << 16);
                                            }
                                        }
                                    }
                                } else {
                                    auto *df = (uint32_t *)stg_a0;
                                    const uint32_t n32 = run_rows * 8u;
                                    for (uint32_t w = 0u; w < n32; ++w) df[w] = 0u;
                                }
                                if (tile != 0u) {
                                    FENCE_L1();
                                    exp_acks += noc_write_async(c->root_coord, dst_a0, stg_a0, run_rows * 32u);
                                }
                                fi = run_end;
                            }
                            if (tile == 0u) FENCE_L1();
                            else if (exp_acks > 0u) AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                            f = f_end;
                        }
                    }
                } else {
                    const uint32_t r0 = (tile * lyr.m_logical) / active;
                    const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
                    for (uint32_t rr = r0; rr < r1; ++rr) {
                        auto *row_bf16 = (uint16_t *)local_stage_addr;
                        at_im2col_pack_bf16_row(in_f32, row_bf16, lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                                lyr.im2col_w_out, lyr.im2col_kh, lyr.im2col_kw, lyr.im2col_sh,
                                                lyr.im2col_sw, lyr.im2col_ph, lyr.im2col_pw, rr, lyr.k_padded);
                        FENCE_L1();
                        if (tile == 0u) {
                            auto *src32 = (const uint32_t *)local_stage_addr;
                            auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                                uint32_t *df = xt32 + (kt * nt + rr) * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) df[w] = src32[kt * 8u + w];
                            }
                        } else {
                            const uint32_t base_acks = noc_write_acks();
                            uint32_t exp_acks = 0u;
                            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                                exp_acks += noc_write_async(c->root_coord, AT_MODEL_X_TILED_ADDR + (kt * nt + rr) * 32u,
                                                            local_stage_addr + kt * 32u, 32u);
                            }
                            AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                        }
                    }
                    if (tile == 0u) FENCE_L1();
                }
                if (active > 1u) {
                    at_sync_active();
                    if (!tile) {
                        if (lyr.next_bias_in_k != 0u) {
                            stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, lyr.m_logical, nt, lyr.n_logical, lyr.k_padded, 1u);
                        }
                        FENCE_L1();
                        mcast_write_active(AT_MODEL_X_TILED_ADDR, AT_MODEL_X_TILED_ADDR, k_tiles * nt * 32u);
                    }
                    at_sync_active();
                } else if (lyr.next_bias_in_k != 0u) {
                    stamp_bias_one_xt(AT_MODEL_X_TILED_ADDR, lyr.m_logical, nt, lyr.n_logical, lyr.k_padded, 1u);
                    FENCE_L1();
                }
                last_xt_src = lyr.output_l1_addr;
                last_xt_m = lyr.m_logical;
                last_xt_k = lyr.n_logical;
                last_xt_mg = 1u;
                last_xt_bias = lyr.next_bias_in_k;
                if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                    const uint32_t dt = wall_clock() - lt0;
                    const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                    PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                }
                continue;
            }
            // Row-sharded NHWC Im2Col across active tiles (streams 1 row at a time -> O(K) staging).
            const uint32_t r0 = (tile * lyr.m_logical) / active;
            const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
            const auto *in_u32 = (const uint32_t *)lyr.input_l1_addr;
            const uint32_t row_bytes = lyr.n_logical * 4u;
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t *dst_row = (tile == 0u) ? ((uint32_t *)lyr.output_l1_addr + r * lyr.n_logical)
                                                 : (uint32_t *)local_stage_addr;
                at_im2col_one_row(in_u32, dst_row, lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_w_out, lyr.im2col_kh, lyr.im2col_kw, lyr.im2col_sh, lyr.im2col_sw,
                                  lyr.im2col_ph, lyr.im2col_pw, r);
                if (tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                }
            }
            if (tile == 0u) {
                FENCE_L1();
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_IM2COL))
        } else if (lyr.op_kind == AT_KOP_CONCAT_C) {
            if constexpr (at_has_l1_op(AT_KOP_CONCAT_C)) {
            // Row-sharded channel concatenation [C0 | C1] across active tiles.
            const uint32_t r0 = (tile * lyr.m_logical) / active;
            const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
            const auto *a_u32 = (const uint32_t *)lyr.input_l1_addr;
            const auto *b_u32 = (const uint32_t *)lyr.src1_l1_addr;
            const uint32_t row_bytes = lyr.n_logical * 4u;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t ra = (lyr.in_hs != 0u) ? (r - r0) : r;
                const uint32_t rb = (lyr.src1_hs != 0u) ? (r - r0) : r;
                uint32_t *dst_row = (lyr.out_hs != 0u)
                                        ? ((uint32_t *)lyr.output_l1_addr + (r - r0) * lyr.n_logical)
                                        : ((tile == 0u) ? ((uint32_t *)lyr.output_l1_addr + r * lyr.n_logical)
                                                        : (uint32_t *)local_stage_addr);
                const uint32_t *pa = a_u32 + ra * lyr.concat_c0;
                const uint32_t *pb = b_u32 + rb * lyr.concat_c1;
                for (uint32_t i = 0u; i < lyr.concat_c0; ++i) dst_row[i] = pa[i];
                for (uint32_t i = 0u; i < lyr.concat_c1; ++i) dst_row[lyr.concat_c0 + i] = pb[i];
                if (lyr.out_hs == 0u && tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                }
            }
            if (lyr.out_hs != 0u || tile == 0u) {
                FENCE_L1();
            }
            } // end if constexpr (at_has_l1_op(AT_KOP_CONCAT_C))
        } else {
            if constexpr (AT_MODEL_HAS_EXT_OPS > 0u) {
                if (run_ext_op(tile, active, c, lyr, local_stage_addr, prefetched_dram_layer, prefetched_nseq)) {
                    if (!tile && l < AT_MAX_PROFILE_LAYERS) {
                        const uint32_t dt = wall_clock() - lt0;
                        const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
                        PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
                    }
                    continue;
                }
            }
        }

        // Invalidate x_tiled cache if any output slice of this step overlaps the cached source L1 buffer.
        if (last_xt_src != 0u) {
            const uint32_t xt_hi = last_xt_src + last_xt_m * last_xt_k * 4u;
            for (uint32_t b = 0u; b < lyr.out_count; ++b) {
                const uint32_t out_lo = lyr.out_l1_addrs[b];
                const uint32_t out_hi = out_lo + lyr.m_logical * lyr.out_n_logical[b] * 4u;
                if (out_lo < xt_hi && last_xt_src < out_hi) {
                    last_xt_src = 0u;
                    break;
                }
            }
        }

        // Gather barrier and active-subgrid broadcast apply only to REPLICATED outputs; HEIGHT_SHARDED stays local.
        if (active > 1u && lyr.out_hs == 0u) {
            at_sync_active();
            if (l + 1u < AT_MODEL_NUM_LAYERS) {
                if (!tile) {
                    FENCE_L1();
                    for (uint32_t b = 0u; b < lyr.out_count; ++b) {
                        const uint32_t out_bytes = lyr.m_logical * lyr.out_n_logical[b] * 4u;
                        mcast_write_active(lyr.out_l1_addrs[b], lyr.out_l1_addrs[b], out_bytes);
                    }
                }
                at_sync_active();
            }
        }

        if (!tile && l < AT_MAX_PROFILE_LAYERS) {
            const uint32_t dt = wall_clock() - lt0;
            const uint32_t prev = (loop_i > 0u) ? PHYS_RD32(AT_LAYER_CYCLES_ADDR + 4u * l) : 0u;
            PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, prev + dt);
        }
    }
    } // end loop_i

    if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
        if (prefetched_dram_layer != 0xFFFFFFFFu) {
            ncrisc_wait(prefetched_nseq);
            prefetched_dram_layer = 0xFFFFFFFFu;
        }
    }

    if (!tile) {
        const uint32_t end_clk = wall_clock();
        run_cyc64 += uint64_t(uint32_t(end_clk - run_last_clk));
        at_last_run_cycles = run_cyc64;
        at_status()->layers_executed = AT_MODEL_NUM_LAYERS * loops;
    }
}

extern "C" void brisc_main() {
    at_hw_init();
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    calibrate_waits();
    waypoint(0x11u);
    trisc_boot_all();
    ncrisc_boot();
    // Zero x_tiled & compact_bf16 scratch once at boot so padding rows are always clean finite zero.
    if (tile < AT_MODEL_ACTIVE_TILES) {
        auto *xt = (uint32_t *)AT_MODEL_X_TILED_ADDR;
        for (uint32_t i = 0u; i < AT_MODEL_X_TILED_BYTES / 4u; ++i) {
            xt[i] = 0u;
        }
        auto *cb = (uint32_t *)AT_MODEL_COMPACT_BF16_ADDR;
        for (uint32_t i = 0u; i < AT_MODEL_COMPACT_BF16_BYTES / 4u; ++i) {
            cb[i] = 0u;
        }
        if constexpr (AT_MODEL_FPU_DYN_BYTES > 0u) {
            auto *fd = (uint32_t *)AT_MODEL_FPU_DYN_ADDR;
            for (uint32_t i = 0u; i < AT_MODEL_FPU_DYN_BYTES / 4u; ++i) {
                fd[i] = 0u;
            }
        }
        FENCE_L1();
    }
    waypoint(0x12u);
    at_sync();
    waypoint(0x10u);
    if (!tile) {
        volatile AuturboStatus *st = at_status();
        st->csr_7c0_sample = read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK;
        st->trisc_alive_mask = 0x7u;
        FENCE_L1();
        st->done_seq = AT_BOOT_MAGIC;
        FENCE_L1();
    }

    uint32_t seen = 0u;
    for (;;) {
        uint32_t seq;
        if (!tile) {
            volatile AuturboCmd *cmd = (volatile AuturboCmd *)AT_CMD_ADDR;
            while ((seq = cmd->seq) == seen) {
                FENCE();
            }
            FENCE();
            if (cmd->op == AT_OP_RUN_MODEL && cmd->arg1 == 0u) {
                const uint32_t cfg_loops = PHYS_RD32(AT_CTRL_ADDR + 0x088u);
                if (cfg_loops > 0u) {
                    cmd->arg1 = cfg_loops;
                    FENCE_L1();
                }
            }
            if (c->num_tiles > 1u) {
                mcast_write(AT_CMD_ADDR, AT_CMD_ADDR, sizeof(AuturboCmd));
                PHYS_WR32(AT_CMD_GO_ADDR, seq);
                FENCE_L1();
                mcast_write(AT_CMD_GO_ADDR, AT_CMD_GO_ADDR, 4u);
            }
        } else {
            while ((seq = PHYS_RD32(AT_CMD_GO_ADDR)) == seen) {
                FENCE();
            }
            FENCE();
        }
        seen = seq;
        const volatile AuturboCmd *cmd = (const volatile AuturboCmd *)AT_CMD_ADDR;
        const uint32_t op = cmd->op;
        at_cur_seq = seq;
        at_cur_op = op;
        waypoint(0x200u | (op & 0xFFu));
        const uint32_t t0 = wall_clock();

        if (op == AT_OP_PING) {
            op_ping(cmd);
        } else if (op == AT_OP_PARK) {
            trisc_park_all();
            ncrisc_park();
            at_sync();
            if (!tile) {
                at_status()->total_cycles = wall_clock() - t0;
                FENCE_L1();
                at_status()->done_seq = AT_PARK_MAGIC;
                FENCE_L1();
            }
            for (;;) {
                FENCE();
            }
        } else if (op == AT_OP_RUN_MODEL) {
            op_run_model(cmd->arg0, cmd->arg1);
        } else {
            if (!tile) {
                at_status()->error_word = 0xBAD20000u | (op & 0xFFFFu);
                PHYS_WR32(AT_ERROR_ADDR, 0xBAD20000u | (op & 0xFFFFu));
            }
            at_sync();
        }

        waypoint(0x50u);
        if (!tile) {
            if (op == AT_OP_RUN_MODEL) {
                at_status()->total_cycles = uint32_t(at_last_run_cycles);
                at_status()->total_cycles_hi = uint32_t(at_last_run_cycles >> 32);
            } else {
                at_status()->total_cycles = wall_clock() - t0;
                at_status()->total_cycles_hi = 0u;
            }
            FENCE_L1();
            at_status()->done_seq = seq;
            FENCE_L1();
            // Zero-MMIO host completion: DMA final output tensor and 64 B AuturboStatus directly to pinned host RAM.
            const uint64_t host_dma = (uint64_t(c->host_out_hi) << 32) | uint64_t(c->host_out_lo);
            if (op == AT_OP_RUN_MODEL && host_dma != 0u) {
                if constexpr (AT_MODEL_OUTPUT_IN_DRAM == 0u && AT_MODEL_OUTPUT_BYTES > 0u &&
                              AT_MODEL_OUTPUT_BYTES + 64u <= AT_HOST_DMA_IN_OFFSET) {
                    noc_write_pcie_sync(c->pcie_coord, host_dma + 64u, AT_MODEL_OUTPUT_L1_ADDR, AT_MODEL_OUTPUT_BYTES);
                }
                noc_write_pcie_sync(c->pcie_coord, host_dma, AT_STATUS_ADDR, sizeof(AuturboStatus));
            }
        }
    }
}
