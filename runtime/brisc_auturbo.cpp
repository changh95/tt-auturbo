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
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void noc1_dram_write_sync(
    uint32_t dst_coord, uint32_t dram_addr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc1_rd(NOC_WR_ACK_RECEIVED);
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

[[gnu::noinline, maybe_unused]] static void strip_setup_tensix(uint32_t w_fmt, uint32_t g8, uint32_t k_tiles, bool out_bf16 = false) {
    const uint64_t key = uint64_t(w_fmt & 7u) | (uint64_t(g8 & 15u) << 3) | (uint64_t(k_tiles & 65535u) << 7) |
                         (uint64_t(out_bf16 ? 1u : 0u) << 23) | (1ULL << 63);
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
    strip_setup_tensix(sd.w_format, g8, sd.k_tiles, sd.out_format == AT_FMT_BF16);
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
    if (sd.k_tiles > 256u) {
        at_strip_cfg_key = 0ULL;
    }
}

[[gnu::noinline]] static void calibrate_waits() {
    // Use generous Section D wait shifts (all families >= 2^25 polls) calibrated at boot.
    const uint32_t shift = 5u; // 2^31 >> 5 = 67M polls (~2+ seconds on silicon, safe on ttsim)
    uint32_t waits = 0u;
    for (uint32_t f = 0u; f < AT_FAMS; ++f) {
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
    if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
        if (tgt_l < AT_MODEL_NUM_LAYERS && prefetched_dram_layer == 0xFFFFFFFFu) {
            const AtLayerDesc &nl = AT_MODEL_LAYERS[tgt_l];
            if (nl.op_kind == AT_KOP_LINEAR_FUSED && nl.dram_base_offset != 0xFFFFFFFFu) {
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
    const bool causal = (lyr.causal != 0u);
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

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static void tier3_write_stripe(
    const volatile AuturboConfig *c, uint32_t base, uint32_t row_stride,
    uint32_t stripe_idx, uint32_t src_l1) {
    FENCE_L1();
    const uint32_t ch = stripe_idx & 7u;
    const uint32_t off = base + (stripe_idx >> 3) * row_stride;
    noc1_dram_write_sync(c->dram_noc1[ch], off, src_l1, row_stride);
}

struct Tier3StripeCache {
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

[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static uint32_t tier3_cache_get(
    const volatile AuturboConfig *c, Tier3StripeCache &sc, uint32_t stripe_idx) {
    for (uint32_t i = 0u; i < sc.n_slots; ++i) {
        if (sc.tags[i] == stripe_idx) {
            sc.lru[i] = ++sc.tick;
            return sc.l1_base + i * sc.row_stride;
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
    return dst_l1;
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
#endif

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
    float va, float vb, uint32_t mode) {
    if (mode == 1u) return q4_mul(at_t3_q4_silu(va), vb);
    if (mode == 2u) return q4_mul(at_t3_gelu_tanh(va), vb);
    if (mode == 3u) return q4_mul(va, vb);
    if (mode == 4u) return q4_add(va, vb);
    if (mode == 5u) return (va > 0.0f) ? va : 0.0f;
    if (mode == 6u) return at_t3_q4_silu(va);
    if (mode == 7u) return at_t3_gelu_tanh(va);
    if (mode == AT_GATED_SIGMOID) return at_t3_q4_sigmoid(va);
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
    const bool is_binary = (mode >= 1u && mode <= 4u);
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
    } else if (mode == AT_GATED_MUL) {
        for (uint32_t j = 0u; j < j1; ++j) {
            const uint32_t wa = a32[j], wb = b32[j];
            const float y0 = q4_mul(at_bf16_to_f32(uint16_t(wa)), at_bf16_to_f32(uint16_t(wb)));
            const float y1 = q4_mul(at_bf16_to_f32(uint16_t(wa >> 16)), at_bf16_to_f32(uint16_t(wb >> 16)));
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

    const bool in_dram = (lyr.in_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);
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
    const bool in_dram = (lyr.in_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);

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

    const bool in_dram = (lyr.in_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);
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
        const uint32_t max_cb = (c_in * 4u <= 48u * 1024u) ? c_in : (12u * 1024u);
        const uint32_t max_wb = (max_cb * 4u > 0u) ? ((48u * 1024u) / (max_cb * 4u)) : 1u;
        const float inv_area_fixed = (lyr.attn_scale > 0.0f) ? lyr.attn_scale : q4_recip(float(kh * kw));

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
    const bool in_dram = (lyr.in_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);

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

    const bool a_dram = (lyr.in_in_dram != 0u);
    const bool b_dram = (lyr.src1_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);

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
    const bool is_binary = (mode >= 1u && mode <= 4u) || is_concat_m;

    const bool a_dram = (lyr.in_in_dram != 0u);
    const bool b_dram = is_binary && (lyr.src1_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);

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

    if (is_concat_m) {
        const uint32_t s0 = (tile * num_out_stripes) / active;
        const uint32_t s1 = ((tile + 1u) * num_out_stripes) / active;
        if (s1 <= s0) {
            if (out_dram && active > 1u) at_sync_active();
            return out_dram;
        }
        const uint32_t w_a = lyr.im2col_w_in ? lyr.im2col_w_in : 1u;
        const uint32_t h_a = lyr.im2col_h_in ? lyr.im2col_h_in : 0u;
        const uint32_t m_a = h_a * w_a;
        const uint32_t w_b = lyr.concat_c1 ? lyr.concat_c1 : 1u;
        const uint32_t max_wb = (!out_dram && tile != 0u && c_out > 0u)
                                    ? ((48u * 1024u >= c_out * 4u) ? ((48u * 1024u) / (c_out * 4u)) : 1u)
                                    : w_out;
        for (uint32_t os = s0; os < s1; ++os) {
            const uint32_t ho_start = os * out_rps;
            const uint32_t ho_end = (ho_start + out_rps < h_out) ? (ho_start + out_rps) : h_out;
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

    const Tier3SubSplit sp = tier3_plan_sub_split(
        tile, active, out_dram, num_out_stripes, h_out, w_out, out_rps, out_row_bytes, c_out * 2u, true);

    if (sp.s1 > sp.s0) {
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
                uint16_t *out16 = out_dram
                                      ? (uint16_t *)(t3_out_addr + (ho - ho_start) * out_row_bytes)
                                      : nullptr;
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
                if (out_dram && a_dram && (!is_binary || b_dram) && e_cnt >= 2u) {
                    const uint32_t a_ptr = uint32_t(a16 + e_lo);
                    const uint32_t b_ptr = is_binary ? uint32_t(b16 + e_lo) : 0u;
                    const uint32_t o_ptr = uint32_t(out16 + e_lo);
                    if (((a_ptr & 3u) == 0u) && ((o_ptr & 3u) == 0u) && (!is_binary || ((b_ptr & 3u) == 0u))) {
                        AtT3EltDesc ed{};
                        ed.a_addr = a_ptr;
                        ed.b_addr = b_ptr;
                        ed.out_addr = o_ptr;
                        ed.count = e_cnt;
                        ed.c0 = 0u;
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
                        const float y = at_t3_eval_gated(va, vb, mode);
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
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static bool run_grid_sample_tier3(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
    const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out;
    const uint32_t mode = lyr.gated_mode;
    const bool border_pad = (mode & 1u) != 0u;
    const bool align_corners = (mode & 2u) != 0u;
    const bool in_dram = (lyr.in_in_dram != 0u);
    const bool grid_dram = (lyr.src1_in_dram != 0u);
    const bool out_dram = (lyr.out_in_dram != 0u);

    const uint32_t in_rps = (in_dram && lyr.in_rows_per_stripe > 0u) ? lyr.in_rows_per_stripe : 1u;
    const uint32_t in_stride = in_dram ? lyr.in_row_stride() : 0u;
    const uint32_t in_row_bytes = w_in * c_in * 2u;
    const uint32_t g_rps = (grid_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
    const uint32_t g_stride = grid_dram ? lyr.src1_row_stride() : 0u;
    const uint32_t out_rps = (out_dram && lyr.out_rows_per_stripe > 0u) ? lyr.out_rows_per_stripe : 1u;
    const uint32_t out_stride = out_dram ? lyr.out_row_stride() : 0u;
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
    const float max_x = float(w_in - 1u), max_y = float(h_in - 1u);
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
                    const uint16_t *r0_16 = nullptr, *r1_16 = nullptr;
                    const float *r0_32 = nullptr, *r1_32 = nullptr;
                    if (in_dram) {
                        uint32_t s_y0 = 0xFFFFFFFFu;
                        uint32_t a0 = 0u;
                        if (y0_ok) {
                            s_y0 = uint32_t(y0) / in_rps;
                            const uint32_t lr0 = uint32_t(y0) - s_y0 * in_rps;
                            a0 = tier3_cache_get(c, in_cache, s_y0);
                            r0_16 = (const uint16_t *)(a0 + lr0 * in_row_bytes);
                        }
                        if (y1_ok) {
                            const uint32_t s_y1 = uint32_t(y1) / in_rps;
                            const uint32_t lr1 = uint32_t(y1) - s_y1 * in_rps;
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
                        if (y0_ok) r0_32 = (const float *)lyr.input_l1_addr + uint32_t(y0) * w_in * c_in;
                        if (y1_ok) r1_32 = (const float *)lyr.input_l1_addr + uint32_t(y1) * w_in * c_in;
                    }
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

[[gnu::noinline, gnu::optimize("Os")]] static bool run_tier3_op(
    uint32_t tile, uint32_t active, const volatile AuturboConfig *c,
    const AtLayerDesc &lyr, uint32_t local_stage_addr) {
    at_fpu_dyn_dirty = true;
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

[[gnu::noinline]] static void op_run_model(uint32_t dma_in_flag, uint32_t loop_arg) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (tile >= active) {
        return;
    }
    const uint32_t loops = (loop_arg > 0u) ? loop_arg : 1u;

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

    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const uint32_t lt0 = wall_clock();
        const AtLayerDesc &lyr = AT_MODEL_LAYERS[l];

#if AT_MODEL_HAS_TIER3_ACT
        const bool is_tier3_step =
            (lyr.op_kind == AT_KOP_CONV2D_STREAM) ||
            (lyr.op_kind == AT_KOP_FOCUS_S2D) ||
            (lyr.in_in_dram != 0u) || (lyr.out_in_dram != 0u) ||
            (lyr.src1_in_dram != 0u) || (lyr.res_in_dram != 0u);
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
            if (lyr.op_kind == AT_KOP_CONV2D_STREAM) {
                last_xt_src = 0u;
                last_xt_mg = 0u;
                last_xt_bias = 0u;
            }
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
                    const bool need_cross_row_fence =
                        (lyr.residual_l1_addr != 0u || lyr.shared_pack == 0u) &&
                        (l + 1u < AT_MODEL_NUM_LAYERS && AT_MODEL_LAYERS[l + 1u].row_local_allgather == 0u);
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
            if (lyr.in_hs != 0u || lyr.src1_hs != 0u || lyr.out_hs != 0u) {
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
                    for (uint32_t i = 0u; i < n; ++i) {
                        const float va = a[ra * n + i], vb = b[rb * n + i];
                        float y = va;
                        if (lyr.gated_mode == 1u) y = q4_mul(q4_silu(va), vb);
                        else if (lyr.gated_mode == 2u) y = q4_mul(at_gelu_tanh(va), vb);
                        else if (lyr.gated_mode == 3u) y = q4_mul(va, vb);
                        else if (lyr.gated_mode == 4u) y = q4_add(va, vb);
                        else if (lyr.gated_mode == 5u) y = (va > 0.0f) ? va : 0.0f;
                        else if (lyr.gated_mode == 6u) y = q4_silu(va);
                        else if (lyr.gated_mode == 7u) y = at_gelu_tanh(va);
                        dst[i] = y;
                    }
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
            at_status()->total_cycles = wall_clock() - t0;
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
