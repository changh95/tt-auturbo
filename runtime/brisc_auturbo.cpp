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

// On 100% L1-pinned models without DRAM layers or Tier-3 DRAM ops, NCRISC never issues NoC 0 DRAM reads
// and BRISC never issues NoC 1 DRAM writes, so BRISC runs writes/mcasts/atomics on NoC 0's 16-entry FIFO
// in forward (+X, +Y) direction from Tile 0 with zero wrap-around.
static constexpr bool AT_BRISC_USE_NOC0 = (AT_MODEL_HAS_DRAM_LAYERS == 0u) && (AT_MODEL_HAS_DRAM_EXT_OPS == 0u);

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
static bool at_common_cfg_done;
static bool at_strip_sems_ready;
static uint64_t at_strip_cfg_key;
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

[[gnu::noinline]] static void at_noc_read_pcie(uint32_t pcie_coord, uint64_t host_paddr, uint32_t dst_addr,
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

static void mcast_write_active(uint32_t dst, uint32_t src, uint32_t bytes) {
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

[[gnu::noinline]] static void strip_setup_tensix(uint32_t w_fmt, uint32_t g8, uint32_t k_tiles, bool out_bf16 = false) {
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

[[gnu::noinline]] static void run_strip_local(const AuturboStripDesc &sd) {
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
[[gnu::noinline]] static void pack_2d_rmsnorm_wide_k(uint32_t tile, uint32_t active, uint32_t root_coord,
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
static inline void stamp_bias_one_xt(uint32_t xt_addr, uint32_t m_logical, uint32_t nt,
                                     uint32_t k_logical, uint32_t k_padded, uint32_t m_groups = 1u) {
    const uint32_t kt = k_logical >> 4;
    const uint32_t col = k_logical & 15u;
    auto *xt16 = (uint16_t *)xt_addr;
    if (m_groups <= 1u) {
        for (uint32_t r = 0u; r < m_logical; ++r) {
            xt16[(kt * nt + r) * 16u + col] = 0x3F80u;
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
        }
    }
}

// Row-parallel and 2D wide-K / multi-group shared FP32 -> x_tiled BF16 pack across active tiles.
[[gnu::noinline]] static void pack_to_xtiled_parallel(uint32_t tile, uint32_t active, uint32_t root_coord,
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

[[gnu::noinline]] static void op_run_model(uint32_t dma_in_flag, uint32_t loop_arg) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (tile >= active) {
        return;
    }
    const uint32_t loops = (loop_arg > 0u) ? loop_arg : 1u;

    // Optional zero-BAR0 host DMA input fetch on Tile 0 (Design (A) global-landed guarded).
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
        at_issue_dram_prefetch(tile, c, tgt_l, 0u,
                               prefetched_dram_layer, prefetched_dram_buf, prefetched_nseq);
    };

    for (uint32_t loop_i = 0u; loop_i < loops; ++loop_i) {
        if (loop_i > 0u) {
            last_xt_src = 0u;
            last_xt_m = 0u;
            last_xt_k = 0u;
            last_xt_mg = 1u;
            last_xt_bias = 0u;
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

        // Prefetch layer 0 from GDDR6 DRAM on NoC0 immediately if layer 0 is DRAM-streamed.
        maybe_prefetch_dram_layer(0u);

    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const uint32_t lt0 = wall_clock();
        const AtLayerDesc &lyr = AT_MODEL_LAYERS[l];

        // While any L1-pinned step executes, asynchronously prefetch the next DRAM layer's batch 0 on NCRISC.
        if (lyr.dram_base_offset == 0xFFFFFFFFu) {
            maybe_prefetch_dram_layer(l + 1u);
        }

        if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
            bool ran_dram = false;
            bool row_ag_done = false;
            bool used_hw_bf16_1d = false;
            if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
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
        } else if (lyr.op_kind == AT_KOP_NORM) {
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
        } else if (lyr.op_kind == AT_KOP_ROPE) {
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
        } else if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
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
        } else if (lyr.op_kind == AT_KOP_BMM) {
            if constexpr (AT_MODEL_FPU_DYN_BYTES > 0u) {
                run_bmm_fpu(tile, active, c->root_coord, lyr, local_stage_addr);
            }
        } else if (lyr.op_kind == AT_KOP_GATED_ACT) {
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
        } else if (lyr.op_kind == AT_KOP_IM2COL) {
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
        } else if (lyr.op_kind == AT_KOP_CONCAT_C) {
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
                noc_write_pcie_sync(c->pcie_coord, host_dma + 64u, AT_MODEL_OUTPUT_L1_ADDR, AT_MODEL_OUTPUT_BYTES);
                noc_write_pcie_sync(c->pcie_coord, host_dma, AT_STATUS_ADDR, sizeof(AuturboStatus));
            }
        }
    }
}
