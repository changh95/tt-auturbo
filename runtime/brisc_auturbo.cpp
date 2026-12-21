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
static bool at_common_cfg_done;
static bool at_strip_sems_ready;
static uint64_t at_strip_cfg_key;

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

static inline void noc1_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(AT_NOC1_BASE + offset, value);
}

static inline uint32_t noc1_rd(uint32_t offset) {
    return PHYS_RD32(AT_NOC1_BASE + offset);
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
        if (tile && noc_ok && !noc_rd(noc_cmd_offset(wb, NOC_CMD_CTRL)) &&
            ((noc_rd(NOC_CMD_BUF_AVAIL) >> (8u * wb)) & 0xFFu)) {
            noc_wr(noc_cmd_offset(wb, NOC_TARG_ADDR_LO), AT_FAIL_STAGE_ADDR);
            noc_wr(noc_cmd_offset(wb, NOC_RET_ADDR_LO), AT_FAIL_SLOTS_ADDR + tile * AT_FAIL_SLOT_BYTES);
            noc_wr(noc_cmd_offset(wb, NOC_RET_ADDR_MID), 0u);
            noc_wr(noc_cmd_offset(wb, NOC_RET_ADDR_HI), at_cfg()->root_coord);
            noc_wr(noc_cmd_offset(wb, NOC_PACKET_TAG), 0u);
            noc_wr(noc_cmd_offset(wb, NOC_AT_LEN_BE), AT_FAIL_SLOT_BYTES);
            noc_wr(noc_cmd_offset(wb, NOC_CMD_CTRL), 1u);
            while (noc_rd(noc_cmd_offset(wb, NOC_CMD_CTRL))) {
            }
            noc_wr(noc_cmd_offset(wb, NOC_TARG_ADDR_LO), AT_ERROR_ADDR);
            noc_wr(noc_cmd_offset(wb, NOC_RET_ADDR_LO), AT_ERROR_ADDR);
            noc_wr(noc_cmd_offset(wb, NOC_RET_ADDR_HI), at_cfg()->root_coord);
            noc_wr(noc_cmd_offset(wb, NOC_AT_LEN_BE), 4u);
            noc_wr(noc_cmd_offset(wb, NOC_CMD_CTRL), 1u);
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

static inline void noc_wait_cmd_ready(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    AT_WAIT(!noc_rd(ctrl) && ((noc_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu),
            AT_FAM_NOC_CMD, AT_SITE(0x03u), false);
}

static inline void noc_trigger(uint32_t cmd_buf) {
    noc_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u);
}

static inline void noc_wait_cmd_accepted(uint32_t cmd_buf) {
    AT_WAIT(!noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)), AT_FAM_NOC_CMD, AT_SITE(0x04u), false);
}

static inline void noc_wait_cmd_fifos_empty() {
    for (uint32_t b = 0u; b < 4u; ++b) {
        noc_wait_cmd_accepted(b);
    }
}

static inline __attribute__((always_inline)) void noc_wait_outstanding_id(uint32_t id) {
    noc_wait_cmd_fifos_empty();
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

// Blackhole Design (A) global-landed NoC read guard: waits for NIU_MST_RD_RESP_RECEIVED.
[[gnu::always_inline]] static inline void noc_reads_landed(uint32_t site) {
    AT_WAIT(int32_t(noc_rd(NOC_RD_RESP_RECEIVED) - q4_reads_issued) >= 0, AT_FAM_NOC_ID, 0xBAD5F500u | site, false);
}

[[gnu::noinline]] static void at_noc_read(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size,
                                          uint32_t site) {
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
        noc_wait_cmd_ready(NOC_WRITE_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dst_addr + done);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK);
        noc_trigger(NOC_WRITE_CMD_BUF);
        noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
        ++packets;
    }
    return packets;
}

static inline uint32_t noc_write_acks() {
    return noc_rd(NOC_WR_ACK_RECEIVED);
}

static void noc_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc_write_acks();
    const uint32_t expected = noc_write_async(dst_coord, dst_addr, src_addr, size);
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x06u), true);
}

static void noc_write_pcie_sync(uint32_t pcie_coord, uint64_t host_paddr, uint32_t src_addr, uint32_t size) {
    const uint32_t base = noc_write_acks();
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
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x0Cu), true);
}

static void mcast_write(uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t rects = c->mcast_count;
    if (!rects) {
        const uint32_t tiles = c->num_tiles;
        for (uint32_t t = 1u; t < tiles; ++t) {
            noc_write_async(PHYS_RD32(AT_COORDS_ADDR + 4u * t), dst, src, bytes);
        }
        noc_wait_outstanding_id(0u);
        return;
    }
    const uint32_t base = noc_write_acks();
    uint32_t expected = 0u;
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        const uint32_t chunk = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        for (uint32_t r = 0u; r < rects; ++r) {
            noc_wait_cmd_ready(NOC_MCAST_CMD_BUF);
            noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_TARG_ADDR_LO), src + done);
            noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_LO), dst + done);
            noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_RET_ADDR_HI), c->mcast_rects[r][0]);
            noc_wr(noc_cmd_offset(NOC_MCAST_CMD_BUF, NOC_AT_LEN_BE), chunk);
            noc_trigger(NOC_MCAST_CMD_BUF);
            noc_wait_cmd_accepted(NOC_MCAST_CMD_BUF);
            expected += c->mcast_rects[r][1];
        }
    }
    AT_WAIT(noc_write_acks() - base >= expected, AT_FAM_MCAST, AT_SITE(0x07u), true);
}

static void at_sync_active() {
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (active <= 1u) {
        return;
    }
    const volatile AuturboConfig *c = at_cfg();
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
        mcast_write(AT_ACTIVE_STEP_GO, AT_ACTIVE_STEP_GO, 4u);
    } else {
        noc_wait_cmd_ready(NOC_ATOMIC_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), AT_ACTIVE_BARRIER_CNT);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((AT_ACTIVE_BARRIER_CNT >> 2) & 3u));
        noc_trigger(NOC_ATOMIC_CMD_BUF);
        noc_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF);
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
        noc_wait_cmd_ready(NOC_ATOMIC_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), AT_BARRIER_COUNT_ADDR);
        noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((AT_BARRIER_COUNT_ADDR >> 2) & 3u));
        noc_trigger(NOC_ATOMIC_CMD_BUF);
        noc_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF);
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

[[gnu::noinline]] static void strip_setup_tensix(uint32_t w_fmt, uint32_t g8, uint32_t k_tiles) {
    const uint64_t key = uint64_t(w_fmt & 7u) | (uint64_t(g8 & 15u) << 3) | (uint64_t(k_tiles & 255u) << 7) | (1ULL << 63);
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
    cfg(70u, 0x00000001u); // FP32 pack output
    cfg(12u, 64u << 16);
    cfg(14u, 0u);
    cfg(57u, 0u);
    cfg(64u, (16u << 16) | 0x10u | w_fmt);
    cfg(65u, ((w_fmt == AT_FMT_BF16 ? 180u : k_tiles) << 16) | 16u);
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
    strip_setup_tensix(sd.w_format, g8, sd.k_tiles);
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

    noc1_wr(0x100u, noc1_rd(0x100u) & ~(1u << 16));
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

[[gnu::noinline]] static void op_run_model(uint32_t dma_in_flag) {
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    const uint32_t active = AT_MODEL_ACTIVE_TILES;
    if (tile >= active) {
        return;
    }

    // Optional Zero-BAR0 Host DMA input fetch on Tile 0 (Design A global-landed guarded!).
    if (!tile && dma_in_flag != 0u) {
        const uint64_t host_dma = (uint64_t(c->host_out_hi) << 32) | uint64_t(c->host_out_lo);
        if (host_dma != 0u) {
            at_noc_read_pcie(c->pcie_coord, host_dma + (128u << 10), AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_BYTES, 0x51u);
            FENCE();
        }
    }

    // Broadcast model input from root tile 0 to all active tiles once at inference entry.
    if (active > 1u) {
        if (!tile) {
            FENCE_L1();
            mcast_write(AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_L1_ADDR, AT_MODEL_INPUT_BYTES);
        }
        at_sync_active();
    }

    // Dynamic AT-Verify-checked compact_bf16 buffer inside scratch + 48 KiB non-root gather staging in AT_SHARED_ADDR.
    const uint32_t compact_bf16_addr = AT_MODEL_COMPACT_BF16_ADDR;
    const uint32_t local_stage_addr = AT_SHARED_ADDR + 0x1000u;

    // Cache last packed x_tiled source so fanout branches (Q/K/V, Gate/Up, CSP) skip redundant BF16 pack+mcast+scatter!
    uint32_t last_xt_src = 0u;
    uint32_t last_xt_m = 0u;
    uint32_t last_xt_k = 0u;

    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const uint32_t lt0 = wall_clock();
        const AtLayerDesc &lyr = AT_MODEL_LAYERS[l];

        if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
            const AtTileShard &sh = AT_MODEL_SHARDS[l][tile];
            const bool xt_hit = (lyr.pre_norm == AT_NORM_NONE) && (lyr.input_l1_addr == last_xt_src) &&
                                (lyr.m_logical == last_xt_m) && (lyr.k_logical == last_xt_k);

            if (!xt_hit) {
                if (lyr.pre_norm == AT_NORM_NONE) {
                    // ZERO-NoC 4-CPU on-tile parallel direct FP32 -> x_tiled BF16 packing!
                    // Eliminates compact_bf16 double-copy, noc_write_sync, mcast_write, and 2 collective barriers!
                    if (lyr.m_logical >= 4u) {
                        const uint32_t k_arg = (lyr.k_logical & 0xFFFFu) | (lyr.k_padded << 16);
                        const uint32_t m_arg = (lyr.m_logical & 0xFFFFu) | (lyr.m_padded << 16);
                        const uint32_t p0 = trisc_issue4(0u, AT_TRISC_CMD_PACK_X, lyr.input_l1_addr, AT_MODEL_X_TILED_ADDR, k_arg, m_arg);
                        const uint32_t p1 = trisc_issue4(1u, AT_TRISC_CMD_PACK_X, lyr.input_l1_addr, AT_MODEL_X_TILED_ADDR, k_arg, m_arg);
                        const uint32_t p2 = trisc_issue4(2u, AT_TRISC_CMD_PACK_X, lyr.input_l1_addr, AT_MODEL_X_TILED_ADDR, k_arg, m_arg);
                        const uint32_t r1 = lyr.m_logical / 4u;
                        if (r1 > 0u) {
                            at_pack_x_tiled_rows((const float *)lyr.input_l1_addr, AT_MODEL_X_TILED_ADDR,
                                                 lyr.k_logical, lyr.k_padded, lyr.m_padded, 0u, r1);
                        }
                        trisc_wait(0u, p0);
                        trisc_wait(1u, p1);
                        trisc_wait(2u, p2);
                    } else {
                        at_pack_x_tiled_rows((const float *)lyr.input_l1_addr, AT_MODEL_X_TILED_ADDR,
                                             lyr.k_logical, lyr.k_padded, lyr.m_padded, 0u, lyr.m_logical);
                    }
                    FENCE_L1();
                    last_xt_src = lyr.input_l1_addr;
                    last_xt_m = lyr.m_logical;
                    last_xt_k = lyr.k_logical;
                } else {
                    // Row-parallel pre-norm + BF16 packing across active tiles.
                    const uint32_t r0 = (lyr.m_logical > 1u && active > 1u) ? ((tile * lyr.m_logical) / active) : 0u;
                    const uint32_t r1 = (lyr.m_logical > 1u && active > 1u) ? (((tile + 1u) * lyr.m_logical) / active)
                                                                            : (!tile ? lyr.m_logical : 0u);
                    const float *in_f32 = (const float *)lyr.input_l1_addr;
                    const uint32_t row_bf16_bytes = lyr.k_logical * 2u;
                    if (r1 > r0) {
                        uint16_t *compact = (tile == 0u) ? (uint16_t *)compact_bf16_addr : (uint16_t *)local_stage_addr;
                        for (uint32_t r = r0; r < r1; ++r) {
                            const float *row_in = in_f32 + r * lyr.k_logical;
                            uint16_t *row_dst = compact + (tile == 0u ? r : (r - r0)) * lyr.k_logical;
                            if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                                at_layernorm_pack_bf16(row_in, row_dst, lyr.k_logical, lyr.norm_eps);
                            } else {
                                at_rmsnorm_pack_bf16(row_in, row_dst, lyr.k_logical, lyr.norm_eps);
                            }
                        }
                        FENCE_L1();
                        if (tile != 0u) {
                            noc_write_sync(c->root_coord, compact_bf16_addr + r0 * row_bf16_bytes,
                                           local_stage_addr, (r1 - r0) * row_bf16_bytes);
                        }
                    }
                    if (active > 1u) {
                        if (lyr.m_logical > 1u) {
                            at_sync_active();
                        }
                        if (!tile) {
                            const uint32_t compact_bytes = ((lyr.m_logical * row_bf16_bytes) + 3u) & ~3u;
                            FENCE_L1();
                            mcast_write(compact_bf16_addr, compact_bf16_addr, compact_bytes);
                        }
                        at_sync_active();
                    }

                    const uint32_t nt = lyr.m_padded;
                    if ((lyr.k_logical & 15u) == 0u) {
                        const auto *src32 = (const uint32_t *)compact_bf16_addr;
                        auto *xt32 = (uint32_t *)AT_MODEL_X_TILED_ADDR;
                        const uint32_t k_tiles_valid = lyr.k_logical >> 4;
                        const uint32_t k_tiles_pad = lyr.k_padded >> 4;
                        for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                            const uint32_t *srow = src32 + r * (lyr.k_logical >> 1);
                            for (uint32_t kt = 0u; kt < k_tiles_valid; ++kt) {
                                uint32_t *dface = xt32 + (kt * nt + r) * 8u;
                                const uint32_t *sface = srow + kt * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) {
                                    dface[w] = sface[w];
                                }
                            }
                            for (uint32_t kt = k_tiles_valid; kt < k_tiles_pad; ++kt) {
                                uint32_t *dface = xt32 + (kt * nt + r) * 8u;
                                for (uint32_t w = 0u; w < 8u; ++w) {
                                    dface[w] = 0u;
                                }
                            }
                        }
                    } else {
                        const uint16_t *compact = (const uint16_t *)compact_bf16_addr;
                        uint16_t *x_tiled = (uint16_t *)AT_MODEL_X_TILED_ADDR;
                        for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                            for (uint32_t k = 0u; k < lyr.k_logical; ++k) {
                                x_tiled[((k >> 4) * nt + r) * 16u + (k & 15u)] = compact[r * lyr.k_logical + k];
                            }
                            for (uint32_t k = lyr.k_logical; k < lyr.k_padded; ++k) {
                                x_tiled[((k >> 4) * nt + r) * 16u + (k & 15u)] = 0u;
                            }
                        }
                    }
                    FENCE_L1();
                    last_xt_src = 0u;
                }
            }

            if (sh.strip_count > 0u) {
                const uint32_t k_tiles = lyr.k_padded / 16u;
                const uint32_t nt = lyr.m_padded;

                const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.activation != AT_ACT_NONE);
                AuturboStripDesc sd{};
                sd.x_addr = AT_MODEL_X_TILED_ADDR;
                sd.w_base = sh.pin_l1_addr;
                sd.out_addr = AT_MODEL_STRIP_OUT_ADDR;
                sd.w_strip_bytes = lyr.strip_bytes;
                sd.n_strips = sh.strip_count;
                sd.k_tiles = k_tiles;
                sd.nt = nt;
                sd.phases = lyr.fidelity;
                sd.w_format = lyr.weight_format;
                sd.sfpu_act = hw_sfpu_act ? lyr.activation : AT_ACT_NONE;
                run_strip_local(sd);

                const float *strip_out = (const float *)AT_MODEL_STRIP_OUT_ADDR;
                const float *bias_ptr = lyr.bias_l1_addr ? (const float *)lyr.bias_l1_addr : nullptr;
                const float *res_ptr = lyr.residual_l1_addr ? (const float *)lyr.residual_l1_addr : nullptr;
                float *local_stage = (tile == 0u) ? (float *)lyr.output_l1_addr : (float *)local_stage_addr;

                for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                    for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t c_idx = (sh.strip_start + s) * 16u + i;
                            if (c_idx >= lyr.n_logical) {
                                continue;
                            }
                            float v = strip_out[(s * nt + r) * 16u + i];
                            if (bias_ptr) {
                                v = q4_add(v, bias_ptr[c_idx]);
                            }
                            if (!hw_sfpu_act) {
                                v = at_apply_activation(v, lyr.activation);
                            }
                            if (res_ptr) {
                                v = q4_add(v, res_ptr[r * lyr.n_logical + c_idx]);
                            }
                            const uint32_t sh_n_count = uint32_t(sh.strip_count) * 16u;
                            if (tile == 0u) {
                                local_stage[r * lyr.n_logical + c_idx] = v;
                            } else {
                                local_stage[r * sh_n_count + s * 16u + i] = v;
                            }
                        }
                    }
                }
                FENCE_L1();

                if (tile != 0u) {
                    const uint32_t sh_n_start = uint32_t(sh.strip_start) * 16u;
                    const uint32_t sh_n_count = uint32_t(sh.strip_count) * 16u;
                    const uint32_t base_acks = noc_write_acks();
                    uint32_t exp_acks = 0u;
                    for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                        const uint32_t n_valid =
                            (sh_n_start + sh_n_count <= lyr.n_logical) ? sh_n_count : (lyr.n_logical - sh_n_start);
                        const uint32_t src_a = local_stage_addr + (r * sh_n_count) * 4u;
                        const uint32_t dst_a = lyr.output_l1_addr + (r * lyr.n_logical + sh_n_start) * 4u;
                        exp_acks += noc_write_async(c->root_coord, dst_a, src_a, n_valid * 4u);
                    }
                    AT_WAIT(noc_write_acks() - base_acks >= exp_acks, AT_FAM_MCAST, AT_SITE(0x06u), true);
                }
            }
        } else if (lyr.op_kind == AT_KOP_NORM) {
            // Row-parallel affine-folded LayerNorm / RMSNorm across active tiles using 1-cycle local SRAM!
            const uint32_t r0 = (tile * lyr.m_logical) / active;
            const uint32_t r1 = ((tile + 1u) * lyr.m_logical) / active;
            const float *in_f32 = (const float *)lyr.input_l1_addr;
            const uint32_t row_bytes = lyr.k_logical * 4u;
            for (uint32_t r = r0; r < r1; ++r) {
                float *dst_row = (tile == 0u) ? ((float *)lyr.output_l1_addr + r * lyr.k_logical)
                                              : (float *)local_stage_addr;
                if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                    at_layernorm_folded(in_f32 + r * lyr.k_logical, dst_row, lyr.k_logical, lyr.norm_eps);
                } else {
                    at_rmsnorm_folded(in_f32 + r * lyr.k_logical, dst_row, lyr.k_logical, lyr.norm_eps);
                }
                if (tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                }
            }
            if (tile == 0u) {
                FENCE_L1();
            }
        } else if (lyr.op_kind == AT_KOP_ROPE) {
            // 2D (head, pos)-sharded split-half RoPE across ALL active tiles (100% tile utilization even for 2 KV heads!).
            const uint32_t total_work = lyr.num_q_heads * lyr.m_logical;
            const uint32_t w0 = (tile * total_work) / active;
            const uint32_t w1 = ((tile + 1u) * total_work) / active;
            if (w1 > w0) {
                const uint32_t dh = lyr.head_dim;
                const uint32_t dh_bytes = dh * 4u;
                const float *in_f32 = (const float *)lyr.input_l1_addr;
                const float *cs = (const float *)lyr.aux_l1_addr;
                const uint32_t base_acks = noc_write_acks();
                uint32_t exp_acks = 0u;
                for (uint32_t w = w0; w < w1; ++w) {
                    const uint32_t h = w / lyr.m_logical;
                    const uint32_t r = w - h * lyr.m_logical;
                    float *dst = (tile == 0u) ? ((float *)lyr.output_l1_addr + r * lyr.n_logical + h * dh)
                                              : ((float *)local_stage_addr + (w - w0) * dh);
                    at_rope_one(in_f32, dst, cs, lyr.num_q_heads, dh, h, r);
                    if (tile != 0u) {
                        FENCE_L1();
                        const uint32_t src_a = local_stage_addr + (w - w0) * dh_bytes;
                        const uint32_t dst_a = lyr.output_l1_addr + (r * lyr.n_logical + h * dh) * 4u;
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
        } else if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
            // 2D (head, query_row)-sharded Online-Softmax Multi-Head / GQA / MQA FlashAttention across ALL active tiles!
            const uint32_t total_work = lyr.num_q_heads * lyr.m_logical;
            const uint32_t w0 = (tile * total_work) / active;
            const uint32_t w1 = ((tile + 1u) * total_work) / active;
            if (w1 > w0) {
                const uint32_t dh = lyr.head_dim;
                const uint32_t dh_bytes = dh * 4u;
                const float *Q = (const float *)lyr.input_l1_addr;
                const float *K = (const float *)lyr.src1_l1_addr;
                const float *V = (const float *)lyr.src2_l1_addr;
                // Group contiguous query rows belonging to the same head so K_head is staged once in 1-cycle SRAM!
                uint32_t w = w0;
                while (w < w1) {
                    const uint32_t h = w / lyr.m_logical;
                    const uint32_t qi0 = w - h * lyr.m_logical;
                    const uint32_t head_end = (h + 1u) * lyr.m_logical;
                    const uint32_t w_seg = (w1 < head_end) ? w1 : head_end;
                    const uint32_t qi1 = w_seg - h * lyr.m_logical;
                    if (tile == 0u) {
                        at_flash_attn_rows(Q, K, V,
                                           (float *)lyr.output_l1_addr + qi0 * lyr.n_logical,
                                           lyr.n_logical, h * dh, lyr.m_logical,
                                           lyr.num_q_heads, lyr.num_kv_heads, dh, h, qi0, qi1,
                                           lyr.attn_scale, lyr.causal != 0u);
                    } else {
                        at_flash_attn_rows(Q, K, V, (float *)local_stage_addr, dh, 0u, lyr.m_logical,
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
        } else if (lyr.op_kind == AT_KOP_GATED_ACT) {
            // Element-sharded SwiGLU / GeGLU / Mul / Add across active tiles.
            const uint32_t total = lyr.m_logical * lyr.n_logical;
            const uint32_t e0 = (tile * total) / active;
            const uint32_t e1 = ((tile + 1u) * total) / active;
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
        } else if (lyr.op_kind == AT_KOP_IM2COL) {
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
                uint32_t *dst_row = (tile == 0u) ? ((uint32_t *)lyr.output_l1_addr + r * lyr.n_logical)
                                                 : (uint32_t *)local_stage_addr;
                at_concat_c_one_row(a_u32, b_u32, dst_row, lyr.concat_c0, lyr.concat_c1, r);
                if (tile != 0u) {
                    FENCE_L1();
                    noc_write_sync(c->root_coord, lyr.output_l1_addr + r * row_bytes, local_stage_addr, row_bytes);
                }
            }
            if (tile == 0u) {
                FENCE_L1();
            }
        }

        // Invalidate x_tiled cache if this step overwrote the cached source L1 buffer.
        if (lyr.output_l1_addr == last_xt_src) {
            last_xt_src = 0u;
        }

        // Gather barrier across active tiles + broadcast assembled SSA tensor for downstream DAG consumers.
        if (active > 1u) {
            at_sync_active();
            if (l + 1u < AT_MODEL_NUM_LAYERS) {
                const uint32_t out_bytes = lyr.m_logical * lyr.n_logical * 4u;
                if (!tile) {
                    FENCE_L1();
                    mcast_write(lyr.output_l1_addr, lyr.output_l1_addr, out_bytes);
                }
                at_sync_active();
            }
        }

        if (!tile && l < AT_MAX_PROFILE_LAYERS) {
            PHYS_WR32(AT_LAYER_CYCLES_ADDR + 4u * l, wall_clock() - lt0);
        }
    }

    if (!tile) {
        at_status()->layers_executed = AT_MODEL_NUM_LAYERS;
    }
}

extern "C" void brisc_main() {
    at_hw_init();
    const volatile AuturboConfig *c = at_cfg();
    const uint32_t tile = c->tile_idx;
    calibrate_waits();
    waypoint(0x11u);
    trisc_boot_all();
    // Zero x_tiled scratch once at boot so per-layer inference only scatters active rows.
    if (tile < AT_MODEL_ACTIVE_TILES) {
        auto *xt = (uint32_t *)AT_MODEL_X_TILED_ADDR;
        for (uint32_t i = 0u; i < AT_MODEL_X_TILED_BYTES / 4u; ++i) {
            xt[i] = 0u;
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
            op_run_model(cmd->arg0);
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
            // Zero-MMIO host completion: DMA final output tensor + 64B AuturboStatus directly to pinned host RAM!
            const uint64_t host_dma = (uint64_t(c->host_out_hi) << 32) | uint64_t(c->host_out_lo);
            if (op == AT_OP_RUN_MODEL && host_dma != 0u) {
                noc_write_pcie_sync(c->pcie_coord, host_dma + 64u, AT_MODEL_OUTPUT_L1_ADDR, AT_MODEL_OUTPUT_BYTES);
                noc_write_pcie_sync(c->pcie_coord, host_dma, AT_STATUS_ADDR, sizeof(AuturboStatus));
            }
        }
    }
}
