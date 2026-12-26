// SPDX-License-Identifier: Apache-2.0
// Resident Blackhole NCRISC asynchronous GDDR6 DRAM prefetcher on NoC0.
// Resident at AT_NCRISC_ADDR [0x018000, 0x01C000) with 32 B mailbox at 0x01BFE0.
// Enforces Blackhole Design (A) noc_reads_landed() (NIU_MST_RD_RESP_RECEIVED on NoC0)
// and SYS-1419 tail-safe >=2 KiB aligned DRAM reads, verified by check_reads.py (0 U sites).

#include <stdint.h>

#include "third_party/ckernel_ops.h"
#include "third_party/fw.h"
#include "auturbo_fw_abi.h"

#define NOC_READ_CMD_BUF     0u
#define NOC_MAX_BULK         16384u
#define NOC_RD_RESP_RECEIVED (NOC_COUNTER_BASE + 2u * 4u)

namespace {

static inline volatile AuturboTriscMailbox &ncrisc_mailbox() {
    return *(volatile AuturboTriscMailbox *)AT_NCRISC_MAILBOX_ADDR;
}

static inline uint32_t read_csr_7c0() {
    uint32_t v = 0u;
    __asm__ volatile("csrr %0, 0x7c0" : "=r"(v));
    return v;
}

static inline void noc0_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(NOC0_BASE + offset, value);
}

static inline uint32_t noc0_rd(uint32_t offset) {
    return PHYS_RD32(NOC0_BASE + offset);
}

static inline uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

static inline void noc0_wait_cmd_ready(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    while (noc0_rd(ctrl) || !((noc0_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu)) {
    }
}

static inline void noc0_wait_cmd_accepted(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    while (noc0_rd(ctrl)) {
    }
}

static inline __attribute__((always_inline)) void noc_wait_outstanding_id(uint32_t id) {
    noc0_wait_cmd_accepted(NOC_READ_CMD_BUF);
    while (noc0_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t)) & 0xFFu) {
    }
}

static inline __attribute__((always_inline)) void noc_read_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr,
                                                                    uint32_t dst_addr, uint32_t size,
                                                                    uint32_t &reads_issued) {
    noc0_wait_cmd_ready(NOC_READ_CMD_BUF);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), id << 10);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CMD_CTRL), 1u);
    noc0_wait_cmd_accepted(NOC_READ_CMD_BUF);
    ++reads_issued;
}

// Blackhole Design (A) global-landed NoC0 read guard: waits for NIU_MST_RD_RESP_RECEIVED.
[[gnu::always_inline]] static inline void noc_reads_landed(uint32_t site, uint32_t reads_issued) {
    (void)site;
    while (int32_t(noc0_rd(NOC_RD_RESP_RECEIVED) - reads_issued) < 0) {
    }
}

[[gnu::noinline]] static void ncrisc_dram_read(uint32_t mode, uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t a4) {
    // Snapshot NoC0 RD_RESP_RECEIVED baseline per call so idle-window BRISC PCIe reads stay synced.
    // Pipelines all strips/chunks through the 16-entry NoC0 command FIFO before one Design (A) wait.
    uint32_t reads_issued = noc0_rd(NOC_RD_RESP_RECEIVED);
    const volatile AuturboConfig *cfg = (const volatile AuturboConfig *)AT_CONFIG_ADDR;
    const uint32_t cnt = (mode == AT_NCRISC_CMD_DRAM_READ)
                             ? 1u
                             : ((mode == AT_NCRISC_CMD_DRAM_READ_STRIDED) ? (a0 >> 16) : (a0 >> 16));
    for (uint32_t s = 0u; s < cnt; ++s) {
        uint32_t src_coord = a0 & 0xFFFFu;
        uint32_t src_addr = a1;
        uint32_t dst_addr = a2;
        const uint32_t size = a3;
        if (mode == AT_NCRISC_CMD_DRAM_READ_STRIDED) {
            src_addr = a1 + s * a4;
            dst_addr = a2 + s * size;
        } else if (mode == AT_NCRISC_CMD_DRAM_READ_T3_BATCH) {
            const uint32_t stripe = (a0 & 0xFFFFu) + s;
            const uint32_t ch = stripe & 7u;
            src_coord = cfg->dram_noc0[ch];
            src_addr = a1 + (stripe >> 3) * size;
            dst_addr = a2 + s * size;
        }
        uint32_t done = 0u;
        while (done < size) {
            const uint32_t rest = size - done;
            const uint32_t chunk = (rest <= NOC_MAX_BULK)
                                       ? rest
                                       : ((rest - NOC_MAX_BULK < 2048u) ? (NOC_MAX_BULK - 2048u) : NOC_MAX_BULK);
            noc_read_async_id(0u, src_coord, src_addr + done, dst_addr + done, chunk, reads_issued);
            done += chunk;
        }
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x60u, reads_issued);
    FENCE_L1();
}

} // namespace

extern "C" [[gnu::optimize("Os")]] void ncrisc_main() {
    // Enable NoC0 16-entry command FIFO (NIU_CFG_0 bit 16 = 1) and configure non-posted read cmd buf 0.
    noc0_wr(0x100u, noc0_rd(0x100u) | (1u << 16));
    const uint32_t me0 = noc0_rd(NOC_ID_LOGICAL) & 0xFFFu;
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), me0);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc0_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_RD_NONPOSTED);
    noc0_wr(NOC_COUNTER_CLEAR, 0xFFFFu);
    FENCE();

    volatile AuturboTriscMailbox &box = ncrisc_mailbox();
    box.args[4] = AT_NCRISC_ALIVE;
    FENCE();

    uint32_t seen = box.done;
    for (;;) {
        FENCE();
        const uint32_t seq = box.seq;
        if (seq == seen) {
            continue;
        }
        const uint32_t cmd = box.cmd;
        if (cmd == AT_NCRISC_CMD_PARK) {
            box.done = seq;
            FENCE();
            for (;;) {
                FENCE();
            }
        }
        uint32_t args[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            args[i] = box.args[i];
        }
        if (cmd == AT_NCRISC_CMD_PING) {
            box.args[1] = read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK;
            box.args[3] = (args[0] ^ 0x50494E04u) + 5u;
        } else if (cmd == AT_NCRISC_CMD_DRAM_READ || cmd == AT_NCRISC_CMD_DRAM_READ_STRIDED ||
                   cmd == AT_NCRISC_CMD_DRAM_READ_T3_BATCH) {
            ncrisc_dram_read(cmd, args[0], args[1], args[2], args[3], args[4]);
        }
        FENCE();
        box.done = seq;
        FENCE();
        seen = seq;
    }
}
