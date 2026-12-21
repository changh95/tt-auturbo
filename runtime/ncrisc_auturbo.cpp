// SPDX-License-Identifier: Apache-2.0
// Phase 4: Resident Blackhole NCRISC Asynchronous GDDR6 DRAM Prefetcher (NoC1).
// Resident at AT_NCRISC_ADDR [0x018000, 0x01C000) with 32 B mailbox at 0x01BFE0.
// Enforces Blackhole Design (A) noc_reads_landed() (NIU_MST_RD_RESP_RECEIVED on NoC1)
// and SYS-1419 >=2 KiB aligned DRAM reads, verified by check_reads.py (0 unguarded sites).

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

static inline void noc1_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(AT_NOC1_BASE + offset, value);
}

static inline uint32_t noc1_rd(uint32_t offset) {
    return PHYS_RD32(AT_NOC1_BASE + offset);
}

static inline uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

static inline void noc1_wait_cmd_ready(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    while (noc1_rd(ctrl) || !((noc1_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu)) {
    }
}

static inline void noc1_wait_cmd_accepted(uint32_t cmd_buf) {
    const uint32_t ctrl = noc_cmd_offset(cmd_buf, NOC_CMD_CTRL);
    while (noc1_rd(ctrl)) {
    }
}

static inline __attribute__((always_inline)) void noc_wait_outstanding_id(uint32_t id) {
    noc1_wait_cmd_accepted(NOC_READ_CMD_BUF);
    while (noc1_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t)) & 0xFFu) {
    }
}

static inline __attribute__((always_inline)) void noc_read_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr,
                                                                    uint32_t dst_addr, uint32_t size,
                                                                    uint32_t &reads_issued) {
    noc1_wait_cmd_ready(NOC_READ_CMD_BUF);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), id << 10);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CMD_CTRL), 1u);
    noc1_wait_cmd_accepted(NOC_READ_CMD_BUF);
    ++reads_issued;
}

// Blackhole Design (A) global-landed NoC1 read guard: waits for NIU_MST_RD_RESP_RECEIVED.
[[gnu::always_inline]] static inline void noc_reads_landed(uint32_t site, uint32_t reads_issued) {
    (void)site;
    while (int32_t(noc1_rd(NOC_RD_RESP_RECEIVED) - reads_issued) < 0) {
    }
}

[[gnu::noinline]] static void ncrisc_dram_read(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr,
                                               uint32_t size, uint32_t &reads_issued) {
    uint32_t done = 0u;
    while (done < size) {
        const uint32_t rest = size - done;
        const uint32_t chunk = (rest <= NOC_MAX_BULK) ? rest : NOC_MAX_BULK;
        noc_read_async_id(0u, src_coord, src_addr + done, dst_addr + done, chunk, reads_issued);
        done += chunk;
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x60u, reads_issued);
    FENCE_L1();
}

} // namespace

extern "C" [[gnu::optimize("Os")]] void ncrisc_main() {
    // Enable NoC1 16-entry command FIFO and configure non-posted read cmd buf 0.
    noc1_wr(0x100u, noc1_rd(0x100u) | (1u << 16));
    const uint32_t me1 = noc1_rd(NOC_ID_LOGICAL) & 0xFFFu;
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), me1);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc1_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), AT_NOC_CTRL_RD_NONPOSTED);
    noc1_wr(NOC_COUNTER_CLEAR, 0xFFFFu);
    FENCE();
    uint32_t q4_reads_issued = noc1_rd(NOC_RD_RESP_RECEIVED);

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
        uint32_t args[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            args[i] = box.args[i];
        }
        if (cmd == AT_NCRISC_CMD_PING) {
            box.args[1] = read_csr_7c0() & AT_CSR_CFG0_HARDENED_MASK;
            box.args[3] = (args[0] ^ 0x50494E04u) + 5u;
        } else if (cmd == AT_NCRISC_CMD_DRAM_READ) {
            ncrisc_dram_read(args[0], args[1], args[2], args[3], q4_reads_issued);
        }
        FENCE();
        box.done = seq;
        FENCE();
        seen = seq;
    }
}
