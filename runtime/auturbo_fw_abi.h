// SPDX-License-Identifier: Apache-2.0
// Shared L1 memory map, command protocol, and 3-TRISC STRIP_MM ABI for tt-auturbo
// on Blackhole p150. Matches targets/blackhole_p150/spec.json byte-for-byte and is
// compiled identically by host C++20 and Blackhole RISC-V BRISC/TRISC firmware.
#pragma once

#include <stdint.h>

#define AT_MAX_TILES       128u
#define AT_MCAST_MAX_RECTS 8u
#define AT_DRAM_CHANNELS   8u

// Static L1 Memory Map (0x000000 .. 0x180000 = 1,536 KiB per Blackhole Tensix tile):
//   0x000000 .. 0x018000 ( 96 KiB) BRISC firmware ([0x10, 0x20) ARC scratch preserved)
//   0x018000 .. 0x01C000 ( 16 KiB) NCRISC firmware slot
//   0x01C000 .. 0x01D000 (  4 KiB) AuturboConfig + tile coords table
//   0x01D000 .. 0x021000 ( 16 KiB) Cmd, Status, Ctrl (barriers, waypoints, wait cal)
//   0x021000 .. 0x023000 (  8 KiB) Section D fail slots (128 x 64 B on tile 0)
//   0x023000 .. 0x030000 ( 52 KiB) Shared gather / ping verification staging
//   0x030000 .. 0x080000 (320 KiB) Transient scratch (act_a, act_b, act_res, x_tiled, strip_out)
//   0x080000 .. 0x0A0000 (128 KiB) Persistent handoff (biases, cross-stage KV/handoff)
//   0x0A0000 .. 0x16E000 (824 KiB) Persistent L1-pinned weight strips (96.56 MiB across 120 tiles)
//   0x16E000 .. 0x173000 ( 20 KiB) Resident TRISC0 + 32 B mailbox at end
//   0x173000 .. 0x178000 ( 20 KiB) Resident TRISC1 + 32 B mailbox at end
//   0x178000 .. 0x17C000 ( 16 KiB) Resident TRISC2 + 32 B mailbox at end
//   0x17C000 .. 0x17E000 (  8 KiB) StripDesc + MmSync + MmDiag + FailStage
//   0x17E000 .. 0x180000 (  8 KiB) Reserved tail

#define AT_L1_ARC_SCRATCH_ADDR 0x000010u
#define AT_L1_ARC_SCRATCH_SIZE 0x000010u

#define AT_FW_END              0x018000u
#define AT_NCRISC_ADDR         0x018000u
#define AT_NCRISC_BYTES        0x004000u
#define AT_CONFIG_ADDR         0x01C000u
#define AT_COORDS_ADDR         (AT_CONFIG_ADDR + 0x0200u)
#define AT_CMD_ADDR            0x01D000u
#define AT_STATUS_ADDR         0x01D400u
#define AT_CTRL_ADDR           0x01D800u
#define AT_FAIL_SLOTS_ADDR     0x021000u
#define AT_FAIL_SLOT_BYTES     64u
#define AT_SHARED_ADDR         0x023000u

#define AT_SCRATCH_ADDR        0x030000u
#define AT_SCRATCH_BYTES       0x050000u
#define AT_HANDOFF_ADDR        0x080000u
#define AT_HANDOFF_BYTES       0x020000u
#define AT_PIN_ADDR            0x0A0000u
#define AT_PIN_BYTES           0x0CE000u

#define AT_TRISC0_ADDR         0x16E000u
#define AT_TRISC0_BYTES        0x005000u
#define AT_TRISC1_ADDR         0x173000u
#define AT_TRISC1_BYTES        0x005000u
#define AT_TRISC2_ADDR         0x178000u
#define AT_TRISC2_BYTES        0x004000u

#define AT_MM_CTRL_ADDR        0x17C000u
#define AT_MM_CTRL_BYTES       0x002000u
#define AT_MM_DESC_ADDR        (AT_MM_CTRL_ADDR + 0x0000u)
#define AT_MM_DIAG_ADDR        (AT_MM_CTRL_ADDR + 0x0200u)
#define AT_FAIL_STAGE_ADDR     (AT_MM_CTRL_ADDR + 0x1F80u)
#define AT_L1_END              0x180000u

// Control words inside AT_CTRL_ADDR [0x01D800, 0x021000).
#define AT_CMD_GO_ADDR         (AT_CTRL_ADDR + 0x000u)
#define AT_STEP_GO_ADDR        (AT_CTRL_ADDR + 0x004u)
#define AT_STEP_SEQ_ADDR       (AT_CTRL_ADDR + 0x008u)
#define AT_BARRIER_COUNT_ADDR  (AT_CTRL_ADDR + 0x00Cu)
#define AT_BARRIER_TARGET_ADDR (AT_CTRL_ADDR + 0x010u)
#define AT_ATOMIC_RET_ADDR     (AT_CTRL_ADDR + 0x01Cu)
#define AT_WAYPOINT_ADDR       (AT_CTRL_ADDR + 0x020u)
#define AT_ERROR_ADDR          (AT_CTRL_ADDR + 0x024u)
#define AT_WAIT_CAL_ADDR       (AT_CTRL_ADDR + 0x040u)

// Dedicated active-tile sub-grid barrier words (zeroed at boot).
#define AT_ACTIVE_BARRIER_CNT  (AT_CTRL_ADDR + 0x060u)
#define AT_ACTIVE_BARRIER_TGT  (AT_CTRL_ADDR + 0x064u)
#define AT_ACTIVE_STEP_GO      (AT_CTRL_ADDR + 0x068u)
#define AT_ACTIVE_STEP_SEQ     (AT_CTRL_ADDR + 0x06Cu)

// Dedicated 2-stage hierarchical row/col barrier words (zeroed at boot).
#define AT_ROW_BARRIER_CNT     (AT_CTRL_ADDR + 0x070u)
#define AT_ROW_BARRIER_TGT     (AT_CTRL_ADDR + 0x074u)
#define AT_ROW_STEP_GO         (AT_CTRL_ADDR + 0x078u)
#define AT_ROW_STEP_SEQ        (AT_CTRL_ADDR + 0x07Cu)
#define AT_COL_BARRIER_CNT     (AT_CTRL_ADDR + 0x080u)
#define AT_COL_BARRIER_TGT     (AT_CTRL_ADDR + 0x084u)
#define AT_PAIR_BARRIER_CNT    (AT_CTRL_ADDR + 0x090u)
#define AT_PAIR_BARRIER_TGT    (AT_CTRL_ADDR + 0x094u)
#define AT_PAIR_STEP_GO        (AT_CTRL_ADDR + 0x098u)
#define AT_PAIR_STEP_SEQ       (AT_CTRL_ADDR + 0x09Cu)

// Per-layer cycle profiling slots inside AT_CTRL_ADDR + 0x100 (up to 1024 steps; fits in [0x1D900, 0x1E900) << 0x21000).
#define AT_LAYER_CYCLES_ADDR   (AT_CTRL_ADDR + 0x100u)
#define AT_MAX_PROFILE_LAYERS  1024u

// Blackhole NoC & CSR constants.
#define AT_NOC1_BASE               0xFFB30000u
#define AT_NOC_CTRL_RD_NONPOSTED   0x2090u
#define AT_NOC_CTRL_WR_NONPOSTED   0x2092u
#define AT_NOC_CTRL_WR_MCAST       (0x2u | 0x10u | 0x20u | 0x80u | (4u << 13) | 0x100u)
#define AT_NOC_MCAST_ID            7u
#define AT_CSR_CFG0_HARDENED_MASK  ((1u << 3) | (1u << 18))

// Boot / park sentinels & opcodes.
#define AT_BOOT_MAGIC          0xB007A700u
#define AT_PARK_MAGIC          0x9A8CA700u
#define AT_OP_PING             1u
#define AT_OP_PARK             2u
#define AT_OP_RUN_MODEL        3u
#define AT_HOST_DMA_BYTES      (2u << 20)
#define AT_HOST_DMA_IN_OFFSET  (1u << 20)

// TRISC mailbox protocol (32 bytes at end of each TRISC region).
#define AT_TRISC_MAILBOX(tr) \
    ((tr) == 0u ? (AT_TRISC0_ADDR + AT_TRISC0_BYTES - 32u) \
                : ((tr) == 1u ? (AT_TRISC1_ADDR + AT_TRISC1_BYTES - 32u) \
                              : (AT_TRISC2_ADDR + AT_TRISC2_BYTES - 32u)))

#define AT_TRISC_ALIVE         0xA11CE700u
#define AT_TRISC_CMD_SETUP     1u
#define AT_TRISC_CMD_PING      2u
#define AT_TRISC_CMD_PARK      3u
#define AT_TRISC_CMD_STRIP_INIT 4u
#define AT_TRISC_CMD_STRIP_MM  5u
#define AT_TRISC_CMD_PACK_X    6u
#define AT_TRISC_CMD_PACK_ROW  7u
#define AT_TRISC_CMD_PACK_BF16_STRIDED    8u
#define AT_TRISC_CMD_SCATTER_BF16_STRIDED 9u

// NCRISC asynchronous DRAM prefetcher mailbox protocol (32 B at end of AT_NCRISC_ADDR).
#define AT_NCRISC_MAILBOX_ADDR (AT_NCRISC_ADDR + AT_NCRISC_BYTES - 32u)
#define AT_NCRISC_ALIVE        0xA11CE800u
#define AT_NCRISC_CMD_PING     1u
#define AT_NCRISC_CMD_PARK     2u
#define AT_NCRISC_CMD_DRAM_READ 3u
#define AT_NCRISC_CMD_DRAM_READ_STRIDED 4u
#define AT_NCRISC_CMD_DRAM_READ_T3_BATCH 5u

#define AT_SEM_EMPTY           (1u << 0)
#define AT_SEM_FILLED          (1u << 1)
#define AT_SEM_UNP_DONE        (1u << 2)

#define AT_FMT_FP32            0u
#define AT_FMT_BF16            5u
#define AT_FMT_BFP8            6u
#define AT_FMT_BFP4            7u
#define AT_FMT_L1_ACC_FLAG     0x80u

// Activation & norm codes shared across emitter, firmware, and proxy.
#define AT_ACT_NONE            0u
#define AT_ACT_GELU            1u
#define AT_ACT_SILU            2u
#define AT_ACT_RELU            3u
#define AT_ACT_SWIGLU_GU       4u
#define AT_ACT_GEGLU_GU        5u
#define AT_ACT_CUSTOM_UNARY_BASE 16u
#define AT_ACT_CUSTOM_DUAL_BASE  128u

#define AT_NORM_NONE           0u
#define AT_NORM_LAYERNORM      1u
#define AT_NORM_RMSNORM        2u

// Descriptor-Driven Persistent Megakernel orthogonal opcodes (4 hardware families).
#define AT_KOP_LINEAR_FUSED    0u
#define AT_KOP_NORM            1u
#define AT_KOP_ROPE            2u
#define AT_KOP_FLASH_ATTN      3u
#define AT_KOP_GATED_ACT       4u
#define AT_KOP_IM2COL          5u
#define AT_KOP_CONCAT_C        6u
#define AT_KOP_BMM             7u
#define AT_KOP_POOL2D          8u
#define AT_KOP_RESIZE          9u
#define AT_KOP_GRID_SAMPLE     10u
#define AT_KOP_GATHER          11u
#define AT_KOP_ADARMS_NORM     12u
#define AT_KOP_DRAM_SPILL      13u
#define AT_KOP_DRAM_LOAD       14u
#define AT_KOP_CONV2D_STREAM   15u
#define AT_KOP_FOCUS_S2D       16u
#define AT_KOP_SLICE           17u
#define AT_KOP_TRANSPOSE       18u

// RoPE parameterization styles for AT_KOP_ROPE.
#define AT_ROPE_STYLE_THETA       0u
#define AT_ROPE_STYLE_HALF_SPLIT  1u
#define AT_ROPE_STYLE_ROTATE_HALF 2u

// 3-TRISC STRIP_MM execution modes.
#define AT_STRIP_MODE_STD         0u
#define AT_STRIP_MODE_ATTN_QK     1u
#define AT_STRIP_MODE_TILIZE      2u
#define AT_STRIP_MODE_TRANSPOSE16 3u
#define AT_STRIP_MODE_AXPBY       4u
#define AT_STRIP_MODE_SOFTMAX     5u
#define AT_STRIP_MODE_BF16_BINOP  6u

// Gated / binary elementwise modes for AT_KOP_GATED_ACT.
#define AT_GATED_NONE          0u
#define AT_GATED_SWIGLU        1u
#define AT_GATED_GEGLU         2u
#define AT_GATED_MUL           3u
#define AT_GATED_ADD           4u
#define AT_GATED_RELU          5u
#define AT_GATED_SILU          6u
#define AT_GATED_GELU          7u
#define AT_GATED_SIGMOID       8u
#define AT_GATED_SOFTMAX       9u
#define AT_GATED_CONCAT_M      10u
#define AT_GATED_DIV           11u
#define AT_GATED_RSQRT         12u
#define AT_GATED_RCP           13u
#define AT_GATED_EXP           14u
#define AT_GATED_LOG           15u
#define AT_GATED_TANH          16u
#define AT_GATED_SUB           17u
#define AT_GATED_SQUARE        18u
#define AT_GATED_SCALE         19u
#define AT_GATED_ADD_CONST     20u
#define AT_GATED_CLAMP         21u
#define AT_GATED_NEG           22u

struct AuturboConfig {
    uint32_t tile_idx;
    uint32_t num_tiles;
    uint32_t active_tiles;
    uint32_t my_coord;
    uint32_t root_coord;
    uint32_t grid_rows;
    uint32_t grid_cols;
    uint32_t row;
    uint32_t col;
    uint32_t mcast_count;
    uint32_t mcast_rects[AT_MCAST_MAX_RECTS][2];
    uint32_t active_mcast_count;
    uint32_t active_mcast_rects[AT_MCAST_MAX_RECTS][2];
    uint32_t dram_noc0[AT_DRAM_CHANNELS];
    uint32_t dram_noc1[AT_DRAM_CHANNELS];
    uint32_t pcie_coord;
    uint32_t host_out_lo;
    uint32_t host_out_hi;
    uint32_t test_flags;
    uint32_t row_leader_coord;
    uint32_t row_leader_tile;
    uint32_t row_mcast_count;
    uint32_t row_mcast_rects[4][2];
    uint32_t row_tiles;
    uint32_t active_rows;
    uint32_t pair_leader_coord;
    uint32_t pair_leader_tile;
    uint32_t pair_mcast_count;
    uint32_t pair_mcast_rects[4][2];
    uint32_t pair_tiles;
    uint32_t active_pairs;
};

struct AuturboCmd {
    uint32_t seq;
    uint32_t op;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
    uint32_t pad[10];
};

struct AuturboStatus {
    uint32_t done_seq;
    uint32_t error_word;
    uint32_t ping_echo;
    uint32_t tiles_verified;
    uint32_t trisc_alive_mask;
    uint32_t csr_7c0_sample;
    uint32_t total_cycles;
    uint32_t layers_executed;
    uint32_t total_cycles_hi;
    uint32_t pad[7];
};

struct AuturboTriscMailbox {
    uint32_t seq;
    uint32_t done;
    uint32_t cmd;
    uint32_t args[5];
};

struct AuturboStripDesc {
    uint32_t x_addr;
    uint32_t w_base;
    uint32_t out_addr;
    uint32_t w_strip_bytes;
    uint32_t n_strips;
    uint32_t k_tiles;
    uint32_t nt;
    uint32_t phases;
    uint32_t w_format;
    uint32_t sfpu_act;
    uint32_t sfpu_scale_bits;
    uint32_t aux_out_addr;
    uint32_t mode;
    uint32_t out_format;
    uint32_t pad[2];
};

struct AuturboMmDiag {
    uint32_t fail;
    uint32_t bc[3];
    uint32_t pad[4];
};

static_assert(sizeof(AuturboTriscMailbox) == 32u, "TRISC mailbox must be 32 B");
static_assert(sizeof(AuturboConfig) <= 0x200u, "AuturboConfig exceeds 512 B");
static_assert(sizeof(AuturboCmd) == 64u, "AuturboCmd must be 64 B");
static_assert(sizeof(AuturboStatus) == 64u, "AuturboStatus must be 64 B");
static_assert(sizeof(AuturboStripDesc) == 64u, "AuturboStripDesc must be 64 B");
static_assert(AT_PIN_ADDR + AT_PIN_BYTES == AT_TRISC0_ADDR, "L1 pin region abuts TRISC0");
static_assert(AT_TRISC2_ADDR + AT_TRISC2_BYTES == AT_MM_CTRL_ADDR, "TRISC2 abuts MM_CTRL");
static_assert(AT_MM_CTRL_ADDR + AT_MM_CTRL_BYTES <= AT_L1_END, "MM_CTRL within 1.5 MiB L1");
