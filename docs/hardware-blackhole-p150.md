# Tenstorrent Blackhole p150 Hardware Specification and Invariants

This guide documents the Blackhole p150 (p150b) memory map, five-core ABI, and silicon hazard invariants encoded across the compiler, verifier, and bare-metal runtime.

## Key Source Files

| File | Responsibility |
|---|---|
| `targets/blackhole_p150/spec.json` | Physical grid, L1/DRAM limits, NoC specs, hazard flags, toolchain paths |
| `targets/blackhole_p150/cost_model.py` | Silicon-calibrated analytical cycle models for DP placement and auto-tuning |
| `runtime/auturbo_fw_abi.h` | Shared C++20/RISC-V L1 address map, command protocol, mailbox & opcodes |
| `runtime/brisc_auturbo.cpp`, `ncrisc_auturbo.cpp`, `trisc_auturbo.cpp` | Five-core bare-metal persistent megakernel firmware |
| `runtime/read_sites_auturbo.md`, `read_sites_ncrisc.md` | Audited NoC read-site manifests verified by `tools/check_reads.py` |

---

## Physical Parameters (`targets/blackhole_p150/spec.json`)

| Parameter | Value |
|---|---|
| Usable Tensix Grid | `12 × 10 = 120` tiles (ETH dispatch, `harvest = 0x781`, dynamic coordinate discovery at boot) |
| AICLK | `1.35 GHz` |
| Per-Tile L1 SRAM | `1,536 KiB` (`0x000000 .. 0x180000`), `180 MiB` chip aggregate |
| External Memory | 8 GDDR6 channels (`512 GB/s` peak, `~440 GB/s` sustained) |
| Tile Processors | 5 RISC-V cores (`BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2`) + FPU + 32-lane SFPU + Dual NoC (`NoC0`/`NoC1`) |
| ISA / ABI | `rv32imf_zba_zbb_zicsr_zifencei_xtttensixbh_xttzbkb` / `ilp32f` (SFPI) |
| Supported Weight Formats | `BF16`, `BFP8_b`, `BFP4_b` (`LoFi` .. `HiFi4`, FP32 DST accumulation) |

---

## Static Per-Tile L1 Memory Map (`0x000000 .. 0x180000`)

| Address Range | Size | Owner | Purpose |
|---|---:|---|---|
| `0x000000 .. 0x018000` | 96 KiB | `BRISC` | BRISC firmware (`[0x10, 0x20)` ARC scratch preserved by linker & verifier) |
| `0x018000 .. 0x01C000` | 16 KiB | `NCRISC` | Resident NCRISC GDDR6 prefetcher (`504 B`) + 32 B mailbox at top |
| `0x01C000 .. 0x01D000` | 4 KiB | Shared | `AuturboConfig` + dynamically discovered logical-to-physical tile coordinates |
| `0x01D000 .. 0x021000` | 16 KiB | Shared | `AuturboCmd`, `AuturboStatus`, barrier words, per-layer cycle profile (`256` slots) |
| `0x021000 .. 0x023000` | 8 KiB | Shared | Section D fail-stop diagnostic slots (`128 × 64 B`) |
| `0x023000 .. 0x030000` | 52 KiB | Shared | Root staging (`48 KiB` at `0x024000`) + 16-byte aligned cross-tile reduction slots |
| `0x030000 .. 0x16E000` | **1,272 KiB** | Unified Arena | Dynamically partitioned at compile time: `x_tiled`, `strip_out`, `compact_bf16`, optional `fpu_dyn`, SSA interval-colored activations, persistent handoff (biases/RoPE), L1-pinned weight strips, and optional `dram_ping_a`/`dram_ping_b` double-buffers |
| `0x16E000 .. 0x17C000` | 56 KiB | `TRISC0/1/2` | Resident `TRISC0` (20 KiB) + `TRISC1` (20 KiB) + `TRISC2` (16 KiB) + 32 B mailboxes |
| `0x17C000 .. 0x17E000` | 8 KiB | Shared | `AuturboStripDesc`, `MmSync`, `MmDiag`, `FailStage` |
| `0x17E000 .. 0x180000` | 8 KiB | Reserved | Tail margin |

---

## Five-Core Execution Roles

- **BRISC** (`runtime/brisc_auturbo.cpp`): Orchestrates persistent megakernel execution, owns `NoC0` (active-subgrid gathers, multicasts, and zero-BAR0 PCIe Host DMA on Tile 0), drives `TRISC0/1/2` and `NCRISC` mailboxes, and runs parallel norm/packing/RoPE/Im2Col/Concat/epilogue stages.
- **NCRISC** (`runtime/ncrisc_auturbo.cpp`): Dedicated asynchronous GDDR6 DRAM prefetcher on `NoC1`, executing SYS-1419-compliant (`>= 2 KiB`) Design (A)-guarded reads into pairwise-disjoint `dram_ping_a`/`dram_ping_b` L1 buffers while BRISC and TRISC0/1/2 compute concurrently.
- **TRISC0** (`runtime/trisc_auturbo.cpp`): Hardware Unpacker (`SrcA` weights + `SrcB` `x_tiled` activations) plus parallel CPU row packing (`AT_TRISC_CMD_PACK_X` / `AT_TRISC_CMD_PACK_ROW`).
- **TRISC1** (`runtime/trisc_auturbo.cpp`): Tensix FPU `MVMUL` engine + programmable 32-lane hardware SFPU (`AT_STRIP_MODE_STD` unary/dual-DST epilogues and `AT_STRIP_MODE_ATTN_QK` in-place Softmax reductions).
- **TRISC2** (`runtime/trisc_auturbo.cpp`): Hardware FP32 Packer from DST to `AT_MODEL_STRIP_OUT_ADDR`.

---

## Blackhole Silicon Hazards Enforced by Construction

1. **NoC Read-Completion Race (Design A)**: `NIU_MST_REQS_OUTSTANDING_ID == 0` does not guarantee read payload visibility in L1. Every BRISC and NCRISC read waits on `NIU_MST_RD_RESP_RECEIVED` (`tools/check_reads.py`: `0` unguarded sites on both ELFs; Stage 4 `at-verify-rs` enforces `GLOBAL_LANDED`).
2. **SYS-1419 Minimum DRAM Request Size**: Every GDDR6 read/write is aligned to 64 B and sized to `>= 2,048 B`.
3. **10-Bit `SETADCXX` / 64-Row SrcB Limit**: Blackhole SrcB holds at most 64 rows (`g8 <= 8`, `x_end2 <= 1023`). All `M > 64` contractions automatically chunk in `BM = 64` blocks or 2D `BLOCK_2D` row groups.
4. **65,536-Datum BFP Unpacker Limit**: Blackhole's BFP8/BFP4 unpacker checks `first_datum + count <= 65536` (`256` `k_tiles` = `4,096` columns) and masks `ch0_z` and `tile_z_dim` to 8 bits. `tt-auturbo` sets `tile_y_dim = 64, tile_z_dim = kc / 4` and automatically chunks strips with `K > 4,096` into sequential `<= 256`-`k_tile` sub-strips in `pack_strip_16`, `TRISC0`, and the host proxy.
5. **NoC 16-Byte Src/Dst Alignment Congruence**: All cross-tile NoC writes satisfy `(src_addr & 15) == (dst_addr & 15)`.
6. **Hardened Config & Host Safety**: `CSR 0x7c0` hardened bits (`0x40008`) verified on all 120 tiles at boot; KMD TLB 201 strictly avoided (`static_assert`); bounded timeouts + Section D fail-stop on every wait loop; `0` SFPU LReg pipeline interlock hazards (`tools/sfpu.py`).
