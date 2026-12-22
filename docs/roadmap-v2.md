# `tt-auturbo v2.0` Master Roadmap: Full End-to-End, Model-Agnostic Offline Compiler

This document records the physics-grounded engineering roadmap to evolve `tt-auturbo` from `v0.1.0` (single-stage L1-resident submodules) into a full end-to-end, model-agnostic offline compiler for single-chip, `batch=1`, minimum-latency autonomous driving and robotics VLA workloads on Tenstorrent Blackhole p150b.

---

## 1. Blackhole p150b Hardware Speed-of-Light (SoL)

| Resource | Specification (`12×10 = 120` usable tiles @ `1.35 GHz`) |
|---|---|
| **FPU Peak** | `LoFi`: **663.55 TFLOPS** · `HiFi2`: **331.78 TFLOPS** · `HiFi3`: **221.18 TFLOPS** · `HiFi4`: **165.89 TFLOPS** |
| **Native Tile Formats** | `BF16` (`2.00 B/p`) · `BFP8` (`1.0625 B/p`) · `BFP4` (`0.5625 B/p`) · `BFP2` (`DataFormat=15`, `0.3125 B/p`) |
| **On-Chip L1 SRAM** | `1,536 KiB/tile` = **180 MiB** aggregate (`~149 MiB` usable data arena) |
| **GDDR6 Bandwidth** | 8 channels (`31.88 GiB`), **512 GB/s** peak / **440 GB/s** sustained (`326 B/cycle`) |
| **Dual-NoC Torus** | `NoC0` + `NoC1` (`64 B/cycle` each), **3.456 TB/s** bidirectional bisection (`40×` wider than a single-tile `86.4 GB/s` root hub) |
| **Sparsity Physics** | Blackhole FPU has no 2:4 fine-grained sparse tensor core; **`16×16` face block-sparsity and channel/token pruning** yield true `1/(1-s)` reduction in both DRAM bytes and FPU MACs |

---

## 2. End-to-End Roofline & Target Latency Budgets

All targets are steady-state device latencies on one Blackhole p150b (`batch=1`, `120` tiles).

| Full E2E Model | Active Params / FLOPs | Published p150 Baseline | Pure Algorithm-Preserving SoL (`BFP8-HiFi2` / `BFP4-LoFi`) | **Phase A Target** (Exact Algo, Mixed BFP8/4 LoFi) | **Phase B Target** (Co-Design: Temporal Cache + Pruning + `BFP2/4` + Sparsity) |
|---|---:|---:|---:|---:|---:|
| **BEVFormer-Small** (`6×1280×736`) | `59.5M` / `1.97 TF` | `49.3 ms` (`fast`) | `5.94` / `2.97 ms` | **`7.5–10.5 ms`** (`4.7–6.6×`) | **`3.8–5.0 ms`** (**`9.9–13.0×`**) |
| **METEOR 2** (`8×1152×648`) | `19.4M` / `~1.50 TF` | `26.7 ms` (`MK`) / `74.8 ms` (`ttnn`) | `4.52` / `2.26 ms` | **`5.0–7.5 ms`** (`3.6–5.3×` MK) | **`2.4–3.5 ms`** (**`7.6–11.1×`** MK) |
| **Pi-0.5** (`3.617B`, `2cam L224 H50 N10`) | `2.60B` / `3.32 TF` | `55.2 ms` (`gen_op`) / `48.4 ms` (`tt-lab`) | `14.28` / `6.29 ms` | **`12.0–16.0 ms`** (`3.5–4.6×` MK) | **`5.0–7.0 ms`** (**`7.9–11.0×`** MK) |
| **Pi-0.5 LIBERO** (`2cam H10 N3`) | `2.60B` / `2.48 TF` | `49.3 ms` (`gen_op`) / `27.2 ms` (`tt-lab fast`) | `9.03` / `4.26 ms` | **`7.5–10.5 ms`** (`2.6–3.6×` `tt-lab`) | **`2.7–4.0 ms`** (**`6.8–10.1×`** `tt-lab`) |
| **GR00T-N1.7-3B** (`2cam×2f, 4-step H40`) | `3.14B` / `~3.10 TF` | `52.4 ms` | `12.23` / `5.81 ms` | **`11.5–15.5 ms`** (`3.4–4.6×`) | **`4.8–6.5 ms`** (**`8.1–10.9×`**) |
| **YOLOX-S** (`640×640`) | `9.0M` / `0.027 TF` | *(est `~3.5 ms` `ttnn`)* | `0.081` / `0.040 ms` | **`0.30–0.50 ms`** (`7–12×` `ttnn`) | **`0.15–0.25 ms`** (`4,000+ Hz`) |

**Key Roofline Conclusion**:
- **Phase A (Bit/Algorithm-Preserving Compiler)**: Eliminating DRAM activation round-trips, pinning `90–120 MiB` of hot weights across all 120 tiles, replacing Tile-0 gather hubs with decentralized 2D collectives, and lowering all non-GEMM ops onto hardware FPU/SFPU/PACR delivers **`3.5×–6.6×` over `ttnn.generic_op` megakernels** and **`2.0×–3.6×` over hand-written bare-metal `tt-lab-pi05`**.
- **Phase B (Algorithm-Hardware Co-Design Compiler)**: Reaching **`7×–13×`** across billion-parameter VLAs and 8-camera BEV networks requires compiler-automated FLOP and byte reduction passes: cross-frame temporal delta caching, visual token / BEV-cell pruning, native `BFP2`/`INT2-VQ` + `H_16` rotation to cross the `135 MiB` L1-pinning cliff, `16×16` physical block sparsity + SVD, and diffusion/flow-matching step caching.

---

## 3. Four Architectural Pillars

### Pillar 1 — `AT-Graph v2` Multi-Stage IR, Streaming `ParamStore`, and 28-Primitive Basis
- **Zero-Copy Streaming `ParamStore` (`ir/param_store.py`)**: `meta`-device tracing, `mmap` safetensors / ONNX external data (`>2 GiB`), symbolic FP64→FP32 folding transforms materialized one layer at a time during `.ttimg` emission (`< 1 GB` host RSS for 14.5 GB checkpoints).
- **Structured Control & State (`ir/regions.py`)**: Multi-I/O `IOSpec`, persistent `StateSlot` (`INTER_STAGE` KV cache / `INTER_FRAME` temporal BEV ring), `StageRegion` (automatic per-stage transient L1 reset), `StaticLoopOp` (`RECURRENT` ODE steps & `MAP_AXIS` multi-camera shared backbones), LICM cross-attention KV hoisting (`frontend/loop_opt.py`), and step-index partial evaluation (`time_mlp` + `adaRMS` table folding).
- **Automatic Host/Device Partitioner (`frontend/partition_host_device.py`)**: `HOST_PRE → DEVICE Stages → HOST_POST` with zero mid-inference PCIe round-trips, offloading `>64 MiB` vocab embeddings, tokenizers, and NMS to zero-alloc C++20 host hooks.
- **28 Orthogonal Primitives**: Covers `Conv2d` (dilation/groups), `DepthwiseConv2d`, `Pool2d`, `Resize`, `GridSample`, `Gather`, `ScatterReduce`, `DCNv2`, `MSDeformAttn`, `AdaRMSNorm`, `QK-Norm`, `M-RoPE`, Cross-Attention (`seq_q != seq_kv`), and arbitrary SFPU DAGs.

### Pillar 2 — Zero-Tile-0 Distributed Execution & 3-Tier Memory Hierarchy
- **Hardware NoC0/NoC1 Separation**: `NCRISC` owns **NoC 0** for all GDDR6 reads (using per-tile nearest physical endpoints `ep*(ch, phys_y)`); `BRISC` owns **NoC 1** for GDDR6 writes and counter-clockwise collectives.
- **Topology-Preserving Hungarian DRAM Mapper (`optimizer/dram_mapper.py`)**: Assigns balanced DRAM channels (`15` tiles/ch) preserving row-major `(r, c)` multicast topology while cutting average NoC0 DRAM hops from `~11.8` to `~4.5`.
- **Distributed Layout IR & 5 Zero-Root Collectives**: `SHARD_H`, `SHARD_W`, `SHARD_2D`, `SHARD_HEAD`, `REPLICATED_ROW/COL`, `DRAM_TILED`, `PERSISTENT_L1_KV`; sub-grid `at_grp_sync` (`0.40 us`), Dual-NoC Ring All-Gather (`172.8 GB/s`), Dual-NoC Reduce-Scatter, Dual-Root Split-NoC Broadcast, and 1-hop Dual-NoC Spatial Halo Exchange (`0.57 us`, zero barriers).
- **General 2D-SUMMA + Spatial Halo Strip Fusion + 4-Zone L1 Arena**: Native `BF16`/`BFP8` L1 activations, automatic vertical strip L1 fusion (`Conv1→Act→Conv2+Skip`), 4-Zone L1 framing (`Transient | Persistent Handoff/KV | Knapsack L1-Pinned Weights | 2-Layer DRAM Prefetch Ring`), and seamless Tier-3 GDDR6 activation spill/prefetch.

### Pillar 3 — LLK/`TTI_REPLAY` Synthesis, Sub-4-Bit/Sparsity Co-Design & Superoptimizer
- **Hardware Microkernel Synthesis**: Direct `TTI_REPLAY` (32-entry buffer) + `MOP` macro loops, `BLOCK4`/`BLOCK8` `SrcB` reuse, `UNPACK0` Haloize hardware transpose, double-buffered DST halves, hardware `PACR` format conversion & `Pack-Accumulate`, 100% HW SFPU Norm/RoPE/All-in-DST Attention, and double-buffered 48 KiB runtime code overlays with `RISCV_IC_INVALIDATE`.
- **Sub-4-Bit & Physical Sparsity**: Native `BFP2` (`DataFormat=15`) + `INT2-VQ/NF4-LUT` (`SFPLUTFP32`) + Block-16 Walsh-Hadamard (`H_16`) + GPTQ, physical `16×16` face block-sparsity (skipping both DRAM and FPU cycles), low-rank SVD, cross-frame Temporal Delta patch caching, and Diffusion/ODE step/Taylor caching.
- **4-Tier Whole-Graph Superoptimizer**: Outer MCTS/evolutionary graph search → Global CP-SAT/MILP joint L1-knapsack + placement + precision solver (`at-verify-rs` gated) → `ttsim-race` bit-exact simulation → Blackhole p150b HIL `ab` profiler recalibrating the analytical cost model.

### Pillar 4 — Compositional Formal Verification (`Verus + Kani < 15 ms`) & Scalable Gates 0–3
- **Unified Zero-Drift Kernel**: Single verified Rust core (`at-verify-rs`) with `O(R log R)` sweep-line L1 disjointness, separation-logic `StageContract` framing (`CAP_NONE/RO/WO/APPEND_SLICE/PING_PONG`), and `O(1)` inductive `StaticLoop` soundness proofs.
- **Distributed Collective & Dual-NoC Proofs**: 128-bit `TileMask([u64; 2])` partial barriers, `O(|E|)` topological-rank deadlock-freedom certificate across NoC0/NoC1/credit channels, separate NoC0/NoC1 Design (A) guards, SYS-1419 bulk tail-chunk safety, `OverlayOpV2`, `TriscStepV2` (`DST` double-buf, `TTI_REPLAY <= 32`, `65,536`-datum BFP, `64`-row `SETADCXX`), and `SUMMA 3D / Halo 2D / BFP2 / Sparse` exact partition proofs (target: **Verus `~105 verified, 0 errors`**, **Kani `26/26`**).
- **Scalable Validation for 3.6B Models**: `check_reads.py --dual-noc` + per-overlay Gate 0, OpenMP+AVX2/512 bit-exact host proxy (`60–150×` faster, `--stage-cache`), and automated 3-tier `ttsim-race` micro-slice + reduced-layer extractor running exact production ELFs in `< 60 s`.

---

## 4. Phased Delivery Milestones

| Milestone | Scope | Quantitative Exit Gate (Blackhole p150b, `bit_diffs = 0`) |
|---|---|---|
| **M1 (`v0.2`)** | `AT-Graph v2` (`ParamStore`, `StageRegion`, `StaticLoop`, Host/Device Partitioner), **NoC0-Read / NoC1-Write separation**, nearest-endpoint `dram_noc0`, **Hungarian DRAM mapper**, `uint32_t M`, Verus+Kani Stage Framing + `O(1)` Loop + Dual-NoC/SYS-1419 tail proofs | `< 1 GB` RSS streaming param store; avg DRAM hops `< 5.0`; `Pi-0.5` & `GR00T` faster on real p150b with `0` bit diffs; Verus `>= 65` / Kani `17/17`; full `pytest` green |
| **M2 (`v0.3`)** | Distributed Layout IR, Dual-NoC Ring/Reduce-Scatter/Subgrid Sync, 2D-SUMMA, Native BF16/BFP8 activations, Spatial Halo + vertical L1 strip fusion, `TTI_REPLAY` + Haloize + HW SFPU Norm/RoPE/Attn | Full `YOLOX-S (640×640)` E2E `< 0.5 ms`; `BEVFormer` 6L `< 0.5 ms`; full `Pi-0.5` 3.6B E2E first silicon boot (`< 30 ms`) |
| **M3 (`v0.4`)** | Complete 28-primitive suite (`GridSample/Gather/DCNv2/Pool/Resize`), 4-Zone L1 + Tier-3 DRAM activation streaming, 48 KiB double-buffered overlays, OpenMP/SIMD proxy + hierarchical `ttsim-race` | All 5 models full E2E on p150b (`0` bit diffs) beating `generic_op`/traced by `2.5–6×` (`Pi-0.5 <= 16 ms`, `GR00T <= 15 ms`, `METEOR-2 <= 7.5 ms`, `BEVFormer <= 10 ms`) |
| **M4 (`v1.0`)** | `H_16` + `BFP2`/`INT2-VQ` + physical `16×16` block sparsity + SVD + Temporal Delta cache + Diffusion step/Taylor cache + 4-Tier CP-SAT/HIL Superoptimizer + Verus `~105` / Kani `26/26` | `7×–13×` over hand-written megakernels (`Pi-0.5` `5–7 ms` / LIBERO `2.7–4 ms`, `GR00T` `4.8–6.5 ms`, `METEOR-2` `2.4–3.5 ms`, `BEVFormer` `3.8–5.0 ms`) |
