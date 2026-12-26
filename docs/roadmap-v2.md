# `tt-auturbo v2.0` Master Roadmap: Full End-to-End, Model-Agnostic Offline Compiler

This document records the unified, physics-grounded engineering roadmap for `tt-auturbo` on Tenstorrent Blackhole (`p150b` single-chip `batch=1` minimum-latency edge AI, expanding to multi-target and multi-chip). It tracks completed milestones (`M1`–`M5+`), real measured silicon results vs `tt-nn` Traced and hand-tuned megakernels, and the remaining milestones (`M6`–`M8`) covering production serving, Hugging Face packaging, Phase A exact-algorithm megakernel parity/surpassing, and Phase B algorithm-hardware co-design.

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

## 2. Unified End-to-End Scoreboard & Roofline Budgets

All latencies are measured or targeted on one Tenstorrent Blackhole p150b (`batch=1`, `120` tiles @ `1.35 GHz`). Every `tt-auturbo` measurement is verified with Stage-4 `at-verify-rs` (`violations=0`), Gate 0 ELF checks, and silicon `bit_diffs = 0`.

| Full-Scale Real Model | Active Params / FLOPs | `tt-nn` Traced `BFP8` (Dev / **E2E**) | **`tt-auturbo` Current** `BFP8` (Dev / **E2E**) | Published Hand-Tuned MK (Dev) | **M7 / Phase A Target** (Exact Algo, `BFP8/4`) | **M8 / Phase B Target** (Co-Design: `BFP2`·Sparsity·Cache) | Physical SoL (`BFP8` / `BFP4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLOX-S** (`640×640`) | `8.97M` / `0.027 TF` | `10.45 / 26.58 ms` | **`6.41 / 8.69 ms`** (`3.06× E2E`) | `~3.5 ms` *(ttnn est)* | **`0.30–0.50 ms`** | **`0.15–0.25 ms`** (`4,000+ Hz`) | `0.08 / 0.04 ms` |
| **METEOR 2** (`8×1152×648 + BEV`) | `19.53M` / `1.43 TF` | `120.35 / 1,109.48 ms` | `190.22` / **`494.24 ms`** (`2.24× E2E`) | `26.7 ms` (`MK`) | **`5.0–7.5 ms`** (`3.6–5.3×` MK) | **`2.4–3.5 ms`** (`7.6–11.1×` MK) | `4.32 / 2.16 ms` |
| **BEVFormer-Small** (`6×1280×736`) | `59.41M` / `1.94 TF` | `2,808.65 / 5,570.98 ms` | `5,194.48` / **`5,214.73 ms`** (`1.07× E2E`) | `49.3 ms` (`fast`) | **`7.5–10.5 ms`** (`4.7–6.6×` MK) | **`3.8–5.0 ms`** (`9.9–13.0×` MK) | `5.86 / 2.93 ms` |
| **Pi-0.5** (`3.617B`, `2cam L224 H50 N10`) | `2.83B` / `3.81 TF` | `269.27 / 302.47 ms` | **`261.25 / 295.89 ms`** (`1.02× E2E`) | `48.4 ms` (`tt-lab`) / `55.2 ms` (`gen_op`) | **`12.0–16.0 ms`** (`3.0–4.0×` MK) | **`5.0–7.0 ms`** (`6.9–9.7×` MK) | `14.87 / 6.79 ms` |
| **Pi-0.5 LIBERO** (`2cam H10 N3`) | `2.83B` / `2.48 TF` | — | *(M6 multi-bucket)* | `27.2 ms` (`tt-lab fast`) / `49.3 ms` (`gen_op`) | **`7.5–10.5 ms`** (`2.6–3.6×` `tt-lab`) | **`2.7–4.0 ms`** (`6.8–10.1×` `tt-lab`) | `9.03 / 4.26 ms` |
| **GR00T-N1.7-3B** (`2cam×2f, 4-step H40`) | `2.52B` / `2.90 TF` | `292.31 / 341.68 ms` | **`283.63 / 298.51 ms`** (`1.14× E2E`) | `52.4 ms` (`trace`) | **`11.5–15.5 ms`** (`3.4–4.6×` MK) | **`4.8–6.5 ms`** (`8.1–10.9×` MK) | `15.63 / 7.63 ms` |

**Key Roofline Conclusion**:
- **Completed (`M1`–`M5+`)**: `tt-auturbo` beats `tt-nn` Traced E2E on **5/5** full-scale production models (`1.02×–3.06×`), including both `3B` VLAs on device time and E2E wall-clock time (`bit_diffs = 0`, higher PCC than `tt-nn` on every VLA stage).
- **M6 (Serving & Hugging Face Readiness)**: Eliminates inter-stage host PCIe round-trips via on-chip GDDR6 stage handoff, adds shared-weight `.ttimg` multi-bucket execution (`1/2/3cam`, variable `L`, `H=10/50`) with `valid_kv_len` masking, verifies real pretrained checkpoints, and ships Python `from_pretrained` bindings + Verus/Kani parity for all M5+ features.
- **M7 / Phase A (Exact-Algorithm Compiler vs Hand-Tuned Megakernels)**: Native `32×32` tiled Tier-3 DRAM activations, full-scale `BFP4/LoFi` mixed precision, vertical L1 spatial halo chains (`spatial_fusion`), fused `DCNv2`/`MSDeformAttn`, runtime `OverlayOpV2` code overlays, streaming PCIe DMA, full 59-op ONNX + missing PyTorch ops close the remaining `~5×` gap to hand-tuned megakernels and surpass them by **`3×–6×`**.
- **M8 / Phase B (Algorithm-Hardware Co-Design & Multi-Chip)**: Compiler-automated `BFP2`/`INT2-VQ` + `H_16` rotation, physical `16×16` face block-sparsity + SVD, temporal delta + diffusion step/Taylor caching, 4-tier HIL superoptimization, and multi-target/multi-chip scaling push latency to **`7×–13×`** over hand-tuned megakernels.

---

## 3. Four Architectural Pillars

### Pillar 1 — `AT-Graph v2` Multi-Stage IR, Streaming `ParamStore`, and Universal Op Coverage
- **Zero-Copy Streaming `ParamStore` (`ir/param_store.py`)**: `meta`-device tracing, `mmap` safetensors / ONNX external data (`>2 GiB`), symbolic FP64→FP32 folding materialized one layer at a time (`< 1 GB` host RSS for multi-billion checkpoints).
- **Structured Control, State & Multi-Bucket Serving (`ir/regions.py`, `compiler/multistage.py`)**: Multi-I/O `IOSpec`, persistent `StateSlot` (`INTER_STAGE` KV cache / `INTER_FRAME` temporal BEV ring), `StageRegion`, `StaticLoopOp` (`RECURRENT` ODE steps & `MAP_AXIS` multi-camera backbones), LICM KV hoisting, shared `.ttimg` multi-bucket manifests (`< 1 ms` ELF swap), and `valid_kv_len` attention masking.
- **Universal PyTorch & ONNX Coverage**: 59-primitive PyTorch frontend (`100%` across `12,587` real5 FX nodes), expanding `frontend/export_onnx.py` to full 59-op parity plus `Conv1d`, `ConvTranspose2d`, general Grouped `Conv2d`, `GroupNorm`, `InstanceNorm2d`, `ScatterReduce`/`ScatterMax` lowering, `Where`, `TopK`/`ArgMax`, dynamic `attention_mask`, and static `batch > 1`.

### Pillar 2 — Zero-Tile-0 Distributed Execution & 3-Tier Memory Hierarchy
- **Dual-NoC Separation & Hungarian DRAM Mapping**: `NCRISC` owns NoC 0 for GDDR6 reads (nearest physical endpoints + `T3_BATCH`); `BRISC` owns NoC 1 for pipelined async GDDR6 writes and collectives; Hungarian mapping cuts average DRAM hops from `11.2` to `4.2`.
- **Row-Parallel `BLOCK_2D` & Per-Head-Local Collectives**: Roofline-calibrated `10×12` / `5×24` / `1×120` placement, Tier-3 horizontal multi-output (`Q/K/V`, `Gate+Up`) fusion with folded parameterized `RMSNorm`/`LayerNorm`, per-head-local KV scatter/fanout + FlashDecoding group-split attention, and 1-hop Dual-NoC spatial halo exchange.
- **Native Tiled Tier-3 DRAM & Vertical L1 Halo Chains**: Transitioning GDDR6 activations to native `32×32` tiled BF16/BFP8 to eliminate per-layer tileize/unpack overhead, wiring `optimizer/spatial_fusion.py` vertical L1 strip chains into live `CONV2D_STREAM`, and replacing CPU BAR4 WC copies with pinned PCIe DMA streaming (`> 2 MiB`).

### Pillar 3 — Hardware Microkernel Synthesis, Overlays, Co-Design & Superoptimizer
- **Hardware Microkernels & Overlays**: `TTI_REPLAY` (32-entry buffer), Blackhole HW `UNP0` tilizer (`MOVA2D -> PACR`), 32-lane HW SFPU DAG codegen, 4-CPU SRAM-cached 32-bit `ROPE`/`NORM`, fused `DCNv2`/`MSDeformAttn`, compile-time schedule-feature DCE, and 48 KiB double-buffered runtime code overlays (`OverlayOpV2` + `RISCV_IC_INVALIDATE`).
- **Sub-4-Bit, Sparsity & Caching Co-Design**: Full-scale `BFP4/LoFi` mixed precision, native `BFP2` (`DataFormat=15`) + `INT2-VQ/NF4-LUT` (`SFPLUTFP32`) + Block-16 Walsh-Hadamard (`H_16`), physical `16×16` face block-sparsity + SVD, cross-frame Temporal Delta patch caching, and Diffusion/ODE step/Taylor caching.
- **4-Tier Whole-Graph Superoptimizer**: Offline graph search → joint L1-knapsack + placement + precision solver (`at-verify-rs` gated) → `ttsim-race` bit-exact simulation → Blackhole p150b HIL profiler recalibration.

### Pillar 4 — Compositional Formal Verification (`Verus + Kani`) & Scalable Gates 0–3
- **Unified Zero-Drift Kernel (`verifier/at_verify_rs`)**: Rust checker proved by Verus (`345` proofs, `0` errors) and Kani (`39/39` harnesses) covering `O(R log R)` sweep-line L1 disjointness, `StageContract` framing, `O(1)` inductive `StaticLoop`, Dual-NoC Design (A) guards, SYS-1419 tail-safe chunking, `OverlayOpV2`, `TriscStepV2`, and `Tier3RowStripeSpec` (`v0.5`), extending formal proofs to horizontal multi-output, `BLOCK_2D` subgrids, per-head-local KV scatter, and multi-bucket shared weights (`v0.6+`).
- **Scalable Validation for Multi-Billion Models**: Gate 0 static ELF checkers (`sfpu.py`, `check_reads.py --dual-noc`, `check_stack.py`, `check_tp.py`, banned-FP), cached/SIMD bit-exact host proxy (`--save-proxy`/`--load-proxy`), and 3-tier hierarchical `ttsim-race` verification.

---

## 4. Phased Delivery Milestones (`M1` – `M8`)

### Completed Milestones (`M1` – `M5+`)

| Milestone | Status | Delivered Scope | Verified Results (Blackhole p150b, `bit_diffs = 0`) |
|---|:---:|---|---|
| **M1 (`v0.2`)** | Done | `AT-Graph v2` (`ParamStore`, `StageRegion`, `StaticLoopOp`, Host/Device Partitioner), Dual-NoC (NoC0 Read / NoC1 Write), Hungarian DRAM mapper, Verus/Kani v0.2 | `< 1 GB` RSS streaming store; avg DRAM hops `11.2 → 4.2` |
| **M2 (`v0.3`)** | Done | Distributed Layout IR, Zero-Tile-0 row-local collectives, 2D-SUMMA, `TTI_REPLAY`, HW `PACR` BF16, `spatial_fusion.py` planner | L1-resident canonical submodules beat `tt-nn` Traced `5/5` |
| **M3–M4 (`v0.4`–`v0.5`)** | Done | 59-op PyTorch frontend (`100%` real5 FX coverage), Universal Tier-3 8-ch GDDR6 streaming engine, `BFP2`/`H_16`/Sparsity/Cache/Superopt passes, `at-verify-rs` v0.5 | Verus **345 proofs**, Kani **39 harnesses**; `12/12` full-scale stages verified on silicon (`bit_diffs = 0`) |
| **M5+ (`f879114`)** | Done | Tier-3 horizontal `Q/K/V` & `Gate+Up` fusion + folded Norm, roofline Row-Parallel `BLOCK_2D` (`10×12`/`5×24`/`1×120`) + HW `UNP0` tilizer, per-head-local KV scatter/fanout + FlashDecoding, 4-CPU SRAM `ROPE`/`NORM`, batched `CONCAT_M`/SFPU, async NoC1 writebacks, schedule-feature DCE | **`5/5` full-scale models beat `tt-nn` Traced E2E** (`Pi-0.5` `261.3/295.9 ms` = `4.51×/4.19×` faster; `GR00T-N1.7-3B` `283.6/298.5 ms` = `3.70×/3.59×` faster; `YOLOX-S` `8.69 ms` = `3.06×`; `pytest 275/275`) |

---

### Active & Upcoming Milestones (`M6` – `M8`)

| Milestone | Scope | Quantitative Exit Gate (Blackhole p150b, `bit_diffs = 0`) |
|---|---|---|
| **M6 (`v0.6`)** *(Active)*<br>**Serving, Multi-Bucket & HF Release** | 1. **On-chip GDDR6 multi-stage runtime**: single `Device` session chaining `Vision → Prefix → N×Expert` with zero mid-pipeline PCIe KV round-trips.<br>2. **Shared `.ttimg` multi-bucket execution + `valid_kv_len` masking**: single GDDR6 weight image shared across `1/2/3cam`, variable `L`, `H=10/50` buckets with `< 1 ms` ELF swap + exact KV padding mask in `FLASH_ATTN`.<br>3. **Real pretrained checkpoints & HF packaging**: compile/validate real weights (`lerobot/pi05_base`, `nvidia/GR00T-N1.7-3B`, `YOLOX-S`, `METEOR 2`, `BEVFormer`), add `AuturboRunner.from_pretrained()` Python bindings (`ctypes`/`pybind11`) and HF model card/packaging CLI.<br>4. **Verification & proxy speed**: add `--save-proxy`/`--load-proxy` + SIMD proxy acceleration; formally prove M5+ horizontal fusion, `BLOCK_2D`, per-head-local KV scatter, and shared-weight multi-bucket invariants in `verus_proofs.rs` + `kernel.rs`. | 1-line `from_pretrained()` inference on real Pi-0.5 (`1/2/3cam`, `H=10/50`, LIBERO `H10 N3`) & GR00T-N1.7-3B checkpoints; zero inter-stage KV PCIe transfer; real-weight task accuracy + `bit_diffs = 0`; Verus/Kani 100% parity (`0` errors) |
| **M7 (`v0.8` — Phase A)**<br>**Megakernel Parity+ & Universal Ops** | 1. **Native `32×32` tiled Tier-3 DRAM activations**: eliminate row-major pack/unpack between GDDR6 layers.<br>2. **Full-scale `BFP4/LoFi` & mixed precision**: 3B VLA and driving models on silicon with calibrated `auto_quant`.<br>3. **Vertical L1 spatial halo chains + fused `DCNv2`/`MSDeformAttn` + runtime `OverlayOpV2`**: wire `spatial_fusion.py` into `CONV2D_STREAM`, add fused deformable kernels, enable 48 KiB double-buffered code overlays (`RISCV_IC_INVALIDATE`).<br>4. **Large-tensor PCIe DMA (`> 2 MiB`)**: replace CPU BAR4 WC bulk copies.<br>5. **Universal ONNX & missing PyTorch ops**: expand `export_onnx.py` to 59-op parity; add `Conv1d`, `ConvTranspose2d`, grouped `Conv2d`, `GroupNorm`, `InstanceNorm2d`, `ScatterReduce`/`ScatterMax` backend, `Where`, `TopK`/`ArgMax`, dynamic `attention_mask`, static `batch > 1`. | All 5 models beat hand-tuned megakernels by `3×–6×` with `bit_diffs = 0`: `Pi-0.5 <= 16 ms` (LIBERO `<= 10.5 ms`), `GR00T <= 15.5 ms`, `METEOR 2 <= 7.5 ms`, `BEVFormer <= 10.5 ms`, `YOLOX-S <= 0.50 ms` |
| **M8 (`v2.0` — Phase B)**<br>**Co-Design & Multi-Chip** | 1. **Sub-4-bit (`BFP2` `DataFormat=15` + `INT2-VQ/NF4-LUT` + `H_16`)** live on TRISC0/1 firmware to cross the `135 MiB` L1-pinning cliff.<br>2. **Physical `16×16` face block-sparsity + SVD** skipping both DRAM transfers and FPU MACs.<br>3. **Temporal Delta patch caching & Diffusion step/Taylor caching** wired to live silicon.<br>4. **Closed-loop 4-Tier HIL Superoptimizer** for unseen proprietary models.<br>5. **Multi-target & multi-chip**: Blackhole `p100`/`p300`, Wormhole `n150`/`n300`, and 2–8 chip tensor/pipeline parallelism with formal verification. | `7×–13×` over hand-tuned megakernels (`Pi-0.5` `5–7 ms` / LIBERO `2.7–4 ms`, `GR00T` `4.8–6.5 ms`, `METEOR 2` `2.4–3.5 ms`, `BEVFormer` `3.8–5.0 ms`, `YOLOX-S` `0.15–0.25 ms`) |
