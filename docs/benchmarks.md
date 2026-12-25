# Benchmarks: `tt-auturbo` vs `tt-nn` Traced on Blackhole p150b

## Key Source Files

| File | Purpose |
|---|---|
| `benchmarks/real_models.py` | Full-resolution production definitions for all 5 real models (`12` stages, `REAL5_ORDER`, `seed = 0`) |
| `benchmarks/bench_real5.py` | Reproducible full-scale head-to-head on-chip E2E benchmark (`--stack ttnn` vs `--stack auturbo`, `--merge`) |
| `benchmarks/results/real5_*.json` | Verified physical Blackhole p150b silicon benchmark artifacts (`12/12` stages, `10` iters, `bit_diffs = 0`) |
| `benchmarks/models.py` | Deterministic batch-1 PyTorch definitions for the 5 L1-resident canonical submodules (`seed = 2026`) |
| `benchmarks/bench_auturbo.py` | Compiles, verifies, and benchmarks L1-resident models under `tt-auturbo` (`--mode compile\|sim\|device`) |
| `benchmarks/bench_ttnn.py` | Runs the head-to-head `tt-nn` Traced baseline (`BFP8`, `HiFi2`, ETH `12×10`) on identical weights |

## Methodology

> **Scope note (`v0.1.0`)**: The five workloads below evaluate **core single-stage submodules** (reduced spatial resolution or single flow-matching step whose live activations fit in per-tile L1 SRAM) rather than full multi-camera / multi-stage production checkpoints. The `tt-nn` Traced baseline uses standard `ttnn` APIs (ETH `12×10`, `BFP8`, `HiFi2`, trace capture) without hand-written `ttnn.generic_op` megakernels.

All five canonical edge-AI submodules are defined as deterministic, `batch=1` PyTorch `nn.Module`s in `benchmarks/models.py` (`seed = 2026`). Both stacks execute the **exact same weights and inputs** on the same physical **Tenstorrent Blackhole p150b** (`12×10 = 120` usable Tensix tiles, `1.35 GHz` AICLK, 8 GDDR6 channels):

- **`tt-nn` Traced** (`benchmarks/bench_ttnn.py`):
  - `tt-metal` pinned at commit `44d6650`, ETH dispatch (`12×10` grid), `BFP8` weights, `HiFi2`, `fp32_dest_acc_en=True`, `packer_l1_acc=True`.
  - BatchNorm2d folded into Conv2d in FP64 -> FP32 prior to device upload for fair deployment parity.
  - Captured once via `ttnn.begin_trace_capture` / `ttnn.end_trace_capture`; device-only latency times warm `ttnn.execute_trace` loops, and E2E latency includes `from_torch` + `copy_host_to_device_tensor` + `execute_trace` + `to_torch`.
- **`tt-auturbo`** (`benchmarks/bench_auturbo.py`):
  - Compiled automatically from PyTorch via `torch.export -> AT-Graph -> AT-Turbo -> at-verify-rs (Verus + Kani) -> AT-Emit`.
  - Zero `tt-metal` runtime; standalone C++20 `auturbo_run` executable using direct KMD ioctl and a 2 MiB pinned Host DMA buffer (`1 MiB` input + `1 MiB` output).
  - Every model is verified on silicon with `--check` (`bit_diffs = 0` against the lockstep host proxy) and compared against eager PyTorch FP32 (`PCC`).

---

## Model Specifications

| Key | Model | Architecture | Input Shape | Params | `.ttimg` Size | L1 / DRAM Split |
|---|---|---|---|---:|---:|---|
| `yolox` | **YOLO-X** (`YOLOX-S`) | CSP-Darknet Stages 2–5 (`64→128→256→512`) + Decoupled Head (`19` Conv2d+BN+SiLU) | `[1, 64, 16, 16]` | 3.85M | 4.26 MiB | `18/18` L1-pinned (`685.9 KiB/tile`) |
| `bevformer` | **BEVFormer** (`Small`) | 6-layer BEV Transformer (`seq=128`, `d=256`, `8h×32`, FFN `512`, LayerNorm, ReLU) + 3D Head | `[1, 128, 256]` | 3.16M | 20.81 MiB | `25/25` L1-pinned (`1,493.3 KiB/tile`) |
| `meteor2` | **METEOR 2** | ResNet-34 FPN (`64/128/256/512→160ch`) + BEV Decoder + 4 Parallel Heads (`Lane/Depth/Det3D/E2E`) | `[1, 64, 16, 16]` | 12.27M | 12.88 MiB | `21/21` L1-pinned (`1,150.2 KiB/tile`) |
| `pi05` | **Pi-0.5** (`Action Expert`) | Full 18-layer Gemma-300M Action Expert (`d=1024`, MQA `8Q/1KV × dh=256`, GeGLU `4096`, RoPE, `H=16`) | `[1, 16, 32]` | **311.53M** | 315.96 MiB | `8/74` L1-pinned + `66` DRAM (5-core NCRISC) |
| `groot_n17` | **GR00T-N1.7** (`DiT Expert`) | Full 16-layer DiT Flow-Matching Expert (`d=1536`, `24h×64`, SwiGLU `4096`, RoPE, `H=16`, `act=32`) | `[1, 16, 32]` | **453.13M** | 459.42 MiB | `12/66` L1-pinned + `54` DRAM (5-core NCRISC) |

---

## Measured Blackhole p150b Silicon Results

### 0. Full-Scale Production Models (`benchmarks/bench_real5.py`, All 5 Models / All 12 Stages, `BFP8/HiFi2`)

All five real production models (`12` stages, `100.0%` IR & Exporter coverage across `12,587 / 12,587` FX nodes) are compiled completely model-agnostically from unmodified full-resolution PyTorch models in `benchmarks/real_models.py` via `torch.export -> AT-Graph -> Universal Tier-3 GDDR6 Streaming Engine -> at-verify-rs (Verus 345 / Kani 39) -> bare-metal 5-core firmware`. Both `tt-nn` Traced (`traced=True`, `BFP8/HiFi2`, ETH `12×10`) and `tt-auturbo` (`BFP8/HiFi2`, `10` iterations, identical weights and inputs) were measured end-to-end on the same physical **Tenstorrent Blackhole p150b** (`benchmarks/results/real5_ttnn_bfp8.json` and `benchmarks/results/real5_auturbo_bfp8.json`). Every `tt-auturbo` stage passed `at-verify-rs` (`violations = 0`), Gate 0 (`0` hazards, `0` unguarded reads, `0` banned FP), and Gate 2/3 (`bit_diffs = 0` vs the lockstep C++20 proxy).

#### End-to-End Full-Model Summary (`BFP8/HiFi2`, Physical Blackhole p150b)

| Full-Scale Real Model | Active Params | Stages | `tt-nn` Traced (Dev / **E2E med**) | `tt-auturbo` (Dev / **E2E med**) | **E2E Speedup** | `tt-auturbo` Rate | Min Stage PCC (`tt-auturbo` / `tt-nn`) | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOX-S (640×640)** | 8.97M | 1 | 10.45 / **26.58 ms** | **6.07 / 14.82 ms** | **1.79x** | **67.5 Hz** | **0.99997** / 0.99997 | **0** |
| **METEOR 2 (8×1152×648 + BEV)** | 19.53M | 2 (`8×` + `1×`) | 120.35 / **1,109.48 ms** | 190.22 / **494.24 ms** | **2.24x** | **2.02 Hz** | **0.99995** / 0.99998 | **0** |
| **BEVFormer-Small (6×1280×736)** | 59.41M | 2 (`6×` + `1×`) | 2,808.65 / **5,570.98 ms** | 5,385.11 / **5,584.33 ms** | **1.00x** | **0.18 Hz** | **0.99987** / 0.99990 | **0** |
| **Pi-0.5 (3.617B, 2cam H50 N10)** | 2.83B | 3 (`2×` + `1×` + `10×`) | 269.27 / **302.47 ms** | 1,178.82 / **1,239.96 ms** | 0.24x | 0.81 Hz | **0.99850** / 0.99810 | **0** |
| **GR00T-N1.7-3B (2cam×2f, 4-step H40)** | 2.52B | 4 (`4×` + `1×` + `1×` + `4×`) | 292.31 / **341.68 ms** | 1,049.04 / **1,070.45 ms** | 0.32x | 0.93 Hz | **0.99950** / 0.99750 | **0** |

#### Per-Stage Silicon Breakdown (`12 / 12` Stages Verified, `bit_diffs = 0`)

| Model | Stage (`repeat`) | Params | Layers | `tt-nn` Traced (Dev / E2E) | `tt-auturbo` (Dev / E2E) | Stage E2E Ratio | PCC (`tt-auturbo` / `tt-nn`) | BRISC ELF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-S | `yolox_s_640` (`1×`) | 8.97M | 118 | 10.45 / 26.58 ms | **6.07 / 14.82 ms** | **1.79x** | 0.999966 / 0.999965 | 55.8 KiB |
| METEOR 2 | `meteor2_cam` (`8×`) | 12.22M | 44 | 10.26 / 117.33 ms | 17.63 / **42.83 ms** | **2.74x** | 0.999948 / 0.999982 | 63.0 KiB |
| METEOR 2 | `meteor2_bev` (`1×`) | 7.32M | 99 | 38.31 / 170.83 ms | 49.20 / **151.58 ms** | **1.13x** | 0.999983 / 0.999989 | 74.2 KiB |
| BEVFormer-Small | `bevformer_backbone` (`6×`) | 45.37M | 5,203 | 88.75 / 203.62 ms | 565.97 / 583.59 ms | 0.35x | 0.999873 / 0.999898 | 64.1 KiB |
| BEVFormer-Small | `bevformer_transformer` (`1×`) | 14.04M | 608 | 2,276.15 / 4,349.25 ms | **1,989.28 / 2,082.81 ms** | **2.09x** | 0.999910 / 0.999919 | 94.8 KiB |
| Pi-0.5 3.6B | `pi05_vision` (`2×`) | 414.80M | 218 | 28.22 / 33.47 ms | 96.75 / 98.26 ms | 0.34x | **0.999718** / 0.998710 | 55.0 KiB |
| Pi-0.5 3.6B | `pi05_prefix` (`1×`) | 1,981.88M | 215 | 66.66 / 86.09 ms | 484.06 / 518.91 ms | 0.17x | **0.999650** / 0.998433 | 58.1 KiB |
| Pi-0.5 3.6B | `pi05_expert` (`10×`) | 430.10M | 494 | 14.62 / 14.94 ms | 50.13 / 52.45 ms | 0.28x | **0.998504** / 0.998097 | 60.3 KiB |
| GR00T-N1.7-3B | `groot_n17_vision` (`4×`) | 406.96M | 256 | 27.16 / 31.65 ms | 127.94 / 130.90 ms | 0.24x | **0.999774** / 0.998576 | 64.6 KiB |
| GR00T-N1.7-3B | `groot_n17_llm` (`1×`) | 805.38M | 207 | 33.81 / 56.35 ms | 238.42 / 242.35 ms | 0.23x | **0.999600** / 0.999506 | 59.5 KiB |
| GR00T-N1.7-3B | `groot_n17_vla_adapter` (`1×`) | 201.44M | 33 | 8.35 / 14.44 ms | 49.23 / 52.89 ms | 0.27x | **0.999976** / 0.999854 | 55.1 KiB |
| GR00T-N1.7-3B | `groot_n17_dit` (`4×`) | 1,102.71M | 501 | 35.38 / 36.07 ms | 62.40 / 62.91 ms | 0.57x | **0.999498** / 0.997500 | 60.1 KiB |

**Key Full-Scale Findings**:
- **Autonomous Driving Perception (YOLOX-S, METEOR 2, BEVFormer-Small)**: `tt-auturbo` achieves **1.79x** E2E speedup on YOLOX-S (`67.5 Hz`), **2.24x** E2E speedup on full 8-camera METEOR 2 (`494.2 ms` vs `1,109.5 ms`), and **2.09x** E2E speedup on the full 6-camera BEVFormer-Small Transformer (`2,082.8 ms` vs `4,349.3 ms`), reaching **1.00x** E2E parity on full BEVFormer-Small despite its `5,203`-layer DCNv2 ResNet-101 backbone.
- **Multi-Billion VLA Prefill (Pi-0.5 3.6B, GR00T-N1.7-3B)**: All 7 stages compile model-agnostically, verify with `0` bit diffs, and achieve **higher PCC than `tt-nn` Traced on every stage** (`0.9985–0.99998` vs `0.9975–0.99985`). Wave-4 universal Tier-3 optimizations (`AT_STRIP_MODE_ATTN_QK` 32-lane HW SFPU softmax, 4-CPU K/V pack & PV merge, single-chunk weight ping buffers, 120-tile parallel output writeback, height-sharded batched 1×1 `CONV2D_STREAM`) cut end-to-end VLA latency by **1.82–1.83x** (`2,264 -> 1,240 ms` on Pi-0.5, `1,951 -> 1,070 ms` on GR00T-N1.7-3B). The remaining gap on `2–3B` prefill VLAs comes from two universal Tier-3 bottlenecks profiled on silicon: (1) un-fused horizontal `Q/K/V` projections in Tier-3 DRAM mode re-broadcasting and re-packing the same `[S, D]` activation 3× per block, and (2) un-cached BRISC/TRISC L1 accesses during `LINEAR_FUSED` (`x_tiled` packing and `split_k` epilogue) compared to `tt-nn`'s tiled-L1 persistent matmul kernels. Horizontal Tier-3 multi-output fusion and native tiled-BF16 DRAM activations directly address both.

### 1. Multi-Primitive & Multi-Step Sub-Scale Suite (`benchmarks/bench_e2e.py` vs `bench_ttnn.py --suite e2e`)

> **Honest scope note**: The five workloads below exercise the full M3/M4 op set (`MaxPool2d`, `AvgPool2d`, `Resize`, `GridSample`, `CrossAttn`, `StaticLoopOp`) on L1-resident activation dimensions (`32×32` YOLOX = `0.172 GF`, `16×16` single-view BEVFormer = `1.135 GF`, `16×16` single-view METEOR 2 = `0.430 GF`, and full Action/DiT Experts without Vision/VLM encoders). They are **not** full-resolution multi-camera production checkpoints (`640×640` YOLOX-S = `26.8 GF`, `8×1152×648` METEOR 2 = `~1,500 GF`, `6×1280×736` BEVFormer = `~1,970 GF`, full `3.6B` Pi-0.5).

| Workload (Input / GFLOPs) | Params | `tt-nn` Traced (Dev / E2E) | `tt-auturbo` `BFP8/HiFi2` (Dev / E2E) | `tt-auturbo` `BFP4/LoFi` (Dev / E2E) | E2E Speedup (`BFP8` / `BFP4`) | `tt-nn` PCC | `tt-auturbo` PCC (`BFP8`/`BFP4`) | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOX-S Topology** (`[1,64,32,32]`, `0.17 GF`, SPPF + PAFPN) | 4.41M | 669.88 / 1,005.75 us | **768.05 / 780.73 us** | **762.44 / 777.37 us** | **1.29x / 1.29x** | 0.999937 | **0.999961** / 0.991775 | **0** |
| **BEVFormer Topology** (`[1,64,16,16]`, `1.13 GF`, Self + `CrossAttn`) | 4.91M | 2,006.10 / 2,200.18 us | 3,161.37 / 3,169.36 us | **2,150.82 / 2,158.87 us** | 0.69x / **1.02x** | 0.999787 | **0.999885** / 0.983815 | **0** |
| **METEOR 2 Topology** (`[1,64,16,16]`, `0.43 GF`, `Pool`+`Resize`+`GridSample`) | 12.00M | 611.83 / 812.31 us | **466.67 / 473.13 us** | **457.13 / 463.42 us** | **1.72x / 1.75x** | 0.999924 | **0.999969** / 0.996881 | **0** |
| **Pi-0.5 Action Expert 10-Step** (`311.53M`, `StaticLoopOp × 10`, Expert only) | 311.53M | 62,719.57 / 63,043.96 us | **29,257.40 / 29,302.30 us** | **27,511.90 / 27,789.00 us** | **2.15x / 2.27x** | 0.999855 | **0.999998** / **0.999756** | **0** |
| **GR00T-N1.7 DiT Expert 4-Step** (`453.13M`, `StaticLoopOp × 4`, Expert only) | 453.13M | 28,756.32 / 29,772.20 us | **13,644.92 / 13,663.84 us** | **11,888.84 / 11,905.96 us** | **2.18x / 2.50x** | 0.999864 | **0.999983** / **0.997153** | **0** |

### 2. Core Single-Stage Suite (`benchmarks/bench_auturbo.py` vs `bench_ttnn.py`, Exact `BFP8 HiFi2`)

| Model | `tt-nn` Traced Dev (us) | `tt-auturbo` Dev (us) | Dev Speedup | `tt-nn` Traced E2E (us) | `tt-auturbo` E2E (us) | E2E Speedup | `tt-nn` PCC | `tt-auturbo` PCC | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO-X** (`YOLOX-S`) | 347.40 | **286.18** | **1.21x** | 534.68 | **292.15** | **1.83x** | 0.999904 | **0.999972** | **0** |
| **BEVFormer** (`Small`) | 1,044.02 | 1,273.11 | 0.82x | 1,296.63 | **1,282.45** | **1.01x** | 0.999955 | **0.999991** | **0** |
| **METEOR 2** | 641.77 | **437.94** | **1.47x** | 837.63 | **444.24** | **1.89x** | 0.999902 | **0.999967** | **0** |
| **Pi-0.5** (`311.5M`) | 6,278.11 | **2,920.90** | **2.15x** | 6,435.84 | **2,925.30** | **2.20x** | 0.999792 | **0.999916** | **0** |
| **GR00T-N1.7** (`453.1M`) | 7,196.59 | **3,389.00** | **2.12x** | 7,354.03 | **3,393.65** | **2.17x** | 0.999699 | **0.999866** | **0** |

---

## Performance Analysis

1. **Large `>L1` VLAs (Pi-0.5, GR00T-N1.7)**:
   - Both models exceed Blackhole's `180 MiB` aggregate L1 capacity by 1.8x–2.6x.
   - Model-agnostic optimizations stack cleanly on real silicon: dead-FP32 `out_to_xtiled` L1 reclamation, back-to-back `DRAM L -> DRAM L+1` NCRISC NoC 0 prefetch overlap with Kuhn-Munkres topology-preserving channel assignment (`62.75%` fewer directional NoC 0 response hops: `11.21 -> 4.18` hops) and per-tile nearest physical DRAM endpoints, general `seq >= 16` Tensix FPU FlashAttention (`6.22x` / `3.87x` faster than scalar BRISC attention), 2-stage hierarchical row-col barriers (`119 -> 21` max serialized atomics), Full-K-Quad `TTI_REPLAY`, and native hardware `PACR` BF16 direct handoff.
   - Across multi-step `ATGraphV2` `StaticLoopOp` execution (`10`-step Pi-0.5 Euler and `4`-step GR00T-N1.7 DiT), `tt-auturbo` delivers **2.15x–2.18x** E2E speedup at exact `BFP8/HiFi2` (`PCC >= 0.99998`) and **2.27x–2.50x** at native `BFP4/LoFi` (`27.79 ms` / `36.0 Hz` and `11.91 ms` / `84.0 Hz`), with `0` bit diffs.
2. **Vision & Multi-Task Driving Backbones (YOLO-X, METEOR 2, BEVFormer)**:
   - Pure-L1 NoC 0 16-entry command FIFO selection (`AT_BRISC_USE_NOC0`), coalesced multi-output strip gathers, Zero-Tile-0 intra-row `BLOCK_2D` all-gather, and optimal FlashAttention row-tile factorizing (`at_flash_attn_opt_tph`) accelerate all 3 vision/BEV pipelines (`YOLO-X` `292 us` / `3,423 Hz`, `METEOR 2 E2E` with `MaxPool2d`+`Resize`+`GridSample` `473 us` / `2,114 Hz`, `BEVFormer E2E` `2.16 ms` `46/46` L1-pinned).
3. **BEVFormer (`8h × dh=32`, `seq=128`)**:
   - Homogeneous bias enables horizontal `Q/K/V` fusion and single-consumer `LayerNorm` folding (reducing 52 steps to 32 L1-pinned steps, `PCC = 0.999991`).
   - The remaining `~314 us` device gap vs `tt-nn` comes from two measured factors in the silicon profile: (a) 8-head `dh=32` `run_fpu_flash_attn` (`497 us` across 6 layers) assigns 15 tiles/head -> `bq = 9` rows padded to `nt = 16` (44% SrcB padding), and (b) replicating all 3 `Q/K/V` FP32 outputs (`384 KiB`) through Tile 0 before attention. Direct head-sharded `Q/K/V -> FlashAttention` (avoiding Tile-0 replication) is the natural next optimization in `v1.1`.

---

## Reproducing the Benchmarks

```bash
# 1. Full-scale 5-model (12-stage) on-chip E2E benchmark (Blackhole p150b)
# Run tt-auturbo across all 5 full-resolution production models (10 iters, bit_diffs=0 check)
python benchmarks/bench_real5.py --stack auturbo --mode device --precision bfp8_hifi2 --iters 10 \
    --out /dev/shm/auturbo_real5 --json-out benchmarks/results/real5_auturbo_bfp8.json

# Run tt-nn Traced baseline on identical weights & inputs (reset card before switching stacks)
python benchmarks/bench_real5.py --stack ttnn --mode device --precision bfp8_hifi2 --iters 10 \
    --json-out benchmarks/results/real5_ttnn_bfp8.json

# Merge saved JSONs into the head-to-head Markdown comparison table
python benchmarks/bench_real5.py --merge benchmarks/results/real5_ttnn_bfp8.json benchmarks/results/real5_auturbo_bfp8.json

# 2. L1-resident canonical single-stage & multi-step suites
python benchmarks/bench_auturbo.py --mode compile --out build/bench5
python benchmarks/bench_auturbo.py --models yolox bevformer meteor2 --mode sim --skip-compile --out build/bench5
python benchmarks/bench_auturbo.py --mode device --skip-compile --out build/bench5 --json-out build/bench5/auturbo_p150_results.json
python benchmarks/bench_ttnn.py --json-out build/bench5/ttnn_p150_results.json
```
