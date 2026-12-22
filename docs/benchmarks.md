# Benchmarks: `tt-auturbo` vs `tt-nn` Traced on Blackhole p150b

## Key Source Files

| File | Purpose |
|---|---|
| `benchmarks/models.py` | Deterministic batch-1 PyTorch definitions for all 5 canonical models (`seed = 2026`) |
| `benchmarks/bench_auturbo.py` | Compiles, verifies, and benchmarks models under `tt-auturbo` (`--mode compile\|sim\|device`) |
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

### 0. Full-Resolution Real Production Models (`benchmarks/bench_real_models.py`, Tier-3 GDDR6 Row-Striped Streaming)

Compiled completely model-agnostically from unmodified full-resolution PyTorch models (`benchmarks/real_models.py`) via `torch.export -> AT-Graph -> Tier-3 CONV2D_STREAM + bias_in_k HW SFPU/PACR BF16 + 4-CPU wi-outer reuse -> at-verify-rs (Verus 345 / Kani 39) -> bare-metal 5-core firmware` with AVX2 `MOVNTDQA` BAR4 bulk I/O (`bit_diffs = 0` on silicon):

| Real Model (Exact Input / Compute) | Params | `tt-nn` Traced `BFP8/HiFi2` (Dev / E2E med) | `tt-auturbo` `BFP8/HiFi2` (Dev / E2E med) | `tt-auturbo` `BFP4/LoFi` (Dev) | Speedup vs `tt-nn` (Dev / E2E) | `tt-nn` PCC | `tt-auturbo` PCC (`BFP8`/`BFP4`) | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real YOLOX-S** (`[1,3,640,640]`, `26.69 GF`, `118` layers, `[1,8400,85]`) | 8.97M | 10.454 / 26.586 ms | **6.065 / 16.141 ms** (`62.0 Hz`) | **5.722 ms** | **1.72–1.83x Dev / 1.65x E2E** | 0.999965 | **0.999966** / 0.999939 | **0** |
| **Real METEOR 2 Cam** (`[1,3,648,1152]`, `131.68 GF`, `47` layers, `[1,181,162,288]`) | 12.22M | 10.250 / 115.813 ms | 18.127 / **42.748 ms** (`23.4 Hz`) | 17.092 ms | 0.60x Dev / **2.71x E2E** | 0.999982 | **0.999970** / 0.995232 | **0** |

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
# Compile all 5 models (CPU)
python benchmarks/bench_auturbo.py --mode compile --out build/bench5

# Verify bit-exactness in ttsim-race for L1-pinned vision/BEV models
python benchmarks/bench_auturbo.py --models yolox bevformer meteor2 --mode sim --skip-compile --out build/bench5

# Run real Blackhole p150b silicon check & latency benchmark (tt-auturbo)
python benchmarks/bench_auturbo.py --mode device --skip-compile --out build/bench5 --json-out build/bench5/auturbo_p150_results.json

# Run real Blackhole p150b silicon baseline (tt-nn Traced; reset card before switching stacks)
python benchmarks/bench_ttnn.py --json-out build/bench5/ttnn_p150_results.json
```
