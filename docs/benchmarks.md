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

| Model | `tt-nn` Traced Dev (us) | `tt-auturbo` Dev (us) | Dev Speedup | `tt-nn` Traced E2E (us) | `tt-auturbo` E2E (us) | E2E Speedup | `tt-nn` PCC | `tt-auturbo` PCC | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO-X** (`YOLOX-S`) | 347.40 | **342.68** | **1.01x** | 534.68 | **348.95** | **1.53x** | 0.999904 | **0.999972** | **0** |
| **BEVFormer** (`Small`) | 1,044.02 | 1,318.01 | 0.79x | 1,296.63 | 1,327.35 | 0.98x | 0.999955 | **0.999991** | **0** |
| **METEOR 2** | 641.77 | **489.75** | **1.31x** | 837.63 | **496.22** | **1.69x** | 0.999902 | **0.999967** | **0** |
| **Pi-0.5** (`311.5M`) | 6,278.11 | **3,317.77** | **1.89x** | 6,435.84 | **3,322.16** | **1.94x** | 0.999792 | **0.999916** | **0** |
| **GR00T-N1.7** (`453.1M`) | 7,196.59 | **4,538.37** | **1.59x** | 7,354.03 | **4,543.13** | **1.62x** | 0.999699 | **0.999866** | **0** |

---

## Performance Analysis

1. **Large `>L1` VLAs (Pi-0.5, GR00T-N1.7)**:
   - Both models exceed Blackhole's `180 MiB` aggregate L1 capacity by 1.8x–2.6x.
   - `tt-auturbo` pins early hot layers in L1 and streams the remaining layers via resident `NCRISC` on **NoC 0** (`DRAM READ`) with Kuhn-Munkres topology-preserving channel assignment (`62.75%` fewer directional NoC 0 response hops: `11.21 -> 4.18` hops) and per-tile nearest physical DRAM endpoints, while `BRISC` runs 2-stage hierarchical row-col barriers (`119 -> 21` max serialized atomics) and writes/mcasts on **NoC 1** (`NIU_CFG_0` bit 16 = 0).
   - Combining **Full-K-Quad `TTI_REPLAY`** (`TRISC1` 3-instruction inner loop), **native hardware `PACR` BF16 direct output** (`cfg(70u, 0x551u)` + `cfg(12u, 32u << 16)` eliminating uncached BRISC FP32->BF16 conversion loops), and zero-BAR0 Host DMA (`< 5 us` vs `158 us` in `tt-nn`), `tt-auturbo` reaches **1.62x–1.94x** E2E speedup over `tt-nn` Traced (`3.32 ms` / `301 Hz` on Pi-0.5, `4.54 ms` / `220 Hz` on GR00T-N1.7) with **higher numerical PCC** and `0` bit diffs.
2. **Vision & Multi-Task Driving Backbones (YOLO-X, METEOR 2)**:
   - Homogeneous FPU bias folding + Full-K-Quad `TTI_REPLAY` + hardware `PACR` BF16 direct handoff + Zero-Tile-0 row-local `BLOCK_2D` all-gather push METEOR 2 below `0.5 ms` (**`489.8 us` dev / `496.2 us` E2E = `2,015 Hz`**, **1.69x** E2E over `tt-nn`) and YOLO-X to **`342.7 us` dev / `349.0 us` E2E (`2,866 Hz`, `1.53x` E2E)**, beating `tt-nn` Traced on both device and E2E time.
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
