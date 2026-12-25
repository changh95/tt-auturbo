# tt-auturbo

`tt-auturbo` is a model-agnostic offline compiler for Tenstorrent Blackhole chips. It compiles static, batch-1 PyTorch and ONNX graphs into bare-metal firmware for low-latency edge AI.

`tt-auturbo` targets autonomous driving and robotics workloads on a single chip. It runs without `tt-metal` at runtime and checks every schedule with a formal verifier before code generation.

---

## Main Features

- **Offline Multi-Stage Compilation**: Compiles PyTorch (`torch.export`) and ONNX models (`ATGraph` and multi-stage `ATGraphV2` with `StaticLoopOp`, `StateSlot`, and streaming `ParamStore`) into bare-metal executables.
- **Model-Agnostic Optimization**: Performs operator fusion, Global DP 1D/2D placement, Zero-Tile-0 row-local collectives, Hungarian DRAM channel mapping, Dual-NoC separation, Full-K-Quad `TTI_REPLAY`, hardware `PACR` BF16 handoff, and 4-tier superoptimization (`BFP8`/`BFP4`/`BFP2` + `LoFi`/`HiFi2`).
- **Formal Verification**: Checks every schedule with `at-verify-rs`. Verus (345 proofs) and Kani (39 harnesses) verify this Rust checker.
- **Bit-Exact Testing**: Builds a deterministic OpenMP C++20 host proxy with every binary to verify simulator (`ttsim-race`) and hardware outputs bit for bit (`0 bit diffs`).
- **Target Abstraction**: Isolates chip parameters under `targets/` to support future Tenstorrent hardware.

---

## Benchmark Results on Blackhole p150b

We compared `tt-auturbo` with `tt-nn` Traced on one Tenstorrent Blackhole p150b chip (`120` Tensix tiles at `1.35 GHz`, batch 1). Both runs used identical PyTorch weights and inputs. Every `tt-auturbo` run matched its host proxy with `0` bit diffs.

### Full-Scale Production Models (`benchmarks/bench_real5.py`, All 5 Models / 12 Stages, `BFP8/HiFi2`)

| Full-Scale Real Model | Active Params | `tt-nn` Traced (Dev / **E2E med**) | `tt-auturbo` (Dev / **E2E med**) | **E2E Speedup** | Rate | Min Stage PCC (`tt-auturbo`) | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLOX-S (640×640)** | 8.97M | 10.45 / **26.58 ms** | **6.07 / 14.82 ms** | **1.79x** | **67.5 Hz** | **0.99997** | **0** |
| **METEOR 2 (8×1152×648 + BEV)** | 19.53M | 120.35 / **1,109.48 ms** | 190.22 / **494.24 ms** | **2.24x** | **2.02 Hz** | **0.99995** | **0** |
| **BEVFormer-Small (6×1280×736)** | 59.41M | 2,808.65 / **5,570.98 ms** | 5,385.11 / **5,584.33 ms** | **1.00x** | **0.18 Hz** | **0.99987** | **0** |
| **Pi-0.5 (3.617B, 2cam H50 N10)** | 2.83B | 269.27 / **302.47 ms** | 1,178.82 / **1,239.96 ms** | 0.24x | 0.81 Hz | **0.99850** | **0** |
| **GR00T-N1.7-3B (2cam×2f, 4-step H40)** | 2.52B | 292.31 / **341.68 ms** | 1,049.04 / **1,070.45 ms** | 0.32x | 0.93 Hz | **0.99950** | **0** |

### Multi-Primitive & Multi-Step Sub-Scale Suite (`benchmarks/bench_e2e.py`)

| Workload (Input Shape / Compute) | Params | `tt-nn` Traced (Dev / E2E) | `tt-auturbo` `BFP8/HiFi2` (Dev / E2E) | `tt-auturbo` `BFP4/LoFi` (Dev / E2E) | E2E Speedup (`BFP8` / `BFP4`) | Rate |
|---|---:|---:|---:|---:|---:|---:|
| **YOLOX-S Topology** (`[1,64,32,32]`, `0.17 GF`, SPPF + PAFPN) | 4.41M | 669.9 / 1,005.8 us | **768.1 / 780.7 us** | **762.4 / 777.4 us** | **1.29x / 1.29x** | **1,286 Hz** |
| **BEVFormer Topology** (`[1,64,16,16]`, `1.13 GF`, Self + `CrossAttn`) | 4.91M | 2,006.1 / 2,200.2 us | 3,161.4 / 3,169.4 us | **2,150.8 / 2,158.9 us** | 0.69x / **1.02x** | **463 Hz** |
| **METEOR 2 Topology** (`[1,64,16,16]`, `0.43 GF`, `Pool`+`Resize`+`GridSample`) | 12.00M | 611.8 / 812.3 us | **466.7 / 473.1 us** | **457.1 / 463.4 us** | **1.72x / 1.75x** | **2,158 Hz** |
| **Pi-0.5 Action Expert 10-Step** (`311.53M`, `StaticLoopOp × 10`, Expert only) | 311.53M | 62,719.6 / 63,044.0 us | **29,257.4 / 29,302.3 us** | **27,511.9 / 27,789.0 us** | **2.15x / 2.27x** | **36.0 Hz** |
| **GR00T-N1.7 DiT Expert 4-Step** (`453.13M`, `StaticLoopOp × 4`, Expert only) | 453.13M | 28,756.3 / 29,772.2 us | **13,644.9 / 13,663.8 us** | **11,888.8 / 11,906.0 us** | **2.18x / 2.50x** | **84.0 Hz** |

### Core Single-Stage Suite (`BFP8 HiFi2`, Same Precision)

| Core Workload | Params | `tt-nn` Traced (Dev / E2E) | `tt-auturbo` (Dev / E2E) | E2E Speedup | Rate | PCC vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| **YOLO-X** (Stages 2–5, `16×16`) | 3.85M | 347.4 / 534.7 us | **286.2** / **292.2 us** | **1.83x** | **3,423 Hz** | 0.99997 |
| **BEVFormer** (6L Block, `seq=128`) | 3.16M | 1,044.0 / 1,296.6 us | 1,273.1 / **1,282.5 us** | **1.01x** | **780 Hz** | 0.99999 |
| **METEOR 2** (Backbone+Heads, `16×16`) | 12.27M | 641.8 / 837.6 us | **437.9** / **444.2 us** | **1.89x** | **2,251 Hz** | 0.99997 |
| **Pi-0.5** (18L Expert, 1-step `H=16`) | 311.53M | 6,278.1 / 6,435.8 us | **2,920.9** / **2,925.3 us** | **2.20x** | **342 Hz** | 0.99992 |
| **GR00T-N1.7** (16L DiT, 1-step `H=16`) | 453.13M | 7,196.6 / 7,354.0 us | **3,389.0** / **3,393.7 us** | **2.17x** | **295 Hz** | 0.99987 |

See [docs/benchmarks.md](docs/benchmarks.md) for workload scope, model definitions, and reproduction steps.

---

## Quick Start

### Requirements

- Python 3.10 or newer with `numpy`, `torch`, and `pytest`
- Tenstorrent SFPI compiler (`riscv-tt-elf-g++`) and a C++20 host compiler (`g++`)
- Rust toolchain (`cargo`) to build `at-verify-rs`

### 1. Build the Formal Verifier

```bash
python verifier/rust_verify.py --build
```

### 2. Run the Test Suite

```bash
pytest tests/
cargo test --manifest-path verifier/at_verify_rs/Cargo.toml
```

### 3. Compile a PyTorch Model

```python
from pathlib import Path
import torch
from auturbo import cmd_compile_graph, run_ttsim_race
from frontend.export_torch import export_pytorch_model

model = MyModel().eval()
sample_input = torch.randn(1, 16, 256)

graph, params = export_pytorch_model(model, sample_input, model_name="my_model")
artifacts = cmd_compile_graph(
    graph,
    params,
    target_id="blackhole_p150",
    out_dir=Path("build/my_model"),
    weight_format="BFP8",
    fidelity=2,
)
run_ttsim_race(
    artifacts["host_bin"],
    artifacts["ttimg"],
    artifacts["spec"].toolchain["ttsim_default_path"],
)
```

### 4. Compile an ONNX Model

```bash
python auturbo.py compile-onnx model.onnx --target blackhole_p150 --out build/my_onnx --run-sim
```

---

## Documentation

Read the developer guides in `docs/` for technical details and workflows:

- [Developer Guide](docs/developer-guide.md) — Environment setup, CLI/API reference, generated artifacts, and debugging.
- [Architecture](docs/architecture.md) — Five-stage compiler pipeline, IR design, fusion passes, and memory planning.
- [Formal Verification](docs/verification.md) — Rust `at-verify-rs`, Verus proofs, Kani harnesses, and Gate 0–3 checks.
- [Blackhole p150 Hardware Guide](docs/hardware-blackhole-p150.md) — Static L1 map, five-core ABI, and silicon hazards.
- [Benchmarks](docs/benchmarks.md) — Benchmark methodology, submodule scopes, and full Blackhole p150b results.
- [Adding a Hardware Target](docs/adding-a-target.md) — Step-by-step guide to support new Tenstorrent chips.
- [End-to-End v2.0 Roadmap](docs/roadmap-v2.md) — Four-milestone plan for full-model, low-latency end-to-end compilation.

---

## License

Apache License 2.0. See [NOTICE](NOTICE) for third-party attributions.
