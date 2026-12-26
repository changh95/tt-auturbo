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

## Benchmark & v2.0 Roadmap Scoreboard (Blackhole p150b)

We benchmarked `tt-auturbo` head-to-head against `tt-nn` Traced across all 5 unmodified full-scale production models (`12` stages, `BFP8/HiFi2`, `10` iters) on one Tenstorrent Blackhole p150b chip (`120` Tensix tiles @ `1.35 GHz`, batch 1). Both stacks run identical PyTorch weights and inputs, and every `tt-auturbo` stage matches its C++20 host proxy with `0` bit diffs.

### Full-Scale End-to-End Scoreboard (`benchmarks/bench_real5.py`, All 5 Models / 12 Stages)

| Full-Scale Real Model | Active Params / FLOPs | `tt-nn` Traced `BFP8` (Dev / **E2E**) | **`tt-auturbo` Current** `BFP8` (Dev / **E2E**) | **E2E vs `tt-nn`** | Min PCC / Bit Diffs | Published Hand-Tuned MK (Dev) | **M7 / Phase A Target** (`BFP8/4`) | **M8 / Phase B Target** (Co-Design) | Physical SoL (`BFP8` / `BFP4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOX-S (`640×640`)** | 8.97M / 0.027 TF | 10.45 / **26.58 ms** | **6.41 / 8.69 ms** (`115.1 Hz`) | **3.06x** | **0.99997** / **0** | `~3.5 ms` *(ttnn est)* | **0.30–0.50 ms** | **0.15–0.25 ms** | 0.08 / 0.04 ms |
| **METEOR 2 (`8×1152×648 + BEV`)** | 19.53M / 1.43 TF | 120.35 / **1,109.48 ms** | 190.22 / **494.24 ms** (`2.02 Hz`) | **2.24x** | **0.99995** / **0** | `26.7 ms` (`MK`) | **5.0–7.5 ms** | **2.4–3.5 ms** | 4.32 / 2.16 ms |
| **BEVFormer-Small (`6×1280×736`)** | 59.41M / 1.94 TF | 2,808.65 / **5,570.98 ms** | 5,194.48 / **5,214.73 ms** (`0.19 Hz`) | **1.07x** | **0.99987** / **0** | `49.3 ms` (`fast`) | **7.5–10.5 ms** | **3.8–5.0 ms** | 5.86 / 2.93 ms |
| **Pi-0.5 (`3.617B`, `2cam H50 N10`)** | 2.83B / 3.81 TF | 269.27 / **302.47 ms** | **261.25 / 295.89 ms** (`3.38 Hz`) | **1.02x** *(Dev 1.03x)* | **0.99855** / **0** | `48.4 ms` (`tt-lab`) | **12.0–16.0 ms** | **5.0–7.0 ms** | 14.87 / 6.79 ms |
| **Pi-0.5 LIBERO (`2cam H10 N3`)** | 2.83B / 2.48 TF | — | *(M6 multi-bucket)* | — | — | `27.2 ms` (`tt-lab fast`) | **7.5–10.5 ms** | **2.7–4.0 ms** | 9.03 / 4.26 ms |
| **GR00T-N1.7-3B (`2cam×2f`, `H40×4`)** | 2.52B / 2.90 TF | 292.31 / **341.68 ms** | **283.63 / 298.51 ms** (`3.35 Hz`) | **1.14x** *(Dev 1.03x)* | **0.99948** / **0** | `52.4 ms` (`trace`) | **11.5–15.5 ms** | **4.8–6.5 ms** | 15.63 / 7.63 ms |

See [docs/benchmarks.md](docs/benchmarks.md) for per-stage breakdowns and reproduction commands, and [docs/roadmap-v2.md](docs/roadmap-v2.md) for the complete M1–M8 engineering roadmap (serving, Hugging Face distribution, Phase A/B targets, and formal verification).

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
- [End-to-End v2.0 Roadmap](docs/roadmap-v2.md) — Complete M1–M8 roadmap covering serving, multi-bucket Hugging Face packaging, Phase A/B kernel targets, and formal verification.

---

## License

Apache License 2.0. See [NOTICE](NOTICE) for third-party attributions.
