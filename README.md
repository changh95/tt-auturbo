# tt-auturbo (v0.1 — Early Prototype)

`tt-auturbo` is an offline compiler for Tenstorrent Blackhole chips. It compiles static, batch-1 PyTorch and ONNX graphs into bare-metal firmware for low-latency edge AI.

`tt-auturbo` targets autonomous driving and robotics workloads on a single chip. It runs without `tt-metal` at runtime and checks every schedule with a formal verifier before code generation.

> **Status (`v0.1.0`)**: This release supports single-stage graphs whose live activations fit in per-tile L1 SRAM (1,272 KiB). Weights larger than L1 stream from 8-channel GDDR6 DRAM. Full multi-stage, full-resolution end-to-end inference (such as 6-camera BEVFormer, 8-camera METEOR 2, and full 3.6B Pi-0.5) is planned for future releases.

---

## Main Features

- **Offline Compilation**: Compiles PyTorch (`torch.export`) and ONNX models into one persistent program.
- **Automatic Optimization**: Fuses operators, plans L1 SRAM lifetimes, selects 1D/2D sharding, and streams large weights from DRAM.
- **Formal Verification**: Checks every schedule with `at-verify-rs`. Verus (223 proofs) and Kani (28 harnesses) verify this Rust checker.
- **Bit-Exact Testing**: Builds a C++ host proxy with every binary to check simulator and hardware outputs bit for bit.
- **Target Abstraction**: Isolates chip parameters under `targets/` to support future Tenstorrent hardware.

---

## Early Benchmark Results on Blackhole p150b (Core Submodules)

We compared `tt-auturbo` with standard `tt-nn` Traced on one Tenstorrent Blackhole p150b chip. Both benchmarks ran at batch 1 with BFP8 weights, HiFi2 math, and 120 Tensix tiles at 1.35 GHz. Both runs used identical PyTorch weights and inputs. Every `tt-auturbo` run matched its host proxy with 0 bit diffs.

These v0.1 benchmarks measure core single-stage submodules (reduced spatial input or single denoising step), not full multi-camera or multi-stage production checkpoints.

| Submodule Workload | Params | `tt-nn` Traced (Dev / E2E) | `tt-auturbo` (Dev / E2E) | E2E Speedup | Rate | PCC vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| **YOLO-X** (Stages 2–5, `16×16`) | 3.85M | 347.4 / 534.7 us | **342.7** / **349.0 us** | **1.53x** | **2,866 Hz** | 0.99997 |
| **BEVFormer** (6L Block, `seq=128`) | 3.16M | 1,044.0 / 1,296.6 us | 1,318.0 / 1,327.4 us | 0.98x | **753 Hz** | 0.99999 |
| **METEOR 2** (Backbone+Heads, `16×16`) | 12.27M | 641.8 / 837.6 us | **489.8** / **496.2 us** | **1.69x** | **2,015 Hz** | 0.99997 |
| **Pi-0.5** (18L Expert, 1-step `H=16`) | 311.53M | 6,278.1 / 6,435.8 us | **3,317.8** / **3,322.2 us** | **1.94x** | **301 Hz** | 0.99992 |
| **GR00T-N1.7** (16L DiT, 1-step `H=16`) | 453.13M | 7,196.6 / 7,354.0 us | **4,538.4** / **4,543.1 us** | **1.62x** | **220 Hz** | 0.99987 |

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
