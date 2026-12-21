# tt-auturbo

**Model-agnostic offline compiler and formally verified bare-metal persistent megakernel stack for single-chip, `batch=1`, static-shape, lowest-latency edge AI on Tenstorrent Blackhole.**

`tt-auturbo` compiles PyTorch (`torch.export`) and ONNX models directly into zero-`tt-metal`, five-core RISC-V (`BRISC` + `NCRISC` + `TRISC0/1/2`) persistent megakernel firmware, bit-exact C++20 host proxies, packed `.ttimg` weight images, and standalone KMD/DMA host runners — gated at compile time by a single-source-of-truth Rust formal verifier (`at-verify-rs`) machine-checked with **Verus (Z3 SMT)** and **Kani (CBMC)**.

---

## Benchmarks on Tenstorrent Blackhole p150b Silicon

All measurements were executed on one Tenstorrent **Blackhole p150b** (`12×10 = 120` usable Tensix tiles, `1.35 GHz` AICLK, `1,536 KiB` L1/tile, 8 GDDR6 channels, `batch=1`, `BFP8` weights, `HiFi2`, FP32 accumulation) using **identical deterministic PyTorch weights and inputs** (`benchmarks/models.py`).

- **`tt-nn` Traced**: `tt-metal` (`44d6650`), ETH `12×10` dispatch, `BFP8` + `HiFi2`, `fp32_dest_acc_en=True`, `packer_l1_acc=True`, `ttnn.begin_trace_capture` / `ttnn.execute_trace` (BatchNorm2d folded in FP32 for deployment parity).
- **`tt-auturbo`**: Automatically compiled end-to-end from PyTorch via `torch.export`, zero `tt-metal`, zero-BAR0 pinned Host DMA I/O, formally verified by `at-verify-rs` (Verus + Kani), Gate 0 static ELF/SFPU checks (`0` hazards, `0` unguarded reads on BRISC+NCRISC), and **bit-exact (`bit_diffs=0`)** on silicon against the lockstep host proxy.

| Model | Domain | Params | `tt-nn` Traced Dev / E2E | `tt-auturbo` Dev / E2E | Speedup (Dev / E2E) | `tt-auturbo` Rate | `tt-auturbo` PCC vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| **YOLO-X** (`YOLOX-S`) | Autonomous Driving (2D Vision) | 3.85M | 347.40 / 534.68 us | 359.76 / **366.23 us** | 0.97x / **1.46x** | **2,730.6 Hz** | 0.999972 |
| **BEVFormer** (`Small`, 6L) | Autonomous Driving (3D BEV) | 3.16M | 1,044.02 / 1,296.63 us | 1,358.00 / 1,367.48 us | 0.77x / 0.95x | **731.3 Hz** | 0.999991 |
| **METEOR 2** (`ResNet34-FPN + 4 Heads`) | Autonomous Driving (Multi-Task E2E) | 12.27M | 641.77 / 837.63 us | **565.51** / **572.00 us** | **1.13x** / **1.46x** | **1,748.2 Hz** | 0.999967 |
| **Pi-0.5** (`Gemma-300M` 18L Expert) | Robotics VLA (`>L1` DRAM) | **311.53M** | 6,278.11 / 6,435.84 us | **4,638.20** / **4,642.90 us** | **1.35x** / **1.39x** | **215.4 Hz** | 0.999916 |
| **Wall-OSS-0.5** (`Qwen2.5-0.5B` 24L) | Robotics VLA (`>L1` DRAM) | **357.90M** | 7,537.67 / 7,804.12 us | **4,826.14** / **4,831.94 us** | **1.56x** / **1.61x** | **207.0 Hz** | 0.999967 |
| **GR00T-N1.7** (`DiT` 16L Expert) | Humanoid Robotics VLA (`>L1` DRAM) | **453.13M** | 7,196.59 / 7,354.03 us | **5,810.75** / **5,815.42 us** | **1.24x** / **1.26x** | **172.0 Hz** | 0.999866 |

> **Key takeaways**:
> - Every model achieves **`bit_diffs = 0`** on real Blackhole p150b silicon and **`PCC >= 0.99986`** against eager PyTorch FP32.
> - On large `>L1` robotics VLAs (**Pi-0.5**, **Wall-OSS-0.5**, **GR00T-N1.7**, 311M–453M params, 316–459 MiB `.ttimg`), 5-core NCRISC 8-channel GDDR6 ping-pong streaming + inter-layer prefetch beats `tt-nn` Traced by **1.24x–1.56x device** and **1.26x–1.61x E2E** (4.64–5.82 ms/inference, 172–215 Hz).
> - On **YOLO-X** and **METEOR 2**, homogeneous FPU bias + 32-lane hardware SFPU activations + 2D `IM2COL -> x_tiled` coalescing achieve **1.46x E2E speedup** (0.37 ms / 2,731 Hz on YOLO-X; 0.57 ms / 1,748 Hz on METEOR 2).
> - On **BEVFormer** (8-head `dh=32`, `seq=128`), `tt-auturbo` achieves 731 Hz with 0.999991 PCC; see [docs/benchmarks.md](docs/benchmarks.md) for the per-layer breakdown and remaining attention-sharding optimization notes.

---

## Architecture Overview

```
PyTorch (torch.export) / ONNX  [batch=1, static shapes]
        │
        ▼  Stage 1: Frontend Ingestion & FP32 Algebraic Folding
           (BatchNorm2d -> Conv2d, LayerNorm/RMSNorm -> Linear, Conv2d -> Im2Col+Linear)
        │
        ▼  Stage 2: AT-Graph (Hardware-Agnostic Static SSA Primitive IR)
        │
        ▼  Stage 3: AT-Turbo Optimizer (TargetSpec-Parameterized)
           • Vertical unary & dual-DST binary SFPU DAG fusion + horizontal Linear/RoPE fusion
           • Global DP Placement Optimizer (WIDTH_SHARDED / BLOCK_2D / zero-NoC HEIGHT_SHARDED)
           • Unified 1,272 KiB/tile L1 SSA interval coloring + 8-ch GDDR6 DRAM ping-pong planner
        │
        ▼  Stage 4: AT-Verify (Single-Source-of-Truth Rust `at-verify-rs`, ~6 ms)
           • Verus (Z3 SMT): 43 verified, 0 errors (unbounded ∀ soundness + 8 BH metatheorems)
           • Kani (CBMC):    12/12 harnesses VERIFICATION:- SUCCESSFUL (0 failures)
        │
        ▼  Stage 5: AT-Emit (4 Lockstep Artifacts + Gate 0 Static ELF/SFPU Checks)
           1. 5-Core RISC-V Firmware: BRISC + NCRISC + TRISC0/1/2 + model-specialized `.sfpu`
           2. Bit-Exact C++20 Host Device Proxy (`--check` -> 0 bit diffs)
           3. Packed Weight Image (`.ttimg` v2: BF16/BFP8/BFP4 strips, SHA-256)
           4. Zero-`tt-metal` Standalone Host Runner (`auturbo_run --sim | --device`)
```

---

## Key Capabilities

- **Model-Agnostic 4-Engine Hardware Basis**:
  1. **3-TRISC Tensix FPU Contraction Engine**: `STRIP_MM` for `Linear`, `Conv2d` (1x1 direct / kxk via fused 2D `IM2COL -> x_tiled`), `BatchedMatMul`, dual-DST gated matmul (`SwiGLU`/`GeGLU`/arbitrary binary DAGs), homogeneous FPU bias folding, `BM=64` row chunking, and 256-`k_tile` sub-strip chunking for arbitrary `K` (`K > 4096`).
  2. **Programmable 32-Lane Hardware SFPU DAG Compiler** (`emitter/sfpu_codegen.py`): Compiles arbitrary unary chains and dual-DST binary expressions (`ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `HardSwish`, `Sigmoid`, `Abs`, `Neg`, `Clamp`, `Scale`, `AddConst`, `Mul`, `Add`, `Sub`) plus hardware Softmax reductions into deduplicated `.sfpu` fragments (`tools/sfpu.py`: 0 interlock hazards) and bit-identical C++ host evaluators.
  3. **First-Class Placement IR & Global DP Optimizer** (`optimizer/placement_dp.py`): Jointly optimizes `WIDTH_SHARDED`, `BLOCK_2D(M_G × N_G)`, and zero-NoC `HEIGHT_SHARDED` layouts across the 120-tile Blackhole grid.
  4. **Unified L1 + 5-Core NCRISC GDDR6 Hierarchy** (`optimizer/l1_planner.py`, `runtime/ncrisc_auturbo.cpp`): Static SSA lifetime coloring inside Blackhole's `1,272 KiB` data arena, hot-layer L1 pinning, and asynchronous `NoC1` NCRISC 8-channel GDDR6 ping-pong + inter-layer prefetch.
- **Hardware Extensibility**: All chip constants, cycle models, and silicon hazard rules are isolated behind `TargetSpec` (`targets/<target_id>/spec.json`).

---

## Multi-Gate Formal Verification

| Gate | Tooling | Guarantees Enforced | Current Status |
|---|---|---|---|
| **Stage 4 (Formal)** | Rust `at-verify-rs` + **Verus `0.2026.12.20`** (Z3) + **Kani `0.68.0`** (CBMC) | Unbounded `∀` soundness of L1 bounds/alignment/non-overlap, ARC scratch guard `[0x10, 0x20)`, Design (A) `GLOBAL_LANDED` NoC read barrier, SYS-1419 `>= 2 KiB` DRAM reads, unlinked/acked multicast, `RISCV_IC_INVALIDATE`, single CB producer, equal TRISC trips, Kahn barrier acyclicity, exact shard partition | **Verus: 43 verified, 0 errors** (0 axioms)<br>**Kani: 12/12 verified** (0 failures)<br>**Mutations: 23/23 rejected** |
| **Gate 0 (Static ELF)** | SFPI `-Werror`, `sfpu.py`, `check_reads.py`, `check_stack.py`, `check_tp.py` | `0` SFPU LReg interlock hazards, `0` unguarded NoC reads on **both** BRISC & NCRISC, stack `<= 7,168 B`, `0` banned FP instructions (`fdiv`, `fsqrt`, `fcvt.w.s.*rtz`) | Enforced on every build |
| **Gate 1 (Host Proxy)** | Lockstep C++20 `auturbo_run --proxy-only` | Exact quantized BF16/BFP8/BFP4 + hardware SFPU simulation vs PyTorch FP32 golden (`PCC >= 0.999`) | **6/6 models PASS** |
| **Gate 2 (`ttsim-race`)** | `libttsim.so` with `TTSIM_NOC_RACE=1 TTSIM_NOC_RACE_LIFO=1 TTSIM_NOC_RACE_STEP=1` | Adversarial NoC read-completion reordering + cycle-accurate simulation (`bit_diffs = 0`) | **PASS (`0 bit diffs`)** |
| **Gate 3 (Silicon)** | Blackhole p150b (`/dev/tenstorrent/0`, zero `tt-metal`) | Bit-exact output (`bit_diffs = 0`), `PCC >= 0.999`, deterministic device & E2E latency | **6/6 models PASS (`0 bit diffs`)** |

---

## Quickstart

### Prerequisites

- Python `>= 3.10` with `numpy`, `torch` (`>= 2.4`), `pytest` (optional: `onnx`)
- Tenstorrent SFPI toolchain (`/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++`) and host `g++` (C++20)
- Rust toolchain (`cargo`) for building `verifier/at_verify_rs` (optional for re-proving: `verus`, `cargo-kani`)

### Build the Formal Verifier (`at-verify-rs`)

```bash
python verifier/rust_verify.py --build
```

Run Rust unit tests and machine-check all Verus + Kani formal proofs:

```bash
cargo test --manifest-path verifier/at_verify_rs/Cargo.toml
python verifier/rust_verify.py --prove
```

### Run the Test Suite

```bash
pytest tests/
```

### Compile a PyTorch Model Programmatically

```python
from pathlib import Path
import torch
from auturbo import cmd_compile_graph, run_ttsim_race
from frontend.export_torch import export_pytorch_model

model = MyBatch1Model().eval()
example_input = torch.randn(1, 16, 256)

graph, params = export_pytorch_model(model, example_input, model_name="my_model")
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

### Compile a Static ONNX Model via CLI

```bash
python auturbo.py targets
python auturbo.py compile-onnx model.onnx --target blackhole_p150 --out build/my_onnx --run-sim
```

### Reproduce the Blackhole p150b Benchmarks

```bash
# 1. Compile all 6 canonical models and verify via at-verify-rs + Gate 0
python benchmarks/bench_auturbo.py --mode compile --out build/bench6

# 2. Run real Blackhole p150b silicon check (0 bit diffs) + latency benchmark
python benchmarks/bench_auturbo.py --mode device --skip-compile --out build/bench6

# 3. Run head-to-head tt-nn Traced baseline on identical weights & inputs
python benchmarks/bench_ttnn.py
```

---

## Project Layout

```
tt-auturbo/
├── auturbo.py                    # CLI & programmatic compiler entry point
├── pyproject.toml                # Package metadata & pytest configuration
├── targets/
│   ├── target_spec.py            # Hardware-independent TargetSpec registry
│   └── blackhole_p150/           # Blackhole p150 spec.json + calibrated cost model
├── ir/
│   ├── at_graph.py               # Stage 2 static batch=1 SSA Primitive IR
│   └── at_schedule.py            # Stage 3->4->5 low-level execution IR
├── frontend/
│   ├── export_torch.py           # PyTorch torch.export -> AT-Graph
│   ├── export_onnx.py            # ONNX -> AT-Graph
│   └── fold_fp32.py              # FP32 BatchNorm/LayerNorm/RMSNorm algebraic folding
├── optimizer/
│   ├── scheduler.py              # Stage 3 AT-Turbo fusion & megakernel scheduler
│   ├── placement_dp.py           # Global DP Placement Optimizer (1D/2D/HEIGHT_SHARDED)
│   ├── l1_planner.py             # Unified 1,272 KiB L1 SSA coloring + 8-ch DRAM striping
│   ├── auto_quant.py             # Sensitivity-guided mixed-precision search
│   └── auto_tune.py              # Multi-fidelity offline auto-tuner
├── verifier/
│   ├── at_verify.py              # Stage 4 validator interface (+ Python parity fallback)
│   ├── rust_verify.py            # Bridge to Rust at-verify-rs + Verus/Kani proof runner
│   └── at_verify_rs/             # Single-source-of-truth Rust verifier (Verus + Kani proved)
├── emitter/
│   ├── emit_p150.py              # Stage 5 lockstep firmware/proxy/.ttimg/runner emitter
│   └── sfpu_codegen.py           # Programmable 32-lane hardware SFPU DAG compiler
├── runtime/                      # Bare-metal 5-core RISC-V firmware & zero-tt-metal C++20 host
├── tools/                        # Gate 0 static ELF/NoC/stack/TP/SFPU hazard checkers
├── benchmarks/                   # Canonical 6-model autonomous driving & VLA benchmark suite
├── tests/                        # Production pytest suite (unit, 23 mutations, E2E ttsim-race)
└── docs/                         # Architecture, verification, hardware, target porting, benchmarks
```

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — 5-stage compiler pipeline, 4-engine execution architecture, fusion rules, and memory hierarchy
- [docs/verification.md](docs/verification.md) — Stage 4 Rust + Verus + Kani formal verification and Gate 0–3 methodology
- [docs/hardware-blackhole-p150.md](docs/hardware-blackhole-p150.md) — Blackhole p150b static L1 map, 5-core ABI, and silicon hazard invariants
- [docs/adding-a-target.md](docs/adding-a-target.md) — Porting `tt-auturbo` to new Tenstorrent hardware targets
- [docs/benchmarks.md](docs/benchmarks.md) — Full benchmark methodology, model definitions, and silicon performance analysis

---

## License & Attribution

Licensed under the **Apache License 2.0**. See [NOTICE](NOTICE) for third-party Apache-2.0 Blackhole hardware headers and static verification utilities adapted from `tt-lab`.
