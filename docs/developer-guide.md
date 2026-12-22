# Developer Guide

This guide covers local setup, everyday development commands, programmatic APIs, generated build artifacts, and common debugging workflows for `tt-auturbo`.

---

## Repository Map

| Directory | Purpose | Key Entry Points |
|---|---|---|
| `targets/` | Hardware specifications and calibrated cycle cost models | `targets/target_spec.py`, `targets/blackhole_p150/spec.json`, `cost_model.py` |
| `ir/` | Hardware-agnostic `ATGraph` / `ATGraphV2`, distributed `DistLayout`, lazy `ParamStore`, and `ATSchedule` IRs | `ir/at_graph.py`, `ir/regions.py`, `ir/layout.py`, `ir/param_store.py`, `ir/at_schedule.py` |
| `frontend/` | PyTorch/ONNX ingestion, FP32 folding, static loop LICM, and host/device partitioning | `frontend/export_torch.py`, `export_onnx.py`, `fold_fp32.py`, `loop_opt.py`, `partition_host_device.py` |
| `compiler/` | Multi-stage `ATGraphV2` orchestrator (`StageRegion`, `StaticLoopOp`, `StateSlot`, `ParamStore` streaming) | `compiler/multistage.py` |
| `optimizer/` | Fusion, Global DP placement, Zero-Tile-0 collectives/2D-SUMMA, spatial halo fusion, 4-Zone/Tier-3 planner, Hungarian DRAM mapping, BFP2/`H_16`/sparsity/SVD/cache passes, 4-tier superoptimizer | `optimizer/scheduler.py`, `superopt.py`, `tier3_planner.py`, `hadamard_bfp2.py`, `block_sparsity.py`, `temporal_cache.py`, `collective_planner.py`, `spatial_fusion.py`, `dram_mapper.py`, `auto_quant.py` |
| `verifier/` | Stage 4 formal schedule verifier (Rust `at-verify-rs` proved by Verus & Kani) | `verifier/at_verify.py`, `rust_verify.py`, `verifier/at_verify_rs/` |
| `emitter/` | 32-lane hardware SFPU DAG compiler and Blackhole lockstep emitter | `emitter/sfpu_codegen.py`, `emitter/emit_p150.py` |
| `runtime/` | Bare-metal 5-core RISC-V firmware (`BRISC`/`NCRISC`/`TRISC0..2`) and C++20 host runtime | `runtime/brisc_auturbo.cpp`, `ncrisc_auturbo.cpp`, `trisc_auturbo.cpp`, `auturbo_device.cpp` |
| `tools/` | Gate 0 static ELF checkers (SFPU interlocks, NoC read guards, stack, TP) | `tools/sfpu.py`, `check_reads.py`, `check_stack.py`, `check_tp.py` |
| `benchmarks/` | Reproducible 5-model benchmark suite (`tt-auturbo` vs `tt-nn` Traced) | `benchmarks/models.py`, `bench_auturbo.py`, `bench_ttnn.py` |
| `tests/` | Unit, planted-bug mutation, and end-to-end `ttsim-race` test suite | `tests/test_*.py` |

---

## 1. Environment Setup

### Python Dependencies

```bash
pip install -e ".[dev,onnx]"
```

### Build the Stage 4 Rust Formal Verifier

```bash
python verifier/rust_verify.py --build
```

This compiles `verifier/at_verify_rs/target/release/at-verify-rs`. `verifier/at_verify.py` automatically invokes this binary whenever it exists, falling back to `verify_schedule_python` only if the release binary is absent.

### Toolchain Paths

Paths to the SFPI RISC-V compiler (`riscv-tt-elf-g++`) and `ttsim-race` (`libttsim.so`) are read from `targets/blackhole_p150/spec.json` (`toolchain` section). To point to custom locations on your machine, edit `targets/blackhole_p150/spec.json` or override in a local `TargetSpec`.

---

## 2. Everyday Developer Commands

| Task | Command |
|---|---|
| List registered targets | `python auturbo.py targets` |
| Run full Python test suite (260+ tests incl. 17 `ttsim-race` & real-model compile builds) | `pytest tests/` |
| Run fast unit + 99 mutation tests only (~6 s) | `pytest tests/ --ignore=tests/test_e2e_ttsim.py --ignore=tests/test_m4_turbo_ttsim.py --ignore=tests/test_tier3_stream_ttsim.py --ignore=tests/test_real_models_compile.py` |
| Run Rust verification kernel unit tests (21 tests) | `cargo test --manifest-path verifier/at_verify_rs/Cargo.toml` |
| Re-run Verus (345 Z3 proofs) + Kani (39 CBMC harnesses) | `python verifier/rust_verify.py --prove` |
| Audit all 5 real production models (`meta`-traced, `< 500 MiB` RSS) | `python tools/real_model_audit.py --suite real5` |
| Benchmark real full-resolution `YOLOX-S 640×640` & `METEOR 2 648×1152` | `python benchmarks/bench_real_models.py --stack auturbo --mode device` |
| Manually verify a saved schedule JSON (`~6 ms`) | `verifier/at_verify_rs/target/release/at-verify-rs --spec targets/blackhole_p150/spec.json --schedule build/m/m.atschedule.json --graph build/m/m.atgraph.json` |
| Compile all 5 benchmark models (CPU only) | `python benchmarks/bench_auturbo.py --mode compile --out build/bench5` |
| Run Gate 2 `ttsim-race` on vision/BEV benchmarks | `python benchmarks/bench_auturbo.py --models yolox bevformer meteor2 --mode sim --out build/bench5` |

---

## 3. Programmatic Python API

### Basic Compilation Flow

```python
from pathlib import Path
import numpy as np
import torch
from auturbo import cmd_compile_graph, run_ttsim_race
from frontend.export_torch import export_pytorch_model

model = MyModel().eval()
x = torch.randn(1, 16, 256, dtype=torch.float32)

# Stage 1-2: Export + FP32 algebraic folding (verified against eager PyTorch)
graph, params = export_pytorch_model(model, x, model_name="my_model")

# Stage 3-5: Schedule -> AT-Verify (Rust/Verus/Kani) -> Emit + Gate 0 ELF checks
arts = cmd_compile_graph(
    graph,
    params,
    target_id="blackhole_p150",
    out_dir=Path("build/my_model"),
    weight_format="BFP8",  # BF16 | BFP8 | BFP4
    fidelity=2,            # 1 (LoFi) .. 4 (HiFi4)
    max_tiles=None,        # defaults to up to 120 active tiles
)

# Gate 2: Adversarial NoC race simulation (asserts 0 bit diffs vs host proxy)
run_ttsim_race(
    arts["host_bin"],
    arts["ttimg"],
    arts["spec"].toolchain["ttsim_default_path"],
)
```

### Using Split-Half RoPE in PyTorch Models

Import the `tt_auturbo_rope` custom operator so `torch.export` lowers RoPE cleanly to Blackhole's 2D hardware Dual-RoPE engine:

```python
from frontend.export_torch import tt_auturbo_rope

q = tt_auturbo_rope(self.wq(x), num_heads=8, head_dim=64, theta=10000.0)
k = tt_auturbo_rope(self.wk(x), num_heads=2, head_dim=64, theta=10000.0)
```

### Offline Mixed-Precision Auto-Tuning (No Silicon Required)

```python
from optimizer.auto_tune import autotune_offline
from targets.target_spec import get_target

winner = autotune_offline(
    graph,
    params,
    spec=get_target("blackhole_p150"),
    calib_input=x.numpy(),
    golden_output=golden.numpy(),
    out_root=Path("build/my_model_tuned"),
    target_pcc=0.999,
)
print(winner.tag, winner.proxy_pcc, winner.sim_us, winner.host_bin)
```

---

## 4. Inspecting Generated Artifacts

Every compilation into `out_dir` emits a complete, self-contained set of auditable files:

| File | Description |
|---|---|
| `<model>.atgraph.json` | Stage 2 normalized SSA primitive graph + FP32 fold error metrics |
| `<model>.atschedule.json` | Stage 3 low-level schedule (L1 regions, DRAM shards, NoC transfers, TRISC dispatches, barriers) |
| `model_schedule_gen.h` | Compact C++20 `AtLayerDesc[]` table and closed-form `at_tile_shard` / `at_dram_shard` helpers |
| `kernels_auturbo_gen.sfpu` | Model-specialized 32-lane hardware SFPU fragments (verified by `tools/sfpu.py`) |
| `sfpu_host_proxy_gen.h` | Bit-exact C++ host SFPU evaluators matching TRISC1 hardware bit-for-bit |
| `brisc_auturbo.elf`, `ncrisc_auturbo.elf`, `trisc{0,1,2}_auturbo.elf` | Compiled 5-core RISC-V firmware ELFs |
| `*.readcheck`, `*.stackcheck`, `*.tpcheck` | Gate 0 static safety verification logs |
| `<model>.ttimg` | SHA-256 packed binary weight & auxiliary table image |
| `auturbo_run` | Standalone zero-`tt-metal` C++20 host runner |

### Useful `auturbo_run` Flags

```bash
# Gate 1 only (fast CPU quantized proxy vs PyTorch FP32 golden)
./build/my_model/auturbo_run --weights build/my_model/my_model.ttimg \
  --input input.f32 --golden golden.f32 --proxy-only --pcc-min 0.999

# Gate 2 adversarial ttsim-race simulation + per-layer cycle breakdown
TTSIM_NOC_RACE=1 TTSIM_NOC_RACE_LIFO=1 TTSIM_NOC_RACE_STEP=1 \
  ./build/my_model/auturbo_run --weights build/my_model/my_model.ttimg \
  --sim /path/to/libttsim.so --check --profile --input input.f32 --golden golden.f32

# Gate 3 real Blackhole p150b silicon check + benchmark
./build/my_model/auturbo_run --weights build/my_model/my_model.ttimg \
  --device --check --profile --bench 100 --input input.f32 --golden golden.f32
```

---

## 5. Debugging Checklist

- **Unsupported PyTorch op during Stage 1 (`NotImplementedError`)**:
  1. Check `frontend/export_torch.py` to see if the op can be expressed via existing `SUPPORTED_OPS` in `ir/at_graph.py` or algebraically folded in `frontend/fold_fp32.py`.
  2. For a new elementwise activation or scalar op, add an AST node in `emitter/sfpu_codegen.py` (`SfpuExpr`, `_SfpuEmitter`, `_HostBitExactEmitter`, `eval_sfpu_expr_np`) and register it in `_UNARY_SFPU_OPS` in `optimizer/scheduler.py` — no hand-written firmware changes are needed.
- **Stage 4 `at-verify-rs` rejects a schedule**:
  Inspect the printed `[L1..L4 <RULE>]` message and `<model>.atschedule.json`. Never bypass Stage 4 — fix the root cause in `optimizer/scheduler.py`, `optimizer/l1_planner.py`, or `optimizer/placement_dp.py`.
- **`bit_diffs > 0` in Gate 2 `ttsim-race`**:
  1. Run with `--proxy-only --golden golden.f32` first to isolate whether the bug is in the host proxy (`PCC` drops) or in the RISC-V firmware (proxy `PCC >= 0.999`, device diverges).
  2. Test with `--max-tiles 1` vs `--max-tiles 4` to isolate single-tile math vs cross-tile NoC/barrier issues.
  3. Always verify `bit_diffs = 0` in `ttsim-race` before running on physical silicon.
- **Unified L1 arena overflow (`MemoryError`)**:
  Inspect `l1_regions` in `<model>.atschedule.json` (or probe peak scratch bytes). If weights exceed L1, `l1_planner.py` spills them to 8-channel DRAM automatically; an L1 overflow only occurs when simultaneous live FP32 activation tensors + scratch buffers exceed `1,272 KiB` per tile.

---

## See Also

- [Architecture](architecture.md)
- [Formal Verification](verification.md)
- [Blackhole p150 Hardware Guide](hardware-blackhole-p150.md)
- [Adding a Hardware Target](adding-a-target.md)
- [Benchmarks](benchmarks.md)
