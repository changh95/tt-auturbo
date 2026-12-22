# Architecture

`tt-auturbo` is an offline compiler and bare-metal runtime specialized for **single-chip, `batch=1`, static-shape, minimum-latency** edge AI inference on Tenstorrent accelerators. Fixing batch size and tensor shapes at compile time eliminates runtime memory allocation, framework host-dispatch loops, and generic multi-chip collectives, allowing the entire network to execute as one persistent megakernel across all 5 RISC-V cores per Tensix tile.

## Key Source Files

| Stage | Module(s) | Primary Entry Function(s) |
|---|---|---|
| Stage 1 (Frontend & Folding) | `frontend/export_torch.py`, `export_onnx.py`, `fold_fp32.py` | `export_pytorch_model`, `export_onnx_model`, `fold_norm_into_linear`, `fold_batchnorm_and_lower_conv2d` |
| Stage 2 (`AT-Graph` IR) | `ir/at_graph.py` | `ATGraph`, `OpNode`, `TensorDesc`, `SUPPORTED_OPS` |
| Stage 3 (`AT-Turbo` Optimizer) | `optimizer/scheduler.py`, `placement_dp.py`, `l1_planner.py`, `auto_quant.py`, `auto_tune.py` | `schedule_graph`, `solve_global_placements`, `allocate_ssa_scratch`, `plan_weights_and_handoff` |
| Stage 4 (`AT-Verify` Gate) | `verifier/at_verify.py`, `rust_verify.py`, `verifier/at_verify_rs/src/` | `verify_schedule`, `verify_core_schedule` |
| Stage 5 (`AT-Emit` Codegen) | `emitter/emit_p150.py`, `sfpu_codegen.py` | `emit_and_build_p150`, `compile_model_sfpu_library`, `pack_weights_ttimg` |

---

## Five-Stage Compilation Pipeline

### Stage 1: Frontend Ingestion and FP32 Algebraic Folding (`frontend/`)

- **PyTorch (`frontend/export_torch.py`)**: Captures static `batch=1` graphs via `torch.export`, converting 4D NCHW vision activations `[1, C, H, W]` into contiguous NHWC `[1, H*W, C]` rows on Tensix, canonicalizing `Mul(GELU/SiLU(g), u)` into `GeGLU`/`SwiGLU`, tracking 4D head views for `F.scaled_dot_product_attention` and `BatchedMatMul`, and lowering N-way `torch.cat` into chained binary `Concat` ops.
- **ONNX (`frontend/export_onnx.py`)**: Ingests static `batch=1` ONNX graphs with shape inference, `Identity`/`Constant` folding, and decomposed GELU-tanh pattern fusion.
- **Pre-Quantization FP32 Folding (`frontend/fold_fp32.py`)**:
  - Folds `BatchNorm2d` affine parameters and running statistics into upstream `Conv2d` weights and biases in FP64 -> FP32 (zero runtime BatchNorm cost).
  - Lowers `1×1` stride-1 `Conv2d` directly into `Linear`, and general `k×k` `Conv2d` into `Im2Col + Linear`.
  - Folds `LayerNorm` / `RMSNorm` affine `weight` and `bias` into downstream `Linear` consumer weights and biases in FP32.
  - Evaluates the folded `ATGraph` in FP32 and asserts numerical parity against eager PyTorch (`max_abs_diff <= 1e-4`).

### Stage 2: `AT-Graph` IR (`ir/at_graph.py`)

A hardware-agnostic, topologically sorted SSA tensor graph containing static `TensorDesc` shapes and normalized primitive `OpNode` operations. No chip constants appear in `AT-Graph`.

### Stage 3: `AT-Turbo` Optimizer (`optimizer/`)

Consumes `(ATGraph, TargetSpec)` and produces an untrusted candidate `ATSchedule`:

1. **General SSA Fusion (`optimizer/scheduler.py`)**:
   - **Vertical unary SFPU chains**: Greedily fuses arbitrary single-consumer chains of unary/scalar ops (`ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `HardSwish`, `Sigmoid`, `Abs`, `Neg`, `Clamp`, `Scale`, `AddConst`) plus optional residual `Add` (enforcing SSA dominance on the residual operand).
   - **Dual-DST binary gated fusion**: Fuses arbitrary `F(chain_a(Linear(x, W_a)), chain_b(Linear(x, W_b))) + post_chain + residual` into one dual-DST `STRIP_MM` step evaluated in TRISC1's 32-lane hardware SFPU.
   - **Horizontal fanout fusion**: Merges up to 4 sibling `Linear` steps sharing the same input (e.g., `Q/K/V`, CSP split branches, multi-head outputs) and pairs sibling `RoPE` steps (`Q+K`) into single steps.
   - **Post-fusion Norm folding**: Folds single-consumer `LayerNorm`/`RMSNorm` steps into the following `LINEAR_FUSED` pre-norm stage.
   - **Homogeneous FPU bias folding**: Augments biased `Linear` weights with bias in column `k_logical` (paired with exact BF16 `1.0` in `x_tiled`), placing bias as the sole non-zero entry in its 16-column BFP8 face (exact BF16 precision) while enabling 32-lane hardware SFPU activations and zero-copy passthrough gathers on biased layers.
   - **Direct `IM2COL -> x_tiled` and `out_to_xtiled` handoffs**: Streams `Im2Col`, `Norm`, `Linear`, and FPU `FlashAttention` outputs directly into packed BF16 `x_tiled` format, eliminating redundant FP32 materialization and packing barriers.
2. **Global DP Placement Optimizer (`optimizer/placement_dp.py`)**:
   - Solves per-step placements across `WIDTH_SHARDED (1 × N_G)`, `BLOCK_2D (M_G × N_G)` (with `>= 8` rows per group matching Blackhole's 8-row SrcB granularity), and zero-NoC `HEIGHT_SHARDED (P × 1)` using the silicon-calibrated cost model (`targets/blackhole_p150/cost_model.py`).
3. **Unified L1 Arena and 8-Channel DRAM Planner (`optimizer/l1_planner.py`)**:
   - Performs SSA lifetime interval coloring inside the `1,272 KiB` per-tile data arena `[0x030000, 0x16E000)`.
   - Pins hot weights in L1 by reuse priority; when total weights exceed remaining L1 capacity, reserves pairwise-disjoint `dram_ping_a` and `dram_ping_b` double-buffers and stripes spilled layers across all 8 GDDR6 channels with closed-form `O(1)` per-tile offsets.

### Stage 4: `AT-Verify` Formal Translation Validation (`verifier/`)

Validates every `ATSchedule` before code emission via the native Rust `at-verify-rs` binary (`~6 ms`), formally verified by Verus and Kani. See [verification.md](verification.md).

### Stage 5: `AT-Emit` Lockstep Codegen (`emitter/`)

Generates four synchronized artifacts from the verified `ATSchedule`:

1. **5-Core Bare-Metal Firmware**: `model_schedule_gen.h` (closed-form `at_tile_shard` / `at_dram_shard`, zero per-tile lookup tables in BRISC `.rodata`), deduplicated model-specialized `kernels_auturbo_gen.sfpu`, and compiled RISC-V ELFs for `BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, and `TRISC2`.
2. **Bit-Exact Host Device Proxy**: `auturbo_main.cpp` mirrors the flat `1.5 MiB` L1 layout, exact `tt_matvec` FPU phase accumulation, and `q4_sfpu_mad`/`q4_sfpu_mul` hardware SFPU evaluators for bit-for-bit `--check` verification.
3. **Packed Weight Image (`.ttimg` v2)**: SHA-256 checksummed binary image storing BF16/BFP8/BFP4 16-row hardware strips (chunked into `<= 256`-`k_tile` sub-strips for `K > 4096`), FP32 biases, and deduplicated RoPE tables.
4. **Zero-`tt-metal` Standalone Host Runner (`auturbo_run`)**: Direct `/dev/tenstorrent/0` KMD ioctl + 2 MiB pinned Host DMA buffer (`--device`), adversarial `ttsim-race` runner (`--sim`), accuracy verifier (`--check`, `--golden`), per-layer profiler (`--profile`), and latency benchmarker (`--bench N`).

---

## Four-Engine Orthogonal Execution Model

| Engine | Core Ownership | Covered Operations |
|---|---|---|
| **FPU Contraction Engine** | `TRISC0/1/2` + `BRISC` | `Linear`, `Conv2d` (via `Im2Col`), `BatchedMatMul`, dual-DST gated `Linear`, `Q@K^T` and `P@V` (`BM=64` row chunks, `<= 256`-`k_tile` BFP sub-strips) |
| **32-Lane SFPU DAG Engine** | `TRISC1` (`emitter/sfpu_codegen.py`) | Arbitrary unary chains, dual-DST binary gates, exact IEEE-754 `SiLU`/`Sigmoid`, `sfpshft2` row-max/row-sum Softmax reductions |
| **Reduction / Norm / Attention** | `BRISC` + `TRISC0/1/2` | `LayerNorm`, `RMSNorm`, 2D Dual-RoPE, 2-pass local-SRAM and tiled FPU+SFPU `FlashAttention` (MHA/GQA/MQA, BiDir/Causal) |
| **Data Movement & DRAM Streaming** | `BRISC` (NoC0) + `NCRISC` (NoC1) | 2D coalesced `IM2COL -> x_tiled`, `CONCAT_C`, zero-BAR0 Host DMA, asynchronous 8-channel GDDR6 ping-pong + inter-layer prefetch |
