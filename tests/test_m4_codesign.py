# SPDX-License-Identifier: Apache-2.0
"""Milestone M4 (v1.0) Algorithm-Hardware Co-Design Unit & Verifier Integration Tests.

Validates:
  1. Block-16 Walsh-Hadamard (H_16) orthogonality, algebraic invariance, exact
     80 B/face Blackhole BFP2 packing/unpacking, outlier PCC improvement via H_16,
     Hessian-weighted block-16 GPTQ, NF4 SFPLUTFP32 LUT, and Stage 4 at-verify-rs
     acceptance of Bfp2WeightPack.to_verifier_dict().
  2. Physical 16x16 face block-sparsity exact sparsity, sorted unique indices,
     1/(1-s) compression & MAC speedup, Stage 4 at-verify-rs acceptance, and
     tile-aligned truncated SVD factorization + profitability gating.
  3. Cross-frame TemporalDeltaPlanner (>3x compute reduction on >70% static frames
     with PCC > 0.999 + static batch=1 Gather-Compute-Scatter ATGraph) and
     DiffusionCachePlanner (order-0 & order-1 Taylor ODE caching ~2x speedup with
     PCC > 0.995 + StaticLoopOp integration).
  4. Sensitivity-ranked auto_quantize_mixed_precision (>= 1.6x compression vs BFP8
     with guaranteed measured_pcc >= target_pcc, L1-pinning gains, Conv2d+Linear
     support, and BFP2 option).
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend.export_torch import export_pytorch_model
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.regions import IOSpec, StageRegion, StaticLoopOp
from optimizer.auto_quant import apply_precision_hints, auto_quantize_mixed_precision
from optimizer.block_sparsity import factorize_svd_linear, prune_16x16_blocks
from optimizer.hadamard_bfp2 import (
    BFP2_DATA_FORMAT,
    BFP2_FACE_BYTES,
    NF4_CODEBOOK,
    apply_block16_hadamard,
    dequantize_bfp2_face,
    hadamard_16,
    quantize_bfp2_face,
    quantize_bfp2_matrix,
    quantize_nf4_lut,
)
from optimizer.scheduler import schedule_graph
from optimizer.temporal_cache import DiffusionCachePlanner, TemporalDeltaPlanner
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 0.0 else 1.0


def _build_base_schedule_for_verifier():
    """Build a small valid Blackhole p150 schedule to attach Stage 4 M4 specs onto."""
    torch.manual_seed(401)
    spec = get_target("blackhole_p150")
    model = nn.Sequential(nn.Linear(64, 128, bias=False), nn.SiLU(), nn.Linear(128, 64, bias=False)).eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="m4_verifier_harness")
    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    return spec, graph, sched


# =============================================================================
# 1. Hadamard H_16 + Exact Blackhole BFP2 + GPTQ + NF4 LUT + Stage 4 Verifier
# =============================================================================


def test_hadamard_16_orthogonality_and_algebraic_invariance() -> None:
    """H_16 is symmetric orthonormal with |det| == 1 and preserves W @ X identically."""
    h = hadamard_16()
    assert h.shape == (16, 16)
    assert h.dtype == np.float32
    assert float(np.max(np.abs(h @ h.T - np.eye(16, dtype=np.float32)))) < 1e-6
    assert float(np.max(np.abs(h - h.T))) < 1e-6
    assert abs(abs(float(np.linalg.det(h.astype(np.float64)))) - 1.0) < 1e-6

    rng = np.random.default_rng(7)
    # Test both multiple-of-16 and non-multiple-of-16 contraction dimensions.
    for n, k, m in [(32, 64, 16), (24, 50, 12)]:
        w = rng.standard_normal((n, k)).astype(np.float32)
        x = rng.standard_normal((k, m)).astype(np.float32)
        ref = w @ x
        w_rot = apply_block16_hadamard(w, axis=-1)
        x_rot = apply_block16_hadamard(x, axis=0)
        assert w_rot.shape[1] % 16 == 0
        assert x_rot.shape[0] == w_rot.shape[1]
        got = w_rot @ x_rot
        assert float(np.max(np.abs(got - ref))) < 1e-4


def test_bfp2_exact_80b_face_packing_and_roundtrip() -> None:
    """BFP2 face encodes to exact 80 B (16 B exp + 64 B 2-bit datums) with exact ternary roundtrip."""
    # Exact representable ternary rows with varying power-of-two shared exponents.
    exps = np.array([2.0 ** (r - 8) for r in range(16)], dtype=np.float32)
    rng = np.random.default_rng(11)
    signs = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(16, 16))
    face = signs * exps[:, None]
    face[0, :] = 0.0  # Explicit all-zero row check.

    blob = quantize_bfp2_face(face)
    assert isinstance(blob, bytes)
    assert len(blob) == BFP2_FACE_BYTES == 80

    recon = dequantize_bfp2_face(blob)
    assert recon.shape == (16, 16)
    assert recon.dtype == np.float32
    assert float(np.max(np.abs(recon - face))) == 0.0


def test_hadamard_improves_bfp2_outlier_quantization_pcc_and_gptq() -> None:
    """Block-16 H_16 rotation dramatically improves BFP2 PCC on outlier-heavy weights."""
    rng = np.random.default_rng(42)
    n, k = 128, 256
    w = rng.standard_normal((n, k)).astype(np.float32)
    # Inject ~5.5-sigma channel outliers into 1 column per 16-datum block (comparable energy to normal weights).
    for blk in range(k // 16):
        w[:, blk * 16] += rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n) * 5.5

    x = rng.standard_normal((32, k)).astype(np.float32)
    y_ref = x @ w.T

    pack_plain = quantize_bfp2_matrix(w, use_hadamard=False)
    pack_h16 = quantize_bfp2_matrix(w, use_hadamard=True)

    # Exact Blackhole compression invariants: 0.3125 B/param, 6.4x vs BF16, 3.4x vs BFP8.
    assert pack_h16.strip_bytes == (pack_h16.k_padded // 16) * 80
    assert abs(pack_h16.bytes_per_param - 0.3125) < 1e-9
    assert abs(pack_h16.compression_vs_bf16 - 6.4) < 1e-6
    assert abs(pack_h16.compression_vs_bfp8 - 3.4) < 1e-6
    assert pack_h16.hadamard_block_dim == 16
    assert pack_plain.hadamard_block_dim == 0

    # Verify rotated execution matmul matches dequantized matmul identically.
    y_h16_exec = pack_h16.matmul(x)
    y_h16_deq = x @ pack_h16.dequantize().T
    assert float(np.max(np.abs(y_h16_exec - y_h16_deq))) < 1e-3

    pcc_plain_w = _pcc(pack_plain.dequantize(), w)
    pcc_h16_w = _pcc(pack_h16.dequantize(), w)
    pcc_plain = _pcc(pack_plain.matmul(x), y_ref)
    pcc_h16 = _pcc(y_h16_exec, y_ref)
    assert pcc_h16_w > pcc_plain_w + 0.05, f"Expected H_16 weight PCC ({pcc_h16_w:.4f}) >> plain ({pcc_plain_w:.4f})"
    assert pcc_h16 > pcc_plain + 0.05, f"Expected H_16 output PCC ({pcc_h16:.4f}) >> plain ({pcc_plain:.4f})"
    assert pcc_h16 > 0.91

    # Verify diagonal GPTQ compensation with non-uniform channel Hessian curvature.
    h_diag = np.ones(k, dtype=np.float32)
    h_diag[0::16] = 25.0
    h_diag[1::16] = 10.0
    x_weighted = rng.standard_normal((64, k)).astype(np.float32) * np.sqrt(h_diag)[None, :]
    y_w_ref = x_weighted @ w.T

    pack_gptq = quantize_bfp2_matrix(w, use_hadamard=True, use_gptq_diag=True, hessian_diag=h_diag)
    mse_h16 = float(np.mean((pack_h16.matmul(x_weighted) - y_w_ref) ** 2))
    mse_gptq = float(np.mean((pack_gptq.matmul(x_weighted) - y_w_ref) ** 2))
    assert mse_gptq <= mse_h16 * 1.02
    assert _pcc(pack_gptq.matmul(x_weighted), y_w_ref) > 0.92


def test_nf4_lut_sfplutfp32_packing_and_accuracy() -> None:
    """NF4 16-entry codebook maps cleanly onto Blackhole SFPLUTFP32 with high Gaussian PCC."""
    rng = np.random.default_rng(19)
    w = rng.standard_normal((64, 128)).astype(np.float32)
    pack = quantize_nf4_lut(w, group_size=16)

    assert len(pack.sfplutfp32_table()) == 16
    assert np.allclose(pack.codebook, NF4_CODEBOOK)
    assert pack.compression_vs_bf16 > 3.0

    recon = pack.dequantize()
    assert recon.shape == w.shape
    assert _pcc(recon, w) > 0.992


def test_bfp2_weight_pack_accepted_by_stage4_verifier_rs_and_py() -> None:
    """Bfp2WeightPack.to_verifier_dict() is accepted by both Stage 4 at-verify-rs and Python."""
    spec, graph, base_sched = _build_base_schedule_for_verifier()
    rng = np.random.default_rng(23)
    w = rng.standard_normal((96, 200)).astype(np.float32)  # Non-tile-aligned dims exercise padding.
    pack_h16 = quantize_bfp2_matrix(w, use_hadamard=True)
    pack_no_h16 = quantize_bfp2_matrix(w, use_hadamard=False)

    d_h16 = pack_h16.to_verifier_dict(layer_name="m4_bfp2_h16")
    d_plain = pack_no_h16.to_verifier_dict(layer_name="m4_bfp2_plain")
    assert d_h16["weight_fmt"] == BFP2_DATA_FORMAT == 15
    assert d_h16["hadamard_block_dim"] == 16
    assert d_plain["hadamard_block_dim"] == 0
    assert d_h16["k_tiles"] % 4 == 0 and d_h16["k_tiles"] >= 4
    assert d_h16["strip_bytes"] == d_h16["k_tiles"] * 80

    sched = copy.deepcopy(base_sched)
    sched.summary["bfp2_sparse_specs"] = [d_h16, d_plain]

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule(sched, spec, graph, prefer_rust=False)
    assert v_rs.engine.startswith("at-verify-rs"), f"Expected native Rust verifier, got {v_rs.engine}"
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()


# =============================================================================
# 2. Physical 16x16 Face Block-Sparsity + Tile-Aligned Truncated SVD
# =============================================================================


def test_prune_16x16_blocks_sparsity_speedup_and_stage4_verifier() -> None:
    """Physical 16x16 block pruning hits exact sparsity, sorted unique indices, and Stage 4 acceptance."""
    rng = np.random.default_rng(31)
    # Construct structured block-energy matrix: half of the 16x16 faces are dominant, half are near-zero.
    n_strips, k_tiles = 4, 8
    faces = np.zeros((n_strips, k_tiles, 16, 16), dtype=np.float32)
    for s in range(n_strips):
        for kt in range(k_tiles):
            scale = 2.0 if ((s + kt) % 2 == 0) else 0.01
            faces[s, kt] = rng.standard_normal((16, 16)).astype(np.float32) * scale
    w = faces.transpose(0, 2, 1, 3).reshape(n_strips * 16, k_tiles * 16)

    sparse = prune_16x16_blocks(w, target_sparsity=0.5, min_keep_blocks=1, weight_fmt="BFP2")
    assert sparse.total_blocks == n_strips * k_tiles == 32
    assert sparse.active_blocks == 16
    assert abs(sparse.actual_sparsity - 0.5) < 1e-9
    assert abs(sparse.compression_ratio - 2.0) < 1e-9
    assert abs(sparse.mac_speedup - 2.0) < 1e-9

    # Global and per-strip active block indices must be strictly increasing and unique.
    assert sparse.active_block_indices == sorted(set(sparse.active_block_indices))
    assert len(sparse.active_block_indices) == sparse.active_blocks
    for strip_idxs in sparse.per_strip_active_indices:
        assert len(strip_idxs) >= 1
        assert strip_idxs == sorted(set(strip_idxs))
        assert all(0 <= idx < sparse.k_tiles for idx in strip_idxs)

    # Sparse matmul matches dense dequantized matmul identically and preserves >0.999 PCC.
    w_dense = sparse.dequantize_dense()
    x = rng.standard_normal((16, w.shape[1])).astype(np.float32)
    assert float(np.max(np.abs(sparse.matmul(x) - (x @ w_dense.T)))) < 1e-4
    assert _pcc(sparse.matmul(x), x @ w.T) > 0.9995

    # Stage 4 at-verify-rs accepts BOTH matrix-wide and per-strip Bfp2SparseSpec dicts.
    spec, graph, base_sched = _build_base_schedule_for_verifier()
    sched = copy.deepcopy(base_sched)
    specs = [sparse.to_verifier_dict(layer_name="m4_sparse_global", weight_fmt="BFP2", hadamard_block_dim=16)]
    specs.extend(sparse.to_strip_verifier_dicts(layer_name="m4_sparse", weight_fmt="BFP8", hadamard_block_dim=0))
    sched.summary["bfp2_sparse_specs"] = specs

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule(sched, spec, graph, prefer_rust=False)
    assert v_rs.engine.startswith("at-verify-rs"), f"Expected native Rust verifier, got {v_rs.engine}"
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_factorize_svd_linear_accuracy_tile_alignment_and_gating() -> None:
    """Truncated SVD chooses tile-aligned rank meeting max_rel_error and rejects unprofitable full-rank."""
    rng = np.random.default_rng(53)
    n, k = 256, 256
    # Low-rank matrix of intrinsic rank 24 + tiny noise -> should choose r=32 (aligned to 16).
    u_true = rng.standard_normal((n, 24)).astype(np.float32)
    v_true = rng.standard_normal((24, k)).astype(np.float32)
    w_lowrank = (u_true @ v_true) + rng.standard_normal((n, k)).astype(np.float32) * 0.05

    fac = factorize_svd_linear(w_lowrank, max_rel_error=0.05)
    assert fac is not None
    assert fac.rank == 32
    assert fac.rank % 16 == 0
    assert fac.u_factor.shape == (n, 32)
    assert fac.v_factor.shape == (32, k)
    assert fac.rel_error <= 0.05
    assert fac.factored_params == k * 32 + 32 * n
    assert fac.factored_params < 0.85 * (k * n)
    assert abs(fac.byte_reduction_ratio - 4.0) < 1e-6
    assert abs(fac.flop_reduction_ratio - 4.0) < 1e-6
    assert abs(fac.flop_savings_fraction - 0.75) < 1e-6

    x = rng.standard_normal((16, k)).astype(np.float32)
    assert float(np.max(np.abs(fac.matmul(x) - (x @ fac.reconstruct().T)))) < 1e-3
    assert _pcc(fac.matmul(x), x @ w_lowrank.T) > 0.998

    # Full-rank isotropic Gaussian matrix cannot satisfy max_rel_error=0.05 with < 0.85 cost -> None.
    w_full = rng.standard_normal((128, 128)).astype(np.float32)
    assert factorize_svd_linear(w_full, max_rel_error=0.05) is None

    # Explicit rank exceeding the 0.85 cost threshold -> None.
    assert factorize_svd_linear(w_lowrank, rank=112) is None


# =============================================================================
# 3. Cross-Frame Temporal Delta Patch Caching & Diffusion Taylor Caching
# =============================================================================


def test_temporal_delta_planner_speedup_pcc_and_static_graph() -> None:
    """70%+ static frame delivers >3x compute reduction with PCC > 0.999 and valid static ATGraph."""
    rng = np.random.default_rng(71)
    n_tokens, d_in, d_out = 256, 64, 64
    prev_tokens = rng.standard_normal((n_tokens, d_in)).astype(np.float32)
    curr_tokens = prev_tokens.copy()

    # Keep 75% of tokens static (sub-threshold sensor noise) and update 25% dynamic foreground tokens.
    static_mask = np.ones(n_tokens, dtype=bool)
    dynamic_ids = np.arange(0, n_tokens, 4)  # 64 / 256 = 25% active -> 75% hit rate -> 4.0x speedup.
    static_mask[dynamic_ids] = False
    curr_tokens[static_mask] += rng.uniform(-1e-4, 1e-4, size=(int(np.sum(static_mask)), d_in)).astype(np.float32)
    curr_tokens[dynamic_ids] += rng.standard_normal((dynamic_ids.size, d_in)).astype(np.float32) * 1.5

    w_proj = rng.standard_normal((d_out, d_in)).astype(np.float32) * (1.0 / np.sqrt(d_in))

    def token_mlp(tokens: np.ndarray) -> np.ndarray:
        return np.tanh(tokens @ w_proj.T).astype(np.float32)

    prev_out = token_mlp(prev_tokens)
    exact_curr_out = token_mlp(curr_tokens)

    planner = TemporalDeltaPlanner(eps=5e-3)
    recon_out, delta = planner.reconstruct(prev_tokens, curr_tokens, prev_out, token_mlp)

    assert delta.cache_hit_rate >= 0.70
    assert delta.compute_speedup > 3.0
    assert np.array_equal(delta.active_indices, dynamic_ids)
    assert recon_out.shape == exact_curr_out.shape
    assert _pcc(recon_out, exact_curr_out) > 0.9999

    # Static batch=1 Gather-Compute-Scatter ATGraph for fixed top-K_dyn=64 dynamic budget.
    static_plan = planner.plan_static_gather_scatter_graph(
        num_tokens=n_tokens,
        feature_dim=d_in,
        k_dyn=64,
        out_dim=d_out,
        dtype="BF16",
    )
    static_plan.graph.validate()
    assert static_plan.graph.batch_size == 1
    assert static_plan.compute_speedup == 4.0
    assert static_plan.budget_hit_rate == 0.75
    assert [n.op_type for n in static_plan.graph.nodes] == ["Gather", "Linear", "ScatterReduce"]
    assert static_plan.sparse_flops * 4 == static_plan.dense_flops


def test_diffusion_cache_planner_order0_order1_taylor_and_static_loop() -> None:
    """Order-0 and order-1 Taylor caching on a smooth 10-step ODE achieve ~2x savings with PCC > 0.995."""
    rng = np.random.default_rng(89)
    dim = 64
    # Smooth contractive linear+harmonic ODE velocity field f(x, step).
    a_mat = rng.standard_normal((dim, dim)).astype(np.float32) * (0.15 / np.sqrt(dim))
    b_vec = rng.standard_normal(dim).astype(np.float32) * 0.4
    c_vec = rng.standard_normal(dim).astype(np.float32) * 0.25

    def smooth_ode_velocity(x: np.ndarray, step: int) -> np.ndarray:
        t = float(step) / 10.0
        return (-0.25 * x + (x @ a_mat.T) + b_vec * (1.0 - 0.6 * t) + c_vec * np.cos(np.pi * t)).astype(
            np.float32
        )

    x0 = rng.standard_normal((16, dim)).astype(np.float32)

    # Exact baseline (cache_interval=1).
    planner_exact = DiffusionCachePlanner(cache_interval=1, taylor_order=0)
    rep_exact = planner_exact.simulate_taylor_trajectory(smooth_ode_velocity, x0, num_steps=10)
    assert rep_exact.full_eval_calls == 10
    assert rep_exact.expected_speedup == 1.0
    assert rep_exact.final_pcc == 1.0
    assert rep_exact.max_abs_diff == 0.0

    # Order-0 Taylor caching (interval=2 -> 5 full steps, 5 cached steps -> 2.0x speedup).
    planner_t0 = DiffusionCachePlanner(cache_interval=2, taylor_order=0)
    rep_t0 = planner_t0.simulate_taylor_trajectory(smooth_ode_velocity, x0, num_steps=10)
    assert rep_t0.full_eval_calls == 5
    assert abs(rep_t0.expected_speedup - 2.0) < 1e-9
    assert rep_t0.final_pcc > 0.995
    assert rep_t0.trajectory_pcc > 0.995

    # Order-1 Taylor caching (interval=2 -> 5 full steps, 5 cached steps -> 2.0x speedup, tighter error).
    planner_t1 = DiffusionCachePlanner(cache_interval=2, taylor_order=1)
    rep_t1 = planner_t1.simulate_taylor_trajectory(smooth_ode_velocity, x0, num_steps=10)
    assert rep_t1.full_eval_calls == 5
    assert abs(rep_t1.expected_speedup - 2.0) < 1e-9
    assert rep_t1.final_pcc > 0.995
    assert rep_t1.trajectory_pcc > 0.995
    assert rep_t1.rel_l2_error < rep_t0.rel_l2_error

    # Verify planning directly from an ATGraphV2 StaticLoopOp.
    body_graph = ATGraph(
        model_name="ode_step_body",
        batch_size=1,
        inputs=["x_in"],
        outputs=["x_out"],
        tensors={
            "x_in": TensorDesc("x_in", [1, 16, dim], "FP32"),
            "x_out": TensorDesc("x_out", [1, 16, dim], "FP32"),
        },
        nodes=[
            OpNode("lin0", "Linear", ["x_in"], ["x_out"], params={"weight": "w0"}),
        ],
    )
    body_region = StageRegion(
        region_id="denoise_body",
        name="denoise_step",
        graph=body_graph,
        inputs=[IOSpec("x_in", [1, 16, dim], "fp32")],
        outputs=[IOSpec("x_out", [1, 16, dim], "fp32")],
    )
    loop_op = StaticLoopOp(loop_id="ode_10_steps", name="flow_matching_loop", trip_count=10, body=body_region)
    loop_plan = planner_t1.plan(loop_op, step_flops=10_000_000, step_dram_bytes=4_000_000, feature_numel=16 * dim)
    assert loop_plan.loop_id == "ode_10_steps"
    assert loop_plan.full_steps == [0, 2, 4, 6, 8]
    assert loop_plan.cached_steps == [1, 3, 5, 7, 9]
    assert loop_plan.dram_reduction_fraction == 0.5
    assert loop_plan.expected_speedup > 1.99


# =============================================================================
# 4. Sensitivity-Ranked Mixed-Precision Auto-Quantizer (Linear + Conv2d + BFP2)
# =============================================================================


class _WideFfnResidualNet(nn.Module):
    """Generic residual MLP with compact boundary projections and wide hidden FFN layers."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(64, 128, bias=False)
        self.n1 = nn.RMSNorm(128)
        self.ffn_up1 = nn.Linear(128, 512, bias=False)
        self.ffn_dn1 = nn.Linear(512, 128, bias=False)
        self.n2 = nn.RMSNorm(128)
        self.ffn_up2 = nn.Linear(128, 512, bias=False)
        self.ffn_dn2 = nn.Linear(512, 128, bias=False)
        self.head = nn.Linear(128, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.ffn_dn1(F.silu(self.ffn_up1(self.n1(h))))
        h = h + self.ffn_dn2(F.silu(self.ffn_up2(self.n2(h))))
        return self.head(h)


def test_auto_quantize_mixed_precision_compression_pcc_and_l1_pinning() -> None:
    """auto_quantize_mixed_precision achieves >= 1.6x compression while guaranteeing PCC >= target."""
    torch.manual_seed(101)
    spec = get_target("blackhole_p150")
    model = _WideFfnResidualNet().eval()
    x = torch.randn(1, 16, 64)
    graph, params = export_pytorch_model(model, x, model_name="m4_wide_ffn")

    # Set an L1 budget strictly between BFP4-mixed total and BFP8 total to verify extra pinned layers.
    report_probe = auto_quantize_mixed_precision(
        graph,
        params,
        spec,
        target_pcc=0.995,
        allow_bfp4=True,
        allow_lofi=True,
        allow_bfp2=False,
    )
    assert report_probe.passed
    assert report_probe.measured_pcc >= 0.995
    assert report_probe.dram_reduction_ratio >= 1.6, (
        f"Expected >= 1.6x compression vs BFP8, got {report_probe.dram_reduction_ratio:.3f}x"
    )
    assert report_probe.total_weight_bytes_mixed < report_probe.total_weight_bytes_bfp8
    assert len(report_probe.precision_map) == 6
    assert len(report_probe.promotions) >= 1
    assert any(fmt == "BFP4" and fid == 1 for fmt, fid in report_probe.precision_map.values())
    assert any(fmt == "BFP8" for fmt, _ in report_probe.precision_map.values())

    # Tight L1 budget equal to total mixed bytes pins ALL layers under mixed vs fewer under all-BFP8.
    tight_budget = report_probe.total_weight_bytes_mixed
    report_l1 = auto_quantize_mixed_precision(
        graph,
        params,
        spec,
        target_pcc=0.995,
        allow_bfp4=True,
        allow_lofi=True,
        allow_bfp2=False,
        l1_budget_bytes=tight_budget,
    )
    assert report_l1.measured_pcc >= 0.995
    assert report_l1.dram_reduction_ratio >= 1.6
    assert report_l1.extra_l1_pinned_layers > 0
    assert report_l1.pinned_layers_mixed > report_l1.pinned_layers_bfp8

    # Stamping precision hints onto graph preserves valid scheduling & verification.
    g_stamped = copy.deepcopy(graph)
    apply_precision_hints(g_stamped, report_l1.precision_map)
    for n in g_stamped.nodes:
        if n.op_id in report_l1.precision_map:
            assert n.precision_hint == report_l1.precision_map[n.op_id][0]
            assert n.attrs["fidelity_hint"] == report_l1.precision_map[n.op_id][1]


def test_auto_quantize_mixed_precision_conv2d_and_bfp2_modes() -> None:
    """auto_quantize_mixed_precision supports direct Conv2d nodes and optional BFP2 floor."""
    spec = get_target("blackhole_p150")
    rng = np.random.default_rng(202)

    # Generic residual 3-Conv2d block: compact 1x1 stem/head + wide 3x3 hidden conv (NHWC [1, H*W, C]).
    h, w_dim, c_in, c_hid = 4, 4, 32, 96
    graph = ATGraph(
        model_name="m4_conv2d_mixed",
        batch_size=1,
        inputs=["img_in"],
        outputs=["feat_out"],
        tensors={
            "img_in": TensorDesc("img_in", [1, h * w_dim, c_in], "FP32"),
            "c0_out": TensorDesc("c0_out", [1, h * w_dim, c_hid], "FP32"),
            "r0_out": TensorDesc("r0_out", [1, h * w_dim, c_hid], "FP32"),
            "c1_out": TensorDesc("c1_out", [1, h * w_dim, c_hid], "FP32"),
            "r1_out": TensorDesc("r1_out", [1, h * w_dim, c_hid], "FP32"),
            "c2_out": TensorDesc("c2_out", [1, h * w_dim, c_in], "FP32"),
            "feat_out": TensorDesc("feat_out", [1, h * w_dim, c_in], "FP32"),
        },
        nodes=[
            OpNode(
                op_id="conv_stem",
                op_type="Conv2d",
                inputs=["img_in"],
                outputs=["c0_out"],
                attrs={
                    "h_in": h,
                    "w_in": w_dim,
                    "h_out": h,
                    "w_out": w_dim,
                    "stride": [1, 1],
                    "padding": [0, 0],
                    "dilation": [1, 1],
                    "groups": 1,
                },
                params={"weight": "w_conv0"},
            ),
            OpNode(op_id="relu_0", op_type="ReLU", inputs=["c0_out"], outputs=["r0_out"]),
            OpNode(
                op_id="conv_wide",
                op_type="Conv2d",
                inputs=["r0_out"],
                outputs=["c1_out"],
                attrs={
                    "h_in": h,
                    "w_in": w_dim,
                    "h_out": h,
                    "w_out": w_dim,
                    "stride": [1, 1],
                    "padding": [1, 1],
                    "dilation": [1, 1],
                    "groups": 1,
                },
                params={"weight": "w_conv1"},
            ),
            OpNode(op_id="relu_1", op_type="ReLU", inputs=["c1_out"], outputs=["r1_out"]),
            OpNode(
                op_id="conv_proj",
                op_type="Conv2d",
                inputs=["r1_out"],
                outputs=["c2_out"],
                attrs={
                    "h_in": h,
                    "w_in": w_dim,
                    "h_out": h,
                    "w_out": w_dim,
                    "stride": [1, 1],
                    "padding": [0, 0],
                    "dilation": [1, 1],
                    "groups": 1,
                },
                params={"weight": "w_conv2"},
            ),
            OpNode(op_id="res_add", op_type="Add", inputs=["img_in", "c2_out"], outputs=["feat_out"]),
        ],
    )
    graph.validate()
    params = {
        "w_conv0": rng.standard_normal((c_hid, c_in, 1, 1)).astype(np.float32) * 0.15,
        "w_conv1": rng.standard_normal((c_hid, c_hid, 3, 3)).astype(np.float32) * 0.04,
        "w_conv2": rng.standard_normal((c_in, c_hid, 1, 1)).astype(np.float32) * 0.12,
    }

    rep_conv = auto_quantize_mixed_precision(
        graph,
        params,
        spec,
        target_pcc=0.995,
        allow_bfp4=True,
        allow_lofi=True,
        allow_bfp2=False,
    )
    assert rep_conv.passed
    assert rep_conv.measured_pcc >= 0.995
    assert rep_conv.dram_reduction_ratio >= 1.6
    assert set(rep_conv.precision_map.keys()) == {"conv_stem", "conv_wide", "conv_proj"}
    assert rep_conv.precision_map["conv_wide"][0] == "BFP4"

    # Verify allow_bfp2=True keeps wide hidden conv in BFP2 while promoting compact boundaries.
    rep_bfp2 = auto_quantize_mixed_precision(
        graph,
        params,
        spec,
        target_pcc=0.98,
        allow_bfp4=True,
        allow_lofi=True,
        allow_bfp2=True,
    )
    assert rep_bfp2.passed
    assert rep_bfp2.measured_pcc >= 0.98
    assert rep_bfp2.precision_map["conv_wide"][0] == "BFP2"
    assert rep_bfp2.dram_reduction_ratio > 2.5
