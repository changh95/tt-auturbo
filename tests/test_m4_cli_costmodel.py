# SPDX-License-Identifier: Apache-2.0
"""Unit tests for M4 CostModelCalibration, BFP2/sparse & M3 cost estimators, and CLI subcommands."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from auturbo import cmd_compile_graph
from benchmarks.bench_ttnn import build_arg_parser as build_ttnn_parser
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.param_store import ParamStore
from ir.regions import ATGraphV2
from targets.blackhole_p150.cost_model import (
    BFP2_DATA_FORMAT,
    BFP2_FACE_BYTES,
    CostModelCalibration,
    compressed_weight_bytes,
    estimate_adarms_norm_layer,
    estimate_gather_layer,
    estimate_grid_sample_layer,
    estimate_linear_compressed_layer,
    estimate_linear_layer,
    estimate_pool2d_layer,
    estimate_resize_layer,
    estimate_tier3_dram_transfer,
    strip_bytes_for_format,
)
from targets.target_spec import get_target

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTURBO_PY = REPO_ROOT / "auturbo.py"


# =============================================================================
# 1. CostModelCalibration
# =============================================================================


def test_cost_model_calibration_identity() -> None:
    """Default CostModelCalibration must act as the exact identity map across all op kinds."""
    cal = CostModelCalibration()
    assert cal.scale_linear == 1.0
    assert cal.scale_attn == 1.0
    assert cal.scale_misc == 1.0
    assert cal.overhead_cycles_per_layer == 0.0

    for op_kind in ("LINEAR_FUSED", "LINEAR_COMPRESSED", "FLASH_ATTN", "CROSS_ATTN", "POOL2D", "RESIZE"):
        assert cal.apply(op_kind, 1234.5) == pytest.approx(1234.5)
        assert cal.apply(op_kind, 0.0) == pytest.approx(0.0)


def test_cost_model_calibration_custom_scaling_and_validation() -> None:
    """Custom calibration factors must scale linear, attn, and misc ops plus overhead distinctly."""
    cal = CostModelCalibration(
        scale_linear=1.15,
        scale_attn=0.85,
        scale_misc=1.30,
        overhead_cycles_per_layer=42.5,
    )
    assert cal.apply("LINEAR_FUSED", 1000.0) == pytest.approx(1192.5)
    assert cal.apply("BMM", 1000.0) == pytest.approx(1192.5)
    assert cal.apply("FLASH_ATTN", 1000.0) == pytest.approx(892.5)
    assert cal.apply("CROSS_ATTN", 1000.0) == pytest.approx(892.5)
    assert cal.apply("GRID_SAMPLE", 1000.0) == pytest.approx(1342.5)
    assert cal.apply("ADARMS_NORM", 1000.0) == pytest.approx(1342.5)

    with pytest.raises(ValueError):
        CostModelCalibration(scale_linear=0.0)
    with pytest.raises(ValueError):
        CostModelCalibration(overhead_cycles_per_layer=-1.0)
    with pytest.raises(ValueError):
        cal.apply("LINEAR_FUSED", -5.0)


def test_cost_model_calibration_json_roundtrip(tmp_path: Path) -> None:
    """CostModelCalibration must serialize and deserialize losslessly via dict and JSON file."""
    cal = CostModelCalibration(
        scale_linear=1.08,
        scale_attn=0.92,
        scale_misc=1.21,
        overhead_cycles_per_layer=75.0,
    )
    raw = json.loads(json.dumps(cal.to_dict()))
    restored = CostModelCalibration.from_dict(raw)
    assert restored == cal

    cal_path = tmp_path / "hil_cal.json"
    cal.save(cal_path)
    loaded = CostModelCalibration.load(cal_path)
    assert loaded == cal


# =============================================================================
# 2. BFP2 & Physical 16x16 Block Sparsity Linear Estimator
# =============================================================================


def test_bfp2_vs_bfp8_bytes_and_dram_reduction() -> None:
    """Native BFP2 (DataFormat=15, 80 B/face) must cut weight bytes by 3.4x and DRAM cycles ~3.4x vs BFP8."""
    spec = get_target("blackhole_p150")
    assert BFP2_DATA_FORMAT == 15
    assert BFP2_FACE_BYTES == 80

    k_pad = 2048
    n_pad = 2048
    assert strip_bytes_for_format(spec, "BFP2", k_pad) == (k_pad // 16) * 80
    assert strip_bytes_for_format(spec, "BFP8", k_pad) == (k_pad // 16) * 272

    bfp8_bytes = compressed_weight_bytes(spec, k_pad, n_pad, "BFP8", sparsity=0.0)
    bfp2_bytes = compressed_weight_bytes(spec, k_pad, n_pad, "BFP2", sparsity=0.0)
    assert bfp8_bytes / bfp2_bytes == pytest.approx(272.0 / 80.0, rel=1e-6)

    c_bfp8 = estimate_linear_compressed_layer(
        spec,
        m_rows=32,
        k_padded=k_pad,
        n_padded=n_pad,
        active_tiles=120,
        weight_format="BFP8",
        fidelity=2,
        l1_pinned=False,
        sparsity=0.0,
    )
    c_bfp2 = estimate_linear_compressed_layer(
        spec,
        m_rows=32,
        k_padded=k_pad,
        n_padded=n_pad,
        active_tiles=120,
        weight_format="BFP2",
        fidelity=2,
        l1_pinned=False,
        sparsity=0.0,
    )
    assert c_bfp2.weight_bytes == bfp2_bytes
    assert c_bfp8.weight_bytes == bfp8_bytes
    assert c_bfp2.weight_bytes < c_bfp8.weight_bytes
    # DRAM cycles scale directly with byte reduction (minus fixed 300-cycle startup latency).
    dram_ratio = c_bfp8.dram_cycles / c_bfp2.dram_cycles
    assert 3.0 <= dram_ratio <= 3.5

    # Zero-sparsity BFP8 matches existing estimate_linear_layer exactly.
    c_legacy = estimate_linear_layer(
        spec,
        m_rows=32,
        k_padded=k_pad,
        n_padded=n_pad,
        active_tiles=120,
        weight_format="BFP8",
        fidelity=2,
        l1_pinned=False,
        has_activation=False,
        has_residual=False,
    )
    assert c_bfp8.compute_cycles == pytest.approx(c_legacy.compute_cycles)
    assert c_bfp8.dram_cycles == pytest.approx(c_legacy.dram_cycles)
    assert c_bfp8.total_cycles == pytest.approx(c_legacy.total_cycles)


def test_physical_block_sparsity_halves_compute_and_dram() -> None:
    """50% physical 16x16 block sparsity must reduce both FPU compute and DRAM cycles by ~2x."""
    spec = get_target("blackhole_p150")
    common = dict(
        spec=spec,
        m_rows=64,
        k_padded=4096,
        n_padded=4096,
        active_tiles=120,
        weight_format="BFP2",
        fidelity=2,
        l1_pinned=False,
    )
    dense = estimate_linear_compressed_layer(**common, sparsity=0.0)
    sparse50 = estimate_linear_compressed_layer(**common, sparsity=0.5)

    assert dense.weight_bytes / sparse50.weight_bytes == pytest.approx(2.0, rel=1e-4)
    compute_ratio = dense.compute_cycles / sparse50.compute_cycles
    dram_ratio = dense.dram_cycles / sparse50.dram_cycles
    assert 1.85 <= compute_ratio <= 2.05
    assert 1.85 <= dram_ratio <= 2.05
    assert sparse50.total_cycles < dense.total_cycles

    # Online H_16 rotation adds positive packing overhead when activations are not cached.
    sparse_h16 = estimate_linear_compressed_layer(**common, sparsity=0.5, hadamard_block_dim=16)
    assert sparse_h16.epilogue_cycles > sparse50.epilogue_cycles

    # Sparsity bounds [0.0, 0.95) and valid Hadamard dims {0, 16}.
    with pytest.raises(ValueError):
        estimate_linear_compressed_layer(**common, sparsity=-0.01)
    with pytest.raises(ValueError):
        estimate_linear_compressed_layer(**common, sparsity=0.95)
    with pytest.raises(ValueError):
        estimate_linear_compressed_layer(**common, hadamard_block_dim=32)


def test_cost_model_respects_target_spec_parameters() -> None:
    """Cost estimators must scale dynamically from TargetSpec FPU/DRAM/NoC/clock fields."""
    base = get_target("blackhole_p150")
    half_fpu = replace(base, compute=replace(base.compute, fpu_macs_per_cycle_lofi=base.compute.fpu_macs_per_cycle_lofi // 2))
    half_dram = replace(base, memory=replace(base.memory, dram_sustained_gbps=base.memory.dram_sustained_gbps / 2.0))
    half_noc = replace(base, noc=replace(base.noc, bandwidth_bytes_per_cycle=base.noc.bandwidth_bytes_per_cycle / 2.0))

    c_base = estimate_linear_compressed_layer(base, 64, 2048, 2048, 120, "BFP2", fidelity=2, l1_pinned=False)
    c_half_fpu = estimate_linear_compressed_layer(half_fpu, 64, 2048, 2048, 120, "BFP2", fidelity=2, l1_pinned=False)
    c_half_dram = estimate_linear_compressed_layer(half_dram, 64, 2048, 2048, 120, "BFP2", fidelity=2, l1_pinned=False)
    c_half_noc = estimate_linear_compressed_layer(half_noc, 64, 2048, 2048, 120, "BFP2", fidelity=2, l1_pinned=False)

    assert c_half_fpu.compute_cycles > c_base.compute_cycles * 1.8
    assert c_half_dram.dram_cycles > c_base.dram_cycles * 1.8
    assert c_half_noc.noc_cycles > c_base.noc_cycles

    t_base = estimate_tier3_dram_transfer(65536, "read", base)
    t_half_dram = estimate_tier3_dram_transfer(65536, "read", half_dram)
    assert t_half_dram > t_base * 1.5


# =============================================================================
# 3. Extended M3 Primitive Estimators (Monotonicity & Non-Negativity)
# =============================================================================


def test_pool2d_estimator_monotonic_and_non_negative() -> None:
    """estimate_pool2d_layer must be non-negative and strictly monotonic in spatial/channel/kernel dims."""
    spec = get_target("blackhole_p150")
    assert estimate_pool2d_layer(spec, 0, 8, 64, 2, 2, 16) == 0.0

    c_small = estimate_pool2d_layer(spec, 8, 8, 64, 2, 2, 16, pool_mode="max")
    c_bigger_hw = estimate_pool2d_layer(spec, 16, 16, 64, 2, 2, 16, pool_mode="max")
    c_bigger_c = estimate_pool2d_layer(spec, 8, 8, 128, 2, 2, 16, pool_mode="max")
    c_bigger_k = estimate_pool2d_layer(spec, 8, 8, 64, 5, 5, 16, pool_mode="max")
    c_avg = estimate_pool2d_layer(spec, 8, 8, 64, 2, 2, 16, pool_mode="avg")

    assert c_small > 0.0
    assert c_bigger_hw > c_small
    assert c_bigger_c > c_small
    assert c_bigger_k > c_small
    assert c_avg > c_small


def test_resize_estimator_monotonic_and_non_negative() -> None:
    """estimate_resize_layer must be non-negative, monotonic, and model bilinear > nearest."""
    spec = get_target("blackhole_p150")
    assert estimate_resize_layer(spec, 0, 8, 64, 16) == 0.0

    c_near = estimate_resize_layer(spec, 8, 8, 128, 16, mode="nearest")
    c_bilin = estimate_resize_layer(spec, 8, 8, 128, 16, mode="bilinear")
    c_bilin_big_hw = estimate_resize_layer(spec, 16, 16, 128, 16, mode="bilinear")
    c_bilin_big_c = estimate_resize_layer(spec, 8, 8, 256, 16, mode="bilinear")

    assert c_near > 0.0
    assert c_bilin > c_near
    assert c_bilin_big_hw > c_bilin
    assert c_bilin_big_c > c_bilin


def test_grid_sample_estimator_monotonic_and_non_negative() -> None:
    """estimate_grid_sample_layer must be non-negative, monotonic, and model bilinear > nearest."""
    spec = get_target("blackhole_p150")
    assert estimate_grid_sample_layer(spec, 8, 0, 160, 16) == 0.0

    c_near = estimate_grid_sample_layer(spec, 8, 8, 160, 16, mode="nearest")
    c_bilin = estimate_grid_sample_layer(spec, 8, 8, 160, 16, mode="bilinear")
    c_big_hw = estimate_grid_sample_layer(spec, 16, 16, 160, 16, mode="bilinear")
    c_big_c = estimate_grid_sample_layer(spec, 8, 8, 320, 16, mode="bilinear")

    assert c_near > 0.0
    assert c_bilin > c_near
    assert c_big_hw > c_bilin
    assert c_big_c > c_bilin


def test_gather_estimator_monotonic_and_non_negative() -> None:
    """estimate_gather_layer must be non-negative, monotonic in indices/embed_dim, and cost DRAM > L1."""
    spec = get_target("blackhole_p150")
    assert estimate_gather_layer(spec, 0, 256, 16) == 0.0

    c_l1 = estimate_gather_layer(spec, 32, 256, 16, table_in_dram=False)
    c_more_idx = estimate_gather_layer(spec, 128, 256, 16, table_in_dram=False)
    c_wider = estimate_gather_layer(spec, 32, 512, 16, table_in_dram=False)
    c_dram = estimate_gather_layer(spec, 32, 256, 16, table_in_dram=True)

    assert c_l1 > 0.0
    assert c_more_idx > c_l1
    assert c_wider > c_l1
    assert c_dram > c_l1


def test_adarms_norm_estimator_monotonic_and_non_negative() -> None:
    """estimate_adarms_norm_layer must be non-negative and strictly monotonic in rows, hidden dim, and conditioning."""
    spec = get_target("blackhole_p150")
    assert estimate_adarms_norm_layer(spec, 0, 256, 16) == 0.0

    c_base = estimate_adarms_norm_layer(spec, 32, 256, 16, per_row_cond=False)
    c_more_rows = estimate_adarms_norm_layer(spec, 128, 256, 16, per_row_cond=False)
    c_wider = estimate_adarms_norm_layer(spec, 32, 1024, 16, per_row_cond=False)
    c_per_row = estimate_adarms_norm_layer(spec, 32, 256, 16, per_row_cond=True)

    assert c_base > 0.0
    assert c_more_rows > c_base
    assert c_wider > c_base
    assert c_per_row > c_base


def test_tier3_dram_transfer_monotonic_and_non_negative() -> None:
    """estimate_tier3_dram_transfer must respect SYS-1419 padding, monotonicity, and read/write directions."""
    spec = get_target("blackhole_p150")
    assert estimate_tier3_dram_transfer(0, "read", spec) == 0.0
    assert estimate_tier3_dram_transfer(0, "write", spec) == 0.0

    # Sub-2 KiB requests are padded to SYS-1419 minimum (2048 B).
    r_512 = estimate_tier3_dram_transfer(512, "read", spec)
    r_2048 = estimate_tier3_dram_transfer(2048, "read", spec)
    r_16k = estimate_tier3_dram_transfer(16384, "read", spec)
    r_64k = estimate_tier3_dram_transfer(65536, "read", spec)
    assert r_512 > 0.0
    assert r_512 == pytest.approx(r_2048)
    assert r_16k > r_2048
    assert r_64k > r_16k

    w_4k = estimate_tier3_dram_transfer(4096, "spill", spec)
    w_64k = estimate_tier3_dram_transfer(65536, "write", spec)
    assert w_4k > 0.0
    assert w_64k > w_4k

    # Multi-channel striping reduces large transfer cycles compared to 1 channel.
    r_64k_8ch = estimate_tier3_dram_transfer(65536, "load", spec, num_channels=spec.memory.dram_channels)
    assert r_64k_8ch < r_64k

    with pytest.raises(ValueError):
        estimate_tier3_dram_transfer(-64, "read", spec)
    with pytest.raises(ValueError):
        estimate_tier3_dram_transfer(4096, "sideways", spec)


# =============================================================================
# 4. auturbo.py CLI & API Wiring + bench_ttnn.py --suite Flag
# =============================================================================


@pytest.mark.parametrize(
    "cli_args,expected_substrings",
    [
        (["targets"], ["blackhole_p150", "120 tiles"]),
        (["--help"], ["targets", "compile-onnx", "compile-v2", "superopt", "verify-sim"]),
        (["compile-v2", "--help"], ["--manifest", "--graph-v2", "--target", "--out", "--weight-fmt", "--fidelity"]),
        (["superopt", "--help"], ["--onnx", "--graph", "--target", "--target-pcc", "--out", "--hil-cal"]),
        (["verify-sim", "--help"], ["--onnx", "--graph", "--target", "--out", "--tier"]),
    ],
)
def test_auturbo_cli_subcommands_help_and_targets(
    cli_args: list[str],
    expected_substrings: list[str],
) -> None:
    """All auturbo.py CLI subcommands must parse cleanly and expose documented flags."""
    res = subprocess.run(
        [sys.executable, str(AUTURBO_PY), *cli_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"CLI failed ({cli_args}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    for needle in expected_substrings:
        assert needle in res.stdout, f"Missing {needle!r} in stdout for {cli_args}:\n{res.stdout}"


def test_cmd_compile_graph_signature_exposes_m4_precision_args() -> None:
    """cmd_compile_graph must expose backward-compatible precision_map and auto_quant_pcc parameters."""
    params = inspect.signature(cmd_compile_graph).parameters
    assert "precision_map" in params
    assert params["precision_map"].default is None
    assert "auto_quant_pcc" in params
    assert params["auto_quant_pcc"].default is None


def test_auturbo_cli_compile_v2_and_superopt_smoke(tmp_path: Path) -> None:
    """compile-v2 (--no-emit-binaries) and superopt (--hil-cal) must run end-to-end via CLI."""
    rng = np.random.default_rng(7)
    w1 = (rng.standard_normal((32, 32)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((16, 32)) * 0.1).astype(np.float32)

    graph = ATGraph(
        model_name="tiny_cli_mlp",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 8, 32]),
            "h": TensorDesc("h", [1, 8, 32]),
            "a": TensorDesc("a", [1, 8, 32]),
            "y": TensorDesc("y", [1, 8, 16]),
        },
        nodes=[
            OpNode("op_0", "Linear", ["x"], ["h"], params={"weight": "w1"}),
            OpNode("op_1", "ReLU", ["h"], ["a"]),
            OpNode("op_2", "Linear", ["a"], ["y"], params={"weight": "w2"}),
        ],
    )
    graph.validate()

    # 1. Test compile-v2 CLI on serialized ATGraphV2 JSON.
    g_v2 = ATGraphV2.from_v1(graph, param_store=ParamStore.from_dict({"w1": w1, "w2": w2}))
    g_v2_path = tmp_path / "tiny_cli_mlp.atgraph_v2.json"
    g_v2.save(g_v2_path)
    v2_out = tmp_path / "out_v2"
    res_v2 = subprocess.run(
        [
            sys.executable,
            str(AUTURBO_PY),
            "compile-v2",
            "--graph-v2",
            str(g_v2_path),
            "--target",
            "blackhole_p150",
            "--out",
            str(v2_out),
            "--weight-fmt",
            "BFP8",
            "--fidelity",
            "2",
            "--no-emit-binaries",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_v2.returncode == 0, f"compile-v2 failed:\n{res_v2.stdout}\n{res_v2.stderr}"
    assert (v2_out / "tiny_cli_mlp.v2manifest.json").is_file()

    # 2. Test superopt CLI on serialized ATGraph + NPZ + HIL calibration JSON.
    g_path = tmp_path / "tiny_cli_mlp.atgraph.json"
    p_path = tmp_path / "tiny_cli_mlp.npz"
    cal_path = tmp_path / "hil_cal.json"
    graph.save(g_path)
    np.savez(p_path, w1=w1, w2=w2)
    CostModelCalibration(scale_linear=1.05, scale_attn=0.95, scale_misc=1.1, overhead_cycles_per_layer=25.0).save(cal_path)

    opt_out = tmp_path / "out_superopt"
    res_opt = subprocess.run(
        [
            sys.executable,
            str(AUTURBO_PY),
            "superopt",
            "--graph",
            str(g_path),
            "--params",
            str(p_path),
            "--target",
            "blackhole_p150",
            "--target-pcc",
            "0.99",
            "--hil-cal",
            str(cal_path),
            "--out",
            str(opt_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_opt.returncode == 0, f"superopt failed:\n{res_opt.stdout}\n{res_opt.stderr}"
    assert (opt_out / "tiny_cli_mlp.superopt.json").is_file()
    assert (opt_out / "tiny_cli_mlp.atschedule.json").is_file()


def test_bench_ttnn_suite_flag_parsing() -> None:
    """benchmarks/bench_ttnn.py must default to --suite submodules and support --suite e2e."""
    parser = build_ttnn_parser()
    args_default = parser.parse_args([])
    assert args_default.suite == "submodules"
    assert args_default.models is None

    args_e2e = parser.parse_args(["--suite", "e2e", "--models", "pi05_e2e_10step", "groot_n17_e2e_4step", "--iters", "5"])
    assert args_e2e.suite == "e2e"
    assert args_e2e.models == ["pi05_e2e_10step", "groot_n17_e2e_4step"]
    assert args_e2e.iters == 5
