# SPDX-License-Identifier: Apache-2.0
"""Full compilation, Stage 4 at-verify-rs, Gate 0 ELF, and Gate 1 host proxy tests for real production models.

Validates full-resolution autonomous driving workloads end-to-end through the
offline bare-metal compiler pipeline without requiring a physical Blackhole chip:

  1. ``RealYoloxS640`` (``[1, 3, 640, 640] -> [1, 8400, 85]``, ``8.97M``, ``26.69 GF``)
  2. ``RealMeteor2BackboneFPN`` (``[1, 3, 648, 1152] -> 4 heads``, ``12.22M``, ``131.68 GF``)
  3. ``benchmarks/bench_real_models.py`` CLI parsing, lazy ``ttnn`` import, and stdout parser.
"""

from __future__ import annotations

import gc
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from benchmarks.bench_real_models import (
    DEFAULT_SEED,
    REAL_BENCH_ORDER,
    build_arg_parser,
    build_real_meteor2_cam,
    build_real_yolox_s_640,
    parse_auturbo_stdout,
    parse_stackcheck_file,
)
from benchmarks.models import count_params, to_device_layout
from benchmarks.real_models import RealMeteor2BackboneFPN
from emitter.emit_p150 import emit_and_build_p150
from frontend.export_torch import export_pytorch_model
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule
from verifier.rust_verify import rust_verifier_bin

REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_gate0_artifacts(out_dir: Path, brisc_bin: Path, spec_l1_brisc_limit: int = 96 * 1024) -> int:
    """Verify Gate 0 static ELF size, stack depth, read-guard, TP, and SFPU outputs."""
    assert brisc_bin.is_file()
    brisc_bytes = brisc_bin.stat().st_size
    assert 0 < brisc_bytes <= spec_l1_brisc_limit, (
        f"BRISC ELF binary {brisc_bytes} B exceeds {spec_l1_brisc_limit} B limit"
    )

    ncrisc_bin = out_dir / "ncrisc_auturbo.bin"
    assert ncrisc_bin.is_file()
    assert 0 < ncrisc_bin.stat().st_size <= 16 * 1024

    for idx in (0, 1, 2):
        t_bin = out_dir / f"trisc{idx}_auturbo.bin"
        assert t_bin.is_file() and t_bin.stat().st_size > 0

    for gate_file in (
        "kernels_auturbo_sfpu.inc",
        "brisc_auturbo.readcheck",
        "ncrisc_auturbo.readcheck",
        "dual_noc.readcheck",
        "brisc_auturbo.tpcheck",
        "brisc_auturbo.stackcheck",
    ):
        p = out_dir / gate_file
        assert p.is_file(), f"Missing Gate 0 artifact {gate_file}"

    stack_used, stack_limit = parse_stackcheck_file(out_dir / "brisc_auturbo.stackcheck")
    assert stack_used is not None and stack_limit is not None
    assert stack_used <= stack_limit <= 7168, f"BRISC stack {stack_used} B exceeds {stack_limit} B"
    return stack_used


def _run_gate1_proxy(
    host_bin: Path,
    ttimg_path: Path,
    in_bin: Path,
    gold_bin: Path,
    pcc_min: float = 0.999,
) -> float:
    """Run compiled ``auturbo_run --proxy-only`` against FP32 golden and return Gate 1 PCC."""
    cmd = [
        str(host_bin),
        "--weights",
        str(ttimg_path),
        "--proxy-only",
        "--input",
        str(in_bin),
        "--golden",
        str(gold_bin),
        "--pcc-min",
        f"{pcc_min:.6f}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Gate 1 proxy failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    parsed = parse_auturbo_stdout(res.stdout)
    assert "pcc" in parsed, f"Could not parse Gate 1 PCC from stdout:\n{res.stdout}"
    pcc = float(parsed["pcc"])
    assert pcc >= pcc_min, f"Gate 1 PCC {pcc:.6f} < {pcc_min:.6f}"
    return pcc


def test_bench_real_models_cli_help_and_parser() -> None:
    """Verify ``benchmarks/bench_real_models.py --help``, defaults, lazy ttnn, and stdout parsing."""
    assert "ttnn" not in sys.modules, "bench_real_models must lazily import ttnn only inside --stack ttnn"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_real_models.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--stack", "--models", "--precision", "--mode", "--iters", "--out", "--json-out"):
        assert flag in proc.stdout, f"Missing CLI flag {flag} in --help output"

    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.stack == "auturbo"
    assert defaults.models == list(REAL_BENCH_ORDER)
    assert defaults.precision == "bfp8_hifi2"
    assert defaults.mode == "device"
    assert defaults.iters == 20
    assert defaults.out == Path("/tmp/auturbo_real_bench")
    assert defaults.json_out is None

    custom = parser.parse_args(
        [
            "--stack",
            "ttnn",
            "--models",
            "real_yolox_s_640",
            "--precision",
            "bfp4_lofi",
            "--mode",
            "device",
            "--iters",
            "10",
            "--out",
            "/tmp/custom_out",
            "--json-out",
            "/tmp/custom.json",
        ]
    )
    assert custom.stack == "ttnn"
    assert custom.models == ["real_yolox_s_640"]
    assert custom.precision == "bfp4_lofi"
    assert custom.mode == "device"
    assert custom.iters == 10
    assert custom.out == Path("/tmp/custom_out")
    assert custom.json_out == Path("/tmp/custom.json")

    sample_stdout = (
        "[Gate 1: Proxy vs FP32 Golden] PCC=0.999966 max_abs_diff=1.951575e-03\n"
        "[Run] mode=p150-silicon loops=1 layers=118 total_cycles=2100000 est_us@1.35GHz=1555.56 us\n"
        "  kind CONV2D_STREAM (83 steps):   1800000 cycles (1333.33 us @ 1.35 GHz)\n"
        "  kind FOCUS_S2D     ( 1 steps):     50000 cycles (  37.04 us @ 1.35 GHz)\n"
        "  kind POOL2D        ( 3 steps):     80000 cycles (  59.26 us @ 1.35 GHz)\n"
        "[Gate 2/3: Bit-Exact Check vs Proxy] bit_diffs=0 max_abs=0.000000e+00\n"
        "[End-to-End Device vs PyTorch FP32 Golden] PCC=0.999966 max_abs_diff=1.951575e-03\n"
        "[Bench 20 iters] device_cycles: mean=2095200.0 (1552.00 us @ 1.35GHz) min=2090000 max=2100000 | "
        "e2e_wall=1610.50 us/infer (620.9 Hz) | e2e_median=1605.25 us/infer (623.0 Hz)\n"
    )
    parsed = parse_auturbo_stdout(sample_stdout)
    assert parsed["dev_us"] == 1552.0
    assert parsed["e2e_us"] == 1610.5
    assert parsed["e2e_median_us"] == 1605.25
    assert parsed["bit_diffs"] == 0
    assert abs(parsed["pcc"] - 0.999966) < 1e-9
    assert parsed["op_breakdown"]["CONV2D_STREAM"] == {"steps": 83, "cycles": 1800000, "us": 1333.33}
    assert parsed["op_breakdown"]["FOCUS_S2D"] == {"steps": 1, "cycles": 50000, "us": 37.04}


def test_real_yolox_s_640_full_compile_gate0_and_gate1(tmp_path: Path) -> None:
    """Compile RealYoloxS640 ([1,3,640,640], 8.97M, 26.69 GF) through at-verify-rs, Gate 0, and Gate 1."""
    assert rust_verifier_bin(auto_build=False) is not None, "at-verify-rs release binary must be built"
    spec = get_target("blackhole_p150")

    model, x = build_real_yolox_s_640(seed=DEFAULT_SEED)
    n_params = count_params(model)
    assert 8_800_000 <= n_params <= 9_200_000

    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)
    assert golden.shape == (1, 8400, 85)

    graph, params = export_pytorch_model(model, x, model_name="real_yolox_s_640")
    assert float(graph.metadata["fp32_fold_pcc"]) >= 0.99999
    del model
    gc.collect()

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    assert sched.summary.get("tier3_mode") is True
    assert sched.active_tiles == 120
    op_kinds = {lyr.op_kind for lyr in sched.layers}
    assert {"FOCUS_S2D", "CONV2D_STREAM", "POOL2D", "RESIZE", "CONCAT_C"}.issubset(op_kinds)

    verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
    assert verdict.accepted, verdict.summary()
    assert "at-verify-rs" in verdict.engine

    out_dir = tmp_path / "real_yolox_s_640"
    arts = emit_and_build_p150(sched, params, spec, out_dir)
    del params
    gc.collect()

    stack_used = _assert_gate0_artifacts(out_dir, arts["brisc_bin"])

    in_bin = out_dir / "input_nhwc.bin"
    gold_bin = out_dir / "golden_fp32.bin"
    to_device_layout(x.detach().cpu().numpy()).tofile(in_bin)
    to_device_layout(golden).tofile(gold_bin)

    pcc = _run_gate1_proxy(arts["host_bin"], arts["ttimg"], in_bin, gold_bin, pcc_min=0.999)
    print(
        f"\n[RealYoloxS640 Compile+Gate0+Gate1 PASS] params={n_params:,} "
        f"layers={len(sched.layers)} brisc={arts['brisc_bin'].stat().st_size}B "
        f"stack={stack_used}/7168B ttimg={arts['ttimg'].stat().st_size / 1e6:.2f}MB "
        f"Gate1_PCC={pcc:.6f}"
    )


def test_real_meteor2_backbone_fpn_full_compile_gate0_and_gate1(tmp_path: Path) -> None:
    """Compile RealMeteor2BackboneFPN ([1,3,648,1152], 12.22M, 131.68 GF) through at-verify-rs, Gate 0, and Gate 1."""
    assert rust_verifier_bin(auto_build=False) is not None, "at-verify-rs release binary must be built"
    spec = get_target("blackhole_p150")

    # 1. Confirm raw 4-tuple RealMeteor2BackboneFPN exports, schedules, and verifies cleanly.
    torch.manual_seed(DEFAULT_SEED)
    raw_model = RealMeteor2BackboneFPN().eval()
    raw_x = torch.randn(1, 3, 648, 1152, dtype=torch.float32) * 0.1
    with torch.no_grad():
        ctx, depth_prob, paint, seg = raw_model(raw_x)
    assert ctx.shape == (1, 64, 162, 288)
    assert depth_prob.shape == (1, 64, 162, 288)
    assert paint.shape == (1, 32, 162, 288)
    assert seg.shape == (1, 21, 162, 288)

    raw_graph, _raw_params = export_pytorch_model(raw_model, raw_x, model_name="real_meteor2_cam_raw")
    assert len(raw_graph.outputs) == 4
    assert float(raw_graph.metadata["fp32_fold_pcc"]) >= 0.99999
    raw_sched = schedule_graph(raw_graph, spec, weight_format="BFP8", fidelity=2)
    raw_verdict = verify_schedule(raw_sched, spec, raw_graph, prefer_rust=True)
    assert raw_verdict.accepted, raw_verdict.summary()
    assert "at-verify-rs" in raw_verdict.engine
    del raw_model, _raw_params, raw_graph, raw_sched
    gc.collect()

    # 2. Full compilation + Gate 0 + Gate 1 host proxy on the 4-head concatenated single-output wrapper
    #    so every head (ctx, depth_prob, paint, seg) is verified end-to-end against FP32 golden.
    model, x = build_real_meteor2_cam(seed=DEFAULT_SEED)
    n_params = count_params(model)
    assert 12_000_000 <= n_params <= 12_500_000

    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)
    assert golden.shape == (1, 181, 162, 288)

    graph, params = export_pytorch_model(model, x, model_name="real_meteor2_cam")
    assert float(graph.metadata["fp32_fold_pcc"]) >= 0.99999
    del model
    gc.collect()

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    assert sched.summary.get("tier3_mode") is True
    assert sched.active_tiles == 120
    op_kinds = {lyr.op_kind for lyr in sched.layers}
    assert {"CONV2D_STREAM", "POOL2D", "RESIZE", "CONCAT_C"}.issubset(op_kinds)

    verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
    assert verdict.accepted, verdict.summary()
    assert "at-verify-rs" in verdict.engine

    out_dir = tmp_path / "real_meteor2_cam"
    arts = emit_and_build_p150(sched, params, spec, out_dir)
    del params
    gc.collect()

    stack_used = _assert_gate0_artifacts(out_dir, arts["brisc_bin"])

    in_bin = out_dir / "input_nhwc.bin"
    gold_bin = out_dir / "golden_fp32.bin"
    to_device_layout(x.detach().cpu().numpy()).tofile(in_bin)
    to_device_layout(golden).tofile(gold_bin)

    pcc = _run_gate1_proxy(arts["host_bin"], arts["ttimg"], in_bin, gold_bin, pcc_min=0.999)
    print(
        f"\n[RealMeteor2BackboneFPN Compile+Gate0+Gate1 PASS] params={n_params:,} "
        f"layers={len(sched.layers)} brisc={arts['brisc_bin'].stat().st_size}B "
        f"stack={stack_used}/7168B ttimg={arts['ttimg'].stat().st_size / 1e6:.2f}MB "
        f"Gate1_PCC={pcc:.6f}"
    )
