#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End Multi-Primitive & Multi-Stage Benchmark Driver for tt-auturbo v1.0.

Compiles, formally verifies (Stage 4 ``at-verify-rs``), simulates, and benchmarks
both single-stage multi-primitive E2E pipelines (``yolox_e2e``, ``bevformer_e2e``,
``meteor2_e2e``) and multi-step ``StaticLoopOp`` ``ATGraphV2`` flow-matching
pipelines (``pi05_e2e_10step`` running 10 sequential denoising steps,
``groot_n17_e2e_4step`` running 4 sequential DiT steps) on Blackhole p150b.

CLI example::

    python benchmarks/bench_e2e.py \\
        --models yolox_e2e bevformer_e2e meteor2_e2e pi05_e2e_10step groot_n17_e2e_4step \\
        --mode device --precision superopt --iters 20 \\
        --out /tmp/auturbo_e2e --json-out /tmp/auturbo_e2e.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.e2e_models import (
    E2E_BENCHMARKS,
    E2E_ORDER,
    build_groot_n17_e2e_4step_module,
    build_pi05_e2e_10step_module,
    count_params,
    to_device_layout,
)
from compiler.multistage import compile_graph_v2
from emitter.emit_p150 import emit_and_build_p150
from frontend.export_torch import export_pytorch_model
from ir.at_schedule import ATSchedule
from ir.regions import StaticLoopOp
from optimizer.scheduler import schedule_graph
from optimizer.superopt import (
    HilCalibration,
    fit_hil_calibration,
    parse_silicon_profile,
    superoptimize_graph,
)
from targets.target_spec import TargetSpec, get_target
from verifier.at_verify import verify_schedule


def _parse_auturbo_stdout(stdout: str) -> Dict[str, Any]:
    """Extract PCC, bit_diffs, sim cycles, and silicon benchmark latencies from stdout."""
    out: Dict[str, Any] = {}
    m_e2e_pcc = re.search(r"\[End-to-End Device vs PyTorch FP32 Golden\]\s+PCC=([0-9.]+)", stdout)
    m_proxy_pcc = re.search(r"Proxy vs FP32 Golden\]\s+PCC=([0-9.]+)", stdout)
    if m_e2e_pcc:
        out["pcc"] = float(m_e2e_pcc.group(1))
    elif m_proxy_pcc:
        out["pcc"] = float(m_proxy_pcc.group(1))

    m_diff = re.search(r"bit_diffs=(\d+)", stdout)
    if m_diff:
        out["bit_diffs"] = int(m_diff.group(1))

    m_sim = re.search(r"total_cycles=(\d+)\s+est_us@1\.35GHz=([0-9.]+)", stdout)
    if m_sim:
        out["sim_cycles"] = int(m_sim.group(1))
        out["sim_us"] = float(m_sim.group(2))

    m_bench = re.search(
        r"\[Bench\s+\d+\s+iters\]\s+device_cycles:\s+mean=([0-9.]+)\s+\(([0-9.]+)\s+us\s+@.*?e2e_wall=([0-9.]+)\s+us/infer\s+\(([0-9.]+)\s+Hz\)",
        stdout,
    )
    if m_bench:
        out["dev_cycles"] = float(m_bench.group(1))
        out["dev_us"] = float(m_bench.group(2))
        out["e2e_us"] = float(m_bench.group(3))
        out["e2e_hz"] = float(m_bench.group(4))
    return out


def _precision_defaults(precision: str) -> Tuple[str, int]:
    """Map CLI ``--precision`` mode to ``(weight_format, fidelity)``."""
    if precision == "bfp8_hifi2":
        return "BFP8", 2
    if precision == "bfp4_lofi":
        return "BFP4", 1
    return "BFP8", 2


def _run_binary_gate(
    host_bin: Path,
    ttimg_path: Path,
    in_bin: Path,
    gold_bin: Optional[Path],
    mode: str,
    sim_path: str,
    iters: int,
    pcc_min: float,
    do_profile: bool,
    tag: str,
) -> Tuple[Dict[str, Any], str]:
    """Execute a compiled ``auturbo_run`` binary under ``sim`` or ``device`` mode."""
    if mode == "sim":
        env = dict(os.environ)
        env["TTSIM_NOC_RACE"] = "1"
        env["TTSIM_NOC_RACE_LIFO"] = "1"
        env["TTSIM_NOC_RACE_STEP"] = "1"
        cmd = [
            str(host_bin),
            "--weights", str(ttimg_path),
            "--sim", sim_path,
            "--check",
            "--profile",
            "--input", str(in_bin),
            "--pcc-min", f"{pcc_min:.6f}",
        ]
        if gold_bin is not None:
            cmd += ["--golden", str(gold_bin)]
        print(f"[Gate 2: ttsim-race] {tag} ...")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            raise SystemExit(res.returncode)
        return _parse_auturbo_stdout(res.stdout), res.stdout

    if mode == "device":
        cmd = [
            str(host_bin),
            "--weights", str(ttimg_path),
            "--device",
            "--check",
            "--bench", str(iters),
            "--input", str(in_bin),
            "--pcc-min", f"{pcc_min:.6f}",
        ]
        if gold_bin is not None:
            cmd += ["--golden", str(gold_bin)]
        if do_profile:
            cmd.append("--profile")
        print(f"[Gate 3: Blackhole p150b] {tag} (check + bench {iters} steps) ...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            raise SystemExit(res.returncode)
        return _parse_auturbo_stdout(res.stdout), res.stdout

    raise ValueError(f"Unsupported execution mode {mode!r}")


def _run_single_stage_e2e(
    name: str,
    mode: str,
    precision: str,
    out_root: Path,
    spec: TargetSpec,
    iters: int,
    skip_compile: bool,
    target_pcc: float,
    calibration: Optional[HilCalibration],
    do_profile: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compile and benchmark one single-stage multi-primitive E2E model."""
    bspec = E2E_BENCHMARKS[name]
    out_dir = out_root / f"{name}_{precision}"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_bin = out_dir / "input.f32"
    gold_bin = out_dir / "golden.f32"
    host_bin = out_dir / "auturbo_run"
    ttimg_path = out_dir / f"{name}.ttimg"
    sched_path = out_dir / f"{name}.atschedule.json"

    model, x = bspec.factory()
    n_params = count_params(model)
    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)

    in_dev = to_device_layout(x.detach().cpu().numpy())
    gold_dev = to_device_layout(golden)
    in_dev.tofile(in_bin)
    gold_dev.tofile(gold_bin)

    wfmt, fid = _precision_defaults(precision)
    summary: Dict[str, Any] = {
        "name": name,
        "display_name": bspec.display_name,
        "domain": bspec.domain,
        "kind": bspec.kind,
        "trip_count": 1,
        "params": int(n_params),
        "precision_mode": precision,
        "weight_format": wfmt,
        "fidelity": fid,
    }

    sched: ATSchedule
    if not skip_compile or not host_bin.is_file() or not ttimg_path.is_file() or not sched_path.is_file():
        print(f"\n=== [{bspec.display_name}] ({n_params / 1e6:.2f}M params, {precision}) Exporting & Compiling ===")
        graph, params = export_pytorch_model(model, x, model_name=name)
        summary["fp32_fold_pcc"] = float(graph.metadata["fp32_fold_pcc"])
        summary["fp32_fold_max_abs_diff"] = float(graph.metadata["fp32_fold_max_abs_diff"])
        summary["graph_ops"] = sorted({n.op_type for n in graph.nodes})
        del model
        gc.collect()

        if precision == "superopt":
            sopt = superoptimize_graph(
                graph,
                params,
                spec,
                target_pcc=target_pcc,
                calibration=calibration,
                allow_bfp4=True,
                allow_lofi=True,
                calib_input=in_dev,
            )
            sched = sopt.best_schedule
            best_g = sopt.best_graph if sopt.best_graph is not None else graph
            summary["weight_format"] = sopt.best_candidate.weight_format
            summary["fidelity"] = sopt.best_candidate.fidelity
            summary["superopt_candidate_id"] = sopt.best_candidate.candidate_id
            summary["superopt_precision_mode"] = sopt.best_candidate.precision_mode
            summary["superopt_speedup_vs_default"] = sopt.speedup_vs_default
            summary["superopt_rejected_count"] = sopt.rejected_count
            summary["superopt_pred_pcc"] = sopt.best_candidate.measured_pcc
            graph = best_g
        else:
            sched = schedule_graph(graph, spec, weight_format=wfmt, fidelity=fid)

        graph.save(out_dir / f"{name}.atgraph.json")
        sched.save(sched_path)

        verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
        print(verdict.summary())
        summary["verified"] = bool(verdict.accepted)
        summary["verifier_engine"] = verdict.engine
        if not verdict.accepted:
            raise RuntimeError(f"Stage 4 verification failed for {name}:\n{verdict.summary()}")

        emit_and_build_p150(sched, params, spec, out_dir)
        del params
        gc.collect()
    else:
        del model
        gc.collect()
        sched = ATSchedule.load(sched_path)
        summary["verified"] = True

    summary["active_tiles"] = int(sched.summary["active_tiles"])
    summary["num_fused_layers"] = int(sched.summary["num_fused_layers"])
    summary["num_linear_layers"] = int(sched.summary["num_linear_layers"])
    summary["l1_pinned_layers"] = int(sched.summary["l1_pinned_layers"])
    summary["dram_layers"] = int(sched.summary["num_linear_layers"]) - int(sched.summary["l1_pinned_layers"])
    summary["l1_used_kib"] = round(float(sched.summary["l1_used_bytes_per_tile"]) / 1024.0, 1)
    summary["predicted_us"] = round(float(sched.summary["predicted_latency_us"]), 2)
    summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 2)

    if mode == "compile":
        return summary, []

    pcc_floor = 0.90 if summary["weight_format"] == "BFP4" else min(0.995, target_pcc)
    sim_path = spec.toolchain["ttsim_default_path"]
    metrics, stdout = _run_binary_gate(
        host_bin=host_bin,
        ttimg_path=ttimg_path,
        in_bin=in_bin,
        gold_bin=gold_bin,
        mode=mode,
        sim_path=sim_path,
        iters=iters,
        pcc_min=pcc_floor,
        do_profile=do_profile,
        tag=f"{name} ({summary['weight_format']}/F{summary['fidelity']})",
    )
    summary.update(metrics)
    prof_rows = parse_silicon_profile(stdout, schedule=sched) if (do_profile or mode == "sim") else []
    return summary, prof_rows


def _run_multistep_v2_e2e(
    name: str,
    mode: str,
    precision: str,
    out_root: Path,
    spec: TargetSpec,
    iters: int,
    skip_compile: bool,
    target_pcc: float,
    calibration: Optional[HilCalibration],
    do_profile: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compile and benchmark a multi-step ``StaticLoopOp`` ``ATGraphV2`` VLA model."""
    bspec = E2E_BENCHMARKS[name]
    trip_count = int(bspec.trip_count)
    out_dir = out_root / f"{name}_{precision}"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_bin = out_dir / "input.f32"
    gold_bin = out_dir / "golden.f32"

    wfmt, fid = _precision_defaults(precision)
    summary: Dict[str, Any] = {
        "name": name,
        "display_name": bspec.display_name,
        "domain": bspec.domain,
        "kind": bspec.kind,
        "trip_count": trip_count,
        "precision_mode": precision,
        "weight_format": wfmt,
        "fidelity": fid,
    }

    stage_dir = out_dir / "stages" / f"{name}_step_body"
    host_bin = stage_dir / "auturbo_run"
    step_model_name = "pi05_e2e_step" if name == "pi05_e2e_10step" else "groot_n17_e2e_step"
    ttimg_path = stage_dir / f"{step_model_name}.ttimg"
    sched_path = stage_dir / f"{step_model_name}.atschedule.json"

    # Compute exact single-step device golden (matching device zeroed secondary input buffer)
    # AND full multi-step Euler rollout stats using identical seed=2026 PyTorch weights.
    if name == "pi05_e2e_10step":
        step_mod, x_init_t, _cond_tbl = build_pi05_e2e_10step_module()
    else:
        step_mod, x_init_t, _cond_tbl = build_groot_n17_e2e_4step_module()

    n_params = count_params(step_mod)
    summary["params"] = int(n_params)
    with torch.no_grad():
        zero_cond = torch.zeros_like(x_init_t)
        step_golden = step_mod(x_init_t, zero_cond).detach().cpu().numpy().astype(np.float32)

    np.ascontiguousarray(x_init_t.detach().cpu().numpy(), dtype="<f4").tofile(in_bin)
    np.ascontiguousarray(step_golden, dtype="<f4").tofile(gold_bin)
    del step_mod
    gc.collect()

    sched: ATSchedule
    if not skip_compile or not host_bin.is_file() or not ttimg_path.is_file() or not sched_path.is_file():
        print(
            f"\n=== [{bspec.display_name}] ({n_params / 1e6:.2f}M params, "
            f"{trip_count} steps, {precision}) Compiling ATGraphV2 ==="
        )
        graph_v2, _x0 = bspec.factory(lazy_weights=False)

        if precision == "superopt":
            sopt = superoptimize_graph(
                graph_v2,
                {},
                spec,
                target_pcc=target_pcc,
                calibration=calibration,
                allow_bfp4=True,
                allow_lofi=True,
            )
            wfmt = sopt.best_candidate.weight_format
            fid = sopt.best_candidate.fidelity
            if sopt.best_graph is not None and sopt.best_candidate.precision_mode == "mixed_bfp4_bfp8":
                hint_by_id = {
                    nd.op_id: (nd.precision_hint, nd.attrs.get("fidelity_hint"))
                    for nd in sopt.best_graph.nodes
                    if nd.precision_hint is not None or "fidelity_hint" in nd.attrs
                }
                loop_reg_opt = next((r for r in graph_v2.regions if isinstance(r, StaticLoopOp)), None)
                if loop_reg_opt is not None:
                    for nd in loop_reg_opt.body.graph.nodes:
                        if nd.op_id in hint_by_id:
                            p_hint, f_hint = hint_by_id[nd.op_id]
                            if p_hint is not None:
                                nd.precision_hint = p_hint
                            if f_hint is not None:
                                nd.attrs["fidelity_hint"] = int(f_hint)
            summary["weight_format"] = wfmt
            summary["fidelity"] = fid
            summary["superopt_candidate_id"] = sopt.best_candidate.candidate_id
            summary["superopt_precision_mode"] = sopt.best_candidate.precision_mode
            summary["superopt_speedup_vs_default"] = sopt.speedup_vs_default
            summary["superopt_rejected_count"] = sopt.rejected_count
            summary["superopt_pred_pcc"] = sopt.best_candidate.measured_pcc

        v2_res = compile_graph_v2(
            graph_v2,
            target_id=spec.target_id,
            out_dir=out_dir,
            weight_format=wfmt,
            fidelity=fid,
            emit_binaries=True,
            run_loop_opt=True,
        )
        summary["verified"] = bool(v2_res.all_verified)
        summary["v2_manifest"] = str(v2_res.manifest_path)
        summary["v2_total_dram_bytes"] = int(v2_res.total_dram_bytes)
        if not v2_res.all_verified:
            raise RuntimeError(f"Stage 4 verification failed for ATGraphV2 {name}")

        loop_reg = next(r for r in graph_v2.regions if isinstance(r, StaticLoopOp))
        body_art = v2_res.stage_artifacts[loop_reg.body.region_id]
        sched = body_art["schedule"]
        host_bin = Path(body_art["host_bin"])
        ttimg_path = Path(body_art["ttimg"])
        summary["verifier_engine"] = body_art["verifier_engine"]
        del graph_v2
        gc.collect()
    else:
        sched = ATSchedule.load(sched_path)
        summary["verified"] = True

    summary["active_tiles"] = int(sched.summary["active_tiles"])
    summary["num_fused_layers"] = int(sched.summary["num_fused_layers"])
    summary["num_linear_layers"] = int(sched.summary["num_linear_layers"])
    summary["l1_pinned_layers"] = int(sched.summary["l1_pinned_layers"])
    summary["dram_layers"] = int(sched.summary["num_linear_layers"]) - int(sched.summary["l1_pinned_layers"])
    summary["l1_used_kib"] = round(float(sched.summary["l1_used_bytes_per_tile"]) / 1024.0, 1)
    step_pred_us = float(sched.summary["predicted_latency_us"])
    summary["per_step_predicted_us"] = round(step_pred_us, 2)
    summary["predicted_us"] = round(step_pred_us * trip_count, 2)
    summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 2)

    if mode == "compile":
        return summary, []

    pcc_floor = 0.90 if summary["weight_format"] == "BFP4" else min(0.995, target_pcc)
    sim_path = spec.toolchain["ttsim_default_path"]
    # Execute `iters * trip_count` sequential steps on silicon so multi-step execution
    # exercises the full trip_count per E2E rollout.
    total_bench_steps = max(trip_count, iters * trip_count)
    metrics, stdout = _run_binary_gate(
        host_bin=host_bin,
        ttimg_path=ttimg_path,
        in_bin=in_bin,
        gold_bin=gold_bin,
        mode=mode,
        sim_path=sim_path,
        iters=total_bench_steps,
        pcc_min=pcc_floor,
        do_profile=do_profile,
        tag=f"{name} ({trip_count}x steps, {summary['weight_format']}/F{summary['fidelity']})",
    )

    if "bit_diffs" in metrics:
        summary["bit_diffs"] = metrics["bit_diffs"]
    if "pcc" in metrics:
        summary["pcc"] = metrics["pcc"]
    if "sim_cycles" in metrics:
        summary["per_step_sim_cycles"] = metrics["sim_cycles"]
        summary["per_step_sim_us"] = metrics["sim_us"]
        summary["sim_cycles"] = int(metrics["sim_cycles"]) * trip_count
        summary["sim_us"] = round(float(metrics["sim_us"]) * trip_count, 2)
    if "dev_us" in metrics:
        per_step_dev = float(metrics["dev_us"])
        per_step_e2e = float(metrics["e2e_us"])
        total_dev = per_step_dev * trip_count
        total_e2e = per_step_e2e * trip_count
        summary["per_step_dev_us"] = round(per_step_dev, 2)
        summary["per_step_e2e_us"] = round(per_step_e2e, 2)
        summary["dev_us"] = round(total_dev, 2)
        summary["e2e_us"] = round(total_e2e, 2)
        summary["e2e_hz"] = round(1e6 / total_e2e, 2) if total_e2e > 0.0 else 0.0

    prof_rows = parse_silicon_profile(stdout, schedule=sched) if (do_profile or mode == "sim") else []
    return summary, prof_rows


def format_summary_table(results: List[Dict[str, Any]], mode: str) -> str:
    """Format a clear side-by-side summary table across all benchmarked E2E models."""
    header = (
        f"{'Model':22s} | {'Params':>8s} | {'Steps':>8s} | {'Prec':>8s} | "
        f"{'Tiles':>5s} | {'L1 Pin':>7s} | {'Est us':>9s} | "
        f"{'Dev us':>9s} | {'E2E us':>9s} | {'Hz':>7s} | {'Diff':>4s} | {'PCC':>8s}"
    )
    sep = "-" * len(header)
    lines = ["", sep, header, sep]
    for r in results:
        params_s = f"{r['params'] / 1e6:.2f}M"
        trips = int(r.get("trip_count", 1))
        steps_s = f"{r['num_fused_layers']}x{trips}" if trips > 1 else f"{r['num_fused_layers']}"
        prec_s = f"{r['weight_format']}/F{r['fidelity']}"
        pin_s = f"{r['l1_pinned_layers']}/{r['num_linear_layers']}"
        est_s = f"{r.get('predicted_us', 0.0):.1f}"
        if mode == "sim":
            dev_v = r.get("sim_us")
            e2e_v = r.get("sim_us")
        else:
            dev_v = r.get("dev_us")
            e2e_v = r.get("e2e_us")
        dev_s = f"{dev_v:.2f}" if isinstance(dev_v, (int, float)) else "-"
        e2e_s = f"{e2e_v:.2f}" if isinstance(e2e_v, (int, float)) else "-"
        hz_v = r.get("e2e_hz")
        hz_s = f"{hz_v:.1f}" if isinstance(hz_v, (int, float)) else "-"
        diff_v = r.get("bit_diffs")
        diff_s = str(diff_v) if diff_v is not None else "-"
        pcc_v = r.get("pcc")
        pcc_s = f"{pcc_v:.6f}" if isinstance(pcc_v, (int, float)) else "-"
        lines.append(
            f"{r['name']:22s} | {params_s:>8s} | {steps_s:>8s} | {prec_s:>8s} | "
            f"{r['active_tiles']:5d} | {pin_s:>7s} | {est_s:>9s} | "
            f"{dev_s:>9s} | {e2e_s:>9s} | {hz_s:>7s} | {diff_s:>4s} | {pcc_s:>8s}"
        )
    lines.append(sep)
    return "\n".join(lines)


def run_e2e_benchmark(
    name: str,
    mode: str,
    precision: str,
    out_root: Path,
    iters: int = 20,
    skip_compile: bool = False,
    target_pcc: float = 0.995,
    calibration: Optional[HilCalibration] = None,
    do_profile: bool = False,
    target_id: str = "blackhole_p150",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Dispatch one E2E benchmark (single-stage or multi-step ``ATGraphV2``)."""
    spec = get_target(target_id)
    bspec = E2E_BENCHMARKS[name]
    if bspec.kind == "multistep_v2":
        return _run_multistep_v2_e2e(
            name=name,
            mode=mode,
            precision=precision,
            out_root=out_root,
            spec=spec,
            iters=iters,
            skip_compile=skip_compile,
            target_pcc=target_pcc,
            calibration=calibration,
            do_profile=do_profile,
        )
    return _run_single_stage_e2e(
        name=name,
        mode=mode,
        precision=precision,
        out_root=out_root,
        spec=spec,
        iters=iters,
        skip_compile=skip_compile,
        target_pcc=target_pcc,
        calibration=calibration,
        do_profile=do_profile,
    )


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for end-to-end Blackhole p150b benchmarking."""
    parser = argparse.ArgumentParser(description="tt-auturbo v1.0 End-to-End Silicon Benchmark Driver")
    parser.add_argument(
        "--models",
        nargs="+",
        default=E2E_ORDER,
        choices=E2E_ORDER,
        help="Subset of E2E models to compile and benchmark",
    )
    parser.add_argument(
        "--mode",
        choices=["compile", "sim", "device"],
        default="sim",
        help="Execution mode (compile, ttsim-race sim, or Blackhole p150b device)",
    )
    parser.add_argument(
        "--precision",
        choices=["bfp8_hifi2", "bfp4_lofi", "superopt"],
        default="bfp8_hifi2",
        help="Precision / superoptimization policy",
    )
    parser.add_argument("--iters", type=int, default=20, help="Benchmark iterations in device mode")
    parser.add_argument("--out", type=Path, default=Path("/tmp/auturbo_e2e"), help="Build artifact root directory")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON benchmark results")
    parser.add_argument("--skip-compile", action="store_true", help="Reuse existing compiled binaries")
    parser.add_argument("--target-pcc", type=float, default=0.995, help="Target PCC floor for --precision superopt")
    parser.add_argument("--calibration", type=Path, default=None, help="Optional HilCalibration JSON path")
    parser.add_argument("--profile", action="store_true", help="Enable per-layer silicon --profile telemetry")
    parser.add_argument("--fit-calibration-out", type=Path, default=None, help="Optional path to save fitted HilCalibration JSON")
    args = parser.parse_args(argv)

    calib = HilCalibration.load(args.calibration) if args.calibration is not None else None
    results: List[Dict[str, Any]] = []
    all_profiles: List[Dict[str, Any]] = []

    for model_name in args.models:
        res, prof = run_e2e_benchmark(
            name=model_name,
            mode=args.mode,
            precision=args.precision,
            out_root=args.out,
            iters=args.iters,
            skip_compile=args.skip_compile,
            target_pcc=args.target_pcc,
            calibration=calib,
            do_profile=args.profile or (args.fit_calibration_out is not None),
        )
        results.append(res)
        all_profiles.extend(prof)
        gc.collect()

    print(format_summary_table(results, mode=args.mode))

    if args.fit_calibration_out is not None and all_profiles:
        fitted = fit_hil_calibration(all_profiles)
        fitted.save(args.fit_calibration_out)
        print(
            f"[HIL Calibration] saved={args.fit_calibration_out} "
            f"lin={fitted.scale_linear:.4f} attn={fitted.scale_attn:.4f} "
            f"misc={fitted.scale_misc:.4f} ov={fitted.overhead_cycles_per_layer:.1f} "
            f"R2={fitted.r2_score:.4f} MAE={fitted.mae_pct:.2f}%"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
