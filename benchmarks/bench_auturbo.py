#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile, formally verify, and benchmark canonical models with tt-auturbo on Blackhole p150b.

Supports three execution modes:
  - ``--mode compile``: Stage 1-5 compilation + Stage 4 Rust/Kani/Verus gate + Gate 0 static ELF
  - ``--mode sim``:     compile + Gate 1 host proxy + Gate 2 adversarial ttsim-race (0 bit diffs)
  - ``--mode device``:  compile + Gate 3 real Blackhole p150b silicon check & latency benchmark
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auturbo import cmd_compile_graph
from benchmarks.models import BENCHMARK_ORDER, BENCHMARKS, count_params, to_device_layout
from frontend.export_torch import export_pytorch_model


def _parse_auturbo_stdout(stdout: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m_pcc = re.search(r"Proxy vs FP32 Golden\] PCC=([0-9.]+)", stdout)
    if m_pcc:
        out["pcc"] = float(m_pcc.group(1))
    m_diff = re.search(r"bit_diffs=(\d+)", stdout)
    if m_diff:
        out["bit_diffs"] = int(m_diff.group(1))
    m_sim = re.search(r"total_cycles=(\d+)\s+est_us@1\.35GHz=([0-9.]+)", stdout)
    if m_sim:
        out["sim_cycles"] = int(m_sim.group(1))
        out["sim_us"] = float(m_sim.group(2))
    m_dev = re.search(r"mean=([0-9.]+)\s+us\s+.*?\(([0-9.]+)\s+Hz\)", stdout)
    if m_dev:
        out["dev_us"] = float(m_dev.group(1))
        out["dev_hz"] = float(m_dev.group(2))
    m_e2e = re.search(r"e2e_mean=([0-9.]+)\s+us\s+\(([0-9.]+)\s+Hz\)", stdout)
    if m_e2e:
        out["e2e_us"] = float(m_e2e.group(1))
        out["e2e_hz"] = float(m_e2e.group(2))
    m_bench_line = re.search(
        r"\[Bench \d+ iters\]\s+device_cycles:\s+mean=[0-9.]+\s+\(([0-9.]+)\s+us\s+@.*?e2e_wall=([0-9.]+)\s+us/infer\s+\(([0-9.]+)\s+Hz\)",
        stdout,
    )
    if m_bench_line:
        out["dev_us"] = float(m_bench_line.group(1))
        out["e2e_us"] = float(m_bench_line.group(2))
        out["e2e_hz"] = float(m_bench_line.group(3))
    return out


def run_model_benchmark(
    name: str,
    mode: str,
    out_root: Path,
    iters_override: int | None = None,
    skip_compile: bool = False,
) -> Dict[str, Any]:
    """Compile and run a single benchmark model under tt-auturbo."""
    bspec = BENCHMARKS[name]
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    in_bin = out_dir / "input.f32"
    gold_bin = out_dir / "golden.f32"
    host_bin = out_dir / "auturbo_run"
    ttimg_path = out_dir / f"{name}.ttimg"

    model, x = bspec.factory()
    n_params = count_params(model)
    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)

    in_dev = to_device_layout(x.detach().cpu().numpy())
    gold_dev = to_device_layout(golden)
    in_dev.tofile(in_bin)
    gold_dev.tofile(gold_bin)

    summary: Dict[str, Any] = {
        "name": name,
        "display_name": bspec.display_name,
        "domain": bspec.domain,
        "params": n_params,
        "weight_format": bspec.weight_format,
        "fidelity": bspec.fidelity,
    }

    if not skip_compile or not host_bin.is_file() or not ttimg_path.is_file():
        print(f"\n=== [{bspec.display_name}] ({n_params / 1e6:.2f}M params) Exporting & Compiling ===")
        graph, params = export_pytorch_model(model, x, model_name=name)
        summary["fp32_fold_pcc"] = float(graph.metadata["fp32_fold_pcc"])
        summary["fp32_fold_max_abs_diff"] = float(graph.metadata["fp32_fold_max_abs_diff"])
        del model
        gc.collect()

        arts = cmd_compile_graph(
            graph,
            params,
            target_id="blackhole_p150",
            out_dir=out_dir,
            weight_format=bspec.weight_format,
            fidelity=bspec.fidelity,
        )
        sched = arts["schedule"]
        summary["active_tiles"] = sched.summary["active_tiles"]
        summary["num_fused_layers"] = sched.summary["num_fused_layers"]
        summary["num_linear_layers"] = sched.summary["num_linear_layers"]
        summary["l1_pinned_layers"] = sched.summary["l1_pinned_layers"]
        summary["dram_layers"] = sched.summary["num_linear_layers"] - sched.summary["l1_pinned_layers"]
        summary["l1_used_kib"] = round(sched.summary["l1_used_bytes_per_tile"] / 1024.0, 1)
        summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 2)
        sim_path = arts["spec"].toolchain["ttsim_default_path"]
        del params
        gc.collect()
    else:
        from targets.target_spec import get_target
        from ir.at_schedule import ATSchedule

        del model
        gc.collect()
        sched = ATSchedule.load(out_dir / f"{name}.atschedule.json")
        summary["active_tiles"] = sched.summary["active_tiles"]
        summary["num_fused_layers"] = sched.summary["num_fused_layers"]
        summary["num_linear_layers"] = sched.summary["num_linear_layers"]
        summary["l1_pinned_layers"] = sched.summary["l1_pinned_layers"]
        summary["dram_layers"] = sched.summary["num_linear_layers"] - sched.summary["l1_pinned_layers"]
        summary["l1_used_kib"] = round(sched.summary["l1_used_bytes_per_tile"] / 1024.0, 1)
        summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 2)
        sim_path = get_target("blackhole_p150").toolchain["ttsim_default_path"]

    if mode == "compile":
        return summary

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
            "--golden", str(gold_bin),
        ]
        print(f"[Gate 2: ttsim-race] {name} ...")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            raise SystemExit(res.returncode)
        summary.update(_parse_auturbo_stdout(res.stdout))
        return summary

    if mode == "device":
        iters = iters_override if iters_override is not None else bspec.default_iters
        cmd = [
            str(host_bin),
            "--weights", str(ttimg_path),
            "--device",
            "--check",
            "--bench", str(iters),
            "--input", str(in_bin),
            "--golden", str(gold_bin),
        ]
        print(f"[Gate 3: Blackhole p150b] {name} (check + bench {iters} iters) ...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            raise SystemExit(res.returncode)
        summary.update(_parse_auturbo_stdout(res.stdout))
        return summary

    raise ValueError(f"Unsupported mode {mode!r}")


def main() -> int:
    """CLI entry point for compiling and benchmarking canonical models under tt-auturbo."""
    parser = argparse.ArgumentParser(description="tt-auturbo canonical benchmark runner")
    parser.add_argument(
        "--models",
        nargs="+",
        default=BENCHMARK_ORDER,
        choices=BENCHMARK_ORDER,
        help="Subset of benchmark models to run",
    )
    parser.add_argument("--mode", choices=["compile", "sim", "device"], default="sim")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "benchmarks")
    parser.add_argument("--iters", type=int, default=None, help="Override benchmark iterations in device mode")
    parser.add_argument("--skip-compile", action="store_true", help="Reuse existing compiled binaries")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON path to save results")
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []
    for m in args.models:
        results.append(
            run_model_benchmark(
                m,
                mode=args.mode,
                out_root=args.out,
                iters_override=args.iters,
                skip_compile=args.skip_compile,
            )
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
