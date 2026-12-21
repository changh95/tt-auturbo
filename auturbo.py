#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tt-auturbo CLI: End-to-End Model-Specific Bare-Metal Compiler & Formal Verifier.

Pipeline:
  Stage 1 (Frontend)  -> Stage 2 (AT-Graph)
  Stage 3 (AT-Turbo)  -> Stage 4 (AT-Verify)
  Stage 5 (AT-Emit + Gate 0 Static ELF Checks)
  Gate 1 (Proxy vs FP32) -> Gate 2 (ttsim-race 0 bit diff) -> Gate 3 (Blackhole p150 silicon)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from emitter.emit_p150 import emit_and_build_p150
from frontend.export_onnx import export_onnx_model
from ir.at_graph import ATGraph
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target, list_targets
from verifier.antt_cert import antt_available, verify_schedule_with_antt
from verifier.at_verify import verify_schedule


def cmd_compile_graph(
    graph: ATGraph,
    params: dict,
    target_id: str,
    out_dir: Path,
    weight_format: str | None = None,
    fidelity: int | None = None,
    max_tiles: int | None = None,
    verify_antt: bool = False,
    max_pin_bytes_per_tile: int | None = None,
) -> dict:
    spec = get_target(target_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph.save(out_dir / f"{graph.model_name}.atgraph.json")

    sched = schedule_graph(
        graph,
        spec,
        weight_format=weight_format,
        fidelity=fidelity,
        max_tiles=max_tiles,
        max_pin_bytes_per_tile=max_pin_bytes_per_tile,
    )
    sched.save(out_dir / f"{graph.model_name}.atschedule.json")

    verdict = verify_schedule(sched, spec, graph)
    print(verdict.summary())
    if not verdict.accepted:
        raise SystemExit(1)

    if (verify_antt or os.environ.get("AUTURBO_VERIFY_ANTT") == "1") and antt_available():
        cert_file = out_dir / f"{graph.model_name}.cert.antt"
        cres = verify_schedule_with_antt(sched, spec, kernel="both", save_cert_to=cert_file)
        if not cres.accepted:
            print(f"[AnTT Dual-Kernel Formal Gate] REJECTED\n{cres.stdout}\n{cres.stderr}")
            raise SystemExit(1)
        print(f"[AnTT Dual-Kernel Formal Gate] PASSED (antt-judge + Aeneas antt-proved, axioms: none) -> {cert_file.name}")

    print(
        f"[AT-Turbo Plan] layers={sched.summary['num_fused_layers']} "
        f"active_tiles={sched.summary['active_tiles']} "
        f"L1_pinned={sched.summary['l1_pinned_layers']}/{sched.summary['num_fused_layers']} "
        f"L1_used={sched.summary['l1_used_bytes_per_tile'] / 1024:.1f}/{spec.memory.l1_bytes_per_tile / 1024:.0f} KiB/tile "
        f"est_latency={sched.summary['predicted_latency_us']:.2f} us @ {spec.clock_ghz} GHz"
    )

    artifacts = emit_and_build_p150(sched, params, spec, out_dir)
    artifacts["schedule"] = sched
    artifacts["spec"] = spec
    return artifacts


def run_ttsim_race(
    host_bin: Path,
    ttimg_path: Path,
    sim_path: str,
    input_bin: Path | None = None,
    golden_bin: Path | None = None,
    profile: bool = True,
) -> None:
    env = dict(os.environ)
    env["TTSIM_NOC_RACE"] = "1"
    env["TTSIM_NOC_RACE_LIFO"] = "1"
    env["TTSIM_NOC_RACE_STEP"] = "1"
    cmd = [str(host_bin), "--weights", str(ttimg_path), "--sim", sim_path, "--check"]
    if profile:
        cmd.append("--profile")
    if input_bin is not None:
        cmd += ["--input", str(input_bin)]
    if golden_bin is not None:
        cmd += ["--golden", str(golden_bin)]
    print(f"[Gate 2: ttsim-race] Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="tt-auturbo model-specific bare-metal compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("targets", help="List available hardware TargetSpecs")

    p_onnx = sub.add_parser("compile-onnx", help="Compile a static batch=1 ONNX model")
    p_onnx.add_argument("onnx", type=Path)
    p_onnx.add_argument("--target", default="blackhole_p150")
    p_onnx.add_argument("--out", type=Path, required=True)
    p_onnx.add_argument("--weight-format", choices=["BF16", "BFP8", "BFP4"], default=None)
    p_onnx.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=None)
    p_onnx.add_argument("--max-tiles", type=int, default=None)
    p_onnx.add_argument("--run-sim", action="store_true")

    args = parser.parse_args()
    if args.cmd == "targets":
        for tid in list_targets():
            s = get_target(tid)
            print(f"{tid:20s} {s.display_name} ({s.grid.usable_tiles} tiles, {s.memory.l1_bytes_per_tile // 1024} KiB L1)")
        return 0

    if args.cmd == "compile-onnx":
        graph, params = export_onnx_model(args.onnx)
        arts = cmd_compile_graph(
            graph, params, args.target, args.out,
            weight_format=args.weight_format,
            fidelity=args.fidelity,
            max_tiles=args.max_tiles,
        )
        if args.run_sim:
            run_ttsim_race(arts["host_bin"], arts["ttimg"], arts["spec"].toolchain["ttsim_default_path"])
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
