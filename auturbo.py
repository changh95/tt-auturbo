#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tt-auturbo CLI and programmatic compilation entry point.

Runs the five-stage compilation pipeline:
  Stage 1 (Frontend) -> Stage 2 (AT-Graph) -> Stage 3 (AT-Turbo)
  -> Stage 4 (AT-Verify via Rust at-verify-rs) -> Stage 5 (AT-Emit)
followed by Gate 0 static ELF checks, Gate 1 host proxy validation,
Gate 2 ttsim-race simulation, and Gate 3 Blackhole p150b execution.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emitter.emit_p150 import emit_and_build_p150
from frontend.export_onnx import export_onnx_model
from ir.at_graph import ATGraph
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target, list_targets
from verifier.at_verify import verify_schedule


def cmd_compile_graph(
    graph: ATGraph,
    params: Dict[str, Any],
    target_id: str,
    out_dir: Path,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    max_pin_bytes_per_tile: Optional[int] = None,
) -> Dict[str, Any]:
    """Schedule, formally verify, emit, and build a bare-metal executable for an ATGraph.

    Args:
        graph: Validated static batch=1 SSA ATGraph.
        params: Mapping from parameter names to FP32 NumPy weight arrays.
        target_id: Registered hardware target identifier (e.g., ``"blackhole_p150"``).
        out_dir: Output directory for IR artifacts, firmware ELFs, weights, and host binary.
        weight_format: Optional default weight format override (``"BF16"``, ``"BFP8"``, ``"BFP4"``).
        fidelity: Optional default Tensix FPU math fidelity override (1..4).
        max_tiles: Optional upper bound on active Tensix tiles.
        max_pin_bytes_per_tile: Optional per-tile L1 weight pinning cap in bytes.

    Returns:
        Dictionary of emitted artifact paths plus the verified ``ATSchedule`` and ``TargetSpec``.
    """
    spec = get_target(target_id)
    out_dir = Path(out_dir).resolve()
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

    print(
        f"[AT-Turbo Plan] layers={sched.summary['num_fused_layers']} "
        f"active_tiles={sched.summary['active_tiles']} "
        f"L1_pinned={sched.summary['l1_pinned_layers']}/{sched.summary['num_linear_layers']} "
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
    input_bin: Optional[Path] = None,
    golden_bin: Optional[Path] = None,
    profile: bool = True,
) -> None:
    """Execute a compiled host binary under adversarial ttsim-race NoC reordering.

    Enables strict read-completion race detection (`TTSIM_NOC_RACE=1`, LIFO response
    reordering, and single-step clock progression) and asserts bit-exact parity
    against the lockstep C++ host proxy.

    Args:
        host_bin: Path to the compiled standalone ``auturbo_run`` executable.
        ttimg_path: Path to the packed ``.ttimg`` weight image.
        sim_path: Path to ``libttsim.so``.
        input_bin: Optional FP32 binary input file.
        golden_bin: Optional FP32 golden reference file for PCC reporting.
        profile: When True, prints per-layer cycle breakdown.
    """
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
    """Command-line entry point for inspecting targets and compiling ONNX models."""
    parser = argparse.ArgumentParser(description="tt-auturbo bare-metal compiler and formal verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("targets", help="List registered hardware TargetSpecs")

    p_onnx = sub.add_parser("compile-onnx", help="Compile a static batch=1 ONNX model")
    p_onnx.add_argument("onnx", type=Path, help="Input static batch=1 ONNX model path")
    p_onnx.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    p_onnx.add_argument("--out", type=Path, required=True, help="Output build directory")
    p_onnx.add_argument("--weight-format", choices=["BF16", "BFP8", "BFP4"], default=None)
    p_onnx.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=None)
    p_onnx.add_argument("--max-tiles", type=int, default=None)
    p_onnx.add_argument("--run-sim", action="store_true", help="Run Gate 2 ttsim-race verification")

    args = parser.parse_args()
    if args.cmd == "targets":
        for tid in list_targets():
            s = get_target(tid)
            print(f"{tid:20s} {s.display_name} ({s.grid.usable_tiles} tiles, {s.memory.l1_bytes_per_tile // 1024} KiB L1)")
        return 0

    if args.cmd == "compile-onnx":
        graph, params = export_onnx_model(args.onnx)
        arts = cmd_compile_graph(
            graph,
            params,
            args.target,
            args.out,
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
