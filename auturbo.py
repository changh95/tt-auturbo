#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tt-auturbo CLI and programmatic compilation entry point.

Runs the five-stage compilation pipeline:
  Stage 1 (Frontend) -> Stage 2 (AT-Graph) -> Stage 3 (AT-Turbo)
  -> Stage 4 (AT-Verify via Rust at-verify-rs) -> Stage 5 (AT-Emit)
followed by Gate 0 static ELF checks, Gate 1 host proxy validation,
Gate 2 ttsim-race simulation, and Gate 3 Blackhole p150b execution.

Subcommands:
  - ``targets``      List registered hardware TargetSpecs
  - ``compile-onnx`` Compile a static batch=1 ONNX model
  - ``compile-v2``   Compile a multi-stage ATGraphV2 JSON or manifest
  - ``superopt``     Run model-agnostic whole-graph superoptimization
  - ``verify-sim``   Run 3-tier hierarchical adversarial ttsim-race validation
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emitter.emit_p150 import emit_and_build_p150
from frontend.export_onnx import export_onnx_model
from ir.at_graph import ATGraph
from optimizer.scheduler import schedule_graph
from targets.target_spec import TargetSpec, get_target, list_targets
from verifier.at_verify import verify_schedule


def _extract_precision_map(result: Any) -> Dict[str, Any]:
    """Normalize the return value of an auto-quantizer into an ``op_id -> precision`` map."""
    if isinstance(result, dict):
        return dict(result)
    if hasattr(result, "precision_map"):
        return dict(result.precision_map)
    if hasattr(result, "op_precision"):
        return dict(result.op_precision)
    raise TypeError(f"Unsupported auto-quantizer result type {type(result).__name__!r}")


def _synthesize_calib_pair(graph: ATGraph, params: Dict[str, Any]) -> Tuple[Any, Any]:
    """Generate a deterministic FP32 calibration input and golden reference output."""
    import numpy as np

    in_name = graph.inputs[0]
    in_shape = tuple(int(d) for d in graph.tensors[in_name].shape)
    rng = np.random.default_rng(2026)
    calib_x = np.ascontiguousarray(rng.standard_normal(in_shape).astype(np.float32) * 0.25)

    try:
        from frontend.export_torch import eval_at_graph_fp32_extended

        outs = eval_at_graph_fp32_extended(graph, params, {in_name: calib_x})
    except Exception:
        from frontend.fold_fp32 import eval_at_graph_fp32

        outs = eval_at_graph_fp32(graph, params, {in_name: calib_x})
    golden_y = np.ascontiguousarray(outs[graph.outputs[0]], dtype=np.float32)
    return calib_x, golden_y


def _invoke_auto_quant(
    graph: ATGraph,
    params: Dict[str, Any],
    spec: TargetSpec,
    target_pcc: float,
) -> Optional[Dict[str, Any]]:
    """Invoke ``optimizer.auto_quant.auto_quantize_mixed_precision`` (or fallback) lazily."""
    import optimizer.auto_quant as aq_mod

    aq_fn = getattr(aq_mod, "auto_quantize_mixed_precision", None)
    if aq_fn is not None:
        sig = inspect.signature(aq_fn)
        pnames = sig.parameters
        kwargs: Dict[str, Any] = {}
        needs_calib = any(
            k in pnames and pnames[k].default is inspect.Parameter.empty
            for k in ("calib_inputs", "calib_input", "golden_outputs", "golden_output")
        )
        calib_x = None
        golden_y = None
        if needs_calib:
            calib_x, golden_y = _synthesize_calib_pair(graph, params)

        if "graph" in pnames:
            kwargs["graph"] = graph
        if "params" in pnames:
            kwargs["params"] = params
        if "spec" in pnames:
            kwargs["spec"] = spec
        elif "target_spec" in pnames:
            kwargs["target_spec"] = spec
        elif "target_id" in pnames:
            kwargs["target_id"] = spec.target_id
        if "target_pcc" in pnames:
            kwargs["target_pcc"] = float(target_pcc)
        elif "pcc_target" in pnames:
            kwargs["pcc_target"] = float(target_pcc)
        if calib_x is not None:
            if "calib_inputs" in pnames:
                kwargs["calib_inputs"] = [calib_x]
            elif "calib_input" in pnames:
                kwargs["calib_input"] = calib_x
            if "golden_outputs" in pnames:
                kwargs["golden_outputs"] = [golden_y]
            elif "golden_output" in pnames:
                kwargs["golden_output"] = golden_y
        return _extract_precision_map(aq_fn(**kwargs))

    fallback_fn = getattr(aq_mod, "auto_quantize_graph", None)
    if fallback_fn is not None:
        calib_x, golden_y = _synthesize_calib_pair(graph, params)
        res = fallback_fn(graph, params, spec, [calib_x], [golden_y], target_pcc=float(target_pcc))
        return _extract_precision_map(res)
    return None


def _apply_precision_map_to_graph(graph: ATGraph, precision_map: Dict[str, Any]) -> ATGraph:
    """Return a copy of ``graph`` with per-layer precision hints applied from ``precision_map``."""
    g_copy = copy.deepcopy(graph)
    for node in g_copy.nodes:
        if node.op_id not in precision_map:
            continue
        entry = precision_map[node.op_id]
        if isinstance(entry, tuple) and len(entry) >= 2:
            node.precision_hint = str(entry[0])
            node.attrs["fidelity_hint"] = int(entry[1])
        elif isinstance(entry, dict):
            fmt = entry.get("weight_format", entry.get("format", entry.get("precision")))
            if fmt is not None:
                node.precision_hint = str(fmt)
            if "fidelity" in entry and entry["fidelity"] is not None:
                node.attrs["fidelity_hint"] = int(entry["fidelity"])
        elif isinstance(entry, str):
            node.precision_hint = entry
    return g_copy


def cmd_compile_graph(
    graph: ATGraph,
    params: Dict[str, Any],
    target_id: str,
    out_dir: Path,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    max_pin_bytes_per_tile: Optional[int] = None,
    precision_map: Optional[Dict[str, Any]] = None,
    auto_quant_pcc: Optional[float] = None,
) -> Dict[str, Any]:
    """Schedule, formally verify, emit, and build a bare-metal executable for an ATGraph.

    Args:
        graph: Validated static batch=1 SSA ATGraph.
        params: Mapping from parameter names to FP32 NumPy weight arrays.
        target_id: Registered hardware target identifier (e.g., ``"blackhole_p150"``).
        out_dir: Output directory for IR artifacts, firmware ELFs, weights, and host binary.
        weight_format: Optional default weight format override (``"BF16"``, ``"BFP8"``, ``"BFP4"``, ``"BFP2"``).
        fidelity: Optional default Tensix FPU math fidelity override (1..4).
        max_tiles: Optional upper bound on active Tensix tiles.
        max_pin_bytes_per_tile: Optional per-tile L1 weight pinning cap in bytes.
        precision_map: Optional per-op precision override map passed to ``schedule_graph``.
        auto_quant_pcc: Optional minimum PCC target triggering offline mixed-precision auto-quantization.

    Returns:
        Dictionary of emitted artifact paths plus the verified ``ATSchedule`` and ``TargetSpec``.
    """
    spec = get_target(target_id)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    graph.save(out_dir / f"{graph.model_name}.atgraph.json")

    resolved_pmap = dict(precision_map) if precision_map is not None else None
    if auto_quant_pcc is not None and resolved_pmap is None:
        resolved_pmap = _invoke_auto_quant(graph, params, spec, float(auto_quant_pcc))

    sched_kwargs: Dict[str, Any] = {
        "weight_format": weight_format,
        "fidelity": fidelity,
        "max_tiles": max_tiles,
        "max_pin_bytes_per_tile": max_pin_bytes_per_tile,
    }
    sched_graph = graph
    if resolved_pmap is not None:
        if "precision_map" in inspect.signature(schedule_graph).parameters:
            sched_kwargs["precision_map"] = resolved_pmap
        else:
            sched_graph = _apply_precision_map_to_graph(graph, resolved_pmap)

    sched = schedule_graph(sched_graph, spec, **sched_kwargs)
    sched.save(out_dir / f"{graph.model_name}.atschedule.json")

    verdict = verify_schedule(sched, spec, sched_graph)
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
    if resolved_pmap is not None:
        artifacts["precision_map"] = resolved_pmap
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


def _load_graph_v2_from_json(path: Path) -> Any:
    """Load an ``ATGraphV2`` directly or via a ``.v2manifest.json`` reference."""
    from ir.regions import ATGraphV2

    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "regions" in raw:
        return ATGraphV2.from_dict(raw)
    if isinstance(raw, dict) and "graph_v2_path" in raw:
        ref = Path(raw["graph_v2_path"])
        if not ref.is_absolute():
            ref = path.parent / ref
        return ATGraphV2.load(ref)
    if isinstance(raw, dict) and "model_name" in raw:
        sibling = path.parent / f"{raw['model_name']}.atgraph_v2.json"
        if sibling.is_file():
            return ATGraphV2.load(sibling)
    raise ValueError(
        f"JSON file {path} is neither an ATGraphV2 ('regions' key) nor a manifest "
        "referencing an ATGraphV2 ('graph_v2_path' or sibling '<model>.atgraph_v2.json')."
    )


def _cmd_compile_v2(args: argparse.Namespace) -> int:
    """Execute the ``compile-v2`` multi-stage compilation subcommand."""
    from compiler.multistage import compile_graph_v2
    from ir.param_store import ParamStore

    in_path: Path = args.graph_v2 if args.graph_v2 is not None else args.manifest
    graph_v2 = _load_graph_v2_from_json(in_path)
    if args.params is not None:
        p_path = Path(args.params)
        if p_path.suffix == ".npz":
            import numpy as np

            with np.load(p_path) as data:
                graph_v2.param_store = ParamStore.from_dict(
                    {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}
                )
        else:
            graph_v2.param_store = ParamStore.from_safetensors(p_path)
    elif args.no_emit_binaries and graph_v2.param_store is not None:
        store = graph_v2.param_store
        has_unattached = any(
            (ref.source_kind == "memory" and k not in store._arrays)
            or (ref.source_kind == "lazy_fn" and k not in store._lazy_fns)
            for k in store.keys()
            for ref in (store.ref(k),)
        )
        if has_unattached:
            graph_v2.param_store = None

    res = compile_graph_v2(
        graph_v2,
        target_id=args.target,
        out_dir=args.out,
        weight_format=args.weight_fmt,
        fidelity=args.fidelity,
        emit_binaries=not args.no_emit_binaries,
        run_loop_opt=not args.no_loop_opt,
    )
    print(
        f"[compile-v2] model={res.model_name} target={res.target_id} "
        f"stages={len(res.stage_artifacts)} loops={len(res.loop_manifests)} "
        f"verified={res.all_verified} est_us={res.total_predicted_us:.2f} "
        f"dram={res.total_dram_bytes} B manifest={res.manifest_path}"
    )
    return 0 if res.all_verified else 1


def _cmd_superopt(args: argparse.Namespace) -> int:
    """Execute the ``superopt`` model-agnostic whole-graph superoptimization subcommand."""
    try:
        from optimizer.superopt import HilCalibration, superoptimize_graph
    except ModuleNotFoundError as exc:
        print(
            f"[superopt] ERROR: optimizer.superopt is unavailable ({exc}).",
            file=sys.stderr,
        )
        return 1

    if args.onnx is not None:
        graph, params = export_onnx_model(args.onnx)
    else:
        from tools.hierarchical_sim import _load_atgraph_and_params

        graph, params = _load_atgraph_and_params(args.graph, args.params)

    spec = get_target(args.target)
    hil_cal = None
    if args.hil_cal is not None:
        hil_cal = HilCalibration.load(args.hil_cal)

    sig = inspect.signature(superoptimize_graph)
    pnames = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "graph" in pnames:
        kwargs["graph"] = graph
    if "params" in pnames:
        kwargs["params"] = params
    if "spec" in pnames:
        kwargs["spec"] = spec
    elif "target_spec" in pnames:
        kwargs["target_spec"] = spec
    elif "target_id" in pnames:
        kwargs["target_id"] = args.target
    if "target_pcc" in pnames:
        kwargs["target_pcc"] = float(args.target_pcc)
    if "out_dir" in pnames:
        kwargs["out_dir"] = args.out
    elif "out_root" in pnames:
        kwargs["out_root"] = args.out
    if hil_cal is not None:
        for cal_key in ("calibration", "hil_calibration", "hil_cal", "cost_calibration"):
            if cal_key in pnames:
                kwargs[cal_key] = hil_cal
                break

    needs_calib = any(
        k in pnames and pnames[k].default is inspect.Parameter.empty
        for k in ("calib_input", "calib_inputs", "golden_output", "golden_outputs")
    )
    if needs_calib:
        calib_x, golden_y = _synthesize_calib_pair(graph, params)
        if "calib_inputs" in pnames:
            kwargs["calib_inputs"] = [calib_x]
        elif "calib_input" in pnames:
            kwargs["calib_input"] = calib_x
        if "golden_outputs" in pnames:
            kwargs["golden_outputs"] = [golden_y]
        elif "golden_output" in pnames:
            kwargs["golden_output"] = golden_y

    res = superoptimize_graph(**kwargs)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(res, "best_schedule") and res.best_schedule is not None:
        res.best_schedule.save(out_dir / f"{graph.model_name}.atschedule.json")
    if hasattr(res, "to_dict") and callable(res.to_dict):
        (out_dir / f"{graph.model_name}.superopt.json").write_text(
            json.dumps(res.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
    if hasattr(res, "best_candidate"):
        bc = res.best_candidate
        print(
            f"[superopt] model={graph.model_name} winner={bc.candidate_id} "
            f"fmt={bc.weight_format}/F{bc.fidelity} tiles={bc.max_active_tiles} "
            f"est_us={bc.predicted_us:.2f} pcc={bc.measured_pcc} "
            f"speedup={res.speedup_vs_default:.2f}x out={out_dir}"
        )
    elif hasattr(res, "summary") and callable(res.summary):
        print(res.summary())
    else:
        print(f"[superopt] Completed for {graph.model_name} on {args.target}: {res}")
    return 0


def _cmd_verify_sim(args: argparse.Namespace) -> int:
    """Execute the ``verify-sim`` hierarchical ttsim-race validation subcommand."""
    from tools.hierarchical_sim import _load_atgraph_and_params, run_hierarchical_ttsim

    if args.onnx is not None:
        graph, params = export_onnx_model(args.onnx)
    else:
        graph, params = _load_atgraph_and_params(args.graph, args.params)

    report = run_hierarchical_ttsim(
        graph,
        params,
        target_id=args.target,
        out_dir=args.out,
        tier=args.tier,
        weight_format=args.weight_fmt,
        fidelity=args.fidelity,
        max_layers=args.max_layers,
        max_tiles=args.max_tiles,
        sim_path=args.sim,
        pcc_min=args.pcc_min,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser for ``tt-auturbo``."""
    parser = argparse.ArgumentParser(description="tt-auturbo bare-metal compiler and formal verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("targets", help="List registered hardware TargetSpecs")

    p_onnx = sub.add_parser("compile-onnx", help="Compile a static batch=1 ONNX model")
    p_onnx.add_argument("onnx", type=Path, help="Input static batch=1 ONNX model path")
    p_onnx.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    p_onnx.add_argument("--out", type=Path, required=True, help="Output build directory")
    p_onnx.add_argument("--weight-format", choices=["BF16", "BFP8", "BFP4", "BFP2"], default=None)
    p_onnx.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=None)
    p_onnx.add_argument("--max-tiles", type=int, default=None)
    p_onnx.add_argument("--auto-quant-pcc", type=float, default=None, help="Auto-quantize mixed precision to meet PCC")
    p_onnx.add_argument("--run-sim", action="store_true", help="Run Gate 2 ttsim-race verification")

    p_v2 = sub.add_parser("compile-v2", help="Compile a multi-stage ATGraphV2 JSON or manifest")
    v2_src = p_v2.add_mutually_exclusive_group(required=True)
    v2_src.add_argument("--manifest", type=Path, help="Input v2 manifest or ATGraphV2 JSON path")
    v2_src.add_argument("--graph-v2", type=Path, help="Input serialized ATGraphV2 JSON path (.atgraph_v2.json)")
    p_v2.add_argument("--params", type=Path, default=None, help="Optional .npz or .safetensors weights for ATGraphV2")
    p_v2.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    p_v2.add_argument("--out", type=Path, required=True, help="Output build directory")
    p_v2.add_argument(
        "--weight-fmt",
        "--weight-format",
        dest="weight_fmt",
        choices=["BF16", "BFP8", "BFP4", "BFP2"],
        default="BFP8",
        help="Default weight format across device stages",
    )
    p_v2.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=2, help="Tensix FPU math fidelity (1..4)")
    p_v2.add_argument("--no-emit-binaries", action="store_true", help="Schedule and verify without emitting firmware")
    p_v2.add_argument("--no-loop-opt", action="store_true", help="Disable compile-time SSA loop-invariant code motion")

    p_opt = sub.add_parser("superopt", help="Run whole-graph superoptimization on an ONNX or ATGraph model")
    opt_src = p_opt.add_mutually_exclusive_group(required=True)
    opt_src.add_argument("--onnx", type=Path, help="Input static batch=1 ONNX model path")
    opt_src.add_argument("--graph", type=Path, help="Input serialized ATGraph JSON path (.atgraph.json)")
    p_opt.add_argument("--params", type=Path, default=None, help="Optional NPZ parameter archive for --graph")
    p_opt.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    p_opt.add_argument("--target-pcc", type=float, default=0.999, help="Minimum PCC accuracy target vs FP32")
    p_opt.add_argument("--out", type=Path, required=True, help="Output directory for superoptimized artifacts")
    p_opt.add_argument("--hil-cal", type=Path, default=None, help="Optional HIL CostModelCalibration JSON path")

    p_sim = sub.add_parser("verify-sim", help="Run 3-tier hierarchical adversarial ttsim-race validation")
    sim_src = p_sim.add_mutually_exclusive_group(required=True)
    sim_src.add_argument("--onnx", type=Path, help="Input static batch=1 ONNX model path")
    sim_src.add_argument(
        "--graph",
        "--atgraph",
        dest="graph",
        type=Path,
        help="Input serialized ATGraph JSON path (.atgraph.json)",
    )
    p_sim.add_argument("--params", type=Path, default=None, help="Optional NPZ parameter archive for --graph")
    p_sim.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    p_sim.add_argument("--out", type=Path, required=True, help="Output build directory")
    p_sim.add_argument("--tier", type=int, choices=[1, 2, 3], default=1, help="Validation tier (1=micro, 2=reduced, 3=full)")
    p_sim.add_argument("--max-layers", type=int, default=6, help="Maximum atomic cut-blocks for Tier 1/2 slicing")
    p_sim.add_argument(
        "--weight-fmt",
        "--weight-format",
        dest="weight_fmt",
        choices=["BF16", "BFP8", "BFP4", "BFP2"],
        default="BFP8",
        help="Default weight format",
    )
    p_sim.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=2, help="Tensix FPU math fidelity")
    p_sim.add_argument("--max-tiles", type=int, default=None, help="Optional cap on active Tensix tiles")
    p_sim.add_argument("--sim", type=str, default=None, help="Optional override path to libttsim.so")
    p_sim.add_argument("--pcc-min", type=float, default=0.0, help="Minimum required PCC vs FP32 golden")
    p_sim.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point for inspecting targets, compiling, superoptimizing, and verifying."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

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
            auto_quant_pcc=args.auto_quant_pcc,
        )
        if args.run_sim:
            run_ttsim_race(arts["host_bin"], arts["ttimg"], arts["spec"].toolchain["ttsim_default_path"])
        return 0

    if args.cmd == "compile-v2":
        return _cmd_compile_v2(args)

    if args.cmd == "superopt":
        return _cmd_superopt(args)

    if args.cmd == "verify-sim":
        return _cmd_verify_sim(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
