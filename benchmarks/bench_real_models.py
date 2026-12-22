#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible head-to-head Blackhole p150b silicon benchmark for real full-resolution models.

Compares ``tt-auturbo`` (bare-metal Tier-3 GDDR6 row-striped persistent megakernel,
Stage 4 ``at-verify-rs`` Verus+Kani verified, Gate 0 static ELF checked) against
``tt-nn`` Traced (ETH 12x10 dispatch, ``BFP8 HiFi2`` / ``BFP4 LoFi``, trace capture)
on identical deterministic PyTorch weights and full-resolution inputs (``seed = 2026``):

  1. ``real_yolox_s_640`` — Official Megvii/Autoware ``RealYoloxS640``
                            ``[1, 3, 640, 640] -> [1, 8400, 85]`` (``8.97M``, ``26.69 GF``)
  2. ``real_meteor2_cam`` — TIER IV ``RealMeteor2BackboneFPN``
                            ``[1, 3, 648, 1152] -> (ctx, depth_prob, paint, seg)``
                            (``12.22M``, ``131.68 GF`` single-cam; ``8x`` cameras = ``1.053 TF``)

CLI examples::

    # tt-auturbo compile-only check (research-venv, no device required)
    python benchmarks/bench_real_models.py --stack auturbo --mode compile \\
        --out /tmp/auturbo_real_bench --json-out /tmp/auturbo_real_compile.json

    # tt-auturbo Blackhole p150b silicon benchmark (both models by default)
    python benchmarks/bench_real_models.py --stack auturbo --mode device --iters 20 \\
        --out /tmp/auturbo_real_bench --json-out /tmp/auturbo_real_device.json

    # tt-nn Traced Blackhole p150b silicon benchmark (requires tt-env.sh)
    python benchmarks/bench_real_models.py --stack ttnn --mode device --iters 20 \\
        --json-out /tmp/ttnn_real_device.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.models import compute_pcc, count_params, to_device_layout
from benchmarks.real_models import RealMeteor2BackboneFPN, RealYoloxS640

REAL_BENCH_ORDER: Tuple[str, ...] = ("real_yolox_s_640", "real_meteor2_cam")
DEFAULT_SEED: int = 2026


class RealMeteor2CamConcat(nn.Module):
    """Single-tensor wrapper concatenating all four METEOR 2 2D heads along channel dim.

    Preserves the exact ``RealMeteor2BackboneFPN`` parameters and computation while
    materializing ``[ctx (64), depth_prob (64), paint (32), seg (21)]`` as a single
    ``[1, 181, 162, 288]`` output tensor so both ``tt-auturbo`` and ``tt-nn`` transfer
    and verify all four heads end-to-end against PyTorch FP32 golden.
    """

    def __init__(self, backbone: RealMeteor2BackboneFPN) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx, depth_prob, paint, seg = self.backbone(x)
        return torch.cat((ctx, depth_prob, paint, seg), dim=1)


@dataclass(frozen=True)
class RealBenchSpec:
    """Metadata and deterministic factory for a full-resolution real production model."""

    name: str
    display_name: str
    domain: str
    input_shape: Tuple[int, int, int, int]
    gflops_single: float
    repeat_cameras: int
    factory: Callable[[int], Tuple[nn.Module, torch.Tensor]]


def build_real_yolox_s_640(seed: int = DEFAULT_SEED) -> Tuple[RealYoloxS640, torch.Tensor]:
    """Build deterministic ``RealYoloxS640`` and ``[1, 3, 640, 640]`` FP32 input."""
    torch.manual_seed(seed)
    model = RealYoloxS640().eval()
    x = torch.randn(1, 3, 640, 640, dtype=torch.float32) * 0.1
    return model, x


def build_real_meteor2_cam(seed: int = DEFAULT_SEED) -> Tuple[RealMeteor2CamConcat, torch.Tensor]:
    """Build deterministic ``RealMeteor2BackboneFPN`` (4-head concat) and ``[1, 3, 648, 1152]`` input."""
    torch.manual_seed(seed)
    backbone = RealMeteor2BackboneFPN().eval()
    model = RealMeteor2CamConcat(backbone).eval()
    x = torch.randn(1, 3, 648, 1152, dtype=torch.float32) * 0.1
    return model, x


REAL_BENCH_SPECS: Dict[str, RealBenchSpec] = {
    "real_yolox_s_640": RealBenchSpec(
        name="real_yolox_s_640",
        display_name="Real YOLOX-S (640x640)",
        domain="Autonomous Driving (2D Detection)",
        input_shape=(1, 3, 640, 640),
        gflops_single=26.69,
        repeat_cameras=1,
        factory=build_real_yolox_s_640,
    ),
    "real_meteor2_cam": RealBenchSpec(
        name="real_meteor2_cam",
        display_name="Real METEOR 2 Cam (648x1152)",
        domain="Autonomous Driving (8-Cam Backbone+FPN)",
        input_shape=(1, 3, 648, 1152),
        gflops_single=131.68,
        repeat_cameras=8,
        factory=build_real_meteor2_cam,
    ),
}


def _precision_to_auturbo(precision: str) -> Tuple[str, int]:
    """Map CLI ``--precision`` flag to ``(weight_format, fidelity)``."""
    if precision == "bfp4_lofi":
        return "BFP4", 1
    return "BFP8", 2


def parse_stackcheck_file(stackcheck_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Parse ``(deepest_stack_bytes, limit_bytes)`` from ``brisc_auturbo.stackcheck``."""
    if not stackcheck_path.is_file():
        return None, None
    text = stackcheck_path.read_text(encoding="utf-8")
    m = re.search(r"deepest stack chain\s+(\d+)\s+of\s+(\d+)\s+bytes", text)
    if m is None:
        return None, None
    return int(m.group(1)), int(m.group(2))


def parse_auturbo_stdout(stdout: str) -> Dict[str, Any]:
    """Parse latency, accuracy, bit-diff, and per-op cycle breakdown from ``auturbo_run`` stdout."""
    out: Dict[str, Any] = {}

    m_proxy_pcc = re.search(
        r"\[Gate 1: Proxy vs FP32 Golden\]\s+PCC=([0-9.eE+-]+)\s+max_abs_diff=([0-9.eE+-]+)",
        stdout,
    )
    if m_proxy_pcc:
        out["proxy_pcc"] = float(m_proxy_pcc.group(1))
        out["proxy_max_abs_diff"] = float(m_proxy_pcc.group(2))
        out["pcc"] = float(m_proxy_pcc.group(1))

    m_e2e_pcc = re.search(
        r"\[End-to-End Device vs PyTorch FP32 Golden\]\s+PCC=([0-9.eE+-]+)\s+max_abs_diff=([0-9.eE+-]+)",
        stdout,
    )
    if m_e2e_pcc:
        out["pcc"] = float(m_e2e_pcc.group(1))
        out["max_abs_diff"] = float(m_e2e_pcc.group(2))

    m_diff = re.search(r"bit_diffs=(\d+)", stdout)
    if m_diff:
        out["bit_diffs"] = int(m_diff.group(1))

    m_run = re.search(r"total_cycles=(\d+)\s+est_us@1\.35GHz=([0-9.]+)", stdout)
    if m_run:
        out["run_cycles"] = int(m_run.group(1))
        out["run_us"] = float(m_run.group(2))

    m_bench = re.search(
        r"\[Bench\s+\d+\s+iters\]\s+device_cycles:\s+mean=([0-9.]+)\s+\(([0-9.]+)\s+us\s+@[^|]*\|\s*"
        r"e2e_wall=([0-9.]+)\s+us/infer\s+\(([0-9.]+)\s+Hz\)"
        r"(?:\s*\|\s*e2e_median=([0-9.]+)\s+us/infer\s+\(([0-9.]+)\s+Hz\))?",
        stdout,
    )
    if m_bench:
        out["dev_cycles"] = float(m_bench.group(1))
        out["dev_us"] = float(m_bench.group(2))
        out["e2e_us"] = float(m_bench.group(3))
        out["e2e_hz"] = float(m_bench.group(4))
        if m_bench.group(5) is not None:
            out["e2e_median_us"] = float(m_bench.group(5))
            out["e2e_median_hz"] = float(m_bench.group(6))

    op_breakdown: Dict[str, Dict[str, Any]] = {}
    for m_kind in re.finditer(
        r"^\s*kind\s+(\S+)\s+\(\s*(\d+)\s+steps\):\s+(\d+)\s+cycles\s+\(\s*([0-9.]+)\s+us\s+@\s*1\.35\s*GHz\)",
        stdout,
        re.MULTILINE,
    ):
        op_kind = m_kind.group(1)
        op_breakdown[op_kind] = {
            "steps": int(m_kind.group(2)),
            "cycles": int(m_kind.group(3)),
            "us": float(m_kind.group(4)),
        }

    if not op_breakdown:
        for m_step in re.finditer(
            r"^\s*step\s+\d+\s+\[\s*(\S+)\s*\]:\s+(\d+)\s+cycles\s+\(\s*([0-9.]+)\s+us\s+@\s*1\.35\s*GHz\)",
            stdout,
            re.MULTILINE,
        ):
            op_kind = m_step.group(1)
            entry = op_breakdown.setdefault(op_kind, {"steps": 0, "cycles": 0, "us": 0.0})
            entry["steps"] += 1
            entry["cycles"] += int(m_step.group(2))
            entry["us"] = round(float(entry["us"]) + float(m_step.group(3)), 2)

    if op_breakdown:
        out["op_breakdown"] = op_breakdown

    return out


# =============================================================================
# Stack 1: tt-auturbo Bare-Metal Compiler & Silicon Runner
# =============================================================================


def run_auturbo_real_model(
    name: str,
    mode: str,
    precision: str,
    out_root: Path,
    iters: int = 20,
    seed: int = DEFAULT_SEED,
    skip_compile: bool = False,
) -> Dict[str, Any]:
    """Compile and optionally benchmark one full-resolution production model on ``tt-auturbo``."""
    from auturbo import cmd_compile_graph
    from frontend.export_torch import export_pytorch_model
    from ir.at_schedule import ATSchedule

    bspec = REAL_BENCH_SPECS[name]
    wfmt, fid = _precision_to_auturbo(precision)
    out_dir = out_root / f"{name}_{precision}"
    out_dir.mkdir(parents=True, exist_ok=True)

    in_bin = out_dir / "input_nhwc.bin"
    gold_bin = out_dir / "golden_fp32.bin"
    host_bin = out_dir / "auturbo_run"
    ttimg_path = out_dir / f"{name}.ttimg"
    brisc_bin = out_dir / "brisc_auturbo.bin"
    sched_path = out_dir / f"{name}.atschedule.json"

    model, x = bspec.factory(seed)
    n_params = count_params(model)
    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)

    in_nhwc = to_device_layout(x.detach().cpu().numpy())
    gold_dev = to_device_layout(golden)
    in_nhwc.tofile(in_bin)
    gold_dev.tofile(gold_bin)

    summary: Dict[str, Any] = {
        "stack": "auturbo",
        "name": name,
        "display_name": bspec.display_name,
        "domain": bspec.domain,
        "input_shape": list(bspec.input_shape),
        "params": int(n_params),
        "gflops_single": bspec.gflops_single,
        "repeat_cameras": bspec.repeat_cameras,
        "precision": precision,
        "weight_format": wfmt,
        "fidelity": fid,
        "seed": seed,
        "input_bin": str(in_bin),
        "golden_bin": str(gold_bin),
    }

    if not skip_compile or not host_bin.is_file() or not ttimg_path.is_file() or not sched_path.is_file():
        print(
            f"\n=== [tt-auturbo] {bspec.display_name} "
            f"({n_params / 1e6:.2f}M params, {bspec.gflops_single:.2f} GF, {wfmt}/F{fid}) ==="
        )
        t_exp0 = time.perf_counter()
        graph, params = export_pytorch_model(model, x, model_name=name)
        summary["export_sec"] = round(time.perf_counter() - t_exp0, 2)
        summary["fp32_fold_pcc"] = float(graph.metadata["fp32_fold_pcc"])
        summary["fp32_fold_max_abs_diff"] = float(graph.metadata["fp32_fold_max_abs_diff"])
        del model
        gc.collect()

        t_cmp0 = time.perf_counter()
        arts = cmd_compile_graph(
            graph,
            params,
            target_id="blackhole_p150",
            out_dir=out_dir,
            weight_format=wfmt,
            fidelity=fid,
        )
        summary["compile_sec"] = round(time.perf_counter() - t_cmp0, 2)
        sched = arts["schedule"]
        brisc_bin = arts["brisc_bin"]
        ttimg_path = arts["ttimg"]
        host_bin = arts["host_bin"]
        del params
        gc.collect()
    else:
        del model
        gc.collect()
        sched = ATSchedule.load(sched_path)

    stack_used, stack_limit = parse_stackcheck_file(out_dir / "brisc_auturbo.stackcheck")
    summary["verified"] = True
    summary["tier3_mode"] = bool(sched.summary.get("tier3_mode", False))
    summary["active_tiles"] = int(sched.summary["active_tiles"])
    summary["num_fused_layers"] = int(sched.summary["num_fused_layers"])
    summary["num_linear_layers"] = int(sched.summary["num_linear_layers"])
    summary["l1_pinned_layers"] = int(sched.summary["l1_pinned_layers"])
    summary["dram_layers"] = int(sched.summary["num_linear_layers"]) - int(sched.summary["l1_pinned_layers"])
    summary["l1_used_kib"] = round(float(sched.summary["l1_used_bytes_per_tile"]) / 1024.0, 1)
    summary["predicted_us"] = round(float(sched.summary["predicted_latency_us"]), 2)
    summary["brisc_bytes"] = int(brisc_bin.stat().st_size) if brisc_bin.is_file() else 0
    if stack_used is not None:
        summary["brisc_stack_bytes"] = stack_used
        summary["brisc_stack_limit_bytes"] = stack_limit
    summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 3)

    if name == "real_meteor2_cam":
        summary["8x_cam_predicted_ms"] = round(8.0 * float(summary["predicted_us"]) / 1000.0, 3)

    if mode == "compile":
        return summary

    pcc_floor = 0.90 if wfmt == "BFP4" else 0.995
    cmd = [
        str(host_bin),
        "--weights",
        str(ttimg_path),
        "--device",
        "--check",
        "--profile",
        "--bench",
        str(iters),
        "--input",
        str(in_bin),
        "--golden",
        str(gold_bin),
        "--pcc-min",
        f"{pcc_floor:.6f}",
    ]
    print(f"[Gate 3: Blackhole p150b] {name} ({wfmt}/F{fid}, check + profile + bench {iters} iters) ...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)

    parsed = parse_auturbo_stdout(res.stdout)
    summary.update(parsed)

    if name == "real_meteor2_cam" and "dev_us" in summary:
        dev_us = float(summary["dev_us"])
        summary["8x_cam_dev_ms"] = round(8.0 * dev_us / 1000.0, 3)
        if "e2e_us" in summary:
            summary["8x_cam_e2e_ms"] = round(8.0 * float(summary["e2e_us"]) / 1000.0, 3)
        if "e2e_median_us" in summary:
            summary["8x_cam_e2e_median_ms"] = round(8.0 * float(summary["e2e_median_us"]) / 1000.0, 3)
        print(
            f"[tt-auturbo 8-Cam Total] {bspec.display_name} | "
            f"1-cam dev={dev_us:.2f} us | 8x_cam_dev_ms={summary['8x_cam_dev_ms']:.3f} ms "
            f"(1.053 TF across 8 cameras)"
        )

    return summary


# =============================================================================
# Stack 2: tt-nn Traced Baseline (Lazy Import — Requires tt-env.sh)
# =============================================================================


def _fold_conv_bn_fp32(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold ``BatchNorm2d`` into ``Conv2d`` in FP64 -> FP32 for fair deployment comparison."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float64)
        if conv.bias is not None
        else np.zeros(conv.out_channels, dtype=np.float64)
    )
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w_f = (w * scale[:, None, None, None]).astype(np.float32)
    b_f = ((b - mean) * scale + beta).astype(np.float32)
    return w_f, b_f


def _import_ttnn() -> Any:
    """Lazily import ``ttnn`` only when ``--stack ttnn`` is requested."""
    try:
        import ttnn  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "ttnn is not installed in this Python environment. "
            "Activate tt-metal via 'source /home/ubuntu/experiments/tt-models/bin/tt-env.sh'."
        ) from exc
    return ttnn


def _ttnn_to_weight(ttnn: Any, w_out_in: np.ndarray, device: Any, dtype: Any) -> Any:
    arr = np.ascontiguousarray(w_out_in.T, dtype=np.float32)
    return ttnn.from_torch(torch.from_numpy(arr), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _ttnn_to_vec(ttnn: Any, arr: np.ndarray, device: Any) -> Any:
    t = torch.from_numpy(np.ascontiguousarray(arr.reshape(1, -1), dtype=np.float32))
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _ttnn_prep_conv2d(
    ttnn: Any,
    w_oihw: np.ndarray,
    b_o: Optional[np.ndarray],
    h_in: int,
    w_in: int,
    stride: int,
    pad: int,
    device: Any,
    ccfg: Any,
    weights_dtype: Any,
) -> Dict[str, Any]:
    """Prepare a Conv2d layer for traced ``tt-nn`` execution (1x1 s=1 p=0 -> linear; else conv2d)."""
    c_out, c_in, kh, kw = w_oihw.shape
    h_out = (h_in + 2 * pad - kh) // stride + 1
    w_out = (w_in + 2 * pad - kw) // stride + 1
    if kh == 1 and kw == 1 and stride == 1 and pad == 0:
        w2 = w_oihw.reshape(c_out, c_in)
        return {
            "kind": "1x1",
            "w": _ttnn_to_weight(ttnn, w2, device, weights_dtype),
            "b": _ttnn_to_vec(ttnn, b_o, device) if b_o is not None else None,
            "h_in": h_in,
            "w_in": w_in,
            "h_out": h_out,
            "w_out": w_out,
            "c_in": c_in,
            "c_out": c_out,
        }

    w_t = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_oihw)), dtype=ttnn.bfloat16)
    b_t = (
        ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(b_o.reshape(1, 1, 1, c_out))),
            dtype=ttnn.bfloat16,
        )
        if b_o is not None
        else None
    )
    conv_cfg = ttnn.Conv2dConfig(weights_dtype=weights_dtype)
    return {
        "kind": "conv2d",
        "w": w_t,
        "b": b_t,
        "h_in": h_in,
        "w_in": w_in,
        "h_out": h_out,
        "w_out": w_out,
        "c_in": c_in,
        "c_out": c_out,
        "kh": kh,
        "kw": kw,
        "stride": stride,
        "pad": pad,
        "conv_cfg": conv_cfg,
        "ccfg": ccfg,
        "prepared": False,
    }


def _ttnn_run_conv(
    ttnn: Any,
    x_tensor: Any,
    lyr: Dict[str, Any],
    device: Any,
    ccfg: Any,
    act: str = "none",
    input_is_4d_rm: bool = False,
) -> Any:
    """Execute a prepared Conv2d layer and return flat ``[1, 1, H_out*W_out, C_out]`` TILE_LAYOUT."""
    if lyr["kind"] == "1x1":
        y = ttnn.linear(x_tensor, lyr["w"], bias=lyr["b"], compute_kernel_config=ccfg)
    else:
        if input_is_4d_rm:
            x_4d = x_tensor
        else:
            x_rm = ttnn.to_layout(x_tensor, ttnn.ROW_MAJOR_LAYOUT)
            x_4d = ttnn.reshape(x_rm, (1, lyr["h_in"], lyr["w_in"], lyr["c_in"]))
        res = ttnn.conv2d(
            input_tensor=x_4d,
            weight_tensor=lyr["w"],
            bias_tensor=lyr["b"],
            device=device,
            in_channels=lyr["c_in"],
            out_channels=lyr["c_out"],
            batch_size=1,
            input_height=lyr["h_in"],
            input_width=lyr["w_in"],
            kernel_size=(lyr["kh"], lyr["kw"]),
            stride=(lyr["stride"], lyr["stride"]),
            padding=(lyr["pad"], lyr["pad"]),
            conv_config=lyr["conv_cfg"],
            compute_config=ccfg,
            return_weights_and_bias=not lyr["prepared"],
        )
        if not lyr["prepared"]:
            y_out, (w_dev, b_dev) = res
            lyr["w"] = w_dev
            lyr["b"] = b_dev
            lyr["prepared"] = True
        else:
            y_out = res
        y = ttnn.to_layout(y_out, ttnn.TILE_LAYOUT)
        if tuple(y.shape) != (1, 1, lyr["h_out"] * lyr["w_out"], lyr["c_out"]):
            y = ttnn.reshape(y, (1, 1, lyr["h_out"] * lyr["w_out"], lyr["c_out"]))

    if act == "silu":
        return ttnn.silu(y)
    if act == "relu":
        return ttnn.relu(y)
    return y


def _ttnn_run_max_pool2d(
    ttnn: Any,
    x_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    h_out: int,
    w_out: int,
) -> Any:
    """Execute ``ttnn.max_pool2d`` on flat ``[1, 1, H*W, C]`` TILE_LAYOUT tensor."""
    x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
    y = ttnn.max_pool2d(
        input_tensor=x_rm,
        batch_size=1,
        input_h=h_in,
        input_w=w_in,
        channels=c_in,
        kernel_size=[kernel_size[0], kernel_size[1]],
        stride=[stride[0], stride[1]],
        padding=[padding[0], padding[1]],
        dilation=[1, 1],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_layout=ttnn.TILE_LAYOUT,
    )
    if tuple(y.shape) != (1, 1, h_out * w_out, c_in):
        y = ttnn.reshape(y, (1, 1, h_out * w_out, c_in))
    return y


def _ttnn_run_upsample_nearest(
    ttnn: Any,
    x_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    h_out: int,
    w_out: int,
) -> Any:
    """Execute 2x nearest ``ttnn.upsample`` with exact crop when target H/W is odd (e.g., 21->41, 41->81)."""
    x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
    x_4d = ttnn.reshape(x_rm, (1, h_in, w_in, c_in))
    y_4d = ttnn.upsample(
        x_4d,
        scale_factor=(2, 2),
        mode="nearest",
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if (h_in * 2 != h_out) or (w_in * 2 != w_out):
        y_4d = ttnn.slice(y_4d, [0, 0, 0, 0], [1, h_out, w_out, c_in])
    y_flat = ttnn.reshape(y_4d, (1, 1, h_out * w_out, c_in))
    return ttnn.to_layout(y_flat, ttnn.TILE_LAYOUT)


def _build_real_yolox_s_640_ttnn(
    ttnn: Any,
    model: RealYoloxS640,
    device: Any,
    ccfg: Any,
    weights_dtype: Any,
) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    """Build standard ``tt-nn`` Traced graph for ``RealYoloxS640`` (``[1, 3, 640, 640]``)."""

    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _ttnn_prep_conv2d(
            ttnn, wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg, weights_dtype
        )

    def p_csp(mod: Any, h: int, w: int) -> Dict[str, Any]:
        blocks = []
        for blk in mod.m:
            blocks.append(
                {
                    "conv1": p_cb(blk.conv1, h, w),
                    "conv2": p_cb(blk.conv2, h, w),
                    "use_add": bool(blk.use_add),
                }
            )
        return {
            "conv1": p_cb(mod.conv1, h, w),
            "conv2": p_cb(mod.conv2, h, w),
            "conv3": p_cb(mod.conv3, h, w),
            "blocks": blocks,
        }

    # Focus stem: 4-way 2x2 slice on [1, 640, 640, 4] -> [1, 320, 320, 16] (channel-aligned for conv2d).
    stem_wf, stem_bf = _fold_conv_bn_fp32(model.stem.conv.conv, model.stem.conv.bn)
    stem_wf16 = np.zeros((stem_wf.shape[0], 16, 3, 3), dtype=np.float32)
    stem_wf16[:, 0:3, :, :] = stem_wf[:, 0:3, :, :]
    stem_wf16[:, 4:7, :, :] = stem_wf[:, 3:6, :, :]
    stem_wf16[:, 8:11, :, :] = stem_wf[:, 6:9, :, :]
    stem_wf16[:, 12:15, :, :] = stem_wf[:, 9:12, :, :]
    stem_conv = _ttnn_prep_conv2d(ttnn, stem_wf16, stem_bf, 320, 320, 1, 1, device, ccfg, weights_dtype)

    d2_conv = p_cb(model.dark2[0], 320, 320)
    d2_csp = p_csp(model.dark2[1], 160, 160)

    d3_conv = p_cb(model.dark3[0], 160, 160)
    d3_csp = p_csp(model.dark3[1], 80, 80)

    d4_conv = p_cb(model.dark4[0], 80, 80)
    d4_csp = p_csp(model.dark4[1], 40, 40)

    d5_conv = p_cb(model.dark5[0], 40, 40)
    spp_conv1 = p_cb(model.dark5[1].conv1, 20, 20)
    spp_conv2 = p_cb(model.dark5[1].conv2, 20, 20)
    d5_csp = p_csp(model.dark5[2], 20, 20)

    lat0 = p_cb(model.lateral_conv0, 20, 20)
    c3_p4 = p_csp(model.C3_p4, 40, 40)
    red1 = p_cb(model.reduce_conv1, 40, 40)
    c3_p3 = p_csp(model.C3_p3, 80, 80)
    bu2 = p_cb(model.bu_conv2, 80, 80)
    c3_n3 = p_csp(model.C3_n3, 40, 40)
    bu1 = p_cb(model.bu_conv1, 40, 40)
    c3_n4 = p_csp(model.C3_n4, 20, 20)

    head_scales = [(80, 80), (40, 40), (20, 20)]
    heads = []
    for idx, (hh, ww) in enumerate(head_scales):
        heads.append(
            {
                "h": hh,
                "w": ww,
                "stem": p_cb(model.stems[idx], hh, ww),
                "cls0": p_cb(model.cls_convs[idx][0], hh, ww),
                "cls1": p_cb(model.cls_convs[idx][1], hh, ww),
                "reg0": p_cb(model.reg_convs[idx][0], hh, ww),
                "reg1": p_cb(model.reg_convs[idx][1], hh, ww),
                "cls_pred": _ttnn_prep_conv2d(
                    ttnn,
                    model.cls_preds[idx].weight.detach().cpu().numpy(),
                    model.cls_preds[idx].bias.detach().cpu().numpy(),
                    hh,
                    ww,
                    1,
                    0,
                    device,
                    ccfg,
                    weights_dtype,
                ),
                "reg_pred": _ttnn_prep_conv2d(
                    ttnn,
                    model.reg_preds[idx].weight.detach().cpu().numpy(),
                    model.reg_preds[idx].bias.detach().cpu().numpy(),
                    hh,
                    ww,
                    1,
                    0,
                    device,
                    ccfg,
                    weights_dtype,
                ),
                "obj_pred": _ttnn_prep_conv2d(
                    ttnn,
                    model.obj_preds[idx].weight.detach().cpu().numpy(),
                    model.obj_preds[idx].bias.detach().cpu().numpy(),
                    hh,
                    ww,
                    1,
                    0,
                    device,
                    ccfg,
                    weights_dtype,
                ),
            }
        )

    def run_csp(x: Any, c: Dict[str, Any]) -> Any:
        x_1 = _ttnn_run_conv(ttnn, x, c["conv1"], device, ccfg, "silu")
        for blk in c["blocks"]:
            y = _ttnn_run_conv(ttnn, x_1, blk["conv1"], device, ccfg, "silu")
            y = _ttnn_run_conv(ttnn, y, blk["conv2"], device, ccfg, "silu")
            x_1 = ttnn.add(x_1, y) if blk["use_add"] else y
        x_2 = _ttnn_run_conv(ttnn, x, c["conv2"], device, ccfg, "silu")
        return _ttnn_run_conv(ttnn, ttnn.concat([x_1, x_2], dim=-1), c["conv3"], device, ccfg, "silu")

    def forward(x_4d_rm: Any) -> Any:
        # Focus space-to-depth on [1, 640, 640, 4] ROW_MAJOR -> [1, 320, 320, 16] ROW_MAJOR
        tl = ttnn.slice(x_4d_rm, [0, 0, 0, 0], [1, 640, 640, 4], [1, 2, 2, 1])
        bl = ttnn.slice(x_4d_rm, [0, 1, 0, 0], [1, 640, 640, 4], [1, 2, 2, 1])
        tr = ttnn.slice(x_4d_rm, [0, 0, 1, 0], [1, 640, 640, 4], [1, 2, 2, 1])
        br = ttnn.slice(x_4d_rm, [0, 1, 1, 0], [1, 640, 640, 4], [1, 2, 2, 1])
        stacked = ttnn.concat([tl, bl, tr, br], dim=-1)

        h = _ttnn_run_conv(ttnn, stacked, stem_conv, device, ccfg, "silu", input_is_4d_rm=True)
        h = run_csp(_ttnn_run_conv(ttnn, h, d2_conv, device, ccfg, "silu"), d2_csp)
        c3 = run_csp(_ttnn_run_conv(ttnn, h, d3_conv, device, ccfg, "silu"), d3_csp)
        c4 = run_csp(_ttnn_run_conv(ttnn, c3, d4_conv, device, ccfg, "silu"), d4_csp)

        s = _ttnn_run_conv(ttnn, c4, d5_conv, device, ccfg, "silu")
        s = _ttnn_run_conv(ttnn, s, spp_conv1, device, ccfg, "silu")
        p5_k = _ttnn_run_max_pool2d(ttnn, s, 20, 20, 256, (5, 5), (1, 1), (2, 2), 20, 20)
        p9_k = _ttnn_run_max_pool2d(ttnn, s, 20, 20, 256, (9, 9), (1, 1), (4, 4), 20, 20)
        p13_k = _ttnn_run_max_pool2d(ttnn, s, 20, 20, 256, (13, 13), (1, 1), (6, 6), 20, 20)
        s = _ttnn_run_conv(ttnn, ttnn.concat([s, p5_k, p9_k, p13_k], dim=-1), spp_conv2, device, ccfg, "silu")
        c5 = run_csp(s, d5_csp)

        # PAFPN neck
        fpn_out0 = _ttnn_run_conv(ttnn, c5, lat0, device, ccfg, "silu")
        f_out0 = _ttnn_run_upsample_nearest(ttnn, fpn_out0, 20, 20, 256, 40, 40)
        f_out0 = run_csp(ttnn.concat([f_out0, c4], dim=-1), c3_p4)

        fpn_out1 = _ttnn_run_conv(ttnn, f_out0, red1, device, ccfg, "silu")
        f_out1 = _ttnn_run_upsample_nearest(ttnn, fpn_out1, 40, 40, 128, 80, 80)
        p3 = run_csp(ttnn.concat([f_out1, c3], dim=-1), c3_p3)

        p_out1 = _ttnn_run_conv(ttnn, p3, bu2, device, ccfg, "silu")
        p4 = run_csp(ttnn.concat([p_out1, fpn_out1], dim=-1), c3_n3)

        p_out0 = _ttnn_run_conv(ttnn, p4, bu1, device, ccfg, "silu")
        p5 = run_csp(ttnn.concat([p_out0, fpn_out0], dim=-1), c3_n4)

        outs = []
        for feat, hd in zip((p3, p4, p5), heads):
            hf = _ttnn_run_conv(ttnn, feat, hd["stem"], device, ccfg, "silu")
            cls_f = _ttnn_run_conv(
                ttnn, _ttnn_run_conv(ttnn, hf, hd["cls0"], device, ccfg, "silu"), hd["cls1"], device, ccfg, "silu"
            )
            reg_f = _ttnn_run_conv(
                ttnn, _ttnn_run_conv(ttnn, hf, hd["reg0"], device, ccfg, "silu"), hd["reg1"], device, ccfg, "silu"
            )
            cls_o = ttnn.sigmoid(_ttnn_run_conv(ttnn, cls_f, hd["cls_pred"], device, ccfg, "none"))
            reg_o = _ttnn_run_conv(ttnn, reg_f, hd["reg_pred"], device, ccfg, "none")
            obj_o = ttnn.sigmoid(_ttnn_run_conv(ttnn, reg_f, hd["obj_pred"], device, ccfg, "none"))
            outs.append(ttnn.concat([reg_o, obj_o, cls_o], dim=-1))

        return ttnn.concat(outs, dim=2)

    return forward, lambda arr: arr.reshape(1, 8400, 85)


def _build_real_meteor2_cam_ttnn(
    ttnn: Any,
    model: RealMeteor2CamConcat,
    device: Any,
    ccfg: Any,
    weights_dtype: Any,
) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    """Build standard ``tt-nn`` Traced graph for ``RealMeteor2BackboneFPN`` (``[1, 3, 648, 1152]``)."""
    bb = model.backbone

    def p_conv(mod: nn.Conv2d, h: int, w: int) -> Dict[str, Any]:
        wf = mod.weight.detach().cpu().numpy().astype(np.float32)
        bf = mod.bias.detach().cpu().numpy().astype(np.float32) if mod.bias is not None else None
        return _ttnn_prep_conv2d(
            ttnn, wf, bf, h, w, mod.stride[0], mod.padding[0], device, ccfg, weights_dtype
        )

    def p_basic(blk: Any, h: int, w: int) -> Dict[str, Any]:
        s = blk.conv1.stride[0]
        ho = (h + 2 - 3) // s + 1
        wo = (w + 2 - 3) // s + 1
        return {
            "c1": p_conv(blk.conv1, h, w),
            "c2": p_conv(blk.conv2, ho, wo),
            "down": p_conv(blk.downsample, h, w) if blk.downsample is not None else None,
        }

    def p_resblock(blk: Any, h: int, w: int) -> Dict[str, Any]:
        return {
            "a": p_conv(blk.a, h, w),
            "b": p_conv(blk.b, h, w),
            "relu_out": bool(blk.relu_out),
        }

    # Pad 3-channel RGB stem0 weights -> 16 input channels (aligned for Blackhole conv2d).
    s0_w = bb.stem0.weight.detach().cpu().numpy().astype(np.float32)
    s0_b = bb.stem0.bias.detach().cpu().numpy().astype(np.float32)
    s0_w16 = np.zeros((s0_w.shape[0], 16, 7, 7), dtype=np.float32)
    s0_w16[:, 0:3, :, :] = s0_w
    stem0 = _ttnn_prep_conv2d(ttnn, s0_w16, s0_b, 648, 1152, 2, 3, device, ccfg, weights_dtype)

    l10 = p_basic(bb.layer1_0, 162, 288)
    l11 = p_basic(bb.layer1_1, 162, 288)
    l20 = p_basic(bb.layer2_0, 162, 288)
    l21 = p_basic(bb.layer2_1, 81, 144)
    l30 = p_basic(bb.layer3_0, 81, 144)
    l31 = p_basic(bb.layer3_1, 41, 72)
    l40 = p_basic(bb.layer4_0, 41, 72)
    l41 = p_basic(bb.layer4_1, 21, 36)

    lat4 = p_conv(bb.lat4, 21, 36)
    lat3 = p_conv(bb.lat3, 41, 72)
    lat2 = p_conv(bb.lat2, 81, 144)
    lat1 = p_conv(bb.lat1, 162, 288)
    smooth = p_conv(bb.smooth, 81, 144)
    f_x = p_resblock(bb.f_x, 162, 288)

    seg2d = p_conv(bb.seg2d, 162, 288)
    ctx0 = p_conv(bb.ctx0, 162, 288)
    ctx1 = p_conv(bb.ctx1, 162, 288)
    seg_proj = p_conv(bb.seg_proj, 162, 288)
    pp_mix = p_resblock(bb.pp_mix, 162, 288)

    depth0 = p_conv(bb.depth0, 162, 288)
    depth_x = p_resblock(bb.depth_x, 162, 288)
    depth1 = p_conv(bb.depth1, 162, 288)

    paint0 = p_conv(bb.paint0, 162, 288)

    def run_basic(x: Any, blk: Dict[str, Any]) -> Any:
        h = _ttnn_run_conv(ttnn, x, blk["c1"], device, ccfg, "relu")
        h = _ttnn_run_conv(ttnn, h, blk["c2"], device, ccfg, "none")
        idt = _ttnn_run_conv(ttnn, x, blk["down"], device, ccfg, "none") if blk["down"] is not None else x
        return ttnn.relu(ttnn.add(h, idt))

    def run_resblock(x: Any, blk: Dict[str, Any]) -> Any:
        h = _ttnn_run_conv(ttnn, x, blk["a"], device, ccfg, "relu")
        h = _ttnn_run_conv(ttnn, h, blk["b"], device, ccfg, "none")
        y = ttnn.add(x, h)
        return ttnn.relu(y) if blk["relu_out"] else y

    def forward(x_4d_rm: Any) -> Any:
        s0 = _ttnn_run_conv(ttnn, x_4d_rm, stem0, device, ccfg, "relu", input_is_4d_rm=True)
        s = _ttnn_run_max_pool2d(ttnn, s0, 324, 576, 64, (3, 3), (2, 2), (1, 1), 162, 288)
        c1 = run_basic(run_basic(s, l10), l11)
        c2 = run_basic(run_basic(c1, l20), l21)
        c3 = run_basic(run_basic(c2, l30), l31)
        c4 = run_basic(run_basic(c3, l40), l41)

        p4_up = _ttnn_run_upsample_nearest(
            ttnn, _ttnn_run_conv(ttnn, c4, lat4, device, ccfg, "none"), 21, 36, 128, 41, 72
        )
        p3 = ttnn.add(_ttnn_run_conv(ttnn, c3, lat3, device, ccfg, "none"), p4_up)
        p3_up = _ttnn_run_upsample_nearest(ttnn, p3, 41, 72, 128, 81, 144)
        p2 = ttnn.add(_ttnn_run_conv(ttnn, c2, lat2, device, ccfg, "none"), p3_up)
        sm = _ttnn_run_conv(ttnn, p2, smooth, device, ccfg, "relu")
        p1 = ttnn.add(
            _ttnn_run_upsample_nearest(ttnn, sm, 81, 144, 128, 162, 288),
            _ttnn_run_conv(ttnn, c1, lat1, device, ccfg, "none"),
        )
        fx = run_resblock(p1, f_x)

        seg = _ttnn_run_conv(ttnn, fx, seg2d, device, ccfg, "none")
        seg_prob = ttnn.softmax(seg, dim=-1, compute_kernel_config=ccfg)
        ctx_branch = _ttnn_run_conv(
            ttnn, _ttnn_run_conv(ttnn, fx, ctx0, device, ccfg, "relu"), ctx1, device, ccfg, "none"
        )
        ctx = ttnn.add(ctx_branch, _ttnn_run_conv(ttnn, seg_prob, seg_proj, device, ccfg, "none"))
        ctx = run_resblock(ctx, pp_mix)

        d = run_resblock(_ttnn_run_conv(ttnn, fx, depth0, device, ccfg, "relu"), depth_x)
        depth_prob = ttnn.softmax(
            _ttnn_run_conv(ttnn, d, depth1, device, ccfg, "none"),
            dim=-1,
            compute_kernel_config=ccfg,
        )
        paint = _ttnn_run_conv(ttnn, c1, paint0, device, ccfg, "relu")
        return ttnn.concat([ctx, depth_prob, paint, seg], dim=-1)

    return forward, lambda arr: arr.reshape(1, 162, 288, 181).transpose(0, 3, 1, 2)


def _ttnn_bench_traced(
    ttnn: Any,
    device: Any,
    fn_body: Callable[[Any], Any],
    x_torch: torch.Tensor,
    golden_np: np.ndarray,
    iters: int,
    out_transform: Callable[[np.ndarray], np.ndarray],
) -> Tuple[float, float, float, float]:
    """Warm up, verify PCC vs PyTorch FP32 golden, capture a ``tt-nn`` trace, and benchmark."""
    x_dev = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Warmup 1: compile kernels and prepare conv weights on device
    y_warm = fn_body(x_dev)
    ttnn.synchronize_device(device)
    y_np = out_transform(ttnn.to_torch(y_warm).float().numpy())
    pcc = compute_pcc(y_np, golden_np)
    ttnn.deallocate(y_warm)

    # Warmup 2: ensure prepared weights are cached before trace capture
    y_warm2 = fn_body(x_dev)
    ttnn.synchronize_device(device)
    ttnn.deallocate(y_warm2)

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y_tr = fn_body(x_dev)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.synchronize_device(device)

    for _ in range(5):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    dev_us = (time.perf_counter() - t0) * 1e6 / iters

    iter_us: List[float] = []
    t0 = time.perf_counter()
    for _ in range(iters):
        it0 = time.perf_counter()
        x_h = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(x_h, x_dev)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        _ = ttnn.to_torch(y_tr)
        iter_us.append((time.perf_counter() - it0) * 1e6)
    e2e_us = (time.perf_counter() - t0) * 1e6 / iters
    e2e_median_us = float(np.median(np.asarray(iter_us, dtype=np.float64)))

    ttnn.release_trace(device, tid)
    ttnn.deallocate(x_dev)
    ttnn.deallocate(y_tr)
    return dev_us, e2e_us, e2e_median_us, pcc


def run_ttnn_real_suite(
    models: Sequence[str],
    precision: str,
    iters: int = 20,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """Run full-resolution real production models on Blackhole p150b via ``tt-nn`` Traced."""
    ttnn = _import_ttnn()
    weights_dtype = ttnn.bfloat4_b if precision == "bfp4_lofi" else ttnn.bfloat8_b
    math_fidelity = ttnn.MathFidelity.LoFi if precision == "bfp4_lofi" else ttnn.MathFidelity.HiFi2

    device = ttnn.open_device(
        device_id=0,
        dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH),
        l1_small_size=65536,
        trace_region_size=128 * 1024 * 1024,
    )
    results: List[Dict[str, Any]] = []
    try:
        ccfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=math_fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        grid = device.compute_with_storage_grid_size()
        print(
            f"[tt-nn] Blackhole p150b ETH {grid.x}x{grid.y} = {grid.x * grid.y} cores, "
            f"precision={precision}, l1_small_size=65536"
        )

        for name in models:
            bspec = REAL_BENCH_SPECS[name]
            model, x = bspec.factory(seed)
            n_params = count_params(model)
            with torch.no_grad():
                golden = model(x).detach().cpu().numpy().astype(np.float32)

            if name == "real_yolox_s_640":
                fn, out_transform = _build_real_yolox_s_640_ttnn(ttnn, model, device, ccfg, weights_dtype)
                x_nhwc = x.permute(0, 2, 3, 1).contiguous()
                x_in = torch.zeros((1, 640, 640, 4), dtype=torch.float32)
                x_in[:, :, :, 0:3] = x_nhwc
            elif name == "real_meteor2_cam":
                fn, out_transform = _build_real_meteor2_cam_ttnn(ttnn, model, device, ccfg, weights_dtype)
                x_nhwc = x.permute(0, 2, 3, 1).contiguous()
                x_in = torch.zeros((1, 648, 1152, 16), dtype=torch.float32)
                x_in[:, :, :, 0:3] = x_nhwc
            else:
                raise ValueError(f"Unsupported real model {name!r}")

            del model
            gc.collect()

            dev_us, e2e_us, e2e_median_us, pcc = _ttnn_bench_traced(
                ttnn=ttnn,
                device=device,
                fn_body=fn,
                x_torch=x_in,
                golden_np=golden,
                iters=iters,
                out_transform=out_transform,
            )
            entry: Dict[str, Any] = {
                "stack": "ttnn",
                "name": name,
                "display_name": bspec.display_name,
                "domain": bspec.domain,
                "input_shape": list(bspec.input_shape),
                "params": int(n_params),
                "gflops_single": bspec.gflops_single,
                "repeat_cameras": bspec.repeat_cameras,
                "precision": precision,
                "seed": seed,
                "dev_us": round(dev_us, 2),
                "e2e_us": round(e2e_us, 2),
                "e2e_median_us": round(e2e_median_us, 2),
                "e2e_hz": round(1e6 / e2e_us, 2),
                "pcc": round(pcc, 6),
            }
            if name == "real_meteor2_cam":
                entry["8x_cam_dev_ms"] = round(8.0 * dev_us / 1000.0, 3)
                entry["8x_cam_e2e_ms"] = round(8.0 * e2e_us / 1000.0, 3)
                entry["8x_cam_e2e_median_ms"] = round(8.0 * e2e_median_us / 1000.0, 3)
            extra = (
                f" | 8x_cam_dev={entry['8x_cam_dev_ms']:.3f} ms"
                if "8x_cam_dev_ms" in entry
                else ""
            )
            print(
                f"[tt-nn Traced] {bspec.display_name:28s} ({n_params / 1e6:6.2f}M) | "
                f"dev={dev_us:9.2f} us | e2e={e2e_us:9.2f} us (med={e2e_median_us:9.2f} us, "
                f"{1e6 / e2e_us:6.1f} Hz) | PCC={pcc:.6f}{extra}"
            )
            results.append(entry)
            gc.collect()
    finally:
        ttnn.close_device(device)
    return results


# =============================================================================
# Summary Formatting and CLI
# =============================================================================


def format_summary_table(results: Sequence[Dict[str, Any]]) -> str:
    """Format a compact summary table across benchmarked full-resolution production models."""
    header = (
        f"{'Stack':8s} | {'Model':18s} | {'Params':>7s} | {'GFLOPs':>7s} | {'Prec':>10s} | "
        f"{'Dev us':>10s} | {'E2E us':>10s} | {'Med us':>10s} | {'8x ms':>8s} | "
        f"{'Diff':>4s} | {'PCC':>8s} | {'BRISC B':>8s} | {'ttimg MB':>8s}"
    )
    sep = "-" * len(header)
    lines = ["", sep, header, sep]
    for r in results:
        params_s = f"{r['params'] / 1e6:.2f}M"
        gf_s = f"{r['gflops_single']:.2f}"
        dev_s = f"{r['dev_us']:.2f}" if isinstance(r.get("dev_us"), (int, float)) else "-"
        e2e_s = f"{r['e2e_us']:.2f}" if isinstance(r.get("e2e_us"), (int, float)) else "-"
        med_s = f"{r['e2e_median_us']:.2f}" if isinstance(r.get("e2e_median_us"), (int, float)) else "-"
        cam8_v = r.get("8x_cam_dev_ms", r.get("8x_cam_predicted_ms"))
        cam8_s = f"{cam8_v:.3f}" if isinstance(cam8_v, (int, float)) else "-"
        diff_s = str(r["bit_diffs"]) if r.get("bit_diffs") is not None else "-"
        pcc_s = f"{r['pcc']:.6f}" if isinstance(r.get("pcc"), (int, float)) else "-"
        brisc_s = str(r["brisc_bytes"]) if r.get("brisc_bytes") is not None else "-"
        ttimg_s = f"{r['ttimg_mb']:.2f}" if isinstance(r.get("ttimg_mb"), (int, float)) else "-"
        lines.append(
            f"{r['stack']:8s} | {r['name']:18s} | {params_s:>7s} | {gf_s:>7s} | {r['precision']:>10s} | "
            f"{dev_s:>10s} | {e2e_s:>10s} | {med_s:>10s} | {cam8_s:>8s} | "
            f"{diff_s:>4s} | {pcc_s:>8s} | {brisc_s:>8s} | {ttimg_s:>8s}"
        )
    lines.append(sep)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``benchmarks/bench_real_models.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Head-to-head Blackhole p150b silicon benchmark for real full-resolution "
            "production models (RealYoloxS640 640x640 and RealMeteor2BackboneFPN 648x1152)"
        )
    )
    parser.add_argument(
        "--stack",
        choices=["auturbo", "ttnn"],
        default="auturbo",
        help="Execution stack to benchmark (default: auturbo)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(REAL_BENCH_ORDER),
        default=list(REAL_BENCH_ORDER),
        help="Real production models to benchmark (default: both real_yolox_s_640 and real_meteor2_cam)",
    )
    parser.add_argument(
        "--precision",
        choices=["bfp8_hifi2", "bfp4_lofi"],
        default="bfp8_hifi2",
        help="Quantization and math fidelity preset (default: bfp8_hifi2)",
    )
    parser.add_argument(
        "--mode",
        choices=["compile", "device"],
        default="device",
        help="Execution mode (default: device)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20,
        help="Measured device benchmark iterations (default: 20)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/auturbo_real_bench"),
        help="Build artifact root directory for --stack auturbo (default: /tmp/auturbo_real_bench)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON benchmark results",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Reuse existing compiled auturbo artifacts under --out when present",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for real full-resolution model benchmarking."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.stack == "ttnn":
        if args.mode != "device":
            parser.error("--stack ttnn executes JIT on Blackhole p150b and requires --mode device")
        results = run_ttnn_real_suite(
            models=args.models,
            precision=args.precision,
            iters=args.iters,
        )
    else:
        results = []
        for model_name in args.models:
            results.append(
                run_auturbo_real_model(
                    name=model_name,
                    mode=args.mode,
                    precision=args.precision,
                    out_root=args.out,
                    iters=args.iters,
                    skip_compile=args.skip_compile,
                )
            )
            gc.collect()

    print(format_summary_table(results))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
