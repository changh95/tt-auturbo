#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End Vertical Slice Benchmark: Robotics Action Policy Network on Blackhole p150.

Defines a realistic batch=1 robotics control policy network:
  obs[1, 128]
    -> LayerNorm(128) -> Linear(128 -> 256) + Bias + GELU  [folded LN + L1-pinned BFP8]
    -> Residual Block:
         LayerNorm(256) -> Linear(256 -> 256) + Bias + GELU [folded LN + L1-pinned BFP8]
         -> Linear(256 -> 256) + Bias + Residual Add        [L1-pinned BFP8 + fused skip]
    -> LayerNorm(256) -> Linear(256 -> 64) + Bias           [folded LN + BF16 head protection]

Executes the FULL tt-auturbo pipeline:
  1. PyTorch `torch.export` + FP32 algebraic folding (and ONNX round-trip check)
  2. AT-Graph -> AT-Turbo Optimizer (Blackhole p150 TargetSpec) -> AT-Schedule
  3. AT-Verify (4-level formal rule verification)
  4. AT-Emit (BRISC + 3-TRISC + SFPU + Bit-Exact Proxy + .ttimg + zero-tt-metal host runner)
  5. Gate 0 Static ELF Checks (sfpu interlocks, check_reads, check_tp, check_stack, banned FP)
  6. Gate 1 Proxy vs PyTorch FP32 Golden (PCC >= 0.999)
  7. Gate 2 Blackhole `ttsim-race` (TTSIM_NOC_RACE=1, LIFO=1, STEP=1) -> 0 BIT DIFFS vs Proxy!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from auturbo import cmd_compile_graph, run_ttsim_race
from frontend.export_onnx import export_onnx_model
from frontend.export_torch import export_pytorch_model
from frontend.fold_fp32 import eval_at_graph_fp32


class RoboticsActionPolicy(nn.Module):
    """Low-latency residual MLP policy typical of 100-500 Hz robotics control / action heads."""

    def __init__(self, obs_dim: int = 128, hidden_dim: int = 256, action_dim: int = 64) -> None:
        super().__init__()
        self.ln0 = nn.LayerNorm(obs_dim, eps=1e-5)
        self.fc0 = nn.Linear(obs_dim, hidden_dim)
        self.act0 = nn.GELU(approximate="tanh")

        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act1 = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.ln_out = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act0(self.fc0(self.ln0(x)))
        r = self.fc2(self.act1(self.fc1(self.ln1(h))))
        h = r + h
        return self.head(self.ln_out(h))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="blackhole_p150")
    parser.add_argument("--max-tiles", type=int, default=8, help="Active tiles for width-sharding (1..120)")
    parser.add_argument("--weight-format", choices=["BF16", "BFP8", "BFP4"], default="BFP8")
    parser.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "robotics_policy")
    parser.add_argument("--skip-sim", action="store_true")
    parser.add_argument("--check-onnx", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(2026)
    model = RoboticsActionPolicy(obs_dim=128, hidden_dim=256, action_dim=64).eval()
    example_in = torch.randn(1, 128, dtype=torch.float32)

    with torch.no_grad():
        golden_out = model(example_in).numpy().astype(np.float32)

    print("=== Stage 1: PyTorch torch.export + FP32 Pre-Quantization Folding ===")
    graph, params = export_pytorch_model(model, example_in, model_name="robotics_policy")
    print(
        f"  Folded transforms: {graph.folded_transforms}\n"
        f"  FP32 fold check:   max_abs_diff={graph.metadata['fp32_fold_max_abs_diff']:.3e} "
        f"PCC={graph.metadata['fp32_fold_pcc']:.6f}"
    )

    if args.check_onnx:
        onnx_path = args.out / "robotics_policy.onnx"
        args.out.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            (example_in,),
            str(onnx_path),
            input_names=["obs"],
            output_names=["action"],
            opset_version=18,
            dynamo=False,
        )
        g_onnx, p_onnx = export_onnx_model(onnx_path, model_name="robotics_policy_onnx")
        o_got = eval_at_graph_fp32(g_onnx, p_onnx, {g_onnx.inputs[0]: example_in.numpy()})[g_onnx.outputs[0]]
        o_diff = float(np.max(np.abs(o_got - golden_out)))
        print(f"  ONNX export check: ops={len(g_onnx.nodes)} max_abs_diff={o_diff:.3e}")
        assert o_diff < 1e-4, f"ONNX diff too large: {o_diff}"

    # Save exact FP32 input & golden output for C++ Gate 1 / Gate 2 / Gate 3 checks
    args.out.mkdir(parents=True, exist_ok=True)
    in_bin = args.out / "input.f32"
    gold_bin = args.out / "golden.f32"
    np.ascontiguousarray(example_in.numpy(), dtype="<f4").tofile(in_bin)
    np.ascontiguousarray(golden_out, dtype="<f4").tofile(gold_bin)

    print("\n=== Stages 2-5: AT-Graph -> AT-Turbo -> AT-Verify -> AT-Emit + Gate 0 ===")
    arts = cmd_compile_graph(
        graph,
        params,
        target_id=args.target,
        out_dir=args.out,
        weight_format=args.weight_format,
        fidelity=args.fidelity,
        max_tiles=args.max_tiles,
    )

    if not args.skip_sim:
        print("\n=== Gate 1 & Gate 2: Proxy Check + Blackhole ttsim-race (0 Bit Diffs) ===")
        run_ttsim_race(
            host_bin=arts["host_bin"],
            ttimg_path=arts["ttimg"],
            sim_path=arts["spec"].toolchain["ttsim_default_path"],
            input_bin=in_bin,
            golden_bin=gold_bin,
            profile=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
