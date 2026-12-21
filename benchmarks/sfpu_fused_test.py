#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify Blackhole 32-lane Hardware SFPU in-DST Activation Fusion (GELU, SiLU, ReLU).

Uses a bias-free RMSNorm -> Linear -> {GELU | SiLU | ReLU} residual policy network so
every activation executes directly on Blackhole's 32-lane Hardware Vector Unit inside
TRISC1 (`DST` in-place) before TRISC2 packs to L1, and verifies 0 BIT DIFFS against
`emitter/sfpu_codegen.py`'s auto-generated bit-exact host proxy!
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
from frontend.export_torch import export_pytorch_model


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SfpuFusedPolicy(nn.Module):
    """Bias-free RMSNorm + Linear + {GELU, SiLU, ReLU} policy exercising TRISC1 in-DST Hardware SFPU."""

    def __init__(self, obs_dim: int = 128, hidden_dim: int = 256, action_dim: int = 64) -> None:
        super().__init__()
        self.rn0 = RMSNorm(obs_dim)
        self.fc0 = nn.Linear(obs_dim, hidden_dim, bias=False)
        self.act0 = nn.GELU(approximate="tanh")

        self.rn1 = RMSNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.act1 = nn.SiLU()

        self.rn2 = RMSNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.act2 = nn.ReLU()

        self.rn_out = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, action_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act0(self.fc0(self.rn0(x)))
        r = self.act2(self.fc2(self.rn2(self.act1(self.fc1(self.rn1(h))))))
        h = r + h
        return self.head(self.rn_out(h))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tiles", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "sfpu_fused_policy")
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(77)
    model = SfpuFusedPolicy(128, 256, 64).eval()
    example_in = torch.randn(1, 128, dtype=torch.float32)
    with torch.no_grad():
        golden_out = model(example_in).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, example_in, model_name="sfpu_fused_policy")
    print(f"[SFPU Policy] folded={graph.folded_transforms} fp32_diff={graph.metadata['fp32_fold_max_abs_diff']:.3e}")

    args.out.mkdir(parents=True, exist_ok=True)
    in_bin = args.out / "input.f32"
    gold_bin = args.out / "golden.f32"
    np.ascontiguousarray(example_in.numpy(), dtype="<f4").tofile(in_bin)
    np.ascontiguousarray(golden_out, dtype="<f4").tofile(gold_bin)

    arts = cmd_compile_graph(
        graph, params, target_id="blackhole_p150", out_dir=args.out,
        weight_format="BFP8", fidelity=3, max_tiles=args.max_tiles,
    )
    if not args.skip_sim:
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
