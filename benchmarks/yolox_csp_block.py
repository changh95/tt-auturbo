#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 3 Benchmark: Autonomous Driving YOLOX-Style CSP-Darknet Vision Block on Blackhole p150.

Demonstrates our 4-Family Orthogonal Compiler Basis on a realistic multi-branch 2D CNN:
  x[1, C=32, H=8, W=8] (NCHW PyTorch -> NHWC flat [1, 64, 32] on Tensix!)
    -> Branch A: Conv1x1(32->32)+BN+SiLU -> Bottleneck(Conv3x3(32->32,p=1)+BN+SiLU -> Conv1x1(32->32)+BN+SiLU + skip)
    -> Branch B: Conv1x1(32->32)+BN+SiLU  [reuses Branch A's packed x_tiled via BRISC x_tiled cache!]
    -> Concat(A, B, dim=C) -> [1, 64, 8, 8]
    -> Downsample: Conv3x3(64->64, stride=2, pad=1)+BN+SiLU -> [1, 64, 4, 4]

All 5 BatchNorm2d layers are algebraically folded into Conv2d in FP64->FP32 (0 runtime cost),
all 1x1 Conv2ds lower directly to 3-TRISC Tensix FPU LINEAR_FUSED, all 3x3 Conv2ds lower to
orthogonal IM2COL + LINEAR_FUSED, and Offline Auto-Quantizer + ttsim-race Auto-Tuner finds
the lowest-latency verified Persistent Megakernel with 0 bit diffs!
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
from optimizer.auto_tune import autotune_offline
from targets.target_spec import get_target


class ConvBNSiLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, stride: int = 1, pad: int = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-5)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class YoloxCspDownsampleBlock(nn.Module):
    """YOLOX CSP-Darknet Bottleneck + Cross-Stage Concat + Stride-2 Downsample Conv3x3."""

    def __init__(self, c_in: int = 32, c_mid: int = 32, c_out: int = 64) -> None:
        super().__init__()
        self.cv1 = ConvBNSiLU(c_in, c_mid, k=1)
        self.bt_conv1 = ConvBNSiLU(c_mid, c_mid, k=3, stride=1, pad=1)
        self.bt_conv2 = ConvBNSiLU(c_mid, c_mid, k=1)
        self.cv2 = ConvBNSiLU(c_in, c_mid, k=1)
        self.down = ConvBNSiLU(c_mid * 2, c_out, k=3, stride=2, pad=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a0 = self.cv1(x)
        a1 = self.bt_conv2(self.bt_conv1(a0)) + a0
        b0 = self.cv2(x)
        cat = torch.cat([a1, b0], dim=1)
        return self.down(cat)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--max-tiles", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "yolox_csp_block")
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(2026)
    model = YoloxCspDownsampleBlock(c_in=32, c_mid=32, c_out=64)
    # Give BatchNorm realistic non-trivial running stats & affine scales to stress-test FP32 folding!
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.25)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.6, 1.4)
                m.bias.normal_(0.0, 0.2)
    model.eval()

    example_in = torch.randn(1, 32, 8, 8, dtype=torch.float32) * 0.5
    with torch.no_grad():
        golden_nchw = model(example_in).numpy().astype(np.float32)

    # Convert input/golden to NHWC flat matching AT-Graph's NHWC device layout.
    in_nhwc = np.ascontiguousarray(example_in.numpy().transpose(0, 2, 3, 1).reshape(1, 64, 32))
    golden_nhwc = np.ascontiguousarray(golden_nchw.transpose(0, 2, 3, 1).reshape(1, 16, 64))

    print("=== Stage 1: PyTorch torch.export YOLOX CSP Block + BatchNorm2d FP32 Folding + Conv2d Lowering ===")
    graph, params = export_pytorch_model(model, example_in, model_name="yolox_csp_block")
    print(
        f"  Nodes={len(graph.nodes)} | Folded={graph.folded_transforms}\n"
        f"  FP32 fold check: max_abs_diff={graph.metadata['fp32_fold_max_abs_diff']:.3e} "
        f"PCC={graph.metadata['fp32_fold_pcc']:.6f}"
    )

    spec = get_target("blackhole_p150")
    if args.autotune:
        print("\n=== Offline SW-Only Auto-Quantizer + Multi-Fidelity ttsim-race Auto-Tuner ===")
        autotune_offline(
            graph, params, spec,
            calib_input=in_nhwc,
            golden_output=golden_nhwc,
            out_root=args.out,
            target_pcc=0.999,
            tile_candidates=[2, 4],
            verify_top_k=1,
            run_sim=(not args.skip_sim),
        )
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    in_bin = args.out / "input.f32"
    gold_bin = args.out / "golden.f32"
    in_nhwc.tofile(in_bin)
    golden_nhwc.tofile(gold_bin)

    arts = cmd_compile_graph(
        graph, params, target_id="blackhole_p150", out_dir=args.out,
        weight_format="BFP8", fidelity=3, max_tiles=args.max_tiles,
    )
    if not args.skip_sim:
        run_ttsim_race(
            host_bin=arts["host_bin"],
            ttimg_path=arts["ttimg"],
            sim_path=spec.toolchain["ttsim_default_path"],
            input_bin=in_bin,
            golden_bin=gold_bin,
            profile=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
