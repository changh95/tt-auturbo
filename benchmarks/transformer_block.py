#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2 Benchmark: Full Multi-Branch GQA Transformer Block (RoPE + FlashAttn + SwiGLU).

Exercises ALL 5 orthogonal Persistent Megakernel opcodes in ONE single bare-metal launch:
  x[1, S=16, D=256]
    -> RMSNorm (folded into Q/K/V!) -> shared NORM step
    -> Q = Linear(256->256), K = Linear(256->64), V = Linear(256->64)   [3-way DAG fanout, GQA 8/2]
    -> Q = RoPE(Q, 8x32), K = RoPE(K, 2x32)                             [Head-sharded split-half RoPE]
    -> Attn = Causal GQA FlashAttention(Q, K, V)                        [Head-sharded Online-Softmax]
    -> h = Linear_O(256->256) + x                                       [Fused Residual Add]
    -> RMSNorm (folded into Gate/Up!) -> shared NORM step
    -> gate = Linear(256->512), up = Linear(256->512)                   [2-way DAG fanout]
    -> mid = SwiGLU(gate, up)                                           [Element-sharded SwiGLU]
    -> out = Linear_Down(512->256) + h                                  [Fused Residual Add]

Runs 100% SW-only Offline Auto-Quantizer + Multi-Fidelity Auto-Tuner (AT-Verify +
Silicon-Calibrated Cost Model + Bit-Exact Proxy + ttsim-race 0 bit diffs)!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from auturbo import cmd_compile_graph, run_ttsim_race
from frontend.export_torch import export_pytorch_model, tt_auturbo_rope
from optimizer.auto_tune import autotune_offline
from targets.target_spec import get_target


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class GqaTransformerBlock(nn.Module):
    """Pre-Norm GQA Transformer Block with RoPE + Causal FlashAttention + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int = 256,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        ffn_dim: int = 512,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.causal = causal

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        n1 = self.norm1(x)
        q = tt_auturbo_rope(self.wq(n1), self.num_q_heads, self.head_dim, 10000.0)
        k = tt_auturbo_rope(self.wk(n1), self.num_kv_heads, self.head_dim, 10000.0)
        v = self.wv(n1)

        qh = q.view(b, s, self.num_q_heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=self.causal, enable_gqa=(self.num_q_heads != self.num_kv_heads))
        attn_flat = attn.transpose(1, 2).contiguous().view(b, s, d)
        h = self.wo(attn_flat) + x

        n2 = self.norm2(h)
        mid = F.silu(self.w_gate(n2)) * self.w_up(n2)
        return self.w_down(mid) + h


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--q-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--ffn", type=int, default=512)
    parser.add_argument("--causal", action="store_true", default=True)
    parser.add_argument("--bidir", action="store_true")
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--max-tiles", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "transformer_block")
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()

    causal = not args.bidir
    torch.manual_seed(2026)
    model = GqaTransformerBlock(
        d_model=args.dim,
        num_q_heads=args.q_heads,
        num_kv_heads=args.kv_heads,
        ffn_dim=args.ffn,
        causal=causal,
    ).eval()
    example_in = torch.randn(1, args.seq, args.dim, dtype=torch.float32) * 0.5
    with torch.no_grad():
        golden_out = model(example_in).numpy().astype(np.float32)

    print("=== Stage 1: PyTorch torch.export Multi-Branch GQA Transformer Block + FP32 Folding ===")
    graph, params = export_pytorch_model(model, example_in, model_name="gqa_transformer_block")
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
            calib_input=example_in.numpy(),
            golden_output=golden_out,
            out_root=args.out,
            target_pcc=0.999,
            tile_candidates=[8, 16, 32],
            verify_top_k=1,
            run_sim=(not args.skip_sim),
        )
        return 0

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
            sim_path=spec.toolchain["ttsim_default_path"],
            input_bin=in_bin,
            golden_bin=gold_bin,
            profile=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
