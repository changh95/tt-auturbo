# SPDX-License-Identifier: Apache-2.0
"""Genuine End-to-End Multi-Primitive & Multi-Stage Benchmark Models (v1.0).

Defines five deterministic (``seed = 2026``, ``batch = 1``) end-to-end
autonomous driving and robotics VLA pipelines exercising the full M3/M4
compiler primitive suite (``Pool2d``, ``Resize``, ``GridSample``, ``CrossAttn``,
``Concat``, ``StaticLoopOp``, persistent ``StateSlot``, and ``ParamStore``):

  1. ``yolox_e2e``         — YOLOX-S Detection (32x32 input, CSPDarknet Stem +
                             Stages 2-5 + MaxPool2d SPPF + PAFPN Resize/Concat +
                             Decoupled Class/Reg/Obj Heads, 100% L1-pinned)
  2. ``bevformer_e2e``     — BEVFormer-Small Perception (Conv Feature Stem +
                             6-layer Self-Attn + CrossAttn(seq_q=128, seq_kv=64)
                             + 3D Detection Head)
  3. ``meteor2_e2e``       — METEOR 2 Multi-Task Driving (ResNet-34 FPN with
                             MaxPool2d + Bilinear Resize + GridSample BEV Lift +
                             BEV Decoder + 4 Parallel Heads)
  4. ``pi05_e2e_10step``   — Pi-0.5 10-Step Euler Flow-Matching Pipeline
                             (``ATGraphV2`` with ``StaticLoopOp(trip_count=10)``
                             over the full 18-layer 311.53M Gemma Action Expert
                             + precomputed 10-step conditioning table + carried
                             ping-pong ``StateSlot``)
  5. ``groot_n17_e2e_4step`` — GR00T-N1.7 4-Step DiT Flow-Matching Pipeline
                             (``ATGraphV2`` with ``StaticLoopOp(trip_count=4)``
                             over the full 16-layer 453.13M DiT Expert +
                             precomputed 4-step conditioning table + carried
                             ping-pong ``StateSlot``)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.models import (
    VlaBackboneModel,
    _ConvBNAct,
    _CspDarknetStage,
    _ResNetBasicBlock,
    _init_deterministic,
    build_groot_n17,
    build_pi05,
    compute_pcc,
    count_params,
    to_device_layout,
)
from frontend.export_torch import export_pytorch_model
from frontend.loop_opt import fold_loop_step_conditioning
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.param_store import ParamStore, shape_numel
from ir.regions import (
    ATGraphV2,
    IOSpec,
    SlotCapability,
    StageContract,
    StageRegion,
    StateSlot,
    StaticLoopOp,
)

E2E_SEED = 2026


@dataclass(frozen=True)
class E2EBenchmarkSpec:
    """Metadata and factory contract for one genuine E2E benchmark workload."""

    name: str
    display_name: str
    domain: str
    description: str
    kind: str  # "single_stage" | "multistep_v2"
    trip_count: int
    weight_format: str
    fidelity: int
    default_iters: int
    expected_ops: Tuple[str, ...]
    factory: Callable[..., Any]


# =============================================================================
# 1. YOLOX-S Full Detection Architecture (32x32 + SPPF MaxPool2d + PAFPN Resize)
# =============================================================================


class YoloxE2EModel(nn.Module):
    """Full YOLOX-S Detection Architecture on 32x32 spatial input.

    Includes CSPDarknet Stem (Conv + MaxPool2d), Stages 2-5, 3-stage MaxPool2d
    SPPF pyramid, top-down/bottom-up PAFPN neck (Resize nearest + Concat), and
    decoupled Class / Regression / Objectness detection heads.
    """

    def __init__(self) -> None:
        super().__init__()
        # Stem: 32x32 -> 16x16 via 1x1 projection + MaxPool2d (keeps peak L1 compact)
        self.stem_conv = _ConvBNAct(64, 64, k=1, act="silu")
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # CSPDarknet Stages 2-5
        self.down2 = _ConvBNAct(64, 128, k=3, stride=2, pad=1, act="silu")
        self.csp3 = _CspDarknetStage(128, 128)  # 8x8, 128ch (P3)
        self.down3 = _ConvBNAct(128, 256, k=3, stride=2, pad=1, act="silu")
        self.csp4 = _CspDarknetStage(256, 256)  # 4x4, 256ch (P4)
        self.down4 = _ConvBNAct(256, 512, k=3, stride=1, pad=1, act="silu")
        self.csp5 = _CspDarknetStage(512, 512)  # 4x4, 512ch (C5)

        # SPPF: Spatial Pyramid Pooling - Fast (3 sequential 5x5 MaxPool2d + Concat)
        self.sppf_cv1 = _ConvBNAct(512, 256, k=1, act="silu")
        self.sppf_pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.sppf_cv2 = _ConvBNAct(1024, 256, k=1, act="silu")

        # PAFPN Neck: Top-Down Resize + Concat -> Bottom-Up Stride-2 + Concat
        self.fpn_lat5 = _ConvBNAct(256, 128, k=1, act="silu")
        self.pan_p3 = _CspDarknetStage(256, 128)  # 8x8, 128ch
        self.bu_down = _ConvBNAct(128, 128, k=3, stride=2, pad=1, act="silu")  # 4x4, 128ch
        self.pan_p4 = _CspDarknetStage(256, 256)  # 4x4, 256ch

        # Decoupled YOLOX Detection Heads (Class / Reg / Obj)
        self.head_stem = _ConvBNAct(256, 128, k=1, act="silu")
        self.cls_conv = _ConvBNAct(128, 128, k=3, stride=1, pad=1, act="silu")
        self.reg_conv = _ConvBNAct(128, 128, k=3, stride=1, pad=1, act="silu")
        self.cls_out = nn.Conv2d(128, 64, kernel_size=1, bias=True)
        self.reg_out = nn.Conv2d(128, 16, kernel_size=1, bias=True)
        self.obj_out = nn.Conv2d(128, 16, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem_pool(self.stem_conv(x))
        p3 = self.csp3(self.down2(s))
        p4 = self.csp4(self.down3(p3))
        c5 = self.csp5(self.down4(p4))

        # SPPF
        y0 = self.sppf_cv1(c5)
        y1 = self.sppf_pool(y0)
        y2 = self.sppf_pool(y1)
        y3 = self.sppf_pool(y2)
        sppf = self.sppf_cv2(torch.cat([y0, y1, y2, y3], dim=1))

        # PAFPN Top-Down + Bottom-Up
        lat5 = self.fpn_lat5(sppf)
        up5 = F.interpolate(lat5, scale_factor=2, mode="nearest")
        pan3 = self.pan_p3(torch.cat([up5, p3], dim=1))
        bu = self.bu_down(pan3)
        pan4 = self.pan_p4(torch.cat([bu, lat5], dim=1))

        # Decoupled Class / Reg / Obj Heads
        hs = self.head_stem(pan4)
        cls_f = self.cls_conv(hs)
        reg_f = self.reg_conv(hs)
        return torch.cat([self.cls_out(cls_f), self.reg_out(reg_f), self.obj_out(reg_f)], dim=1)


# =============================================================================
# 2. METEOR 2 Full Multi-Task Driving Pipeline (MaxPool2d + Resize + GridSample)
# =============================================================================


class Meteor2E2EModel(nn.Module):
    """Full METEOR 2 Multi-Task Driving Pipeline.

    ResNet-34 FPN backbone with MaxPool2d + Bilinear Resize lateral fusion +
    learned GridSample BEV feature lift + BEV Conv Decoder + 4 parallel heads
    (Lane, Depth, Det3D, E2E).
    """

    def __init__(self) -> None:
        super().__init__()
        # ResNet-34 Stem + Stages
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)  # 16x16 -> 8x8
        self.layer2_0 = _ResNetBasicBlock(64, 128, stride=1)  # 8x8, 128ch (C2)
        self.layer3_0 = _ResNetBasicBlock(128, 256, stride=2)  # 4x4, 256ch
        self.layer3_1 = _ResNetBasicBlock(256, 256, stride=1)
        self.layer4_0 = _ResNetBasicBlock(256, 512, stride=1)  # 4x4, 512ch (C4)
        self.layer4_1 = _ResNetBasicBlock(512, 512, stride=1)

        # FPN Top-Down lateral fusion with Bilinear Resize (4x4 -> 8x8)
        self.fpn_lat4 = _ConvBNAct(512, 160, k=1, act="relu")
        self.fpn_lat2 = _ConvBNAct(128, 160, k=1, act="relu")
        self.fpn_fuse = _ConvBNAct(160, 160, k=3, stride=1, pad=1, act="relu")

        # Learned BEV coordinate projection + GridSample BEV feature lift
        self.bev_grid_proj = nn.Conv2d(160, 2, kernel_size=1, bias=False)
        self.bev_pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)  # 8x8 -> 4x4

        # BEV Conv Decoder
        self.bev_dec1 = _ConvBNAct(160, 256, k=3, stride=1, pad=1, act="relu")
        self.bev_dec2 = _ConvBNAct(256, 160, k=3, stride=1, pad=1, act="relu")
        self.bev_dec3 = _ConvBNAct(160, 128, k=3, stride=1, pad=1, act="relu")

        # 4 Parallel Driving Heads: Lane (16), Depth (64), Det3D (16), E2E (32)
        self.head_lane = nn.Conv2d(128, 16, kernel_size=1, bias=False)
        self.head_depth = nn.Conv2d(128, 64, kernel_size=1, bias=False)
        self.head_det3d = nn.Conv2d(128, 16, kernel_size=1, bias=False)
        self.head_e2e = nn.Conv2d(128, 32, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c2 = self.layer2_0(self.stem_pool(x))
        c3 = self.layer3_1(self.layer3_0(c2))
        c4 = self.layer4_1(self.layer4_0(c3))

        p4 = self.fpn_lat4(c4)
        p4_up = F.interpolate(p4, size=(8, 8), mode="bilinear", align_corners=False)
        fpn = self.fpn_fuse(p4_up + self.fpn_lat2(c2))

        # Lift image features into BEV coordinates via bilinear GridSample
        bev_grid = torch.clamp(self.bev_grid_proj(fpn), -0.95, 0.95).permute(0, 2, 3, 1)
        bev_lifted = F.grid_sample(
            fpn,
            bev_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        bev = self.bev_dec3(self.bev_dec2(self.bev_dec1(self.bev_pool(bev_lifted))))
        return torch.cat(
            [self.head_lane(bev), self.head_depth(bev), self.head_det3d(bev), self.head_e2e(bev)],
            dim=1,
        )


# =============================================================================
# 3. BEVFormer-Small Full Perception Pipeline (Conv Stem + Self + CrossAttn)
# =============================================================================


class _BevFormerCrossLayer(nn.Module):
    """BEVFormer layer with Temporal Self-Attention + Spatial CrossAttn + ReLU FFN."""

    def __init__(self, dim: int = 256, num_heads: int = 8, ffn_dim: int = 512) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Temporal BEV Self-Attention (seq_q=128, seq_kv=128)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        # Spatial Image Cross-Attention (seq_q=128, seq_kv=64)
        self.norm_cq = nn.LayerNorm(dim, eps=1e-5)
        self.norm_ckv = nn.LayerNorm(dim, eps=1e-5)
        self.wq_c = nn.Linear(dim, dim, bias=False)
        self.wk_c = nn.Linear(dim, dim, bias=False)
        self.wv_c = nn.Linear(dim, dim, bias=False)
        self.wo_c = nn.Linear(dim, dim, bias=False)

        # Feed-Forward Network
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, bev_q: torch.Tensor, img_kv: torch.Tensor) -> torch.Tensor:
        sq = bev_q.shape[1]
        skv = img_kv.shape[1]

        # 1. Self-Attention
        n1 = self.norm1(bev_q)
        q = self.wq(n1).view(1, sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(n1).view(1, sq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(n1).view(1, sq, self.num_heads, self.head_dim).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        sa = sa.transpose(1, 2).reshape(1, sq, self.num_heads * self.head_dim)
        h = bev_q + self.wo(sa)

        # 2. Cross-Attention (seq_q=128 != seq_kv=64 -> CrossAttn op)
        nq = self.norm_cq(h)
        nkv = self.norm_ckv(img_kv)
        qc = self.wq_c(nq).view(1, sq, self.num_heads, self.head_dim).transpose(1, 2)
        kc = self.wk_c(nkv).view(1, skv, self.num_heads, self.head_dim).transpose(1, 2)
        vc = self.wv_c(nkv).view(1, skv, self.num_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
        ca = ca.transpose(1, 2).reshape(1, sq, self.num_heads * self.head_dim)
        h = h + self.wo_c(ca)

        # 3. FFN
        n2 = self.norm2(h)
        return h + self.fc2(F.relu(self.fc1(n2)))


class BevFormerE2EModel(nn.Module):
    """Full BEVFormer-Small Perception Pipeline.

    Conv feature stem producing BEV query tokens (seq_q=128) and spatial camera
    KV context tokens (seq_kv=64), followed by a 6-layer BEV Transformer with
    Self-Attention + CrossAttn(128, 64) and a 3D Detection Head.
    """

    def __init__(
        self,
        num_layers: int = 6,
        dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.stem_conv = _ConvBNAct(64, 64, k=1, act="relu")
        # BEV Query branch: 16x16 -> 8x16 = 128 tokens
        self.bev_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.bev_proj = _ConvBNAct(64, dim, k=1, act="relu")
        # Camera KV Context branch: 16x16 -> 8x8 = 64 tokens via stride-2 3x3 Conv
        self.kv_down = _ConvBNAct(64, dim, k=3, stride=2, pad=1, act="relu")

        self.layers = nn.ModuleList(
            [_BevFormerCrossLayer(dim, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim, eps=1e-5)
        self.cls_head = nn.Linear(dim, 16, bias=False)
        self.reg_head = nn.Linear(dim, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stem = self.stem_conv(x)
        bev_f = self.bev_proj(self.bev_pool(stem))  # [1, 256, 8, 16]
        bev_q = bev_f.permute(0, 2, 3, 1).reshape(1, 128, 256)
        kv_f = self.kv_down(stem)  # [1, 256, 8, 8]
        img_kv = kv_f.permute(0, 2, 3, 1).reshape(1, 64, 256)

        h = bev_q
        for layer in self.layers:
            h = layer(h, img_kv)
        n = self.final_norm(h)
        return torch.cat([self.cls_head(n), self.reg_head(n)], dim=-1)


# =============================================================================
# 4 & 5. Multi-Step Flow-Matching VLA Pipelines (Pi-0.5 10-step & GR00T 4-step)
# =============================================================================


class VlaEulerStepModel(nn.Module):
    """Single Euler flow-matching denoising step wrapping a complete VLA Expert.

    Computes ``x_{k+1} = x_k + dt * expert(x_k + step_cond)``.
    """

    def __init__(self, expert: VlaBackboneModel, dt: float) -> None:
        super().__init__()
        self.expert = expert
        self.dt = float(dt)

    def forward(self, action_trajectory: torch.Tensor, step_cond: torch.Tensor) -> torch.Tensor:
        x_in = action_trajectory + step_cond
        vel = self.expert(x_in)
        return action_trajectory + vel * self.dt


def _make_sinusoidal_step_cond(
    step_idx: int,
    trip_count: int,
    seq: int,
    dim: int,
) -> np.ndarray:
    """Deterministic sinusoidal AdaRMS / flow-matching timestep embedding ``[1, seq, dim]``."""
    t_val = float(step_idx) / float(max(1, trip_count))
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / float(max(1, half)))
    angles = t_val * freqs
    emb = np.concatenate([np.sin(angles), np.cos(angles)], axis=0).astype(np.float32) * 0.1
    return np.ascontiguousarray(np.broadcast_to(emb[None, None, :], (1, seq, dim)).copy(), dtype=np.float32)


def _build_symbolic_vla_euler_step_graph(
    model_name: str,
    num_layers: int,
    dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ffn_dim: int,
    in_dim: int,
    out_dim: int,
    seq: int,
    glu_act: str,
    dt: float,
    rope_theta: float = 10000.0,
    eps: float = 1e-6,
    seed: int = E2E_SEED,
) -> Tuple[ATGraph, ParamStore]:
    """Build exact folded 18L/16L VLA Euler step ATGraph + lazy deterministic ParamStore.

    Matches the exact node topology, tensor shapes, and parameter count of the
    full ``VlaEulerStepModel`` without allocating >1 GB of FP32 tensors until
    individual parameters are materialized during stage emission.
    """
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    scale = 1.0 / math.sqrt(float(head_dim))
    res_scale = 1.0 / math.sqrt(2.0 * max(1, num_layers))

    tensors: Dict[str, TensorDesc] = {
        "action_trajectory": TensorDesc("action_trajectory", [1, seq, in_dim]),
        "step_cond": TensorDesc("step_cond", [1, seq, in_dim]),
        "x_cond": TensorDesc("x_cond", [1, seq, in_dim]),
        "h_in": TensorDesc("h_in", [1, seq, dim]),
    }
    nodes: List[OpNode] = [
        OpNode("op_001_cond_add", "Add", ["action_trajectory", "step_cond"], ["x_cond"]),
        OpNode(
            "op_002_in_proj",
            "Linear",
            ["x_cond"],
            ["h_in"],
            params={"weight": "expert.in_proj.weight"},
        ),
    ]

    store = ParamStore()
    param_specs: List[Tuple[str, Tuple[int, int], float]] = [
        ("expert.in_proj.weight", (dim, in_dim), 1.0 / math.sqrt(float(in_dim))),
    ]

    cur = "h_in"
    op_idx = 3
    for li in range(num_layers):
        p = f"expert.layers.{li}"
        n1_t = f"l{li}_n1"
        q_t = f"l{li}_q"
        k_t = f"l{li}_k"
        v_t = f"l{li}_v"
        qr_t = f"l{li}_qr"
        kr_t = f"l{li}_kr"
        attn_t = f"l{li}_attn"
        wo_t = f"l{li}_wo"
        h1_t = f"l{li}_h1"
        n2_t = f"l{li}_n2"
        g_t = f"l{li}_g"
        u_t = f"l{li}_u"
        glu_t = f"l{li}_glu"
        wd_t = f"l{li}_wd"
        h2_t = f"l{li}_h2"

        tensors.update({
            n1_t: TensorDesc(n1_t, [1, seq, dim]),
            q_t: TensorDesc(q_t, [1, seq, q_dim]),
            k_t: TensorDesc(k_t, [1, seq, kv_dim]),
            v_t: TensorDesc(v_t, [1, seq, kv_dim]),
            qr_t: TensorDesc(qr_t, [1, seq, q_dim]),
            kr_t: TensorDesc(kr_t, [1, seq, kv_dim]),
            attn_t: TensorDesc(attn_t, [1, seq, q_dim]),
            wo_t: TensorDesc(wo_t, [1, seq, dim]),
            h1_t: TensorDesc(h1_t, [1, seq, dim]),
            n2_t: TensorDesc(n2_t, [1, seq, dim]),
            g_t: TensorDesc(g_t, [1, seq, ffn_dim]),
            u_t: TensorDesc(u_t, [1, seq, ffn_dim]),
            glu_t: TensorDesc(glu_t, [1, seq, ffn_dim]),
            wd_t: TensorDesc(wd_t, [1, seq, dim]),
            h2_t: TensorDesc(h2_t, [1, seq, dim]),
        })

        wq_k = f"{p}.wq.weight"
        wk_k = f"{p}.wk.weight"
        wv_k = f"{p}.wv.weight"
        wo_k = f"{p}.wo.weight"
        wg_k = f"{p}.w_gate.weight"
        wu_k = f"{p}.w_up.weight"
        wd_k = f"{p}.w_down.weight"

        param_specs.extend([
            (wq_k, (q_dim, dim), 0.02),
            (wk_k, (kv_dim, dim), 0.02),
            (wv_k, (kv_dim, dim), 0.02),
            (wo_k, (dim, q_dim), 0.02 * res_scale),
            (wg_k, (ffn_dim, dim), 0.02),
            (wu_k, (ffn_dim, dim), 0.02),
            (wd_k, (dim, ffn_dim), 0.02 * res_scale),
        ])

        glu_op = "GeGLU" if glu_act == "gelu" else "SwiGLU"
        nodes.extend([
            OpNode(f"op_{op_idx:03d}_rmsnorm", "RMSNorm", [cur], [n1_t], attrs={"eps": eps, "affine_folded": True}),
            OpNode(f"op_{op_idx + 1:03d}_linear", "Linear", [n1_t], [q_t], params={"weight": wq_k}),
            OpNode(f"op_{op_idx + 2:03d}_linear", "Linear", [n1_t], [k_t], params={"weight": wk_k}),
            OpNode(f"op_{op_idx + 3:03d}_linear", "Linear", [n1_t], [v_t], params={"weight": wv_k}),
            OpNode(
                f"op_{op_idx + 4:03d}_rope",
                "RoPE",
                [q_t],
                [qr_t],
                attrs={"num_heads": num_q_heads, "head_dim": head_dim, "theta": rope_theta},
            ),
            OpNode(
                f"op_{op_idx + 5:03d}_rope",
                "RoPE",
                [k_t],
                [kr_t],
                attrs={"num_heads": num_kv_heads, "head_dim": head_dim, "theta": rope_theta},
            ),
            OpNode(
                f"op_{op_idx + 6:03d}_sdpa",
                "ScaledDotProductAttn",
                [qr_t, kr_t, v_t],
                [attn_t],
                attrs={
                    "num_q_heads": num_q_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "causal": False,
                    "scale": scale,
                },
            ),
            OpNode(f"op_{op_idx + 7:03d}_linear", "Linear", [attn_t], [wo_t], params={"weight": wo_k}),
            OpNode(f"op_{op_idx + 8:03d}_add", "Add", [cur, wo_t], [h1_t]),
            OpNode(f"op_{op_idx + 9:03d}_rmsnorm", "RMSNorm", [h1_t], [n2_t], attrs={"eps": eps, "affine_folded": True}),
            OpNode(f"op_{op_idx + 10:03d}_linear", "Linear", [n2_t], [g_t], params={"weight": wg_k}),
            OpNode(f"op_{op_idx + 11:03d}_linear", "Linear", [n2_t], [u_t], params={"weight": wu_k}),
            OpNode(f"op_{op_idx + 12:03d}_{glu_op.lower()}", glu_op, [g_t, u_t], [glu_t]),
            OpNode(f"op_{op_idx + 13:03d}_linear", "Linear", [glu_t], [wd_t], params={"weight": wd_k}),
            OpNode(f"op_{op_idx + 14:03d}_add", "Add", [h1_t, wd_t], [h2_t]),
        ])
        cur = h2_t
        op_idx += 15

    tensors.update({
        "final_n": TensorDesc("final_n", [1, seq, dim]),
        "vel": TensorDesc("vel", [1, seq, out_dim]),
        "dx": TensorDesc("dx", [1, seq, out_dim]),
        "action_next": TensorDesc("action_next", [1, seq, out_dim]),
    })
    out_w_k = "expert.out_proj.weight"
    param_specs.append((out_w_k, (out_dim, dim), 0.02))

    nodes.extend([
        OpNode(f"op_{op_idx:03d}_rmsnorm", "RMSNorm", [cur], ["final_n"], attrs={"eps": eps, "affine_folded": True}),
        OpNode(f"op_{op_idx + 1:03d}_linear", "Linear", ["final_n"], ["vel"], params={"weight": out_w_k}),
        OpNode(f"op_{op_idx + 2:03d}_scale", "Scale", ["vel"], ["dx"], attrs={"alpha": float(dt)}),
        OpNode(f"op_{op_idx + 3:03d}_add", "Add", ["action_trajectory", "dx"], ["action_next"]),
    ])

    for p_idx, (pname, pshape, pstd) in enumerate(param_specs):
        def _mk_loader(s_idx: int, sh: Tuple[int, int], std_v: float) -> Callable[[], np.ndarray]:
            def _load() -> np.ndarray:
                rng = np.random.default_rng(seed * 1009 + s_idx)
                return (rng.standard_normal(sh) * std_v).astype(np.float32)

            return _load

        store.register_lazy(
            name=pname,
            shape=pshape,
            dtype="fp32",
            loader=_mk_loader(p_idx, pshape, pstd),
        )

    graph = ATGraph(
        model_name=model_name,
        batch_size=1,
        inputs=["action_trajectory", "step_cond"],
        outputs=["action_next"],
        tensors=tensors,
        nodes=nodes,
        metadata={
            "source": "symbolic_vla_euler",
            "num_layers": num_layers,
            "dim": dim,
            "dt": float(dt),
        },
    )
    graph.validate()
    return graph, store


def _wrap_vla_loop_v2(
    model_name: str,
    loop_id: str,
    loop_name: str,
    table_name: str,
    trip_count: int,
    body_graph: ATGraph,
    store: ParamStore,
    seq: int = 16,
    action_dim: int = 32,
    extra_metadata: Dict[str, Any] | None = None,
) -> ATGraphV2:
    """Wrap a flow-matching denoising step ATGraph into a validated ``ATGraphV2``."""
    in_act_name = body_graph.inputs[0]
    in_cond_name = body_graph.inputs[1]
    out_act_name = body_graph.outputs[0]

    slot_cap = SlotCapability(in_act_name, "PING_PONG")
    body_stage = StageRegion(
        region_id=f"{model_name}_step_body",
        name=f"{loop_name}Body",
        graph=body_graph,
        inputs=[
            IOSpec(in_act_name, [1, seq, action_dim], "fp32", storage="L1_HANDOFF"),
            IOSpec(in_cond_name, [1, seq, action_dim], "fp32", storage="L1_HANDOFF"),
        ],
        outputs=[IOSpec(out_act_name, [1, seq, action_dim], "fp32", storage="L1_HANDOFF")],
        state_bindings=[slot_cap],
        contract=StageContract(stage_id=f"{model_name}_step_body", capabilities=[slot_cap]),
        domain="DEVICE",
        execution_order=0,
    )
    raw_loop = StaticLoopOp(
        loop_id=loop_id,
        name=loop_name,
        trip_count=int(trip_count),
        body=body_stage,
        carried_slots=[in_act_name],
        ping_pong_slots=[in_act_name],
        unroll_hint="DOUBLE_BUFFER",
    )
    folded_loop = fold_loop_step_conditioning(
        loop=raw_loop,
        store=store,
        step_fn=lambda step_idx: _make_sinusoidal_step_cond(step_idx, trip_count, seq, action_dim),
        table_name=table_name,
        input_tensor_name=in_cond_name,
    )

    meta = {
        "trip_count": int(trip_count),
        "euler_dt": 1.0 / float(trip_count),
        "step_cond_table": table_name,
    }
    if extra_metadata:
        meta.update(extra_metadata)

    graph_v2 = ATGraphV2(
        model_name=model_name,
        inputs=[IOSpec(in_act_name, [1, seq, action_dim], "fp32", storage="L1_HANDOFF")],
        outputs=[IOSpec(out_act_name, [1, seq, action_dim], "fp32", storage="L1_HANDOFF")],
        state_slots={
            in_act_name: StateSlot(
                slot_id=in_act_name,
                shape=[1, seq, action_dim],
                dtype="fp32",
                storage="L1_HANDOFF",
                ping_pong=True,
            )
        },
        regions=[folded_loop],
        param_store=store,
        metadata=meta,
    )
    errs = graph_v2.validate()
    if errs:
        raise RuntimeError(f"Invalid {model_name} ATGraphV2:\n  " + "\n  ".join(errs))
    return graph_v2


# =============================================================================
# Public Deterministic Model Factories (seed = 2026, batch = 1)
# =============================================================================


def build_yolox_e2e() -> Tuple[nn.Module, torch.Tensor]:
    """Construct full YOLOX-S E2E detection pipeline with 32x32 input."""
    model = _init_deterministic(YoloxE2EModel(), seed=E2E_SEED)
    torch.manual_seed(202611)
    x = torch.randn(1, 64, 32, 32, dtype=torch.float32) * 0.5
    return model, x


def build_bevformer_e2e() -> Tuple[nn.Module, torch.Tensor]:
    """Construct full BEVFormer-Small E2E perception pipeline (Stem + Self + CrossAttn)."""
    model = _init_deterministic(
        BevFormerE2EModel(num_layers=6, dim=256, num_heads=8, ffn_dim=512),
        seed=E2E_SEED,
    )
    torch.manual_seed(202612)
    x = torch.randn(1, 64, 16, 16, dtype=torch.float32) * 0.5
    return model, x


def build_meteor2_e2e() -> Tuple[nn.Module, torch.Tensor]:
    """Construct full METEOR 2 multi-task driving pipeline (Pool2d + Resize + GridSample)."""
    model = _init_deterministic(Meteor2E2EModel(), seed=E2E_SEED)
    with torch.no_grad():
        # Give bev_grid_proj moderate scale so clamp(-0.95, 0.95) samples interior BEV coords.
        model.bev_grid_proj.weight.mul_(0.5)
    torch.manual_seed(202613)
    x = torch.randn(1, 64, 16, 16, dtype=torch.float32) * 0.5
    return model, x


def build_pi05_e2e_10step_module() -> Tuple[VlaEulerStepModel, torch.Tensor, np.ndarray]:
    """Build deterministic PyTorch Pi-0.5 Euler step module, initial trajectory, and 10-step table."""
    expert, x_init = build_pi05()
    step_model = VlaEulerStepModel(expert, dt=0.1).eval()
    cond_table = np.stack(
        [_make_sinusoidal_step_cond(s, 10, 16, 32) for s in range(10)],
        axis=0,
    )
    return step_model, x_init, cond_table


def build_pi05_e2e_10step(lazy_weights: bool = False) -> Tuple[ATGraphV2, np.ndarray]:
    """Construct full Pi-0.5 10-Step Euler Flow-Matching ``ATGraphV2`` (311.53M Gemma Expert)."""
    torch.manual_seed(202604)
    x_init_t = torch.randn(1, 16, 32, dtype=torch.float32) * 0.5
    x_init_np = np.ascontiguousarray(x_init_t.numpy(), dtype=np.float32)

    if lazy_weights:
        body_graph, store = _build_symbolic_vla_euler_step_graph(
            model_name="pi05_e2e_step",
            num_layers=18,
            dim=1024,
            num_q_heads=8,
            num_kv_heads=1,
            head_dim=256,
            ffn_dim=4096,
            in_dim=32,
            out_dim=32,
            seq=16,
            glu_act="gelu",
            dt=0.1,
            rope_theta=10000.0,
            eps=1e-6,
            seed=E2E_SEED,
        )
        n_params = sum(int(shape_numel(store.ref(k).shape)) for k in store.keys())
    else:
        step_model, x_init_t, cond_table = build_pi05_e2e_10step_module()
        x_init_np = np.ascontiguousarray(x_init_t.detach().cpu().numpy(), dtype=np.float32)
        n_params = count_params(step_model)
        cond0 = torch.from_numpy(cond_table[0])
        body_graph, folded_params = export_pytorch_model(
            step_model,
            (x_init_t, cond0),
            model_name="pi05_e2e_step",
        )
        store = ParamStore.from_dict(folded_params)

    graph_v2 = _wrap_vla_loop_v2(
        model_name="pi05_e2e_10step",
        loop_id="pi05_euler_denoise_10step",
        loop_name="Pi05EulerDenoise10Step",
        table_name="pi05_adarms_step_table",
        trip_count=10,
        body_graph=body_graph,
        store=store,
        seq=16,
        action_dim=32,
        extra_metadata={"total_params": int(n_params), "architecture": "Gemma-300M 18L"},
    )
    return graph_v2, x_init_np


def build_groot_n17_e2e_4step_module() -> Tuple[VlaEulerStepModel, torch.Tensor, np.ndarray]:
    """Build deterministic PyTorch GR00T-N1.7 DiT step module, initial trajectory, and 4-step table."""
    expert, x_init = build_groot_n17()
    step_model = VlaEulerStepModel(expert, dt=0.25).eval()
    cond_table = np.stack(
        [_make_sinusoidal_step_cond(s, 4, 16, 32) for s in range(4)],
        axis=0,
    )
    return step_model, x_init, cond_table


def build_groot_n17_e2e_4step(lazy_weights: bool = False) -> Tuple[ATGraphV2, np.ndarray]:
    """Construct full GR00T-N1.7 4-Step DiT Flow-Matching ``ATGraphV2`` (453.13M DiT Expert)."""
    torch.manual_seed(202606)
    x_init_t = torch.randn(1, 16, 32, dtype=torch.float32) * 0.5
    x_init_np = np.ascontiguousarray(x_init_t.numpy(), dtype=np.float32)

    if lazy_weights:
        body_graph, store = _build_symbolic_vla_euler_step_graph(
            model_name="groot_n17_e2e_step",
            num_layers=16,
            dim=1536,
            num_q_heads=24,
            num_kv_heads=24,
            head_dim=64,
            ffn_dim=4096,
            in_dim=32,
            out_dim=32,
            seq=16,
            glu_act="silu",
            dt=0.25,
            rope_theta=10000.0,
            eps=1e-6,
            seed=E2E_SEED,
        )
        n_params = sum(int(shape_numel(store.ref(k).shape)) for k in store.keys())
    else:
        step_model, x_init_t, cond_table = build_groot_n17_e2e_4step_module()
        x_init_np = np.ascontiguousarray(x_init_t.detach().cpu().numpy(), dtype=np.float32)
        n_params = count_params(step_model)
        cond0 = torch.from_numpy(cond_table[0])
        body_graph, folded_params = export_pytorch_model(
            step_model,
            (x_init_t, cond0),
            model_name="groot_n17_e2e_step",
        )
        store = ParamStore.from_dict(folded_params)

    graph_v2 = _wrap_vla_loop_v2(
        model_name="groot_n17_e2e_4step",
        loop_id="groot_n17_dit_4step",
        loop_name="GrootN17Dit4Step",
        table_name="groot_n17_cond_step_table",
        trip_count=4,
        body_graph=body_graph,
        store=store,
        seq=16,
        action_dim=32,
        extra_metadata={"total_params": int(n_params), "architecture": "DiT 16L"},
    )
    return graph_v2, x_init_np


E2E_BENCHMARKS: Dict[str, E2EBenchmarkSpec] = {
    "yolox_e2e": E2EBenchmarkSpec(
        name="yolox_e2e",
        display_name="YOLOX-S E2E (32x32 SPPF+PAFPN)",
        domain="Autonomous Driving (2D Detection)",
        description=(
            "CSPDarknet Stem + Stages 2-5 + MaxPool2d SPPF + PAFPN Resize/Concat + "
            "Decoupled Class/Reg/Obj Heads on [1, 64, 32, 32]"
        ),
        kind="single_stage",
        trip_count=1,
        weight_format="BFP8",
        fidelity=2,
        default_iters=50,
        expected_ops=("Pool2d", "Resize", "Concat", "Im2Col", "Linear"),
        factory=build_yolox_e2e,
    ),
    "bevformer_e2e": E2EBenchmarkSpec(
        name="bevformer_e2e",
        display_name="BEVFormer-Small E2E (CrossAttn)",
        domain="Autonomous Driving (3D BEV)",
        description=(
            "Conv Feature Stem + 6-layer BEV Transformer with Self-Attention + "
            "CrossAttn(seq_q=128, seq_kv=64) + 3D Detection Head"
        ),
        kind="single_stage",
        trip_count=1,
        weight_format="BFP8",
        fidelity=2,
        default_iters=30,
        expected_ops=("Pool2d", "ScaledDotProductAttn", "CrossAttn", "Im2Col", "Linear"),
        factory=build_bevformer_e2e,
    ),
    "meteor2_e2e": E2EBenchmarkSpec(
        name="meteor2_e2e",
        display_name="METEOR 2 E2E (BEV GridSample)",
        domain="Autonomous Driving (Multi-Task E2E)",
        description=(
            "ResNet-34 FPN with MaxPool2d + Bilinear Resize + GridSample BEV Lift + "
            "BEV Conv Decoder + 4 Parallel Heads (Lane/Depth/Det3D/E2E)"
        ),
        kind="single_stage",
        trip_count=1,
        weight_format="BFP8",
        fidelity=2,
        default_iters=50,
        expected_ops=("Pool2d", "Resize", "GridSample", "Concat", "Linear"),
        factory=build_meteor2_e2e,
    ),
    "pi05_e2e_10step": E2EBenchmarkSpec(
        name="pi05_e2e_10step",
        display_name="Pi-0.5 E2E (10-Step Euler 311.5M)",
        domain="Robotics VLA (Flow Matching)",
        description=(
            "ATGraphV2 StaticLoopOp(trip_count=10) over full 18-layer 311.53M Gemma "
            "Action Expert + precomputed 10-step conditioning table + carried StateSlot"
        ),
        kind="multistep_v2",
        trip_count=10,
        weight_format="BFP8",
        fidelity=2,
        default_iters=10,
        expected_ops=("RMSNorm", "RoPE", "ScaledDotProductAttn", "GeGLU", "Linear"),
        factory=build_pi05_e2e_10step,
    ),
    "groot_n17_e2e_4step": E2EBenchmarkSpec(
        name="groot_n17_e2e_4step",
        display_name="GR00T-N1.7 E2E (4-Step DiT 453.1M)",
        domain="Humanoid Robotics VLA (DiT)",
        description=(
            "ATGraphV2 StaticLoopOp(trip_count=4) over full 16-layer 453.13M DiT "
            "Action Expert + precomputed 4-step conditioning table + carried StateSlot"
        ),
        kind="multistep_v2",
        trip_count=4,
        weight_format="BFP8",
        fidelity=2,
        default_iters=10,
        expected_ops=("RMSNorm", "RoPE", "ScaledDotProductAttn", "SwiGLU", "Linear"),
        factory=build_groot_n17_e2e_4step,
    ),
}

E2E_ORDER: List[str] = [
    "yolox_e2e",
    "bevformer_e2e",
    "meteor2_e2e",
    "pi05_e2e_10step",
    "groot_n17_e2e_4step",
]

__all__ = [
    "E2E_BENCHMARKS",
    "E2E_ORDER",
    "E2E_SEED",
    "E2EBenchmarkSpec",
    "BevFormerE2EModel",
    "Meteor2E2EModel",
    "VlaEulerStepModel",
    "YoloxE2EModel",
    "build_bevformer_e2e",
    "build_groot_n17_e2e_4step",
    "build_groot_n17_e2e_4step_module",
    "build_meteor2_e2e",
    "build_pi05_e2e_10step",
    "build_pi05_e2e_10step_module",
    "build_yolox_e2e",
    "compute_pcc",
    "count_params",
    "to_device_layout",
]
