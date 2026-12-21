# SPDX-License-Identifier: Apache-2.0
"""Canonical PyTorch benchmark models for autonomous driving and robotics VLAs.

Provides deterministic, batch=1 PyTorch ``nn.Module`` definitions for six
representative edge-AI workloads evaluated head-to-head on Tenstorrent
Blackhole p150b (``tt-auturbo`` vs ``tt-nn`` Traced):

  1. ``yolox``       — Autoware YOLOX-S CSP-Darknet (Stages 2–5 + Decoupled Head)
  2. ``bevformer``   — Autoware BEVFormer-Small (6-layer BEV Transformer + 3D Head)
  3. ``meteor2``     — TIER IV METEOR v2 Multi-Task Driving Network (ResNet34-FPN + 4 Heads)
  4. ``pi05``        — Physical Intelligence Pi-0.5 (18-layer Gemma-300M Action Expert, 311.5M)
  5. ``wall_oss_05`` — X-Square Robot Wall-OSS-0.5 (24-layer Qwen2.5-0.5B VLA Backbone, 357.8M)
  6. ``groot_n17``   — NVIDIA Isaac GR00T-N1.7 (16-layer DiT Action Expert, 453.1M)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend.export_torch import tt_auturbo_rope


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata describing a canonical benchmark model and its input/output contract."""

    name: str
    display_name: str
    domain: str
    description: str
    weight_format: str
    fidelity: int
    default_iters: int
    factory: Callable[[], Tuple[nn.Module, torch.Tensor]]


class _ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU/ReLU block."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int,
        stride: int = 1,
        pad: int = 0,
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=stride, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-5)
        self.act = nn.SiLU() if act == "silu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _CspDarknetStage(nn.Module):
    """YOLOX-S Cross-Stage Partial block: split 1x1 + residual bottleneck + concat + fuse."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        c_mid = c_out // 2
        self.cv1 = _ConvBNAct(c_in, c_mid, k=1, act="silu")
        self.cv2 = _ConvBNAct(c_in, c_mid, k=1, act="silu")
        self.bt1 = _ConvBNAct(c_mid, c_mid, k=1, act="silu")
        self.bt2 = _ConvBNAct(c_mid, c_mid, k=3, stride=1, pad=1, act="silu")
        self.cv3 = _ConvBNAct(c_mid * 2, c_out, k=1, act="silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.cv1(x)
        a = a + self.bt2(self.bt1(a))
        b = self.cv2(x)
        return self.cv3(torch.cat([a, b], dim=1))


class YoloxSModel(nn.Module):
    """Autoware YOLOX-S CSP-Darknet (Stages 2-5) with decoupled detection head."""

    def __init__(self) -> None:
        super().__init__()
        self.down2 = _ConvBNAct(64, 128, k=3, stride=2, pad=1, act="silu")
        self.csp3 = _CspDarknetStage(128, 128)
        self.down3 = _ConvBNAct(128, 256, k=3, stride=2, pad=1, act="silu")
        self.csp4 = _CspDarknetStage(256, 256)
        self.down4 = _ConvBNAct(256, 512, k=3, stride=1, pad=1, act="silu")
        self.csp5 = _CspDarknetStage(512, 512)
        self.head_stem = _ConvBNAct(512, 256, k=1, act="silu")
        self.head_cls = _ConvBNAct(256, 256, k=3, stride=1, pad=1, act="silu")
        self.head_out = nn.Conv2d(256, 96, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.csp3(self.down2(x))
        h = self.csp4(self.down3(h))
        h = self.csp5(self.down4(h))
        return self.head_out(self.head_cls(self.head_stem(h)))


class _BevFormerLayer(nn.Module):
    """Single BEVFormer-Small Transformer layer (LayerNorm + 8-head Attention + ReLU FFN)."""

    def __init__(self, dim: int = 256, num_heads: int = 8, ffn_dim: int = 512) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n1 = self.norm1(x)
        q = self.wq(n1).view(1, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(n1).view(1, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(n1).view(1, seq, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(1, seq, self.num_heads * self.head_dim)
        h = x + self.wo(attn)
        n2 = self.norm2(h)
        return h + self.fc2(F.relu(self.fc1(n2)))


class BevFormerSmallModel(nn.Module):
    """Autoware BEVFormer-Small 6-layer BEV Transformer (seq=256, d=256, 8h) + 3D head."""

    def __init__(self, num_layers: int = 6, dim: int = 256, num_heads: int = 8, ffn_dim: int = 512) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_BevFormerLayer(dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim, eps=1e-5)
        self.cls_head = nn.Linear(dim, 16, bias=False)
        self.reg_head = nn.Linear(dim, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        n = self.final_norm(h)
        return torch.cat([self.cls_head(n), self.reg_head(n)], dim=-1)


class _ResNetBasicBlock(nn.Module):
    """ResNet-34 BasicBlock with optional stride-2 projection skip."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _ConvBNAct(c_in, c_out, k=3, stride=stride, pad=1, act="relu")
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out, eps=1e-5)
        self.down = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out, eps=1e-5),
            )
            if (stride != 1 or c_in != c_out)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.down(x) if self.down is not None else x
        return F.relu(self.bn2(self.conv2(self.conv1(x))) + skip)


class Meteor2Model(nn.Module):
    """TIER IV METEOR v2 multi-task driving backbone (ResNet-34 FPN + BEV decoder + 4 heads)."""

    def __init__(self) -> None:
        super().__init__()
        # ResNet-34 stages (64 -> 128 -> 256 -> 512)
        self.layer2_0 = _ResNetBasicBlock(64, 128, stride=2)
        self.layer2_1 = _ResNetBasicBlock(128, 128, stride=1)
        self.layer3_0 = _ResNetBasicBlock(128, 256, stride=2)
        self.layer3_1 = _ResNetBasicBlock(256, 256, stride=1)
        self.layer4_0 = _ResNetBasicBlock(256, 512, stride=1)
        self.layer4_1 = _ResNetBasicBlock(512, 512, stride=1)
        # FPN 160ch lateral fusion + multi-task BEV decoder (160 -> 256 -> 160 -> 128)
        self.fpn_lat = _ConvBNAct(512, 160, k=1, act="relu")
        self.fpn_fuse = _ConvBNAct(160, 160, k=3, stride=1, pad=1, act="relu")
        self.bev_dec1 = _ConvBNAct(160, 256, k=3, stride=1, pad=1, act="relu")
        self.bev_dec2 = _ConvBNAct(256, 160, k=3, stride=1, pad=1, act="relu")
        self.bev_dec3 = _ConvBNAct(160, 128, k=3, stride=1, pad=1, act="relu")
        # 4 parallel driving heads: lane seg (16), depth bins (64), 3D det (16), E2E waypoints (32)
        self.head_lane = nn.Conv2d(128, 16, kernel_size=1, bias=False)
        self.head_depth = nn.Conv2d(128, 64, kernel_size=1, bias=False)
        self.head_det3d = nn.Conv2d(128, 16, kernel_size=1, bias=False)
        self.head_e2e = nn.Conv2d(128, 32, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer2_1(self.layer2_0(x))
        h = self.layer3_1(self.layer3_0(h))
        h = self.layer4_1(self.layer4_0(h))
        f = self.fpn_fuse(self.fpn_lat(h))
        b = self.bev_dec3(self.bev_dec2(self.bev_dec1(f)))
        return torch.cat(
            [self.head_lane(b), self.head_depth(b), self.head_det3d(b), self.head_e2e(b)],
            dim=1,
        )


class _VlaTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE, MHA/GQA/MQA, and SwiGLU or GeGLU MLP."""

    def __init__(
        self,
        dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_dim: int,
        glu_act: str = "silu",
        rope_theta: float = 10000.0,
        causal: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_dim = num_q_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.glu_act = glu_act
        self.rope_theta = rope_theta
        self.causal = causal

        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.wq = nn.Linear(dim, self.q_dim, bias=False)
        self.wk = nn.Linear(dim, self.kv_dim, bias=False)
        self.wv = nn.Linear(dim, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, dim, bias=False)

        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.w_gate = nn.Linear(dim, ffn_dim, bias=False)
        self.w_up = nn.Linear(dim, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n1 = self.norm1(x)
        q = tt_auturbo_rope(self.wq(n1), self.num_q_heads, self.head_dim, self.rope_theta)
        k = tt_auturbo_rope(self.wk(n1), self.num_kv_heads, self.head_dim, self.rope_theta)
        v = self.wv(n1)
        q4 = q.view(1, seq, self.num_q_heads, self.head_dim).transpose(1, 2)
        k4 = k.view(1, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v4 = v.view(1, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q4,
            k4,
            v4,
            is_causal=self.causal,
            enable_gqa=(self.num_q_heads != self.num_kv_heads),
        )
        attn = attn.transpose(1, 2).reshape(1, seq, self.q_dim)
        h = x + self.wo(attn)

        n2 = self.norm2(h)
        g = self.w_gate(n2)
        act_g = F.gelu(g, approximate="tanh") if self.glu_act == "gelu" else F.silu(g)
        return h + self.w_down(act_g * self.w_up(n2))


class VlaBackboneModel(nn.Module):
    """Generic VLA Transformer backbone (Pi-0.5 Action Expert, Wall-OSS-0.5, GR00T-N1.7 DiT)."""

    def __init__(
        self,
        num_layers: int,
        dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_dim: int,
        in_dim: int,
        out_dim: int,
        glu_act: str = "silu",
        rope_theta: float = 10000.0,
        causal: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim, bias=False) if in_dim != dim else None
        self.layers = nn.ModuleList(
            [
                _VlaTransformerBlock(
                    dim=dim,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    ffn_dim=ffn_dim,
                    glu_act=glu_act,
                    rope_theta=rope_theta,
                    causal=causal,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(dim, eps=eps)
        self.out_proj = nn.Linear(dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x) if self.in_proj is not None else x
        for layer in self.layers:
            h = layer(h)
        return self.out_proj(self.final_norm(h))


def _init_deterministic(model: nn.Module, seed: int = 2026) -> nn.Module:
    """Initialize model weights and BatchNorm stats deterministically for reproducible benchmarks."""
    torch.manual_seed(seed)
    num_layers = len(getattr(model, "layers", []))
    res_scale = 1.0 / (2.0 * max(1, num_layers)) ** 0.5 if num_layers > 0 else 1.0
    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                if name == "in_proj":
                    std = 1.0 / (m.weight.shape[1] ** 0.5)
                elif name.endswith(".wo") or name.endswith(".w_down") or name.endswith(".fc2"):
                    std = 0.02 * res_scale
                else:
                    std = 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.7, 1.3)
                m.bias.normal_(0.0, 0.1)
            elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)):
                m.weight.uniform_(0.85, 1.15)
                if getattr(m, "bias", None) is not None:
                    m.bias.zero_()
    return model.eval()


def build_yolox() -> Tuple[nn.Module, torch.Tensor]:
    """Construct Autoware YOLOX-S CSP-Darknet model and batch=1 input."""
    model = _init_deterministic(YoloxSModel(), seed=2026)
    torch.manual_seed(202601)
    x = torch.randn(1, 64, 16, 16, dtype=torch.float32) * 0.5
    return model, x


def build_bevformer() -> Tuple[nn.Module, torch.Tensor]:
    """Construct Autoware BEVFormer-Small 6-layer BEV Transformer and batch=1 input."""
    model = _init_deterministic(BevFormerSmallModel(num_layers=6, dim=256, num_heads=8, ffn_dim=512), seed=2026)
    torch.manual_seed(202602)
    x = torch.randn(1, 128, 256, dtype=torch.float32) * 0.5
    return model, x


def build_meteor2() -> Tuple[nn.Module, torch.Tensor]:
    """Construct TIER IV METEOR v2 multi-task driving backbone + 4 heads and batch=1 input."""
    model = _init_deterministic(Meteor2Model(), seed=2026)
    torch.manual_seed(202603)
    x = torch.randn(1, 64, 16, 16, dtype=torch.float32) * 0.5
    return model, x


def build_pi05() -> Tuple[nn.Module, torch.Tensor]:
    """Construct Physical Intelligence Pi-0.5 full 18-layer Gemma-300M Action Expert (311.5M params)."""
    model = _init_deterministic(
        VlaBackboneModel(
            num_layers=18,
            dim=1024,
            num_q_heads=8,
            num_kv_heads=1,
            head_dim=256,
            ffn_dim=4096,
            in_dim=32,
            out_dim=32,
            glu_act="gelu",
            rope_theta=10000.0,
            causal=False,
            eps=1e-6,
        ),
        seed=2026,
    )
    torch.manual_seed(202604)
    x = torch.randn(1, 16, 32, dtype=torch.float32) * 0.5
    return model, x


def build_wall_oss_05() -> Tuple[nn.Module, torch.Tensor]:
    """Construct X-Square Robot Wall-OSS-0.5 full 24-layer Qwen2.5-0.5B VLA backbone (357.8M params)."""
    model = _init_deterministic(
        VlaBackboneModel(
            num_layers=24,
            dim=896,
            num_q_heads=14,
            num_kv_heads=2,
            head_dim=64,
            ffn_dim=4864,
            in_dim=896,
            out_dim=32,
            glu_act="silu",
            rope_theta=1000000.0,
            causal=True,
            eps=1e-6,
        ),
        seed=2026,
    )
    torch.manual_seed(202605)
    x = torch.randn(1, 16, 896, dtype=torch.float32) * 0.5
    return model, x


def build_groot_n17() -> Tuple[nn.Module, torch.Tensor]:
    """Construct NVIDIA Isaac GR00T-N1.7 full 16-layer DiT Action Expert (453.1M params)."""
    model = _init_deterministic(
        VlaBackboneModel(
            num_layers=16,
            dim=1536,
            num_q_heads=24,
            num_kv_heads=24,
            head_dim=64,
            ffn_dim=4096,
            in_dim=32,
            out_dim=32,
            glu_act="silu",
            rope_theta=10000.0,
            causal=False,
            eps=1e-6,
        ),
        seed=2026,
    )
    torch.manual_seed(202606)
    x = torch.randn(1, 16, 32, dtype=torch.float32) * 0.5
    return model, x


BENCHMARKS: Dict[str, BenchmarkSpec] = {
    "yolox": BenchmarkSpec(
        name="yolox",
        display_name="YOLO-X (YOLOX-S)",
        domain="Autonomous Driving (2D Vision)",
        description="CSP-Darknet Stages 2–5 (64/128/256/512) + Decoupled Head, 19 Conv+BN+SiLU",
        weight_format="BFP8",
        fidelity=2,
        default_iters=100,
        factory=build_yolox,
    ),
    "bevformer": BenchmarkSpec(
        name="bevformer",
        display_name="BEVFormer (Small)",
        domain="Autonomous Driving (3D BEV)",
        description="6-layer BEV Transformer (seq=128, d=256, 8h×32, FFN 512, ReLU) + 3D Head",
        weight_format="BFP8",
        fidelity=2,
        default_iters=50,
        factory=build_bevformer,
    ),
    "meteor2": BenchmarkSpec(
        name="meteor2",
        display_name="METEOR 2",
        domain="Autonomous Driving (Multi-Task E2E)",
        description="ResNet-34 FPN (160ch) + BEV Decoder + 4 Parallel Heads (Lane/Depth/Det3D/E2E)",
        weight_format="BFP8",
        fidelity=2,
        default_iters=100,
        factory=build_meteor2,
    ),
    "pi05": BenchmarkSpec(
        name="pi05",
        display_name="Pi-0.5 (Action Expert)",
        domain="Robotics VLA",
        description="Full 18-layer Gemma-300M Action Expert (d=1024, MQA 8:1×256, GeGLU 4096, H=16)",
        weight_format="BFP8",
        fidelity=2,
        default_iters=30,
        factory=build_pi05,
    ),
    "wall_oss_05": BenchmarkSpec(
        name="wall_oss_05",
        display_name="Wall-OSS-0.5",
        domain="Robotics VLA",
        description="Full 24-layer Qwen2.5-0.5B VLA Backbone (d=896, GQA 14:2×64, SwiGLU 4864, seq=16)",
        weight_format="BFP8",
        fidelity=2,
        default_iters=30,
        factory=build_wall_oss_05,
    ),
    "groot_n17": BenchmarkSpec(
        name="groot_n17",
        display_name="GR00T-N1.7 (DiT Expert)",
        domain="Humanoid Robotics VLA",
        description="Full 16-layer DiT Flow-Matching Expert (d=1536, 24h×64, SwiGLU 4096, H=16)",
        weight_format="BFP8",
        fidelity=2,
        default_iters=30,
        factory=build_groot_n17,
    ),
}

BENCHMARK_ORDER: List[str] = ["yolox", "bevformer", "meteor2", "pi05", "wall_oss_05", "groot_n17"]


def count_params(model: nn.Module) -> int:
    """Return total trainable parameter count for a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def to_device_layout(arr: np.ndarray) -> np.ndarray:
    """Convert 4D NCHW ``[1, C, H, W]`` arrays into flat NHWC ``[1, H*W, C]`` for AT-Graph."""
    if arr.ndim == 4:
        _, c, h, w = arr.shape
        return np.ascontiguousarray(arr.transpose(0, 2, 3, 1).reshape(1, h * w, c), dtype="<f4")
    return np.ascontiguousarray(arr, dtype="<f4")


def compute_pcc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson Correlation Coefficient between two arrays in FP64."""
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 0.0 else 1.0
