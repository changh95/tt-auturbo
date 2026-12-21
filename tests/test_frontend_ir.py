# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 frontends, Stage 2 AT-Graph SSA IR, and FP32 algebraic folding."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend.export_torch import export_pytorch_model, tt_auturbo_rope
from ir.at_graph import ATGraph, OpNode, TensorDesc


class _FoldedMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x), approximate="tanh")
        h = h + F.silu(self.fc2(self.ln1(h)))
        return self.fc3(h)


class _MiniTransformer(nn.Module):
    def __init__(self, dim: int = 64, hq: int = 4, hkv: int = 2) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dim // hq
        self.n1 = nn.RMSNorm(dim, eps=1e-5)
        self.wq = nn.Linear(dim, hq * self.dh, bias=False)
        self.wk = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wv = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wo = nn.Linear(hq * self.dh, dim, bias=False)
        self.n2 = nn.RMSNorm(dim, eps=1e-5)
        self.wg = nn.Linear(dim, 128, bias=False)
        self.wu = nn.Linear(dim, 128, bias=False)
        self.wd = nn.Linear(128, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.n1(x)
        q = tt_auturbo_rope(self.wq(n), self.hq, self.dh, 10000.0)
        k = tt_auturbo_rope(self.wk(n), self.hkv, self.dh, 10000.0)
        v = self.wv(n)
        q4 = q.view(1, seq, self.hq, self.dh).transpose(1, 2)
        k4 = k.view(1, seq, self.hkv, self.dh).transpose(1, 2)
        v4 = v.view(1, seq, self.hkv, self.dh).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=(self.hq != self.hkv))
        attn = attn.transpose(1, 2).reshape(1, seq, self.hq * self.dh)
        h = x + self.wo(attn)
        n2 = self.n2(h)
        return h + self.wd(F.silu(self.wg(n2)) * self.wu(n2))


class _MiniCspCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cv1 = nn.Conv2d(16, 16, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.cv2 = nn.Conv2d(16, 16, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = F.silu(self.bn1(self.cv1(x)))
        return F.silu(self.bn2(self.cv2(a)))


class _CustomUnaryAndBmm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(64, 64, bias=False)
        self.w2 = nn.Linear(64, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.clamp(F.leaky_relu(self.w1(x) * 0.5 + 0.1, negative_slope=0.1), -2.0, 2.0)
        b = F.hardswish(self.w2(x))
        a4 = a.view(1, 16, 2, 32).transpose(1, 2)
        b4 = b.view(1, 16, 2, 32).transpose(1, 2)
        y = torch.matmul(a4, b4.transpose(-2, -1))
        return y.transpose(1, 2).reshape(1, 16, 32)


def test_atgraph_validation_errors() -> None:
    """ATGraph.validate must reject non-batch-1, SSA violations, and unknown ops."""
    bad_batch = ATGraph(
        model_name="bad",
        batch_size=2,
        inputs=["x"],
        outputs=["x"],
        tensors={"x": TensorDesc("x", [2, 16, 32])},
        nodes=[],
    )
    with pytest.raises(ValueError, match="batch_size == 1"):
        bad_batch.validate()

    bad_ssa = ATGraph(
        model_name="bad_ssa",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={"x": TensorDesc("x", [1, 16, 32]), "y": TensorDesc("y", [1, 16, 32])},
        nodes=[OpNode("n0", "ReLU", ["missing_tensor"], ["y"])],
    )
    with pytest.raises(ValueError, match="undefined tensor"):
        bad_ssa.validate()

    bad_op = ATGraph(
        model_name="bad_op",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={"x": TensorDesc("x", [1, 16, 32]), "y": TensorDesc("y", [1, 16, 32])},
        nodes=[OpNode("n0", "QuantumOp", ["x"], ["y"])],
    )
    with pytest.raises(ValueError, match="Unsupported primitive op"):
        bad_op.validate()


def test_export_pytorch_mlp_and_roundtrip(tmp_path: Path) -> None:
    """PyTorch MLP export folds LayerNorm into Linear with FP32 parity and JSON round-trips."""
    torch.manual_seed(0)
    model = _FoldedMlp().eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="folded_mlp")

    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5
    assert graph.metadata["fp32_fold_pcc"] > 0.999999
    assert any("fold_layernorm" in t for t in graph.folded_transforms)

    p = tmp_path / "mlp.atgraph.json"
    graph.save(p)
    reloaded = ATGraph.load(p)
    assert reloaded.to_dict() == graph.to_dict()


def test_export_pytorch_transformer_gqa_rope_swiglu() -> None:
    """Transformer export canonicalizes GQA SDPA, RoPE, RMSNorm folding, and SwiGLU."""
    torch.manual_seed(1)
    model = _MiniTransformer().eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="mini_tx")

    op_types = {n.op_type for n in graph.nodes}
    assert {"RMSNorm", "RoPE", "ScaledDotProductAttn", "SwiGLU", "Linear"}.issubset(op_types)
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_pytorch_conv2d_bn_folding() -> None:
    """BatchNorm2d folds into Conv2d; 1x1 lowers to Linear and 3x3 lowers to Im2Col+Linear."""
    torch.manual_seed(2)
    model = _MiniCspCnn().eval()
    with torch.no_grad():
        model.bn1.running_mean.normal_(0.0, 0.2)
        model.bn1.running_var.uniform_(0.5, 2.0)
        model.bn2.running_mean.normal_(0.0, 0.2)
        model.bn2.running_var.uniform_(0.5, 2.0)

    x = torch.randn(1, 16, 8, 8)
    graph, _ = export_pytorch_model(model, x, model_name="mini_cnn")

    op_types = [n.op_type for n in graph.nodes]
    assert "BatchNorm2d" not in op_types
    assert "Conv2d" not in op_types
    assert "Im2Col" in op_types
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_custom_unary_and_bmm() -> None:
    """Export supports arbitrary scalar/unary chains and transposed BatchedMatMul."""
    torch.manual_seed(3)
    model = _CustomUnaryAndBmm().eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="unary_bmm")

    op_types = {n.op_type for n in graph.nodes}
    assert {"Scale", "AddConst", "LeakyReLU", "Clamp", "HardSwish", "BatchedMatMul"}.issubset(op_types)
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5
