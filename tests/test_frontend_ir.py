# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 frontends, Stage 2 AT-Graph SSA IR, and FP32 algebraic folding."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend.export_torch import eval_at_graph_fp32_extended, export_pytorch_model, tt_auturbo_rope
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


class _HalfSplitTableRopeAttn(nn.Module):
    """Unseen attention block using precomputed (cos, sin) half-split RoPE (BHSD or BSHD)."""

    def __init__(self, dim: int = 64, hq: int = 4, hkv: int = 2, seq: int = 12, bshd: bool = False) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dim // hq
        self.bshd = bshd
        self.wq = nn.Linear(dim, hq * self.dh, bias=False)
        self.wk = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wv = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wo = nn.Linear(hq * self.dh, dim, bias=False)
        pos = torch.arange(seq, dtype=torch.float32)[:, None]
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dh, 2, dtype=torch.float32) / self.dh))
        ang = pos * inv_freq[None, :]
        if bshd:
            self.register_buffer("cos", torch.cos(ang)[None, :, None, :])
            self.register_buffer("sin", torch.sin(ang)[None, :, None, :])
        else:
            self.register_buffer("cos", torch.cos(ang)[None, None, :, :])
            self.register_buffer("sin", torch.sin(ang)[None, None, :, :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        half = self.dh // 2
        if self.bshd:
            q = self.wq(x).view(b, s, self.hq, self.dh)
            k = self.wk(x).view(b, s, self.hkv, self.dh)
            v = self.wv(x).view(b, s, self.hkv, self.dh).transpose(1, 2)
            q = torch.cat((q[..., :half] * self.cos - q[..., half:] * self.sin,
                           q[..., half:] * self.cos + q[..., :half] * self.sin), dim=-1).transpose(1, 2)
            k = torch.cat((k[..., :half] * self.cos - k[..., half:] * self.sin,
                           k[..., :half] * self.sin + k[..., half:] * self.cos), dim=-1).transpose(1, 2)
        else:
            q = self.wq(x).view(b, s, self.hq, self.dh).transpose(1, 2)
            k = self.wk(x).view(b, s, self.hkv, self.dh).transpose(1, 2)
            v = self.wv(x).view(b, s, self.hkv, self.dh).transpose(1, 2)
            q = torch.cat((q[..., :half] * self.cos - q[..., half:] * self.sin,
                           q[..., :half] * self.sin + q[..., half:] * self.cos), dim=-1)
            k = torch.cat((k[..., :half] * self.cos - k[..., half:] * self.sin,
                           k[..., half:] * self.cos + k[..., :half] * self.sin), dim=-1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=(self.hq != self.hkv))
        return x + self.wo(a.transpose(1, 2).reshape(b, s, self.hq * self.dh))


class _QkNormRotateHalfMRopeBlock(nn.Module):
    """Unseen GQA block with per-head QKNorm, rotate_half mRoPE tables, and causal SDPA."""

    def __init__(
        self,
        dim: int = 64,
        hq: int = 4,
        hkv: int = 2,
        seq: int = 12,
        symmetric_tables: bool = True,
        native_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dim // hq
        self.native_rmsnorm = native_rmsnorm
        self.in_norm_w = nn.Parameter(torch.ones(dim))
        self.wq = nn.Linear(dim, hq * self.dh, bias=False)
        self.wk = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wv = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wo = nn.Linear(hq * self.dh, dim, bias=False)
        if native_rmsnorm:
            self.q_norm = nn.RMSNorm(self.dh, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.dh, eps=1e-6)
        else:
            self.q_norm_w = nn.Parameter(torch.ones(self.dh))
            self.k_norm_w = nn.Parameter(torch.ones(self.dh))
        self.post_norm_w = nn.Parameter(torch.ones(dim))
        self.wg = nn.Linear(dim, dim * 2, bias=False)
        self.wu = nn.Linear(dim, dim * 2, bias=False)
        self.wd = nn.Linear(dim * 2, dim, bias=False)
        if symmetric_tables:
            pos = torch.arange(seq, dtype=torch.float32)[:, None]
            inv_freq = 1.0 / (500000.0 ** (torch.arange(0, self.dh, 2, dtype=torch.float32) / self.dh))
            ang = torch.cat((pos * inv_freq[None, :], pos * inv_freq[None, :]), dim=-1)
            self.register_buffer("cos", torch.cos(ang)[None, None, :, :])
            self.register_buffer("sin", torch.sin(ang)[None, None, :, :])
        else:
            ang = torch.linspace(0.1, 2.5, seq * self.dh, dtype=torch.float32).reshape(1, 1, seq, self.dh)
            self.register_buffer("cos", torch.cos(ang))
            self.register_buffer("sin", torch.sin(ang))

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self._rms(x, self.in_norm_w)
        q4 = self.wq(h).view(b, s, self.hq, self.dh)
        k4 = self.wk(h).view(b, s, self.hkv, self.dh)
        if self.native_rmsnorm:
            q = self.q_norm(q4).transpose(1, 2)
            k = self.k_norm(k4).transpose(1, 2)
        else:
            q = self._rms(q4, self.q_norm_w).transpose(1, 2)
            k = self._rms(k4, self.k_norm_w).transpose(1, 2)
        v = self.wv(h).view(b, s, self.hkv, self.dh).transpose(1, 2)
        half = self.dh // 2
        q = q * self.cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * self.sin
        k = torch.cat((-k[..., half:], k[..., :half]), dim=-1) * self.sin + self.cos * k
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.hq != self.hkv))
        x = x + self.wo(a.transpose(1, 2).reshape(b, s, self.hq * self.dh))
        h2 = self._rms(x, self.post_norm_w)
        return x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))


class _StandaloneQkNormFlatModel(nn.Module):
    """Per-head RMSNorm that reshapes directly back to flat [1, S, H*dh]."""

    def __init__(self, dim: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.dh = dim // heads
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.RMSNorm(self.dh, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        return self.norm(self.proj(x).view(b, s, self.heads, self.dh)).reshape(b, s, d)


class _UnbatchedFusedQkvRopeBlock(nn.Module):
    """Unbatched 2D [S, D] attention block with fused QKV and 3D rotate_half RoPE."""

    def __init__(self, dim: int = 64, heads: int = 4, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.dh = dim // heads
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        pos = torch.arange(seq, dtype=torch.float32)[:, None]
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dh, 2, dtype=torch.float32) / self.dh))
        ang = torch.cat((pos * inv_freq[None, :], pos * inv_freq[None, :]), dim=-1)
        self.register_buffer("cos", torch.cos(ang))
        self.register_buffer("sin", torch.sin(ang))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(s, 3, self.heads, self.dh).permute(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        half = self.dh // 2
        q = q * self.cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * self.sin
        k = k * self.cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * self.sin
        a = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=False)[0]
        return x + self.proj(a.transpose(0, 1).reshape(s, d))


class _MultiViewGridSamplerNet(nn.Module):
    """Multi-view [V, C, H, W] sampler exercising N > 1 grid_sampler without NCHW->NHWC conversion."""

    def __init__(self, mode: str = "bilinear", padding_mode: str = "zeros", align_corners: bool = False) -> None:
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, feats: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
        sampled = F.grid_sample(
            feats,
            grids,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )
        return sampled.mean(dim=0)


@pytest.mark.parametrize("bshd", [False, True])
def test_lift_half_split_table_rope_zero_leftover_4d_ops(bshd: bool) -> None:
    """Half-split precomputed-table RoPE lifts to flat RoPE with 0 leftover 4D Transpose/Slice."""
    torch.manual_seed(101)
    model = _HalfSplitTableRopeAttn(dim=64, hq=4, hkv=2, seq=12, bshd=bshd).eval()
    x = torch.randn(1, 12, 64)
    graph, params = export_pytorch_model(model, x, model_name=f"half_split_rope_{int(bshd)}")

    op_types = [n.op_type for n in graph.nodes]
    rope_nodes = [n for n in graph.nodes if n.op_type == "RoPE"]
    assert len(rope_nodes) == 2
    assert "Transpose" not in op_types
    assert "Slice" not in op_types
    assert "Reshape" not in op_types
    assert "ScaledDotProductAttn" in op_types

    for rn in rope_nodes:
        assert rn.attrs["has_tables"] is True
        assert rn.attrs["rope_style"] == "half_split"
        assert rn.attrs["head_dim"] == 16
        assert params[rn.params["cos"]].shape == (12, 8)
        assert params[rn.params["sin"]].shape == (12, 8)
    assert len({rn.params["cos"] for rn in rope_nodes}) == 1
    assert len({rn.params["sin"] for rn in rope_nodes}) == 1
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5
    assert graph.metadata["fp32_fold_pcc"] > 0.999999

    reloaded = ATGraph.from_dict(graph.to_dict())
    got = eval_at_graph_fp32_extended(reloaded, params, {reloaded.inputs[0]: x.numpy()})[reloaded.outputs[0]]
    with torch.no_grad():
        ref = model(x).numpy()
    assert float(abs(got - ref).max()) < 1e-5


@pytest.mark.parametrize(
    ("symmetric_tables", "native_rmsnorm"),
    [(True, False), (False, True)],
)
def test_lift_qknorm_rotate_half_mrope_gqa_sdpa(symmetric_tables: bool, native_rmsnorm: bool) -> None:
    """QKNorm + rotate_half mRoPE + GQA SDPA lifts cleanly with 0 leftover 4D Reshape/Transpose/Slice."""
    torch.manual_seed(102)
    model = _QkNormRotateHalfMRopeBlock(
        dim=64,
        hq=4,
        hkv=2,
        seq=12,
        symmetric_tables=symmetric_tables,
        native_rmsnorm=native_rmsnorm,
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.uniform_(0.5, 1.5)
    x = torch.randn(1, 12, 64)
    graph, params = export_pytorch_model(
        model, x, model_name=f"qknorm_mrope_{int(symmetric_tables)}_{int(native_rmsnorm)}"
    )

    op_types = [n.op_type for n in graph.nodes]
    qk_nodes = [n for n in graph.nodes if n.op_type == "QKNorm"]
    rope_nodes = [n for n in graph.nodes if n.op_type == "RoPE"]
    assert len(qk_nodes) == 2
    assert len(rope_nodes) == 2
    assert "ScaledDotProductAttn" in op_types
    assert "SwiGLU" in op_types
    assert "Reshape" not in op_types
    assert "Transpose" not in op_types
    assert "Slice" not in op_types

    expected_heads = [4, 2]
    for qk_nd, h_exp in zip(qk_nodes, expected_heads):
        assert qk_nd.attrs["num_heads"] == h_exp
        assert qk_nd.attrs["head_dim"] == 16
        assert abs(qk_nd.attrs["eps"] - 1e-6) < 1e-12
        assert "weight" in qk_nd.params
        assert params[qk_nd.params["weight"]].shape == (16,)

    expected_tbl_cols = 8 if symmetric_tables else 16
    for rn, h_exp in zip(rope_nodes, expected_heads):
        assert rn.attrs["num_heads"] == h_exp
        assert rn.attrs["head_dim"] == 16
        assert rn.attrs["rope_style"] == "rotate_half"
        assert rn.attrs["has_tables"] is True
        assert params[rn.params["cos"]].shape == (12, expected_tbl_cols)
        assert params[rn.params["sin"]].shape == (12, expected_tbl_cols)
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5
    assert graph.metadata["fp32_fold_pcc"] > 0.999999

    standalone = _StandaloneQkNormFlatModel(dim=32, heads=4).eval()
    x_s = torch.randn(1, 8, 32)
    g_s, p_s = export_pytorch_model(standalone, x_s, model_name="qknorm_flat")
    assert [n.op_type for n in g_s.nodes] == ["Linear", "QKNorm"]
    assert g_s.nodes[1].attrs["num_heads"] == 4
    assert g_s.nodes[1].attrs["head_dim"] == 8
    assert p_s[g_s.nodes[1].params["weight"]].shape == (8,)
    assert g_s.metadata["fp32_fold_max_abs_diff"] < 1e-5


@pytest.mark.parametrize(
    ("mode", "padding_mode", "align_corners"),
    [
        ("bilinear", "zeros", False),
        ("bilinear", "border", True),
        ("nearest", "zeros", False),
    ],
)
def test_export_unbatched_2d_and_multiview_grid_sampler(
    mode: str, padding_mode: str, align_corners: bool
) -> None:
    """allow_non_unit_batch=True exports unbatched [S, D] and multi-view [V, C, H, W] grid_sampler."""
    torch.manual_seed(103)
    unbatched = _UnbatchedFusedQkvRopeBlock(dim=64, heads=4, seq=16).eval()
    x2d = torch.randn(16, 64)
    with pytest.raises(ValueError, match="batch=1"):
        export_pytorch_model(unbatched, x2d, model_name="unbatched_reject")

    g2d, p2d = export_pytorch_model(
        unbatched, x2d, model_name="unbatched_2d_rope", allow_non_unit_batch=True
    )
    op2d = [n.op_type for n in g2d.nodes]
    assert op2d.count("RoPE") == 2
    assert "ScaledDotProductAttn" in op2d
    assert "Transpose" not in op2d
    for rn in [n for n in g2d.nodes if n.op_type == "RoPE"]:
        assert rn.attrs["has_tables"] is True
        assert rn.attrs["rope_style"] == "rotate_half"
        assert p2d[rn.params["cos"]].shape == (16, 8)
    assert g2d.metadata["fp32_fold_max_abs_diff"] < 1e-5

    mv = _MultiViewGridSamplerNet(mode=mode, padding_mode=padding_mode, align_corners=align_corners).eval()
    feats = torch.randn(6, 12, 7, 9)
    grids = torch.empty(6, 5, 4, 2).uniform_(-1.2, 1.2)
    with pytest.raises(ValueError, match="batch=1"):
        export_pytorch_model(mv, (feats, grids), model_name="mv_reject")

    g_mv, _ = export_pytorch_model(
        mv,
        (feats, grids),
        model_name=f"mv_gs_{mode}_{padding_mode}",
        allow_non_unit_batch=True,
    )
    gs_nodes = [n for n in g_mv.nodes if n.op_type == "GridSample"]
    assert len(gs_nodes) == 1
    assert gs_nodes[0].attrs["layout"] == "NCHW"
    assert gs_nodes[0].attrs["n_batch"] == 6
    assert gs_nodes[0].attrs["h_in"] == 7 and gs_nodes[0].attrs["w_in"] == 9
    assert gs_nodes[0].attrs["h_out"] == 5 and gs_nodes[0].attrs["w_out"] == 4
    assert g_mv.metadata["fp32_fold_max_abs_diff"] < 1e-5

