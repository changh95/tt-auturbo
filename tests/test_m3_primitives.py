# SPDX-License-Identifier: Apache-2.0
"""Milestone M3 (v0.4) tests: 28-primitive IR/PyTorch frontend and multi-stage ATGraphV2 compiler."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from compiler import (
    MultiStageCompileResult,
    compile_graph_v2,
    run_multistage_numpy_reference,
)
from frontend.export_torch import export_pytorch_model
from frontend.loop_opt import fold_loop_step_conditioning
from frontend.partition_host_device import partition_host_device
from ir.at_graph import ATGraph, M3_PRIMITIVE_OPS, OpNode, SUPPORTED_OPS, TensorDesc, V1_SUPPORTED_OPS
from ir.param_store import ParamStore
from ir.regions import (
    ATGraphV2,
    IOSpec,
    SlotCapability,
    StageContract,
    StageRegion,
    StateSlot,
    StaticLoopOp,
)


# =============================================================================
# 1. IR Primitive Basis Tests
# =============================================================================


def test_m3_supported_ops_basis_and_backward_compat() -> None:
    """SUPPORTED_OPS includes all 12 M3 primitives while preserving 100% of v0.1 ops."""
    expected_m3 = {
        "DepthwiseConv2d",
        "Pool2d",
        "Resize",
        "GridSample",
        "Gather",
        "ScatterReduce",
        "QKNorm",
        "MRoPE",
        "CrossAttn",
        "DCNv2",
        "MSDeformAttn",
        "Embedding",
    }
    assert expected_m3.issubset(SUPPORTED_OPS)
    assert expected_m3 == M3_PRIMITIVE_OPS
    assert V1_SUPPORTED_OPS.issubset(SUPPORTED_OPS)

    g = ATGraph(
        model_name="m3_basis_smoke",
        batch_size=1,
        inputs=["tok", "img", "grid"],
        outputs=["y"],
        tensors={
            "tok": TensorDesc("tok", [1, 8], "INT64"),
            "img": TensorDesc("img", [1, 16, 8]),
            "grid": TensorDesc("grid", [1, 4, 4, 2]),
            "e": TensorDesc("e", [1, 8, 8]),
            "q": TensorDesc("q", [1, 8, 8]),
            "r": TensorDesc("r", [1, 8, 8]),
            "dw": TensorDesc("dw", [1, 16, 8]),
            "gs": TensorDesc("gs", [1, 16, 8]),
            "y": TensorDesc("y", [1, 8, 8]),
        },
        nodes=[
            OpNode("n0", "Embedding", ["tok"], ["e"], params={"weight": "emb.w"}),
            OpNode("n1", "QKNorm", ["e"], ["q"], attrs={"head_dim": 4}),
            OpNode("n2", "MRoPE", ["q"], ["r"], attrs={"num_heads": 2, "head_dim": 4}),
            OpNode("n3", "DepthwiseConv2d", ["img"], ["dw"], attrs={"groups": 8}),
            OpNode("n4", "GridSample", ["dw", "grid"], ["gs"], attrs={"mode": "bilinear"}),
            OpNode("n5", "CrossAttn", ["r", "gs", "gs"], ["y"], attrs={"seq_q": 8, "seq_kv": 16}),
        ],
    )
    g.validate()
    reloaded = ATGraph.from_dict(g.to_dict())
    reloaded.validate()
    assert reloaded.to_dict() == g.to_dict()


# =============================================================================
# 2. PyTorch Export Lowering Tests for All M3 Primitives
# =============================================================================


class _Pool2dModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.max_p = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.max_idx_p = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, return_indices=True)
        self.avg_p = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.adap_p = nn.AdaptiveAvgPool2d((2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.max_p(x)
        h, _ = self.max_idx_p(h)
        h = self.avg_p(h)
        return self.adap_p(h)


class _ResizeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up_nearest = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_bilinear = nn.Upsample(size=(10, 10), mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.up_nearest(x)
        b = self.up_bilinear(a)
        c = F.interpolate(x, size=(6, 6), mode="bilinear", align_corners=True)
        return b, c


class _GridSampleModel(nn.Module):
    def __init__(self, mode: str, padding_mode: str, align_corners: bool) -> None:
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return F.grid_sample(
            x,
            grid,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )


class _EmbeddingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, 16)
        self.proj = nn.Linear(16, 16, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.proj(self.emb(idx))


class _IndexSelectModel(nn.Module):
    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.index_select(x, 1, idx)


class _GatherModel(nn.Module):
    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(x, 1, idx)


class _DepthwiseAndGroupedConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dw = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, groups=16, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.grp = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, groups=4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.grp(F.silu(self.bn(self.dw(x))))


class _SliceFamilyModel(nn.Module):
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = x[:, 1:5, :]
        n = x.narrow(2, 4, 8)
        sp0, sp1 = torch.split(x, 4, dim=1)
        ch0, ch1 = torch.chunk(x, 2, dim=2)
        return s, n, sp0 + sp1, ch0 + ch1


class _CrossAttnModel(nn.Module):
    def __init__(self, dim: int = 32, hq: int = 4, hkv: int = 2) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dim // hq
        self.wq = nn.Linear(dim, hq * self.dh, bias=False)
        self.wk = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wv = nn.Linear(dim, hkv * self.dh, bias=False)
        self.wo = nn.Linear(hq * self.dh, dim, bias=False)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        sq = q_in.shape[1]
        skv = kv_in.shape[1]
        q4 = self.wq(q_in).view(1, sq, self.hq, self.dh).transpose(1, 2)
        k4 = self.wk(kv_in).view(1, skv, self.hkv, self.dh).transpose(1, 2)
        v4 = self.wv(kv_in).view(1, skv, self.hkv, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=(self.hq != self.hkv))
        return self.wo(out.transpose(1, 2).reshape(1, sq, self.hq * self.dh))


def test_export_pool2d_max_avg_adaptive() -> None:
    """MaxPool2d (with and without indices), AvgPool2d, and AdaptiveAvgPool2d lower to Pool2d."""
    torch.manual_seed(10)
    model = _Pool2dModel().eval()
    x = torch.randn(1, 8, 8, 8)
    graph, _ = export_pytorch_model(model, x, model_name="pool2d_all")

    pool_nodes = [n for n in graph.nodes if n.op_type == "Pool2d"]
    assert len(pool_nodes) == 4
    assert [n.attrs["pool_mode"] for n in pool_nodes] == ["max", "max", "avg", "avg"]
    assert pool_nodes[0].attrs["kernel_size"] == [2, 2]
    assert pool_nodes[0].attrs["stride"] == [2, 2]
    assert pool_nodes[2].attrs["padding"] == [1, 1]
    assert pool_nodes[3].attrs["h_out"] == 2 and pool_nodes[3].attrs["w_out"] == 2
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_resize_nearest_and_bilinear() -> None:
    """Upsample nearest and bilinear (align_corners False & True) lower to Resize with exact parity."""
    torch.manual_seed(11)
    model = _ResizeModel().eval()
    x = torch.randn(1, 8, 4, 4)
    graph, _ = export_pytorch_model(model, x, model_name="resize_all")

    resize_nodes = [n for n in graph.nodes if n.op_type == "Resize"]
    assert len(resize_nodes) == 3
    assert resize_nodes[0].attrs["mode"] == "nearest"
    assert resize_nodes[0].attrs["h_out"] == 8 and resize_nodes[0].attrs["w_out"] == 8
    assert resize_nodes[1].attrs["mode"] == "bilinear"
    assert resize_nodes[1].attrs["align_corners"] is False
    assert resize_nodes[1].attrs["h_out"] == 10 and resize_nodes[1].attrs["w_out"] == 10
    assert resize_nodes[2].attrs["mode"] == "bilinear"
    assert resize_nodes[2].attrs["align_corners"] is True
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


@pytest.mark.parametrize(
    ("mode", "padding_mode", "align_corners"),
    [
        ("bilinear", "zeros", False),
        ("bilinear", "border", True),
        ("nearest", "zeros", False),
    ],
)
def test_export_grid_sample(mode: str, padding_mode: str, align_corners: bool) -> None:
    """F.grid_sample lowers to GridSample with exact FP32 numerical parity across modes."""
    torch.manual_seed(12)
    model = _GridSampleModel(mode=mode, padding_mode=padding_mode, align_corners=align_corners).eval()
    x = torch.randn(1, 8, 5, 6)
    grid = torch.empty(1, 4, 3, 2).uniform_(-1.2, 1.2)
    graph, _ = export_pytorch_model(model, (x, grid), model_name=f"gs_{mode}_{padding_mode}")

    gs_nodes = [n for n in graph.nodes if n.op_type == "GridSample"]
    assert len(gs_nodes) == 1
    assert gs_nodes[0].attrs["mode"] == mode
    assert gs_nodes[0].attrs["padding_mode"] == padding_mode
    assert gs_nodes[0].attrs["align_corners"] is align_corners
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_embedding_and_gather_variants() -> None:
    """nn.Embedding lowers to Embedding; torch.index_select and torch.gather lower to Gather."""
    torch.manual_seed(13)
    emb_model = _EmbeddingModel().eval()
    tok_idx = torch.tensor([[1, 5, 11, 29]], dtype=torch.long)
    g_emb, params_emb = export_pytorch_model(emb_model, tok_idx, model_name="emb_net")
    emb_nodes = [n for n in g_emb.nodes if n.op_type == "Embedding"]
    assert len(emb_nodes) == 1
    assert "weight" in emb_nodes[0].params
    assert emb_nodes[0].params["weight"] in params_emb
    assert g_emb.metadata["fp32_fold_max_abs_diff"] < 1e-5

    x = torch.randn(1, 8, 16)
    sel_idx = torch.tensor([0, 3, 7], dtype=torch.long)
    g_sel, _ = export_pytorch_model(_IndexSelectModel().eval(), (x, sel_idx), model_name="idx_sel")
    sel_nodes = [n for n in g_sel.nodes if n.op_type == "Gather"]
    assert len(sel_nodes) == 1
    assert sel_nodes[0].attrs["dim"] == 1
    assert g_sel.metadata["fp32_fold_max_abs_diff"] < 1e-5

    gath_idx = torch.randint(0, 8, (1, 4, 16), dtype=torch.long)
    g_gath, _ = export_pytorch_model(_GatherModel().eval(), (x, gath_idx), model_name="gather_op")
    gath_nodes = [n for n in g_gath.nodes if n.op_type == "Gather"]
    assert len(gath_nodes) == 1
    assert gath_nodes[0].attrs["dim"] == 1
    assert g_gath.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_depthwise_and_grouped_conv2d() -> None:
    """groups==C_in==C_out emits DepthwiseConv2d; 1<groups<C_in preserves Conv2d with groups attr."""
    torch.manual_seed(14)
    model = _DepthwiseAndGroupedConvModel().eval()
    with torch.no_grad():
        model.bn.running_mean.normal_(0.0, 0.2)
        model.bn.running_var.uniform_(0.5, 2.0)
    x = torch.randn(1, 16, 8, 8)
    graph, _ = export_pytorch_model(model, x, model_name="dw_and_grouped_conv")

    dw_nodes = [n for n in graph.nodes if n.op_type == "DepthwiseConv2d"]
    grp_nodes = [n for n in graph.nodes if n.op_type == "Conv2d"]
    assert len(dw_nodes) == 1
    assert dw_nodes[0].attrs["groups"] == 16
    assert dw_nodes[0].attrs["kernel_size"] == [3, 3]
    assert dw_nodes[0].attrs["stride"] == [1, 1]
    assert dw_nodes[0].attrs["padding"] == [1, 1]
    assert dw_nodes[0].attrs["dilation"] == [1, 1]
    assert all(n.op_type != "BatchNorm2d" for n in graph.nodes)

    assert len(grp_nodes) == 1
    assert grp_nodes[0].attrs["groups"] == 4
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_slice_narrow_split_chunk() -> None:
    """slice.Tensor, narrow, split, and chunk all lower to Slice with exact dim/start/end."""
    torch.manual_seed(15)
    model = _SliceFamilyModel().eval()
    x = torch.randn(1, 8, 16)
    graph, _ = export_pytorch_model(model, x, model_name="slice_family")

    slice_nodes = [n for n in graph.nodes if n.op_type == "Slice"]
    assert len(slice_nodes) == 6
    specs = {(n.attrs["dim"], n.attrs["start"], n.attrs["end"]) for n in slice_nodes}
    assert (1, 1, 5) in specs
    assert (2, 4, 12) in specs
    assert (1, 0, 4) in specs and (1, 4, 8) in specs
    assert (2, 0, 8) in specs and (2, 8, 16) in specs
    assert graph.metadata["fp32_fold_max_abs_diff"] < 1e-5


def test_export_cross_attn_distinguishes_seq_q_ne_seq_kv() -> None:
    """SDPA with seq_q != seq_kv emits CrossAttn; seq_q == seq_kv emits ScaledDotProductAttn."""
    torch.manual_seed(16)
    model = _CrossAttnModel(dim=32, hq=4, hkv=2).eval()
    q_in = torch.randn(1, 6, 32)
    kv_in = torch.randn(1, 14, 32)
    g_cross, _ = export_pytorch_model(model, (q_in, kv_in), model_name="cross_attn_gqa")

    cross_nodes = [n for n in g_cross.nodes if n.op_type == "CrossAttn"]
    assert len(cross_nodes) == 1
    assert cross_nodes[0].attrs["seq_q"] == 6
    assert cross_nodes[0].attrs["seq_kv"] == 14
    assert cross_nodes[0].attrs["is_cross"] is True
    assert cross_nodes[0].attrs["num_q_heads"] == 4
    assert cross_nodes[0].attrs["num_kv_heads"] == 2
    assert g_cross.metadata["fp32_fold_max_abs_diff"] < 1e-5

    kv_same = torch.randn(1, 6, 32)
    g_self, _ = export_pytorch_model(model, (q_in, kv_same), model_name="self_attn_gqa")
    assert any(n.op_type == "ScaledDotProductAttn" for n in g_self.nodes)
    assert all(n.op_type != "CrossAttn" for n in g_self.nodes)
    assert g_self.metadata["fp32_fold_max_abs_diff"] < 1e-5


# =============================================================================
# 3. Multi-Stage ATGraphV2 Compiler (compile_graph_v2) Tests
# =============================================================================


def _build_two_stage_encoder_decoder_v2(
    overlapping_wo_bug: bool = False,
) -> Tuple[ATGraphV2, List[str], Dict[str, np.ndarray]]:
    """Build 2-stage vision-encoder -> decoder ATGraphV2 with shared KV StateSlot & lazy ParamStore."""
    rng = np.random.default_rng(101)
    raw_weights = {
        "enc.w1": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "enc.w2": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "dec.w1": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "dec.w2": (rng.standard_normal((16, 32)) * 0.15).astype(np.float32),
    }
    materialized_log: List[str] = []
    store = ParamStore()
    for name, arr in raw_weights.items():
        def _mk_loader(n: str, a: np.ndarray):
            def _load() -> np.ndarray:
                materialized_log.append(n)
                return a.copy()
            return _load

        store.register_lazy(name=name, shape=arr.shape, dtype="fp32", loader=_mk_loader(name, arr))

    enc_graph = ATGraph(
        model_name="vision_encoder",
        batch_size=1,
        inputs=["img_patches"],
        outputs=["vis_tokens"],
        tensors={
            "img_patches": TensorDesc("img_patches", [1, 16, 32]),
            "enc_h": TensorDesc("enc_h", [1, 16, 32]),
            "enc_act": TensorDesc("enc_act", [1, 16, 32]),
            "vis_tokens": TensorDesc("vis_tokens", [1, 16, 32]),
        },
        nodes=[
            OpNode("enc_fc1", "Linear", ["img_patches"], ["enc_h"], params={"weight": "enc.w1"}),
            OpNode("enc_silu", "SiLU", ["enc_h"], ["enc_act"]),
            OpNode("enc_fc2", "Linear", ["enc_act"], ["vis_tokens"], params={"weight": "enc.w2"}),
        ],
    )
    kv_bytes = 16 * 32 * 2
    enc_kv_cap = SlotCapability("kv_cache", "WO", slice_offset_bytes=0, slice_len_bytes=kv_bytes)
    enc_stage = StageRegion(
        region_id="vision_encoder",
        name="VisionEncoder",
        graph=enc_graph,
        inputs=[IOSpec("img_patches", [1, 16, 32], "fp32")],
        outputs=[IOSpec("vis_tokens", [1, 16, 32], "fp32", storage="L1_HANDOFF")],
        state_bindings=[enc_kv_cap],
        contract=StageContract(stage_id="vision_encoder", capabilities=[enc_kv_cap]),
        domain="DEVICE",
        execution_order=0,
    )

    dec_graph = ATGraph(
        model_name="action_decoder",
        batch_size=1,
        inputs=["vis_tokens"],
        outputs=["dec_out"],
        tensors={
            "vis_tokens": TensorDesc("vis_tokens", [1, 16, 32]),
            "dec_h": TensorDesc("dec_h", [1, 16, 32]),
            "dec_act": TensorDesc("dec_act", [1, 16, 32]),
            "dec_out": TensorDesc("dec_out", [1, 16, 16]),
        },
        nodes=[
            OpNode("dec_fc1", "Linear", ["vis_tokens"], ["dec_h"], params={"weight": "dec.w1"}),
            OpNode("dec_gelu", "GELU", ["dec_h"], ["dec_act"]),
            OpNode("dec_fc2", "Linear", ["dec_act"], ["dec_out"], params={"weight": "dec.w2"}),
        ],
    )
    dec_kv_cap = SlotCapability(
        "kv_cache",
        "WO" if overlapping_wo_bug else "RO",
        slice_offset_bytes=0,
        slice_len_bytes=kv_bytes,
    )
    dec_mem_cap = SlotCapability("temporal_ring", "PING_PONG")
    dec_stage = StageRegion(
        region_id="action_decoder",
        name="ActionDecoder",
        graph=dec_graph,
        inputs=[IOSpec("vis_tokens", [1, 16, 32], "fp32", storage="L1_HANDOFF")],
        outputs=[IOSpec("dec_out", [1, 16, 16], "fp32")],
        state_bindings=[dec_kv_cap, dec_mem_cap],
        contract=StageContract(stage_id="action_decoder", capabilities=[dec_kv_cap, dec_mem_cap]),
        domain="DEVICE",
        execution_order=1,
    )

    slots = {
        "kv_cache": StateSlot("kv_cache", [1, 16, 32], dtype="bf16", storage="L1_HANDOFF"),
        "temporal_ring": StateSlot(
            "temporal_ring",
            [1, 16, 32],
            dtype="bf16",
            storage="DRAM",
            ping_pong=True,
            persistent_across_frames=True,
        ),
    }
    graph_v2 = ATGraphV2(
        model_name="enc_dec_kv",
        inputs=[IOSpec("img_patches", [1, 16, 32], "fp32")],
        outputs=[IOSpec("dec_out", [1, 16, 16], "fp32")],
        state_slots=slots,
        regions=[enc_stage, dec_stage],
        param_store=store,
    )
    return graph_v2, materialized_log, raw_weights


def test_compile_graph_v2_two_stage_kv_slot_streaming_and_verify(tmp_path: Path) -> None:
    """2-stage encoder->decoder compiles with KV StateSlot, lazy streaming, at-verify-rs, and C++20 driver."""
    graph_v2, materialized_log, raw_weights = _build_two_stage_encoder_decoder_v2()
    res: MultiStageCompileResult = compile_graph_v2(
        graph_v2,
        target_id="blackhole_p150",
        out_dir=tmp_path / "enc_dec",
        weight_format="BFP8",
        fidelity=2,
        emit_binaries=True,
        run_loop_opt=True,
    )

    assert res.all_verified is True
    assert set(res.stage_artifacts.keys()) == {"vision_encoder", "action_decoder"}
    for sid, art in res.stage_artifacts.items():
        assert art["verified"] is True, f"Stage {sid} failed verification: {art['verdict'].summary()}"
        assert "at-verify-rs" in art["verifier_engine"]
        assert "stage_contracts" in art["schedule"].summary
        assert art["ttimg"] is not None and Path(art["ttimg"]).is_file()
        assert art["host_bin"] is not None and Path(art["host_bin"]).is_file()

    # Lazy ParamStore streamed ONLY per-stage parameters (each tensor loaded once, never cached in _arrays).
    assert graph_v2.param_store is not None
    assert len(graph_v2.param_store._arrays) == 0
    assert res.stage_artifacts["vision_encoder"]["streamed_param_names"] == ["enc.w1", "enc.w2"]
    assert res.stage_artifacts["action_decoder"]["streamed_param_names"] == ["dec.w1", "dec.w2"]
    assert materialized_log == ["enc.w1", "enc.w2", "dec.w1", "dec.w2"]

    # StateSlot static layout: L1_HANDOFF + Tier-3 DRAM (SYS-1419 >= 2 KiB per ping/pong bank, 64B aligned).
    kv_layout = res.state_slot_layout["kv_cache"]
    assert kv_layout["storage"] == "L1_HANDOFF"
    assert kv_layout["l1_addr"] is not None and kv_layout["l1_addr"] % 64 == 0

    ring_layout = res.state_slot_layout["temporal_ring"]
    assert ring_layout["storage"] == "DRAM"
    assert ring_layout["dram_channel"] == 0
    assert ring_layout["dram_offset"] % 64 == 0
    assert ring_layout["ping_pong"] is True
    assert ring_layout["ping_pong_stride_bytes"] >= 2048
    assert ring_layout["allocated_bytes"] == 2 * ring_layout["ping_pong_stride_bytes"]
    assert res.total_dram_bytes >= ring_layout["allocated_bytes"]
    assert res.total_predicted_us > 0.0

    # Manifest JSON + syntactically valid C++20 E2E runner.
    assert res.manifest_path.is_file()
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["all_verified"] is True
    assert [e["region_id"] for e in manifest["execution_order"]] == ["vision_encoder", "action_decoder"]

    assert res.e2e_runner_cpp is not None and res.e2e_runner_cpp.is_file()
    gxx = shutil.which("g++")
    if gxx is not None:
        chk = subprocess.run(
            [gxx, "-std=gnu++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(res.e2e_runner_cpp)],
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"Generated C++20 E2E runner failed syntax check:\n{chk.stderr}"

    # End-to-end NumPy reference validation matches manual stage math and updates KV slot.
    rng = np.random.default_rng(7)
    x_in = rng.standard_normal((1, 16, 32)).astype(np.float32)
    outs, slots = run_multistage_numpy_reference(graph_v2, {"img_patches": x_in})
    h1 = x_in @ raw_weights["enc.w1"].T
    h1 = h1 / (1.0 + np.exp(-h1))
    vis_ref = (h1 @ raw_weights["enc.w2"].T).astype(np.float32)
    d1 = vis_ref @ raw_weights["dec.w1"].T
    c_gelu = np.sqrt(2.0 / np.pi).astype(np.float32)
    d1 = 0.5 * d1 * (1.0 + np.tanh(c_gelu * (d1 + 0.044715 * (d1 ** 3))))
    dec_ref = (d1 @ raw_weights["dec.w2"].T).astype(np.float32)
    np.testing.assert_allclose(outs["dec_out"], dec_ref, atol=1e-5)
    np.testing.assert_allclose(slots["kv_cache"], vis_ref, atol=1e-5)


def test_compile_graph_v2_detects_cross_stage_write_alias(tmp_path: Path) -> None:
    """at-verify-rs rejects overlapping CAP_WO capabilities on the same StateSlot across stages."""
    bad_v2, _, _ = _build_two_stage_encoder_decoder_v2(overlapping_wo_bug=True)
    res = compile_graph_v2(
        bad_v2,
        target_id="blackhole_p150",
        out_dir=tmp_path / "bad_alias",
        emit_binaries=False,
    )
    assert res.all_verified is False
    rules = {v.rule for art in res.stage_artifacts.values() for v in art["verdict"].violations}
    assert "STAGE_CONTRACT_WRITE_ALIAS" in rules


def test_compile_graph_v2_three_stage_static_loop_licm_and_o1_verify(tmp_path: Path) -> None:
    """3-stage pipeline with 4-step StaticLoopOp hoists invariant projections via LICM and passes O(1) at-verify-rs."""
    rng = np.random.default_rng(202)
    store = ParamStore.from_dict({
        "bb.w": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "loop.wk": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "loop.wv": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "loop.wq": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "loop.wo": (rng.standard_normal((32, 32)) * 0.15).astype(np.float32),
        "head.w": (rng.standard_normal((16, 32)) * 0.15).astype(np.float32),
    })

    bb_graph = ATGraph(
        model_name="backbone",
        batch_size=1,
        inputs=["obs"],
        outputs=["prefix_hidden"],
        tensors={
            "obs": TensorDesc("obs", [1, 8, 32]),
            "bb_lin": TensorDesc("bb_lin", [1, 8, 32]),
            "prefix_hidden": TensorDesc("prefix_hidden", [1, 8, 32]),
        },
        nodes=[
            OpNode("bb_fc", "Linear", ["obs"], ["bb_lin"], params={"weight": "bb.w"}),
            OpNode("bb_silu", "SiLU", ["bb_lin"], ["prefix_hidden"]),
        ],
    )
    bb_stage = StageRegion(
        region_id="backbone",
        name="ObsBackbone",
        graph=bb_graph,
        inputs=[IOSpec("obs", [1, 8, 32], "fp32")],
        outputs=[IOSpec("prefix_hidden", [1, 8, 32], "fp32", storage="L1_HANDOFF")],
        domain="DEVICE",
        execution_order=0,
    )

    body_graph = ATGraph(
        model_name="denoise_step",
        batch_size=1,
        inputs=["prefix_hidden", "action_state", "t_emb"],
        outputs=["action_next"],
        tensors={
            "prefix_hidden": TensorDesc("prefix_hidden", [1, 8, 32]),
            "action_state": TensorDesc("action_state", [1, 8, 32]),
            "t_emb": TensorDesc("t_emb", [1, 8, 32]),
            "k_proj": TensorDesc("k_proj", [1, 8, 32]),
            "v_proj": TensorDesc("v_proj", [1, 8, 32]),
            "q_proj": TensorDesc("q_proj", [1, 8, 32]),
            "q_cond": TensorDesc("q_cond", [1, 8, 32]),
            "attn_out": TensorDesc("attn_out", [1, 8, 32]),
            "action_next": TensorDesc("action_next", [1, 8, 32]),
        },
        nodes=[
            OpNode("op_k_proj", "Linear", ["prefix_hidden"], ["k_proj"], params={"weight": "loop.wk"}),
            OpNode("op_v_proj", "Linear", ["prefix_hidden"], ["v_proj"], params={"weight": "loop.wv"}),
            OpNode("op_q_proj", "Linear", ["action_state"], ["q_proj"], params={"weight": "loop.wq"}),
            OpNode("op_cond", "Add", ["q_proj", "t_emb"], ["q_cond"]),
            OpNode(
                "op_attn",
                "ScaledDotProductAttn",
                ["q_cond", "k_proj", "v_proj"],
                ["attn_out"],
                attrs={
                    "num_q_heads": 2,
                    "num_kv_heads": 2,
                    "head_dim": 16,
                    "causal": False,
                    "scale": 1.0 / math.sqrt(16.0),
                },
            ),
            OpNode("op_out", "Linear", ["attn_out"], ["action_next"], params={"weight": "loop.wo"}),
        ],
    )
    act_pp = SlotCapability("action_state", "PING_PONG")
    body_stage = StageRegion(
        region_id="denoise_body",
        name="DenoiseBody",
        graph=body_graph,
        inputs=[
            IOSpec("prefix_hidden", [1, 8, 32], "fp32", storage="L1_HANDOFF"),
            IOSpec("action_state", [1, 8, 32], "fp32", storage="L1_HANDOFF"),
            IOSpec("t_emb", [1, 8, 32], "fp32", storage="L1_HANDOFF"),
        ],
        outputs=[IOSpec("action_next", [1, 8, 32], "fp32", storage="L1_HANDOFF")],
        state_bindings=[act_pp],
        contract=StageContract(stage_id="denoise_body", capabilities=[act_pp]),
        domain="DEVICE",
        execution_order=1,
    )
    raw_loop = StaticLoopOp(
        loop_id="denoise_4step",
        name="DenoiseLoop4",
        trip_count=4,
        body=body_stage,
        carried_slots=["action_state"],
        ping_pong_slots=["action_state"],
        unroll_hint="DOUBLE_BUFFER",
    )
    loop_folded = fold_loop_step_conditioning(
        loop=raw_loop,
        store=store,
        step_fn=lambda step_idx: np.full((1, 8, 32), 0.1 * float(step_idx + 1), dtype=np.float32),
        table_name="denoise_step_emb",
        input_tensor_name="t_emb",
    )

    head_graph = ATGraph(
        model_name="action_head",
        batch_size=1,
        inputs=["action_next"],
        outputs=["final_action"],
        tensors={
            "action_next": TensorDesc("action_next", [1, 8, 32]),
            "final_action": TensorDesc("final_action", [1, 8, 16]),
        },
        nodes=[
            OpNode("head_fc", "Linear", ["action_next"], ["final_action"], params={"weight": "head.w"}),
        ],
    )
    head_stage = StageRegion(
        region_id="action_head",
        name="ActionHead",
        graph=head_graph,
        inputs=[IOSpec("action_next", [1, 8, 32], "fp32", storage="L1_HANDOFF")],
        outputs=[IOSpec("final_action", [1, 8, 16], "fp32")],
        domain="DEVICE",
        execution_order=2,
    )

    graph_v2 = ATGraphV2(
        model_name="vla_3stage_loop",
        inputs=[IOSpec("obs", [1, 8, 32], "fp32")],
        outputs=[IOSpec("final_action", [1, 8, 16], "fp32")],
        state_slots={
            "action_state": StateSlot(
                "action_state", [1, 8, 32], dtype="fp32", storage="L1_HANDOFF", ping_pong=True
            )
        },
        regions=[bb_stage, loop_folded, head_stage],
        param_store=store,
    )

    res = compile_graph_v2(
        graph_v2,
        target_id="blackhole_p150",
        out_dir=tmp_path / "loop_pipeline",
        weight_format="BFP8",
        fidelity=2,
        emit_binaries=False,
        run_loop_opt=True,
    )

    assert res.all_verified is True
    assert "denoise_4step_pre_loop" in res.stage_artifacts
    assert set(res.stage_artifacts.keys()) == {
        "backbone",
        "denoise_4step_pre_loop",
        "denoise_body",
        "action_head",
    }
    assert len(res.loop_manifests) == 1
    lm = res.loop_manifests[0]
    assert lm["loop_id"] == "denoise_4step"
    assert lm["trip_count"] == 4
    assert lm["licm_hoisted_ops"] == ["op_k_proj", "op_v_proj"]
    assert lm["pre_loop_region_id"] == "denoise_4step_pre_loop"
    assert lm["verified"] is True
    assert len(lm["verifier_loop_specs"]) == 2

    body_art = res.stage_artifacts["denoise_body"]
    assert "at-verify-rs" in body_art["verifier_engine"]
    assert len(body_art["schedule"].summary["static_loops"]) == 2

    # Total predicted latency includes 4x loop body + backbone + pre_loop + head.
    expected_total_us = round(
        res.stage_artifacts["backbone"]["predicted_latency_us"]
        + res.stage_artifacts["denoise_4step_pre_loop"]["predicted_latency_us"]
        + 4 * res.stage_artifacts["denoise_body"]["predicted_latency_us"]
        + res.stage_artifacts["action_head"]["predicted_latency_us"],
        4,
    )
    assert res.total_predicted_us == pytest.approx(expected_total_us, abs=1e-3)

    # Bit-exact FP32 equivalence between unoptimized graph_v2 and LICM-optimized graph_v2.
    obs_np = rng.standard_normal((1, 8, 32)).astype(np.float32)
    init_act = rng.standard_normal((1, 8, 32)).astype(np.float32)
    ref_out, ref_slots = run_multistage_numpy_reference(
        graph_v2, {"obs": obs_np}, initial_slots={"action_state": init_act}
    )
    assert res.optimized_graph_v2 is not None
    opt_out, opt_slots = run_multistage_numpy_reference(
        res.optimized_graph_v2, {"obs": obs_np}, initial_slots={"action_state": init_act}
    )
    np.testing.assert_array_equal(opt_out["final_action"], ref_out["final_action"])
    np.testing.assert_array_equal(opt_slots["action_state"], ref_slots["action_state"])


def test_compile_graph_v2_partitioned_host_pre_device_host_post(tmp_path: Path) -> None:
    """Full HOST_PRE -> DEVICE -> HOST_POST partitioned pipeline compiles and runs end-to-end."""
    rng = np.random.default_rng(303)
    tensors = {
        "raw_frame": {"shape": [1, 8, 32], "dtype": "FP32"},
        "norm_frame": {"shape": [1, 8, 32], "dtype": "FP32"},
        "h1": {"shape": [1, 8, 32], "dtype": "FP32"},
        "h2": {"shape": [1, 8, 32], "dtype": "FP32"},
        "logits": {"shape": [1, 8, 16], "dtype": "FP32"},
        "det_out": {"shape": [1, 8], "dtype": "INT64"},
    }
    nodes = [
        {"op_id": "pre_norm", "op_type": "Normalize", "inputs": ["raw_frame"], "outputs": ["norm_frame"]},
        {
            "op_id": "dev_fc1",
            "op_type": "Linear",
            "inputs": ["norm_frame"],
            "outputs": ["h1"],
            "params": {"weight": "w1"},
        },
        {"op_id": "dev_silu", "op_type": "SiLU", "inputs": ["h1"], "outputs": ["h2"]},
        {
            "op_id": "dev_fc2",
            "op_type": "Linear",
            "inputs": ["h2"],
            "outputs": ["logits"],
            "params": {"weight": "w2"},
        },
        {"op_id": "post_argmax", "op_type": "ArgMax", "inputs": ["logits"], "outputs": ["det_out"]},
    ]

    part = partition_host_device(
        nodes=nodes,
        tensors=tensors,
        inputs=["raw_frame"],
        outputs=["det_out"],
        model_name="host_dev_host_pipe",
    )
    assert part.gap_report.host_pre_ops == 1
    assert part.gap_report.device_ops == 3
    assert part.gap_report.host_post_ops == 1
    assert part.gap_report.unsupported_mid_ops == 0

    w1 = (rng.standard_normal((32, 32)) * 0.2).astype(np.float32)
    w2 = (rng.standard_normal((16, 32)) * 0.2).astype(np.float32)
    part.graph_v2.param_store = ParamStore.from_dict({"w1": w1, "w2": w2})

    res = compile_graph_v2(
        part.graph_v2,
        target_id="blackhole_p150",
        out_dir=tmp_path / "partitioned_v2",
        weight_format="BFP8",
        fidelity=2,
        emit_binaries=False,
        run_loop_opt=True,
    )

    assert res.all_verified is True
    assert list(res.stage_artifacts.keys()) == ["device_0"]
    assert "at-verify-rs" in res.stage_artifacts["device_0"]["verifier_engine"]
    assert [h["domain"] for h in res.host_hooks] == ["HOST_PRE", "HOST_POST"]

    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert [e["domain"] for e in manifest["execution_order"]] == ["HOST_PRE", "DEVICE", "HOST_POST"]
    assert manifest["total_predicted_us"] > 0.0

    # End-to-end NumPy reference with host pre/post hooks.
    raw = rng.standard_normal((1, 8, 32)).astype(np.float32)
    outs, _ = run_multistage_numpy_reference(
        part.graph_v2,
        {"raw_frame": raw},
        host_hooks={
            "host_pre": lambda d: {"norm_frame": (d["raw_frame"] * 0.5).astype(np.float32)},
            "host_post": lambda d: {"det_out": np.argmax(d["logits"], axis=-1).astype(np.int64)},
        },
    )
    h1_ref = (raw * 0.5) @ w1.T
    h2_ref = h1_ref / (1.0 + np.exp(-h1_ref))
    logits_ref = (h2_ref @ w2.T).astype(np.float32)
    expected_det = np.argmax(logits_ref, axis=-1).astype(np.int64)
    np.testing.assert_array_equal(outs["det_out"], expected_det)
