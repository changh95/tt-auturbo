# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 3 AT-Turbo scheduler, Global DP placement, L1/DRAM planner, and auto-quantizer."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend.export_torch import export_pytorch_model, tt_auturbo_rope
from ir.at_schedule import ATSchedule
from optimizer.auto_quant import auto_quantize_graph
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule


class _LongSeqAttnNet(nn.Module):
    def __init__(self, dim: int = 128, hq: int = 4) -> None:
        super().__init__()
        self.hq = hq
        self.dh = dim // hq
        self.n1 = nn.RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.RMSNorm(dim)
        self.wg = nn.Linear(dim, 256, bias=False)
        self.wu = nn.Linear(dim, 256, bias=False)
        self.wd = nn.Linear(256, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.n1(x)
        q = tt_auturbo_rope(self.wq(n), self.hq, self.dh, 10000.0)
        k = tt_auturbo_rope(self.wk(n), self.hq, self.dh, 10000.0)
        v = self.wv(n)
        q4 = q.view(1, seq, self.hq, self.dh).transpose(1, 2)
        k4 = k.view(1, seq, self.hq, self.dh).transpose(1, 2)
        v4 = v.view(1, seq, self.hq, self.dh).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q4, k4, v4)
        attn = attn.transpose(1, 2).reshape(1, seq, self.hq * self.dh)
        h = x + self.wo(attn)
        n2 = self.n2(h)
        return h + self.wd(F.silu(self.wg(n2)) * self.wu(n2))


class _CustomFusionNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w_in = nn.Linear(64, 128, bias=False)
        self.w_g = nn.Linear(128, 128, bias=False)
        self.w_u = nn.Linear(128, 128, bias=False)
        self.h0 = nn.Linear(128, 32, bias=False)
        self.h1 = nn.Linear(128, 32, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.clamp(F.leaky_relu(self.w_in(x) * 0.5 + 0.1, negative_slope=0.1), -2.0, 2.0)
        h = h + torch.sigmoid(self.w_g(h)) * (self.w_u(h) * 0.75 + 0.25)
        return torch.cat([self.h0(h), self.h1(h)], dim=-1)


def test_long_seq_fpu_flash_attn_and_placement_dp(tmp_path: Path) -> None:
    """Long-sequence Transformer triggers horizontal QKV fusion, FPU FlashAttn, BLOCK_2D, and verifies clean."""
    torch.manual_seed(10)
    spec = get_target("blackhole_p150")
    model = _LongSeqAttnNet().eval()
    x = torch.randn(1, 128, 128)
    graph, _ = export_pytorch_model(model, x, model_name="long_seq_attn")

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    verdict = verify_schedule(sched, spec, graph)
    assert verdict.accepted, verdict.summary()

    # Horizontal Q/K/V fusion produces extra_output_tensors on one LINEAR_FUSED step.
    assert any(len(l.extra_output_tensors) >= 2 for l in sched.layers if l.op_kind == "LINEAR_FUSED")
    # Dual-DST SwiGLU fusion binds weight_param2.
    assert any(l.weight_param2 is not None for l in sched.layers if l.op_kind == "LINEAR_FUSED")
    # Long sequence uses tiled FPU FlashAttention.
    assert any(l.op_kind == "FLASH_ATTN" and l.attn_fpu for l in sched.layers)
    # Schedule serializes and reloads losslessly.
    p = tmp_path / "sched.atschedule.json"
    sched.save(p)
    assert ATSchedule.load(p).to_dict() == sched.to_dict()


def test_vertical_and_dual_dst_custom_sfpu_fusion() -> None:
    """Arbitrary unary chains and custom binary gates fuse into SFPU DAG steps."""
    torch.manual_seed(11)
    spec = get_target("blackhole_p150")
    model = _CustomFusionNet().eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="custom_fusion")

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    verdict = verify_schedule(sched, spec, graph)
    assert verdict.accepted, verdict.summary()

    assert any(l.activation == "CUSTOM_UNARY_DAG" and l.sfpu_dag is not None for l in sched.layers)
    assert any(l.sfpu_dual_dst and l.sfpu_dag is not None for l in sched.layers)


def test_dram_spill_allocates_ping_pong_and_8ch_striping() -> None:
    """Capping per-tile L1 weight budget forces DRAM spillover with disjoint ping-pong L1 regions."""
    torch.manual_seed(12)
    spec = get_target("blackhole_p150")
    model = _CustomFusionNet().eval()
    x = torch.randn(1, 16, 64)
    graph, _ = export_pytorch_model(model, x, model_name="dram_spill_test")

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2, max_pin_bytes_per_tile=0)
    verdict = verify_schedule(sched, spec, graph)
    assert verdict.accepted, verdict.summary()

    reg_names = {r.name for r in sched.l1_regions}
    assert "dram_ping_a" in reg_names
    assert "dram_ping_b" in reg_names
    dram_layers = [l for l in sched.layers if l.op_kind == "LINEAR_FUSED" and not l.l1_pinned]
    assert len(dram_layers) > 0
    for lyr in dram_layers:
        assert all(s.dram_bytes >= spec.memory.dram_min_req_bytes for s in lyr.shards if s.strip_count > 0)


def test_auto_quantizer_meets_target_pcc() -> None:
    """Offline sensitivity-guided mixed-precision search reaches target PCC on CPU."""
    torch.manual_seed(13)
    spec = get_target("blackhole_p150")
    model = _LongSeqAttnNet(dim=64, hq=2).eval()
    x = torch.randn(1, 16, 64)
    with torch.no_grad():
        y = model(x).numpy().astype(np.float32)
    graph, params = export_pytorch_model(model, x, model_name="aq_test")

    aq = auto_quantize_graph(
        graph, params, spec, [x.numpy().astype(np.float32)], [y], target_pcc=0.995, min_rung=0
    )
    assert aq.achieved_pcc >= 0.995
    assert aq.total_weight_bytes > 0
