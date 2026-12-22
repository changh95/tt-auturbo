# SPDX-License-Identifier: Apache-2.0
"""Milestone M2 (v0.3) unit and integration tests for Distributed Layout IR,
Zero-Tile-0 Collective & 2D-SUMMA planning, Spatial Halo Vertical L1 Strip Fusion,
and live compiler wiring (`native_bf16_out` and `row_local_allgather`).
"""

from __future__ import annotations

from pathlib import Path
from typing import List
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.models import build_bevformer, build_meteor2, build_yolox
from frontend.export_torch import export_pytorch_model
from ir.at_schedule import ATSchedule
from ir.layout import (
    CollectiveKind,
    DistLayout,
    HALO_1HOP_BASE_CYCLES,
    LayoutKind,
    VALID_COLLECTIVE_KINDS,
    VALID_LAYOUT_KINDS,
    layout_transfer_cycles,
    tile0_gather_mcast_cycles,
)
from optimizer.collective_planner import (
    plan_collective,
    plan_summa_2d,
    verify_topo_rank_acyclic,
)
from optimizer.scheduler import schedule_graph
from optimizer.spatial_fusion import (
    SpatialConvSpec,
    plan_spatial_strip_fusion,
    propagate_halo_rows,
)
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule, verify_schedule_python


# =============================================================================
# 1. First-Class Distributed Layout IR (`ir/layout.py`)
# =============================================================================


def test_layout_kinds_dtypes_slice_bytes_and_roundtrip() -> None:
    """All 9 LayoutKinds and 9 CollectiveKinds validate, compute exact slice bytes, and roundtrip JSON."""
    assert len(VALID_LAYOUT_KINDS) == 9
    assert len(VALID_COLLECTIVE_KINDS) == 9
    expected_layouts = {
        "REPLICATED", "SHARD_H", "SHARD_W", "SHARD_2D", "SHARD_HEAD",
        "REPLICATED_ROW", "REPLICATED_COL", "DRAM_TILED", "PERSISTENT_L1_KV",
    }
    expected_collectives = {
        "NONE", "ROW_ALLGATHER", "COL_RING_ALLGATHER", "RING_ALLGATHER_DUAL_NOC",
        "REDUCE_SCATTER_DUAL_NOC", "HALO_EXCHANGE_1HOP", "SUBGRID_SYNC",
        "SUMMA_2D", "TILE0_GATHER_MCAST",
    }
    assert VALID_LAYOUT_KINDS == expected_layouts
    assert VALID_COLLECTIVE_KINDS == expected_collectives

    for kind in LayoutKind:
        lay = DistLayout(kind=kind, grid_rows=10, grid_cols=12, dtype="bf16", shard_axis_0=10, shard_axis_1=12)
        d = lay.to_dict()
        assert d["kind"] == kind.value
        assert DistLayout.from_dict(d) == lay

    assert DistLayout(LayoutKind.REPLICATED, dtype="fp32").bytes_per_elem() == 4.0
    assert DistLayout(LayoutKind.REPLICATED, dtype="bf16").bytes_per_elem() == 2.0
    assert DistLayout(LayoutKind.REPLICATED, dtype="bfp8").bytes_per_elem() == 1.0625
    assert DistLayout(LayoutKind.REPLICATED, dtype="bfp4").bytes_per_elem() == 0.5625

    # Exact slice byte checks on 120,000 BF16 elements (240,000 B total).
    n_elems = 120_000
    assert DistLayout(LayoutKind.REPLICATED, dtype="bf16").tile_slice_bytes(n_elems) == 240_000
    assert DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, dtype="bf16").tile_slice_bytes(n_elems) == 24_000
    assert DistLayout(LayoutKind.SHARD_W, shard_axis_1=12, dtype="bf16").tile_slice_bytes(n_elems) == 20_000
    assert DistLayout(LayoutKind.SHARD_2D, shard_axis_0=10, shard_axis_1=12, dtype="bf16").tile_slice_bytes(n_elems) == 2_000
    assert DistLayout(LayoutKind.REPLICATED_ROW, shard_axis_0=10, shard_axis_1=12, dtype="bf16").tile_slice_bytes(n_elems) == 24_000
    assert DistLayout(LayoutKind.REPLICATED_COL, shard_axis_0=10, shard_axis_1=12, dtype="bf16").tile_slice_bytes(n_elems) == 20_000

    with pytest.raises(ValueError):
        DistLayout(kind="INVALID_KIND")
    with pytest.raises(ValueError):
        DistLayout(kind="REPLICATED", dtype="int3")


def test_layout_compatibility_and_zero_tile0_speedup() -> None:
    """Layout transitions choose exact Zero-Tile-0 collectives and decisively beat Tile-0 gather+mcast."""
    spec = get_target("blackhole_p150")
    tensor_bytes = 256 * 1024  # 256 KiB BF16 activation

    # Identical compatible layout -> NONE, 0 cycles.
    s2d = DistLayout(LayoutKind.SHARD_2D, shard_axis_0=10, shard_axis_1=12, dtype="bf16")
    assert s2d.compatible_zero_comm(s2d)
    assert layout_transfer_cycles(s2d, s2d, tensor_bytes, spec) == (CollectiveKind.NONE.value, 0.0)

    # REPLICATED_ROW feeds SHARD_2D / SHARD_H with zero communication.
    rep_row = DistLayout(LayoutKind.REPLICATED_ROW, shard_axis_0=10, shard_axis_1=12, dtype="bf16")
    assert rep_row.compatible_zero_comm(s2d)
    assert layout_transfer_cycles(rep_row, s2d, tensor_bytes, spec) == (CollectiveKind.NONE.value, 0.0)

    # SHARD_2D(10, 12) -> REPLICATED_ROW(10, 12) => 10x parallel ROW_ALLGATHER.
    k_row, c_row = layout_transfer_cycles(s2d, rep_row, tensor_bytes, spec)
    c_t0 = tile0_gather_mcast_cycles(tensor_bytes, 120, spec)
    assert k_row == CollectiveKind.ROW_ALLGATHER.value
    assert c_row < c_t0 / 4.0, f"Expected >4x speedup from ROW_ALLGATHER ({c_row:.1f} vs Tile-0 {c_t0:.1f})"

    # SHARD_W / SHARD_H -> REPLICATED => RING_ALLGATHER_DUAL_NOC beating Tile-0.
    sw = DistLayout(LayoutKind.SHARD_W, shard_axis_1=120, dtype="bf16")
    sh = DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, dtype="bf16")
    rep = DistLayout(LayoutKind.REPLICATED, dtype="bf16")
    k_ring_w, c_ring_w = layout_transfer_cycles(sw, rep, tensor_bytes, spec)
    k_ring_h, c_ring_h = layout_transfer_cycles(sh, rep, tensor_bytes, spec)
    assert k_ring_w == CollectiveKind.RING_ALLGATHER_DUAL_NOC.value
    assert k_ring_h == CollectiveKind.RING_ALLGATHER_DUAL_NOC.value
    assert c_ring_w < c_t0 / 2.5, f"Dual-NoC ring ({c_ring_w:.1f}) must beat Tile-0 ({c_t0:.1f})"
    assert c_ring_h < c_t0 / 2.5

    # SHARD_2D partial-K -> SHARD_W => REDUCE_SCATTER_DUAL_NOC.
    k_rs, c_rs = layout_transfer_cycles(s2d, DistLayout(LayoutKind.SHARD_W, shard_axis_1=12, dtype="bf16"), tensor_bytes, spec)
    assert k_rs == CollectiveKind.REDUCE_SCATTER_DUAL_NOC.value
    assert c_rs > 0.0 and c_rs < c_t0

    # SHARD_H(halo=0) -> SHARD_H(halo=1) => HALO_EXCHANGE_1HOP (~770 cycles base).
    sh_h0 = DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, halo_top=0, halo_bottom=0)
    sh_h1 = DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, halo_top=1, halo_bottom=1)
    assert not sh_h0.compatible_zero_comm(sh_h1)
    assert sh_h1.compatible_zero_comm(sh_h0)
    k_halo, c_halo = layout_transfer_cycles(sh_h0, sh_h1, tensor_bytes, spec)
    assert k_halo == CollectiveKind.HALO_EXCHANGE_1HOP.value
    assert c_halo >= HALO_1HOP_BASE_CYCLES


# =============================================================================
# 2. Collective & 2D-SUMMA Planner (`optimizer/collective_planner.py`)
# =============================================================================


def _assert_blackhole_collective_invariants(plan, spec) -> None:
    """Assert strict Blackhole Dual-NoC, Design (A), barrier monotonicity, and DAG acyclicity."""
    for tx in plan.noc_transfers:
        assert tx.size_bytes > 0
        assert tx.bounded_wait is True
        if tx.direction == "READ":
            assert tx.noc_id == spec.noc.read_noc == 0
            assert tx.guard_kind == "GLOBAL_LANDED"
        elif tx.direction == "WRITE":
            assert tx.noc_id == spec.noc.write_noc == 1
            assert tx.guard_kind == "WR_ACK"
        elif tx.direction == "MCAST":
            assert tx.noc_id == spec.noc.write_noc == 1
            assert tx.linked_mcast is False
            assert tx.acked_mcast is True

    prev_seq = 0
    seen_ids = set()
    for b in plan.barriers:
        assert b.seq_id > prev_seq
        prev_seq = b.seq_id
        assert b.barrier_id not in seen_ids
        seen_ids.add(b.barrier_id)
        assert b.bounded_wait is True
        assert len(b.tile_mask) > 0
        assert set(b.tile_mask) == set(b.participating_tiles)
        for dep in b.depends_on_barriers:
            assert dep in seen_ids

    assert verify_topo_rank_acyclic(plan.topo_rank_edges)


def test_collective_planner_all_zero_tile0_primitives_and_dag_certificate() -> None:
    """ROW_ALLGATHER, Dual-NoC Ring, Reduce-Scatter, Col-Ring, and 1-Hop Halo satisfy all BH safety rules."""
    spec = get_target("blackhole_p150")
    s2d = DistLayout(LayoutKind.SHARD_2D, shard_axis_0=10, shard_axis_1=12)
    rep_row = DistLayout(LayoutKind.REPLICATED_ROW, shard_axis_0=10, shard_axis_1=12)
    rep_col = DistLayout(LayoutKind.REPLICATED_COL, shard_axis_0=10, shard_axis_1=12)
    sw = DistLayout(LayoutKind.SHARD_W, shard_axis_1=12)
    rep = DistLayout(LayoutKind.REPLICATED)
    sh0 = DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, halo_top=0, halo_bottom=0)
    sh1 = DistLayout(LayoutKind.SHARD_H, shard_axis_0=10, halo_top=1, halo_bottom=1)

    # 1D intra-row all-gather: 10 disjoint row groups x 12 tiles each.
    p_row = plan_collective(s2d, rep_row, 131072, active_tiles=120, step_idx=2, spec=spec, seq_base=10)
    assert p_row.kind == CollectiveKind.ROW_ALLGATHER.value
    assert len(p_row.barriers) == 20  # 10 rows x (gather + bcast)
    assert all(len(b.tile_mask) == 12 for b in p_row.barriers)
    # Disjoint row masks cover all 120 tiles without overlapping full-grid mcasts.
    row_masks_gather = [set(b.tile_mask) for b in p_row.barriers if b.barrier_id.endswith("_gather")]
    assert len(row_masks_gather) == 10
    assert set().union(*row_masks_gather) == set(range(120))
    _assert_blackhole_collective_invariants(p_row, spec)

    # Dual-NoC Ring All-Gather: uses both NoC 0 READ and NoC 1 WRITE, zero MCASTs.
    p_ring = plan_collective(sw, rep, 262144, active_tiles=120, step_idx=3, spec=spec)
    assert p_ring.kind == CollectiveKind.RING_ALLGATHER_DUAL_NOC.value
    assert any(tx.direction == "READ" and tx.noc_id == 0 for tx in p_ring.noc_transfers)
    assert any(tx.direction == "WRITE" and tx.noc_id == 1 for tx in p_ring.noc_transfers)
    assert not any(tx.direction == "MCAST" for tx in p_ring.noc_transfers)
    _assert_blackhole_collective_invariants(p_ring, spec)

    # Dual-NoC Reduce-Scatter: 12 parallel column groups of 10 tiles each.
    p_rs = plan_collective(s2d, sw, 262144, active_tiles=120, step_idx=4, spec=spec)
    assert p_rs.kind == CollectiveKind.REDUCE_SCATTER_DUAL_NOC.value
    assert len(p_rs.barriers) == 12
    assert all(len(b.tile_mask) == 10 for b in p_rs.barriers)
    _assert_blackhole_collective_invariants(p_rs, spec)

    # Column Ring All-Gather.
    p_col = plan_collective(s2d, rep_col, 131072, active_tiles=120, step_idx=5, spec=spec)
    assert p_col.kind == CollectiveKind.COL_RING_ALLGATHER.value
    assert len(p_col.barriers) == 12
    _assert_blackhole_collective_invariants(p_col, spec)

    # 1-Hop Spatial Halo Exchange: zero global barriers, Dual-NoC top/bottom exchange.
    p_halo = plan_collective(sh0, sh1, 131072, active_tiles=120, step_idx=6, spec=spec)
    assert p_halo.kind == CollectiveKind.HALO_EXCHANGE_1HOP.value
    assert len(p_halo.barriers) == 0
    assert len(p_halo.noc_transfers) == 2
    _assert_blackhole_collective_invariants(p_halo, spec)

    # Verify topological-rank certificate rejects a planted deadlock cycle.
    assert not verify_topo_rank_acyclic([(0, 1, 0), (1, 2, 1), (2, 0, 0)])


def test_summa_2d_transposed_12x10_wins_on_mb_11_and_12() -> None:
    """2D-SUMMA selects transposed 12x10 on mb in {11, 12} (up to 2x faster) and 10x12 on mb=10."""
    spec = get_target("blackhole_p150")
    l1_budget = spec.l1_layout_defaults["scratch_bytes"] + spec.l1_layout_defaults["handoff_bytes"]

    # mb = 12 (m = 384), n = 1280 (nb = 40): 12x10 has m_blocks=1 vs 10x12 m_blocks=2 -> ~2x win.
    p12 = plan_summa_2d(m=384, k=2048, n=1280, weight_fmt="BFP8", fidelity=2, spec=spec, active_tiles=120)
    assert p12.p_rows == 12 and p12.p_cols == 10
    assert p12.transposed is True
    assert p12.m_blocks == 1
    assert p12.a_mcast_noc == 0 and p12.w_mcast_noc == 1
    assert p12.l1_double_buf_bytes <= l1_budget

    # mb = 11 (m = 352), n = 2048: 12x10 eliminates the 2nd M wave.
    p11 = plan_summa_2d(m=352, k=2048, n=2048, weight_fmt="BFP8", fidelity=2, spec=spec, active_tiles=120)
    assert p11.p_rows == 12 and p11.p_cols == 10
    assert p11.transposed is True
    assert p11.m_blocks == 1
    assert p11.l1_double_buf_bytes <= l1_budget

    # mb = 10 (m = 320), n = 2304 (nb = 72, exact multiple of 12): normal 10x12 wins cleanly.
    p10 = plan_summa_2d(m=320, k=2048, n=2304, weight_fmt="BFP8", fidelity=2, spec=spec, active_tiles=120)
    assert p10.p_rows == 10 and p10.p_cols == 12
    assert p10.transposed is False
    assert p10.m_blocks == 1 and p10.n_blocks == 6
    assert p10.l1_double_buf_bytes <= l1_budget

    # Active subgrid (< 120 tiles) stays strictly within active_tiles and L1 budget.
    p_sub = plan_summa_2d(m=256, k=1024, n=1024, weight_fmt="BFP4", fidelity=1, spec=spec, active_tiles=64)
    assert p_sub.p_rows * p_sub.p_cols <= 64
    assert p_sub.a_mcast_noc == 0 and p_sub.w_mcast_noc == 1
    assert p_sub.l1_double_buf_bytes <= l1_budget


# =============================================================================
# 3. Spatial Halo Exchange & Vertical L1 Strip Fusion (`optimizer/spatial_fusion.py`)
# =============================================================================


def _yolox_s_640_stem_stage2_3() -> List[SpatialConvSpec]:
    """Full-resolution YOLOX-S 640x640 Stem + Stage 2 (Dark2) + Stage 3 (Dark3) conv chain."""
    return [
        # Stem: 640x640x3 -> 320x320x32
        SpatialConvSpec("stem_conv", 640, 640, 3, 32, kh=3, kw=3, sh=2, sw=2, ph=1, pw=1, act="SILU"),
        # Stage 2 (Dark2): 320x320x32 -> 160x160x64 + CSP bottleneck
        SpatialConvSpec("dark2_down", 320, 320, 32, 64, kh=3, kw=3, sh=2, sw=2, ph=1, pw=1, act="SILU"),
        SpatialConvSpec("dark2_bt1", 160, 160, 64, 32, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0, act="SILU"),
        SpatialConvSpec("dark2_bt2", 160, 160, 32, 32, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, has_residual=True, act="SILU"),
        SpatialConvSpec("dark2_cv3", 160, 160, 64, 64, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0, act="SILU"),
        # Stage 3 (Dark3): 160x160x64 -> 80x80x128 + CSP bottleneck
        SpatialConvSpec("dark3_down", 160, 160, 64, 128, kh=3, kw=3, sh=2, sw=2, ph=1, pw=1, act="SILU"),
        SpatialConvSpec("dark3_bt1", 80, 80, 128, 64, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0, act="SILU"),
        SpatialConvSpec("dark3_bt2", 80, 80, 64, 64, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, has_residual=True, act="SILU"),
        SpatialConvSpec("dark3_cv3", 80, 80, 128, 128, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0, act="SILU"),
    ]


def test_spatial_strip_fusion_yolox_s_640_zero_dram_spill() -> None:
    """Full YOLOX-S 640x640 Stem + Stage 2-3 backbone fits 100% in <= 320 KiB/tile L1 with 0 B DRAM spill."""
    convs = _yolox_s_640_stem_stage2_3()
    chains = plan_spatial_strip_fusion(convs, grid_rows=10, dtype="bf16", l1_scratch_budget=327680)

    assert len(chains) == 1, f"Expected single fused vertical L1 strip chain, got {len(chains)}"
    ch = chains[0]
    assert len(ch.ops) == len(convs)
    assert ch.grid_rows == 10
    assert ch.input_rows_per_tile == 64
    assert ch.output_rows_per_tile == 8
    assert ch.fits_in_l1 is True
    assert ch.peak_l1_activation_bytes_per_tile <= 327680
    # 0 B DRAM activation spill across all 8 internal boundaries!
    dram_spill_bytes = 0 if all(c.fits_in_l1 for c in chains) and len(chains) == 1 else -1
    assert dram_spill_bytes == 0
    assert ch.dram_spill_bytes_saved == 39_321_600  # 37.5 MiB DRAM activation traffic eliminated
    # Strictly 1-hop neighbor halo invariant (ht=19, hb=12 <= 64 input rows/tile).
    assert ch.halo_top_rows == 19
    assert ch.halo_bottom_rows == 12
    assert ch.halo_top_rows <= ch.input_rows_per_tile
    assert ch.halo_bottom_rows <= ch.input_rows_per_tile
    assert ch.halo_noc_bytes_per_tile == (19 + 12) * 640 * 3 * 2
    assert ch.estimated_halo_cycles > HALO_1HOP_BASE_CYCLES


def test_spatial_halo_propagation_and_tight_l1_splitting() -> None:
    """Backward halo propagation matches exact receptive fields, and tight L1 budgets split chains safely."""
    c3_a = SpatialConvSpec("c0", 80, 80, 64, 64, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1)
    c3_b = SpatialConvSpec("c1", 80, 80, 64, 64, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1)
    c3_c = SpatialConvSpec("c2", 80, 80, 64, 64, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1)
    assert propagate_halo_rows([c3_a], grid_rows=10) == (1, 1)
    assert propagate_halo_rows([c3_a, c3_b], grid_rows=10) == (2, 2)
    assert propagate_halo_rows([c3_a, c3_b, c3_c], grid_rows=10) == (3, 3)

    # Stride-2 followed by stride-1 3x3: ht = 1*2+1 = 3, hb = 1*2+0 = 2.
    s2 = SpatialConvSpec("s2", 160, 160, 32, 64, kh=3, kw=3, sh=2, sw=2, ph=1, pw=1)
    assert propagate_halo_rows([s2], grid_rows=10) == (1, 0)
    assert propagate_halo_rows([s2, c3_a], grid_rows=10) == (3, 2)

    # Pure 1x1 conv chain has zero halo traffic and zero halo cycles.
    c1_a = SpatialConvSpec("p0", 80, 80, 64, 64, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0)
    c1_b = SpatialConvSpec("p1", 80, 80, 64, 64, kh=1, kw=1, sh=1, sw=1, ph=0, pw=0)
    c1_chains = plan_spatial_strip_fusion([c1_a, c1_b], grid_rows=10, dtype="bf16")
    assert len(c1_chains) == 1
    assert c1_chains[0].halo_top_rows == 0 and c1_chains[0].halo_bottom_rows == 0
    assert c1_chains[0].halo_noc_bytes_per_tile == 0
    assert c1_chains[0].estimated_halo_cycles == 0.0

    # Tight 128 KiB L1 scratch budget forces YOLOX-S 640x640 to split into multiple L1-resident chains.
    tight_budget = 131072
    split_chains = plan_spatial_strip_fusion(
        _yolox_s_640_stem_stage2_3(), grid_rows=10, dtype="bf16", l1_scratch_budget=tight_budget
    )
    assert len(split_chains) >= 3
    assert sum(len(c.ops) for c in split_chains) == 9
    assert all(c.fits_in_l1 and c.peak_l1_activation_bytes_per_tile <= tight_budget for c in split_chains)


# =============================================================================
# 4. Live Compiler Integration (`placement_dp.py` + `scheduler.py` + `AT-Verify`)
# =============================================================================


class _SmallMlpPassthrough(nn.Module):
    """m=16 passthrough Linear->SiLU->Linear + non-passthrough residual + custom AddConst test."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(128, 256, bias=False)
        self.fc2 = nn.Linear(256, 128, bias=False)
        self.fc3 = nn.Linear(128, 128, bias=False)
        self.fc4 = nn.Linear(128, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fc1 -> fc2: passthrough SiLU out_to_xtiled => native_bf16_out=True
        h = x + self.fc2(F.silu(self.fc1(x)))
        # fc3 has AddConst (+0.5) => non-zero-preserving custom DAG => native_bf16_out=False
        g = F.relu(self.fc3(h) + 0.5)
        return self.fc4(g)


class _Block2DChainNet(nn.Module):
    """128-row 10x12 BLOCK_2D chain where intermediate feeds ONLY matching 10x12 BLOCK_2D consumer."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(256, 256, bias=False)
        self.l2 = nn.Linear(256, 256, bias=False)
        self.l3 = nn.Linear(256, 128, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.l1(x))
        h = F.relu(self.l2(h))
        return self.l3(h)


class _Block2DToAttnNet(nn.Module):
    """128-row Linear feeding REPLICATED ScaledDotProductAttn (must NOT enable row_local_allgather)."""

    def __init__(self) -> None:
        super().__init__()
        self.proj_q = nn.Linear(256, 256, bias=False)
        self.proj_k = nn.Linear(256, 256, bias=False)
        self.proj_v = nn.Linear(256, 256, bias=False)
        self.out = nn.Linear(256, 256, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        q = self.proj_q(x).view(1, seq, 8, 32).transpose(1, 2)
        k = self.proj_k(x).view(1, seq, 8, 32).transpose(1, 2)
        v = self.proj_v(x).view(1, seq, 8, 32).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, seq, 256)
        return self.out(a)


def test_native_bf16_out_condition_1_positive_and_negative() -> None:
    """native_bf16_out activates on passthrough out_to_xtiled linears and stays off on AddConst/residual/output."""
    torch.manual_seed(101)
    spec = get_target("blackhole_p150")
    model = _SmallMlpPassthrough().eval()
    x = torch.randn(1, 16, 128)
    graph, _ = export_pytorch_model(model, x, model_name="mlp_native_bf16")

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2, max_tiles=16)
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    lin_layers = [l for l in sched.layers if l.op_kind == "LINEAR_FUSED"]
    assert len(lin_layers) == 4
    # Step 0 (fc1 + SiLU -> fc2): passthrough out_to_xtiled => native_bf16_out = True
    assert lin_layers[0].out_to_xtiled is True
    assert lin_layers[0].native_bf16_out is True
    # Step 1 (fc2 + residual): has residual => native_bf16_out = False
    assert lin_layers[1].residual_tensor is not None
    assert lin_layers[1].native_bf16_out is False
    # Step 2 (fc3 + AddConst + ReLU -> CUSTOM_UNARY_DAG): non-zero-preserving => native_bf16_out = False
    assert lin_layers[2].activation == "CUSTOM_UNARY_DAG"
    assert lin_layers[2].native_bf16_out is False
    # Step 3 (fc4 graph output): not out_to_xtiled => native_bf16_out = False
    assert lin_layers[3].native_bf16_out is False
    assert sched.summary["native_bf16_pack_layers"] == 1
    assert sched.summary["row_local_allgather_layers"] == 0


def test_row_local_allgather_10x12_chain_roundtrip_and_verify(tmp_path: Path) -> None:
    """Matching 10x12 BLOCK_2D chains enable row_local_allgather + native_bf16_out and pass AT-Verify."""
    torch.manual_seed(102)
    spec = get_target("blackhole_p150")
    model = _Block2DChainNet().eval()
    x = torch.randn(1, 128, 256)
    graph, _ = export_pytorch_model(model, x, model_name="block2d_rla_chain")

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2, max_tiles=120)
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    assert sched.active_tiles == 120
    assert len(sched.layers) == 3

    # l1 -> l2 and l2 -> l3 both share 10x12 BLOCK_2D with row_local_allgather + native_bf16_out.
    for idx in (0, 1):
        lyr = sched.layers[idx]
        nxt = sched.layers[idx + 1]
        assert lyr.placement == "BLOCK_2D"
        assert lyr.m_groups == 10 and lyr.n_groups == 12
        assert lyr.out_to_xtiled is True
        assert lyr.next_m_groups == 10
        assert lyr.row_local_allgather is True
        assert lyr.native_bf16_out is True
        assert lyr.dist_layout == LayoutKind.REPLICATED_ROW.value
        assert lyr.collective_kind == CollectiveKind.ROW_ALLGATHER.value
        assert nxt.placement == "BLOCK_2D"
        assert nxt.m_groups == 10 and nxt.n_groups == 12
        assert nxt.shared_pack is True
        assert nxt.pre_norm == "NONE"

    # Graph output l3 MUST NOT enable row_local_allgather or native_bf16_out.
    last = sched.layers[2]
    assert last.row_local_allgather is False
    assert last.native_bf16_out is False
    assert last.dist_layout == LayoutKind.REPLICATED.value

    assert sched.summary["row_local_allgather_layers"] == 2
    assert sched.summary["native_bf16_pack_layers"] == 2

    # Subgrid row-allgather barriers populate tile_mask and roundtrip through JSON losslessly.
    row_barriers = [b for b in sched.barriers if "_row_" in b.barrier_id]
    assert len(row_barriers) == 4
    assert all(len(b.tile_mask) == 120 for b in row_barriers)

    out_json = tmp_path / "m2_rla.atschedule.json"
    sched.save(out_json)
    reloaded = ATSchedule.load(out_json)
    assert reloaded.to_dict() == sched.to_dict()

    # Backward compatibility: legacy JSON lacking M2 fields still loads cleanly with defaults.
    legacy = sched.to_dict()
    for ld in legacy["layers"]:
        for k in ("native_bf16_out", "row_local_allgather", "dist_layout", "collective_kind"):
            ld.pop(k, None)
    for bd in legacy["barriers"]:
        bd.pop("tile_mask", None)
    legacy_sched = ATSchedule.from_dict(legacy)
    assert all(l.native_bf16_out is False and l.row_local_allgather is False for l in legacy_sched.layers)
    assert all(l.dist_layout == "REPLICATED" and l.collective_kind == "NONE" for l in legacy_sched.layers)
    assert all(b.tile_mask == [] for b in legacy_sched.barriers)


def test_row_local_allgather_disabled_for_replicated_consumers_and_subgrids() -> None:
    """row_local_allgather stays strictly False when consumers are REPLICATED (FlashAttn) or active_tiles < 120."""
    torch.manual_seed(103)
    spec = get_target("blackhole_p150")

    # 1. Consumer is FLASH_ATTN (REPLICATED) + horizontal QKV multi-output split => never row_local_allgather.
    attn_model = _Block2DToAttnNet().eval()
    x = torch.randn(1, 128, 256)
    g_attn, _ = export_pytorch_model(attn_model, x, model_name="block2d_to_attn")
    s_attn = schedule_graph(g_attn, spec, weight_format="BFP8", fidelity=2, max_tiles=120)
    assert verify_schedule(s_attn, spec, g_attn, prefer_rust=True).accepted
    assert s_attn.summary["row_local_allgather_layers"] == 0
    assert all(not l.row_local_allgather for l in s_attn.layers)

    # 2. Subgrid active_tiles = 64 (< 120) => never row_local_allgather.
    chain_model = _Block2DChainNet().eval()
    g_chain, _ = export_pytorch_model(chain_model, x, model_name="block2d_subgrid64")
    s_sub = schedule_graph(g_chain, spec, weight_format="BFP8", fidelity=2, max_tiles=64)
    assert verify_schedule(s_sub, spec, g_chain, prefer_rust=True).accepted
    assert s_sub.summary["row_local_allgather_layers"] == 0
    assert all(not l.row_local_allgather for l in s_sub.layers)


def test_canonical_bevformer_yolox_meteor2_m2_verified() -> None:
    """Canonical BEVFormer, YOLO-X, and METEOR 2 schedules activate M2 optimizations and pass AT-Verify."""
    spec = get_target("blackhole_p150")

    # BEVFormer-Small (6L, seq=128, d=256, ffn=512): all 6 fc1 -> fc2 layers activate native_bf16_out,
    # and every L1-budget-feasible 10x12 fc1 -> fc2 pair activates row_local_allgather with 100% L1 pinning.
    bev_m, bev_x = build_bevformer()
    g_bev, _ = export_pytorch_model(bev_m, bev_x, model_name="bevformer_m2")
    s_bev = schedule_graph(g_bev, spec, weight_format="BFP8", fidelity=2, max_tiles=120)
    v_bev_rs = verify_schedule(s_bev, spec, g_bev, prefer_rust=True)
    v_bev_py = verify_schedule_python(s_bev, spec, g_bev)
    assert v_bev_rs.accepted, v_bev_rs.summary()
    assert v_bev_py.accepted, v_bev_py.summary()
    assert s_bev.summary["l1_pin_ratio"] == 1.0
    assert s_bev.summary["row_local_allgather_layers"] >= 1
    assert s_bev.summary["native_bf16_pack_layers"] == 6

    # Verify every row_local_allgather producer on BEVFormer feeds ONLY matching 10x12 BLOCK_2D consumers.
    for lyr in s_bev.layers:
        if lyr.row_local_allgather:
            cons = [
                c for c in s_bev.layers
                if lyr.output_tensor in (c.input_tensor, c.residual_tensor)
            ]
            assert len(cons) >= 1
            for c in cons:
                assert c.op_kind == "LINEAR_FUSED"
                assert c.input_tensor == lyr.output_tensor
                assert c.placement == "BLOCK_2D" and c.m_groups == 10 and c.n_groups == 12
                assert c.shared_pack is True and c.pre_norm == "NONE"

    # YOLO-X and METEOR 2 verify clean in both Rust and Python AT-Verify engines.
    for name, builder in (("yolox_m2", build_yolox), ("meteor2_m2", build_meteor2)):
        m, inp = builder()
        g, _ = export_pytorch_model(m, inp, model_name=name)
        s = schedule_graph(g, spec, weight_format="BFP8", fidelity=2, max_tiles=120)
        assert verify_schedule(s, spec, g, prefer_rust=True).accepted
        assert verify_schedule_python(s, spec, g).accepted
