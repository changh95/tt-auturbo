# SPDX-License-Identifier: Apache-2.0
"""Stage 4 AT-Verify planted-bug mutation tests (99 Blackhole v0.1 + v0.2 M1 + v0.3 M2 + v0.4 M3 + v0.5 M5 invariants)
plus model-agnostic 4-Zone L1 / Tier-3 activation streaming / 48 KiB overlay / Tier-3 row-stripe tests.

Every planted bug must be rejected by BOTH the primary Kani+Verus-proved Rust
``at-verify-rs`` binary and the pure-Python parity validator with identical verdicts.
"""

from __future__ import annotations

import copy
from typing import Callable, List, Optional, Tuple
import pytest

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import (
    ATSchedule,
    FusedLayerPlan,
    L1Region,
    NoCTransfer,
    OverlayLoad,
    SyncBarrier,
    TileShard,
)
from optimizer.scheduler import schedule_graph
from optimizer.tier3_planner import (
    PinnedWeightCandidate,
    plan_double_buffered_overlays,
    plan_four_zone_l1,
    plan_tier3_activation_streaming,
)
from targets.target_spec import get_target
from verifier.at_verify import (
    BH_OVERLAY_SLOT_MAX_BYTES,
    CAP_APPEND_SLICE,
    CAP_NONE,
    CAP_PING_PONG,
    CAP_RO,
    COLLECTIVE_CH_CREDIT,
    COLLECTIVE_CH_NOC0,
    COLLECTIVE_CH_NOC1,
    GUARD_GLOBAL_LANDED,
    GUARD_GLOBAL_LANDED_NOC0,
    GUARD_GLOBAL_LANDED_NOC1,
    GUARD_OUTSTANDING_ID,
    PACK_FMT_BF16,
    PACK_FMT_BFP2,
    PACK_FMT_BFP4,
    PACK_FMT_BFP8,
    PACK_FMT_FP32,
    Bfp2SparseSpec,
    CollectiveEdge,
    L1Frame,
    OverlayOpV2,
    SpatialHaloSpec,
    StageCap,
    StaticLoopSpec,
    SubgridBarrier,
    Summa2DSpec,
    Tier3ActivationSpec,
    Tier3RowStripeSpec,
    TileMask,
    TriscStepV2,
    bfp2_weight_format_valid,
    ceil_div_pos,
    check_bfp2_sparse_safe,
    check_collective_dag_acyclic,
    check_dram_bulk_chunks_safe,
    check_l1_frame_valid,
    check_overlay_op_v2_safe,
    check_regions_sweep_safe,
    check_sparse_block_indices_safe,
    check_spatial_halo_safe,
    check_stage_contracts_safe,
    check_static_loop_safe,
    check_subgrid_barriers_safe,
    check_summa_2d_safe,
    check_tier3_4zone_valid,
    check_tier3_activation_safe,
    check_tier3_row_stripe_for_spec,
    check_tier3_row_stripe_safe,
    check_trisc_step_v2_safe,
    dram_tail_safe_chunk,
    tier3_num_stripes,
    tier3_per_ch_stripes,
    verify_schedule,
    verify_schedule_python,
)
from verifier.rust_verify import rust_verifier_bin


def _build_valid_fixture() -> Tuple[ATGraph, ATSchedule]:
    spec = get_target("blackhole_p150")
    graph = ATGraph(
        model_name="verify_fixture",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 16, 64]),
            "h0": TensorDesc("h0", [1, 16, 128]),
            "h1": TensorDesc("h1", [1, 16, 128]),
            "y": TensorDesc("y", [1, 16, 64]),
        },
        nodes=[
            OpNode("op0", "Linear", ["x"], ["h0"], params={"weight": "w0"}),
            OpNode("op1", "GELU", ["h0"], ["h1"]),
            OpNode("op2", "Linear", ["h1"], ["y"], params={"weight": "w1"}),
        ],
    )
    sched = schedule_graph(graph, spec, max_tiles=4)
    return graph, sched


# -----------------------------------------------------------------------------
# Baseline v0.1 planted-bug mutations (23 invariants)
# -----------------------------------------------------------------------------


def _mut_l1_oob(s: ATSchedule) -> None:
    s.l1_regions.append(L1Region("bad_oob", 0x17F000, 0x2000, 0, 0, "scratch"))


def _mut_l1_unaligned(s: ATSchedule) -> None:
    s.l1_regions.append(L1Region("bad_align", 0x060004, 64, 0, 0, "scratch"))


def _mut_l1_arc_clobber(s: ATSchedule) -> None:
    s.l1_regions.append(L1Region("bad_arc", 0x000000, 64, 0, 0, "scratch"))


def _mut_l1_overlap_persistent(s: ATSchedule) -> None:
    pin = next(r for r in s.l1_regions if r.kind == "pinned_weight")
    s.l1_regions.append(L1Region("bad_overlap", pin.addr, 64, -1, -1, "handoff"))


def _mut_l1_overlap_transient(s: ATSchedule) -> None:
    sc = next(r for r in s.l1_regions if r.kind == "scratch")
    s.l1_regions.append(L1Region("bad_sc_overlap", sc.addr, 64, sc.lifetime_start, sc.lifetime_end, "scratch"))


def _mut_l1_zero_size(s: ATSchedule) -> None:
    s.l1_regions.append(L1Region("bad_zero", 0x070000, 0, 0, 0, "scratch"))


def _mut_layer_inplace_clobber(s: ATSchedule) -> None:
    s.layers[0].output_l1_addr = s.layers[0].input_l1_addr


def _mut_dram_sys1419(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_dram_small", 0, "READ", 0, "DRAM", "L1", 0x050000, 1024, "GLOBAL_LANDED")
    )


def _mut_dram_unaligned_shard(s: ATSchedule) -> None:
    s.layers[0].l1_pinned = False
    s.layers[0].shards[0].dram_bytes = 2048
    s.layers[0].shards[0].dram_offset = 12


def _mut_bh_noc_read_race_outstanding_only(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_read_race", 0, "READ", 0, "DRAM", "L1", 0x050000, 4096, "OUTSTANDING_ID", used_after=True)
    )


def _mut_bh_noc_read_unguarded(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_read_none", 0, "READ", 0, "L1", "L1", 0x050000, 2048, "NONE", used_after=True)
    )


def _mut_unbounded_noc_wait(s: ATSchedule) -> None:
    s.noc_transfers[0].bounded_wait = False


def _mut_linked_mcast(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer(
            "bad_linked_mcast", 0, "MCAST", 1, "L1", "L1", 0x030000, 4096, "WR_ACK", linked_mcast=True, acked_mcast=True
        )
    )


def _mut_unacked_mcast(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer(
            "bad_unacked_mcast", 0, "MCAST", 1, "L1", "L1", 0x030000, 4096, "WR_ACK", linked_mcast=False, acked_mcast=False
        )
    )


def _mut_overlay_no_icache_invalidate(s: ATSchedule) -> None:
    s.overlay_loads.append(OverlayLoad(step_idx=0, slot_addr=0x010000, size_bytes=4096, emits_icache_invalidate=False))


def _mut_trisc_trip_mismatch(s: ATSchedule) -> None:
    s.trisc_dispatches[0].trisc2_trips += 1


def _mut_cb_dual_producer(s: ATSchedule) -> None:
    s.trisc_dispatches[0].cb_producers["cb_x"] = "BRISC+NCRISC"


def _mut_barrier_non_monotonic(s: ATSchedule) -> None:
    s.barriers[1].seq_id = s.barriers[0].seq_id


def _mut_barrier_cycle(s: ATSchedule) -> None:
    s.barriers.append(
        SyncBarrier("cyc_a", 0, 900, list(range(s.active_tiles)), depends_on_barriers=["cyc_b"])
    )
    s.barriers.append(
        SyncBarrier("cyc_b", 0, 901, list(range(s.active_tiles)), depends_on_barriers=["cyc_a"])
    )


def _mut_barrier_partial_tiles(s: ATSchedule) -> None:
    s.barriers[0].participating_tiles = [0]


def _mut_shard_gap(s: ATSchedule) -> None:
    s.layers[0].shards[-1].strip_count -= 1


def _mut_shard_overlap(s: ATSchedule) -> None:
    s.layers[0].shards[1].strip_start = s.layers[0].shards[0].strip_start


def _mut_dropped_op(s: ATSchedule) -> None:
    s.layers[0].source_op_ids.pop()


# -----------------------------------------------------------------------------
# M1 (v0.2) planted-bug mutations (17 new formal invariants)
# -----------------------------------------------------------------------------


def _mut_l1_frame_band_overlap(s: ATSchedule) -> None:
    s.summary["l1_frame"] = {
        "fw_end": 0x040000,
        "arena_base": 0x030000,
        "arena_end": 0x16E000,
        "trisc_base": 0x16E000,
        "l1_end": 0x180000,
    }


def _mut_l1_frame_unaligned(s: ATSchedule) -> None:
    s.summary["l1_frame"] = {
        "fw_end": 0x01C000,
        "arena_base": 0x030004,
        "arena_end": 0x16E000,
        "trisc_base": 0x16E000,
        "l1_end": 0x180000,
    }


def _mut_stage_contract_invalid_cap(s: ATSchedule) -> None:
    s.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 0, "cap": "BAD_CAP", "slice_offset": 0, "slice_len": 1024, "slot_capacity": 4096}
    ]


def _mut_stage_contract_oob(s: ATSchedule) -> None:
    s.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 0, "cap": "CAP_WO", "slice_offset": 3072, "slice_len": 2048, "slot_capacity": 4096}
    ]


def _mut_stage_contract_none_nonzero(s: ATSchedule) -> None:
    s.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 0, "cap": "CAP_NONE", "slice_offset": 0, "slice_len": 64, "slot_capacity": 4096}
    ]


def _mut_stage_contract_append_overlap(s: ATSchedule) -> None:
    s.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 1, "cap": "CAP_APPEND_SLICE", "slice_offset": 0, "slice_len": 4096, "slot_capacity": 8192},
        {"stage_idx": 1, "slot_id": 1, "cap": "CAP_APPEND_SLICE", "slice_offset": 2048, "slice_len": 4096, "slot_capacity": 8192},
    ]


def _mut_stage_contract_ping_pong_too_small(s: ATSchedule) -> None:
    s.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 2, "cap": "CAP_PING_PONG", "slice_offset": 0, "slice_len": 4096, "slot_capacity": 6144}
    ]


def _mut_static_loop_oob(s: ATSchedule) -> None:
    s.summary["static_loops"] = [
        {
            "loop_id": "ode_steps",
            "trip_count": 10,
            "base_offset": 0,
            "step_stride": 4096,
            "step_bytes": 4096,
            "slot_capacity": 9 * 4096,
            "barrier_seq_start": 100,
            "barrier_seq_delta": 2,
            "ping_pong": False,
        }
    ]


def _mut_static_loop_stride_alias(s: ATSchedule) -> None:
    s.summary["static_loops"] = [
        {
            "loop_id": "cam_map",
            "trip_count": 6,
            "base_offset": 0,
            "step_stride": 2048,
            "step_bytes": 4096,
            "slot_capacity": 65536,
            "barrier_seq_start": 50,
            "barrier_seq_delta": 1,
            "ping_pong": False,
        }
    ]


def _mut_static_loop_ping_pong_oob(s: ATSchedule) -> None:
    s.summary["static_loops"] = [
        {
            "loop_id": "bev_ring",
            "trip_count": 1000,
            "base_offset": 4096,
            "step_stride": 0,
            "step_bytes": 4096,
            "slot_capacity": 4096 + 6144,
            "barrier_seq_start": 1,
            "barrier_seq_delta": 2,
            "ping_pong": True,
        }
    ]


def _mut_static_loop_barrier_overflow(s: ATSchedule) -> None:
    s.summary["static_loops"] = [
        {
            "loop_id": "bar_ovf",
            "trip_count": 10,
            "base_offset": 0,
            "step_stride": 0,
            "step_bytes": 4096,
            "slot_capacity": 8192,
            "barrier_seq_start": (1 << 64) - 5,
            "barrier_seq_delta": 1,
            "ping_pong": True,
        }
    ]


def _mut_noc_invalid_id(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_noc_id", 0, "READ", 2, "L1", "L1", 0x050000, 2048, "GLOBAL_LANDED", used_after=True)
    )


def _mut_noc0_guard_mismatch_noc1(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_guard_n0", 0, "READ", 0, "DRAM", "L1", 0x050000, 4096, "GLOBAL_LANDED_NOC1", used_after=True)
    )


def _mut_noc1_guard_mismatch_noc0(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_guard_n1", 0, "READ", 1, "L1", "L1", 0x050000, 2048, "GLOBAL_LANDED_NOC0", used_after=True)
    )


def _mut_dram_read_wrong_noc1(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_dram_rd_noc1", 0, "READ", 1, "DRAM", "L1", 0x050000, 4096, "GLOBAL_LANDED_NOC1", used_after=True)
    )


def _mut_dram_write_wrong_noc0(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_dram_wr_noc0", 0, "WRITE", 0, "L1", "DRAM", 0x050000, 4096, "WR_ACK", used_after=True)
    )


def _mut_dram_bulk_unaligned(s: ATSchedule) -> None:
    s.noc_transfers.append(
        NoCTransfer("bad_dram_bulk_align", 0, "READ", 0, "DRAM", "L1", 0x050000, 4100, "GLOBAL_LANDED_NOC0", used_after=True)
    )


# -----------------------------------------------------------------------------
# M2 (v0.3) planted-bug mutations (18 new formal invariants)
# -----------------------------------------------------------------------------


def _valid_trisc_v2_dict() -> dict:
    return {
        "step_idx": 0,
        "t0_trips": 8,
        "t1_trips": 8,
        "t2_trips": 8,
        "replay_len": 32,
        "substrip_k_tiles": 256,
        "nt_rows": 64,
        "dual_dst": True,
        "dst_rows_half0": 256,
        "dst_rows_half1": 256,
        "out_format": PACK_FMT_BFP8,
        "single_cb_producer": True,
        "bounded_wait": True,
    }


def _mut_subgrid_barrier_empty_mask(s: ATSchedule) -> None:
    s.summary["subgrid_barriers"] = [
        {"barrier_id": "sg_empty", "seq_id": 1, "tile_mask": [], "bounded_wait": True}
    ]


def _mut_subgrid_barrier_oob_tile(s: ATSchedule) -> None:
    s.summary["subgrid_barriers"] = [
        {"barrier_id": "sg_oob", "seq_id": 1, "tile_mask": [0, s.active_tiles], "bounded_wait": True}
    ]


def _mut_subgrid_barrier_overlap_non_mono(s: ATSchedule) -> None:
    s.summary["subgrid_barriers"] = [
        {"barrier_id": "sg_a", "seq_id": 2, "tile_mask": [0, 1], "bounded_wait": True},
        {"barrier_id": "sg_b", "seq_id": 2, "tile_mask": [1, 2], "bounded_wait": True},
    ]


def _mut_subgrid_barrier_unbounded_wait(s: ATSchedule) -> None:
    s.summary["subgrid_barriers"] = [
        {"barrier_id": "sg_unb", "seq_id": 1, "tile_mask": [0, 1], "bounded_wait": False}
    ]


def _mut_collective_dag_cycle(s: ATSchedule) -> None:
    s.summary["collective_dag"] = {
        "num_nodes": 3,
        "ranks": [0, 1, 2],
        "edges": [
            {"src": 0, "dst": 1, "noc_id": COLLECTIVE_CH_NOC0},
            {"src": 1, "dst": 2, "noc_id": COLLECTIVE_CH_NOC1},
            {"src": 2, "dst": 0, "noc_id": COLLECTIVE_CH_CREDIT},
        ],
    }


def _mut_collective_dag_invalid_channel(s: ATSchedule) -> None:
    s.summary["collective_dag"] = {
        "num_nodes": 2,
        "ranks": [0, 1],
        "edges": [{"src": 0, "dst": 1, "noc_id": 3}],
    }


def _mut_collective_dag_node_oob(s: ATSchedule) -> None:
    s.summary["collective_dag"] = {
        "num_nodes": 2,
        "ranks": [0, 1],
        "edges": [{"src": 0, "dst": 2, "noc_id": 0}],
    }


def _mut_collective_dag_rank_len_mismatch(s: ATSchedule) -> None:
    s.summary["collective_dag"] = {
        "num_nodes": 3,
        "ranks": [0, 1],
        "edges": [{"src": 0, "dst": 1, "noc_id": 0}],
    }


def _mut_bh_replay_buf_overflow(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["replay_len"] = 33
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_bfp_65536_datum_overflow(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["substrip_k_tiles"] = 260
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_bfp_substrip_not_mult4(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["substrip_k_tiles"] = 6
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_setadcxx_64row_overflow(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["nt_rows"] = 72
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_dst_double_buf_overflow(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["dst_rows_half1"] = 257
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_unsupported_pack_fmt(s: ATSchedule) -> None:
    st = _valid_trisc_v2_dict()
    st["out_format"] = 3
    s.summary["trisc_steps_v2"] = [st]


def _mut_bh_summa_noc_conflict(s: ATSchedule) -> None:
    s.summary["summa_2d_plans"] = [
        {
            "layer_name": "summa_conflict",
            "p_rows": 2,
            "p_cols": 2,
            "active_tiles": s.active_tiles,
            "m_blocks": 4,
            "n_blocks": 4,
            "k_blocks": 8,
            "a_mcast_noc": 0,
            "w_mcast_noc": 0,
            "l1_buf_bytes": 16384,
            "l1_budget": 65536,
        }
    ]


def _mut_summa_2d_grid_overflow(s: ATSchedule) -> None:
    s.summary["summa_2d_plans"] = [
        {
            "layer_name": "summa_grid_ovf",
            "p_rows": 2,
            "p_cols": 3,
            "active_tiles": s.active_tiles,
            "m_blocks": 4,
            "n_blocks": 4,
            "k_blocks": 8,
            "a_mcast_noc": 0,
            "w_mcast_noc": 1,
            "l1_buf_bytes": 16384,
            "l1_budget": 65536,
        }
    ]


def _mut_spatial_halo_exceeds_neighbor(s: ATSchedule) -> None:
    s.summary["spatial_halos"] = [
        {
            "layer_name": "conv_halo_2hop",
            "h_in": 8,
            "grid_rows": 4,
            "halo_top": 3,
            "halo_bottom": 1,
            "row_bytes": 512,
            "l1_budget": 65536,
        }
    ]


def _mut_spatial_halo_l1_overflow(s: ATSchedule) -> None:
    s.summary["spatial_halos"] = [
        {
            "layer_name": "conv_halo_l1_ovf",
            "h_in": 10,
            "grid_rows": 4,
            "halo_top": 1,
            "halo_bottom": 2,
            "row_bytes": 512,
            "l1_budget": 3056,
        }
    ]


# -----------------------------------------------------------------------------
# M3 (v0.4) planted-bug mutations (24 new formal invariants)
# -----------------------------------------------------------------------------


def _valid_overlay_v2_dict() -> dict:
    return {
        "step_idx": 1,
        "slot_idx": 1,
        "prev_executing_slot": 0,
        "slot0_addr": 0x030000,
        "slot1_addr": 0x03C000,
        "slot_bytes": BH_OVERLAY_SLOT_MAX_BYTES,
        "load_bytes": 32768,
        "emits_icache_invalidate": True,
        "l1_end": 0x180000,
    }


def _valid_tier3_dict() -> dict:
    return {
        "tensor_name": "act_hi_res",
        "arena_base": 0x030000,
        "arena_end": 0x16E000,
        "z1_base": 0x030000,
        "z1_end": 0x080000,
        "z2_base": 0x080000,
        "z2_end": 0x0A0000,
        "z3_base": 0x0A0000,
        "z3_end": 0x15E000,
        "z4_base": 0x15E000,
        "z4_end": 0x16E000,
        "spill_noc_id": 1,
        "load_noc_id": 0,
        "load_guard_kind": "GLOBAL_LANDED_NOC0",
        "dram_bytes": 16384,
        "dram_offset": 64,
        "dram_min_req": 2048,
        "dram_align": 64,
        "l1_align": 16,
    }


def _valid_bfp2_sparse_dict() -> dict:
    return {
        "layer_name": "proj_bfp2_sparse",
        "weight_fmt": PACK_FMT_BFP2,
        "total_blocks": 16,
        "active_blocks": 4,
        "hadamard_block_dim": 16,
        "strip_bytes": 16 * 80,
        "k_tiles": 16,
        "block_indices": [0, 4, 9, 15],
    }


def _mut_overlay_v2_clobbers_active_slot(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["slot_idx"] = 0
    ov["prev_executing_slot"] = 0
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_invalid_slot(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["slot_idx"] = 2
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_size_exceeds_48k(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["slot1_addr"] = 0x040000
    ov["slot_bytes"] = 65536
    ov["load_bytes"] = 50000
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_load_exceeds_slot(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["load_bytes"] = BH_OVERLAY_SLOT_MAX_BYTES + 1
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_missing_icache_inv(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["emits_icache_invalidate"] = False
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_slots_overlap(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["slot1_addr"] = 0x038000
    s.summary["overlays_v2"] = [ov]


def _mut_overlay_v2_slot_unaligned(s: ATSchedule) -> None:
    ov = _valid_overlay_v2_dict()
    ov["slot0_addr"] = 0x030004
    s.summary["overlays_v2"] = [ov]


def _mut_tier3_4zone_overlap(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["z1_end"] = 0x090000
    s.summary["tier3_activations"] = [t]


def _mut_tier3_4zone_unaligned(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["z2_base"] = 0x080008
    s.summary["tier3_activations"] = [t]


def _mut_tier3_spill_wrong_noc(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["spill_noc_id"] = 0
    s.summary["tier3_activations"] = [t]


def _mut_tier3_load_wrong_noc(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["load_noc_id"] = 1
    s.summary["tier3_activations"] = [t]


def _mut_tier3_load_missing_guard(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["load_guard_kind"] = "OUTSTANDING_ID"
    s.summary["tier3_activations"] = [t]


def _mut_tier3_load_wrong_noc1_guard(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["load_guard_kind"] = "GLOBAL_LANDED_NOC1"
    s.summary["tier3_activations"] = [t]


def _mut_tier3_dram_sys1419_small(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["dram_bytes"] = 1024
    s.summary["tier3_activations"] = [t]


def _mut_tier3_dram_unaligned_offset(s: ATSchedule) -> None:
    t = _valid_tier3_dict()
    t["dram_offset"] = 32
    s.summary["tier3_activations"] = [t]


def _mut_bfp2_invalid_format(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["weight_fmt"] = 9
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_strip_bytes_mismatch(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["strip_bytes"] = 16 * 80 + 16
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_invalid_k_tiles(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["k_tiles"] = 6
    b["strip_bytes"] = 6 * 80
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_hadamard_invalid_dim(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["hadamard_block_dim"] = 8
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_sparse_block_oob(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["active_blocks"] = 17
    b["block_indices"] = None
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_sparse_indices_duplicate(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["block_indices"] = [0, 4, 4, 15]
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_sparse_indices_unsorted(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["block_indices"] = [0, 9, 4, 15]
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_sparse_index_oob(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["block_indices"] = [0, 4, 9, 16]
    s.summary["bfp2_sparse_specs"] = [b]


def _mut_bfp2_sparse_index_len_mismatch(s: ATSchedule) -> None:
    b = _valid_bfp2_sparse_dict()
    b["block_indices"] = [0, 4, 9]
    s.summary["bfp2_sparse_specs"] = [b]


# -----------------------------------------------------------------------------
# M5 (v0.5) planted-bug mutations (Tier3RowStripeSpec + FOCUS_S2D + CONV2D_STREAM + Tier-3 DRAM ports)
# -----------------------------------------------------------------------------


def _valid_tier3_row_stripe_dict() -> dict:
    return {
        "tensor_name": "act_stage1",
        "h_rows": 64,
        "row_bytes": 4096,
        "rows_per_stripe": 1,
        "row_stride": 4096,
        "dram_base": 0x0020_0000,
        "weight_dram_end": 0x0010_0000,
        "dram_min_req": 2048,
        "dram_align": 64,
        "active_tiles": 4,
    }


def _make_focus_s2d_layer(step_idx: int = 10, **overrides) -> FusedLayerPlan:
    kw = dict(
        step_idx=step_idx,
        name="step_focus_s2d",
        source_op_ids=[],
        kernel_template="TIER3_FOCUS_S2D",
        input_tensor="x_in",
        output_tensor="x_focus",
        residual_tensor=None,
        m_logical=64,
        m_padded=64,
        k_logical=16,
        k_padded=64,
        n_logical=64,
        n_padded=64,
        weight_param="",
        bias_param=None,
        weight_format="BF16",
        fidelity=1,
        pre_norm="NONE",
        norm_eps=1e-5,
        activation="NONE",
        l1_pinned=True,
        input_l1_addr=0x03_0000,
        output_l1_addr=0x04_0000,
        residual_l1_addr=0,
        save_residual_l1_addr=0,
        bias_l1_addr=0,
        bias_l1_bytes=0,
        shards=[],
        predicted_cycles=1000.0,
        op_kind="FOCUS_S2D",
        im2col_h_in=16,
        im2col_w_in=16,
        im2col_c_in=16,
        im2col_h_out=8,
        im2col_w_out=8,
        in_in_dram=True,
        in_dram_base=0x0020_0000,
        in_dram_row_stride=4096,
        in_dram_rows_per_stripe=4,
        out_in_dram=True,
        out_dram_base=0x0024_0000,
        out_dram_row_stride=4096,
        out_dram_rows_per_stripe=4,
    )
    kw.update(overrides)
    return FusedLayerPlan(**kw)


def _make_conv2d_stream_layer(active_tiles: int = 4, step_idx: int = 11, **overrides) -> FusedLayerPlan:
    shards = [
        TileShard(
            tile_idx=t,
            strip_start=0,
            strip_count=2,
            n_start=0,
            n_count=32,
            pin_l1_addr=0x0A_0000,
            pin_l1_bytes=4096,
            dram_channel=0,
            dram_offset=0,
            dram_bytes=0,
        )
        for t in range(active_tiles)
    ]
    kw = dict(
        step_idx=step_idx,
        name="step_conv2d_stream",
        source_op_ids=[],
        kernel_template="TIER3_CONV2D_STREAM",
        input_tensor="x_focus",
        output_tensor="x_conv",
        residual_tensor=None,
        m_logical=25,
        m_padded=25,
        k_logical=144,
        k_padded=192,
        n_logical=32,
        n_padded=32,
        weight_param="w_conv",
        bias_param=None,
        weight_format="BFP8",
        fidelity=2,
        pre_norm="NONE",
        norm_eps=1e-5,
        activation="SILU",
        l1_pinned=True,
        input_l1_addr=0x03_0000,
        output_l1_addr=0x04_0000,
        residual_l1_addr=0,
        save_residual_l1_addr=0,
        bias_l1_addr=0,
        bias_l1_bytes=0,
        shards=shards,
        predicted_cycles=2000.0,
        op_kind="CONV2D_STREAM",
        im2col_h_in=10,
        im2col_w_in=10,
        im2col_c_in=16,
        im2col_h_out=5,
        im2col_w_out=5,
        im2col_kh=3,
        im2col_kw=3,
        im2col_sh=2,
        im2col_sw=2,
        conv_dh=1,
        conv_dw=1,
        placement="HEIGHT_SHARDED",
        m_groups=active_tiles,
        n_groups=1,
        in_in_dram=True,
        in_dram_base=0x0024_0000,
        in_dram_row_stride=4096,
        in_dram_rows_per_stripe=2,
        out_in_dram=True,
        out_dram_base=0x0028_0000,
        out_dram_row_stride=4096,
        out_dram_rows_per_stripe=2,
    )
    kw.update(overrides)
    return FusedLayerPlan(**kw)


def _mut_tier3_row_stripe_weight_overlap(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["dram_base"] = 0x0008_0000
    s.summary["tier3_row_stripes"] = [rs]


def _mut_tier3_row_stripe_sys1419_small(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["row_bytes"] = 512
    rs["row_stride"] = 1024
    s.summary["tier3_row_stripes"] = [rs]


def _mut_tier3_row_stripe_unaligned_base(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["dram_base"] = 0x0020_0020
    s.summary["tier3_row_stripes"] = [rs]


def _mut_tier3_row_stripe_unaligned_stride(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["row_bytes"] = 2048
    rs["row_stride"] = 2064
    s.summary["tier3_row_stripes"] = [rs]


def _mut_tier3_row_stripe_row_overflow(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["rows_per_stripe"] = 2
    rs["row_bytes"] = 4096
    rs["row_stride"] = 4096
    s.summary["tier3_row_stripes"] = [rs]


def _mut_tier3_row_stripe_zero_rps(s: ATSchedule) -> None:
    rs = _valid_tier3_row_stripe_dict()
    rs["rows_per_stripe"] = 0
    s.summary["tier3_row_stripes"] = [rs]


def _mut_focus_s2d_odd_spatial(s: ATSchedule) -> None:
    s.layers.append(_make_focus_s2d_layer(im2col_h_in=15, im2col_h_out=7, m_logical=56))


def _mut_focus_s2d_bad_out_spatial(s: ATSchedule) -> None:
    s.layers.append(_make_focus_s2d_layer(im2col_h_out=4, m_logical=32))


def _mut_focus_s2d_bad_out_channels(s: ATSchedule) -> None:
    s.layers.append(_make_focus_s2d_layer(n_logical=32))


def _mut_conv2d_stream_bad_dilation(s: ATSchedule) -> None:
    s.layers.append(_make_conv2d_stream_layer(conv_dh=0))


def _mut_conv2d_stream_bad_out_rows(s: ATSchedule) -> None:
    s.layers.append(_make_conv2d_stream_layer(m_logical=24))


def _mut_conv2d_stream_bad_height_shard(s: ATSchedule) -> None:
    s.layers.append(_make_conv2d_stream_layer(m_groups=2, n_groups=2))


def _mut_conv2d_stream_shard_gap(s: ATSchedule) -> None:
    lyr = _make_conv2d_stream_layer()
    lyr.shards[1].strip_count = 1
    lyr.shards[1].n_count = 16
    s.layers.append(lyr)


def _mut_tier3_pool2d_sub_2k_stride(s: ATSchedule) -> None:
    s.layers.append(
        _make_focus_s2d_layer(
            name="step_pool2d_t3",
            op_kind="POOL2D",
            im2col_kh=5,
            im2col_kw=5,
            im2col_sh=1,
            im2col_sw=1,
            im2col_h_in=8,
            im2col_w_in=8,
            im2col_h_out=8,
            im2col_w_out=8,
            im2col_c_in=16,
            m_logical=64,
            n_logical=16,
            in_in_dram=True,
            in_dram_row_stride=1024,
        )
    )


def _mut_tier3_resize_unaligned_base(s: ATSchedule) -> None:
    s.layers.append(
        _make_focus_s2d_layer(
            name="step_resize_t3",
            op_kind="RESIZE",
            im2col_h_in=8,
            im2col_w_in=8,
            im2col_h_out=16,
            im2col_w_out=16,
            im2col_c_in=16,
            m_logical=256,
            n_logical=16,
            out_in_dram=True,
            out_dram_base=0x0024_0020,
        )
    )


def _mut_tier3_concat_zero_rps(s: ATSchedule) -> None:
    s.layers.append(
        _make_focus_s2d_layer(
            name="step_concat_t3",
            op_kind="CONCAT_C",
            concat_c0=16,
            concat_c1=16,
            n_logical=32,
            src1_in_dram=True,
            src1_dram_base=0x0028_0000,
            src1_dram_row_stride=2048,
            src1_dram_rows_per_stripe=0,
        )
    )


def _mut_tier3_gated_weight_overlap(s: ATSchedule) -> None:
    s.summary["weight_dram_end"] = 0x0030_0000
    s.layers.append(
        _make_focus_s2d_layer(
            name="step_gated_t3",
            op_kind="GATED_ACT",
            src1_in_dram=True,
            src1_dram_base=0x0030_0000,
            src1_dram_row_stride=2048,
            src1_dram_rows_per_stripe=1,
            in_in_dram=True,
            in_dram_base=0x0010_0000,
            out_in_dram=True,
            out_dram_base=0x0034_0000,
        )
    )


MUTATIONS: List[Tuple[str, Callable[[ATSchedule], None], Optional[str]]] = [
    ("L1_OOB", _mut_l1_oob, "L1_OUT_OF_BOUNDS"),
    ("L1_UNALIGNED", _mut_l1_unaligned, "L1_UNALIGNED"),
    ("L1_ARC_CLOBBER", _mut_l1_arc_clobber, "L1_ARC_SCRATCH_CLOBBER"),
    ("L1_OVERLAP_PERSISTENT", _mut_l1_overlap_persistent, "L1_REGION_OVERLAP"),
    ("L1_OVERLAP_TRANSIENT", _mut_l1_overlap_transient, "L1_REGION_OVERLAP"),
    ("L1_ZERO_SIZE", _mut_l1_zero_size, "L1_NONPOSITIVE_SIZE"),
    ("LAYER_INPLACE_CLOBBER", _mut_layer_inplace_clobber, "LAYER_INPLACE_CLOBBER"),
    ("DRAM_SYS1419_UNDER_2K", _mut_dram_sys1419, "NOC_DRAM_SYS1419"),
    ("DRAM_SHARD_UNALIGNED", _mut_dram_unaligned_shard, "DRAM_UNALIGNED"),
    ("BH_NOC_READ_RACE_OUTSTANDING_ONLY", _mut_bh_noc_read_race_outstanding_only, "BH_NOC_READ_LANDING_RACE"),
    ("BH_NOC_READ_UNGUARDED", _mut_bh_noc_read_unguarded, "BH_NOC_READ_LANDING_RACE"),
    ("UNBOUNDED_NOC_WAIT", _mut_unbounded_noc_wait, "UNBOUNDED_NOC_WAIT"),
    ("FORBIDDEN_LINKED_MCAST", _mut_linked_mcast, "BH_UNACKED_OR_LINKED_MCAST"),
    ("FORBIDDEN_UNACKED_MCAST", _mut_unacked_mcast, "BH_UNACKED_OR_LINKED_MCAST"),
    ("OVERLAY_MISSING_ICACHE_INVALIDATE", _mut_overlay_no_icache_invalidate, "BH_OVERLAY_MISSING_ICACHE_INV"),
    ("TRISC_TRIP_MISMATCH", _mut_trisc_trip_mismatch, "TRISC_TRIP_MISMATCH"),
    ("CB_DUAL_PRODUCER", _mut_cb_dual_producer, "CB_MULTIPLE_PRODUCERS"),
    ("BARRIER_NON_MONOTONIC", _mut_barrier_non_monotonic, "BARRIER_SEQ_NON_MONOTONIC"),
    ("BARRIER_DAG_CYCLE", _mut_barrier_cycle, "BARRIER_GRAPH_CYCLE"),
    ("BARRIER_PARTIAL_TILES", _mut_barrier_partial_tiles, "BARRIER_PARTIAL_PARTICIPATION"),
    ("SHARD_GAP", _mut_shard_gap, "SHARD_INCOMPLETE_COVERAGE"),
    ("SHARD_OVERLAP", _mut_shard_overlap, "SHARD_PARTITION_GAP_OR_OVERLAP"),
    ("DROPPED_GRAPH_OP", _mut_dropped_op, "GRAPH_OP_COVERAGE_MISMATCH"),
    # M1 (v0.2) mutations
    ("L1_FRAME_BAND_OVERLAP", _mut_l1_frame_band_overlap, "L1_FRAME_INVALID"),
    ("L1_FRAME_UNALIGNED", _mut_l1_frame_unaligned, "L1_FRAME_INVALID"),
    ("STAGE_CONTRACT_INVALID_CAP", _mut_stage_contract_invalid_cap, "STAGE_CONTRACT_INVALID_CAP"),
    ("STAGE_CONTRACT_OOB", _mut_stage_contract_oob, "STAGE_CONTRACT_OOB"),
    ("STAGE_CONTRACT_NONE_NONZERO", _mut_stage_contract_none_nonzero, "STAGE_CONTRACT_NONE_NONZERO"),
    ("STAGE_CONTRACT_APPEND_OVERLAP", _mut_stage_contract_append_overlap, "STAGE_CONTRACT_WRITE_ALIAS"),
    ("STAGE_CONTRACT_PING_PONG_TOO_SMALL", _mut_stage_contract_ping_pong_too_small, "STAGE_CONTRACT_PING_PONG_CAPACITY"),
    ("STATIC_LOOP_OOB", _mut_static_loop_oob, "STATIC_LOOP_OOB"),
    ("STATIC_LOOP_STRIDE_ALIAS", _mut_static_loop_stride_alias, "STATIC_LOOP_STRIDE_ALIAS"),
    ("STATIC_LOOP_PING_PONG_OOB", _mut_static_loop_ping_pong_oob, "STATIC_LOOP_PING_PONG_OOB"),
    ("STATIC_LOOP_BARRIER_OVERFLOW", _mut_static_loop_barrier_overflow, "STATIC_LOOP_BARRIER_OVERFLOW"),
    ("BH_NOC_INVALID_ID", _mut_noc_invalid_id, "NOC_INVALID_ID"),
    ("BH_NOC0_GUARD_MISMATCH_NOC1", _mut_noc0_guard_mismatch_noc1, "BH_NOC_GUARD_WRONG_NOC"),
    ("BH_NOC1_GUARD_MISMATCH_NOC0", _mut_noc1_guard_mismatch_noc0, "BH_NOC_GUARD_WRONG_NOC"),
    ("BH_DRAM_READ_WRONG_NOC1", _mut_dram_read_wrong_noc1, "BH_DRAM_READ_WRONG_NOC"),
    ("BH_DRAM_WRITE_WRONG_NOC0", _mut_dram_write_wrong_noc0, "BH_DRAM_WRITE_WRONG_NOC"),
    ("BH_DRAM_BULK_UNALIGNED", _mut_dram_bulk_unaligned, "NOC_DRAM_BULK_UNSAFE"),
    # M2 (v0.3) mutations
    ("SUBGRID_BARRIER_EMPTY_MASK", _mut_subgrid_barrier_empty_mask, "SUBGRID_BARRIER_EMPTY_MASK"),
    ("SUBGRID_BARRIER_OOB_TILE", _mut_subgrid_barrier_oob_tile, "SUBGRID_BARRIER_OOB_TILE"),
    ("SUBGRID_BARRIER_OVERLAP_NON_MONO", _mut_subgrid_barrier_overlap_non_mono, "SUBGRID_BARRIER_SEQ_NON_MONOTONIC"),
    ("SUBGRID_BARRIER_UNBOUNDED_WAIT", _mut_subgrid_barrier_unbounded_wait, "SUBGRID_BARRIER_UNBOUNDED_WAIT"),
    ("COLLECTIVE_DAG_CYCLE", _mut_collective_dag_cycle, "COLLECTIVE_DAG_RANK_NOT_INCREASING"),
    ("COLLECTIVE_DAG_INVALID_CHANNEL", _mut_collective_dag_invalid_channel, "COLLECTIVE_DAG_INVALID_CHANNEL"),
    ("COLLECTIVE_DAG_NODE_OOB", _mut_collective_dag_node_oob, "COLLECTIVE_DAG_NODE_OOB"),
    ("COLLECTIVE_DAG_RANK_LEN_MISMATCH", _mut_collective_dag_rank_len_mismatch, "COLLECTIVE_DAG_RANK_LEN_MISMATCH"),
    ("BH_REPLAY_BUF_OVERFLOW", _mut_bh_replay_buf_overflow, "BH_REPLAY_BUF_OVERFLOW"),
    ("BH_BFP_65536_DATUM_OVERFLOW", _mut_bh_bfp_65536_datum_overflow, "BH_BFP_65536_DATUM_OVERFLOW"),
    ("BH_BFP_SUBSTRIP_NOT_MULT4", _mut_bh_bfp_substrip_not_mult4, "BH_BFP_65536_DATUM_OVERFLOW"),
    ("BH_SETADCXX_64ROW_OVERFLOW", _mut_bh_setadcxx_64row_overflow, "BH_SETADCXX_64ROW_OVERFLOW"),
    ("BH_DST_DOUBLE_BUF_OVERFLOW", _mut_bh_dst_double_buf_overflow, "BH_DST_DOUBLE_BUF_OVERFLOW"),
    ("BH_UNSUPPORTED_PACK_FMT", _mut_bh_unsupported_pack_fmt, "BH_UNSUPPORTED_PACK_FMT"),
    ("BH_SUMMA_NOC_CONFLICT", _mut_bh_summa_noc_conflict, "BH_SUMMA_NOC_CONFLICT"),
    ("SUMMA_2D_GRID_OVERFLOW", _mut_summa_2d_grid_overflow, "SUMMA_2D_GRID_OVERFLOW"),
    ("SPATIAL_HALO_EXCEEDS_NEIGHBOR", _mut_spatial_halo_exceeds_neighbor, "SPATIAL_HALO_EXCEEDS_NEIGHBOR"),
    ("SPATIAL_HALO_L1_OVERFLOW", _mut_spatial_halo_l1_overflow, "SPATIAL_HALO_L1_OVERFLOW"),
    # M3 (v0.4) mutations
    ("OVERLAY_V2_CLOBBERS_ACTIVE_SLOT", _mut_overlay_v2_clobbers_active_slot, "BH_OVERLAY_CLOBBERS_ACTIVE_SLOT"),
    ("OVERLAY_V2_INVALID_SLOT", _mut_overlay_v2_invalid_slot, "BH_OVERLAY_INVALID_SLOT"),
    ("OVERLAY_V2_SIZE_EXCEEDS_48K", _mut_overlay_v2_size_exceeds_48k, "BH_OVERLAY_SIZE_EXCEEDS_48K"),
    ("OVERLAY_V2_LOAD_EXCEEDS_SLOT", _mut_overlay_v2_load_exceeds_slot, "BH_OVERLAY_SIZE_EXCEEDS_48K"),
    ("OVERLAY_V2_MISSING_ICACHE_INV", _mut_overlay_v2_missing_icache_inv, "BH_OVERLAY_V2_MISSING_ICACHE_INV"),
    ("OVERLAY_V2_SLOTS_OVERLAP", _mut_overlay_v2_slots_overlap, "BH_OVERLAY_SLOTS_OVERLAP_OR_UNALIGNED"),
    ("OVERLAY_V2_SLOT_UNALIGNED", _mut_overlay_v2_slot_unaligned, "BH_OVERLAY_SLOTS_OVERLAP_OR_UNALIGNED"),
    ("TIER3_4ZONE_OVERLAP", _mut_tier3_4zone_overlap, "TIER3_4ZONE_OVERLAP_OR_UNALIGNED"),
    ("TIER3_4ZONE_UNALIGNED", _mut_tier3_4zone_unaligned, "TIER3_4ZONE_OVERLAP_OR_UNALIGNED"),
    ("TIER3_SPILL_WRONG_NOC", _mut_tier3_spill_wrong_noc, "TIER3_SPILL_WRONG_NOC"),
    ("TIER3_LOAD_WRONG_NOC", _mut_tier3_load_wrong_noc, "TIER3_LOAD_WRONG_NOC"),
    ("TIER3_LOAD_MISSING_GUARD", _mut_tier3_load_missing_guard, "TIER3_LOAD_MISSING_GUARD"),
    ("TIER3_LOAD_WRONG_NOC1_GUARD", _mut_tier3_load_wrong_noc1_guard, "TIER3_LOAD_MISSING_GUARD"),
    ("TIER3_DRAM_SYS1419_SMALL", _mut_tier3_dram_sys1419_small, "TIER3_DRAM_SYS1419_OR_ALIGN"),
    ("TIER3_DRAM_UNALIGNED_OFFSET", _mut_tier3_dram_unaligned_offset, "TIER3_DRAM_SYS1419_OR_ALIGN"),
    ("BFP2_INVALID_FORMAT", _mut_bfp2_invalid_format, "BH_INVALID_BFP2_FORMAT"),
    ("BFP2_STRIP_BYTES_MISMATCH", _mut_bfp2_strip_bytes_mismatch, "BH_BFP2_STRIP_BYTES_MISMATCH"),
    ("BFP2_INVALID_K_TILES", _mut_bfp2_invalid_k_tiles, "BH_BFP2_INVALID_K_TILES"),
    ("BFP2_HADAMARD_INVALID_DIM", _mut_bfp2_hadamard_invalid_dim, "BH_HADAMARD_INVALID_DIM"),
    ("BFP2_SPARSE_BLOCK_OOB", _mut_bfp2_sparse_block_oob, "BH_SPARSE_BLOCK_OOB"),
    ("BFP2_SPARSE_INDICES_DUPLICATE", _mut_bfp2_sparse_indices_duplicate, "BH_SPARSE_BLOCK_INDICES_UNSORTED_OR_DUP"),
    ("BFP2_SPARSE_INDICES_UNSORTED", _mut_bfp2_sparse_indices_unsorted, "BH_SPARSE_BLOCK_INDICES_UNSORTED_OR_DUP"),
    ("BFP2_SPARSE_INDEX_OOB", _mut_bfp2_sparse_index_oob, "BH_SPARSE_BLOCK_OOB"),
    ("BFP2_SPARSE_INDEX_LEN_MISMATCH", _mut_bfp2_sparse_index_len_mismatch, "BH_SPARSE_BLOCK_INDEX_LEN_MISMATCH"),
    # M5 (v0.5) mutations
    ("TIER3_ROW_STRIPE_WEIGHT_OVERLAP", _mut_tier3_row_stripe_weight_overlap, "TIER3_ROW_STRIPE_WEIGHT_OVERLAP"),
    ("TIER3_ROW_STRIPE_SYS1419_SMALL", _mut_tier3_row_stripe_sys1419_small, "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN"),
    ("TIER3_ROW_STRIPE_UNALIGNED_BASE", _mut_tier3_row_stripe_unaligned_base, "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN"),
    ("TIER3_ROW_STRIPE_UNALIGNED_STRIDE", _mut_tier3_row_stripe_unaligned_stride, "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN"),
    ("TIER3_ROW_STRIPE_ROW_OVERFLOW", _mut_tier3_row_stripe_row_overflow, "TIER3_ROW_STRIPE_ROW_OVERFLOW"),
    ("TIER3_ROW_STRIPE_ZERO_RPS", _mut_tier3_row_stripe_zero_rps, "TIER3_ROW_STRIPE_INVALID_DIMS"),
    ("FOCUS_S2D_ODD_SPATIAL", _mut_focus_s2d_odd_spatial, "FOCUS_S2D_INVALID_INPUT_SHAPE"),
    ("FOCUS_S2D_BAD_OUT_SPATIAL", _mut_focus_s2d_bad_out_spatial, "FOCUS_S2D_INVALID_OUTPUT_SPATIAL"),
    ("FOCUS_S2D_BAD_OUT_CHANNELS", _mut_focus_s2d_bad_out_channels, "FOCUS_S2D_OUT_CHANNELS"),
    ("CONV2D_STREAM_BAD_DILATION", _mut_conv2d_stream_bad_dilation, "CONV2D_STREAM_INVALID_PARAMS"),
    ("CONV2D_STREAM_BAD_OUT_ROWS", _mut_conv2d_stream_bad_out_rows, "CONV2D_STREAM_OUT_ROWS"),
    ("CONV2D_STREAM_BAD_HEIGHT_SHARD", _mut_conv2d_stream_bad_height_shard, "CONV2D_STREAM_INVALID_HEIGHT_SHARD"),
    ("CONV2D_STREAM_SHARD_GAP", _mut_conv2d_stream_shard_gap, "SHARD_INCOMPLETE_COVERAGE"),
    ("TIER3_POOL2D_SUB_2K_STRIDE", _mut_tier3_pool2d_sub_2k_stride, "TIER3_LAYER_ROW_STRIDE_INVALID"),
    ("TIER3_RESIZE_UNALIGNED_BASE", _mut_tier3_resize_unaligned_base, "TIER3_LAYER_DRAM_BASE_UNALIGNED"),
    ("TIER3_CONCAT_ZERO_RPS", _mut_tier3_concat_zero_rps, "TIER3_LAYER_ROWS_PER_STRIPE_INVALID"),
    ("TIER3_GATED_WEIGHT_OVERLAP", _mut_tier3_gated_weight_overlap, "TIER3_LAYER_WEIGHT_DRAM_OVERLAP"),
]


def test_baseline_schedule_accepted_by_both_engines() -> None:
    """Clean v0.1 schedule must be accepted by both Rust at-verify-rs and Python fallback."""
    assert rust_verifier_bin(auto_build=False) is not None, "Build at-verify-rs before running tests"
    spec = get_target("blackhole_p150")
    graph, base = _build_valid_fixture()

    v_rs = verify_schedule(base, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(base, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_v02_m1_valid_schedule_with_contracts_loops_and_dual_noc_accepted() -> None:
    """Valid v0.2 schedule with L1Frame, StageContracts, O(1) 10^9 StaticLoop, and Dual-NoC passes both engines."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    sched.summary["l1_frame"] = {
        "fw_end": 0x01C000,
        "arena_base": 0x030000,
        "arena_end": 0x16E000,
        "trisc_base": 0x16E000,
        "l1_end": 0x180000,
    }
    sched.summary["stage_contracts"] = [
        {"stage_idx": 0, "slot_id": 0, "cap": "CAP_APPEND_SLICE", "slice_offset": 0, "slice_len": 4096, "slot_capacity": 8192},
        {"stage_idx": 1, "slot_id": 0, "cap": "CAP_APPEND_SLICE", "slice_offset": 4096, "slice_len": 4096, "slot_capacity": 8192},
        {"stage_idx": 2, "slot_id": 0, "cap": "CAP_RO", "slice_offset": 0, "slice_len": 8192, "slot_capacity": 8192},
        {"stage_idx": 0, "slot_id": 1, "cap": "CAP_PING_PONG", "slice_offset": 0, "slice_len": 4096, "slot_capacity": 8192},
        {"stage_idx": 1, "slot_id": 2, "cap": "CAP_NONE", "slice_offset": 0, "slice_len": 0, "slot_capacity": 4096},
    ]
    sched.summary["static_loops"] = [
        {
            "loop_id": "cam_backbone",
            "trip_count": 8,
            "base_offset": 0,
            "step_stride": 4096,
            "step_bytes": 4096,
            "slot_capacity": 8 * 4096,
            "barrier_seq_start": 100,
            "barrier_seq_delta": 2,
            "ping_pong": False,
        },
        {
            "loop_id": "ode_recurrent_billion",
            "trip_count": 1_000_000_000,
            "base_offset": 0x1000,
            "step_stride": 0,
            "step_bytes": 4096,
            "slot_capacity": 0x1000 + 8192,
            "barrier_seq_start": 200,
            "barrier_seq_delta": 4,
            "ping_pong": True,
        },
    ]
    sched.noc_transfers.append(
        NoCTransfer("dram_rd_noc0_tail_safe", 0, "READ", 0, "DRAM", "L1", 0x050000, 17408, "GLOBAL_LANDED_NOC0", used_after=True)
    )
    sched.noc_transfers.append(
        NoCTransfer("dram_wr_noc1_ok", 0, "WRITE", 1, "L1", "DRAM", 0x050000, 4096, "WR_ACK", used_after=True)
    )
    sched.noc_transfers.append(
        NoCTransfer("l1_rd_noc1_ok", 0, "READ", 1, "L1", "L1", 0x050000, 256, "GLOBAL_LANDED_NOC1", used_after=True)
    )

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_python_kernel_helpers_match_m1_theorems() -> None:
    """Direct unit check on Python M1 parity helpers (L1Frame, sweep-line, StageCap, StaticLoop, SYS-1419 tail chunk)."""
    spec = get_target("blackhole_p150")
    assert check_l1_frame_valid(L1Frame(0x01C000, 0x030000, 0x16E000, 0x16E000, 0x180000), spec)
    assert not check_l1_frame_valid(L1Frame(0x030000, 0x020000, 0x16E000, 0x16E000, 0x180000), spec)

    # Sweep-line on unsorted regions
    regs = [
        L1Region("r2", 0x050000, 4096, 0, 5, "scratch"),
        L1Region("r0", 0x030000, 4096, 0, 5, "scratch"),
        L1Region("r1", 0x040000, 4096, 0, 5, "scratch"),
    ]
    assert check_regions_sweep_safe(regs, spec)
    regs.append(L1Region("r_overlap", 0x040800, 4096, 3, 6, "scratch"))
    assert not check_regions_sweep_safe(regs, spec)

    assert check_stage_contracts_safe([
        StageCap(0, 0, CAP_APPEND_SLICE, 0, 2048, 4096),
        StageCap(1, 0, CAP_APPEND_SLICE, 2048, 2048, 4096),
        StageCap(2, 0, CAP_RO, 0, 4096, 4096),
        StageCap(0, 1, CAP_PING_PONG, 0, 2048, 4096),
        StageCap(1, 2, CAP_NONE, 0, 0, 4096),
    ])
    assert check_static_loop_safe(StaticLoopSpec(10**9, 0, 0, 4096, 8192, 1, 2, True, 16))

    # SYS-1419 tail-safe 16 KiB bulk chunking: 17408 -> 14336 + 3072 (never 16384 + 1024).
    assert check_dram_bulk_chunks_safe(17408, 16384, 2048, 64)
    rest = 17408
    chunks = []
    while rest > 0:
        c = dram_tail_safe_chunk(rest, 16384, 2048)
        assert 2048 <= c <= 16384 and c % 64 == 0
        chunks.append(c)
        rest -= c
    assert chunks == [14336, 3072]


def test_v03_m2_valid_schedule_accepted_by_both_engines() -> None:
    """Valid v0.3 schedule with subgrid barriers, collective DAG, TriscStepV2, SUMMA 2D, and Spatial Halo passes both engines."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    # Disjoint row subgrids [0,1] and [2,3] concurrently share seq_id=1, followed by full-grid [0,1,2,3] at seq_id=2.
    sched.summary["subgrid_barriers"] = [
        {"barrier_id": "row0_sync", "seq_id": 1, "tile_mask": [0, 1], "bounded_wait": True},
        {"barrier_id": "row1_sync", "seq_id": 1, "tile_mask": [2, 3], "bounded_wait": True},
        {"barrier_id": "grid_sync", "seq_id": 2, "tile_mask": [0, 1, 2, 3], "bounded_wait": True},
    ]
    # Acyclic multi-channel collective DAG across NoC0, NoC1, and Credit/Sync.
    sched.summary["collective_dag"] = {
        "num_nodes": 4,
        "ranks": [0, 10, 20, 30],
        "edges": [
            {"src": 0, "dst": 1, "noc_id": COLLECTIVE_CH_NOC0},
            {"src": 1, "dst": 2, "noc_id": COLLECTIVE_CH_NOC1},
            {"src": 2, "dst": 3, "noc_id": COLLECTIVE_CH_CREDIT},
            {"src": 0, "dst": 3, "noc_id": COLLECTIVE_CH_NOC0},
        ],
    }
    # Boundary-exact TriscStepV2 specs across all 4 supported PACR formats.
    sched.summary["trisc_steps_v2"] = [
        {**_valid_trisc_v2_dict(), "step_idx": 0, "out_format": PACK_FMT_FP32},
        {**_valid_trisc_v2_dict(), "step_idx": 1, "out_format": PACK_FMT_BF16},
        {**_valid_trisc_v2_dict(), "step_idx": 2, "out_format": PACK_FMT_BFP8},
        {**_valid_trisc_v2_dict(), "step_idx": 3, "out_format": PACK_FMT_BFP4},
    ]
    sched.summary["summa_2d_plans"] = [
        {
            "layer_name": "summa_2x2",
            "p_rows": 2,
            "p_cols": 2,
            "active_tiles": 4,
            "m_blocks": 4,
            "n_blocks": 4,
            "k_blocks": 8,
            "a_mcast_noc": COLLECTIVE_CH_NOC0,
            "w_mcast_noc": COLLECTIVE_CH_NOC1,
            "l1_buf_bytes": 65536,
            "l1_budget": 131072,
        }
    ]
    sched.summary["spatial_halos"] = [
        {
            "layer_name": "conv3x3_halo",
            "h_in": 10,
            "grid_rows": 4,
            "halo_top": 1,
            "halo_bottom": 2,
            "row_bytes": 512,
            "l1_budget": 3072,
        }
    ]

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_python_kernel_helpers_match_m2_theorems() -> None:
    """Direct unit check on Python M2 parity helpers (128-bit TileMask, collective DAG, TriscStepV2, SUMMA 2D, SpatialHalo)."""
    spec = get_target("blackhole_p150")

    # 120-tile Blackhole 128-bit TileMask with 10 concurrent 12-tile row barriers sharing seq_id=1.
    active_120 = TileMask.from_active_tiles(120)
    assert active_120.is_non_empty()
    assert active_120.contains_tile(0) and active_120.contains_tile(63)
    assert active_120.contains_tile(64) and active_120.contains_tile(119)
    assert not active_120.contains_tile(120)

    row_barriers = []
    for r in range(10):
        m = TileMask.empty()
        for c in range(12):
            m = m.union(TileMask.from_tile(r * 12 + c))
        row_barriers.append(SubgridBarrier(seq_id=1, mask=m, bounded_wait=True))
    row_barriers.append(SubgridBarrier(seq_id=2, mask=active_120, bounded_wait=True))
    assert check_subgrid_barriers_safe(row_barriers, active_120, True)
    assert not check_subgrid_barriers_safe(
        [SubgridBarrier(1, TileMask.from_tile(120), True)],
        active_120,
        True,
    )

    # Collective DAG O(|E|) topological rank certificate.
    assert check_collective_dag_acyclic(
        3,
        [1, 2, 3],
        [CollectiveEdge(0, 1, COLLECTIVE_CH_NOC0), CollectiveEdge(1, 2, COLLECTIVE_CH_NOC1)],
    )
    assert not check_collective_dag_acyclic(
        3,
        [1, 2, 3],
        [CollectiveEdge(0, 1, 0), CollectiveEdge(1, 2, 1), CollectiveEdge(2, 0, 2)],
    )

    # TriscStepV2 Blackhole limits.
    ok_step = TriscStepV2(4, 4, 4, 32, 256, 64, True, 256, 256, PACK_FMT_BF16, True, True)
    assert check_trisc_step_v2_safe(spec, ok_step)
    assert not check_trisc_step_v2_safe(spec, TriscStepV2(4, 4, 4, 33, 256, 64, True, 256, 256, PACK_FMT_BF16, True, True))
    assert not check_trisc_step_v2_safe(spec, TriscStepV2(4, 4, 4, 32, 260, 64, True, 256, 256, PACK_FMT_BF16, True, True))
    assert not check_trisc_step_v2_safe(spec, TriscStepV2(4, 4, 4, 32, 256, 72, True, 256, 256, PACK_FMT_BF16, True, True))
    assert not check_trisc_step_v2_safe(spec, TriscStepV2(4, 4, 4, 32, 256, 64, True, 257, 256, PACK_FMT_BF16, True, True))
    assert not check_trisc_step_v2_safe(spec, TriscStepV2(4, 4, 4, 32, 256, 64, True, 256, 256, 3, True, True))

    # SUMMA 2D and Spatial Halo 2D.
    assert check_summa_2d_safe(Summa2DSpec(10, 12, 120, 4, 8, 16, 0, 1, 65536, 131072))
    assert not check_summa_2d_safe(Summa2DSpec(10, 12, 120, 4, 8, 16, 0, 0, 65536, 131072))
    assert check_spatial_halo_safe(SpatialHaloSpec(10, 4, 1, 2, 512, 3072))
    assert not check_spatial_halo_safe(SpatialHaloSpec(10, 4, 3, 1, 512, 65536))


def test_barrier_json_optional_tile_mask_subgrid_parity(tmp_path) -> None:
    """Optional tile_mask on BarrierJson routes to subgrid barrier verification in both Rust CLI and Python."""
    import json
    import subprocess
    from pathlib import Path

    spec = get_target("blackhole_p150")
    _, base = _build_valid_fixture()
    bin_path = rust_verifier_bin(auto_build=False)
    assert bin_path is not None
    spec_path = Path(__file__).resolve().parent.parent / "targets" / "blackhole_p150" / "spec.json"

    # Case 1: Disjoint tile_mask entries in schedule.barriers sharing seq_id=1 must be ACCEPTED.
    d_ok = base.to_dict()
    d_ok["barriers"].append(
        {
            "barrier_id": "sg_row0",
            "step_idx": 0,
            "seq_id": 1,
            "participating_tiles": [0, 1],
            "depends_on_barriers": [],
            "bounded_wait": True,
            "tile_mask": [0, 1],
        }
    )
    d_ok["barriers"].append(
        {
            "barrier_id": "sg_row1",
            "step_idx": 0,
            "seq_id": 1,
            "participating_tiles": [2, 3],
            "depends_on_barriers": [],
            "bounded_wait": True,
            "tile_mask": [2, 3],
        }
    )
    ok_path = tmp_path / "ok_subgrid.atschedule.json"
    ok_path.write_text(json.dumps(d_ok), encoding="utf-8")
    res_ok = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(ok_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_ok = json.loads(res_ok.stdout)
    assert res_ok.returncode == 0 and data_ok["accepted"], res_ok.stdout

    # Verify identical Python behavior when tile_mask attribute is attached on SyncBarrier.
    s_ok = copy.deepcopy(base)
    b0 = SyncBarrier("sg_row0", 0, 1, [0, 1])
    b1 = SyncBarrier("sg_row1", 0, 1, [2, 3])
    setattr(b0, "tile_mask", [0, 1])
    setattr(b1, "tile_mask", [2, 3])
    s_ok.barriers.extend([b0, b1])
    v_py_ok = verify_schedule_python(s_ok, spec)
    assert v_py_ok.accepted, v_py_ok.summary()

    # Case 2: Overlapping tile_mask entries sharing seq_id=1 must be REJECTED with SUBGRID_BARRIER_SEQ_NON_MONOTONIC.
    d_bad = copy.deepcopy(d_ok)
    d_bad["barriers"][-1]["tile_mask"] = [1, 2]
    bad_path = tmp_path / "bad_subgrid.atschedule.json"
    bad_path.write_text(json.dumps(d_bad), encoding="utf-8")
    res_bad = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(bad_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_bad = json.loads(res_bad.stdout)
    assert res_bad.returncode != 0 and not data_bad["accepted"]
    assert "SUBGRID_BARRIER_SEQ_NON_MONOTONIC" in {v["rule"] for v in data_bad["violations"]}

    s_bad = copy.deepcopy(s_ok)
    setattr(s_bad.barriers[-1], "tile_mask", [1, 2])
    v_py_bad = verify_schedule_python(s_bad, spec)
    assert not v_py_bad.accepted
    assert "SUBGRID_BARRIER_SEQ_NON_MONOTONIC" in {v.rule for v in v_py_bad.violations}


def test_v04_m3_valid_schedule_accepted_by_both_engines() -> None:
    """Valid v0.4 schedule with OverlayOpV2, Tier3ActivationSpec, and Bfp2SparseSpec passes both engines."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    sched.summary["overlays_v2"] = [
        {**_valid_overlay_v2_dict(), "step_idx": 0, "slot_idx": 0, "prev_executing_slot": 255, "load_bytes": 49152},
        {**_valid_overlay_v2_dict(), "step_idx": 1, "slot_idx": 1, "prev_executing_slot": 0, "load_bytes": 24576},
        {**_valid_overlay_v2_dict(), "step_idx": 2, "slot_idx": 0, "prev_executing_slot": 1, "load_bytes": 49152},
    ]
    sched.summary["tier3_activations"] = [
        _valid_tier3_dict(),
        {**_valid_tier3_dict(), "tensor_name": "act_stage2", "load_guard_kind": "GLOBAL_LANDED", "dram_offset": 16448},
    ]
    sched.summary["bfp2_sparse_specs"] = [
        _valid_bfp2_sparse_dict(),
        {
            "layer_name": "proj_bfp2_no_h16",
            "weight_fmt": "BFP2",
            "total_blocks": 8,
            "active_blocks": 0,
            "hadamard_block_dim": 0,
            "strip_bytes": 8 * 80,
            "k_tiles": 8,
            "block_indices": [],
        },
        {
            "layer_name": "proj_bfp4_h16",
            "weight_fmt": "BFP4",
            "total_blocks": 32,
            "active_blocks": 16,
            "hadamard_block_dim": 16,
            "strip_bytes": 16 * 144,
            "k_tiles": 16,
        },
    ]

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_v04_top_level_json_fields_parity(tmp_path) -> None:
    """Top-level JSON overlays_v2, tier3_activations, and bfp2_sparse_specs match Rust CLI and Python."""
    import json
    import subprocess
    from pathlib import Path

    spec = get_target("blackhole_p150")
    _, base = _build_valid_fixture()
    bin_path = rust_verifier_bin(auto_build=False)
    assert bin_path is not None
    spec_path = Path(__file__).resolve().parent.parent / "targets" / "blackhole_p150" / "spec.json"

    d_ok = base.to_dict()
    d_ok["overlays_v2"] = [_valid_overlay_v2_dict()]
    d_ok["tier3_activations"] = [_valid_tier3_dict()]
    d_ok["bfp2_sparse_specs"] = [_valid_bfp2_sparse_dict()]
    ok_path = tmp_path / "ok_v04_toplevel.atschedule.json"
    ok_path.write_text(json.dumps(d_ok), encoding="utf-8")
    res_ok = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(ok_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_ok = json.loads(res_ok.stdout)
    assert res_ok.returncode == 0 and data_ok["accepted"], res_ok.stdout

    # Mutate top-level overlay to clobber active slot and verify rejection.
    d_bad = copy.deepcopy(d_ok)
    d_bad["overlays_v2"][0]["prev_executing_slot"] = d_bad["overlays_v2"][0]["slot_idx"]
    bad_path = tmp_path / "bad_v04_toplevel.atschedule.json"
    bad_path.write_text(json.dumps(d_bad), encoding="utf-8")
    res_bad = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(bad_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_bad = json.loads(res_bad.stdout)
    assert res_bad.returncode != 0 and not data_bad["accepted"]
    assert "BH_OVERLAY_CLOBBERS_ACTIVE_SLOT" in {v["rule"] for v in data_bad["violations"]}

    # Python parity when attached as top-level attributes on ATSchedule.
    s_ok = copy.deepcopy(base)
    setattr(s_ok, "overlays_v2", [_valid_overlay_v2_dict()])
    setattr(s_ok, "tier3_activations", [_valid_tier3_dict()])
    setattr(s_ok, "bfp2_sparse_specs", [_valid_bfp2_sparse_dict()])
    assert verify_schedule_python(s_ok, spec).accepted

    setattr(s_ok, "overlays_v2", [{**_valid_overlay_v2_dict(), "prev_executing_slot": 1}])
    v_py_bad = verify_schedule_python(s_ok, spec)
    assert not v_py_bad.accepted
    assert "BH_OVERLAY_CLOBBERS_ACTIVE_SLOT" in {v.rule for v in v_py_bad.violations}


def test_python_kernel_helpers_match_m3_theorems() -> None:
    """Direct unit check on Python M3 parity helpers (OverlayOpV2, Tier3ActivationSpec, Bfp2SparseSpec)."""
    spec = get_target("blackhole_p150")

    ov_ok = OverlayOpV2(0, 1, 0x030000, 0x03C000, 49152, 49152, True, 0x180000)
    assert check_overlay_op_v2_safe(spec, ov_ok)
    assert not check_overlay_op_v2_safe(spec, OverlayOpV2(0, 0, 0x030000, 0x03C000, 49152, 49152, True, 0x180000))
    assert not check_overlay_op_v2_safe(spec, OverlayOpV2(0, 1, 0x030000, 0x03C000, 49152, 49153, True, 0x180000))
    assert not check_overlay_op_v2_safe(spec, OverlayOpV2(0, 1, 0x030000, 0x03C000, 49152, 49152, False, 0x180000))

    t3_ok = Tier3ActivationSpec(
        0x030000, 0x16E000,
        0x030000, 0x080000,
        0x080000, 0x0A0000,
        0x0A0000, 0x15E000,
        0x15E000, 0x16E000,
        1, 0, GUARD_GLOBAL_LANDED_NOC0,
        16384, 64, 2048, 64, 16,
    )
    assert check_tier3_4zone_valid(spec, t3_ok)
    assert check_tier3_activation_safe(spec, t3_ok)
    assert check_tier3_activation_safe(
        spec,
        Tier3ActivationSpec(
            0x030000, 0x16E000, 0x030000, 0x080000, 0x080000, 0x0A0000,
            0x0A0000, 0x15E000, 0x15E000, 0x16E000,
            1, 0, GUARD_GLOBAL_LANDED, 2048, 0, 2048, 64, 16,
        ),
    )
    assert not check_tier3_activation_safe(
        spec,
        Tier3ActivationSpec(
            0x030000, 0x16E000, 0x030000, 0x080000, 0x080000, 0x0A0000,
            0x0A0000, 0x15E000, 0x15E000, 0x16E000,
            1, 0, GUARD_OUTSTANDING_ID, 2048, 0, 2048, 64, 16,
        ),
    )
    assert not check_tier3_activation_safe(
        spec,
        Tier3ActivationSpec(
            0x030000, 0x16E000, 0x030000, 0x080000, 0x080000, 0x0A0000,
            0x0A0000, 0x15E000, 0x15E000, 0x16E000,
            1, 0, GUARD_GLOBAL_LANDED_NOC1, 2048, 0, 2048, 64, 16,
        ),
    )

    assert bfp2_weight_format_valid(PACK_FMT_BF16)
    assert bfp2_weight_format_valid(PACK_FMT_BFP8)
    assert bfp2_weight_format_valid(PACK_FMT_BFP4)
    assert bfp2_weight_format_valid(PACK_FMT_BFP2)
    assert not bfp2_weight_format_valid(PACK_FMT_FP32)
    assert check_bfp2_sparse_safe(Bfp2SparseSpec(PACK_FMT_BFP2, 16, 4, 16, 16 * 80, 16))
    assert not check_bfp2_sparse_safe(Bfp2SparseSpec(PACK_FMT_BFP2, 16, 4, 16, 16 * 80 + 1, 16))
    assert not check_bfp2_sparse_safe(Bfp2SparseSpec(PACK_FMT_BFP2, 16, 4, 32, 16 * 80, 16))
    assert check_sparse_block_indices_safe(16, 4, [0, 3, 7, 15])
    assert not check_sparse_block_indices_safe(16, 4, [0, 3, 3, 15])
    assert not check_sparse_block_indices_safe(16, 4, [0, 7, 3, 15])
    assert not check_sparse_block_indices_safe(16, 4, [0, 3, 7, 16])


def test_four_zone_l1_planner_knapsack_and_verifier_acceptance() -> None:
    """4-Zone L1 planner solves 0/1 knapsack cleanly and emits Stage-4-accepted l1_frame + tier3_activations."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    # Exact Blackhole 1,272 KiB arena = 1,302,528 B.
    # Reserve 320 KiB transient, 128 KiB handoff/KV, 64 KiB prefetch ring -> 760 KiB = 778,240 B for Zone 3.
    # Classic 0/1 knapsack trap: item A (460 KiB, val 465) has highest density (1.011),
    # while B (380 KiB, val 380) + C (380 KiB, val 380) fit exactly (760 KiB) with total value 760 > 465!
    cands = [
        PinnedWeightCandidate("w_high_density_trap", 460 * 1024, 465.0),
        PinnedWeightCandidate("w_opt_b", 380 * 1024, 380.0),
        PinnedWeightCandidate("w_opt_c", 380 * 1024, 380.0),
        PinnedWeightCandidate("w_too_big", 900 * 1024, 9999.0),
    ]
    layout = plan_four_zone_l1(
        spec=spec,
        transient_bytes=320 * 1024,
        handoff_kv_bytes=128 * 1024,
        prefetch_ring_bytes=64 * 1024,
        pinned_weight_candidates=cands,
    )

    assert layout.arena_base == 0x030000
    assert layout.arena_end == 0x16E000
    assert (layout.arena_end - layout.arena_base) == 1272 * 1024
    assert layout.zone1_transient == (0x030000, 0x080000)
    assert layout.zone2_handoff_kv == (0x080000, 0x0A0000)
    assert layout.zone4_prefetch_ring == (0x15E000, 0x16E000)
    assert layout.z1_end <= layout.z2_base and layout.z2_end <= layout.z3_base
    assert layout.z3_end <= layout.z4_base and layout.z4_end <= layout.arena_end
    assert set(layout.pinned_weight_names) == {"w_opt_b", "w_opt_c"}
    assert set(layout.spilled_weight_names) == {"w_high_density_trap", "w_too_big"}
    assert layout.pinned_total_value == pytest.approx(760.0)
    assert layout.free_headroom_bytes == 0

    sched.summary["l1_frame"] = layout.l1_frame
    sched.summary["tier3_activations"] = layout.tier3_activations
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    with pytest.raises(MemoryError):
        plan_four_zone_l1(spec, 900 * 1024, 300 * 1024, 200 * 1024, [])


def test_tier3_activation_streaming_belady_eviction_and_verifier_acceptance() -> None:
    """Belady/farthest-next-use Tier-3 streaming spills farthest tensor across 8 DRAM channels and passes Stage 4."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    # Tensors A and B born at step 0; C born at step 1 overflows 200 KiB budget.
    # A's next use (step 5) is farther than B's next use (step 2), so Belady evicts A only!
    tensors = {
        "act_far": 100 * 1024,
        "act_near": 100 * 1024,
        "act_mid": 100 * 1024,
    }
    live_intervals = {
        "act_far": (0, 5),
        "act_near": (0, 2),
        "act_mid": (1, 2),
    }
    plan = plan_tier3_activation_streaming(
        tensors=tensors,
        live_intervals=live_intervals,
        l1_transient_budget=200 * 1024,
        spec=spec,
        dram_base_offset=4096,
    )
    assert plan.peak_l1_bytes_before == 300 * 1024
    assert plan.peak_l1_bytes_after == 200 * 1024
    assert plan.fits_budget
    assert [sp.tensor_name for sp in plan.spills] == ["act_far"]
    sp0 = plan.spills[0]
    assert sp0.spill_noc_id == 1 and sp0.load_noc_id == 0
    assert sp0.load_guard_kind == "GLOBAL_LANDED_NOC0"
    assert sp0.dram_bytes >= 2048 and sp0.dram_bytes % 64 == 0 and sp0.dram_offset % 64 == 0
    assert sp0.spill_step == 1 and sp0.prefetch_step == 4 and sp0.consume_step == 5

    # Verify balanced 8-channel GDDR6 striping across 8 spilled long-lived skip tensors.
    many_tensors = {f"skip_{i}": 64 * 1024 for i in range(10)}
    many_intervals = {f"skip_{i}": (i, 20 + i) for i in range(10)}
    plan8 = plan_tier3_activation_streaming(
        tensors=many_tensors,
        live_intervals=many_intervals,
        l1_transient_budget=128 * 1024,
        spec=spec,
        dram_base_offset=0,
    )
    assert len(plan8.spills) >= 8
    assert all(ch_b > 0 for ch_b in plan8.dram_channel_bytes)
    assert len(plan8.dram_channel_bytes) == spec.memory.dram_channels

    sched.summary["tier3_activations"] = plan8.tier3_activation_specs
    sched.noc_transfers.extend(plan8.noc_transfers)
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    # Zero spills when everything fits within budget.
    no_spill = plan_tier3_activation_streaming(
        tensors={"a": 32 * 1024, "b": 32 * 1024},
        live_intervals={"a": (0, 2), "b": (1, 3)},
        l1_transient_budget=128 * 1024,
        spec=spec,
    )
    assert no_spill.spills == [] and no_spill.total_dram_spill_bytes == 0 and no_spill.fits_budget


def test_double_buffered_overlays_planner_and_verifier_acceptance() -> None:
    """48 KiB double-buffered ping-pong overlay planner alternates slots, sets RISCV_IC_INVALIDATE, and passes Stage 4."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    ov_plan = plan_double_buffered_overlays(
        kernel_blobs_bytes=[12000, 49152, 24576, 36000, 49152],
        spec=spec,
        slot_base_addr=0x030000,
    )
    assert ov_plan.slot_bytes == 49152
    assert ov_plan.slot0_addr == 0x030000
    assert ov_plan.slot1_addr == 0x030000 + 49152
    assert ov_plan.total_reserved_bytes == 2 * 49152
    assert len(ov_plan.overlays_v2) == 5
    for step, ov in enumerate(ov_plan.overlays_v2):
        assert ov["slot_idx"] == step % 2
        assert ov["slot_idx"] != ov["prev_executing_slot"]
        assert ov["emits_icache_invalidate"] is True
        assert 0 < ov["load_bytes"] <= 49152

    sched.summary["overlays_v2"] = ov_plan.overlays_v2
    sched.overlay_loads.extend(ov_plan.overlay_loads)
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    with pytest.raises(ValueError):
        plan_double_buffered_overlays([49153], spec, slot_base_addr=0x030000)
    with pytest.raises(ValueError):
        plan_double_buffered_overlays([4096], spec, slot_base_addr=0x030004)
    with pytest.raises(ValueError):
        plan_double_buffered_overlays([4096], spec, slot_base_addr=0x000010)


def test_v05_m5_valid_tier3_stream_ops_and_row_stripes_accepted() -> None:
    """Valid v0.5 schedule with FOCUS_S2D, CONV2D_STREAM, Tier-3 DRAM ops, and Tier3RowStripeSpec passes both engines."""
    spec = get_target("blackhole_p150")
    graph, sched = _build_valid_fixture()

    sched.summary["weight_dram_end"] = 0x0010_0000
    sched.summary["tier3_row_stripes"] = [
        _valid_tier3_row_stripe_dict(),
        {
            "tensor_name": "act_packed_small_rows",
            "h_rows": 20,
            "row_bytes": 256,
            "rows_per_stripe": 8,
            "row_stride": 2048,
            "dram_base": 0x0028_0000,
            "weight_dram_end": 0x0010_0000,
            "dram_min_req": 2048,
            "dram_align": 64,
            "active_tiles": 4,
        },
    ]
    sched.layers.extend(
        [
            _make_focus_s2d_layer(step_idx=10),
            _make_conv2d_stream_layer(
                active_tiles=sched.active_tiles,
                step_idx=11,
                res_in_dram=True,
                res_dram_base=0x002C_0000,
                res_dram_row_stride=4096,
                res_dram_rows_per_stripe=2,
            ),
            _make_focus_s2d_layer(
                step_idx=12,
                name="step_pool2d_t3_ok",
                op_kind="POOL2D",
                im2col_kh=5,
                im2col_kw=5,
                im2col_sh=1,
                im2col_sw=1,
                im2col_h_in=8,
                im2col_w_in=8,
                im2col_h_out=8,
                im2col_w_out=8,
                im2col_c_in=16,
                m_logical=64,
                n_logical=16,
            ),
            _make_focus_s2d_layer(
                step_idx=13,
                name="step_resize_t3_ok",
                op_kind="RESIZE",
                im2col_h_in=8,
                im2col_w_in=8,
                im2col_h_out=16,
                im2col_w_out=16,
                im2col_c_in=16,
                m_logical=256,
                n_logical=16,
            ),
            _make_focus_s2d_layer(
                step_idx=14,
                name="step_concat_t3_ok",
                op_kind="CONCAT_C",
                concat_c0=16,
                concat_c1=16,
                n_logical=32,
                src1_l1_addr=0,
                src1_in_dram=True,
                src1_dram_base=0x0030_0000,
                src1_dram_row_stride=2048,
                src1_dram_rows_per_stripe=4,
            ),
            _make_focus_s2d_layer(
                step_idx=15,
                name="step_gated_t3_ok",
                op_kind="GATED_ACT",
                src1_l1_addr=0,
                src1_in_dram=True,
                src1_dram_base=0x0034_0000,
                src1_dram_row_stride=2048,
                src1_dram_rows_per_stripe=4,
            ),
        ]
    )

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


def test_v05_top_level_tier3_row_stripes_parity(tmp_path) -> None:
    """Top-level JSON tier3_row_stripes matches between Rust CLI and Python fallback."""
    import json
    import subprocess
    from pathlib import Path

    spec = get_target("blackhole_p150")
    _, base = _build_valid_fixture()
    bin_path = rust_verifier_bin(auto_build=False)
    assert bin_path is not None
    spec_path = Path(__file__).resolve().parent.parent / "targets" / "blackhole_p150" / "spec.json"

    d_ok = base.to_dict()
    d_ok["tier3_row_stripes"] = [_valid_tier3_row_stripe_dict()]
    ok_path = tmp_path / "ok_v05_toplevel.atschedule.json"
    ok_path.write_text(json.dumps(d_ok), encoding="utf-8")
    res_ok = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(ok_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_ok = json.loads(res_ok.stdout)
    assert res_ok.returncode == 0 and data_ok["accepted"], res_ok.stdout

    d_bad = copy.deepcopy(d_ok)
    d_bad["tier3_row_stripes"][0]["dram_base"] = 0x0008_0000
    bad_path = tmp_path / "bad_v05_toplevel.atschedule.json"
    bad_path.write_text(json.dumps(d_bad), encoding="utf-8")
    res_bad = subprocess.run(
        [str(bin_path), "--spec", str(spec_path), "--schedule", str(bad_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    data_bad = json.loads(res_bad.stdout)
    assert res_bad.returncode != 0 and not data_bad["accepted"]
    assert "TIER3_ROW_STRIPE_WEIGHT_OVERLAP" in {v["rule"] for v in data_bad["violations"]}

    s_ok = copy.deepcopy(base)
    setattr(s_ok, "tier3_row_stripes", [_valid_tier3_row_stripe_dict()])
    assert verify_schedule_python(s_ok, spec).accepted

    setattr(s_ok, "tier3_row_stripes", [{**_valid_tier3_row_stripe_dict(), "dram_base": 0x0008_0000}])
    v_py_bad = verify_schedule_python(s_ok, spec)
    assert not v_py_bad.accepted
    assert "TIER3_ROW_STRIPE_WEIGHT_OVERLAP" in {v.rule for v in v_py_bad.violations}


def test_python_kernel_helpers_match_m5_theorems() -> None:
    """Direct unit check on Python M5 Tier3RowStripeSpec helpers, injectivity, and tile partition."""
    spec = get_target("blackhole_p150")
    ok = Tier3RowStripeSpec(320, 20480, 1, 20480, 0x0100_0000, 0x0080_0000, 2048, 64, 120)
    assert ceil_div_pos(320, 1) == 320
    assert tier3_num_stripes(ok) == 320
    assert tier3_per_ch_stripes(ok) == 40
    assert check_tier3_row_stripe_safe(ok)
    assert check_tier3_row_stripe_for_spec(spec, ok)

    # Verify exact tile partition [s0(t), s1(t)) disjointness and completeness across all 120 tiles.
    total = tier3_num_stripes(ok)
    p = ok.active_tiles
    seen = []
    for t in range(p):
        s0 = (t * total) // p
        s1 = ((t + 1) * total) // p
        seen.extend(range(s0, s1))
    assert seen == list(range(total))

    # Verify 8-channel stripe address injectivity and weight disjointness.
    ch_ranges = {}
    for st in range(total):
        ch = st % 8
        addr = ok.dram_base + (st // 8) * ok.row_stride
        assert addr >= ok.weight_dram_end and (addr % 64) == 0
        for lo, hi in ch_ranges.setdefault(ch, []):
            assert hi <= addr or (addr + ok.row_stride) <= lo
        ch_ranges[ch].append((addr, addr + ok.row_stride))

    # Reject weight overlap, sub-2KiB stride, row overflow, unaligned base/stride, tile overflow.
    assert not check_tier3_row_stripe_for_spec(spec, Tier3RowStripeSpec(320, 20480, 1, 20480, 0x007F_FFC0, 0x0080_0000, 2048, 64, 120))
    assert not check_tier3_row_stripe_for_spec(spec, Tier3RowStripeSpec(320, 512, 1, 1024, 0x0100_0000, 0x0080_0000, 2048, 64, 120))
    assert not check_tier3_row_stripe_for_spec(spec, Tier3RowStripeSpec(320, 20480, 2, 20480, 0x0100_0000, 0x0080_0000, 2048, 64, 120))
    assert not check_tier3_row_stripe_for_spec(spec, Tier3RowStripeSpec(320, 20480, 1, 20480, 0x0100_0020, 0x0080_0000, 2048, 64, 120))
    assert not check_tier3_row_stripe_for_spec(spec, Tier3RowStripeSpec(320, 20480, 1, 20480, 0x0100_0000, 0x0080_0000, 2048, 64, 121))


@pytest.mark.parametrize("name,mut_fn,expected_rule", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_planted_bug_rejected(
    name: str,
    mut_fn: Callable[[ATSchedule], None],
    expected_rule: Optional[str],
) -> None:
    """Every planted Blackhole bug must be rejected by both Rust and Python verifiers with matching rule."""
    spec = get_target("blackhole_p150")
    graph, base = _build_valid_fixture()
    mutated = copy.deepcopy(base)
    mut_fn(mutated)

    v_rs = verify_schedule(mutated, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(mutated, spec, graph)
    assert not v_rs.accepted, f"Rust at-verify-rs falsely accepted {name}"
    assert not v_py.accepted, f"Python fallback falsely accepted {name}"
    rs_rules = {v.rule for v in v_rs.violations}
    py_rules = {v.rule for v in v_py.violations}
    assert rs_rules == py_rules, f"Rust/Python rule parity mismatch for {name}: rs={rs_rules} py={py_rules}"
    if expected_rule is not None:
        assert expected_rule in rs_rules, f"Rust missing expected rule {expected_rule} for {name}: {rs_rules}"
        assert expected_rule in py_rules, f"Python missing expected rule {expected_rule} for {name}: {py_rules}"
