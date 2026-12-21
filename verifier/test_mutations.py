# SPDX-License-Identifier: Apache-2.0
"""Planted-Bug Mutation Test Suite for Stage 4 AT-Verify.

Injects 22 distinct Blackhole p150 hardware, memory, race, deadlock, and tensor
sharding faults into a valid schedule and confirms AT-Verify catches 100% of them.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Callable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import ATSchedule, L1Region, NoCTransfer, OverlayLoad, SyncBarrier
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule


def _make_sample_graph_and_schedule() -> Tuple[ATGraph, ATSchedule]:
    spec = get_target("blackhole_p150")
    g = ATGraph(
        model_name="mutation_fixture",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 128]),
            "n0": TensorDesc("n0", [1, 128]),
            "h0": TensorDesc("h0", [1, 256]),
            "a0": TensorDesc("a0", [1, 256]),
            "h1": TensorDesc("h1", [1, 256]),
            "r1": TensorDesc("r1", [1, 256]),
            "y": TensorDesc("y", [1, 64]),
        },
        nodes=[
            OpNode("n0", "LayerNorm", ["x"], ["n0"], attrs={"eps": 1e-5, "affine_folded": True}),
            OpNode("l0", "Linear", ["n0"], ["h0"], params={"weight": "w0", "bias": "b0"}),
            OpNode("g0", "GELU", ["h0"], ["a0"]),
            OpNode("l1", "Linear", ["a0"], ["h1"], params={"weight": "w1", "bias": "b1"}),
            OpNode("add1", "Add", ["h1", "a0"], ["r1"]),
            OpNode("l2", "Linear", ["r1"], ["y"], params={"weight": "w2", "bias": "b2"}),
        ],
    )
    sched = schedule_graph(g, spec, max_tiles=4)
    return g, sched


def _mutations() -> List[Tuple[str, str, Callable[[ATSchedule], None]]]:
    muts: List[Tuple[str, str, Callable[[ATSchedule], None]]] = []

    # --- Level 1: Memory & DRAM safety ---
    def m01_l1_overlap(s: ATSchedule) -> None:
        s.l1_regions.append(L1Region("evil_overlap", s.l1_regions[-1].addr, 64, -1, -1, "scratch"))

    def m02_l1_oob(s: ATSchedule) -> None:
        s.l1_regions.append(L1Region("evil_oob", 0x17FFF0, 64, -1, -1, "scratch"))

    def m03_l1_unaligned(s: ATSchedule) -> None:
        s.l1_regions.append(L1Region("evil_align", 0x070004, 64, 0, 0, "scratch"))

    def m04_arc_scratch_clobber(s: ATSchedule) -> None:
        s.l1_regions.append(L1Region("evil_arc", 0x10, 16, 0, 0, "scratch"))

    def m05_inplace_clobber(s: ATSchedule) -> None:
        s.layers[0].output_l1_addr = s.layers[0].input_l1_addr

    def m06_residual_clobber(s: ATSchedule) -> None:
        s.layers[1].residual_l1_addr = s.layers[1].output_l1_addr

    def m07_pin_oob(s: ATSchedule) -> None:
        s.layers[0].shards[0].pin_l1_addr = 0x170000

    def m08_dram_sys1419_shard(s: ATSchedule) -> None:
        s.layers[0].l1_pinned = False
        s.layers[0].shards[0].dram_bytes = 512

    def m09_dram_sys1419_noc(s: ATSchedule) -> None:
        s.noc_transfers.append(
            NoCTransfer("bad_dram_tx", 0, "READ", 0, "DRAM", "L1", 0x30000, 1024, "GLOBAL_LANDED")
        )

    def m10_batch_not_one(s: ATSchedule) -> None:
        s.batch_size = 4

    def m11_active_tiles_oob(s: ATSchedule) -> None:
        s.active_tiles = 121

    # --- Level 2: Blackhole silicon hazards & protocol ---
    def m12_bh_read_race_outstanding_only(s: ATSchedule) -> None:
        s.noc_transfers.append(
            NoCTransfer("race_read", 0, "READ", 0, "DRAM", "L1", 0x30000, 4096, "OUTSTANDING_ID")
        )

    def m13_bh_read_race_none(s: ATSchedule) -> None:
        s.noc_transfers.append(
            NoCTransfer("unguarded_read", 0, "READ", 0, "L1", "L1", 0x30000, 256, "NONE")
        )

    def m14_overlay_missing_icache_inv(s: ATSchedule) -> None:
        s.overlay_loads.append(OverlayLoad(step_idx=1, slot_addr=0x010000, size_bytes=49152, emits_icache_invalidate=False))

    def m15_trisc_trip_mismatch(s: ATSchedule) -> None:
        s.trisc_dispatches[0].trisc2_trips += 1

    def m16_cb_dual_producer(s: ATSchedule) -> None:
        s.trisc_dispatches[0].cb_producers["cb_src_a_w"] = "BRISC+TRISC0"

    def m17_unacked_linked_mcast(s: ATSchedule) -> None:
        s.noc_transfers.append(
            NoCTransfer("bad_mcast", 0, "MCAST", 0, "L1", "L1", 0x30000, 256, "WR_ACK", linked_mcast=True, acked_mcast=False)
        )

    def m18_unbounded_wait(s: ATSchedule) -> None:
        s.trisc_dispatches[0].bounded_wait = False

    # --- Level 3: Cross-tile deadlock freedom ---
    def m19_barrier_non_monotonic(s: ATSchedule) -> None:
        s.barriers[1].seq_id = s.barriers[0].seq_id

    def m20_barrier_missing_tile(s: ATSchedule) -> None:
        s.barriers[0].participating_tiles.pop()

    def m21_barrier_cycle(s: ATSchedule) -> None:
        s.barriers[0].depends_on_barriers.append(s.barriers[-1].barrier_id)

    # --- Level 4: Logical tensor semantic equivalence ---
    def m22_shard_gap(s: ATSchedule) -> None:
        s.layers[0].shards[1].strip_count -= 1
        s.layers[0].shards[1].n_count -= 16

    def m23_missing_graph_op(s: ATSchedule) -> None:
        s.layers[0].source_op_ids.pop()

    muts.extend([
        ("M01_l1_overlap", "L1_REGION_OVERLAP", m01_l1_overlap),
        ("M02_l1_oob", "L1_OUT_OF_BOUNDS", m02_l1_oob),
        ("M03_l1_unaligned", "L1_UNALIGNED", m03_l1_unaligned),
        ("M04_arc_scratch", "L1_ARC_SCRATCH_CLOBBER", m04_arc_scratch_clobber),
        ("M05_inplace_clobber", "LAYER_INPLACE_CLOBBER", m05_inplace_clobber),
        ("M06_residual_clobber", "LAYER_RESIDUAL_CLOBBER", m06_residual_clobber),
        ("M07_pin_oob", "PIN_WEIGHT_OUT_OF_BOUNDS", m07_pin_oob),
        ("M08_dram_sys1419_shard", "DRAM_SYS1419_MIN_SIZE", m08_dram_sys1419_shard),
        ("M09_dram_sys1419_noc", "NOC_DRAM_SYS1419", m09_dram_sys1419_noc),
        ("M10_batch_not_one", "BATCH_NOT_ONE", m10_batch_not_one),
        ("M11_active_tiles_oob", "ACTIVE_TILES_OUT_OF_RANGE", m11_active_tiles_oob),
        ("M12_bh_read_race_id", "BH_NOC_READ_LANDING_RACE", m12_bh_read_race_outstanding_only),
        ("M13_bh_read_race_none", "BH_NOC_READ_LANDING_RACE", m13_bh_read_race_none),
        ("M14_overlay_no_icache", "BH_OVERLAY_MISSING_ICACHE_INV", m14_overlay_missing_icache_inv),
        ("M15_trisc_trip_mismatch", "TRISC_TRIP_MISMATCH", m15_trisc_trip_mismatch),
        ("M16_cb_dual_producer", "CB_MULTIPLE_PRODUCERS", m16_cb_dual_producer),
        ("M17_linked_mcast", "BH_UNACKED_OR_LINKED_MCAST", m17_unacked_linked_mcast),
        ("M18_unbounded_wait", "UNBOUNDED_TRISC_WAIT", m18_unbounded_wait),
        ("M19_barrier_non_mono", "BARRIER_SEQ_NON_MONOTONIC", m19_barrier_non_monotonic),
        ("M20_barrier_partial", "BARRIER_PARTIAL_PARTICIPATION", m20_barrier_missing_tile),
        ("M21_barrier_cycle", "BARRIER_DEPENDENCY_CYCLE", m21_barrier_cycle),
        ("M22_shard_gap", "SHARD_PARTITION_GAP_OR_OVERLAP", m22_shard_gap),
        ("M23_missing_graph_op", "GRAPH_OP_COVERAGE_MISMATCH", m23_missing_graph_op),
    ])
    return muts


def main() -> int:
    spec = get_target("blackhole_p150")
    graph, base_sched = _make_sample_graph_and_schedule()

    base_verdict = verify_schedule(base_sched, spec, graph)
    if not base_verdict.accepted:
        print("FAIL: baseline valid schedule was rejected!")
        print(base_verdict.summary())
        return 1
    print(base_verdict.summary())

    caught = 0
    muts = _mutations()
    for name, expected_rule, mut_fn in muts:
        s = copy.deepcopy(base_sched)
        mut_fn(s)
        v = verify_schedule(s, spec, graph)
        rules_hit = {viol.rule for viol in v.violations}
        if v.accepted or expected_rule not in rules_hit:
            print(f"FAIL [{name}]: expected rule {expected_rule}, got accepted={v.accepted} rules={rules_hit}")
            return 1
        caught += 1
    print(f"[AT-Verify Mutation Suite] PASS: {caught}/{len(muts)} planted Blackhole bugs rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
