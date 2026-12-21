# SPDX-License-Identifier: Apache-2.0
"""Stage 4 AT-Verify planted-bug mutation tests (23 Blackhole safety invariants).

Every planted bug must be rejected by BOTH the primary Kani+Verus-proved Rust
``at-verify-rs`` binary and the pure-Python parity validator.
"""

from __future__ import annotations

import copy
from typing import Callable, List, Tuple
import pytest

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import ATSchedule, L1Region, NoCTransfer, OverlayLoad, SyncBarrier
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule, verify_schedule_python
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


MUTATIONS: List[Tuple[str, Callable[[ATSchedule], None]]] = [
    ("L1_OOB", _mut_l1_oob),
    ("L1_UNALIGNED", _mut_l1_unaligned),
    ("L1_ARC_CLOBBER", _mut_l1_arc_clobber),
    ("L1_OVERLAP_PERSISTENT", _mut_l1_overlap_persistent),
    ("L1_OVERLAP_TRANSIENT", _mut_l1_overlap_transient),
    ("L1_ZERO_SIZE", _mut_l1_zero_size),
    ("LAYER_INPLACE_CLOBBER", _mut_layer_inplace_clobber),
    ("DRAM_SYS1419_UNDER_2K", _mut_dram_sys1419),
    ("DRAM_SHARD_UNALIGNED", _mut_dram_unaligned_shard),
    ("BH_NOC_READ_RACE_OUTSTANDING_ONLY", _mut_bh_noc_read_race_outstanding_only),
    ("BH_NOC_READ_UNGUARDED", _mut_bh_noc_read_unguarded),
    ("UNBOUNDED_NOC_WAIT", _mut_unbounded_noc_wait),
    ("FORBIDDEN_LINKED_MCAST", _mut_linked_mcast),
    ("FORBIDDEN_UNACKED_MCAST", _mut_unacked_mcast),
    ("OVERLAY_MISSING_ICACHE_INVALIDATE", _mut_overlay_no_icache_invalidate),
    ("TRISC_TRIP_MISMATCH", _mut_trisc_trip_mismatch),
    ("CB_DUAL_PRODUCER", _mut_cb_dual_producer),
    ("BARRIER_NON_MONOTONIC", _mut_barrier_non_monotonic),
    ("BARRIER_DAG_CYCLE", _mut_barrier_cycle),
    ("BARRIER_PARTIAL_TILES", _mut_barrier_partial_tiles),
    ("SHARD_GAP", _mut_shard_gap),
    ("SHARD_OVERLAP", _mut_shard_overlap),
    ("DROPPED_GRAPH_OP", _mut_dropped_op),
]


def test_baseline_schedule_accepted_by_both_engines() -> None:
    """Clean schedule must be accepted by both Rust at-verify-rs and Python fallback."""
    assert rust_verifier_bin(auto_build=False) is not None, "Build at-verify-rs before running tests"
    spec = get_target("blackhole_p150")
    graph, base = _build_valid_fixture()

    v_rs = verify_schedule(base, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(base, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()


@pytest.mark.parametrize("name,mut_fn", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_planted_bug_rejected(name: str, mut_fn: Callable[[ATSchedule], None]) -> None:
    """Every planted Blackhole bug must be rejected by both Rust and Python verifiers."""
    spec = get_target("blackhole_p150")
    graph, base = _build_valid_fixture()
    mutated = copy.deepcopy(base)
    mut_fn(mutated)

    v_rs = verify_schedule(mutated, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(mutated, spec, graph)
    assert not v_rs.accepted, f"Rust at-verify-rs falsely accepted {name}"
    assert not v_py.accepted, f"Python fallback falsely accepted {name}"
