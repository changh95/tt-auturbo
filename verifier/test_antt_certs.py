#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 3 End-to-End Formal Verification Suite powered by real AnTT + antt-core (--kernel both).

Verifies:
  1. All 7 universal Blackhole p150 hardware safety metatheorems in `verifier/antt_spec/src/Theorems.antt`
     checked by BOTH `antt-judge` and the Aeneas-verified `antt-proved` kernel (`axioms: none`).
  2. Real compiled schedule certificates for ALL 3 model families (MLP Policy, GQA Transformer Block,
     YOLOX CSP-Darknet Vision Block) checked by `antt` + `antt-core --kernel both` (`axioms: none`).
  3. 5 planted-bug negative certificates proving AnTT's cubical kernel actually REFUSES broken
     Blackhole schedules (L1 overlap, OUTSTANDING_ID-only read race, <2 KiB DRAM SYS-1419,
     TRISC trip mismatch, and width-sharding partition gap).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import ATSchedule, L1Region, NoCTransfer
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.antt_cert import (
    antt_available,
    verify_antt_metatheorems,
    verify_schedule_with_antt,
)


def main() -> int:
    if not antt_available():
        print("SKIP: AnTT binaries not found (build /tmp/rattle/antt or set ANTT_HOME)")
        return 1

    spec = get_target("blackhole_p150")

    # 1. Universal Blackhole p150 metatheorems (both kernels, zero axioms).
    print("=== 1. Verifying Universal Blackhole p150 Metatheorems (antt-judge + Aeneas antt-proved) ===")
    mres = verify_antt_metatheorems(kernel="both")
    if not mres.accepted:
        print("FAIL metatheorems:\n", mres.stdout, mres.stderr)
        return 1
    print("  PASS: all 7 universal Blackhole metatheorems checked (kernel=both, axioms: none)")

    # 2. Verify real compiled model schedules across MLP, Transformer, and YOLOX if present in build/.
    print("=== 2. Verifying Real Model Schedule Certificates (antt-judge + Aeneas antt-proved) ===")
    sched_paths = [
        ("RoboticsActionPolicy", ROOT / "build" / "t1_policy" / "robotics_policy.atschedule.json"),
        ("GqaTransformerBlock", ROOT / "build" / "t1_transformer" / "mixed_bfp4_floor_t32" / "gqa_transformer_block.atschedule.json"),
        ("YoloxCspDownsampleBlock", ROOT / "build" / "t1_yolox" / "mixed_bfp4_floor_t4" / "yolox_csp_block.atschedule.json"),
    ]
    checked_real = 0
    for label, spath in sched_paths:
        if not spath.exists():
            continue
        sched = ATSchedule.load(spath)
        cres = verify_schedule_with_antt(sched, spec, kernel="both")
        if not cres.accepted:
            print(f"FAIL [{label}]:\n{cres.stdout}\n{cres.stderr}")
            return 1
        print(f"  PASS [{label:24s}]: steps={len(sched.layers):2d} regions={len(sched.l1_regions):2d} "
              f"barriers={len(sched.barriers):2d} | kernel=both axioms=none")
        checked_real += 1

    # Always also verify a freshly synthesized fixture schedule for standalone CI runs.
    g = ATGraph(
        model_name="antt_fixture",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 128]),
            "h0": TensorDesc("h0", [1, 256]),
            "y": TensorDesc("y", [1, 64]),
        },
        nodes=[
            OpNode("l0", "Linear", ["x"], ["h0"], params={"weight": "w0", "bias": "b0"}),
            OpNode("l1", "Linear", ["h0"], ["y"], params={"weight": "w1", "bias": "b1"}),
        ],
    )
    base_sched = schedule_graph(g, spec, max_tiles=4)
    cres = verify_schedule_with_antt(base_sched, spec, kernel="both")
    if not cres.accepted:
        print("FAIL [fixture]:\n", cres.stdout, cres.stderr)
        return 1
    print(f"  PASS [FreshFixture            ]: verified (plus {checked_real} real build schedules)")

    # 3. Planted-bug negative certificates: AnTT MUST reject every broken Blackhole schedule!
    print("=== 3. Planted-Bug Negative AnTT Certificate Tests (must all be REJECTED by AnTT) ===")
    neg_cases = []

    def bad_l1_overlap(s: ATSchedule) -> None:
        s.l1_regions.append(L1Region("overlap_bug", s.l1_regions[-1].addr, 64, -1, -1, "scratch"))

    def bad_bh_read_race(s: ATSchedule) -> None:
        s.noc_transfers.append(NoCTransfer("race_rd", 0, "READ", 0, "DRAM", "L1", 0x30000, 4096, "OUTSTANDING_ID"))

    def bad_dram_sys1419(s: ATSchedule) -> None:
        s.noc_transfers.append(NoCTransfer("tiny_dram", 0, "READ", 0, "DRAM", "L1", 0x30000, 1024, "GLOBAL_LANDED"))

    def bad_trisc_mismatch(s: ATSchedule) -> None:
        s.trisc_dispatches[0].trisc2_trips += 1

    def bad_shard_gap(s: ATSchedule) -> None:
        s.layers[0].shards[1].strip_count -= 1

    neg_cases = [
        ("N1_L1_overlap", bad_l1_overlap),
        ("N2_BH_read_race_outstanding_only", bad_bh_read_race),
        ("N3_DRAM_SYS1419_lt_2048B", bad_dram_sys1419),
        ("N4_TRISC_trip_mismatch", bad_trisc_mismatch),
        ("N5_width_sharding_gap", bad_shard_gap),
    ]
    for name, fn in neg_cases:
        s = copy.deepcopy(base_sched)
        fn(s)
        res = verify_schedule_with_antt(s, spec, kernel="new")
        if res.accepted:
            print(f"FAIL [{name}]: AnTT falsely ACCEPTED a planted Blackhole bug!")
            return 1
        print(f"  REJECTED [{name}] (as required)")

    print("[Track 3 AnTT Dual-Kernel Formal Verification Suite] ALL PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
