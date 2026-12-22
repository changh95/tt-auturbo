# SPDX-License-Identifier: Apache-2.0
"""Stage 4: AT-Verify — Executable Formal-Rule Schedule Validator.

Delegates to the Kani+Verus-proved Rust ``at-verify-rs`` binary when available
(with a 100%-parity pure-Python fallback) and enforces all four verification levels
before AT-Emit generates firmware:
  Level 1: Static L1 & DRAM memory safety (5-band L1Frame, O(R log R) sweep-line
           disjointness, 16-byte alignment, ARC scratch, StageContract framing,
           O(1) StaticLoop bounds, SYS-1419 >=2 KiB)
  Level 2: Blackhole silicon hazard & Dual-NoC protocol soundness (NoC 0 DRAM READ /
           NoC 1 DRAM WRITE separation, per-NoC Design (A) GLOBAL_LANDED_NOC0/1 read
           barriers, SYS-1419 tail-safe 16 KiB bulk chunking, overlay RISCV_IC_INVALIDATE,
           single CB producer, equal TRISC0/1/2 trips, bounded waits, no unacked linked MCAST)
  Level 3: Cross-tile deadlock freedom (Kahn monotonic barrier DAG acyclicity + full
           tile participation + O(1) StaticLoop barrier monotonicity)
  Level 4: Logical tensor semantic equivalence (tile padding, disjoint/complete sharding,
           fused op coverage against ATGraph)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ir.at_graph import ATGraph
from ir.at_schedule import ATSchedule, L1Region
from targets.target_spec import TargetSpec

CAP_NONE = 0
CAP_RO = 1
CAP_WO = 2
CAP_APPEND_SLICE = 3
CAP_PING_PONG = 4

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class L1Frame:
    """Five-band static L1 frame layout boundaries."""

    fw_end: int
    arena_base: int
    arena_end: int
    trisc_base: int
    l1_end: int


@dataclass(frozen=True)
class StageCap:
    """Separation-logic stage capability framing entry on a persistent state slot."""

    stage_idx: int
    slot_id: int
    cap: int
    slice_offset: int
    slice_len: int
    slot_capacity: int


@dataclass(frozen=True)
class StaticLoopSpec:
    """Static loop specification verified in strict O(1) time via inductive invariants."""

    trip_count: int
    base_offset: int
    step_stride: int
    step_bytes: int
    slot_capacity: int
    barrier_seq_start: int
    barrier_seq_delta: int
    ping_pong: bool
    l1_align_bytes: int


@dataclass
class Violation:
    """Single formal rule violation reported by Stage 4 AT-Verify."""

    level: int
    rule: str
    message: str


@dataclass
class VerificationVerdict:
    """Structured accept/reject verdict returned by Stage 4 AT-Verify."""

    accepted: bool
    target_id: str
    model_name: str
    checks_passed: List[str] = field(default_factory=list)
    violations: List[Violation] = field(default_factory=list)
    engine: str = "at-verify-py"

    def summary(self) -> str:
        """Format a human-readable summary of passed checks and violations."""
        status = "ACCEPTED" if self.accepted else "REJECTED"
        lines = [
            f"[AT-Verify:{self.engine}] {status} | model={self.model_name} target={self.target_id} "
            f"| passed={len(self.checks_passed)} violations={len(self.violations)}"
        ]
        for v in self.violations:
            lines.append(f"  [L{v.level} {v.rule}] {v.message}")
        return "\n".join(lines)


def _lifetimes_overlap(a: L1Region, b: L1Region) -> bool:
    if a.persistent or b.persistent:
        return True
    return not (a.lifetime_end < b.lifetime_start or b.lifetime_end < a.lifetime_start)


def _ranges_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_u64(v: Any, default_if_none: int = 0) -> Optional[int]:
    if v is None:
        return default_if_none
    if not _is_int(v) or v < 0 or v > _U64_MAX:
        return None
    return int(v)


def _cap_code(val: Any) -> int:
    if _is_int(val):
        return int(val) if 0 <= val <= CAP_PING_PONG else 255
    if isinstance(val, str):
        mapping = {
            "NONE": CAP_NONE,
            "CAP_NONE": CAP_NONE,
            "RO": CAP_RO,
            "CAP_RO": CAP_RO,
            "WO": CAP_WO,
            "CAP_WO": CAP_WO,
            "APPEND_SLICE": CAP_APPEND_SLICE,
            "CAP_APPEND_SLICE": CAP_APPEND_SLICE,
            "PING_PONG": CAP_PING_PONG,
            "CAP_PING_PONG": CAP_PING_PONG,
        }
        return mapping.get(val.strip().upper(), 255)
    return 255


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _default_l1_frame(spec: TargetSpec) -> L1Frame:
    lay = spec.l1_layout_defaults
    brisc_end = lay.get("brisc_fw_base", 0) + lay.get("brisc_fw_bytes", 0x01_8000)
    ncrisc_end = lay.get("ncrisc_fw_base", 0x01_8000) + lay.get("ncrisc_fw_bytes", 0x00_4000)
    fw_end = max(brisc_end, ncrisc_end)
    arena_base = lay.get("scratch_base", 0x03_0000)
    trisc_base = lay.get("trisc0_base", 0x16_E000)
    return L1Frame(
        fw_end=fw_end,
        arena_base=arena_base,
        arena_end=trisc_base,
        trisc_base=trisc_base,
        l1_end=spec.memory.l1_end_addr,
    )


def check_l1_frame_valid(frame: L1Frame, spec: TargetSpec) -> bool:
    """Validate monotonic non-overlapping 5-band L1Frame boundaries and alignment."""
    align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = arc_lo + spec.memory.arc_scratch_bytes
    if align <= 0 or arc_lo > arc_hi:
        return False
    vals = (frame.fw_end, frame.arena_base, frame.arena_end, frame.trisc_base, frame.l1_end)
    if any((not _is_int(v)) or v < 0 for v in vals):
        return False
    if not (
        arc_hi < frame.fw_end
        and frame.fw_end <= frame.arena_base
        and frame.arena_base < frame.arena_end
        and frame.arena_end <= frame.trisc_base
        and frame.trisc_base < frame.l1_end
        and frame.l1_end <= spec.memory.l1_end_addr
    ):
        return False
    return all((v % align) == 0 for v in vals)


def check_regions_sweep_safe(regions: Sequence[L1Region], spec: TargetSpec) -> bool:
    """O(R log R) sweep-line L1 region bounds, alignment, ARC scratch, and disjointness check."""
    l1_end = spec.memory.l1_end_addr
    l1_align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = arc_lo + spec.memory.arc_scratch_bytes
    if l1_align <= 0:
        return False
    for r in regions:
        if r.size <= 0 or r.addr < 0 or r.end > l1_end:
            return False
        if (r.addr % l1_align) != 0 or (r.size % l1_align) != 0:
            return False
        if r.kind != "firmware" and _ranges_overlap(r.addr, r.end, arc_lo, arc_hi):
            return False
    order = sorted(range(len(regions)), key=lambda idx: regions[idx].addr)
    for oi, i in enumerate(order):
        a = regions[i]
        a_end = a.end
        for j in order[oi + 1 :]:
            b = regions[j]
            if b.addr >= a_end:
                break
            if _lifetimes_overlap(a, b):
                return False
    return True


def _stage_cap_is_direct_write(cap: int) -> bool:
    return cap in (CAP_WO, CAP_APPEND_SLICE)


def check_stage_contracts_safe(caps: Sequence[StageCap]) -> bool:
    """Check separation-logic StageContract capability framing (zero write aliasing & OOB)."""
    for c in caps:
        if c.cap < 0 or c.cap > CAP_PING_PONG:
            return False
        if c.slice_offset < 0 or c.slice_len < 0 or c.slot_capacity < 0:
            return False
        end = c.slice_offset + c.slice_len
        if end > _U64_MAX or end > c.slot_capacity:
            return False
        if c.cap == CAP_NONE and c.slice_len != 0:
            return False
        if c.cap == CAP_PING_PONG:
            two_len = 2 * c.slice_len
            if c.slice_len == 0 or two_len > _U64_MAX or c.slot_capacity < two_len:
                return False
    n = len(caps)
    for i in range(n):
        a = caps[i]
        a_end = a.slice_offset + a.slice_len
        for j in range(i + 1, n):
            b = caps[j]
            if a.slot_id != b.slot_id:
                continue
            b_end = b.slice_offset + b.slice_len
            if _stage_cap_is_direct_write(a.cap) and _stage_cap_is_direct_write(b.cap):
                if _ranges_overlap(a.slice_offset, a_end, b.slice_offset, b_end):
                    return False
            elif a.cap == CAP_PING_PONG and _stage_cap_is_direct_write(b.cap):
                if _ranges_overlap(0, 2 * a.slice_len, b.slice_offset, b_end):
                    return False
            elif _stage_cap_is_direct_write(a.cap) and b.cap == CAP_PING_PONG:
                if _ranges_overlap(a.slice_offset, a_end, 0, 2 * b.slice_len):
                    return False
    return True


def check_static_loop_safe(lp: StaticLoopSpec) -> bool:
    """Strict O(1) inductive StaticLoop safety checker (zero loop over trip_count)."""
    if (
        lp.trip_count < 1
        or lp.step_bytes <= 0
        or lp.barrier_seq_delta < 1
        or lp.barrier_seq_start < 1
        or lp.l1_align_bytes <= 0
        or lp.base_offset < 0
        or lp.step_stride < 0
        or lp.slot_capacity < 0
    ):
        return False
    if (lp.base_offset % lp.l1_align_bytes) != 0 or (lp.step_bytes % lp.l1_align_bytes) != 0:
        return False
    if lp.ping_pong:
        two_step = 2 * lp.step_bytes
        pp_end = lp.base_offset + two_step
        if two_step > _U64_MAX or pp_end > _U64_MAX or pp_end > lp.slot_capacity:
            return False
    else:
        if (lp.step_stride % lp.l1_align_bytes) != 0:
            return False
        if lp.step_stride > 0 and lp.step_bytes > lp.step_stride:
            return False
        last_span = (lp.trip_count - 1) * lp.step_stride
        last_off = lp.base_offset + last_span
        last_end = last_off + lp.step_bytes
        if last_span > _U64_MAX or last_off > _U64_MAX or last_end > _U64_MAX or last_end > lp.slot_capacity:
            return False
    total_bar = lp.trip_count * lp.barrier_seq_delta
    if total_bar > _U64_MAX or (lp.barrier_seq_start + total_bar) > _U64_MAX:
        return False
    return True


def dram_tail_safe_chunk(rest: int, max_bulk: int, min_req: int) -> int:
    """SYS-1419 tail-safe bulk DRAM chunk sizing (never leaves a sub-min_req tail)."""
    if rest <= max_bulk:
        return rest
    if rest - max_bulk < min_req:
        return max(0, max_bulk - min_req)
    return max_bulk


def check_dram_bulk_chunks_safe(size: int, max_bulk: int, min_req: int, align: int) -> bool:
    """Check preconditions for SYS-1419 tail-safe bulk DRAM chunking."""
    if align <= 0 or min_req <= 0:
        return False
    two_min = 2 * min_req
    if two_min > _U64_MAX:
        return False
    return (
        size >= min_req
        and (size % align) == 0
        and max_bulk >= two_min
        and (max_bulk % align) == 0
        and (min_req % align) == 0
    )


def verify_schedule(
    schedule: ATSchedule,
    spec: TargetSpec,
    graph: Optional[ATGraph] = None,
    prefer_rust: bool = True,
) -> VerificationVerdict:
    """Primary Stage 4 Formal Gate: executes the Kani+Verus-proved Rust `at-verify-rs` binary when built."""
    if prefer_rust:
        from verifier.rust_verify import rust_verifier_bin, verify_schedule_rs

        if rust_verifier_bin(auto_build=False) is not None:
            return verify_schedule_rs(schedule, spec, graph)
    return verify_schedule_python(schedule, spec, graph)


def verify_schedule_python(
    schedule: ATSchedule,
    spec: TargetSpec,
    graph: Optional[ATGraph] = None,
) -> VerificationVerdict:
    """Pure-Python 100%-parity fallback implementation of Stage 4 Level 1-4 schedule validation."""
    violations: List[Violation] = []
    passed: List[str] = []

    def fail(level: int, rule: str, msg: str) -> None:
        violations.append(Violation(level=level, rule=rule, message=msg))

    # --- Basic target & batch invariants ---
    if schedule.target_id != spec.target_id:
        fail(1, "TARGET_MISMATCH", f"Schedule target {schedule.target_id!r} != {spec.target_id!r}")
    if schedule.batch_size != 1:
        fail(1, "BATCH_NOT_ONE", f"tt-auturbo requires batch_size==1, got {schedule.batch_size}")
    if schedule.active_tiles < 1 or schedule.active_tiles > spec.grid.usable_tiles:
        fail(
            1,
            "ACTIVE_TILES_OUT_OF_RANGE",
            f"active_tiles={schedule.active_tiles} outside [1, {spec.grid.usable_tiles}]",
        )

    # =========================================================================
    # LEVEL 1: Static L1 & DRAM Memory Safety (5-Band L1Frame + O(R log R) Sweep-Line
    #          + StageContract Framing + O(1) StaticLoop Bounds)
    # =========================================================================
    l1_end = spec.memory.l1_end_addr
    l1_align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = spec.memory.arc_scratch_addr + spec.memory.arc_scratch_bytes

    l1_v_before = len(violations)

    # 5-band L1Frame validation (explicit attribute, summary.l1_frame, or target default).
    raw_frame = getattr(schedule, "l1_frame", None)
    if raw_frame is None and isinstance(schedule.summary, dict):
        raw_frame = schedule.summary.get("l1_frame")

    frame: Optional[L1Frame]
    if raw_frame is None:
        frame = _default_l1_frame(spec)
    elif isinstance(raw_frame, L1Frame):
        frame = raw_frame
    elif isinstance(raw_frame, dict):
        req_keys = ("fw_end", "arena_base", "arena_end", "trisc_base", "l1_end")
        if not all(k in raw_frame and _is_int(raw_frame[k]) for k in req_keys):
            fail(1, "L1_FRAME_INVALID", f"Malformed l1_frame: {raw_frame!r}")
            frame = None
        else:
            frame = L1Frame(
                fw_end=int(raw_frame["fw_end"]),
                arena_base=int(raw_frame["arena_base"]),
                arena_end=int(raw_frame["arena_end"]),
                trisc_base=int(raw_frame["trisc_base"]),
                l1_end=int(raw_frame["l1_end"]),
            )
    else:
        fail(1, "L1_FRAME_INVALID", f"Malformed l1_frame: {raw_frame!r}")
        frame = None

    if frame is not None and not check_l1_frame_valid(frame, spec):
        fail(
            1,
            "L1_FRAME_INVALID",
            f"L1Frame violates monotonic aligned 5-band invariant: {frame!r}",
        )

    for r in schedule.l1_regions:
        if r.size <= 0:
            fail(1, "L1_NONPOSITIVE_SIZE", f"Region {r.name!r} has size {r.size}")
        if r.addr < 0 or r.end > l1_end:
            fail(
                1,
                "L1_OUT_OF_BOUNDS",
                f"Region {r.name!r} [0x{r.addr:x}, 0x{r.end:x}) exceeds L1 limit 0x{l1_end:x}",
            )
        if r.addr % l1_align != 0 or r.size % l1_align != 0:
            fail(
                1,
                "L1_UNALIGNED",
                f"Region {r.name!r} (addr=0x{r.addr:x}, size={r.size}) not {l1_align}-byte aligned",
            )
        if r.kind != "firmware" and _ranges_overlap(r.addr, r.end, arc_lo, arc_hi):
            fail(
                1,
                "L1_ARC_SCRATCH_CLOBBER",
                f"Non-firmware region {r.name!r} [0x{r.addr:x}, 0x{r.end:x}) overlaps ARC scratch [0x{arc_lo:x}, 0x{arc_hi:x})",
            )

    # O(R log R) sweep-line active-interval overlap check across overlapping lifetimes.
    regs = schedule.l1_regions
    reg_order = sorted((idx for idx, r in enumerate(regs) if r.size > 0), key=lambda idx: regs[idx].addr)
    for oi, i in enumerate(reg_order):
        a = regs[i]
        a_end = a.end
        for j in reg_order[oi + 1 :]:
            b = regs[j]
            if b.addr >= a_end:
                break
            if _lifetimes_overlap(a, b):
                fail(
                    1,
                    "L1_REGION_OVERLAP",
                    f"Regions {a.name!r} [0x{a.addr:x}, 0x{a.end:x}) and "
                    f"{b.name!r} [0x{b.addr:x}, 0x{b.end:x}) overlap in address and lifetime",
                )

    # Optional StageContract capability framing (top-level attribute or summary.stage_contracts).
    raw_contracts: List[Any] = []
    attr_contracts = getattr(schedule, "stage_contracts", None)
    if attr_contracts:
        raw_contracts.extend(attr_contracts)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("stage_contracts"), list):
        raw_contracts.extend(schedule.summary["stage_contracts"])

    parsed_caps: List[StageCap] = []
    for item in raw_contracts:
        if not isinstance(item, (dict, StageCap)) and not hasattr(item, "cap"):
            fail(1, "STAGE_CONTRACT_MALFORMED", f"Malformed stage_contracts entry: {item!r}")
            continue
        stage_idx_raw = _get_field(item, "stage_idx", 0)
        slot_id_raw = _get_field(item, "slot_id", 0)
        cap_raw = _get_field(item, "cap", None)
        off_raw = _get_field(item, "slice_offset", 0)
        len_raw = _get_field(item, "slice_len", 0)
        cap_bytes_raw = _get_field(item, "slot_capacity", 0)
        if not _is_int(stage_idx_raw) or not _is_int(slot_id_raw):
            fail(1, "STAGE_CONTRACT_MALFORMED", f"Malformed stage_idx/slot_id in {item!r}")
            continue

        cap = _cap_code(cap_raw)
        off = _parse_u64(off_raw, 0)
        length = _parse_u64(len_raw, 0)
        cap_bytes = _parse_u64(cap_bytes_raw, 0)
        range_bad = (
            stage_idx_raw < 0
            or slot_id_raw < 0
            or stage_idx_raw > _U32_MAX
            or slot_id_raw > _U32_MAX
            or off is None
            or length is None
            or cap_bytes is None
        )
        if range_bad:
            fail(
                1,
                "STAGE_CONTRACT_INVALID_RANGE",
                f"StageContract (stage={stage_idx_raw}, slot={slot_id_raw}) has negative or out-of-range fields",
            )
        if cap > CAP_PING_PONG:
            fail(
                1,
                "STAGE_CONTRACT_INVALID_CAP",
                f"StageContract (stage={stage_idx_raw}, slot={slot_id_raw}) has invalid capability {cap_raw!r}",
            )
        off_u = off if off is not None else 0
        len_u = length if length is not None else 0
        cap_u = cap_bytes if cap_bytes is not None else 0
        if (off_u + len_u) > _U64_MAX or (off_u + len_u) > cap_u:
            fail(
                1,
                "STAGE_CONTRACT_OOB",
                f"StageContract (stage={stage_idx_raw}, slot={slot_id_raw}) slice [{off_u}, +{len_u}) exceeds slot_capacity {cap_u}",
            )
        if cap == CAP_NONE and len_u != 0:
            fail(
                1,
                "STAGE_CONTRACT_NONE_NONZERO",
                f"StageContract (stage={stage_idx_raw}, slot={slot_id_raw}) CAP_NONE has nonzero slice_len={len_u}",
            )
        if cap == CAP_PING_PONG and (len_u == 0 or (2 * len_u) > _U64_MAX or cap_u < 2 * len_u):
            fail(
                1,
                "STAGE_CONTRACT_PING_PONG_CAPACITY",
                f"StageContract (stage={stage_idx_raw}, slot={slot_id_raw}) CAP_PING_PONG requires slice_len>0 and slot_capacity ({cap_u}) >= 2*slice_len ({2 * len_u})",
            )
        parsed_caps.append(
            StageCap(
                stage_idx=max(0, min(_U32_MAX, int(stage_idx_raw))),
                slot_id=max(0, min(_U32_MAX, int(slot_id_raw))),
                cap=255 if range_bad else cap,
                slice_offset=off_u,
                slice_len=len_u,
                slot_capacity=cap_u,
            )
        )

    for i in range(len(parsed_caps)):
        a = parsed_caps[i]
        a_end = a.slice_offset + a.slice_len
        for j in range(i + 1, len(parsed_caps)):
            b = parsed_caps[j]
            if a.slot_id != b.slot_id:
                continue
            b_end = b.slice_offset + b.slice_len
            alias = False
            if _stage_cap_is_direct_write(a.cap) and _stage_cap_is_direct_write(b.cap):
                alias = _ranges_overlap(a.slice_offset, a_end, b.slice_offset, b_end)
            elif a.cap == CAP_PING_PONG and _stage_cap_is_direct_write(b.cap):
                alias = _ranges_overlap(0, 2 * a.slice_len, b.slice_offset, b_end)
            elif _stage_cap_is_direct_write(a.cap) and b.cap == CAP_PING_PONG:
                alias = _ranges_overlap(a.slice_offset, a_end, 0, 2 * b.slice_len)
            if alias:
                fail(
                    1,
                    "STAGE_CONTRACT_WRITE_ALIAS",
                    f"StageContract write alias on slot {a.slot_id}: stage {a.stage_idx} [{a.slice_offset}, +{a.slice_len}) "
                    f"overlaps stage {b.stage_idx} [{b.slice_offset}, +{b.slice_len})",
                )

    # Optional StaticLoop O(1) inductive checks (top-level attribute or summary.static_loops).
    raw_loops: List[Any] = []
    attr_loops = getattr(schedule, "static_loops", None)
    if attr_loops:
        raw_loops.extend(attr_loops)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("static_loops"), list):
        raw_loops.extend(schedule.summary["static_loops"])

    for idx, item in enumerate(raw_loops):
        if not isinstance(item, (dict, StaticLoopSpec)) and not hasattr(item, "trip_count"):
            fail(1, "STATIC_LOOP_MALFORMED", f"Malformed static_loops entry: {item!r}")
            continue
        label = str(_get_field(item, "loop_id", "") or f"loop_{idx}")
        trip_raw = _get_field(item, "trip_count", None)
        base_raw = _get_field(item, "base_offset", 0)
        stride_raw = _get_field(item, "step_stride", 0)
        step_raw = _get_field(item, "step_bytes", None)
        cap_raw = _get_field(item, "slot_capacity", None)
        bstart_raw = _get_field(item, "barrier_seq_start", 1)
        bdelta_raw = _get_field(item, "barrier_seq_delta", 1)
        ping_pong = bool(_get_field(item, "ping_pong", False))
        align_raw = _get_field(item, "l1_align_bytes", None)

        trip = _parse_u64(trip_raw, 0) if trip_raw is not None else None
        base_off = _parse_u64(base_raw, 0)
        stride = _parse_u64(stride_raw, 0)
        step_b = _parse_u64(step_raw, 0) if step_raw is not None else None
        slot_cap = _parse_u64(cap_raw, 0) if cap_raw is not None else None
        b_start = _parse_u64(bstart_raw, 1)
        b_delta = _parse_u64(bdelta_raw, 1)
        align = _parse_u64(align_raw, l1_align) if align_raw is not None else l1_align

        if trip is None or trip < 1:
            fail(1, "STATIC_LOOP_INVALID_TRIP", f"StaticLoop {label} has invalid trip_count={trip_raw!r}")
            trip_u = 0
        else:
            trip_u = trip
        if step_b is None or step_b < 1:
            fail(1, "STATIC_LOOP_NONPOSITIVE_STEP", f"StaticLoop {label} has invalid step_bytes={step_raw!r}")
            step_u = 0
        else:
            step_u = step_b
        if base_off is None or stride is None or slot_cap is None:
            fail(1, "STATIC_LOOP_NEGATIVE_PARAM", f"StaticLoop {label} has negative or out-of-range offset/stride/capacity")
        base_u = base_off if base_off is not None else 0
        stride_u = stride if stride is not None else 0
        cap_u = slot_cap if slot_cap is not None else 0
        align_u = align if align is not None else 0
        if align_u == 0 or (base_u % align_u) != 0 or (step_u % align_u) != 0 or ((not ping_pong) and (stride_u % align_u) != 0):
            fail(1, "STATIC_LOOP_UNALIGNED", f"StaticLoop {label} violates {align_u}-byte alignment")
        if ping_pong:
            two_step = 2 * step_u
            pp_end = base_u + two_step
            if two_step > _U64_MAX or pp_end > _U64_MAX or pp_end > cap_u:
                fail(1, "STATIC_LOOP_PING_PONG_OOB", f"StaticLoop {label} ping-pong requires base+2*step <= slot_capacity ({cap_u})")
        else:
            if stride_u > 0 and step_u > stride_u:
                fail(1, "STATIC_LOOP_STRIDE_ALIAS", f"StaticLoop {label} step_bytes ({step_u}) > step_stride ({stride_u}) causes iteration aliasing")
            if trip_u >= 1:
                last_span = (trip_u - 1) * stride_u
                last_off = base_u + last_span
                last_end = last_off + step_u
                if last_span > _U64_MAX or last_off > _U64_MAX or last_end > _U64_MAX or last_end > cap_u:
                    fail(1, "STATIC_LOOP_OOB", f"StaticLoop {label} exceeds slot_capacity={cap_u} across {trip_u} iterations")
        if b_start is None or b_delta is None or b_start < 1 or b_delta < 1:
            fail(3, "STATIC_LOOP_BARRIER_INVALID", f"StaticLoop {label} barrier start={bstart_raw!r} delta={bdelta_raw!r} must be >= 1")
        elif trip_u >= 1:
            tot_bar = trip_u * b_delta
            if tot_bar > _U64_MAX or (b_start + tot_bar) > _U64_MAX:
                fail(3, "STATIC_LOOP_BARRIER_OVERFLOW", f"StaticLoop {label} barrier sequence overflows u64")

    # Verify per-layer L1 buffer addresses reside inside the unified [scratch_base .. trisc0_base) data arena.
    lay = spec.l1_layout_defaults
    arena_lo, arena_hi = lay["scratch_base"], lay["trisc0_base"]
    scratch_lo, scratch_hi = arena_lo, arena_hi
    handoff_lo, handoff_hi = arena_lo, arena_hi
    pin_lo, pin_hi = arena_lo, arena_hi
    for lyr in schedule.layers:
        if not (scratch_lo <= lyr.input_l1_addr < scratch_hi):
            fail(1, "LAYER_INPUT_ADDR", f"Layer {lyr.name} input_l1_addr 0x{lyr.input_l1_addr:x} outside scratch")
        if not (scratch_lo <= lyr.output_l1_addr < scratch_hi):
            fail(1, "LAYER_OUTPUT_ADDR", f"Layer {lyr.name} output_l1_addr 0x{lyr.output_l1_addr:x} outside scratch")
        if lyr.input_l1_addr == lyr.output_l1_addr:
            fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input and output share L1 addr 0x{lyr.input_l1_addr:x}")
        if lyr.extra_output_l1_addrs:
            all_outs = [lyr.output_l1_addr, *lyr.extra_output_l1_addrs]
            if len(set(all_outs)) != len(all_outs):
                fail(1, "LAYER_MULTI_OUT_ALIAS", f"Layer {lyr.name} horizontal fanout outputs alias in L1")
            for ea in lyr.extra_output_l1_addrs:
                if not (scratch_lo <= ea < scratch_hi):
                    fail(1, "LAYER_EXTRA_OUT_ADDR", f"Layer {lyr.name} extra_output_l1_addr 0x{ea:x} outside scratch")
                if ea == lyr.input_l1_addr:
                    fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input aliases extra output 0x{ea:x}")
        if lyr.residual_l1_addr != 0:
            if lyr.residual_l1_addr == lyr.output_l1_addr:
                fail(1, "LAYER_RESIDUAL_CLOBBER", f"Layer {lyr.name} residual overlaps output 0x{lyr.output_l1_addr:x}")
            if not (scratch_lo <= lyr.residual_l1_addr < scratch_hi):
                fail(1, "LAYER_RESIDUAL_ADDR", f"Layer {lyr.name} residual_l1_addr outside scratch")
        if lyr.src1_l1_addr != 0 and not (scratch_lo <= lyr.src1_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC1_ADDR", f"Layer {lyr.name} src1_l1_addr outside scratch")
        if lyr.src2_l1_addr != 0 and not (scratch_lo <= lyr.src2_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC2_ADDR", f"Layer {lyr.name} src2_l1_addr outside scratch")
        if lyr.bias_l1_bytes > 0:
            if not (handoff_lo <= lyr.bias_l1_addr and lyr.bias_l1_addr + lyr.bias_l1_bytes <= handoff_hi):
                fail(1, "LAYER_BIAS_ADDR", f"Layer {lyr.name} bias outside handoff L1 region")
        if lyr.aux_l1_bytes > 0:
            if not (handoff_lo <= lyr.aux_l1_addr and lyr.aux_l1_addr + lyr.aux_l1_bytes <= handoff_hi):
                fail(1, "LAYER_AUX_ADDR", f"Layer {lyr.name} aux table outside handoff L1 region")
        for sh in lyr.shards:
            if lyr.l1_pinned and sh.strip_count > 0:
                if not (pin_lo <= sh.pin_l1_addr and sh.pin_l1_addr + sh.pin_l1_bytes <= pin_hi):
                    fail(
                        1,
                        "PIN_WEIGHT_OUT_OF_BOUNDS",
                        f"Layer {lyr.name} tile {sh.tile_idx} pin [0x{sh.pin_l1_addr:x}, +0x{sh.pin_l1_bytes:x}) outside pin region",
                    )
            if (not lyr.l1_pinned) and sh.strip_count > 0:
                if sh.dram_bytes < spec.memory.dram_min_req_bytes:
                    fail(
                        1,
                        "DRAM_SYS1419_MIN_SIZE",
                        f"Layer {lyr.name} tile {sh.tile_idx} DRAM bytes {sh.dram_bytes} < {spec.memory.dram_min_req_bytes}",
                    )
                if sh.dram_offset < 0 or sh.dram_offset % spec.memory.dram_align_bytes != 0:
                    fail(
                        1,
                        "DRAM_UNALIGNED",
                        f"Layer {lyr.name} tile {sh.tile_idx} DRAM offset 0x{sh.dram_offset:x} unaligned",
                    )

    if len(violations) == l1_v_before:
        passed.append("L1_STATIC_MEMORY_AND_DRAM_SAFETY")

    # =========================================================================
    # LEVEL 2: Blackhole Silicon Hazard & Dual-NoC Protocol Soundness
    # =========================================================================
    l2_v_before = len(violations)
    hz = spec.hazards
    enforce_dual_noc_dram = spec.noc.read_noc == 0 and spec.noc.write_noc == 1
    dram_max_bulk = spec.noc.max_bulk_bytes
    dram_min_req = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes

    for tx in schedule.noc_transfers:
        is_dram = tx.src_space == "DRAM" or tx.dst_space == "DRAM"
        if tx.size_bytes <= 0:
            fail(2, "NOC_ZERO_SIZE", f"Transfer {tx.transfer_id} has size_bytes={tx.size_bytes}")
        if tx.noc_id < 0 or tx.noc_id > 1:
            fail(2, "NOC_INVALID_ID", f"Transfer {tx.transfer_id} has invalid noc_id={tx.noc_id}")
        if is_dram:
            if tx.size_bytes < dram_min_req:
                fail(
                    2,
                    "NOC_DRAM_SYS1419",
                    f"Transfer {tx.transfer_id} DRAM size {tx.size_bytes} < {dram_min_req} B (SYS-1419)",
                )
            elif not check_dram_bulk_chunks_safe(tx.size_bytes, dram_max_bulk, dram_min_req, dram_align):
                fail(
                    2,
                    "NOC_DRAM_BULK_UNSAFE",
                    f"Transfer {tx.transfer_id} DRAM size {tx.size_bytes} violates SYS-1419 tail-safe bulk alignment ({dram_align}-byte aligned)",
                )
        if tx.direction == "READ" and tx.used_after:
            if hz.noc_read_landing_race and hz.require_global_landed_barrier:
                if (tx.noc_id == 0 and tx.guard_kind == "GLOBAL_LANDED_NOC1") or (
                    tx.noc_id == 1 and tx.guard_kind == "GLOBAL_LANDED_NOC0"
                ):
                    fail(
                        2,
                        "BH_NOC_GUARD_WRONG_NOC",
                        f"Read transfer {tx.transfer_id} on NoC {tx.noc_id} uses mismatched guard {tx.guard_kind!r}",
                    )
                else:
                    if tx.noc_id == 0:
                        guard_ok = tx.guard_kind in ("GLOBAL_LANDED", "GLOBAL_LANDED_NOC0")
                    elif tx.noc_id == 1:
                        guard_ok = tx.guard_kind in ("GLOBAL_LANDED", "GLOBAL_LANDED_NOC1")
                    else:
                        guard_ok = False
                    if not guard_ok:
                        fail(
                            2,
                            "BH_NOC_READ_LANDING_RACE",
                            f"Read transfer {tx.transfer_id} on NoC {tx.noc_id} uses guard {tx.guard_kind!r}; "
                            f"Blackhole requires GLOBAL_LANDED or per-NoC GLOBAL_LANDED_NOC{tx.noc_id} (Design A)",
                        )
        if enforce_dual_noc_dram and is_dram:
            if tx.direction == "READ" and tx.noc_id != 0:
                fail(
                    2,
                    "BH_DRAM_READ_WRONG_NOC",
                    f"DRAM READ transfer {tx.transfer_id} must use NoC 0 (got NoC {tx.noc_id})",
                )
            if tx.direction == "WRITE" and tx.noc_id != 1:
                fail(
                    2,
                    "BH_DRAM_WRITE_WRONG_NOC",
                    f"DRAM WRITE transfer {tx.transfer_id} must use NoC 1 (got NoC {tx.noc_id})",
                )
        if tx.direction == "MCAST":
            if hz.forbid_unacked_linked_mcast and (tx.linked_mcast or not tx.acked_mcast):
                fail(
                    2,
                    "BH_UNACKED_OR_LINKED_MCAST",
                    f"Mcast {tx.transfer_id} uses linked={tx.linked_mcast}, acked={tx.acked_mcast}",
                )
        if hz.require_bounded_waits and not tx.bounded_wait:
            fail(2, "UNBOUNDED_NOC_WAIT", f"Transfer {tx.transfer_id} has unbounded wait")

    for ov in schedule.overlay_loads:
        if hz.require_overlay_icache_invalidate and not ov.emits_icache_invalidate:
            fail(
                2,
                "BH_OVERLAY_MISSING_ICACHE_INV",
                f"Overlay load at step {ov.step_idx} (0x{ov.slot_addr:x}) missing RISCV_IC_INVALIDATE",
            )

    for td in schedule.trisc_dispatches:
        if hz.require_trisc_equal_trips:
            if not (td.trisc0_trips == td.trisc1_trips == td.trisc2_trips):
                fail(
                    2,
                    "TRISC_TRIP_MISMATCH",
                    f"Step {td.step_idx} TRISC trips differ: "
                    f"T0={td.trisc0_trips}, T1={td.trisc1_trips}, T2={td.trisc2_trips}",
                )
        if hz.require_single_cb_producer:
            for cb_name, prod in td.cb_producers.items():
                if not prod or "," in prod or "+" in prod or prod.upper() in ("MULTI", "BOTH", "SHARED"):
                    fail(
                        2,
                        "CB_MULTIPLE_PRODUCERS",
                        f"Step {td.step_idx} CB {cb_name!r} violates single-producer rule (producer={prod!r})",
                    )
        if hz.require_bounded_waits and not td.bounded_wait:
            fail(2, "UNBOUNDED_TRISC_WAIT", f"Step {td.step_idx} TRISC dispatch lacks bounded wait")

    if len(violations) == l2_v_before:
        passed.append("L2_BLACKHOLE_SILICON_HAZARD_AND_PROTOCOL_SOUNDNESS")

    # =========================================================================
    # LEVEL 3: Cross-Tile Deadlock Freedom (Kahn Monotonic Barrier DAG)
    # =========================================================================
    l3_v_before = len(violations)
    expected_tiles = set(range(schedule.active_tiles))
    barrier_map: Dict[str, int] = {}
    barrier_deps: Dict[str, List[str]] = {}
    prev_seq = 0

    for b in schedule.barriers:
        if b.barrier_id in barrier_map:
            fail(3, "DUPLICATE_BARRIER_ID", f"Duplicate barrier_id {b.barrier_id!r}")
        if b.seq_id <= prev_seq:
            fail(
                3,
                "BARRIER_SEQ_NON_MONOTONIC",
                f"Barrier {b.barrier_id!r} seq_id={b.seq_id} <= previous {prev_seq} (violates Kahn monotonicity)",
            )
        prev_seq = b.seq_id
        barrier_map[b.barrier_id] = b.seq_id
        barrier_deps[b.barrier_id] = list(b.depends_on_barriers)

        if set(b.participating_tiles) != expected_tiles:
            fail(
                3,
                "BARRIER_PARTIAL_PARTICIPATION",
                f"Collective barrier {b.barrier_id!r} tiles {sorted(b.participating_tiles)} "
                f"!= active tiles {sorted(expected_tiles)}",
            )
        if hz.require_bounded_waits and not b.bounded_wait:
            fail(3, "UNBOUNDED_BARRIER_WAIT", f"Barrier {b.barrier_id!r} lacks bounded wait")

    # Verify dependency DAG is acyclic and references only strictly earlier barriers.
    for bid, deps in barrier_deps.items():
        for dep in deps:
            if dep not in barrier_map:
                fail(3, "BARRIER_UNKNOWN_DEP", f"Barrier {bid!r} depends on unknown barrier {dep!r}")
            elif barrier_map[dep] >= barrier_map[bid]:
                fail(
                    3,
                    "BARRIER_DEPENDENCY_CYCLE",
                    f"Barrier {bid!r} (seq {barrier_map[bid]}) depends on non-earlier {dep!r} (seq {barrier_map[dep]})",
                )

    # DFS cycle check in case seq_ids were mutated alongside cycles.
    visiting: Set[str] = set()
    visited: Set[str] = set()

    def dfs(u: str) -> bool:
        visiting.add(u)
        for v in barrier_deps.get(u, []):
            if v in visiting:
                return True
            if v in barrier_deps and v not in visited:
                if dfs(v):
                    return True
        visiting.remove(u)
        visited.add(u)
        return False

    for bid in barrier_deps:
        if bid not in visited and dfs(bid):
            fail(3, "BARRIER_GRAPH_CYCLE", f"Cycle detected in barrier dependency graph at {bid!r}")

    if len(violations) == l3_v_before:
        passed.append("L3_KAHN_CROSS_TILE_DEADLOCK_FREEDOM")

    # =========================================================================
    # LEVEL 4: Logical Tensor Semantic Equivalence
    # =========================================================================
    l4_v_before = len(violations)
    tile_d = spec.compute.tile_dim
    k_mult = tile_d * spec.compute.k_tile_multiple

    for lyr in schedule.layers:
        if lyr.op_kind == "ROPE":
            if lyr.num_q_heads <= 0 or lyr.head_dim <= 0 or (lyr.head_dim % 2) != 0:
                fail(4, "ROPE_INVALID_SHAPE", f"Layer {lyr.name} invalid RoPE heads/dim")
            if lyr.aux_l1_bytes < lyr.m_logical * lyr.head_dim * 4:
                fail(4, "ROPE_AUX_TOO_SMALL", f"Layer {lyr.name} RoPE table smaller than seq*head_dim*4")
            continue
        if lyr.op_kind == "BMM":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "BMM_INVALID_HEADS", f"Layer {lyr.name} invalid BMM heads ha={lyr.num_q_heads} hb={lyr.num_kv_heads}")
            if lyr.src1_l1_addr == 0:
                fail(4, "BMM_MISSING_SRC1", f"Layer {lyr.name} BMM missing RHS tensor L1 address")
            continue
        if lyr.op_kind == "FLASH_ATTN":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "ATTN_INVALID_GQA", f"Layer {lyr.name} invalid GQA heads hq={lyr.num_q_heads} hkv={lyr.num_kv_heads}")
            if lyr.src1_l1_addr == 0 or lyr.src2_l1_addr == 0:
                fail(4, "ATTN_MISSING_KV", f"Layer {lyr.name} FLASH_ATTN missing K/V L1 address")
            continue
        if lyr.op_kind in ("NORM", "GATED_ACT", "IM2COL", "CONCAT_C"):
            if lyr.op_kind == "GATED_ACT" and lyr.src1_l1_addr == 0:
                fail(4, "GATED_MISSING_SRC1", f"Layer {lyr.name} GATED_ACT missing src1")
            if lyr.op_kind == "IM2COL":
                if lyr.im2col_kh <= 0 or lyr.im2col_kw <= 0 or lyr.im2col_sh <= 0 or lyr.im2col_sw <= 0:
                    fail(4, "IM2COL_INVALID_PARAMS", f"Layer {lyr.name} invalid Im2Col kernel/stride")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "IM2COL_OUT_ROWS", f"Layer {lyr.name} m_logical != h_out * w_out")
                if lyr.n_logical != lyr.im2col_kh * lyr.im2col_kw * lyr.im2col_c_in:
                    fail(4, "IM2COL_OUT_COLS", f"Layer {lyr.name} n_logical != kh * kw * c_in")
            if lyr.op_kind == "CONCAT_C":
                if lyr.src1_l1_addr == 0 or lyr.concat_c0 + lyr.concat_c1 != lyr.n_logical:
                    fail(4, "CONCAT_INVALID_CHANNELS", f"Layer {lyr.name} invalid ConcatC channels")
            continue

        if lyr.k_padded < lyr.k_logical or lyr.k_padded % k_mult != 0:
            fail(
                4,
                "TILE_K_PADDING_INVALID",
                f"Layer {lyr.name} k_padded={lyr.k_padded} invalid for k_logical={lyr.k_logical} (mult {k_mult})",
            )
        if lyr.n_padded < lyr.n_logical or lyr.n_padded % tile_d != 0:
            fail(
                4,
                "TILE_N_PADDING_INVALID",
                f"Layer {lyr.name} n_padded={lyr.n_padded} invalid for n_logical={lyr.n_logical} (mult {tile_d})",
            )
        if lyr.m_padded < lyr.m_logical or lyr.m_padded % spec.compute.min_m_group_rows != 0:
            fail(
                4,
                "TILE_M_PADDING_INVALID",
                f"Layer {lyr.name} m_padded={lyr.m_padded} invalid for m_logical={lyr.m_logical}",
            )
        if lyr.weight_format not in spec.compute.supported_formats:
            fail(4, "UNSUPPORTED_WEIGHT_FMT", f"Layer {lyr.name} unsupported format {lyr.weight_format!r}")
        if lyr.fidelity not in spec.compute.supported_fidelities:
            fail(4, "UNSUPPORTED_FIDELITY", f"Layer {lyr.name} unsupported fidelity {lyr.fidelity}")

        # Verify shards partition [0, n_padded / tile_dim) disjointly and completely
        # (for BLOCK_2D / HEIGHT_SHARDED with m_groups > 1, verify EVERY row-group mg in [0..m_groups)).
        expected_strips = lyr.n_padded // tile_d
        m_g = max(1, lyr.m_groups)
        n_g = lyr.n_groups if m_g > 1 else schedule.active_tiles
        if m_g * n_g > schedule.active_tiles:
            fail(4, "SHARD_2D_OVERFLOW", f"Layer {lyr.name} m_groups*n_groups={m_g}*{n_g} > active_tiles={schedule.active_tiles}")
        seen_tiles: Set[int] = set()
        for sh in lyr.shards:
            if sh.tile_idx in seen_tiles:
                fail(4, "SHARD_DUPLICATE_TILE", f"Layer {lyr.name} duplicate shard for tile {sh.tile_idx}")
            seen_tiles.add(sh.tile_idx)
            if sh.n_start != sh.strip_start * tile_d or sh.n_count != sh.strip_count * tile_d:
                fail(4, "SHARD_N_STRIP_MISMATCH", f"Layer {lyr.name} tile {sh.tile_idx} n/strip mismatch")
            if sh.strip_count < 0:
                fail(4, "SHARD_NEGATIVE_STRIPS", f"Layer {lyr.name} tile {sh.tile_idx} negative strips")
        shard_by_tile = {sh.tile_idx: sh for sh in lyr.shards}
        for mg in range(m_g):
            covered: List[Tuple[int, int]] = []
            t_lo = mg * n_g
            t_hi = t_lo + n_g
            for tid in range(t_lo, t_hi):
                sh = shard_by_tile.get(tid)
                if sh is not None and sh.strip_count > 0:
                    covered.append((sh.strip_start, sh.strip_start + sh.strip_count))
            covered.sort()
            cursor = 0
            for lo, hi in covered:
                if lo != cursor:
                    fail(
                        4,
                        "SHARD_PARTITION_GAP_OR_OVERLAP",
                        f"Layer {lyr.name} mg={mg} shards fail exact partition at strip {cursor} (got [{lo}, {hi}))",
                    )
                    break
                cursor = hi
            if cursor != expected_strips:
                fail(
                    4,
                    "SHARD_INCOMPLETE_COVERAGE",
                    f"Layer {lyr.name} mg={mg} shards cover {cursor} strips != expected {expected_strips}",
                )

    if graph is not None:
        graph_op_ids = [n.op_id for n in graph.nodes]
        sched_op_ids = [oid for lyr in schedule.layers for oid in lyr.source_op_ids]
        if set(sched_op_ids) != set(graph_op_ids) or len(sched_op_ids) != len(graph_op_ids):
            fail(
                4,
                "GRAPH_OP_COVERAGE_MISMATCH",
                f"Scheduled ops ({len(sched_op_ids)}) do not cover ATGraph ops ({len(graph_op_ids)}) 1:1",
            )
        if schedule.input_tensor != graph.inputs[0] or schedule.output_tensor != graph.outputs[0]:
            fail(4, "GRAPH_IO_MISMATCH", "Schedule input/output tensor names diverge from ATGraph")

    if len(violations) == l4_v_before:
        passed.append("L4_TENSOR_SEMANTIC_EQUIVALENCE")

    return VerificationVerdict(
        accepted=(len(violations) == 0),
        target_id=spec.target_id,
        model_name=schedule.model_name,
        checks_passed=passed,
        violations=violations,
    )
