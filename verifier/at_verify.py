# SPDX-License-Identifier: Apache-2.0
"""Stage 4: AT-Verify — Executable Formal-Rule Schedule Validator.

Delegates to the Kani+Verus-proved Rust ``at-verify-rs`` binary when available
(with a 100%-parity pure-Python fallback) and enforces all four verification levels
before AT-Emit generates firmware:
  Level 1: Static L1 & DRAM memory safety (5-band L1Frame, 4-Zone L1 arena, O(R log R)
           sweep-line disjointness, 16-byte alignment, ARC scratch, StageContract framing,
           O(1) StaticLoop bounds, Tier-3 GDDR6 activation streaming, SYS-1419 >=2 KiB)
  Level 2: Blackhole silicon hazard & Dual-NoC protocol soundness (NoC 0 DRAM READ /
           NoC 1 DRAM WRITE separation, per-NoC Design (A) GLOBAL_LANDED_NOC0/1 read
           barriers, SYS-1419 tail-safe 16 KiB bulk chunking, overlay RISCV_IC_INVALIDATE
           and 48 KiB double-buffered OverlayOpV2 active-slot non-clobbering,
           single CB producer, equal TRISC0/1/2 trips, bounded waits, no unacked linked MCAST,
           and TriscStepV2 HW limits: TTI_REPLAY<=32, 65536-datum BFP, SETADCXX<=64, DST halves, PACR fmt)
  Level 3: Cross-tile deadlock freedom (Kahn monotonic barrier DAG acyclicity + full
           tile participation + 128-bit TileMask subgrid barriers + O(|E|) topological-rank
           collective DAG acyclicity + O(1) StaticLoop barrier monotonicity)
  Level 4: Logical tensor semantic equivalence (tile padding, disjoint/complete sharding,
           SUMMA 2D exact grid + Dual-NoC A/W isolation, Spatial Halo 2D 1-hop bounds,
           native BFP2 80 B/face + Block-16 Hadamard + physical 16x16 sparse block indices,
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

AT_MAX_TILES = 128

COLLECTIVE_CH_NOC0 = 0
COLLECTIVE_CH_NOC1 = 1
COLLECTIVE_CH_CREDIT = 2

BH_REPLAY_BUF_MAX = 32
BH_BFP_MAX_SUBSTRIP_K_TILES = 256
BH_BFP_K_TILE_MULT = 4
BH_SETADCXX_MAX_ROWS = 64
BH_SETADCXX_ROW_MULT = 8
BH_DST_HALF_MAX_ROWS = 256

PACK_FMT_FP32 = 0
PACK_FMT_BF16 = 5
PACK_FMT_BFP8 = 6
PACK_FMT_BFP4 = 7
PACK_FMT_BFP2 = 15

GUARD_NONE = 0
GUARD_OUTSTANDING_ID = 1
GUARD_GLOBAL_LANDED = 2
GUARD_WR_ACK = 3
GUARD_GLOBAL_LANDED_NOC0 = 4
GUARD_GLOBAL_LANDED_NOC1 = 5

BH_OVERLAY_SLOT_MAX_BYTES = 49_152
BH_BFP2_FACE_BYTES = 80
BH_HADAMARD_BLOCK_DIM = 16
BH_DRAM_CHANNELS = 8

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


@dataclass(frozen=True)
class TileMask:
    """128-bit active tile bitmask representing tiles 0..127 (AT_MAX_TILES=128)."""

    lo: int
    hi: int

    @classmethod
    def empty(cls) -> "TileMask":
        """Return the empty 128-bit tile mask."""
        return cls(0, 0)

    @classmethod
    def from_tile(cls, tile_idx: int) -> "TileMask":
        """Return a mask with a single tile bit set (0..127)."""
        if 0 <= tile_idx < 64:
            return cls(1 << tile_idx, 0)
        if 64 <= tile_idx < AT_MAX_TILES:
            return cls(0, 1 << (tile_idx - 64))
        return cls(0, 0)

    @classmethod
    def from_active_tiles(cls, n: int) -> "TileMask":
        """Return a mask with the lowest ``n`` tile bits set (clamped to 0..128)."""
        if n <= 0:
            return cls(0, 0)
        if n < 64:
            return cls((1 << n) - 1, 0)
        if n == 64:
            return cls(_U64_MAX, 0)
        if n < AT_MAX_TILES:
            return cls(_U64_MAX, (1 << (n - 64)) - 1)
        return cls(_U64_MAX, _U64_MAX)

    def is_non_empty(self) -> bool:
        """Return True iff at least one tile bit is set."""
        return (self.lo | self.hi) != 0

    def is_subset_of(self, other: "TileMask") -> bool:
        """Return True iff every tile bit in ``self`` is also set in ``other``."""
        return (self.lo & (~other.lo & _U64_MAX)) == 0 and (self.hi & (~other.hi & _U64_MAX)) == 0

    def intersects(self, other: "TileMask") -> bool:
        """Return True iff ``self`` and ``other`` share at least one tile bit."""
        return ((self.lo & other.lo) | (self.hi & other.hi)) != 0

    def contains_tile(self, tile_idx: int) -> bool:
        """Return True iff ``tile_idx`` is set in this mask."""
        if 0 <= tile_idx < 64:
            return ((self.lo >> tile_idx) & 1) != 0
        if 64 <= tile_idx < AT_MAX_TILES:
            return ((self.hi >> (tile_idx - 64)) & 1) != 0
        return False

    def union(self, other: "TileMask") -> "TileMask":
        """Return bitwise union of two 128-bit tile masks."""
        return TileMask((self.lo | other.lo) & _U64_MAX, (self.hi | other.hi) & _U64_MAX)


@dataclass(frozen=True)
class SubgridBarrier:
    """Partial / subgrid synchronization barrier scoped to a 128-bit TileMask."""

    seq_id: int
    mask: TileMask
    bounded_wait: bool = True


@dataclass(frozen=True)
class CollectiveEdge:
    """Directed collective dependency edge across NoC0 (0), NoC1 (1), or Credit/Sync (2)."""

    src: int
    dst: int
    noc_id: int = 0


@dataclass(frozen=True)
class TriscStepV2:
    """Blackhole v0.3 (M2) TRISC microkernel hardware-limit step descriptor."""

    t0_trips: int
    t1_trips: int
    t2_trips: int
    replay_len: int
    substrip_k_tiles: int
    nt_rows: int
    dual_dst: bool
    dst_rows_half0: int
    dst_rows_half1: int
    out_format: int
    single_cb_producer: bool = True
    bounded_wait: bool = True


@dataclass(frozen=True)
class Summa2DSpec:
    """2D SUMMA distributed matmul grid and Dual-NoC A/W multicast specification."""

    p_rows: int
    p_cols: int
    active_tiles: int
    m_blocks: int
    n_blocks: int
    k_blocks: int
    a_mcast_noc: int
    w_mcast_noc: int
    l1_buf_bytes: int
    l1_budget: int


@dataclass(frozen=True)
class SpatialHaloSpec:
    """1-hop 2D spatial halo strip partition and L1 budget specification."""

    h_in: int
    grid_rows: int
    halo_top: int
    halo_bottom: int
    row_bytes: int
    l1_budget: int


@dataclass(frozen=True)
class OverlayOpV2:
    """Blackhole v0.4 (M3) 48 KiB double-buffered ping-pong runtime code overlay descriptor."""

    slot_idx: int
    prev_executing_slot: int
    slot0_addr: int
    slot1_addr: int
    slot_bytes: int
    load_bytes: int
    emits_icache_invalidate: bool
    l1_end: int


@dataclass(frozen=True)
class Tier3ActivationSpec:
    """Blackhole v0.4 (M3) 4-Zone L1 arena + Tier-3 GDDR6 activation spill/prefetch specification."""

    arena_base: int
    arena_end: int
    z1_base: int
    z1_end: int
    z2_base: int
    z2_end: int
    z3_base: int
    z3_end: int
    z4_base: int
    z4_end: int
    spill_noc_id: int
    load_noc_id: int
    load_guard_kind: int
    dram_bytes: int
    dram_offset: int
    dram_min_req: int
    dram_align: int
    l1_align: int


@dataclass(frozen=True)
class Bfp2SparseSpec:
    """Blackhole v0.4 (M3/M4) native BFP2, Block-16 Hadamard, and 16x16 block-sparsity descriptor."""

    weight_fmt: int
    total_blocks: int
    active_blocks: int
    hadamard_block_dim: int
    strip_bytes: int
    k_tiles: int


@dataclass(frozen=True)
class Tier3RowStripeSpec:
    """Blackhole v0.5 (M5) Tier-3 GDDR6 8-channel row-striped activation tensor descriptor."""

    h_rows: int
    row_bytes: int
    rows_per_stripe: int
    row_stride: int
    dram_base: int
    weight_dram_end: int
    dram_min_req: int
    dram_align: int
    active_tiles: int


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


def _noc_channel_code(val: Any, default_if_none: int = 0) -> int:
    if val is None:
        return default_if_none
    if _is_int(val):
        return int(val) if 0 <= val <= 254 else 255
    if isinstance(val, str):
        mapping = {
            "0": COLLECTIVE_CH_NOC0,
            "NOC0": COLLECTIVE_CH_NOC0,
            "NOC_0": COLLECTIVE_CH_NOC0,
            "1": COLLECTIVE_CH_NOC1,
            "NOC1": COLLECTIVE_CH_NOC1,
            "NOC_1": COLLECTIVE_CH_NOC1,
            "2": COLLECTIVE_CH_CREDIT,
            "CREDIT": COLLECTIVE_CH_CREDIT,
            "SYNC": COLLECTIVE_CH_CREDIT,
            "CREDIT_SYNC": COLLECTIVE_CH_CREDIT,
        }
        return mapping.get(val.strip().upper(), 255)
    return 255


def _pack_fmt_code(val: Any) -> int:
    if _is_int(val):
        return int(val) if 0 <= val <= 254 else 255
    if isinstance(val, str):
        mapping = {
            "FP32": PACK_FMT_FP32,
            "FLOAT32": PACK_FMT_FP32,
            "BF16": PACK_FMT_BF16,
            "BFLOAT16": PACK_FMT_BF16,
            "BFP8": PACK_FMT_BFP8,
            "BFP8_B": PACK_FMT_BFP8,
            "BFP4": PACK_FMT_BFP4,
            "BFP4_B": PACK_FMT_BFP4,
        }
        return mapping.get(val.strip().upper(), 255)
    return 255


def _guard_code(val: Any) -> int:
    if val is None:
        return GUARD_NONE
    if _is_int(val):
        return int(val) if 0 <= val <= 254 else 255
    if isinstance(val, str):
        mapping = {
            "NONE": GUARD_NONE,
            "OUTSTANDING_ID": GUARD_OUTSTANDING_ID,
            "GLOBAL_LANDED": GUARD_GLOBAL_LANDED,
            "WR_ACK": GUARD_WR_ACK,
            "GLOBAL_LANDED_NOC0": GUARD_GLOBAL_LANDED_NOC0,
            "GLOBAL_LANDED_NOC1": GUARD_GLOBAL_LANDED_NOC1,
        }
        return mapping.get(val.strip().upper(), 255)
    return 255


def _bfp2_weight_fmt_code(val: Any) -> int:
    if _is_int(val):
        return int(val) if 0 <= val <= 254 else 255
    if isinstance(val, str):
        mapping = {
            "BF16": PACK_FMT_BF16,
            "BFLOAT16": PACK_FMT_BF16,
            "BFP8": PACK_FMT_BFP8,
            "BFP8_B": PACK_FMT_BFP8,
            "BFP4": PACK_FMT_BFP4,
            "BFP4_B": PACK_FMT_BFP4,
            "BFP2": PACK_FMT_BFP2,
            "BFP2_B": PACK_FMT_BFP2,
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


def check_subgrid_barriers_safe(
    barriers: Sequence[SubgridBarrier],
    active_mask: TileMask,
    require_bounded: bool = True,
) -> bool:
    """Check partial / subgrid barrier soundness over 128-bit TileMask."""
    n = len(barriers)
    for i in range(n):
        b = barriers[i]
        if b.seq_id <= 0 or b.seq_id > _U64_MAX:
            return False
        if not b.mask.is_non_empty():
            return False
        if not b.mask.is_subset_of(active_mask):
            return False
        if require_bounded and not b.bounded_wait:
            return False
        for j in range(i + 1, n):
            bj = barriers[j]
            if b.mask.intersects(bj.mask) and b.seq_id >= bj.seq_id:
                return False
    return True


def check_collective_dag_acyclic(
    num_nodes: int,
    ranks: Sequence[int],
    edges: Sequence[CollectiveEdge],
) -> bool:
    """Strict O(|E|) topological-rank collective deadlock-freedom certificate."""
    if num_nodes < 0 or num_nodes > _U32_MAX or len(ranks) != num_nodes:
        return False
    for r in ranks:
        if (not _is_int(r)) or r < 0 or r > _U64_MAX:
            return False
    for e in edges:
        if e.src < 0 or e.src >= num_nodes or e.dst < 0 or e.dst >= num_nodes:
            return False
        if e.noc_id < 0 or e.noc_id > COLLECTIVE_CH_CREDIT:
            return False
        if ranks[e.src] >= ranks[e.dst]:
            return False
    return True


def pack_format_valid(fmt: int) -> bool:
    """Return True iff ``fmt`` is a supported Blackhole PACR format (0, 5, 6, 7)."""
    return fmt in (PACK_FMT_FP32, PACK_FMT_BF16, PACK_FMT_BFP8, PACK_FMT_BFP4)


def check_trisc_step_v2_safe(spec: TargetSpec, st: TriscStepV2) -> bool:
    """Check Blackhole v0.3 (M2) TriscStepV2 microkernel hardware limits."""
    hz = spec.hazards
    if hz.require_trisc_equal_trips and not (st.t0_trips == st.t1_trips == st.t2_trips):
        return False
    if st.replay_len < 0 or st.replay_len > BH_REPLAY_BUF_MAX:
        return False
    if (
        st.substrip_k_tiles < 1
        or st.substrip_k_tiles > BH_BFP_MAX_SUBSTRIP_K_TILES
        or (st.substrip_k_tiles % BH_BFP_K_TILE_MULT) != 0
    ):
        return False
    if (
        st.nt_rows < 1
        or st.nt_rows > BH_SETADCXX_MAX_ROWS
        or (st.nt_rows % BH_SETADCXX_ROW_MULT) != 0
    ):
        return False
    if (
        st.dst_rows_half0 < 0
        or st.dst_rows_half0 > BH_DST_HALF_MAX_ROWS
        or st.dst_rows_half1 < 0
        or st.dst_rows_half1 > BH_DST_HALF_MAX_ROWS
    ):
        return False
    if not pack_format_valid(st.out_format):
        return False
    if hz.require_single_cb_producer and not st.single_cb_producer:
        return False
    if hz.require_bounded_waits and not st.bounded_wait:
        return False
    return True


def check_summa_2d_safe(s: Summa2DSpec) -> bool:
    """Check 2D SUMMA grid ownership, Dual-NoC A/W isolation, and L1 fit."""
    if s.p_rows < 1 or s.p_cols < 1 or s.active_tiles < 0:
        return False
    grid_tiles = s.p_rows * s.p_cols
    if grid_tiles > _U64_MAX or grid_tiles > s.active_tiles:
        return False
    if s.m_blocks < 1 or s.n_blocks < 1 or s.k_blocks < 1:
        return False
    if s.a_mcast_noc != COLLECTIVE_CH_NOC0 or s.w_mcast_noc != COLLECTIVE_CH_NOC1:
        return False
    if s.l1_buf_bytes < 0 or s.l1_budget < 0 or s.l1_buf_bytes > _U64_MAX or s.l1_budget > _U64_MAX:
        return False
    return s.l1_buf_bytes <= s.l1_budget


def check_spatial_halo_safe(s: SpatialHaloSpec) -> bool:
    """Check 1-hop 2D spatial halo strip partition and 16-byte aligned L1 fit."""
    if s.grid_rows < 1 or s.h_in < s.grid_rows or s.halo_top < 0 or s.halo_bottom < 0:
        return False
    if s.row_bytes <= 0 or (s.row_bytes % 16) != 0 or s.l1_budget < 0:
        return False
    min_local = s.h_in // s.grid_rows
    rem = s.h_in % s.grid_rows
    max_local = min_local if rem == 0 else min_local + 1
    if s.halo_top > min_local or s.halo_bottom > min_local:
        return False
    total_rows = max_local + s.halo_top + s.halo_bottom
    if total_rows > _U64_MAX:
        return False
    strip_bytes = total_rows * s.row_bytes
    if strip_bytes > _U64_MAX:
        return False
    return strip_bytes <= s.l1_budget


def check_overlay_op_v2_safe(spec: TargetSpec, ov: OverlayOpV2) -> bool:
    """Check Blackhole v0.4 (M3) 48 KiB double-buffered ping-pong overlay safety."""
    align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = arc_lo + spec.memory.arc_scratch_bytes
    l1_bytes = spec.memory.l1_end_addr
    if align <= 0 or arc_lo > arc_hi:
        return False
    if ov.slot_idx < 0 or ov.slot_idx > 1:
        return False
    if ov.slot_idx == ov.prev_executing_slot:
        return False
    if ov.slot_bytes <= 0 or ov.slot_bytes > BH_OVERLAY_SLOT_MAX_BYTES:
        return False
    if ov.load_bytes <= 0 or ov.load_bytes > ov.slot_bytes:
        return False
    if ov.l1_end > l1_bytes or ov.l1_end < arc_hi:
        return False
    s0_end = ov.slot0_addr + ov.slot_bytes
    s1_end = ov.slot1_addr + ov.slot_bytes
    if ov.slot0_addr < arc_hi or s0_end > _U64_MAX or s0_end > ov.l1_end:
        return False
    if ov.slot1_addr < arc_hi or s1_end > _U64_MAX or s1_end > ov.l1_end:
        return False
    if (ov.slot0_addr % align) != 0 or (ov.slot1_addr % align) != 0 or (ov.slot_bytes % align) != 0:
        return False
    if _ranges_overlap(ov.slot0_addr, s0_end, ov.slot1_addr, s1_end):
        return False
    if spec.hazards.require_overlay_icache_invalidate and not ov.emits_icache_invalidate:
        return False
    return True


def check_tier3_4zone_valid(spec: TargetSpec, t: Tier3ActivationSpec) -> bool:
    """Check 4-Zone L1 monotonic disjointness and alignment inside ``[arc_hi, l1_bytes]``."""
    hw_align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = arc_lo + spec.memory.arc_scratch_bytes
    l1_bytes = spec.memory.l1_end_addr
    if hw_align <= 0 or t.l1_align <= 0 or (t.l1_align % hw_align) != 0 or arc_lo > arc_hi:
        return False
    if not (
        arc_hi <= t.arena_base
        and t.arena_base < t.arena_end
        and t.arena_end <= l1_bytes
        and t.arena_base <= t.z1_base
        and t.z1_base <= t.z1_end
        and t.z1_end <= t.z2_base
        and t.z2_base <= t.z2_end
        and t.z2_end <= t.z3_base
        and t.z3_base <= t.z3_end
        and t.z3_end <= t.z4_base
        and t.z4_base <= t.z4_end
        and t.z4_end <= t.arena_end
    ):
        return False
    a = t.l1_align
    return all(
        (v % a) == 0
        for v in (
            t.arena_base,
            t.arena_end,
            t.z1_base,
            t.z1_end,
            t.z2_base,
            t.z2_end,
            t.z3_base,
            t.z3_end,
            t.z4_base,
            t.z4_end,
        )
    )


def check_tier3_activation_safe(spec: TargetSpec, t: Tier3ActivationSpec) -> bool:
    """Check 4-Zone L1 layout + Tier-3 GDDR6 spill/prefetch Dual-NoC, Design (A), and SYS-1419 safety."""
    if not check_tier3_4zone_valid(spec, t):
        return False
    if t.spill_noc_id != COLLECTIVE_CH_NOC1:
        return False
    if t.load_noc_id != COLLECTIVE_CH_NOC0:
        return False
    if spec.hazards.noc_read_landing_race and spec.hazards.require_global_landed_barrier:
        if t.load_guard_kind not in (GUARD_GLOBAL_LANDED, GUARD_GLOBAL_LANDED_NOC0):
            return False
    hw_dmin = spec.memory.dram_min_req_bytes
    hw_dalign = spec.memory.dram_align_bytes
    if (
        t.dram_min_req <= 0
        or t.dram_min_req < hw_dmin
        or t.dram_align <= 0
        or hw_dalign <= 0
        or (t.dram_align % hw_dalign) != 0
    ):
        return False
    if (
        t.dram_bytes < t.dram_min_req
        or (t.dram_bytes % t.dram_align) != 0
        or t.dram_offset < 0
        or (t.dram_offset % t.dram_align) != 0
        or (t.dram_offset + t.dram_bytes) > _U64_MAX
    ):
        return False
    return True


def bfp2_weight_format_valid(fmt: int) -> bool:
    """Return True iff ``fmt`` is in ``{5=BF16, 6=BFP8, 7=BFP4, 15=BFP2}``."""
    return fmt in (PACK_FMT_BF16, PACK_FMT_BFP8, PACK_FMT_BFP4, PACK_FMT_BFP2)


def check_bfp2_sparse_safe(s: Bfp2SparseSpec) -> bool:
    """Check native BFP2 (80 B/face), Block-16 Hadamard (0 or 16), and 16x16 block-sparsity bounds."""
    if not bfp2_weight_format_valid(s.weight_fmt):
        return False
    if s.k_tiles < BH_BFP_K_TILE_MULT or (s.k_tiles % BH_BFP_K_TILE_MULT) != 0:
        return False
    if s.weight_fmt == PACK_FMT_BFP2:
        expected = s.k_tiles * BH_BFP2_FACE_BYTES
        if expected > _U64_MAX or s.strip_bytes != expected:
            return False
    elif s.strip_bytes <= 0:
        return False
    if s.hadamard_block_dim not in (0, BH_HADAMARD_BLOCK_DIM):
        return False
    if s.total_blocks < 1 or s.active_blocks < 0 or s.active_blocks > s.total_blocks:
        return False
    return True


def check_sparse_block_indices_safe(
    total_blocks: int,
    active_blocks: int,
    block_indices: Sequence[int],
) -> bool:
    """Check strictly increasing (sorted + unique), in-bounds active sparse 16x16 block indices."""
    if total_blocks < 1 or active_blocks < 0 or active_blocks > total_blocks:
        return False
    if len(block_indices) != active_blocks:
        return False
    for i, idx in enumerate(block_indices):
        if (not _is_int(idx)) or idx < 0 or idx >= total_blocks:
            return False
        if i > 0 and block_indices[i - 1] >= idx:
            return False
    return True


def ceil_div_pos(a: int, b: int) -> int:
    """Return ``ceil(a / b)`` for positive integers ``a >= 1, b >= 1``."""
    return ((a - 1) // b) + 1


def tier3_num_stripes(s: Tier3RowStripeSpec) -> int:
    """Return total stripe count ``ceil(h_rows / rows_per_stripe)``."""
    return ceil_div_pos(s.h_rows, s.rows_per_stripe)


def tier3_per_ch_stripes(s: Tier3RowStripeSpec) -> int:
    """Return per-channel stripe count ``ceil(num_stripes / 8)`` across 8 GDDR6 channels."""
    return ceil_div_pos(tier3_num_stripes(s), BH_DRAM_CHANNELS)


def check_tier3_row_stripe_safe(s: Tier3RowStripeSpec) -> bool:
    """Check Tier-3 GDDR6 8-channel row-striped activation tensor safety (matches ``kernel.rs``)."""
    if s.h_rows < 1 or s.row_bytes < 2 or s.rows_per_stripe < 1 or s.active_tiles < 1:
        return False
    if s.dram_min_req < 1 or s.dram_align < 1:
        return False
    if s.row_stride < s.dram_min_req or (s.row_stride % s.dram_align) != 0:
        return False
    if s.dram_base < 0 or (s.dram_base % s.dram_align) != 0:
        return False
    stripe_payload = s.rows_per_stripe * s.row_bytes
    if stripe_payload > _U64_MAX or stripe_payload > s.row_stride:
        return False
    if s.weight_dram_end < 0 or s.dram_base < s.weight_dram_end:
        return False
    num_stripes = ceil_div_pos(s.h_rows, s.rows_per_stripe)
    per_ch = ceil_div_pos(num_stripes, BH_DRAM_CHANNELS)
    ch_span = per_ch * s.row_stride
    if ch_span > _U64_MAX or (s.dram_base + ch_span) > _U64_MAX:
        return False
    if (s.active_tiles * num_stripes) > _U64_MAX:
        return False
    return True


def check_tier3_row_stripe_for_spec(spec: TargetSpec, s: Tier3RowStripeSpec) -> bool:
    """Check ``Tier3RowStripeSpec`` against hardware ``TargetSpec`` SYS-1419, alignment, and tile count."""
    if not check_tier3_row_stripe_safe(s):
        return False
    hw_dmin = spec.memory.dram_min_req_bytes
    hw_dalign = spec.memory.dram_align_bytes
    if hw_dmin <= 0 or s.dram_min_req < hw_dmin or hw_dalign <= 0 or (s.dram_align % hw_dalign) != 0:
        return False
    if s.active_tiles > spec.grid.usable_tiles:
        return False
    return True


def _get_first_opt_int(obj: Any, names: Sequence[str]) -> Optional[int]:
    for nm in names:
        val = _get_field(obj, nm, None)
        if val is not None and _is_int(val):
            return int(val)
    return None


def _resolve_port_dram_base(
    lyr: Any,
    port_names: Sequence[str],
    l1_addr: int,
) -> Tuple[int, bool]:
    port_val = _get_first_opt_int(lyr, port_names)
    if port_val is not None:
        return port_val, False
    if l1_addr != 0:
        return l1_addr, False
    layer_val = _get_first_opt_int(lyr, ("dram_base",))
    if layer_val is not None:
        return layer_val, True
    return 0, False


def _resolve_port_int(
    lyr: Any,
    port_names: Sequence[str],
    fallback_name: str,
    default_val: int = 0,
) -> int:
    port_val = _get_first_opt_int(lyr, port_names)
    if port_val is not None:
        return port_val
    layer_val = _get_first_opt_int(lyr, (fallback_name,))
    return layer_val if layer_val is not None else default_val


_GATED_ACT_UNARY_MODES = frozenset(
    {
        "RELU",
        "SILU",
        "GELU",
        "SIGMOID",
        "SOFTMAX",
        "RSQRT",
        "RCP",
        "EXP",
        "LOG",
        "TANH",
        "SQUARE",
        "SCALE",
        "ADD_CONST",
        "CLAMP",
        "NEG",
    }
)


def _is_gated_act_unary_mode(mode: Any) -> bool:
    if not isinstance(mode, str):
        return False
    return mode.strip().upper() in _GATED_ACT_UNARY_MODES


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

    # Optional M3 Tier-3 4-Zone L1 + GDDR6 activation streaming specs (top-level or summary.tier3_activations).
    raw_tier3: List[Any] = []
    attr_tier3 = getattr(schedule, "tier3_activations", None)
    if attr_tier3:
        raw_tier3.extend(attr_tier3)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("tier3_activations"), list):
        raw_tier3.extend(schedule.summary["tier3_activations"])

    default_arena_base = int(spec.l1_layout_defaults.get("scratch_base", 0x03_0000))
    default_arena_end = int(spec.l1_layout_defaults.get("trisc0_base", 0x16_E000))
    req_global_landed = spec.hazards.noc_read_landing_race and spec.hazards.require_global_landed_barrier
    hw_dmin = spec.memory.dram_min_req_bytes
    hw_dalign = spec.memory.dram_align_bytes
    for idx, item in enumerate(raw_tier3):
        if not isinstance(item, (dict, Tier3ActivationSpec)) and not hasattr(item, "z1_base"):
            fail(1, "TIER3_MALFORMED", f"Malformed tier3_activations entry: {item!r}")
            continue
        label = str(_get_field(item, "tensor_name", "") or f"tier3_{idx}")
        ab_raw = _get_field(item, "arena_base", None)
        ae_raw = _get_field(item, "arena_end", None)
        ab = _parse_u64(ab_raw, default_arena_base) if ab_raw is not None else default_arena_base
        ae = _parse_u64(ae_raw, default_arena_end) if ae_raw is not None else default_arena_end
        z1b = _parse_u64(_get_field(item, "z1_base", 0), 0)
        z1e = _parse_u64(_get_field(item, "z1_end", 0), 0)
        z2b = _parse_u64(_get_field(item, "z2_base", 0), 0)
        z2e = _parse_u64(_get_field(item, "z2_end", 0), 0)
        z3b = _parse_u64(_get_field(item, "z3_base", 0), 0)
        z3e = _parse_u64(_get_field(item, "z3_end", 0), 0)
        z4b = _parse_u64(_get_field(item, "z4_base", 0), 0)
        z4e = _parse_u64(_get_field(item, "z4_end", 0), 0)
        db = _parse_u64(_get_field(item, "dram_bytes", 0), 0)
        do = _parse_u64(_get_field(item, "dram_offset", 0), 0)
        dmin_raw = _get_field(item, "dram_min_req", None)
        dalign_raw = _get_field(item, "dram_align", None)
        l1align_raw = _get_field(item, "l1_align", None)
        dmin = _parse_u64(dmin_raw, hw_dmin) if dmin_raw is not None else hw_dmin
        dalign = _parse_u64(dalign_raw, hw_dalign) if dalign_raw is not None else hw_dalign
        t_l1align = _parse_u64(l1align_raw, l1_align) if l1align_raw is not None else l1_align
        spill_noc = _noc_channel_code(_get_field(item, "spill_noc_id", COLLECTIVE_CH_NOC1), COLLECTIVE_CH_NOC1)
        load_noc = _noc_channel_code(_get_field(item, "load_noc_id", COLLECTIVE_CH_NOC0), COLLECTIVE_CH_NOC0)
        load_guard_raw = _get_field(item, "load_guard_kind", None)
        load_guard = _guard_code(load_guard_raw)

        if any(
            v is None
            for v in (ab, ae, z1b, z1e, z2b, z2e, z3b, z3e, z4b, z4e, db, do, dmin, dalign, t_l1align)
        ):
            fail(1, "TIER3_MALFORMED", f"Tier3ActivationSpec {label} has negative or out-of-range fields")

        ts = Tier3ActivationSpec(
            arena_base=ab if ab is not None else 0,
            arena_end=ae if ae is not None else 0,
            z1_base=z1b if z1b is not None else 0,
            z1_end=z1e if z1e is not None else 0,
            z2_base=z2b if z2b is not None else 0,
            z2_end=z2e if z2e is not None else 0,
            z3_base=z3b if z3b is not None else 0,
            z3_end=z3e if z3e is not None else 0,
            z4_base=z4b if z4b is not None else 0,
            z4_end=z4e if z4e is not None else 0,
            spill_noc_id=spill_noc,
            load_noc_id=load_noc,
            load_guard_kind=load_guard,
            dram_bytes=db if db is not None else 0,
            dram_offset=do if do is not None else 0,
            dram_min_req=dmin if dmin is not None else 0,
            dram_align=dalign if dalign is not None else 0,
            l1_align=t_l1align if t_l1align is not None else 0,
        )
        if not check_tier3_4zone_valid(spec, ts):
            fail(
                1,
                "TIER3_4ZONE_OVERLAP_OR_UNALIGNED",
                f"Tier3ActivationSpec {label} violates 4-Zone L1 monotonic disjointness or {ts.l1_align}-byte alignment",
            )
        if ts.spill_noc_id != COLLECTIVE_CH_NOC1:
            fail(
                2,
                "TIER3_SPILL_WRONG_NOC",
                f"Tier3ActivationSpec {label} spill DRAM WRITE must use NoC 1 (got {ts.spill_noc_id})",
            )
        if ts.load_noc_id != COLLECTIVE_CH_NOC0:
            fail(
                2,
                "TIER3_LOAD_WRONG_NOC",
                f"Tier3ActivationSpec {label} load DRAM READ must use NoC 0 (got {ts.load_noc_id})",
            )
        if req_global_landed and ts.load_guard_kind not in (GUARD_GLOBAL_LANDED, GUARD_GLOBAL_LANDED_NOC0):
            fail(
                2,
                "TIER3_LOAD_MISSING_GUARD",
                f"Tier3ActivationSpec {label} DRAM READ load requires GLOBAL_LANDED or GLOBAL_LANDED_NOC0 (got {load_guard_raw!r})",
            )
        dram_bad = (
            ts.dram_min_req == 0
            or ts.dram_min_req < hw_dmin
            or ts.dram_align == 0
            or hw_dalign == 0
            or (ts.dram_align % hw_dalign) != 0
            or ts.dram_bytes < ts.dram_min_req
            or (ts.dram_bytes % ts.dram_align) != 0
            or (ts.dram_offset % ts.dram_align) != 0
            or (ts.dram_offset + ts.dram_bytes) > _U64_MAX
        )
        if dram_bad:
            fail(
                1,
                "TIER3_DRAM_SYS1419_OR_ALIGN",
                f"Tier3ActivationSpec {label} violates SYS-1419 >= {ts.dram_min_req} B or {ts.dram_align}-byte alignment "
                f"(dram_bytes={ts.dram_bytes}, dram_offset={ts.dram_offset})",
            )

    # Derive effective weight_dram_end across all non-pinned weight shards + optional explicit summary/top-level field.
    effective_weight_dram_end = 0
    for lyr in schedule.layers:
        if not lyr.l1_pinned:
            for sh in lyr.shards:
                if sh.strip_count > 0 and sh.dram_bytes > 0 and sh.dram_offset >= 0:
                    end = min(_U64_MAX, sh.dram_offset + sh.dram_bytes)
                    if end > effective_weight_dram_end:
                        effective_weight_dram_end = end
    attr_wend = getattr(schedule, "weight_dram_end", None)
    if attr_wend is not None:
        w_u = _parse_u64(attr_wend, 0)
        if w_u is not None and w_u > effective_weight_dram_end:
            effective_weight_dram_end = w_u
    if isinstance(schedule.summary, dict) and schedule.summary.get("weight_dram_end") is not None:
        w_u = _parse_u64(schedule.summary.get("weight_dram_end"), 0)
        if w_u is not None and w_u > effective_weight_dram_end:
            effective_weight_dram_end = w_u

    # Optional M5 (v0.5) Tier-3 GDDR6 8-channel row-striped activation layouts
    # (top-level or summary.tier3_row_stripes).
    raw_row_stripes: List[Any] = []
    attr_rs = getattr(schedule, "tier3_row_stripes", None)
    if attr_rs:
        raw_row_stripes.extend(attr_rs)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("tier3_row_stripes"), list):
        raw_row_stripes.extend(schedule.summary["tier3_row_stripes"])

    sched_active_l1 = max(0, schedule.active_tiles)
    usable_tiles_l1 = spec.grid.usable_tiles
    for idx, item in enumerate(raw_row_stripes):
        if not isinstance(item, (dict, Tier3RowStripeSpec)) and not hasattr(item, "h_rows"):
            fail(1, "TIER3_ROW_STRIPE_MALFORMED", f"Malformed tier3_row_stripes entry: {item!r}")
            continue
        label = str(_get_field(item, "tensor_name", "") or f"row_stripe_{idx}")
        hr = _parse_u64(_get_field(item, "h_rows", 0), 0)
        rb = _parse_u64(_get_field(item, "row_bytes", 0), 0)
        rps = _parse_u64(_get_field(item, "rows_per_stripe", 0), 0)
        rstr = _parse_u64(_get_field(item, "row_stride", 0), 0)
        dbase = _parse_u64(_get_field(item, "dram_base", 0), 0)
        wend_raw = _get_field(item, "weight_dram_end", None)
        dmin_raw = _get_field(item, "dram_min_req", None)
        dalign_raw = _get_field(item, "dram_align", None)
        act_raw = _get_field(item, "active_tiles", None)
        wend = _parse_u64(wend_raw, effective_weight_dram_end) if wend_raw is not None else effective_weight_dram_end
        dmin = _parse_u64(dmin_raw, hw_dmin) if dmin_raw is not None else hw_dmin
        dalign = _parse_u64(dalign_raw, hw_dalign) if dalign_raw is not None else hw_dalign
        act_t = _parse_u64(act_raw, sched_active_l1) if act_raw is not None else sched_active_l1

        if any(v is None for v in (hr, rb, rps, rstr, dbase, wend, dmin, dalign, act_t)):
            fail(1, "TIER3_ROW_STRIPE_MALFORMED", f"Tier3RowStripeSpec {label} has negative or out-of-range fields")

        sp = Tier3RowStripeSpec(
            h_rows=hr if hr is not None else 0,
            row_bytes=rb if rb is not None else 0,
            rows_per_stripe=rps if rps is not None else 0,
            row_stride=rstr if rstr is not None else 0,
            dram_base=dbase if dbase is not None else 0,
            weight_dram_end=wend if wend is not None else 0,
            dram_min_req=dmin if dmin is not None else 0,
            dram_align=dalign if dalign is not None else 0,
            active_tiles=act_t if act_t is not None else 0,
        )
        if (
            sp.h_rows == 0
            or sp.row_bytes < 2
            or sp.rows_per_stripe == 0
            or sp.active_tiles == 0
            or sp.active_tiles > sched_active_l1
            or sp.active_tiles > usable_tiles_l1
        ):
            fail(
                1,
                "TIER3_ROW_STRIPE_INVALID_DIMS",
                f"Tier3RowStripeSpec {label} invalid dims "
                f"(h_rows={sp.h_rows}, row_bytes={sp.row_bytes}, rows_per_stripe={sp.rows_per_stripe}, active_tiles={sp.active_tiles})",
            )
        align_bad = (
            sp.dram_min_req == 0
            or sp.dram_min_req < hw_dmin
            or sp.dram_align == 0
            or hw_dalign == 0
            or (sp.dram_align % hw_dalign) != 0
            or sp.row_stride < sp.dram_min_req
            or (sp.row_stride % sp.dram_align) != 0
            or (sp.dram_base % sp.dram_align) != 0
        )
        if align_bad:
            fail(
                1,
                "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN",
                f"Tier3RowStripeSpec {label} violates SYS-1419 >= {sp.dram_min_req} B or {sp.dram_align}-byte alignment "
                f"(row_stride={sp.row_stride}, dram_base=0x{sp.dram_base:x})",
            )
        stripe_payload = sp.rows_per_stripe * sp.row_bytes
        if stripe_payload > _U64_MAX or stripe_payload > sp.row_stride:
            fail(
                1,
                "TIER3_ROW_STRIPE_ROW_OVERFLOW",
                f"Tier3RowStripeSpec {label} rows_per_stripe ({sp.rows_per_stripe}) * row_bytes ({sp.row_bytes}) "
                f"exceeds row_stride ({sp.row_stride})",
            )
        if sp.dram_base < sp.weight_dram_end:
            fail(
                1,
                "TIER3_ROW_STRIPE_WEIGHT_OVERLAP",
                f"Tier3RowStripeSpec {label} dram_base 0x{sp.dram_base:x} overlaps weight DRAM [0, 0x{sp.weight_dram_end:x})",
            )
        if sp.h_rows >= 1 and sp.rows_per_stripe >= 1:
            num_stripes = ceil_div_pos(sp.h_rows, sp.rows_per_stripe)
            per_ch = ceil_div_pos(num_stripes, BH_DRAM_CHANNELS)
            ch_span = per_ch * sp.row_stride
            if ch_span > _U64_MAX or (sp.dram_base + ch_span) > _U64_MAX or (sp.active_tiles * num_stripes) > _U64_MAX:
                fail(
                    1,
                    "TIER3_ROW_STRIPE_ADDR_OVERFLOW",
                    f"Tier3RowStripeSpec {label} DRAM address span or tile stripe product overflows u64",
                )

    # Wave-2 Tier-3 GDDR6 slot lists: const_param_slots, tier3_inputs, tier3_outputs.
    slot_groups = (
        ("const_param", getattr(schedule, "const_param_slots", None) or []),
        ("tier3_input", getattr(schedule, "tier3_inputs", None) or []),
        ("tier3_output", getattr(schedule, "tier3_outputs", None) or []),
    )
    for slot_kind, slot_list in slot_groups:
        for idx, item in enumerate(slot_list):
            if not isinstance(item, dict) and not hasattr(item, "dram_base"):
                fail(1, "TIER3_ROW_STRIPE_MALFORMED", f"Malformed {slot_kind} slot entry: {item!r}")
                continue
            label = str(
                _get_field(item, "name", "")
                or _get_field(item, "tensor_name", "")
                or _get_field(item, "param_name", "")
                or f"{slot_kind}_{idx}"
            )
            d_base_opt = _get_first_opt_int(item, ("dram_base", "base"))
            d_stride_opt = _get_first_opt_int(item, ("row_stride",))
            d_rps_opt = _get_first_opt_int(item, ("rows_per_stripe",))
            n_rows_opt = _get_first_opt_int(item, ("num_rows",))
            n_cols_opt = _get_first_opt_int(item, ("num_cols",))
            n_ch_opt = _get_first_opt_int(item, ("channels",))

            d_base = d_base_opt if d_base_opt is not None else 0
            d_stride = d_stride_opt if d_stride_opt is not None else 0
            d_rps = d_rps_opt if d_rps_opt is not None else 1
            n_rows = n_rows_opt if n_rows_opt is not None else 0
            n_cols = n_cols_opt if n_cols_opt is not None else 0
            n_ch = n_ch_opt if n_ch_opt is not None else 0

            dims_bad = (
                d_rps < 1
                or n_rows < 0
                or n_cols < 0
                or n_ch < 0
                or (n_rows == 0 and (n_cols > 0 or n_ch > 0))
                or sched_active_l1 == 0
                or sched_active_l1 > usable_tiles_l1
            )
            if dims_bad:
                fail(
                    1,
                    "TIER3_ROW_STRIPE_INVALID_DIMS",
                    f"Tier3SlotDesc {label} ({slot_kind}) invalid dims "
                    f"(num_rows={n_rows}, num_cols={n_cols}, channels={n_ch}, rows_per_stripe={d_rps}, active_tiles={sched_active_l1})",
                )
            align_bad = (
                d_base < 0
                or hw_dmin <= 0
                or hw_dalign <= 0
                or d_stride < hw_dmin
                or (d_stride % hw_dalign) != 0
                or (d_base % hw_dalign) != 0
            )
            if align_bad:
                fail(
                    1,
                    "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN",
                    f"Tier3SlotDesc {label} ({slot_kind}) violates SYS-1419 >= {hw_dmin} B or {hw_dalign}-byte alignment "
                    f"(row_stride={d_stride}, dram_base=0x{d_base:x})",
                )
            if n_rows > 0:
                h_rows = n_rows
                w_eff = n_cols if n_cols > 0 else 1
                c_eff = n_ch if n_ch > 0 else 1
                row_bytes = w_eff * c_eff * 2
            else:
                h_rows = max(1, d_rps)
                row_bytes = 2
            if d_rps >= 1 and d_stride >= 0:
                stripe_payload = d_rps * row_bytes
                if stripe_payload > _U64_MAX or stripe_payload > d_stride:
                    fail(
                        1,
                        "TIER3_ROW_STRIPE_ROW_OVERFLOW",
                        f"Tier3SlotDesc {label} ({slot_kind}) rows_per_stripe ({d_rps}) * row_bytes ({row_bytes}) "
                        f"exceeds row_stride ({d_stride})",
                    )
            if d_base >= 0 and effective_weight_dram_end > 0 and d_base < effective_weight_dram_end:
                fail(
                    1,
                    "TIER3_ROW_STRIPE_WEIGHT_OVERLAP",
                    f"Tier3SlotDesc {label} ({slot_kind}) dram_base 0x{d_base:x} "
                    f"overlaps weight DRAM [0, 0x{effective_weight_dram_end:x})",
                )
            if h_rows >= 1 and d_rps >= 1 and d_base >= 0 and d_stride >= 0:
                num_stripes = ceil_div_pos(h_rows, d_rps)
                per_ch = ceil_div_pos(num_stripes, BH_DRAM_CHANNELS)
                ch_span = per_ch * d_stride
                if ch_span > _U64_MAX or (d_base + ch_span) > _U64_MAX or (sched_active_l1 * num_stripes) > _U64_MAX:
                    fail(
                        1,
                        "TIER3_ROW_STRIPE_ADDR_OVERFLOW",
                        f"Tier3SlotDesc {label} ({slot_kind}) DRAM address span or tile stripe product overflows u64",
                    )

    # Verify per-layer L1 buffer addresses reside inside the unified [scratch_base .. trisc0_base) data arena.
    lay = spec.l1_layout_defaults
    arena_lo, arena_hi = lay["scratch_base"], lay["trisc0_base"]
    scratch_lo, scratch_hi = arena_lo, arena_hi
    handoff_lo, handoff_hi = arena_lo, arena_hi
    pin_lo, pin_hi = arena_lo, arena_hi
    for lyr in schedule.layers:
        in_in_dram = bool(getattr(lyr, "in_in_dram", False))
        out_in_dram = bool(getattr(lyr, "out_in_dram", False))
        src1_in_dram = bool(getattr(lyr, "src1_in_dram", False))
        src2_in_dram = bool(getattr(lyr, "src2_in_dram", False))
        res_in_dram = bool(getattr(lyr, "res_in_dram", False))
        aux_in_dram = bool(getattr(lyr, "aux_in_dram", False))

        if (not in_in_dram) and not (scratch_lo <= lyr.input_l1_addr < scratch_hi):
            fail(1, "LAYER_INPUT_ADDR", f"Layer {lyr.name} input_l1_addr 0x{lyr.input_l1_addr:x} outside scratch")
        if (not out_in_dram) and not (scratch_lo <= lyr.output_l1_addr < scratch_hi):
            fail(1, "LAYER_OUTPUT_ADDR", f"Layer {lyr.name} output_l1_addr 0x{lyr.output_l1_addr:x} outside scratch")
        if (not in_in_dram) and (not out_in_dram) and lyr.input_l1_addr == lyr.output_l1_addr:
            fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input and output share L1 addr 0x{lyr.input_l1_addr:x}")
        if in_in_dram and out_in_dram:
            in_b, in_shared = _resolve_port_dram_base(
                lyr, ("in_dram_base", "in_dram_addr", "input_dram_base", "input_dram_addr"), lyr.input_l1_addr
            )
            out_b, out_shared = _resolve_port_dram_base(
                lyr, ("out_dram_base", "out_dram_addr", "output_dram_base", "output_dram_addr"), lyr.output_l1_addr
            )
            if not (in_shared and out_shared) and in_b == out_b:
                fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} DRAM input and output share dram_base 0x{in_b:x}")
        if lyr.extra_output_l1_addrs:
            all_outs = ([] if out_in_dram else [lyr.output_l1_addr]) + list(lyr.extra_output_l1_addrs)
            if len(set(all_outs)) != len(all_outs):
                fail(1, "LAYER_MULTI_OUT_ALIAS", f"Layer {lyr.name} horizontal fanout outputs alias in L1")
            for ea in lyr.extra_output_l1_addrs:
                if not (scratch_lo <= ea < scratch_hi):
                    fail(1, "LAYER_EXTRA_OUT_ADDR", f"Layer {lyr.name} extra_output_l1_addr 0x{ea:x} outside scratch")
                if (not in_in_dram) and ea == lyr.input_l1_addr:
                    fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input aliases extra output 0x{ea:x}")
        extra_out_dram_bases = list(getattr(lyr, "extra_out_dram_bases", []) or [])
        if out_in_dram and extra_out_dram_bases:
            out_b0, _ = _resolve_port_dram_base(
                lyr, ("out_dram_base", "out_dram_addr", "output_dram_base", "output_dram_addr"), lyr.output_l1_addr
            )
            all_dram_outs = [out_b0] + [int(x) for x in extra_out_dram_bases]
            if len(set(all_dram_outs)) != len(all_dram_outs):
                fail(1, "LAYER_MULTI_OUT_ALIAS", f"Layer {lyr.name} horizontal fanout outputs alias in DRAM")
            if in_in_dram:
                in_b0, _ = _resolve_port_dram_base(
                    lyr, ("in_dram_base", "in_dram_addr", "input_dram_base", "input_dram_addr"), lyr.input_l1_addr
                )
                for eb in extra_out_dram_bases:
                    if int(eb) == in_b0:
                        fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} DRAM input aliases extra output 0x{int(eb):x}")
        if (not res_in_dram) and lyr.residual_l1_addr != 0:
            if (not out_in_dram) and lyr.residual_l1_addr == lyr.output_l1_addr:
                fail(1, "LAYER_RESIDUAL_CLOBBER", f"Layer {lyr.name} residual overlaps output 0x{lyr.output_l1_addr:x}")
            if not (scratch_lo <= lyr.residual_l1_addr < scratch_hi):
                fail(1, "LAYER_RESIDUAL_ADDR", f"Layer {lyr.name} residual_l1_addr outside scratch")
        if res_in_dram and out_in_dram:
            res_b, res_shared = _resolve_port_dram_base(
                lyr, ("res_dram_base", "res_dram_addr", "residual_dram_base", "residual_dram_addr"), lyr.residual_l1_addr
            )
            out_b, out_shared = _resolve_port_dram_base(
                lyr, ("out_dram_base", "out_dram_addr", "output_dram_base", "output_dram_addr"), lyr.output_l1_addr
            )
            if not (res_shared and out_shared) and res_b == out_b:
                fail(1, "LAYER_RESIDUAL_CLOBBER", f"Layer {lyr.name} DRAM residual overlaps output 0x{out_b:x}")
        if (not src1_in_dram) and lyr.src1_l1_addr != 0 and not (scratch_lo <= lyr.src1_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC1_ADDR", f"Layer {lyr.name} src1_l1_addr outside scratch")
        if (not src2_in_dram) and lyr.src2_l1_addr != 0 and not (scratch_lo <= lyr.src2_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC2_ADDR", f"Layer {lyr.name} src2_l1_addr outside scratch")
        if lyr.bias_l1_bytes > 0:
            if not (handoff_lo <= lyr.bias_l1_addr and lyr.bias_l1_addr + lyr.bias_l1_bytes <= handoff_hi):
                fail(1, "LAYER_BIAS_ADDR", f"Layer {lyr.name} bias outside handoff L1 region")
        if (not aux_in_dram) and lyr.aux_l1_bytes > 0:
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

    # Optional M2 TriscStepV2 Blackhole microkernel hardware limits (top-level or summary.trisc_steps_v2).
    raw_triscs_v2: List[Any] = []
    attr_triscs_v2 = getattr(schedule, "trisc_steps_v2", None)
    if attr_triscs_v2:
        raw_triscs_v2.extend(attr_triscs_v2)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("trisc_steps_v2"), list):
        raw_triscs_v2.extend(schedule.summary["trisc_steps_v2"])

    for idx, item in enumerate(raw_triscs_v2):
        if not isinstance(item, (dict, TriscStepV2)) and not hasattr(item, "replay_len"):
            fail(2, "TRISC_V2_MALFORMED", f"Malformed trisc_steps_v2 entry: {item!r}")
            continue
        step_idx_raw = _get_field(item, "step_idx", idx)
        step_lbl = step_idx_raw if (_is_int(step_idx_raw) and step_idx_raw >= 0) else idx
        t0 = _parse_u64(_get_field(item, "t0_trips", 0), 0)
        t1 = _parse_u64(_get_field(item, "t1_trips", 0), 0)
        t2 = _parse_u64(_get_field(item, "t2_trips", 0), 0)
        replay_len = _parse_u64(_get_field(item, "replay_len", 0), 0)
        substrip_k = _parse_u64(_get_field(item, "substrip_k_tiles", 0), 0)
        nt_rows = _parse_u64(_get_field(item, "nt_rows", 0), 0)
        dst_h0 = _parse_u64(_get_field(item, "dst_rows_half0", 0), 0)
        dst_h1 = _parse_u64(_get_field(item, "dst_rows_half1", 0), 0)
        out_fmt_raw = _get_field(item, "out_format", None)
        out_fmt = _pack_fmt_code(out_fmt_raw)
        single_cb = bool(_get_field(item, "single_cb_producer", True))
        bounded = bool(_get_field(item, "bounded_wait", True))

        if any(v is None for v in (t0, t1, t2, replay_len, substrip_k, nt_rows, dst_h0, dst_h1)):
            fail(2, "TRISC_V2_MALFORMED", f"TriscStepV2 step {step_lbl} has negative or out-of-range fields")
        t0_u = t0 if t0 is not None else 0
        t1_u = t1 if t1 is not None else 0
        t2_u = t2 if t2 is not None else 0
        rep_u = replay_len if replay_len is not None else 0
        k_u = substrip_k if substrip_k is not None else 0
        nt_u = nt_rows if nt_rows is not None else 0
        h0_u = dst_h0 if dst_h0 is not None else 0
        h1_u = dst_h1 if dst_h1 is not None else 0

        if hz.require_trisc_equal_trips and not (t0_u == t1_u == t2_u):
            fail(2, "TRISC_TRIP_MISMATCH", f"TriscStepV2 step {step_lbl} trips differ: T0={t0_u}, T1={t1_u}, T2={t2_u}")
        if rep_u > BH_REPLAY_BUF_MAX:
            fail(2, "BH_REPLAY_BUF_OVERFLOW", f"TriscStepV2 step {step_lbl} replay_len={rep_u} exceeds 32-entry TTI_REPLAY buffer")
        if k_u == 0 or k_u > BH_BFP_MAX_SUBSTRIP_K_TILES or (k_u % BH_BFP_K_TILE_MULT) != 0:
            fail(
                2,
                "BH_BFP_65536_DATUM_OVERFLOW",
                f"TriscStepV2 step {step_lbl} substrip_k_tiles={k_u} violates Blackhole 65536-datum BFP limit (1..=256, mult 4)",
            )
        if nt_u == 0 or nt_u > BH_SETADCXX_MAX_ROWS or (nt_u % BH_SETADCXX_ROW_MULT) != 0:
            fail(
                2,
                "BH_SETADCXX_64ROW_OVERFLOW",
                f"TriscStepV2 step {step_lbl} nt_rows={nt_u} violates SETADCXX 64-row limit (1..=64, mult 8)",
            )
        if h0_u > BH_DST_HALF_MAX_ROWS or h1_u > BH_DST_HALF_MAX_ROWS:
            fail(
                2,
                "BH_DST_DOUBLE_BUF_OVERFLOW",
                f"TriscStepV2 step {step_lbl} DST halves ({h0_u}, {h1_u}) exceed 256-row half limit",
            )
        if not pack_format_valid(out_fmt):
            fail(2, "BH_UNSUPPORTED_PACK_FMT", f"TriscStepV2 step {step_lbl} unsupported PACR out_format {out_fmt_raw!r}")
        if hz.require_single_cb_producer and not single_cb:
            fail(2, "CB_MULTIPLE_PRODUCERS", f"TriscStepV2 step {step_lbl} violates single CB producer rule")
        if hz.require_bounded_waits and not bounded:
            fail(2, "UNBOUNDED_TRISC_WAIT", f"TriscStepV2 step {step_lbl} lacks bounded wait")

    # Optional M3 48 KiB Double-Buffered Ping-Pong OverlayOpV2 (top-level or summary.overlays_v2).
    raw_overlays_v2: List[Any] = []
    attr_overlays_v2 = getattr(schedule, "overlays_v2", None)
    if attr_overlays_v2:
        raw_overlays_v2.extend(attr_overlays_v2)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("overlays_v2"), list):
        raw_overlays_v2.extend(schedule.summary["overlays_v2"])

    for idx, item in enumerate(raw_overlays_v2):
        if not isinstance(item, (dict, OverlayOpV2)) and not hasattr(item, "slot0_addr"):
            fail(2, "OVERLAY_V2_MALFORMED", f"Malformed overlays_v2 entry: {item!r}")
            continue
        step_idx_raw = _get_field(item, "step_idx", idx)
        step_lbl = step_idx_raw if (_is_int(step_idx_raw) and step_idx_raw >= 0) else idx
        slot_u = _parse_u64(_get_field(item, "slot_idx", 0), 0)
        prev_u = _parse_u64(_get_field(item, "prev_executing_slot", 255), 255)
        s0 = _parse_u64(_get_field(item, "slot0_addr", 0), 0)
        s1 = _parse_u64(_get_field(item, "slot1_addr", 0), 0)
        sb = _parse_u64(_get_field(item, "slot_bytes", 0), 0)
        lb = _parse_u64(_get_field(item, "load_bytes", 0), 0)
        l1e_raw = _get_field(item, "l1_end", None)
        l1e = _parse_u64(l1e_raw, l1_end) if l1e_raw is not None else l1_end
        emits_icache = bool(_get_field(item, "emits_icache_invalidate", False))

        prev_oob = prev_u is None or prev_u > 255
        if any(v is None for v in (slot_u, s0, s1, sb, lb, l1e)) or prev_oob:
            fail(2, "OVERLAY_V2_MALFORMED", f"OverlayOpV2 step {step_lbl} has negative or out-of-range fields")

        slot_val = slot_u if slot_u is not None else 255
        slot_u8 = slot_val if slot_val <= 255 else 255
        prev_u8 = prev_u if (prev_u is not None and prev_u <= 255) else 255
        s0_u = s0 if s0 is not None else 0
        s1_u = s1 if s1 is not None else 0
        sb_u = sb if sb is not None else 0
        lb_u = lb if lb is not None else 0
        l1e_u = l1e if l1e is not None else l1_end

        if slot_val > 1:
            fail(2, "BH_OVERLAY_INVALID_SLOT", f"OverlayOpV2 step {step_lbl} invalid slot_idx={slot_val} (must be 0 or 1)")
        elif slot_u8 == prev_u8:
            fail(2, "BH_OVERLAY_CLOBBERS_ACTIVE_SLOT", f"OverlayOpV2 step {step_lbl} slot_idx={slot_u8} clobbers active prev_executing_slot={prev_u8}")
        if sb_u == 0 or sb_u > BH_OVERLAY_SLOT_MAX_BYTES or lb_u == 0 or lb_u > sb_u:
            fail(
                2,
                "BH_OVERLAY_SIZE_EXCEEDS_48K",
                f"OverlayOpV2 step {step_lbl} load_bytes={lb_u} / slot_bytes={sb_u} violates 1..={BH_OVERLAY_SLOT_MAX_BYTES} B (48 KiB) limit",
            )
        s0_end = s0_u + sb_u
        s1_end = s1_u + sb_u
        slots_bad = (
            l1_align == 0
            or l1e_u > l1_end
            or l1e_u < arc_hi
            or s0_u < arc_hi
            or s1_u < arc_hi
            or s0_end > _U64_MAX
            or s1_end > _U64_MAX
            or s0_end > l1e_u
            or s1_end > l1e_u
            or (s0_u % l1_align) != 0
            or (s1_u % l1_align) != 0
            or (sb_u % l1_align) != 0
            or _ranges_overlap(s0_u, s0_end, s1_u, s1_end)
        )
        if slots_bad:
            fail(
                2,
                "BH_OVERLAY_SLOTS_OVERLAP_OR_UNALIGNED",
                f"OverlayOpV2 step {step_lbl} slots [0x{s0_u:x}, +0x{sb_u:x}) and [0x{s1_u:x}, +0x{sb_u:x}) overlap, unaligned, or OOB",
            )
        if hz.require_overlay_icache_invalidate and not emits_icache:
            fail(
                2,
                "BH_OVERLAY_V2_MISSING_ICACHE_INV",
                f"OverlayOpV2 step {step_lbl} missing mandatory RISCV_IC_INVALIDATE",
            )

    if len(violations) == l2_v_before:
        passed.append("L2_BLACKHOLE_SILICON_HAZARD_AND_PROTOCOL_SOUNDNESS")

    # =========================================================================
    # LEVEL 3: Cross-Tile Deadlock Freedom (Kahn Monotonic Barrier DAG)
    # =========================================================================
    l3_v_before = len(violations)
    expected_tiles = set(range(schedule.active_tiles))
    barrier_map: Dict[str, int] = {}
    barrier_deps: Dict[str, List[str]] = {}
    raw_subgrids: List[Any] = []
    prev_seq = 0

    for b in schedule.barriers:
        if b.barrier_id in barrier_map:
            fail(3, "DUPLICATE_BARRIER_ID", f"Duplicate barrier_id {b.barrier_id!r}")
        barrier_map[b.barrier_id] = b.seq_id
        barrier_deps[b.barrier_id] = list(b.depends_on_barriers)

        tm = getattr(b, "tile_mask", None)
        if isinstance(tm, list) and len(tm) > 0:
            raw_subgrids.append(
                {
                    "barrier_id": b.barrier_id,
                    "seq_id": b.seq_id,
                    "tile_mask": list(tm),
                    "bounded_wait": b.bounded_wait,
                }
            )
            continue

        if b.seq_id <= prev_seq:
            fail(
                3,
                "BARRIER_SEQ_NON_MONOTONIC",
                f"Barrier {b.barrier_id!r} seq_id={b.seq_id} <= previous {prev_seq} (violates Kahn monotonicity)",
            )
        prev_seq = b.seq_id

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

    # Optional M2 Subgrid Barriers over 128-bit TileMask.
    attr_subgrids = getattr(schedule, "subgrid_barriers", None)
    if attr_subgrids:
        raw_subgrids.extend(attr_subgrids)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("subgrid_barriers"), list):
        raw_subgrids.extend(schedule.summary["subgrid_barriers"])

    active_mask = TileMask.from_active_tiles(max(0, schedule.active_tiles))
    parsed_subgrids: List[Tuple[str, SubgridBarrier]] = []
    for idx, item in enumerate(raw_subgrids):
        if not isinstance(item, (dict, SubgridBarrier)) and not hasattr(item, "seq_id"):
            fail(3, "SUBGRID_BARRIER_MALFORMED", f"Malformed subgrid_barriers entry: {item!r}")
            continue
        label = str(_get_field(item, "barrier_id", "") or f"subgrid_{idx}")
        entry_bad = False
        seq_raw = _get_field(item, "seq_id", None)
        seq = _parse_u64(seq_raw, 0) if seq_raw is not None else None
        if seq is None or seq < 1:
            entry_bad = True
            fail(3, "SUBGRID_BARRIER_NONPOSITIVE_SEQ", f"SubgridBarrier {label} has non-positive or invalid seq_id={seq_raw!r}")
            seq_u = 0
        else:
            seq_u = seq

        mask = TileMask.empty()
        if isinstance(item, SubgridBarrier):
            mask = item.mask
            if not mask.is_non_empty():
                entry_bad = True
                fail(3, "SUBGRID_BARRIER_EMPTY_MASK", f"SubgridBarrier {label} has empty 128-bit TileMask")
            elif not mask.is_subset_of(active_mask):
                entry_bad = True
                fail(3, "SUBGRID_BARRIER_OOB_TILE", f"SubgridBarrier {label} mask exceeds active grid 0..{schedule.active_tiles}")
        else:
            tile_mask_raw = _get_field(item, "tile_mask", None)
            mask_lo_raw = _get_field(item, "mask_lo", None)
            mask_hi_raw = _get_field(item, "mask_hi", None)
            if tile_mask_raw is not None:
                if not isinstance(tile_mask_raw, list) or not all(_is_int(t) for t in tile_mask_raw):
                    entry_bad = True
                    fail(3, "SUBGRID_BARRIER_MALFORMED", f"SubgridBarrier {label} has malformed tile_mask")
                else:
                    oob = False
                    for t in tile_mask_raw:
                        if t < 0 or t >= AT_MAX_TILES or t >= schedule.active_tiles:
                            oob = True
                        else:
                            mask = mask.union(TileMask.from_tile(t))
                    if oob:
                        entry_bad = True
                        fail(3, "SUBGRID_BARRIER_OOB_TILE", f"SubgridBarrier {label} references tile outside active grid 0..{schedule.active_tiles}")
                    elif not mask.is_non_empty():
                        entry_bad = True
                        fail(3, "SUBGRID_BARRIER_EMPTY_MASK", f"SubgridBarrier {label} has empty tile_mask")
            elif mask_lo_raw is not None or mask_hi_raw is not None:
                lo = _parse_u64(mask_lo_raw, 0)
                hi = _parse_u64(mask_hi_raw, 0)
                if lo is None or hi is None:
                    entry_bad = True
                    fail(3, "SUBGRID_BARRIER_MALFORMED", f"SubgridBarrier {label} has invalid mask_lo/mask_hi")
                else:
                    mask = TileMask(lo, hi)
                    if not mask.is_non_empty():
                        entry_bad = True
                        fail(3, "SUBGRID_BARRIER_EMPTY_MASK", f"SubgridBarrier {label} has empty 128-bit TileMask")
                    elif not mask.is_subset_of(active_mask):
                        entry_bad = True
                        fail(3, "SUBGRID_BARRIER_OOB_TILE", f"SubgridBarrier {label} mask exceeds active grid 0..{schedule.active_tiles}")
            else:
                entry_bad = True
                fail(3, "SUBGRID_BARRIER_EMPTY_MASK", f"SubgridBarrier {label} missing tile_mask and mask_lo/mask_hi")

        bounded = bool(_get_field(item, "bounded_wait", True))
        if hz.require_bounded_waits and not bounded:
            entry_bad = True
            fail(3, "SUBGRID_BARRIER_UNBOUNDED_WAIT", f"SubgridBarrier {label} lacks bounded wait")

        parsed_subgrids.append((label, SubgridBarrier(0 if entry_bad else seq_u, mask, bounded)))

    for i in range(len(parsed_subgrids)):
        lbl_a, a = parsed_subgrids[i]
        if a.seq_id == 0:
            continue
        for j in range(i + 1, len(parsed_subgrids)):
            lbl_b, b = parsed_subgrids[j]
            if b.seq_id == 0:
                continue
            if a.mask.intersects(b.mask) and a.seq_id >= b.seq_id:
                fail(
                    3,
                    "SUBGRID_BARRIER_SEQ_NON_MONOTONIC",
                    f"Overlapping subgrid barriers {lbl_a} (seq {a.seq_id}) and {lbl_b} (seq {b.seq_id}) violate per-tile monotonicity",
                )

    # Optional M2 O(|E|) Topological-Rank Collective Deadlock-Freedom Certificate.
    raw_dag = getattr(schedule, "collective_dag", None)
    if raw_dag is None and isinstance(schedule.summary, dict):
        raw_dag = schedule.summary.get("collective_dag")
    if raw_dag is not None:
        if not isinstance(raw_dag, dict):
            fail(3, "COLLECTIVE_DAG_MALFORMED", f"Malformed collective_dag: {raw_dag!r}")
        else:
            num_nodes_raw = raw_dag.get("num_nodes")
            ranks_raw = raw_dag.get("ranks", [])
            edges_raw = raw_dag.get("edges", [])
            if (
                not _is_int(num_nodes_raw)
                or num_nodes_raw < 0
                or num_nodes_raw > _U32_MAX
                or not isinstance(ranks_raw, list)
                or not isinstance(edges_raw, list)
            ):
                fail(3, "COLLECTIVE_DAG_MALFORMED", f"Malformed collective_dag header/lists: {raw_dag!r}")
            else:
                n_nodes = int(num_nodes_raw)
                parsed_ranks: List[int] = []
                ranks_ok = True
                for ridx, rv in enumerate(ranks_raw):
                    if rv is None:
                        ranks_ok = False
                        fail(3, "COLLECTIVE_DAG_MALFORMED", f"Collective DAG rank[{ridx}] is null")
                    else:
                        ru = _parse_u64(rv, 0)
                        if ru is None:
                            ranks_ok = False
                            fail(3, "COLLECTIVE_DAG_MALFORMED", f"Collective DAG rank[{ridx}] invalid: {rv!r}")
                        else:
                            parsed_ranks.append(ru)
                if len(ranks_raw) != n_nodes:
                    fail(
                        3,
                        "COLLECTIVE_DAG_RANK_LEN_MISMATCH",
                        f"Collective DAG ranks.len()={len(ranks_raw)} != num_nodes={n_nodes}",
                    )
                for eidx, e in enumerate(edges_raw):
                    if not isinstance(e, (dict, CollectiveEdge)):
                        fail(3, "COLLECTIVE_DAG_MALFORMED", f"Collective DAG edge {eidx} malformed")
                        continue
                    src = _get_field(e, "src", None)
                    dst = _get_field(e, "dst", None)
                    noc_raw = _get_field(e, "noc_id", 0)
                    if not _is_int(src) or not _is_int(dst):
                        fail(3, "COLLECTIVE_DAG_MALFORMED", f"Collective DAG edge {eidx} non-integer src/dst")
                        continue
                    noc = _noc_channel_code(noc_raw, 0)
                    nodes_ok = 0 <= src < n_nodes and 0 <= dst < n_nodes
                    if not nodes_ok:
                        fail(
                            3,
                            "COLLECTIVE_DAG_NODE_OOB",
                            f"Collective DAG edge {eidx} ({src} -> {dst}) out of bounds for num_nodes={n_nodes}",
                        )
                    if noc > COLLECTIVE_CH_CREDIT:
                        fail(
                            3,
                            "COLLECTIVE_DAG_INVALID_CHANNEL",
                            f"Collective DAG edge {eidx} has invalid channel {noc_raw!r}",
                        )
                    if nodes_ok and ranks_ok and len(parsed_ranks) == n_nodes:
                        if parsed_ranks[src] >= parsed_ranks[dst]:
                            fail(
                                3,
                                "COLLECTIVE_DAG_RANK_NOT_INCREASING",
                                f"Collective DAG edge {eidx} ({src} -> {dst} ch={noc}) violates strict rank increase: "
                                f"rank[{src}]={parsed_ranks[src]} >= rank[{dst}]={parsed_ranks[dst]}",
                            )

    if len(violations) == l3_v_before:
        passed.append("L3_KAHN_CROSS_TILE_DEADLOCK_FREEDOM")

    # =========================================================================
    # LEVEL 4: Logical Tensor Semantic Equivalence
    # =========================================================================
    l4_v_before = len(violations)
    tile_d = spec.compute.tile_dim
    k_mult = tile_d * spec.compute.k_tile_multiple

    for lyr in schedule.layers:
        in_in_dram = bool(getattr(lyr, "in_in_dram", False))
        out_in_dram = bool(getattr(lyr, "out_in_dram", False))
        src1_in_dram = bool(getattr(lyr, "src1_in_dram", False))
        src2_in_dram = bool(getattr(lyr, "src2_in_dram", False))
        res_in_dram = bool(getattr(lyr, "res_in_dram", False))
        aux_in_dram = bool(getattr(lyr, "aux_in_dram", False))

        # Tier-3 DRAM row-stripe SYS-1419 & alignment checks on ANY op with DRAM activation ports.
        dram_ports = (
            (
                "in",
                in_in_dram,
                ("in_dram_base", "in_dram_addr", "input_dram_base", "input_dram_addr"),
                ("in_row_stride", "in_dram_row_stride", "in_dram_stride"),
                ("in_rows_per_stripe", "in_dram_rows_per_stripe", "in_dram_rps"),
                lyr.input_l1_addr,
                0,
            ),
            (
                "out",
                out_in_dram,
                ("out_dram_base", "out_dram_addr", "output_dram_base", "output_dram_addr"),
                ("out_row_stride", "out_dram_row_stride", "out_dram_stride"),
                ("out_rows_per_stripe", "out_dram_rows_per_stripe", "out_dram_rps"),
                lyr.output_l1_addr,
                0,
            ),
            (
                "src1",
                src1_in_dram,
                ("src1_dram_base", "src1_dram_addr"),
                ("src1_row_stride", "src1_dram_row_stride", "src1_dram_stride"),
                ("src1_rows_per_stripe", "src1_dram_rows_per_stripe", "src1_dram_rps"),
                lyr.src1_l1_addr,
                0,
            ),
            (
                "src2",
                src2_in_dram,
                ("src2_dram_base", "src2_dram_addr"),
                ("src2_row_stride", "src2_dram_row_stride", "src2_dram_stride"),
                ("src2_rows_per_stripe", "src2_dram_rows_per_stripe", "src2_dram_rps"),
                lyr.src2_l1_addr,
                1,
            ),
            (
                "res",
                res_in_dram,
                ("res_dram_base", "res_dram_addr", "residual_dram_base", "residual_dram_addr"),
                ("res_row_stride", "res_dram_row_stride", "res_dram_stride"),
                ("res_rows_per_stripe", "res_dram_rows_per_stripe", "res_dram_rps"),
                lyr.residual_l1_addr,
                0,
            ),
        )
        for port_name, enabled, base_names, stride_names, rps_names, l1_addr, default_rps in dram_ports:
            if not enabled:
                continue
            d_base, _ = _resolve_port_dram_base(lyr, base_names, l1_addr)
            d_stride = _resolve_port_int(lyr, stride_names, "row_stride", 0)
            d_rps = _resolve_port_int(lyr, rps_names, "rows_per_stripe", default_rps)
            port_bad = False
            if d_rps < 1:
                port_bad = True
                fail(
                    4,
                    "TIER3_LAYER_ROWS_PER_STRIPE_INVALID",
                    f"Layer {lyr.name} ({lyr.op_kind}) {port_name}_rows_per_stripe={d_rps} must be >= 1",
                )
            if hw_dalign <= 0 or d_stride < hw_dmin or (d_stride % hw_dalign) != 0:
                port_bad = True
                fail(
                    4,
                    "TIER3_LAYER_ROW_STRIDE_INVALID",
                    f"Layer {lyr.name} ({lyr.op_kind}) {port_name}_row_stride={d_stride} "
                    f"must be >= {hw_dmin} B (SYS-1419) and {hw_dalign}-byte aligned",
                )
            elif d_rps >= 1 and ((d_rps * 2) > _U64_MAX or (d_rps * 2) > d_stride):
                port_bad = True
                fail(
                    4,
                    "TIER3_LAYER_ROW_STRIDE_INVALID",
                    f"Layer {lyr.name} ({lyr.op_kind}) {port_name}_rows_per_stripe ({d_rps}) * 2 "
                    f"exceeds {port_name}_row_stride ({d_stride})",
                )
            if d_base < 0 or hw_dalign <= 0 or (d_base % hw_dalign) != 0:
                port_bad = True
                fail(
                    4,
                    "TIER3_LAYER_DRAM_BASE_UNALIGNED",
                    f"Layer {lyr.name} ({lyr.op_kind}) {port_name}_dram_base={d_base} "
                    f"must be non-negative and {hw_dalign}-byte aligned",
                )
            if effective_weight_dram_end > 0 and d_base >= 0 and d_base < effective_weight_dram_end:
                port_bad = True
                fail(
                    4,
                    "TIER3_LAYER_WEIGHT_DRAM_OVERLAP",
                    f"Layer {lyr.name} ({lyr.op_kind}) {port_name}_dram_base 0x{d_base:x} "
                    f"overlaps weight DRAM [0, 0x{effective_weight_dram_end:x})",
                )
            if not port_bad:
                h_est = max(1, lyr.m_logical)
                num_stripes = ceil_div_pos(h_est, d_rps)
                per_ch = ceil_div_pos(num_stripes, BH_DRAM_CHANNELS)
                ch_span = per_ch * d_stride
                if ch_span > _U64_MAX or (d_base + ch_span) > _U64_MAX or (sched_active_l1 * num_stripes) > _U64_MAX:
                    fail(
                        4,
                        "TIER3_LAYER_ROW_STRIDE_INVALID",
                        f"Layer {lyr.name} ({lyr.op_kind}) {port_name} DRAM address span overflows u64",
                    )

        if out_in_dram:
            ex_bases = list(getattr(lyr, "extra_out_dram_bases", []) or [])
            ex_strides = list(getattr(lyr, "extra_out_dram_row_strides", []) or [])
            ex_rps = list(getattr(lyr, "extra_out_dram_rows_per_stripe", []) or [])
            for ei, eb in enumerate(ex_bases):
                e_stride = int(ex_strides[ei]) if ei < len(ex_strides) else 0
                e_rps = int(ex_rps[ei]) if ei < len(ex_rps) else 0
                if e_rps < 1:
                    fail(4, "TIER3_LAYER_ROWS_PER_STRIPE_INVALID", f"Layer {lyr.name} extra_out[{ei}] rps={e_rps} < 1")
                if hw_dalign <= 0 or e_stride < hw_dmin or (e_stride % hw_dalign) != 0:
                    fail(4, "TIER3_LAYER_ROW_STRIDE_INVALID", f"Layer {lyr.name} extra_out[{ei}] stride={e_stride} invalid")
                if int(eb) < 0 or hw_dalign <= 0 or (int(eb) % hw_dalign) != 0:
                    fail(4, "TIER3_LAYER_DRAM_BASE_UNALIGNED", f"Layer {lyr.name} extra_out[{ei}] base={eb} unaligned")
                if effective_weight_dram_end > 0 and int(eb) >= 0 and int(eb) < effective_weight_dram_end:
                    fail(4, "TIER3_LAYER_WEIGHT_DRAM_OVERLAP", f"Layer {lyr.name} extra_out[{ei}] overlaps weight DRAM")

        if aux_in_dram:
            aux_base = int(getattr(lyr, "aux_dram_base", 0))
            aux_bytes = int(getattr(lyr, "aux_dram_bytes", 0))
            if aux_base < 0 or hw_dalign <= 0 or (aux_base % hw_dalign) != 0:
                fail(
                    4,
                    "TIER3_LAYER_DRAM_BASE_UNALIGNED",
                    f"Layer {lyr.name} ({lyr.op_kind}) aux_dram_base={aux_base} "
                    f"must be non-negative and {hw_dalign}-byte aligned",
                )
            if effective_weight_dram_end > 0 and aux_base >= 0 and aux_base < effective_weight_dram_end:
                fail(
                    4,
                    "TIER3_LAYER_WEIGHT_DRAM_OVERLAP",
                    f"Layer {lyr.name} ({lyr.op_kind}) aux_dram_base 0x{aux_base:x} "
                    f"overlaps weight DRAM [0, 0x{effective_weight_dram_end:x})",
                )
            if aux_bytes < 0 or (aux_base >= 0 and (aux_base + aux_bytes) > _U64_MAX):
                fail(
                    4,
                    "TIER3_LAYER_AUX_BYTES_INVALID",
                    f"Layer {lyr.name} ({lyr.op_kind}) aux_dram_bytes={aux_bytes} must be >= 0 and not overflow u64",
                )

        if lyr.op_kind == "ROPE":
            if lyr.num_q_heads <= 0 or lyr.head_dim <= 0 or (lyr.head_dim % 2) != 0:
                fail(4, "ROPE_INVALID_SHAPE", f"Layer {lyr.name} invalid RoPE heads/dim")
            bv = max(1, int(getattr(lyr, "batch_views", 1)))
            seq_per_view = (lyr.m_logical // bv) if (bv > 1 and lyr.m_logical > 0 and (lyr.m_logical % bv) == 0) else lyr.m_logical
            rope_style_up = str(getattr(lyr, "rope_style", "THETA") or "THETA").strip().upper()
            has_alt_cos_sin = (
                aux_in_dram
                or src1_in_dram
                or src2_in_dram
                or (rope_style_up != "THETA" and rope_style_up != "" and lyr.src1_l1_addr != 0)
            )
            if (not has_alt_cos_sin) and lyr.aux_l1_bytes < seq_per_view * lyr.head_dim * 4:
                fail(4, "ROPE_AUX_TOO_SMALL", f"Layer {lyr.name} RoPE table smaller than seq*head_dim*4")
            continue
        if lyr.op_kind == "BMM":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "BMM_INVALID_HEADS", f"Layer {lyr.name} invalid BMM heads ha={lyr.num_q_heads} hb={lyr.num_kv_heads}")
            if (not src1_in_dram) and lyr.src1_l1_addr == 0:
                fail(4, "BMM_MISSING_SRC1", f"Layer {lyr.name} BMM missing RHS tensor address")
            continue
        if lyr.op_kind == "FLASH_ATTN":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "ATTN_INVALID_GQA", f"Layer {lyr.name} invalid GQA heads hq={lyr.num_q_heads} hkv={lyr.num_kv_heads}")
            if ((not src1_in_dram) and lyr.src1_l1_addr == 0) or ((not src2_in_dram) and lyr.src2_l1_addr == 0):
                fail(4, "ATTN_MISSING_KV", f"Layer {lyr.name} FLASH_ATTN missing K/V address")
            continue
        if lyr.op_kind == "FOCUS_S2D":
            if (
                lyr.im2col_h_in <= 0
                or lyr.im2col_w_in <= 0
                or (lyr.im2col_h_in % 2) != 0
                or (lyr.im2col_w_in % 2) != 0
                or lyr.im2col_c_in <= 0
            ):
                fail(
                    4,
                    "FOCUS_S2D_INVALID_INPUT_SHAPE",
                    f"Layer {lyr.name} FOCUS_S2D requires positive even H_in/W_in and positive C_in "
                    f"(got H={lyr.im2col_h_in} W={lyr.im2col_w_in} C={lyr.im2col_c_in})",
                )
            elif lyr.im2col_h_out != (lyr.im2col_h_in // 2) or lyr.im2col_w_out != (lyr.im2col_w_in // 2):
                fail(
                    4,
                    "FOCUS_S2D_INVALID_OUTPUT_SPATIAL",
                    f"Layer {lyr.name} FOCUS_S2D output spatial ({lyr.im2col_h_out}, {lyr.im2col_w_out}) "
                    f"!= ({lyr.im2col_h_in // 2}, {lyr.im2col_w_in // 2})",
                )
            if lyr.n_logical != 4 * lyr.im2col_c_in:
                fail(
                    4,
                    "FOCUS_S2D_OUT_CHANNELS",
                    f"Layer {lyr.name} FOCUS_S2D n_logical={lyr.n_logical} != 4*c_in ({4 * lyr.im2col_c_in})",
                )
            if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                fail(
                    4,
                    "FOCUS_S2D_OUT_ROWS",
                    f"Layer {lyr.name} FOCUS_S2D m_logical={lyr.m_logical} != h_out*w_out",
                )
            continue
        if lyr.op_kind == "SLICE":
            s_dim = int(getattr(lyr, "slice_dim", 0))
            s_start = int(getattr(lyr, "slice_start", 0))
            s_len = int(getattr(lyr, "slice_len", 0))
            s_rows = int(getattr(lyr, "slice_src_rows", 0))
            s_cols = int(getattr(lyr, "slice_src_cols", 0))
            slice_bad = (
                lyr.m_logical <= 0
                or lyr.n_logical <= 0
                or s_dim not in (0, 1)
                or s_len <= 0
                or s_start < 0
            )
            if not slice_bad:
                if s_dim == 0:
                    if s_rows < 0 or (s_rows > 0 and (s_start + s_len) > s_rows) or lyr.m_logical != s_len:
                        slice_bad = True
                else:
                    if s_cols < 0 or (s_cols > 0 and (s_start + s_len) > s_cols) or lyr.n_logical != s_len:
                        slice_bad = True
            if slice_bad:
                fail(
                    4,
                    "SLICE_INVALID_BOUNDS",
                    f"Layer {lyr.name} SLICE invalid bounds "
                    f"(m={lyr.m_logical} n={lyr.n_logical} dim={s_dim} start={s_start} len={s_len} "
                    f"src=({s_rows},{s_cols}))",
                )
            continue
        if lyr.op_kind == "TRANSPOSE":
            perm = list(getattr(lyr, "transpose_perm", []) or [])
            in_shape = list(getattr(lyr, "transpose_in_shape", []) or [])
            ndim = len(perm)
            trans_bad = (
                lyr.m_logical <= 0
                or lyr.n_logical <= 0
                or ndim < 1
                or ndim > 4
                or len(in_shape) != ndim
            )
            if not trans_bad:
                seen_ax: Set[int] = set()
                for ax in perm:
                    if (not _is_int(ax)) or ax < 0 or ax >= ndim or ax in seen_ax:
                        trans_bad = True
                        break
                    seen_ax.add(ax)
            if not trans_bad:
                prod = 1
                for d in in_shape:
                    if (not _is_int(d)) or d <= 0:
                        trans_bad = True
                        break
                    prod *= d
                if not trans_bad and prod != (lyr.m_logical * lyr.n_logical):
                    trans_bad = True
            if trans_bad:
                fail(
                    4,
                    "TRANSPOSE_INVALID_PERM",
                    f"Layer {lyr.name} TRANSPOSE invalid perm {perm!r} / in_shape {in_shape!r} "
                    f"for ({lyr.m_logical}, {lyr.n_logical})",
                )
            continue
        if lyr.op_kind in (
            "NORM",
            "GATED_ACT",
            "IM2COL",
            "CONCAT_C",
            "POOL2D",
            "RESIZE",
            "GRID_SAMPLE",
            "GATHER",
            "ADARMS_NORM",
            "DRAM_SPILL",
            "DRAM_LOAD",
        ):
            if (
                lyr.op_kind == "GATED_ACT"
                and (not _is_gated_act_unary_mode(getattr(lyr, "gated_mode", "NONE")))
                and (not src1_in_dram)
                and lyr.src1_l1_addr == 0
            ):
                fail(4, "GATED_MISSING_SRC1", f"Layer {lyr.name} GATED_ACT missing src1")
            if lyr.op_kind == "IM2COL":
                if lyr.im2col_kh <= 0 or lyr.im2col_kw <= 0 or lyr.im2col_sh <= 0 or lyr.im2col_sw <= 0:
                    fail(4, "IM2COL_INVALID_PARAMS", f"Layer {lyr.name} invalid Im2Col kernel/stride")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "IM2COL_OUT_ROWS", f"Layer {lyr.name} m_logical != h_out * w_out")
                if lyr.n_logical != lyr.im2col_kh * lyr.im2col_kw * lyr.im2col_c_in:
                    fail(4, "IM2COL_OUT_COLS", f"Layer {lyr.name} n_logical != kh * kw * c_in")
            if lyr.op_kind == "CONCAT_C":
                if ((not src1_in_dram) and lyr.src1_l1_addr == 0) or lyr.concat_c0 + lyr.concat_c1 != lyr.n_logical:
                    fail(4, "CONCAT_INVALID_CHANNELS", f"Layer {lyr.name} invalid ConcatC channels")
            if lyr.op_kind == "POOL2D":
                if lyr.im2col_kh <= 0 or lyr.im2col_kw <= 0 or lyr.im2col_sh <= 0 or lyr.im2col_sw <= 0:
                    fail(4, "POOL2D_INVALID_PARAMS", f"Layer {lyr.name} invalid Pool2d kernel/stride")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "POOL2D_OUT_ROWS", f"Layer {lyr.name} Pool2d m_logical != h_out * w_out")
                if lyr.n_logical != lyr.im2col_c_in:
                    fail(4, "POOL2D_OUT_CHANNELS", f"Layer {lyr.name} Pool2d n_logical != c_in")
            if lyr.op_kind == "RESIZE":
                if lyr.im2col_h_out <= 0 or lyr.im2col_w_out <= 0 or lyr.im2col_c_in <= 0:
                    fail(4, "RESIZE_INVALID_PARAMS", f"Layer {lyr.name} invalid Resize output shape")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "RESIZE_OUT_ROWS", f"Layer {lyr.name} Resize m_logical != h_out * w_out")
                if lyr.n_logical != lyr.im2col_c_in:
                    fail(4, "RESIZE_OUT_CHANNELS", f"Layer {lyr.name} Resize n_logical != c_in")
            if lyr.op_kind == "GRID_SAMPLE":
                if (not src1_in_dram) and lyr.src1_l1_addr == 0:
                    fail(4, "GRID_SAMPLE_MISSING_GRID", f"Layer {lyr.name} GridSample missing grid L1 addr")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "GRID_SAMPLE_OUT_ROWS", f"Layer {lyr.name} GridSample m_logical != h_out * w_out")
            if lyr.op_kind == "GATHER":
                if (
                    (not src1_in_dram)
                    and lyr.src1_l1_addr == 0
                    and lyr.aux_l1_bytes <= 0
                    and not (aux_in_dram and int(getattr(lyr, "aux_dram_bytes", 0)) > 0)
                ):
                    fail(4, "GATHER_MISSING_SOURCE", f"Layer {lyr.name} Gather missing table/index source")
            if lyr.op_kind in ("ADARMS_NORM", "DRAM_SPILL", "DRAM_LOAD"):
                if lyr.m_logical <= 0 or lyr.n_logical <= 0:
                    fail(4, "EXT_OP_INVALID_SHAPE", f"Layer {lyr.name} {lyr.op_kind} non-positive shape")
            continue

        is_conv_stream = lyr.op_kind == "CONV2D_STREAM"
        if is_conv_stream:
            dh_opt = _get_first_opt_int(lyr, ("conv_dh", "im2col_dh"))
            dw_opt = _get_first_opt_int(lyr, ("conv_dw", "im2col_dw"))
            dh = dh_opt if dh_opt is not None else 1
            dw = dw_opt if dw_opt is not None else 1
            if (
                lyr.im2col_kh <= 0
                or lyr.im2col_kw <= 0
                or lyr.im2col_sh <= 0
                or lyr.im2col_sw <= 0
                or dh <= 0
                or dw <= 0
            ):
                fail(
                    4,
                    "CONV2D_STREAM_INVALID_PARAMS",
                    f"Layer {lyr.name} CONV2D_STREAM invalid kernel/stride/dilation "
                    f"(kh={lyr.im2col_kh} kw={lyr.im2col_kw} sh={lyr.im2col_sh} sw={lyr.im2col_sw} dh={dh} dw={dw})",
                )
            if lyr.im2col_h_out <= 0 or lyr.im2col_w_out <= 0 or lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                fail(
                    4,
                    "CONV2D_STREAM_OUT_ROWS",
                    f"Layer {lyr.name} CONV2D_STREAM m_logical={lyr.m_logical} != h_out*w_out",
                )
            if lyr.placement == "HEIGHT_SHARDED" and (lyr.m_groups != schedule.active_tiles or lyr.n_groups != 1):
                fail(
                    4,
                    "CONV2D_STREAM_INVALID_HEIGHT_SHARD",
                    f"Layer {lyr.name} CONV2D_STREAM HEIGHT_SHARDED requires "
                    f"m_groups={lyr.m_groups} == active_tiles={schedule.active_tiles} and n_groups={lyr.n_groups} == 1",
                )
            if bool(getattr(lyr, "post_res_act", False)) and (not res_in_dram) and lyr.residual_l1_addr == 0:
                fail(
                    4,
                    "CONV2D_STREAM_POST_RES_NO_RESIDUAL",
                    f"Layer {lyr.name} CONV2D_STREAM sets post_res_act=True without a residual input",
                )

        bias_in_k = bool(getattr(lyr, "bias_in_k", False))
        min_k_req = lyr.k_logical + (1 if bias_in_k else 0)
        if (is_conv_stream and lyr.k_logical <= 0) or lyr.k_padded < min_k_req or lyr.k_padded % k_mult != 0:
            fail(
                4,
                "TILE_K_PADDING_INVALID",
                f"Layer {lyr.name} k_padded={lyr.k_padded} invalid for k_logical={lyr.k_logical} "
                f"(bias_in_k={bias_in_k}, mult {k_mult})",
            )
        if bias_in_k and lyr.bias_l1_bytes != 0:
            fail(
                4,
                "BIAS_IN_K_L1_CONFLICT",
                f"Layer {lyr.name} sets bias_in_k=True with non-zero bias_l1_bytes={lyr.bias_l1_bytes}",
            )
        if (is_conv_stream and lyr.n_logical <= 0) or lyr.n_padded < lyr.n_logical or lyr.n_padded % tile_d != 0:
            fail(
                4,
                "TILE_N_PADDING_INVALID",
                f"Layer {lyr.name} n_padded={lyr.n_padded} invalid for n_logical={lyr.n_logical} (mult {tile_d})",
            )
        if (not is_conv_stream) and (lyr.m_padded < lyr.m_logical or lyr.m_padded % spec.compute.min_m_group_rows != 0):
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
            gap_or_overlap = False
            for lo, hi in covered:
                if lo != cursor:
                    fail(
                        4,
                        "SHARD_PARTITION_GAP_OR_OVERLAP",
                        f"Layer {lyr.name} mg={mg} shards fail exact partition at strip {cursor} (got [{lo}, {hi}))",
                    )
                    gap_or_overlap = True
                    break
                cursor = hi
            if not gap_or_overlap and cursor != expected_strips:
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

    # Optional M2 SUMMA 2D exact grid partition & Dual-NoC isolation (top-level or summary.summa_2d_plans).
    raw_summa: List[Any] = []
    attr_summa = getattr(schedule, "summa_2d_plans", None)
    if attr_summa:
        raw_summa.extend(attr_summa)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("summa_2d_plans"), list):
        raw_summa.extend(schedule.summary["summa_2d_plans"])

    sched_active_u = max(0, schedule.active_tiles)
    for idx, item in enumerate(raw_summa):
        if not isinstance(item, (dict, Summa2DSpec)) and not hasattr(item, "p_rows"):
            fail(4, "SUMMA_2D_MALFORMED", f"Malformed summa_2d_plans entry: {item!r}")
            continue
        label = str(_get_field(item, "layer_name", "") or f"summa_{idx}")
        p_rows = _parse_u64(_get_field(item, "p_rows", 0), 0)
        p_cols = _parse_u64(_get_field(item, "p_cols", 0), 0)
        act_raw = _get_field(item, "active_tiles", None)
        plan_active = _parse_u64(act_raw, sched_active_u) if act_raw is not None else sched_active_u
        m_blocks = _parse_u64(_get_field(item, "m_blocks", 0), 0)
        n_blocks = _parse_u64(_get_field(item, "n_blocks", 0), 0)
        k_blocks = _parse_u64(_get_field(item, "k_blocks", 0), 0)
        l1_buf = _parse_u64(_get_field(item, "l1_buf_bytes", 0), 0)
        l1_budget = _parse_u64(_get_field(item, "l1_budget", 0), 0)
        a_noc = _noc_channel_code(_get_field(item, "a_mcast_noc", 0), 0)
        w_noc = _noc_channel_code(_get_field(item, "w_mcast_noc", 1), 1)

        if any(v is None for v in (p_rows, p_cols, plan_active, m_blocks, n_blocks, k_blocks, l1_buf, l1_budget)):
            fail(4, "SUMMA_2D_MALFORMED", f"SUMMA 2D plan {label} has negative or out-of-range fields")
        pr_u = p_rows if p_rows is not None else 0
        pc_u = p_cols if p_cols is not None else 0
        pa_u = plan_active if plan_active is not None else 0
        mb_u = m_blocks if m_blocks is not None else 0
        nb_u = n_blocks if n_blocks is not None else 0
        kb_u = k_blocks if k_blocks is not None else 0
        buf_u = l1_buf if l1_buf is not None else 0
        bud_u = l1_budget if l1_budget is not None else 0

        if pr_u == 0 or pc_u == 0 or mb_u == 0 or nb_u == 0 or kb_u == 0:
            fail(4, "SUMMA_2D_INVALID_DIMS", f"SUMMA 2D plan {label} requires positive p_rows/p_cols/m_blocks/n_blocks/k_blocks")
        grid_tiles = pr_u * pc_u
        if grid_tiles > _U64_MAX or grid_tiles > pa_u or pa_u > sched_active_u:
            fail(
                4,
                "SUMMA_2D_GRID_OVERFLOW",
                f"SUMMA 2D plan {label} grid {pr_u}x{pc_u} exceeds active_tiles={pa_u} (schedule active_tiles={sched_active_u})",
            )
        if a_noc != COLLECTIVE_CH_NOC0 or w_noc != COLLECTIVE_CH_NOC1:
            fail(
                4,
                "BH_SUMMA_NOC_CONFLICT",
                f"SUMMA 2D plan {label} requires Dual-NoC isolation a_mcast_noc=0 and w_mcast_noc=1 (got a={a_noc}, w={w_noc})",
            )
        if buf_u > bud_u:
            fail(4, "SUMMA_2D_L1_OVERFLOW", f"SUMMA 2D plan {label} double-buffered L1 {buf_u} B > budget {bud_u} B")

    # Optional M2 Spatial Halo 2D 1-hop partition & L1 budget (top-level or summary.spatial_halos).
    raw_halos: List[Any] = []
    attr_halos = getattr(schedule, "spatial_halos", None)
    if attr_halos:
        raw_halos.extend(attr_halos)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("spatial_halos"), list):
        raw_halos.extend(schedule.summary["spatial_halos"])

    for idx, item in enumerate(raw_halos):
        if not isinstance(item, (dict, SpatialHaloSpec)) and not hasattr(item, "h_in"):
            fail(4, "SPATIAL_HALO_MALFORMED", f"Malformed spatial_halos entry: {item!r}")
            continue
        label = str(_get_field(item, "layer_name", "") or f"halo_{idx}")
        h_in = _parse_u64(_get_field(item, "h_in", 0), 0)
        grid_rows = _parse_u64(_get_field(item, "grid_rows", 0), 0)
        halo_top = _parse_u64(_get_field(item, "halo_top", 0), 0)
        halo_bottom = _parse_u64(_get_field(item, "halo_bottom", 0), 0)
        row_bytes = _parse_u64(_get_field(item, "row_bytes", 0), 0)
        l1_budget = _parse_u64(_get_field(item, "l1_budget", 0), 0)

        if any(v is None for v in (h_in, grid_rows, halo_top, halo_bottom, row_bytes, l1_budget)):
            fail(4, "SPATIAL_HALO_MALFORMED", f"SpatialHalo {label} has negative or out-of-range fields")
        hin_u = h_in if h_in is not None else 0
        gr_u = grid_rows if grid_rows is not None else 0
        ht_u = halo_top if halo_top is not None else 0
        hb_u = halo_bottom if halo_bottom is not None else 0
        rb_u = row_bytes if row_bytes is not None else 0
        bud_u = l1_budget if l1_budget is not None else 0

        if gr_u == 0 or hin_u < gr_u:
            fail(4, "SPATIAL_HALO_INVALID_GRID", f"SpatialHalo {label} requires grid_rows >= 1 and h_in ({hin_u}) >= grid_rows ({gr_u})")
        if rb_u == 0 or (rb_u % 16) != 0:
            fail(4, "SPATIAL_HALO_ROW_UNALIGNED", f"SpatialHalo {label} row_bytes={rb_u} must be positive and 16-byte aligned")
        if gr_u >= 1 and hin_u >= gr_u:
            min_local = hin_u // gr_u
            rem = hin_u % gr_u
            max_local = min_local if rem == 0 else min_local + 1
            if ht_u > min_local or hb_u > min_local:
                fail(
                    4,
                    "SPATIAL_HALO_EXCEEDS_NEIGHBOR",
                    f"SpatialHalo {label} halo ({ht_u}, {hb_u}) exceeds 1-hop min_local_rows={min_local} (h_in={hin_u}, grid_rows={gr_u})",
                )
            total_rows = max_local + ht_u + hb_u
            strip_bytes = total_rows * rb_u
            if total_rows > _U64_MAX or strip_bytes > _U64_MAX or strip_bytes > bud_u:
                fail(4, "SPATIAL_HALO_L1_OVERFLOW", f"SpatialHalo {label} padded strip exceeds l1_budget={bud_u} B")

    # Optional M3/M4 BFP2 + Block-16 Hadamard + Physical 16x16 Block-Sparsity specs
    # (top-level or summary.bfp2_sparse_specs).
    raw_bfp2: List[Any] = []
    attr_bfp2 = getattr(schedule, "bfp2_sparse_specs", None)
    if attr_bfp2:
        raw_bfp2.extend(attr_bfp2)
    if isinstance(schedule.summary, dict) and isinstance(schedule.summary.get("bfp2_sparse_specs"), list):
        raw_bfp2.extend(schedule.summary["bfp2_sparse_specs"])

    for idx, item in enumerate(raw_bfp2):
        if not isinstance(item, (dict, Bfp2SparseSpec)) and not hasattr(item, "weight_fmt"):
            fail(4, "BFP2_SPARSE_MALFORMED", f"Malformed bfp2_sparse_specs entry: {item!r}")
            continue
        label = str(_get_field(item, "layer_name", "") or f"bfp2_{idx}")
        w_fmt_raw = _get_field(item, "weight_fmt", None)
        w_fmt = _bfp2_weight_fmt_code(w_fmt_raw)
        tot = _parse_u64(_get_field(item, "total_blocks", 0), 0)
        act = _parse_u64(_get_field(item, "active_blocks", 0), 0)
        had = _parse_u64(_get_field(item, "hadamard_block_dim", 0), 0)
        sb = _parse_u64(_get_field(item, "strip_bytes", 0), 0)
        kt = _parse_u64(_get_field(item, "k_tiles", 0), 0)

        if any(v is None for v in (tot, act, had, sb, kt)):
            fail(4, "BFP2_SPARSE_MALFORMED", f"Bfp2SparseSpec {label} has negative or out-of-range fields")

        tot_u = tot if tot is not None else 0
        act_u = act if act is not None else 0
        had_u = had if had is not None else 0
        sb_u = sb if sb is not None else 0
        kt_u = kt if kt is not None else 0

        if not bfp2_weight_format_valid(w_fmt):
            fail(4, "BH_INVALID_BFP2_FORMAT", f"Bfp2SparseSpec {label} unsupported weight_fmt {w_fmt_raw!r} (expected BF16=5, BFP8=6, BFP4=7, BFP2=15)")
        if kt_u < BH_BFP_K_TILE_MULT or (kt_u % BH_BFP_K_TILE_MULT) != 0:
            fail(4, "BH_BFP2_INVALID_K_TILES", f"Bfp2SparseSpec {label} k_tiles={kt_u} must be >= 4 and multiple of 4")
        if w_fmt == PACK_FMT_BFP2:
            exp_bytes = kt_u * BH_BFP2_FACE_BYTES
            if exp_bytes > _U64_MAX or sb_u != exp_bytes:
                fail(
                    4,
                    "BH_BFP2_STRIP_BYTES_MISMATCH",
                    f"Bfp2SparseSpec {label} BFP2 strip_bytes={sb_u} != k_tiles ({kt_u}) * 80",
                )
        elif sb_u == 0:
            fail(4, "BH_BFP2_STRIP_BYTES_MISMATCH", f"Bfp2SparseSpec {label} strip_bytes must be > 0")
        if had_u not in (0, BH_HADAMARD_BLOCK_DIM):
            fail(4, "BH_HADAMARD_INVALID_DIM", f"Bfp2SparseSpec {label} hadamard_block_dim={had_u} must be 0 or 16 (H_16)")
        emitted_oob = False
        if tot_u == 0 or act_u > tot_u:
            emitted_oob = True
            fail(
                4,
                "BH_SPARSE_BLOCK_OOB",
                f"Bfp2SparseSpec {label} active_blocks={act_u} / total_blocks={tot_u} violates 1 <= total and active <= total",
            )

        raw_idxs = _get_field(item, "block_indices", None)
        if raw_idxs is not None:
            if not isinstance(raw_idxs, list):
                fail(4, "BFP2_SPARSE_MALFORMED", f"Bfp2SparseSpec {label} block_indices must be a list")
            else:
                parsed_idxs: List[int] = []
                idx_malformed = False
                for rv in raw_idxs:
                    if rv is None:
                        idx_malformed = True
                    else:
                        v = _parse_u64(rv, 0)
                        if v is None:
                            idx_malformed = True
                        else:
                            parsed_idxs.append(v)
                if idx_malformed:
                    fail(4, "BFP2_SPARSE_MALFORMED", f"Bfp2SparseSpec {label} block_indices contains null or negative values")
                else:
                    if len(parsed_idxs) != act_u:
                        fail(
                            4,
                            "BH_SPARSE_BLOCK_INDEX_LEN_MISMATCH",
                            f"Bfp2SparseSpec {label} block_indices len={len(parsed_idxs)} != active_blocks={act_u}",
                        )
                    oob_hit = False
                    order_hit = False
                    for i, v in enumerate(parsed_idxs):
                        if v >= tot_u:
                            oob_hit = True
                        if i > 0 and parsed_idxs[i - 1] >= v:
                            order_hit = True
                    if oob_hit and not emitted_oob:
                        fail(
                            4,
                            "BH_SPARSE_BLOCK_OOB",
                            f"Bfp2SparseSpec {label} block_indices contains index >= total_blocks={tot_u}",
                        )
                    if order_hit:
                        fail(
                            4,
                            "BH_SPARSE_BLOCK_INDICES_UNSORTED_OR_DUP",
                            f"Bfp2SparseSpec {label} block_indices must be strictly increasing (sorted and unique)",
                        )

    if len(violations) == l4_v_before:
        passed.append("L4_TENSOR_SEMANTIC_EQUIVALENCE")

    return VerificationVerdict(
        accepted=(len(violations) == 0),
        target_id=spec.target_id,
        model_name=schedule.model_name,
        checks_passed=passed,
        violations=violations,
    )
