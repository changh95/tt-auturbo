# SPDX-License-Identifier: Apache-2.0
"""Stage 3: Model-Agnostic 4-Zone L1 Arena, Tier-3 GDDR6 Activation Streaming,
and 48 KiB Double-Buffered Runtime Code Overlay Planner.

Provides three target-spec-driven, model-agnostic memory hierarchy planners:
  1. ``plan_four_zone_l1`` (``FourZoneL1Layout``): partitions the unified per-tile
     L1 data arena ``[scratch_base .. trisc0_base)`` into 4 monotonic, 16-byte-aligned,
     non-overlapping zones (Transient | Handoff/KV | Knapsack Pinned Weights |
     2-Layer DRAM Prefetch Ring) using a 0/1 value-density knapsack solver and emits
     verifier-ready ``l1_frame`` and ``tier3_activations`` dicts.
  2. ``plan_tier3_activation_streaming`` (``Tier3ActivationPlan``): runs Belady /
     farthest-next-use eviction whenever peak live activation bytes exceed the L1
     transient budget, spilling evicted tensors across balanced GDDR6 channels on
     NoC 1 (SYS-1419 >= 2 KiB, 64-byte aligned) and scheduling asynchronous NoC 0
     prefetches guarded by Design (A) ``GLOBAL_LANDED_NOC0``.
  3. ``plan_double_buffered_overlays`` (``OverlaySlotPlan``): schedules double-buffered
     48 KiB ping-pong runtime code overlays (``slot_0``, ``slot_1``) alternating
     ``slot_idx = step % 2`` with mandatory ``RISCV_IC_INVALIDATE`` and verifier-ready
     ``OverlayOpV2`` dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from ir.at_schedule import L1Region, NoCTransfer, OverlayLoad
from targets.target_spec import TargetSpec

NO_ACTIVE_OVERLAY_SLOT = 255
DEFAULT_OVERLAY_SLOT_MAX_BYTES = 49_152  # 48 KiB


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _align_down(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value // alignment) * alignment


def _default_l1_frame_dict(spec: TargetSpec) -> Dict[str, int]:
    lay = spec.l1_layout_defaults
    brisc_end = int(lay.get("brisc_fw_base", 0)) + int(lay.get("brisc_fw_bytes", 0x01_8000))
    ncrisc_end = int(lay.get("ncrisc_fw_base", 0x01_8000)) + int(lay.get("ncrisc_fw_bytes", 0x00_4000))
    fw_end = max(brisc_end, ncrisc_end)
    arena_base = int(lay["scratch_base"])
    trisc_base = int(lay["trisc0_base"])
    return {
        "fw_end": fw_end,
        "arena_base": arena_base,
        "arena_end": trisc_base,
        "trisc_base": trisc_base,
        "l1_end": int(spec.memory.l1_end_addr),
    }


@dataclass(frozen=True)
class PinnedWeightCandidate:
    """Candidate weight tensor eligible for L1 pinning in Zone 3."""

    name: str
    size_bytes: int
    value: float = 1.0


WeightCandidateInput = Union[
    PinnedWeightCandidate,
    Dict[str, Any],
    Tuple[str, int, float],
    Tuple[str, int],
]


def _normalize_weight_candidate(item: WeightCandidateInput, idx: int) -> PinnedWeightCandidate:
    if isinstance(item, PinnedWeightCandidate):
        return item
    if isinstance(item, dict):
        name = str(item.get("name", item.get("layer_name", f"weight_{idx}")))
        size_raw = item.get("size_bytes", item.get("bytes", item.get("weight_bytes", 0)))
        val_raw = item.get("value", item.get("benefit", item.get("reuse", float(size_raw))))
        return PinnedWeightCandidate(name=name, size_bytes=int(size_raw), value=float(val_raw))
    if isinstance(item, tuple):
        if len(item) == 3:
            return PinnedWeightCandidate(name=str(item[0]), size_bytes=int(item[1]), value=float(item[2]))
        if len(item) == 2:
            return PinnedWeightCandidate(name=str(item[0]), size_bytes=int(item[1]), value=float(item[1]))
    raise TypeError(f"Unsupported pinned weight candidate format at index {idx}: {item!r}")


def _solve_01_knapsack(
    items: Sequence[Tuple[int, str, int, float]],
    capacity: int,
) -> Set[int]:
    """Solve 0/1 knapsack maximizing total value subject to ``sum(size) <= capacity``.

    Uses exact GCD-scaled dynamic programming when ``len(items) * (capacity // gcd) <= 200_000``
    and falls back to value-density greedy with best-single-item 2-approximation safeguard.
    """
    if capacity <= 0 or not items:
        return set()

    fitting = [it for it in items if 0 < it[2] <= capacity and it[3] > 0.0]
    if not fitting:
        return set()

    if sum(it[2] for it in fitting) <= capacity:
        return {it[0] for it in fitting}

    g = capacity
    for _idx, _name, sz, _val in fitting:
        g = math.gcd(g, sz)
    cap_units = capacity // max(1, g)

    if len(fitting) * cap_units <= 200_000:
        n = len(fitting)
        # DP table storing (value, -weight_units) to break equal-value ties toward smaller footprint.
        dp_val: List[float] = [0.0] * (cap_units + 1)
        keep: List[bytearray] = [bytearray(cap_units + 1) for _ in range(n)]

        for i, (_orig_idx, _name, sz, val) in enumerate(fitting):
            w = sz // g
            row_keep = keep[i]
            for c in range(cap_units, w - 1, -1):
                cand_val = dp_val[c - w] + val
                if cand_val > dp_val[c] + 1e-12:
                    dp_val[c] = cand_val
                    row_keep[c] = 1

        chosen: Set[int] = set()
        rem_c = cap_units
        for i in range(n - 1, -1, -1):
            if keep[i][rem_c]:
                orig_idx, _name, sz, _val = fitting[i]
                chosen.add(orig_idx)
                rem_c -= sz // g
        return chosen

    # Large-state fallback: value-density greedy vs highest-value single fitting item.
    by_density = sorted(
        fitting,
        key=lambda it: (-(it[3] / float(it[2])), it[2], it[0]),
    )
    greedy_chosen: Set[int] = set()
    greedy_val = 0.0
    used = 0
    for orig_idx, _name, sz, val in by_density:
        if used + sz <= capacity:
            greedy_chosen.add(orig_idx)
            used += sz
            greedy_val += val

    best_single = max(fitting, key=lambda it: (it[3], -it[2], -it[0]))
    if best_single[3] > greedy_val + 1e-12:
        return {best_single[0]}
    return greedy_chosen


@dataclass
class FourZoneL1Layout:
    """Static 4-Zone partition of the per-tile L1 data arena ``[arena_base .. arena_end)``.

    Guarantees monotonic, 16-byte-aligned, pairwise-disjoint zones:
      ``arena_base <= z1_base <= z1_end <= z2_base <= z2_end <= z3_base <= z3_end <= z4_base <= z4_end <= arena_end``.
    """

    arena_base: int
    arena_end: int
    l1_align: int
    z1_base: int
    z1_end: int
    z2_base: int
    z2_end: int
    z3_base: int
    z3_end: int
    z4_base: int
    z4_end: int
    pinned_weight_names: List[str] = field(default_factory=list)
    spilled_weight_names: List[str] = field(default_factory=list)
    pinned_allocations: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    pinned_total_value: float = 0.0
    l1_frame: Dict[str, int] = field(default_factory=dict)
    tier3_activations: List[Dict[str, Any]] = field(default_factory=list)
    l1_regions: List[L1Region] = field(default_factory=list)

    @property
    def zone1_transient(self) -> Tuple[int, int]:
        """Half-open byte interval ``[z1_base, z1_end)`` for per-layer transient activations."""
        return (self.z1_base, self.z1_end)

    @property
    def zone2_handoff_kv(self) -> Tuple[int, int]:
        """Half-open byte interval ``[z2_base, z2_end)`` for persistent handoff, biases, and KV caches."""
        return (self.z2_base, self.z2_end)

    @property
    def zone3_pinned_weights(self) -> Tuple[int, int]:
        """Half-open byte interval ``[z3_base, z3_end)`` for knapsack-selected L1-pinned hot weights."""
        return (self.z3_base, self.z3_end)

    @property
    def zone4_prefetch_ring(self) -> Tuple[int, int]:
        """Half-open byte interval ``[z4_base, z4_end)`` for the 2-layer DRAM ping-pong prefetch ring."""
        return (self.z4_base, self.z4_end)

    @property
    def free_headroom_bytes(self) -> int:
        """Unallocated bytes remaining between Zone 3 and Zone 4."""
        return self.z4_base - self.z3_end

    def to_tier3_activation_dict(
        self,
        spec: TargetSpec,
        dram_bytes: Optional[int] = None,
        dram_offset: int = 0,
    ) -> Dict[str, Any]:
        """Emit a Stage 4 verifier-ready ``Tier3ActivationSpec`` dict anchored to this 4-Zone layout."""
        dram_min = int(spec.memory.dram_min_req_bytes)
        dram_align = int(spec.memory.dram_align_bytes)
        if dram_bytes is None:
            ring_sz = self.z4_end - self.z4_base
            slot_sz = ring_sz // 2 if ring_sz >= 2 * dram_min else dram_min
            raw_dram = max(dram_min, slot_sz)
        else:
            raw_dram = max(dram_min, int(dram_bytes))
        aligned_bytes = _align_up(raw_dram, dram_align)
        aligned_offset = _align_up(max(0, int(dram_offset)), dram_align)
        return {
            "arena_base": self.arena_base,
            "arena_end": self.arena_end,
            "z1_base": self.z1_base,
            "z1_end": self.z1_end,
            "z2_base": self.z2_base,
            "z2_end": self.z2_end,
            "z3_base": self.z3_base,
            "z3_end": self.z3_end,
            "z4_base": self.z4_base,
            "z4_end": self.z4_end,
            "spill_noc_id": int(spec.noc.write_noc),
            "load_noc_id": int(spec.noc.read_noc),
            "load_guard_kind": "GLOBAL_LANDED_NOC0",
            "dram_bytes": aligned_bytes,
            "dram_offset": aligned_offset,
            "dram_min_req": dram_min,
            "dram_align": dram_align,
            "l1_align": self.l1_align,
        }


def plan_four_zone_l1(
    spec: TargetSpec,
    transient_bytes: int,
    handoff_kv_bytes: int,
    prefetch_ring_bytes: int,
    pinned_weight_candidates: Sequence[WeightCandidateInput] = (),
) -> FourZoneL1Layout:
    """Partition the per-tile L1 data arena into 4 disjoint 16B-aligned zones.

    Solves a 0/1 value-density knapsack for ``zone3_pinned_weights`` over the exact
    remaining headroom between Zone 2 (persistent handoff/KV) and Zone 4 (2-layer
    DRAM prefetch ring), emitting verifier-ready ``l1_frame`` and ``tier3_activations``.
    """
    if transient_bytes < 0 or handoff_kv_bytes < 0 or prefetch_ring_bytes < 0:
        raise ValueError(
            f"Zone sizes must be non-negative: transient={transient_bytes}, "
            f"handoff_kv={handoff_kv_bytes}, prefetch_ring={prefetch_ring_bytes}"
        )

    l1_align = int(spec.memory.l1_align_bytes)
    if l1_align <= 0:
        raise ValueError(f"Invalid spec l1_align_bytes={l1_align}")

    lay = spec.l1_layout_defaults
    arena_base = _align_up(int(lay["scratch_base"]), l1_align)
    arena_end = _align_down(int(lay["trisc0_base"]), l1_align)
    if arena_base >= arena_end:
        raise ValueError(f"Empty L1 data arena [0x{arena_base:x}, 0x{arena_end:x})")

    z1_sz = _align_up(int(transient_bytes), l1_align)
    z2_sz = _align_up(int(handoff_kv_bytes), l1_align)
    z4_sz = _align_up(int(prefetch_ring_bytes), l1_align)

    if z1_sz + z2_sz + z4_sz > (arena_end - arena_base):
        raise MemoryError(
            f"4-Zone L1 arena overflow: transient({z1_sz}) + handoff_kv({z2_sz}) + "
            f"prefetch_ring({z4_sz}) = {z1_sz + z2_sz + z4_sz} B exceeds "
            f"{arena_end - arena_base} B arena [0x{arena_base:x}, 0x{arena_end:x})"
        )

    z1_base = arena_base
    z1_end = z1_base + z1_sz
    z2_base = z1_end
    z2_end = z2_base + z2_sz
    z4_end = arena_end
    z4_base = z4_end - z4_sz
    z3_base = z2_end
    z3_capacity = z4_base - z3_base

    normalized: List[Tuple[int, str, int, float]] = []
    for idx, raw_cand in enumerate(pinned_weight_candidates):
        cand = _normalize_weight_candidate(raw_cand, idx)
        if cand.size_bytes < 0:
            raise ValueError(f"Weight candidate {cand.name!r} has negative size {cand.size_bytes}")
        if cand.size_bytes == 0:
            continue
        aligned_sz = _align_up(cand.size_bytes, l1_align)
        normalized.append((idx, cand.name, aligned_sz, float(cand.value)))

    chosen_indices = _solve_01_knapsack(normalized, z3_capacity)

    pinned_names: List[str] = []
    spilled_names: List[str] = []
    pinned_allocs: Dict[str, Tuple[int, int]] = {}
    pinned_val = 0.0
    cursor = z3_base

    for orig_idx, name, aligned_sz, val in normalized:
        if orig_idx in chosen_indices:
            pinned_names.append(name)
            pinned_allocs[name] = (cursor, aligned_sz)
            cursor += aligned_sz
            pinned_val += val
        else:
            spilled_names.append(name)

    z3_end = cursor
    regions: List[L1Region] = []
    if z1_end > z1_base:
        regions.append(L1Region("zone1_transient", z1_base, z1_end - z1_base, -1, -1, "scratch", "SHARED"))
    if z2_end > z2_base:
        regions.append(L1Region("zone2_handoff_kv", z2_base, z2_end - z2_base, -1, -1, "handoff", "BRISC"))
    if z3_end > z3_base:
        regions.append(L1Region("zone3_pinned_weights", z3_base, z3_end - z3_base, -1, -1, "pinned_weight", "TRISC0"))
    if z4_end > z4_base:
        regions.append(L1Region("zone4_prefetch_ring", z4_base, z4_end - z4_base, -1, -1, "scratch", "NCRISC"))

    layout = FourZoneL1Layout(
        arena_base=arena_base,
        arena_end=arena_end,
        l1_align=l1_align,
        z1_base=z1_base,
        z1_end=z1_end,
        z2_base=z2_base,
        z2_end=z2_end,
        z3_base=z3_base,
        z3_end=z3_end,
        z4_base=z4_base,
        z4_end=z4_end,
        pinned_weight_names=pinned_names,
        spilled_weight_names=spilled_names,
        pinned_allocations=pinned_allocs,
        pinned_total_value=pinned_val,
        l1_frame=_default_l1_frame_dict(spec),
        l1_regions=regions,
    )
    layout.tier3_activations = [layout.to_tier3_activation_dict(spec)]
    return layout


@dataclass(frozen=True)
class Tier3SpillRecord:
    """Single activation tensor evicted to GDDR6 DRAM and asynchronously prefetched back."""

    tensor_name: str
    raw_bytes: int
    dram_channel: int
    dram_offset: int
    dram_bytes: int
    spill_step: int
    prefetch_step: int
    consume_step: int
    spill_noc_id: int = 1
    load_noc_id: int = 0
    load_guard_kind: str = "GLOBAL_LANDED_NOC0"


@dataclass
class Tier3ActivationPlan:
    """Result of Belady/farthest-next-use Tier-3 GDDR6 activation streaming planner."""

    l1_transient_budget: int
    peak_l1_bytes_before: int
    peak_l1_bytes_after: int
    fits_budget: bool
    spills: List[Tier3SpillRecord] = field(default_factory=list)
    noc_transfers: List[NoCTransfer] = field(default_factory=list)
    tier3_activation_specs: List[Dict[str, Any]] = field(default_factory=list)
    total_dram_spill_bytes: int = 0
    dram_channel_bytes: List[int] = field(default_factory=list)


def _normalize_tensor_sizes(tensors: Union[Dict[str, int], Sequence[Tuple[str, int]]]) -> Dict[str, int]:
    if isinstance(tensors, dict):
        return {str(k): int(v) for k, v in tensors.items()}
    return {str(k): int(v) for k, v in tensors}


def _normalize_live_intervals(
    live_intervals: Dict[str, Sequence[int]],
) -> Dict[str, Tuple[int, List[int]]]:
    """Normalize each tensor interval to ``(birth_step, sorted_consumer_use_steps)``."""
    out: Dict[str, Tuple[int, List[int]]] = {}
    for name, raw in live_intervals.items():
        steps = [int(s) for s in raw]
        if len(steps) < 2:
            raise ValueError(f"Live interval for tensor {name!r} requires at least (birth, last_use), got {raw!r}")
        birth = steps[0]
        if len(steps) == 2:
            last_use = steps[1]
            if last_use < birth:
                raise ValueError(f"Tensor {name!r} last_use ({last_use}) < birth ({birth})")
            uses = [last_use]
        else:
            sorted_steps = sorted(steps)
            birth = sorted_steps[0]
            uses = sorted(set(s for s in sorted_steps[1:] if s >= birth))
            if not uses:
                uses = [birth]
        out[str(name)] = (birth, uses)
    return out


def _next_use_after(uses: Sequence[int], step: int) -> Optional[int]:
    for u in uses:
        if u > step:
            return u
    return None


def plan_tier3_activation_streaming(
    tensors: Union[Dict[str, int], Sequence[Tuple[str, int]]],
    live_intervals: Dict[str, Sequence[int]],
    l1_transient_budget: int,
    spec: TargetSpec,
    dram_base_offset: int = 0,
    four_zone_layout: Optional[FourZoneL1Layout] = None,
) -> Tier3ActivationPlan:
    """Plan model-agnostic Belady/farthest-next-use Tier-3 GDDR6 activation spilling & prefetch.

    Whenever live activation bytes exceed ``l1_transient_budget``, evicts the live
    non-current tensor with the farthest next use (breaking ties by largest byte size)
    to balanced 8-channel GDDR6 DRAM on NoC 1 (``SYS-1419 >= 2 KiB``, 64-byte aligned)
    and schedules an asynchronous prefetch back to L1 on NoC 0 with Design (A)
    ``GLOBAL_LANDED_NOC0`` ahead of its next consumer step.
    """
    if l1_transient_budget <= 0:
        raise ValueError(f"l1_transient_budget must be > 0, got {l1_transient_budget}")
    if dram_base_offset < 0:
        raise ValueError(f"dram_base_offset must be >= 0, got {dram_base_offset}")

    l1_align = int(spec.memory.l1_align_bytes)
    dram_min = int(spec.memory.dram_min_req_bytes)
    dram_align = int(spec.memory.dram_align_bytes)
    n_channels = max(1, int(spec.memory.dram_channels))
    spill_noc = int(spec.noc.write_noc)
    load_noc = int(spec.noc.read_noc)

    raw_sizes = _normalize_tensor_sizes(tensors)
    intervals = _normalize_live_intervals(live_intervals)

    aligned_sizes: Dict[str, int] = {}
    for name, sz in raw_sizes.items():
        if sz < 0:
            raise ValueError(f"Tensor {name!r} has negative size {sz}")
        aligned_sizes[name] = _align_up(max(sz, l1_align), l1_align)

    active_names = [name for name in aligned_sizes if name in intervals]
    if not active_names:
        return Tier3ActivationPlan(
            l1_transient_budget=l1_transient_budget,
            peak_l1_bytes_before=0,
            peak_l1_bytes_after=0,
            fits_budget=True,
            dram_channel_bytes=[0] * n_channels,
        )

    min_step = min(intervals[n][0] for n in active_names)
    max_step = max(intervals[n][1][-1] for n in active_names)

    # Compute baseline peak live L1 bytes without Tier-3 spilling.
    peak_before = 0
    for step in range(min_step, max_step + 1):
        live_now = sum(
            aligned_sizes[n]
            for n in active_names
            if intervals[n][0] <= step <= intervals[n][1][-1]
        )
        peak_before = max(peak_before, live_now)

    # Build zone coordinates for Stage 4 Tier3ActivationSpec emission.
    if four_zone_layout is not None:
        arena_base = four_zone_layout.arena_base
        arena_end = four_zone_layout.arena_end
        z1_base, z1_end = four_zone_layout.z1_base, four_zone_layout.z1_end
        z2_base, z2_end = four_zone_layout.z2_base, four_zone_layout.z2_end
        z3_base, z3_end = four_zone_layout.z3_base, four_zone_layout.z3_end
        z4_base, z4_end = four_zone_layout.z4_base, four_zone_layout.z4_end
    else:
        arena_base = _align_up(int(spec.l1_layout_defaults["scratch_base"]), l1_align)
        arena_end = _align_down(int(spec.l1_layout_defaults["trisc0_base"]), l1_align)
        z1_base = arena_base
        z1_span = _align_down(min(l1_transient_budget, arena_end - arena_base), l1_align)
        z1_end = z1_base + z1_span
        z2_base = z1_end
        z2_end = z2_base
        z3_base = z2_end
        z3_end = z3_base
        z4_base = z3_end
        z4_end = arena_end

    channel_cursors = [_align_up(dram_base_offset, dram_align) for _ in range(n_channels)]
    channel_bytes = [0] * n_channels

    resident: Set[str] = set()
    # Active DRAM-resident spills awaiting reload: name -> (spill_step, ch, dram_off, dram_bytes)
    in_dram: Dict[str, Tuple[int, int, int, int]] = {}
    spills: List[Tier3SpillRecord] = []
    noc_transfers: List[NoCTransfer] = []
    tier3_specs: List[Dict[str, Any]] = []
    peak_after = 0
    spill_counter = 0

    for step in range(min_step, max_step + 1):
        # 1. Free tensors whose final consumer completed in an earlier step.
        dead = [n for n in list(resident) if intervals[n][1][-1] < step]
        for n in dead:
            resident.discard(n)

        born_here = sorted(n for n in active_names if intervals[n][0] == step)
        used_here = sorted(n for n in active_names if step in intervals[n][1])
        required_here: Set[str] = set(born_here) | set(used_here)

        # 2. Reload any spilled tensor consumed at this step (prefetched ahead on NoC 0).
        for n in used_here:
            if n in in_dram:
                spill_step, ch, d_off, d_bytes = in_dram.pop(n)
                prefetch_step = max(spill_step, step - 1)
                rec = Tier3SpillRecord(
                    tensor_name=n,
                    raw_bytes=raw_sizes[n],
                    dram_channel=ch,
                    dram_offset=d_off,
                    dram_bytes=d_bytes,
                    spill_step=spill_step,
                    prefetch_step=prefetch_step,
                    consume_step=step,
                    spill_noc_id=spill_noc,
                    load_noc_id=load_noc,
                    load_guard_kind="GLOBAL_LANDED_NOC0",
                )
                spills.append(rec)
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"tier3_prefetch_{n}_s{prefetch_step}",
                        step_idx=prefetch_step,
                        direction="READ",
                        noc_id=load_noc,
                        src_space="DRAM",
                        dst_space="L1",
                        addr=z4_base if z4_end > z4_base else z1_base,
                        size_bytes=d_bytes,
                        guard_kind="GLOBAL_LANDED_NOC0",
                        bounded_wait=True,
                        used_after=True,
                    )
                )
                tier3_specs.append(
                    {
                        "tensor_name": n,
                        "arena_base": arena_base,
                        "arena_end": arena_end,
                        "z1_base": z1_base,
                        "z1_end": z1_end,
                        "z2_base": z2_base,
                        "z2_end": z2_end,
                        "z3_base": z3_base,
                        "z3_end": z3_end,
                        "z4_base": z4_base,
                        "z4_end": z4_end,
                        "spill_noc_id": spill_noc,
                        "load_noc_id": load_noc,
                        "load_guard_kind": "GLOBAL_LANDED_NOC0",
                        "dram_bytes": d_bytes,
                        "dram_offset": d_off,
                        "dram_min_req": dram_min,
                        "dram_align": dram_align,
                        "l1_align": l1_align,
                    }
                )
                resident.add(n)

        # 3. Activate newly produced tensors at this step.
        for n in born_here:
            resident.add(n)

        # 4. Belady / farthest-next-use eviction while resident bytes exceed transient budget.
        while sum(aligned_sizes[n] for n in resident) > l1_transient_budget:
            candidates: List[Tuple[int, int, str]] = []
            for n in resident:
                if n in required_here:
                    continue
                nxt = _next_use_after(intervals[n][1], step)
                if nxt is None:
                    continue
                candidates.append((nxt, aligned_sizes[n], n))
            if not candidates:
                break
            candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            _nxt, _sz, victim = candidates[0]

            resident.remove(victim)
            ch = spill_counter % n_channels
            spill_counter += 1
            d_bytes = _align_up(max(aligned_sizes[victim], dram_min), dram_align)
            d_off = channel_cursors[ch]
            channel_cursors[ch] = d_off + d_bytes
            channel_bytes[ch] += d_bytes
            in_dram[victim] = (step, ch, d_off, d_bytes)

            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"tier3_spill_{victim}_s{step}",
                    step_idx=step,
                    direction="WRITE",
                    noc_id=spill_noc,
                    src_space="L1",
                    dst_space="DRAM",
                    addr=z1_base,
                    size_bytes=d_bytes,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )

        cur_bytes = sum(aligned_sizes[n] for n in resident)
        peak_after = max(peak_after, cur_bytes)

    return Tier3ActivationPlan(
        l1_transient_budget=l1_transient_budget,
        peak_l1_bytes_before=peak_before,
        peak_l1_bytes_after=peak_after,
        fits_budget=(peak_after <= l1_transient_budget),
        spills=spills,
        noc_transfers=noc_transfers,
        tier3_activation_specs=tier3_specs,
        total_dram_spill_bytes=sum(channel_bytes),
        dram_channel_bytes=channel_bytes,
    )


@dataclass
class OverlaySlotPlan:
    """Double-buffered 48 KiB ping-pong runtime code overlay plan (``slot_0``, ``slot_1``)."""

    slot0_addr: int
    slot1_addr: int
    slot_bytes: int
    total_reserved_bytes: int
    l1_end: int
    overlay_loads: List[OverlayLoad] = field(default_factory=list)
    overlays_v2: List[Dict[str, Any]] = field(default_factory=list)
    l1_regions: List[L1Region] = field(default_factory=list)


def plan_double_buffered_overlays(
    kernel_blobs_bytes: Sequence[int],
    spec: TargetSpec,
    slot_base_addr: Optional[int] = None,
) -> OverlaySlotPlan:
    """Plan 48 KiB double-buffered ping-pong runtime code overlays (``slot_0``, ``slot_1``).

    Ensures:
      - Every blob size is in ``[1, overlay_slot_bytes]`` (``<= 49,152 B`` on Blackhole),
      - ``slot_0`` and ``slot_1`` are disjoint, 16-byte aligned, and strictly inside ``[arc_hi, l1_end]``,
      - Sequential overlays strictly alternate ``slot_idx = step % 2`` so loading overlay ``k+1``
        never clobbers executing overlay ``k``,
      - Every overlay load emits ``RISCV_IC_INVALIDATE`` (``emits_icache_invalidate = True``),
      - Emits verifier-ready ``OverlayOpV2`` dicts for Stage 4 formal verification.
    """
    slot_bytes = int(spec.tile_processors.get("overlay_slot_bytes", DEFAULT_OVERLAY_SLOT_MAX_BYTES))
    l1_align = int(spec.memory.l1_align_bytes)
    arc_hi = int(spec.memory.arc_scratch_addr) + int(spec.memory.arc_scratch_bytes)
    l1_end = int(spec.memory.l1_end_addr)

    if slot_bytes <= 0 or slot_bytes > DEFAULT_OVERLAY_SLOT_MAX_BYTES or (slot_bytes % l1_align) != 0:
        raise ValueError(
            f"Invalid overlay_slot_bytes={slot_bytes} (must be in [1, {DEFAULT_OVERLAY_SLOT_MAX_BYTES}] "
            f"and {l1_align}-byte aligned)"
        )

    base = int(spec.l1_layout_defaults["scratch_base"]) if slot_base_addr is None else int(slot_base_addr)
    if base < arc_hi:
        raise ValueError(f"slot_base_addr 0x{base:x} overlaps ARC scratch [0x0, 0x{arc_hi:x})")
    if (base % l1_align) != 0:
        raise ValueError(f"slot_base_addr 0x{base:x} is not {l1_align}-byte aligned")

    slot0_addr = base
    slot1_addr = slot0_addr + slot_bytes
    total_reserved = 2 * slot_bytes
    if slot0_addr + total_reserved > l1_end:
        raise MemoryError(
            f"Double-buffered overlay slots [0x{slot0_addr:x}, 0x{slot0_addr + total_reserved:x}) "
            f"exceed L1 limit 0x{l1_end:x}"
        )

    overlay_loads: List[OverlayLoad] = []
    overlays_v2: List[Dict[str, Any]] = []

    for step, raw_size in enumerate(kernel_blobs_bytes):
        blob_bytes = int(raw_size)
        if blob_bytes <= 0:
            raise ValueError(f"Overlay step {step} blob size must be > 0, got {blob_bytes}")
        if blob_bytes > slot_bytes:
            raise ValueError(
                f"Overlay step {step} blob size {blob_bytes} B exceeds {slot_bytes} B (48 KiB) slot limit"
            )
        slot_idx = step % 2
        prev_slot = NO_ACTIVE_OVERLAY_SLOT if step == 0 else ((step - 1) % 2)
        target_addr = slot0_addr if slot_idx == 0 else slot1_addr

        overlay_loads.append(
            OverlayLoad(
                step_idx=step,
                slot_addr=target_addr,
                size_bytes=blob_bytes,
                emits_icache_invalidate=True,
            )
        )
        overlays_v2.append(
            {
                "step_idx": step,
                "slot_idx": slot_idx,
                "prev_executing_slot": prev_slot,
                "slot0_addr": slot0_addr,
                "slot1_addr": slot1_addr,
                "slot_bytes": slot_bytes,
                "load_bytes": blob_bytes,
                "emits_icache_invalidate": True,
                "l1_end": l1_end,
            }
        )

    regions = [
        L1Region("overlay_slot_0", slot0_addr, slot_bytes, -1, -1, "firmware", "BRISC"),
        L1Region("overlay_slot_1", slot1_addr, slot_bytes, -1, -1, "firmware", "BRISC"),
    ]
    return OverlaySlotPlan(
        slot0_addr=slot0_addr,
        slot1_addr=slot1_addr,
        slot_bytes=slot_bytes,
        total_reserved_bytes=total_reserved,
        l1_end=l1_end,
        overlay_loads=overlay_loads,
        overlays_v2=overlays_v2,
        l1_regions=regions,
    )
