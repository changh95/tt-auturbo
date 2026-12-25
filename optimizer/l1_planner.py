# SPDX-License-Identifier: Apache-2.0
"""Static per-tile L1 SRAM Memory Planner (Unified 1,272 KiB Data Arena):
  - Fixed persistent firmware/control/TRISC regions (TargetSpec-driven)
  - True SSA DAG Lifetime Interval Coloring for arbitrary multi-branch activations
    plus optional FPU dynamic scratch (for Tiled FPU FlashAttention & BatchedMatMul)
  - Seamless unified static partitioning of [scratch_base .. trisc0_base):
      [scratch & SSA activations] -> [persistent handoff (bias/RoPE)] -> [Knapsack L1-pinned weights]
    with >=2 KiB aligned DRAM spillover when weights exceed remaining L1 capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ir.at_schedule import L1Region
from optimizer.dram_mapper import DramMappingResult, compute_tile_dram_assignment
from targets.target_spec import TargetSpec


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` upward to the next multiple of ``alignment``."""
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class SsaScratchPlan:
    """Static per-tile L1 scratch layout produced by SSA lifetime interval coloring."""

    x_tiled_addr: int
    x_tiled_bytes: int
    strip_out_addr: int
    strip_out_bytes: int
    compact_bf16_addr: int
    compact_bf16_bytes: int
    fpu_dyn_addr: int
    fpu_dyn_bytes: int
    scratch_end_addr: int
    tensor_addrs: Dict[str, int]
    tensor_bytes: Dict[str, int]
    regions: List[L1Region]


@dataclass
class WeightAllocation:
    """Per-layer L1-pinned or 8-channel DRAM-striped weight and auxiliary placement."""

    layer_idx: int
    l1_pinned: bool
    pin_l1_addr: int
    pin_l1_bytes: int
    bias_l1_addr: int
    bias_l1_bytes: int
    aux_l1_addr: int
    aux_l1_bytes: int
    dram_channel: int
    dram_offset: int
    dram_bytes: int
    dram_tile_channels: Optional[List[int]] = None
    dram_tile_offsets: Optional[List[int]] = None
    dram_tile_slots: Optional[List[int]] = None


def build_base_persistent_regions(spec: TargetSpec) -> List[L1Region]:
    """Fixed persistent firmware, control, fail-stop, TRISC, and tail L1 regions."""
    lay = spec.l1_layout_defaults
    return [
        L1Region("brisc_fw", lay["brisc_fw_base"], lay["brisc_fw_bytes"], -1, -1, "firmware", "BRISC"),
        L1Region("ncrisc_fw", lay["ncrisc_fw_base"], lay["ncrisc_fw_bytes"], -1, -1, "firmware", "NCRISC"),
        L1Region("config_coords", lay["config_base"], lay["config_bytes"], -1, -1, "config", "SHARED"),
        L1Region("cmd_status_ctrl", lay["cmd_status_ctrl_base"], lay["cmd_status_ctrl_bytes"], -1, -1, "ctrl", "SHARED"),
        L1Region("fail_slots", lay["fail_slots_base"], lay["fail_slots_bytes"], -1, -1, "fail_slots", "SHARED"),
        L1Region("shared_gather", lay["shared_base"], lay["shared_bytes"], -1, -1, "ctrl", "SHARED"),
        L1Region("trisc0_fw", lay["trisc0_base"], lay["trisc0_bytes"], -1, -1, "trisc", "TRISC0"),
        L1Region("trisc1_fw", lay["trisc1_base"], lay["trisc1_bytes"], -1, -1, "trisc", "TRISC1"),
        L1Region("trisc2_fw", lay["trisc2_base"], lay["trisc2_bytes"], -1, -1, "trisc", "TRISC2"),
        L1Region("mm_ctrl", lay["mm_ctrl_base"], lay["mm_ctrl_bytes"], -1, -1, "ctrl", "SHARED"),
        L1Region("reserved_tail", lay["reserved_tail_base"], lay["reserved_tail_bytes"], -1, -1, "ctrl", "SHARED"),
    ]


def _intervals_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    if a0 < 0 or a1 < 0 or b0 < 0 or b1 < 0:
        return True
    return not (a1 < b0 or b1 < a0)


def allocate_ssa_scratch(
    spec: TargetSpec,
    tensor_lifetimes: List[Tuple[str, int, int, int]],
    max_k_padded: int,
    max_m_padded: int,
    max_strips_per_tile: int,
    num_steps: int,
    fpu_dyn_bytes: int = 0,
    min_x_tiled_bytes: int = 0,
    min_compact_bf16_bytes: int = 0,
    exact_x_tiled_bytes: int = 0,
) -> SsaScratchPlan:
    """Lifetime Interval Coloring allocator inside unified L1 data arena [scratch_base .. trisc0_base)."""
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    cursor = lay["scratch_base"]
    # Unified L1 data arena runs up to trisc0_base (1,272 KiB on Blackhole p150).
    limit = lay["trisc0_base"]

    # Reserve dedicated STRIP_MM hardware unpack/pack buffers (including multi-group x_tiled for M > 64).
    m_chunk = min(64, max_m_padded)
    g8 = max(1, m_chunk // spec.compute.min_m_group_rows)
    k_tiles = max(4, max_k_padded // spec.compute.tile_dim)
    base_xt_sz = exact_x_tiled_bytes if exact_x_tiled_bytes > 0 else (k_tiles * g8 * 256)
    xt_sz = align_up(max(base_xt_sz, min_x_tiled_bytes, 1024), align)
    xt_addr = align_up(cursor, align)
    cursor = xt_addr + xt_sz

    so_sz = align_up(max(4, max_strips_per_tile) * m_chunk * spec.compute.tile_dim * 4, align)
    so_addr = align_up(cursor, align)
    cursor = so_addr + so_sz

    # Compact BF16 staging buffer for out_to_xtiled handoffs.
    base_cb_sz = 64 if exact_x_tiled_bytes > 0 else (m_chunk * max_k_padded * 2)
    cb_sz = align_up(max(base_cb_sz, min_compact_bf16_bytes), align)
    cb_addr = align_up(cursor, align)
    cursor = cb_addr + cb_sz

    regions: List[L1Region] = [
        L1Region("scratch_x_tiled", xt_addr, xt_sz, 0, max(0, num_steps - 1), "scratch", "TRISC0"),
        L1Region("scratch_strip_out", so_addr, so_sz, 0, max(0, num_steps - 1), "scratch", "TRISC2"),
        L1Region("scratch_compact_bf16", cb_addr, cb_sz, 0, max(0, num_steps - 1), "scratch", "BRISC"),
    ]

    # Optional FPU dynamic scratch region for Tiled FPU FlashAttention / BatchedMatMul.
    fd_addr = 0
    fd_sz = 0
    if fpu_dyn_bytes > 0:
        fd_sz = align_up(fpu_dyn_bytes, align)
        fd_addr = align_up(cursor, align)
        cursor = fd_addr + fd_sz
        regions.append(L1Region("scratch_fpu_dyn", fd_addr, fd_sz, 0, max(0, num_steps - 1), "scratch", "SHARED"))

    if cursor > limit:
        raise MemoryError(f"Unified L1 arena overflow reserving scratch buffers: 0x{cursor:x} > 0x{limit:x}")

    arena_lo = align_up(cursor, align)
    placed: List[Tuple[int, int, int, int]] = []  # (addr, end, birth, last_use)
    tensor_addrs: Dict[str, int] = {}
    tensor_bytes: Dict[str, int] = {}
    high_water = arena_lo

    for tname, raw_bytes, birth, last_use in tensor_lifetimes:
        sz = align_up(max(raw_bytes, align), align)
        conflicting = sorted(
            (p_lo, p_hi)
            for (p_lo, p_hi, p_b, p_e) in placed
            if _intervals_overlap(birth, last_use, p_b, p_e)
        )
        cand = arena_lo
        for c_lo, c_hi in conflicting:
            if cand + sz <= c_lo:
                break
            if cand < c_hi:
                cand = align_up(c_hi, align)
        if cand + sz > limit:
            raise MemoryError(
                f"Unified L1 arena overflow allocating SSA tensor {tname!r} ({sz} B, life=[{birth},{last_use}]) "
                f"at 0x{cand:x} > 0x{limit:x}"
            )
        placed.append((cand, cand + sz, birth, last_use))
        high_water = max(high_water, cand + sz)
        tensor_addrs[tname] = cand
        tensor_bytes[tname] = sz
        regions.append(L1Region(f"ssa_{tname}", cand, sz, birth, last_use, "scratch", "SHARED"))

    return SsaScratchPlan(
        x_tiled_addr=xt_addr,
        x_tiled_bytes=xt_sz,
        strip_out_addr=so_addr,
        strip_out_bytes=so_sz,
        compact_bf16_addr=cb_addr,
        compact_bf16_bytes=cb_sz,
        fpu_dyn_addr=fd_addr,
        fpu_dyn_bytes=fd_sz,
        scratch_end_addr=align_up(high_water, align),
        tensor_addrs=tensor_addrs,
        tensor_bytes=tensor_bytes,
        regions=regions,
    )


def plan_weights_and_handoff(
    spec: TargetSpec,
    step_reqs: List[Tuple[int, int, int, int, int]],
    arena_start: Optional[int] = None,
    active_tiles: int = 1,
    max_pin_bytes_per_tile: Optional[int] = None,
    min_dram_ping_bytes: int = 16384,
    dram_mapping: Optional[DramMappingResult] = None,
) -> Tuple[List[WeightAllocation], List[L1Region]]:
    """Persistent L1 placement for biases, RoPE tables, L1-pinned weights, and DRAM ping-pong buffers.

    Packs seamlessly above ``arena_start`` inside the unified ``[scratch_base .. trisc0_base)``
    L1 data arena and stripes spilled layers across all DRAM channels using the
    topology-preserving Hungarian tile-to-channel mapping with SYS-1419 alignment.
    """
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    dram_min = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes
    nt = max(1, active_tiles)
    n_ch = spec.memory.dram_channels

    if dram_mapping is None:
        dram_mapping = compute_tile_dram_assignment(
            active_tiles=nt,
            grid_rows=spec.grid.usable_rows,
            grid_cols=spec.grid.usable_cols,
            dram_channels=n_ch,
        )
    elif len(dram_mapping.tile_channels) != nt or len(dram_mapping.tile_slots) != nt:
        raise ValueError(
            f"dram_mapping length mismatch: expected {nt} tiles, got "
            f"channels={len(dram_mapping.tile_channels)} slots={len(dram_mapping.tile_slots)}"
        )

    max_slots_per_ch = max(
        max(dram_mapping.channel_counts, default=0),
        max(dram_mapping.tile_slots, default=-1) + 1,
        1,
    )

    arena_limit = lay["trisc0_base"]
    cursor = align_up(arena_start if arena_start is not None else lay["handoff_base"], align)

    regions: List[L1Region] = []
    bias_addrs: Dict[int, Tuple[int, int]] = {}
    aux_addrs: Dict[int, Tuple[int, int]] = {}

    for step_idx, _w_b, b_bytes, a_bytes, _reuse in step_reqs:
        if b_bytes > 0:
            addr = align_up(cursor, align)
            sz = align_up(b_bytes, align)
            if addr + sz > arena_limit:
                raise MemoryError(f"Unified L1 arena overflow placing step {step_idx} bias ({sz} B)")
            cursor = addr + sz
            bias_addrs[step_idx] = (addr, sz)
            regions.append(L1Region(f"bias_s{step_idx}", addr, sz, -1, -1, "handoff", "BRISC"))
        else:
            bias_addrs[step_idx] = (0, 0)

        if a_bytes > 0:
            addr = align_up(cursor, align)
            sz = align_up(a_bytes, align)
            if addr + sz > arena_limit:
                raise MemoryError(f"Unified L1 arena overflow placing step {step_idx} aux table ({sz} B)")
            cursor = addr + sz
            aux_addrs[step_idx] = (addr, sz)
            regions.append(L1Region(f"aux_s{step_idx}", addr, sz, -1, -1, "handoff", "BRISC"))
        else:
            aux_addrs[step_idx] = (0, 0)

    pin_start = align_up(cursor, align)
    total_w_l1 = sum(align_up(max(w_b, align), align) for _, w_b, _, _, _ in step_reqs if w_b > 0)
    avail_for_pin = arena_limit - pin_start
    if max_pin_bytes_per_tile is not None:
        avail_for_pin = min(avail_for_pin, max_pin_bytes_per_tile)

    needs_dram = total_w_l1 > avail_for_pin
    if needs_dram:
        # Reserve pairwise-disjoint ping-pong L1 double-buffers at top of arena for NCRISC async DRAM prefetch.
        ping_b = align_up(max(dram_min, min_dram_ping_bytes), align)
        if pin_start + 2 * ping_b > arena_limit:
            raise MemoryError(
                f"Unified L1 arena cannot fit 2x{ping_b} B DRAM ping-pong buffers above 0x{pin_start:x}"
            )
        ping_b_addr = arena_limit - ping_b
        ping_a_addr = ping_b_addr - ping_b
        regions.append(L1Region("dram_ping_a", ping_a_addr, ping_b, -1, -1, "scratch", "NCRISC"))
        regions.append(L1Region("dram_ping_b", ping_b_addr, ping_b, -1, -1, "scratch", "NCRISC"))
        pin_limit = ping_a_addr
        if max_pin_bytes_per_tile is not None:
            pin_limit = min(pin_limit, pin_start + max_pin_bytes_per_tile)
    else:
        pin_limit = arena_limit

    pin_cursor = pin_start

    # Sort weight-bearing steps by reuse benefit (higher reuse first, then smaller weight).
    priority_order = sorted(
        step_reqs,
        key=lambda item: (-item[4], item[1], item[0]),
    )
    dram_cursor = 0
    alloc_by_idx: Dict[int, WeightAllocation] = {}

    for step_idx, w_bytes, _b_b, _a_b, _reuse in priority_order:
        b_addr, b_sz = bias_addrs[step_idx]
        a_addr, a_sz = aux_addrs[step_idx]
        if w_bytes <= 0:
            alloc_by_idx[step_idx] = WeightAllocation(
                layer_idx=step_idx, l1_pinned=True, pin_l1_addr=0, pin_l1_bytes=0,
                bias_l1_addr=b_addr, bias_l1_bytes=b_sz, aux_l1_addr=a_addr, aux_l1_bytes=a_sz,
                dram_channel=0, dram_offset=0, dram_bytes=0,
            )
            continue

        w_sz_l1 = align_up(max(w_bytes, align), align)
        pin_addr = align_up(pin_cursor, align)
        if pin_addr + w_sz_l1 <= pin_limit:
            pin_cursor = pin_addr + w_sz_l1
            regions.append(L1Region(f"pin_w_s{step_idx}", pin_addr, w_sz_l1, -1, -1, "pinned_weight", "TRISC0"))
            alloc_by_idx[step_idx] = WeightAllocation(
                layer_idx=step_idx, l1_pinned=True, pin_l1_addr=pin_addr, pin_l1_bytes=w_sz_l1,
                bias_l1_addr=b_addr, bias_l1_bytes=b_sz, aux_l1_addr=a_addr, aux_l1_bytes=a_sz,
                dram_channel=dram_mapping.tile_channels[0], dram_offset=0, dram_bytes=0,
                dram_tile_channels=list(dram_mapping.tile_channels),
                dram_tile_slots=list(dram_mapping.tile_slots),
            )
        else:
            # Uniform layer_dram_base across all channels with Hungarian (channel, slot) assignment
            # preserves O(1) firmware lookup: dram_base + AT_MODEL_DRAM_SLOT[tile] * d_sz.
            d_sz = align_up(max(w_bytes + dram_min, dram_min), dram_align)
            d_base = align_up(dram_cursor, dram_align)
            t_chs = list(dram_mapping.tile_channels)
            t_slots = list(dram_mapping.tile_slots)
            t_offs = [d_base + s * d_sz for s in t_slots]
            dram_cursor = d_base + max_slots_per_ch * d_sz
            alloc_by_idx[step_idx] = WeightAllocation(
                layer_idx=step_idx, l1_pinned=False, pin_l1_addr=0, pin_l1_bytes=0,
                bias_l1_addr=b_addr, bias_l1_bytes=b_sz, aux_l1_addr=a_addr, aux_l1_bytes=a_sz,
                dram_channel=t_chs[0], dram_offset=d_base, dram_bytes=d_sz,
                dram_tile_channels=t_chs, dram_tile_offsets=t_offs, dram_tile_slots=t_slots,
            )

    ordered = [alloc_by_idx[idx] for idx, _, _, _, _ in step_reqs]
    return ordered, regions


@dataclass
class DramActSlot:
    """Tier-3 row-striped BF16 GDDR6 activation slot across all DRAM channels."""

    name: str
    base: int
    row_stride: int
    rows_per_stripe: int
    num_rows: int
    num_cols: int
    channels: int
    num_stripes: int
    per_channel_bytes: int


def compute_tier3_stripe_geometry(
    num_rows: int,
    num_cols: int,
    channels: int,
    spec: TargetSpec,
) -> Tuple[int, int, int, int]:
    """Compute locked-in ``(rows_per_stripe, row_stride, num_stripes, per_channel_bytes)``.

    Every BF16 (2 B/elem) activation tensor ``[H, W, C]`` (or ``[M, C]`` with ``H=M, W=1``)
    is striped across ``spec.memory.dram_channels`` GDDR6 channels with stripe ``s`` on
    channel ``ch = s & (n_ch - 1)`` at offset ``base + (s // n_ch) * row_stride``, enforcing
    SYS-1419 minimum request size (``>= dram_min_req_bytes``) and ``dram_align_bytes`` alignment.
    """
    h = max(1, int(num_rows))
    w = max(1, int(num_cols))
    c = max(1, int(channels))
    dram_min = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes
    n_ch = spec.memory.dram_channels

    row_bytes = w * c * 2
    if h * row_bytes >= dram_min:
        rows_per_stripe = max(1, (dram_min + row_bytes - 1) // row_bytes)
    else:
        rows_per_stripe = h
    row_stride = align_up(max(dram_min, rows_per_stripe * row_bytes), dram_align)
    num_stripes = (h + rows_per_stripe - 1) // rows_per_stripe
    per_channel_bytes = ((num_stripes + n_ch - 1) // n_ch) * row_stride
    return rows_per_stripe, row_stride, num_stripes, per_channel_bytes


def allocate_tier3_dram_activations(
    tensor_specs: Sequence[Tuple[str, int, int, int, int, int]],
    dram_start_offset: int,
    spec: TargetSpec,
) -> Tuple[Dict[str, DramActSlot], int]:
    """Interval-coloring reuse allocator over GDDR6 per-channel offsets for Tier-3 activations.

    Each element of ``tensor_specs`` is ``(name, num_rows, num_cols, channels, birth, last_use)``.
    Allocates per-channel activation slots starting at ``align_up(dram_start_offset, 4096)``
    (strictly disjoint from weight DRAM ``[0, dram_start_offset)``) and returns
    ``(slots_by_tensor_name, total_per_channel_act_bytes)``.
    """
    if not tensor_specs:
        return {}, 0

    dram_align = spec.memory.dram_align_bytes
    arena_lo = align_up(max(0, int(dram_start_offset)), 4096)

    placed: List[Tuple[int, int, int, int]] = []  # (base, end, birth, last_use)
    slots: Dict[str, DramActSlot] = {}
    high_water = arena_lo

    for name, h_raw, w_raw, c_raw, birth, last_use in tensor_specs:
        h = max(1, int(h_raw))
        w = max(1, int(w_raw))
        c = max(1, int(c_raw))
        rows_per_stripe, row_stride, num_stripes, per_ch_bytes = compute_tier3_stripe_geometry(
            h, w, c, spec
        )

        conflicting = sorted(
            (p_lo, p_hi)
            for (p_lo, p_hi, p_b, p_e) in placed
            if _intervals_overlap(birth, last_use, p_b, p_e)
        )
        cand = arena_lo
        for c_lo, c_hi in conflicting:
            if cand + per_ch_bytes <= c_lo:
                break
            if cand < c_hi:
                cand = align_up(c_hi, dram_align)

        end = cand + per_ch_bytes
        placed.append((cand, end, birth, last_use))
        high_water = max(high_water, end)
        slots[name] = DramActSlot(
            name=name,
            base=cand,
            row_stride=row_stride,
            rows_per_stripe=rows_per_stripe,
            num_rows=h,
            num_cols=w,
            channels=c,
            num_stripes=num_stripes,
            per_channel_bytes=per_ch_bytes,
        )

    return slots, high_water - arena_lo


def allocate_tier3_readonly_dram(
    const_specs: Sequence[Tuple[str, int, int, int]],
    aux_specs: Sequence[Tuple[str, int]],
    weight_dram_end: int,
    spec: TargetSpec,
) -> Tuple[Dict[str, DramActSlot], Dict[str, Tuple[int, int]], int]:
    """Allocate read-only Tier-3 GDDR6 regions for constant tensors and replicated aux tables.

    Places both regions strictly disjoint from weight DRAM ``[0, weight_dram_end)`` starting
    at ``align_up(weight_dram_end, 4096)``:
      1. Read-only ``const_param_slots`` striped across all GDDR6 channels via
         ``compute_tier3_stripe_geometry`` (BF16 row-striped, SYS-1419 >= 2 KiB, 64 B aligned).
      2. Read-only replicated ``aux_dram`` blobs (64 B aligned, padded to
         ``align_up(max(2048, raw_bytes), 64)`` for SYS-1419 safety, replicated identically
         across all GDDR6 channels so every tile reads from its own nearest channel).

    Returns ``(const_slots_dict, aux_offsets_dict, readonly_dram_end)`` where
    ``aux_offsets_dict`` maps each aux key to ``(dram_base, padded_bytes)``, allowing
    mutable activations from ``allocate_tier3_dram_activations`` to begin at
    ``align_up(readonly_dram_end, 4096)``.
    """
    base_end = max(0, int(weight_dram_end))
    if not const_specs and not aux_specs:
        return {}, {}, base_end

    dram_min = max(2048, spec.memory.dram_min_req_bytes)
    dram_align = spec.memory.dram_align_bytes
    cursor = align_up(base_end, 4096)

    const_slots: Dict[str, DramActSlot] = {}
    for name, h_raw, w_raw, c_raw in const_specs:
        if name in const_slots:
            continue
        h = max(1, int(h_raw))
        w = max(1, int(w_raw))
        c = max(1, int(c_raw))
        rows_per_stripe, row_stride, num_stripes, per_ch_bytes = compute_tier3_stripe_geometry(
            h, w, c, spec
        )
        cand = align_up(cursor, dram_align)
        const_slots[name] = DramActSlot(
            name=name,
            base=cand,
            row_stride=row_stride,
            rows_per_stripe=rows_per_stripe,
            num_rows=h,
            num_cols=w,
            channels=c,
            num_stripes=num_stripes,
            per_channel_bytes=per_ch_bytes,
        )
        cursor = cand + per_ch_bytes

    aux_offsets: Dict[str, Tuple[int, int]] = {}
    for name, raw_bytes in aux_specs:
        if name in aux_offsets:
            continue
        cand = align_up(cursor, dram_align)
        padded_bytes = align_up(max(dram_min, int(raw_bytes)), dram_align)
        aux_offsets[name] = (cand, padded_bytes)
        cursor = cand + padded_bytes

    return const_slots, aux_offsets, cursor

