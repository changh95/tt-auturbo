# SPDX-License-Identifier: Apache-2.0
"""Static per-tile L1 SRAM Memory Planner:
  - Fixed persistent firmware/control/TRISC regions (TargetSpec-driven)
  - True SSA DAG Lifetime Interval Coloring for arbitrary multi-branch activations
  - Persistent handoff allocator for biases and precomputed RoPE (cos, sin) tables
  - Knapsack L1-Pinned Hot Weight Packer with >=2 KiB aligned DRAM spillover
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ir.at_schedule import L1Region
from targets.target_spec import TargetSpec


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class SsaScratchPlan:
    x_tiled_addr: int
    x_tiled_bytes: int
    strip_out_addr: int
    strip_out_bytes: int
    compact_bf16_addr: int
    compact_bf16_bytes: int
    tensor_addrs: Dict[str, int]
    tensor_bytes: Dict[str, int]
    regions: List[L1Region]


@dataclass
class WeightAllocation:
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
) -> SsaScratchPlan:
    """Lifetime Interval Coloring allocator for arbitrary multi-branch SSA DAG tensors.

    Args:
        tensor_lifetimes: list of (tensor_name, byte_size, birth_step, last_use_step).
            Note: graph input has birth_step=0; graph output has last_use_step=num_steps-1.
    """
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    cursor = lay["scratch_base"]
    limit = lay["scratch_base"] + lay["scratch_bytes"]

    # Reserve dedicated STRIP_MM hardware unpack/pack buffers first.
    g8 = max(1, max_m_padded // spec.compute.min_m_group_rows)
    k_tiles = max(4, max_k_padded // spec.compute.tile_dim)
    xt_sz = align_up(k_tiles * g8 * 256, align)
    xt_addr = align_up(cursor, align)
    cursor = xt_addr + xt_sz

    so_sz = align_up(max(1, max_strips_per_tile) * max_m_padded * spec.compute.tile_dim * 4, align)
    so_addr = align_up(cursor, align)
    cursor = so_addr + so_sz

    # Compact BF16 broadcast staging buffer (sized dynamically for max M * K * 2, verified by AT-Verify!).
    cb_sz = align_up(max_m_padded * max_k_padded * 2, align)
    cb_addr = align_up(cursor, align)
    cursor = cb_addr + cb_sz

    if cursor > limit:
        raise MemoryError(f"Scratch overflow reserving x_tiled/strip_out/compact_bf16: 0x{cursor:x} > 0x{limit:x}")

    arena_lo = align_up(cursor, align)
    regions: List[L1Region] = [
        L1Region("scratch_x_tiled", xt_addr, xt_sz, 0, max(0, num_steps - 1), "scratch", "TRISC0"),
        L1Region("scratch_strip_out", so_addr, so_sz, 0, max(0, num_steps - 1), "scratch", "TRISC2"),
        L1Region("scratch_compact_bf16", cb_addr, cb_sz, 0, max(0, num_steps - 1), "scratch", "BRISC"),
    ]

    # Greedy first-fit interval coloring in topological birth order.
    placed: List[Tuple[int, int, int, int]] = []  # (addr, end, birth, last_use)
    tensor_addrs: Dict[str, int] = {}
    tensor_bytes: Dict[str, int] = {}

    for tname, raw_bytes, birth, last_use in tensor_lifetimes:
        sz = align_up(max(raw_bytes, align), align)
        # Collect occupied [addr, end) spans of all tensors whose lifetime overlaps [birth, last_use].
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
                f"Scratch L1 overflow allocating SSA tensor {tname!r} ({sz} B, life=[{birth},{last_use}]) "
                f"at 0x{cand:x} > 0x{limit:x}"
            )
        placed.append((cand, cand + sz, birth, last_use))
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
        tensor_addrs=tensor_addrs,
        tensor_bytes=tensor_bytes,
        regions=regions,
    )


def plan_weights_and_handoff(
    spec: TargetSpec,
    step_reqs: List[Tuple[int, int, int, int, int]],
) -> Tuple[List[WeightAllocation], List[L1Region]]:
    """Persistent L1 placement for biases, RoPE aux tables, and Knapsack-pinned weights.

    Args:
        step_reqs: list of (step_idx, max_per_tile_weight_bytes, bias_bytes, aux_bytes, reuse_count).
    """
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    dram_min = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes

    handoff_cursor = lay["handoff_base"]
    handoff_limit = lay["handoff_base"] + lay["handoff_bytes"]

    pin_cursor = lay["pin_base"]
    pin_limit = lay["pin_base"] + lay["pin_bytes"]

    regions: List[L1Region] = []
    bias_addrs: Dict[int, Tuple[int, int]] = {}
    aux_addrs: Dict[int, Tuple[int, int]] = {}

    for step_idx, _w_b, b_bytes, a_bytes, _reuse in step_reqs:
        if b_bytes > 0:
            addr = align_up(handoff_cursor, align)
            sz = align_up(b_bytes, align)
            if addr + sz > handoff_limit:
                raise MemoryError(f"Handoff L1 overflow placing step {step_idx} bias ({sz} B)")
            handoff_cursor = addr + sz
            bias_addrs[step_idx] = (addr, sz)
            regions.append(L1Region(f"bias_s{step_idx}", addr, sz, -1, -1, "handoff", "BRISC"))
        else:
            bias_addrs[step_idx] = (0, 0)

        if a_bytes > 0:
            addr = align_up(handoff_cursor, align)
            sz = align_up(a_bytes, align)
            if addr + sz > handoff_limit:
                raise MemoryError(f"Handoff L1 overflow placing step {step_idx} aux table ({sz} B)")
            handoff_cursor = addr + sz
            aux_addrs[step_idx] = (addr, sz)
            regions.append(L1Region(f"aux_s{step_idx}", addr, sz, -1, -1, "handoff", "BRISC"))
        else:
            aux_addrs[step_idx] = (0, 0)

    # Sort weight-bearing steps by reuse benefit (higher reuse first, then smaller weight).
    priority_order = sorted(
        step_reqs,
        key=lambda item: (-item[4], item[1], item[0]),
    )
    dram_cursors = [0] * spec.memory.dram_channels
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
                dram_channel=step_idx % spec.memory.dram_channels, dram_offset=0, dram_bytes=0,
            )
        else:
            ch = step_idx % spec.memory.dram_channels
            d_off = align_up(dram_cursors[ch], dram_align)
            d_sz = align_up(max(w_bytes, dram_min), dram_align)
            dram_cursors[ch] = d_off + d_sz
            alloc_by_idx[step_idx] = WeightAllocation(
                layer_idx=step_idx, l1_pinned=False, pin_l1_addr=0, pin_l1_bytes=0,
                bias_l1_addr=b_addr, bias_l1_bytes=b_sz, aux_l1_addr=a_addr, aux_l1_bytes=a_sz,
                dram_channel=ch, dram_offset=d_off, dram_bytes=d_sz,
            )

    ordered = [alloc_by_idx[idx] for idx, _, _, _, _ in step_reqs]
    return ordered, regions
