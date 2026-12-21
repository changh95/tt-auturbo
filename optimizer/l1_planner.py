# SPDX-License-Identifier: Apache-2.0
"""Static per-tile L1 SRAM Memory Planner and L1-Pinned Weight Knapsack Packer.

Partitions each tile's L1 address space cleanly according to TargetSpec without
hardcoding chip constants, assigns non-overlapping scratch buffers with exact
lifetime intervals, and pins highest-value hot weights inside the persistent L1
pin region (spilling overflow layers cleanly to >=2 KiB aligned DRAM channels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ir.at_schedule import L1Region
from targets.target_spec import TargetSpec


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class ScratchPlan:
    act_a_addr: int
    act_a_bytes: int
    act_b_addr: int
    act_b_bytes: int
    act_res_addr: int
    act_res_bytes: int
    x_tiled_addr: int
    x_tiled_bytes: int
    strip_out_addr: int
    strip_out_bytes: int
    regions: List[L1Region]


@dataclass
class WeightAllocation:
    layer_idx: int
    l1_pinned: bool
    pin_l1_addr: int      # per-tile L1 base if pinned, else 0
    pin_l1_bytes: int     # max per-tile bytes if pinned, else 0
    bias_l1_addr: int     # in persistent handoff region (0 if no bias)
    bias_l1_bytes: int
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


def plan_scratch_buffers(
    spec: TargetSpec,
    max_act_elems: int,
    max_k_padded: int,
    max_m_padded: int,
    max_strips_per_tile: int,
    num_steps: int,
) -> ScratchPlan:
    """Allocate non-overlapping transient scratch buffers inside TargetSpec scratch region."""
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    cursor = lay["scratch_base"]
    limit = lay["scratch_base"] + lay["scratch_bytes"]

    def alloc(name: str, nbytes: int, owner: str = "SHARED") -> Tuple[int, int, L1Region]:
        nonlocal cursor
        addr = align_up(cursor, align)
        sz = align_up(max(nbytes, align), align)
        if addr + sz > limit:
            raise MemoryError(
                f"Scratch overflow allocating {name} ({sz} B) at 0x{addr:x} > 0x{limit:x}"
            )
        cursor = addr + sz
        reg = L1Region(name, addr, sz, 0, max(0, num_steps - 1), "scratch", owner)
        return addr, sz, reg

    act_bytes = max_act_elems * 4  # FP32 activations
    g8 = max_m_padded // spec.compute.min_m_group_rows
    k_tiles = max_k_padded // spec.compute.tile_dim
    x_tiled_bytes = k_tiles * g8 * 256  # BF16 packed [k_tiles][g8*8][16]
    strip_out_bytes = max_strips_per_tile * max_m_padded * spec.compute.tile_dim * 4  # FP32 strip output

    a_addr, a_sz, r_a = alloc("scratch_act_a", act_bytes, "BRISC")
    b_addr, b_sz, r_b = alloc("scratch_act_b", act_bytes, "BRISC")
    res_addr, res_sz, r_res = alloc("scratch_act_res", act_bytes, "BRISC")
    xt_addr, xt_sz, r_xt = alloc("scratch_x_tiled", x_tiled_bytes, "TRISC0")
    so_addr, so_sz, r_so = alloc("scratch_strip_out", strip_out_bytes, "TRISC2")

    return ScratchPlan(
        act_a_addr=a_addr,
        act_a_bytes=a_sz,
        act_b_addr=b_addr,
        act_b_bytes=b_sz,
        act_res_addr=res_addr,
        act_res_bytes=res_sz,
        x_tiled_addr=xt_addr,
        x_tiled_bytes=xt_sz,
        strip_out_addr=so_addr,
        strip_out_bytes=so_sz,
        regions=[r_a, r_b, r_res, r_xt, r_so],
    )


def plan_weights_and_biases(
    spec: TargetSpec,
    layer_weight_reqs: List[Tuple[int, int, int, int]],
) -> Tuple[List[WeightAllocation], List[L1Region]]:
    """Knapsack-style persistent L1 weight pinning + bias placement + DRAM spillover.

    Args:
        layer_weight_reqs: list of (layer_idx, max_per_tile_weight_bytes, bias_bytes, reuse_count).

    Returns:
        (allocations ordered by layer_idx, L1Regions added in handoff & pin regions).
    """
    lay = spec.l1_layout_defaults
    align = spec.memory.l1_align_bytes
    dram_min = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes

    handoff_cursor = lay["handoff_base"]
    handoff_limit = lay["handoff_base"] + lay["handoff_bytes"]

    pin_cursor = lay["pin_base"]
    pin_limit = lay["pin_base"] + lay["pin_bytes"]

    # Sort layers by reuse benefit (higher reuse_count first, then smaller weight fits more hot layers).
    priority_order = sorted(
        layer_weight_reqs,
        key=lambda item: (-item[3], item[1], item[0]),
    )

    dram_cursors = [0] * spec.memory.dram_channels
    alloc_by_idx: Dict[int, WeightAllocation] = {}
    regions: List[L1Region] = []

    # First place all FP32 biases in persistent handoff L1 (tiny, reused every frame).
    bias_addrs: Dict[int, Tuple[int, int]] = {}
    for layer_idx, _w_bytes, b_bytes, _reuse in layer_weight_reqs:
        if b_bytes > 0:
            addr = align_up(handoff_cursor, align)
            sz = align_up(b_bytes, align)
            if addr + sz > handoff_limit:
                raise MemoryError(
                    f"Handoff L1 overflow placing layer {layer_idx} bias ({sz} B)"
                )
            handoff_cursor = addr + sz
            bias_addrs[layer_idx] = (addr, sz)
            regions.append(L1Region(f"bias_l{layer_idx}", addr, sz, -1, -1, "handoff", "BRISC"))
        else:
            bias_addrs[layer_idx] = (0, 0)

    # Pin highest-priority layer weights in persistent L1 pin region; spill remainder to DRAM.
    for layer_idx, w_bytes, _b_bytes, _reuse in priority_order:
        b_addr, b_sz = bias_addrs[layer_idx]
        w_sz_l1 = align_up(max(w_bytes, align), align)
        pin_addr = align_up(pin_cursor, align)

        if pin_addr + w_sz_l1 <= pin_limit:
            pin_cursor = pin_addr + w_sz_l1
            regions.append(
                L1Region(f"pin_w_l{layer_idx}", pin_addr, w_sz_l1, -1, -1, "pinned_weight", "TRISC0")
            )
            alloc_by_idx[layer_idx] = WeightAllocation(
                layer_idx=layer_idx,
                l1_pinned=True,
                pin_l1_addr=pin_addr,
                pin_l1_bytes=w_sz_l1,
                bias_l1_addr=b_addr,
                bias_l1_bytes=b_sz,
                dram_channel=layer_idx % spec.memory.dram_channels,
                dram_offset=0,
                dram_bytes=0,
            )
        else:
            # Spill to DRAM with SYS-1419 >= 2 KiB and 64-byte alignment guarantee.
            ch = layer_idx % spec.memory.dram_channels
            d_off = align_up(dram_cursors[ch], dram_align)
            d_sz = align_up(max(w_bytes, dram_min), dram_align)
            dram_cursors[ch] = d_off + d_sz
            alloc_by_idx[layer_idx] = WeightAllocation(
                layer_idx=layer_idx,
                l1_pinned=False,
                pin_l1_addr=0,
                pin_l1_bytes=0,
                bias_l1_addr=b_addr,
                bias_l1_bytes=b_sz,
                dram_channel=ch,
                dram_offset=d_off,
                dram_bytes=d_sz,
            )

    ordered = [alloc_by_idx[idx] for idx, _, _, _ in layer_weight_reqs]
    return ordered, regions
