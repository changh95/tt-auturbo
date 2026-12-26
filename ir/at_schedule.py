# SPDX-License-Identifier: Apache-2.0
"""Stage 3 -> 4 -> 5 Interface: AT-Schedule Low-Level Execution IR.

Captures static per-tile L1 and DRAM allocations, NoC transfers, read-landing
barriers, CB/TRISC synchronization invariants, overlay icache invalidations, and
per-layer kernel execution plans produced by AT-Turbo and formally verified by
AT-Verify before AT-Emit generates firmware, host proxy, weights, and runtime.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class L1Region:
    """Static per-tile L1 SRAM interval with step lifetime bounds."""

    name: str
    addr: int
    size: int
    lifetime_start: int
    lifetime_end: int
    kind: str
    owner: str = "BRISC"

    @property
    def end(self) -> int:
        """Exclusive end byte address of this region."""
        return self.addr + self.size

    @property
    def persistent(self) -> bool:
        """Return True when the region persists across all schedule steps."""
        return self.lifetime_start < 0 or self.lifetime_end < 0


@dataclass
class NoCTransfer:
    """Scheduled NoC0/NoC1 read, write, or multicast transaction and its completion guard."""

    transfer_id: str
    step_idx: int
    direction: str
    noc_id: int
    src_space: str
    dst_space: str
    addr: int
    size_bytes: int
    guard_kind: str
    linked_mcast: bool = False
    acked_mcast: bool = True
    bounded_wait: bool = True
    used_after: bool = True


@dataclass
class TriscDispatch:
    """Three-TRISC kernel dispatch with loop trip counts and CB producer ownership."""

    step_idx: int
    kernel_kind: str
    trisc0_trips: int
    trisc1_trips: int
    trisc2_trips: int
    cb_producers: Dict[str, str] = field(default_factory=dict)
    bounded_wait: bool = True


@dataclass
class OverlayLoad:
    """Runtime code overlay load event and its icache invalidation status."""

    step_idx: int
    slot_addr: int
    size_bytes: int
    emits_icache_invalidate: bool


@dataclass
class SyncBarrier:
    """Cross-tile synchronization barrier with monotonic sequence ID and dependencies."""

    barrier_id: str
    step_idx: int
    seq_id: int
    participating_tiles: List[int]
    depends_on_barriers: List[str] = field(default_factory=list)
    bounded_wait: bool = True
    tile_mask: List[int] = field(default_factory=list)


@dataclass
class TileShard:
    """Per-tile output strip partition and L1/DRAM weight location for one layer."""

    tile_idx: int
    strip_start: int
    strip_count: int
    n_start: int
    n_count: int
    pin_l1_addr: int
    pin_l1_bytes: int
    dram_channel: int
    dram_offset: int
    dram_bytes: int


@dataclass
class FusedLayerPlan:
    """Execution plan for one fused megakernel step across the active Tensix grid."""

    step_idx: int
    name: str
    source_op_ids: List[str]
    kernel_template: str
    input_tensor: str
    output_tensor: str
    residual_tensor: Optional[str]
    m_logical: int
    m_padded: int
    k_logical: int
    k_padded: int
    n_logical: int
    n_padded: int
    weight_param: str
    bias_param: Optional[str]
    weight_format: str
    fidelity: int
    pre_norm: str
    norm_eps: float
    activation: str
    l1_pinned: bool
    input_l1_addr: int
    output_l1_addr: int
    residual_l1_addr: int
    save_residual_l1_addr: int
    bias_l1_addr: int
    bias_l1_bytes: int
    shards: List[TileShard]
    predicted_cycles: float
    op_kind: str = "LINEAR_FUSED"
    src1_l1_addr: int = 0
    src2_l1_addr: int = 0
    aux_l1_addr: int = 0
    aux_l1_bytes: int = 0
    num_q_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    causal: bool = False
    attn_scale: float = 0.0
    rope_theta: float = 10000.0
    gated_mode: str = "NONE"
    im2col_h_in: int = 0
    im2col_w_in: int = 0
    im2col_c_in: int = 0
    im2col_h_out: int = 0
    im2col_w_out: int = 0
    im2col_kh: int = 0
    im2col_kw: int = 0
    im2col_sh: int = 1
    im2col_sw: int = 1
    im2col_ph: int = 0
    im2col_pw: int = 0
    concat_c0: int = 0
    concat_c1: int = 0
    weight_param2: Optional[str] = None
    norm_to_xtiled: bool = False
    out_to_xtiled: bool = False
    extra_weight_params: List[str] = field(default_factory=list)
    extra_output_tensors: List[str] = field(default_factory=list)
    extra_output_l1_addrs: List[int] = field(default_factory=list)
    extra_output_n_logical: List[int] = field(default_factory=list)
    attn_fpu: bool = False
    bmm_transpose_b: bool = False
    placement: str = "WIDTH_SHARDED"
    m_groups: int = 1
    n_groups: int = 1
    in_placement: str = "REPLICATED"
    src1_placement: str = "REPLICATED"
    res_placement: str = "REPLICATED"
    out_placement: str = "REPLICATED"
    sfpu_dag: Optional[Dict[str, Any]] = None
    sfpu_dual_dst: bool = False
    shared_pack: bool = False
    next_m_groups: int = 1
    bias_in_k: bool = False
    extra_bias_params: List[Optional[str]] = field(default_factory=list)
    next_bias_in_k: bool = False
    native_bf16_out: bool = False
    row_local_allgather: bool = False
    dist_layout: str = "REPLICATED"
    collective_kind: str = "NONE"
    in_in_dram: bool = False
    in_dram_base: int = 0
    in_dram_row_stride: int = 0
    in_dram_rows_per_stripe: int = 1
    out_in_dram: bool = False
    out_dram_base: int = 0
    out_dram_row_stride: int = 0
    out_dram_rows_per_stripe: int = 1
    src1_in_dram: bool = False
    src1_dram_base: int = 0
    src1_dram_row_stride: int = 0
    src1_dram_rows_per_stripe: int = 1
    res_in_dram: bool = False
    res_dram_base: int = 0
    res_dram_row_stride: int = 0
    res_dram_rows_per_stripe: int = 1
    conv_dh: int = 1
    conv_dw: int = 1
    post_res_act: bool = False
    src2_in_dram: bool = False
    src2_dram_base: int = 0
    src2_dram_row_stride: int = 0
    src2_dram_rows_per_stripe: int = 1
    aux_in_dram: bool = False
    aux_dram_base: int = 0
    aux_dram_bytes: int = 0
    aux_param: Optional[str] = None
    aux_param2: Optional[str] = None
    rope_style: str = "THETA"
    slice_dim: int = 0
    slice_start: int = 0
    slice_len: int = 0
    slice_src_rows: int = 0
    slice_src_cols: int = 0
    transpose_perm: List[int] = field(default_factory=list)
    transpose_in_shape: List[int] = field(default_factory=list)
    scalar_const: float = 0.0
    scalar_const2: float = 0.0
    src1_rows: int = 0
    src1_cols: int = 0
    batch_views: int = 1
    extra_out_dram_bases: List[int] = field(default_factory=list)
    extra_out_dram_row_strides: List[int] = field(default_factory=list)
    extra_out_dram_rows_per_stripe: List[int] = field(default_factory=list)


@dataclass
class ATSchedule:
    """Complete statically scheduled megakernel program for a single chip."""

    model_name: str
    target_id: str
    batch_size: int
    active_tiles: int
    input_tensor: str
    output_tensor: str
    input_logical_shape: List[int]
    output_logical_shape: List[int]
    l1_regions: List[L1Region]
    layers: List[FusedLayerPlan]
    noc_transfers: List[NoCTransfer]
    trisc_dispatches: List[TriscDispatch]
    overlay_loads: List[OverlayLoad]
    barriers: List[SyncBarrier]
    summary: Dict[str, Any] = field(default_factory=dict)
    dram_tile_channels: List[int] = field(default_factory=list)
    dram_tile_slots: List[int] = field(default_factory=list)
    input_in_dram: bool = False
    input_dram_base: int = 0
    input_dram_row_stride: int = 0
    input_dram_rows_per_stripe: int = 1
    output_in_dram: bool = False
    output_dram_base: int = 0
    output_dram_row_stride: int = 0
    output_dram_rows_per_stripe: int = 1
    dram_act_total_bytes: int = 0
    const_param_slots: List[Dict[str, Any]] = field(default_factory=list)
    tier3_inputs: List[Dict[str, Any]] = field(default_factory=list)
    tier3_outputs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the schedule to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ATSchedule":
        """Reconstruct an ``ATSchedule`` from a serialized dictionary."""
        layers = []
        for lyr in d["layers"]:
            ld = dict(lyr)
            ld["shards"] = [TileShard(**s) for s in lyr["shards"]]
            ld["in_in_dram"] = bool(ld.get("in_in_dram", False))
            ld["in_dram_base"] = int(ld.get("in_dram_base", 0))
            ld["in_dram_row_stride"] = int(ld.get("in_dram_row_stride", 0))
            ld["in_dram_rows_per_stripe"] = int(ld.get("in_dram_rows_per_stripe", 1))
            ld["out_in_dram"] = bool(ld.get("out_in_dram", False))
            ld["out_dram_base"] = int(ld.get("out_dram_base", 0))
            ld["out_dram_row_stride"] = int(ld.get("out_dram_row_stride", 0))
            ld["out_dram_rows_per_stripe"] = int(ld.get("out_dram_rows_per_stripe", 1))
            ld["src1_in_dram"] = bool(ld.get("src1_in_dram", False))
            ld["src1_dram_base"] = int(ld.get("src1_dram_base", 0))
            ld["src1_dram_row_stride"] = int(ld.get("src1_dram_row_stride", 0))
            ld["src1_dram_rows_per_stripe"] = int(ld.get("src1_dram_rows_per_stripe", 1))
            ld["res_in_dram"] = bool(ld.get("res_in_dram", False))
            ld["res_dram_base"] = int(ld.get("res_dram_base", 0))
            ld["res_dram_row_stride"] = int(ld.get("res_dram_row_stride", 0))
            ld["res_dram_rows_per_stripe"] = int(ld.get("res_dram_rows_per_stripe", 1))
            ld["conv_dh"] = int(ld.get("conv_dh", 1))
            ld["conv_dw"] = int(ld.get("conv_dw", 1))
            ld["post_res_act"] = bool(ld.get("post_res_act", False))
            ld["src2_in_dram"] = bool(ld.get("src2_in_dram", False))
            ld["src2_dram_base"] = int(ld.get("src2_dram_base", 0))
            ld["src2_dram_row_stride"] = int(ld.get("src2_dram_row_stride", 0))
            ld["src2_dram_rows_per_stripe"] = int(ld.get("src2_dram_rows_per_stripe", 1))
            ld["aux_in_dram"] = bool(ld.get("aux_in_dram", False))
            ld["aux_dram_base"] = int(ld.get("aux_dram_base", 0))
            ld["aux_dram_bytes"] = int(ld.get("aux_dram_bytes", 0))
            ld["aux_param"] = ld.get("aux_param", None)
            ld["aux_param2"] = ld.get("aux_param2", None)
            ld["rope_style"] = str(ld.get("rope_style", "THETA"))
            ld["slice_dim"] = int(ld.get("slice_dim", 0))
            ld["slice_start"] = int(ld.get("slice_start", 0))
            ld["slice_len"] = int(ld.get("slice_len", 0))
            ld["slice_src_rows"] = int(ld.get("slice_src_rows", 0))
            ld["slice_src_cols"] = int(ld.get("slice_src_cols", 0))
            ld["transpose_perm"] = [int(x) for x in ld.get("transpose_perm", [])]
            ld["transpose_in_shape"] = [int(x) for x in ld.get("transpose_in_shape", [])]
            ld["scalar_const"] = float(ld.get("scalar_const", 0.0))
            ld["scalar_const2"] = float(ld.get("scalar_const2", 0.0))
            ld["src1_rows"] = int(ld.get("src1_rows", 0))
            ld["src1_cols"] = int(ld.get("src1_cols", 0))
            ld["batch_views"] = int(ld.get("batch_views", 1))
            ld["extra_out_dram_bases"] = [int(x) for x in ld.get("extra_out_dram_bases", [])]
            ld["extra_out_dram_row_strides"] = [int(x) for x in ld.get("extra_out_dram_row_strides", [])]
            ld["extra_out_dram_rows_per_stripe"] = [int(x) for x in ld.get("extra_out_dram_rows_per_stripe", [])]
            layers.append(FusedLayerPlan(**ld))
        return cls(
            model_name=d["model_name"],
            target_id=d["target_id"],
            batch_size=int(d["batch_size"]),
            active_tiles=int(d["active_tiles"]),
            input_tensor=d["input_tensor"],
            output_tensor=d["output_tensor"],
            input_logical_shape=list(d["input_logical_shape"]),
            output_logical_shape=list(d["output_logical_shape"]),
            l1_regions=[L1Region(**r) for r in d["l1_regions"]],
            layers=layers,
            noc_transfers=[NoCTransfer(**t) for t in d["noc_transfers"]],
            trisc_dispatches=[TriscDispatch(**td) for td in d["trisc_dispatches"]],
            overlay_loads=[OverlayLoad(**o) for o in d["overlay_loads"]],
            barriers=[SyncBarrier(**b) for b in d["barriers"]],
            summary=dict(d.get("summary", {})),
            dram_tile_channels=[int(c) for c in d.get("dram_tile_channels", [])],
            dram_tile_slots=[int(s) for s in d.get("dram_tile_slots", [])],
            input_in_dram=bool(d.get("input_in_dram", False)),
            input_dram_base=int(d.get("input_dram_base", 0)),
            input_dram_row_stride=int(d.get("input_dram_row_stride", 0)),
            input_dram_rows_per_stripe=int(d.get("input_dram_rows_per_stripe", 1)),
            output_in_dram=bool(d.get("output_in_dram", False)),
            output_dram_base=int(d.get("output_dram_base", 0)),
            output_dram_row_stride=int(d.get("output_dram_row_stride", 0)),
            output_dram_rows_per_stripe=int(d.get("output_dram_rows_per_stripe", 1)),
            dram_act_total_bytes=int(d.get("dram_act_total_bytes", 0)),
            const_param_slots=[dict(s) for s in d.get("const_param_slots", [])],
            tier3_inputs=[dict(s) for s in d.get("tier3_inputs", [])],
            tier3_outputs=[dict(s) for s in d.get("tier3_outputs", [])],
        )

    def save(self, path: Path) -> None:
        """Write the schedule as formatted JSON."""
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ATSchedule":
        """Load an ``ATSchedule`` from a JSON file."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
