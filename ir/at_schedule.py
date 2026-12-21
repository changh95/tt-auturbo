# SPDX-License-Identifier: Apache-2.0
"""Stage 3 -> 4 -> 5 Interface: AT-Schedule Low-Level Execution IR.

Captures every resource allocation, memory interval, NoC transfer, read-landing
barrier, CB/TRISC synchronization invariant, overlay icache invalidation, and
per-layer kernel plan produced by AT-Turbo and formally checked by AT-Verify
before AT-Emit generates firmware, proxy, weights, and host runtime.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class L1Region:
    name: str
    addr: int
    size: int
    lifetime_start: int  # step index inclusive (-1 = persistent across all steps)
    lifetime_end: int    # step index inclusive (-1 = persistent across all steps)
    kind: str            # firmware | config | ctrl | fail_slots | scratch | handoff | pinned_weight | trisc | overlay
    owner: str = "BRISC" # BRISC | NCRISC | TRISC0 | TRISC1 | TRISC2 | SHARED

    @property
    def end(self) -> int:
        return self.addr + self.size

    @property
    def persistent(self) -> bool:
        return self.lifetime_start < 0 or self.lifetime_end < 0


@dataclass
class NoCTransfer:
    transfer_id: str
    step_idx: int
    direction: str       # READ | WRITE | MCAST
    noc_id: int          # 0 (read) or 1 (write)
    src_space: str       # DRAM | L1
    dst_space: str       # DRAM | L1
    addr: int
    size_bytes: int
    guard_kind: str      # NONE | OUTSTANDING_ID | GLOBAL_LANDED | WR_ACK
    linked_mcast: bool = False
    acked_mcast: bool = True
    bounded_wait: bool = True
    used_after: bool = True


@dataclass
class TriscDispatch:
    step_idx: int
    kernel_kind: str     # STRIP_MM | SUMMA_MM | VEC_WORK
    trisc0_trips: int
    trisc1_trips: int
    trisc2_trips: int
    cb_producers: Dict[str, str] = field(default_factory=dict)  # cb_name -> single producer RISC
    bounded_wait: bool = True


@dataclass
class OverlayLoad:
    step_idx: int
    slot_addr: int
    size_bytes: int
    emits_icache_invalidate: bool


@dataclass
class SyncBarrier:
    barrier_id: str
    step_idx: int
    seq_id: int
    participating_tiles: List[int]
    depends_on_barriers: List[str] = field(default_factory=list)
    bounded_wait: bool = True


@dataclass
class TileShard:
    tile_idx: int
    strip_start: int     # in 16-row strips
    strip_count: int
    n_start: int         # logical output channel start
    n_count: int         # logical output channels covered (padded)
    pin_l1_addr: int     # L1 address of pinned weights (0 if DRAM-streamed)
    pin_l1_bytes: int
    dram_channel: int
    dram_offset: int
    dram_bytes: int


@dataclass
class FusedLayerPlan:
    step_idx: int
    name: str
    source_op_ids: List[str]
    kernel_template: str  # L1_PINNED_STRIP_GEMM | DRAM_STREAMED_STRIP_GEMM | WIDTH_SHARDED_GEMV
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
    weight_format: str    # BF16 | BFP8 | BFP4
    fidelity: int         # 1 | 2 | 3 | 4
    pre_norm: str         # NONE | LAYERNORM | RMSNORM
    norm_eps: float
    activation: str       # NONE | GELU | SILU | RELU
    l1_pinned: bool
    input_l1_addr: int
    output_l1_addr: int
    residual_l1_addr: int
    save_residual_l1_addr: int
    bias_l1_addr: int
    bias_l1_bytes: int
    shards: List[TileShard]
    predicted_cycles: float
    # General Persistent Megakernel orthogonal op fields (defaults preserve backward compatibility).
    op_kind: str = "LINEAR_FUSED"       # LINEAR_FUSED | NORM | ROPE | FLASH_ATTN | GATED_ACT
    src1_l1_addr: int = 0               # K (FLASH_ATTN) or up/rhs (GATED_ACT)
    src2_l1_addr: int = 0               # V (FLASH_ATTN)
    aux_l1_addr: int = 0                # precomputed RoPE (cos, sin) table in persistent handoff L1
    aux_l1_bytes: int = 0
    num_q_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    causal: bool = False
    attn_scale: float = 0.0
    rope_theta: float = 10000.0
    gated_mode: str = "NONE"            # NONE | SWIGLU | GEGLU | MUL | ADD
    # Family-4 Data Movement fields (IM2COL / CONCAT_C)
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
    # Secondary weight param for fused dual-DST GATED_LINEAR (W_gate + W_up -> SwiGLU/GeGLU in TRISC1 SFPU).
    weight_param2: Optional[str] = None
    # True when a NORM step's output is consumed exclusively by LINEAR/GATED_LINEAR (enables direct BF16 x_tiled!).
    norm_to_xtiled: bool = False
    # True when a LINEAR_FUSED step's output is consumed exclusively by the immediately following LINEAR_FUSED.
    out_to_xtiled: bool = False
    # Horizontal fanout Linear fusion (e.g. Q/K/V or multi-branch Linear sharing identical input x_tiled).
    extra_weight_params: List[str] = field(default_factory=list)
    extra_output_tensors: List[str] = field(default_factory=list)
    extra_output_l1_addrs: List[int] = field(default_factory=list)
    extra_output_n_logical: List[int] = field(default_factory=list)
    # Phase 1: Tiled 3-TRISC Tensix FPU + 32-lane HW SFPU FlashAttention & general BatchedMatMul.
    attn_fpu: bool = False
    bmm_transpose_b: bool = False
    # Phase 2: First-Class Placement IR (WIDTH_SHARDED | BLOCK_2D | HEIGHT_SHARDED | REPLICATED).
    placement: str = "WIDTH_SHARDED"
    m_groups: int = 1
    n_groups: int = 1
    in_placement: str = "REPLICATED"
    src1_placement: str = "REPLICATED"
    res_placement: str = "REPLICATED"
    out_placement: str = "REPLICATED"
    # Phase 3: General programmable 32-lane Hardware SFPU DAG (replaces hardcoded activation/GLU patterns!).
    sfpu_dag: Optional[Dict[str, Any]] = None
    sfpu_dual_dst: bool = False
    # Opt-1/2: Shared 120-tile parallel x_tiled pack for BLOCK_2D + multi-group native BF16 out_to_xtiled!
    shared_pack: bool = False
    next_m_groups: int = 1


@dataclass
class ATSchedule:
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ATSchedule":
        layers = []
        for lyr in d["layers"]:
            ld = dict(lyr)
            ld["shards"] = [TileShard(**s) for s in lyr["shards"]]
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
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ATSchedule":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
