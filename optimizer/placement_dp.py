# SPDX-License-Identifier: Apache-2.0
"""First-class Placement IR and Global DP Sharding Optimizer.

Solves for the globally minimum-latency per-step tensor placement and 2D
``(M_G x N_G)`` mesh factorization across arbitrary multi-branch SSA DAGs:
  - ``WIDTH_SHARDED`` (1 x N_G): low-row workloads (batch=1 MLP / short-sequence Transformer)
  - ``BLOCK_2D`` (M_G x N_G): 2D grid sharding across the Tensix mesh for larger M
  - ``HEIGHT_SHARDED`` (P x 1): zero-communication row-sharded chaining
  - ``REPLICATED``: cross-row operations (FlashAttention, Im2Col, BMM) and graph outputs

Also solves Milestone M2 distributed execution flags:
  - ``native_bf16_out``: direct hardware TRISC2 PACR BF16 packing on passthrough
    ``out_to_xtiled`` linear layers with zero-preserving hardware SFPU activations
  - ``row_local_allgather``: Zero-Tile-0 1D intra-row gather + 1D row multicast
    (``REPLICATED_ROW`` / ``ROW_ALLGATHER``) on matching 10x12 ``BLOCK_2D`` chains
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ir.layout import CollectiveKind, DistLayout, LayoutKind, layout_transfer_cycles
from targets.blackhole_p150.cost_model import (
    _sync_mcast_cycles,
    estimate_bmm_layer,
    estimate_flash_attn_layer,
    estimate_fpu_flash_attn_layer,
    estimate_linear_block2d_layer,
    estimate_linear_layer,
    estimate_norm_layer,
    estimate_rope_layer,
)
from targets.target_spec import TargetSpec

# Hardware 32-lane SFPU activations that map 0.0 -> 0.0, keeping DST row padding exact 0x0000 BF16.
NATIVE_BF16_ZERO_PRESERVING_ACTS = frozenset({
    "NONE",
    "GELU",
    "SILU",
    "RELU",
    "SWIGLU_GU",
    "GEGLU_GU",
})

# Max multi-group BF16 x_tiled / compact_bf16 footprint (256 KiB < 320 KiB scratch default).
MULTI_GROUP_XT_MAX_BYTES = 262144


@dataclass(frozen=True)
class StepPlacement:
    """Solved per-step compute placement and input/output tensor sharding state."""

    placement: str        # WIDTH_SHARDED | BLOCK_2D | HEIGHT_SHARDED | REPLICATED
    m_groups: int         # M_G >= 1
    n_groups: int         # N_G >= 1 (M_G * N_G <= active_tiles)
    in_placement: str     # REPLICATED | HEIGHT_SHARDED
    src1_placement: str   # REPLICATED | HEIGHT_SHARDED
    res_placement: str    # REPLICATED | HEIGHT_SHARDED
    out_placement: str    # REPLICATED | HEIGHT_SHARDED
    predicted_cycles: float
    shared_pack: bool = False
    dist_layout: str = "REPLICATED"
    collective_kind: str = "NONE"
    native_bf16_out: bool = False
    row_local_allgather: bool = False


def is_native_bf16_out_eligible(
    st: Any,
    m_logical: int,
    m_groups: int,
    next_m_groups: int,
    out_to_xtiled: bool,
) -> bool:
    """Check Condition 1 for hardware TRISC2 PACR native BF16 output packing."""
    if st.op_kind != "LINEAR_FUSED":
        return False
    if not out_to_xtiled:
        return False
    if st.extra_output_tensors:
        return False
    no_epilogue_bias = (st.bias_param is None) or bool(getattr(st, "bias_in_k", False))
    no_residual = st.residual_tensor is None
    zero_preserving_act = st.activation in NATIVE_BF16_ZERO_PRESERVING_ACTS
    if not (no_epilogue_bias and no_residual and zero_preserving_act):
        return False
    if m_groups == 1:
        return (m_logical <= 64) and (next_m_groups == 1)
    rows_per_group = (m_logical + m_groups - 1) // m_groups
    return (next_m_groups == m_groups) and (rows_per_group <= 64)


def is_row_local_allgather_eligible(
    step_idx: int,
    steps: Sequence[Any],
    step_dims: Sequence[Tuple[int, int, int, int, int, int, str, int, List[int]]],
    placements: Sequence[StepPlacement],
    consumers_of: Dict[str, List[int]],
    graph_outputs: set,
    spec: TargetSpec,
    active_tiles: int,
    out_to_xtiled: bool,
    next_m_groups: int,
    l1_pinned_flags: Optional[Sequence[bool]] = None,
) -> bool:
    """Check Condition 2 for Zero-Tile-0 10x12 intra-row all-gather + 1D row multicast."""
    st = steps[step_idx]
    sp = placements[step_idx]
    grid_r = spec.grid.usable_rows
    grid_c = spec.grid.usable_cols

    if st.op_kind != "LINEAR_FUSED":
        return False
    if sp.placement != "BLOCK_2D" or sp.m_groups != grid_r or sp.n_groups != grid_c:
        return False
    if active_tiles != grid_r * grid_c:
        return False
    if not out_to_xtiled or next_m_groups != sp.m_groups:
        return False
    if st.output_tensor in graph_outputs or st.extra_output_tensors:
        return False
    if l1_pinned_flags is not None and not l1_pinned_flags[step_idx]:
        return False

    cons = consumers_of.get(st.output_tensor, [])
    if not cons:
        return False

    m_log = step_dims[step_idx][0]
    for c in cons:
        if c <= step_idx:
            return False
        cst = steps[c]
        csp = placements[c]
        if cst.op_kind != "LINEAR_FUSED":
            return False
        if cst.input_tensor != st.output_tensor:
            return False
        if st.output_tensor in (cst.src1_tensor, cst.src2_tensor, cst.residual_tensor):
            return False
        if cst.pre_norm != "NONE" or bool(getattr(cst, "bias_in_k", False)):
            return False
        if csp.placement != "BLOCK_2D" or csp.m_groups != grid_r or csp.n_groups != grid_c:
            return False
        if not csp.shared_pack:
            return False
        if step_dims[c][0] != m_log:
            return False
        if l1_pinned_flags is not None and not l1_pinned_flags[c]:
            return False

    max_c = max(cons)
    for k in range(step_idx + 1, max_c):
        kst = steps[k]
        if (
            (kst.op_kind == "LINEAR_FUSED" and kst.input_tensor != st.output_tensor)
            or (kst.op_kind in ("NORM", "IM2COL") and kst.norm_to_xtiled)
            or (kst.op_kind == "FLASH_ATTN" and kst.out_to_xtiled)
        ):
            return False

    return True


def _row_independent_op(st: Any) -> bool:
    return st.op_kind in ("LINEAR_FUSED", "NORM", "ROPE", "GATED_ACT", "CONCAT_C")


def _can_consume_height_sharded(st: Any, active_tiles: int, m_log: int) -> bool:
    if active_tiles <= 1 or m_log < active_tiles:
        return False
    if st.op_kind == "NORM":
        return not st.norm_to_xtiled
    if st.op_kind in ("ROPE", "GATED_ACT", "CONCAT_C"):
        return True
    if st.op_kind == "LINEAR_FUSED":
        return (not st.out_to_xtiled) and (not st.extra_output_tensors)
    return False


def solve_global_placements(
    steps: List[Any],
    step_dims: List[Tuple[int, int, int, int, int, int, str, int, List[int]]],
    attn_fpu_flags: List[bool],
    graph_outputs: set,
    spec: TargetSpec,
    active_tiles: int,
    l1_weight_budget_per_tile: int,
    xt_max_bytes: int = MULTI_GROUP_XT_MAX_BYTES,
) -> List[StepPlacement]:
    """Solve globally optimal per-step (placement, M_G, N_G, in/out sharding) over the SSA DAG.

    Uses a two-pass DAG dynamic program plus M2 distributed collective post-validation:
      Pass 1: Determine which intermediate tensors are eligible for zero-communication
              HEIGHT_SHARDED(active_tiles) chaining (every consumer supports the identical
              [r0(tile)..r1(tile)) row partition and total per-tile L1 weight budget holds).
      Pass 2: DP over tensor placement states {REPLICATED, HEIGHT_SHARDED} and per-step
              (WIDTH_SHARDED vs BLOCK_2D(M_G, N_G) vs HEIGHT_SHARDED(P)) factorizations,
              including 10x parallel intra-row all-gather (ROW_ALLGATHER) and hardware
              TRISC2 PACR native BF16 output packing savings.
      Pass 3: Post-validate Condition 1 (`native_bf16_out`) and Condition 2
              (`row_local_allgather`) across all consumers and tag every step with its
              first-class `dist_layout` and `collective_kind`.
    """
    n_steps = len(steps)
    tile_d = spec.compute.tile_dim
    grid_r = spec.grid.usable_rows
    grid_c = spec.grid.usable_cols
    full_2d_mesh = active_tiles == grid_r * grid_c

    # Collect consumers of every tensor.
    consumers_of: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(steps):
        consumers_of[st.input_tensor].append(i)
        if st.src1_tensor is not None:
            consumers_of[st.src1_tensor].append(i)
        if st.src2_tensor is not None:
            consumers_of[st.src2_tensor].append(i)
        if st.residual_tensor is not None:
            consumers_of[st.residual_tensor].append(i)

    # Precompute baseline per-tile weight footprint (under WIDTH_SHARDED) so we know spare L1 weight budget.
    base_weight_bytes = 0
    for i, st in enumerate(steps):
        if st.op_kind != "LINEAR_FUSED":
            continue
        _m, _mp, _k, k_pad, _n, n_pad, l_fmt, _fid, _ex = step_dims[i]
        n_strips = n_pad // tile_d
        gu_mult = 2 if st.weight_param2 is not None else 1
        max_s = (n_strips + active_tiles - 1) // active_tiles
        base_weight_bytes += max_s * spec.strip_bytes(l_fmt, k_pad) * gu_mult

    spare_weight_budget = max(0, l1_weight_budget_per_tile - base_weight_bytes)

    # First pass: check which step outputs can stay HEIGHT_SHARDED(active_tiles) with zero NoC.
    hs_eligible_step: List[bool] = [False] * n_steps
    for i, st in enumerate(steps):
        m_log, _mp, _k, _kp, _n, _np, _fmt, _fid, _ex = step_dims[i]
        if active_tiles <= 1 or m_log < active_tiles:
            continue
        if st.output_tensor in graph_outputs or st.extra_output_tensors:
            continue
        if not _row_independent_op(st):
            continue
        if st.op_kind == "NORM" and st.norm_to_xtiled:
            continue
        if st.op_kind == "LINEAR_FUSED" and st.out_to_xtiled:
            continue
        cons = consumers_of.get(st.output_tensor, [])
        if not cons:
            continue
        lin_extra = 0
        for c in cons:
            cst = steps[c]
            if cst.op_kind == "LINEAR_FUSED":
                _cm, _cmp, _ck, ck_pad, _cn, cn_pad, cfmt, _cfid, _cex = step_dims[c]
                cn_strips = cn_pad // tile_d
                cgu = 2 if cst.weight_param2 is not None else 1
                cbase_s = (cn_strips + active_tiles - 1) // active_tiles
                lin_extra += max(0, (cn_strips - cbase_s) * spec.strip_bytes(cfmt, ck_pad) * cgu)
        if lin_extra > spare_weight_budget // 2:
            continue
        if all(
            _can_consume_height_sharded(steps[c], active_tiles, step_dims[c][0])
            and step_dims[c][0] == m_log
            for c in cons
        ):
            hs_eligible_step[i] = True

    def _rla_lookahead_feasible(step_idx: int, rem_w: int, prod_extra_w: int) -> bool:
        """Check whether step_idx and all consumers of its output can share 10x12 BLOCK_2D row-local allgather."""
        if not full_2d_mesh:
            return False
        st_i = steps[step_idx]
        m_i, _mp, _k, _kp, _n, n_pad_i, _fmt, _fid, _ex = step_dims[step_idx]
        if st_i.op_kind != "LINEAR_FUSED" or not st_i.out_to_xtiled:
            return False
        if st_i.output_tensor in graph_outputs or st_i.extra_output_tensors:
            return False
        rows_g = (m_i + grid_r - 1) // grid_r
        if m_i <= 64 or rows_g > 64:
            return False
        nt_g = ((rows_g + 7) // 8) * 8
        if grid_r * (n_pad_i // 16) * nt_g * 32 > xt_max_bytes:
            return False
        cons = consumers_of.get(st_i.output_tensor, [])
        if not cons:
            return False
        cons_extra_w = 0
        for c in cons:
            if c <= step_idx:
                return False
            cst = steps[c]
            if (
                cst.op_kind != "LINEAR_FUSED"
                or cst.input_tensor != st_i.output_tensor
                or st_i.output_tensor in (cst.src1_tensor, cst.src2_tensor, cst.residual_tensor)
                or cst.pre_norm != "NONE"
                or bool(getattr(cst, "bias_in_k", False))
            ):
                return False
            cm, _cmp, _ck, ck_pad, _cn, cn_pad, cfmt, _cfid, _cex = step_dims[c]
            if cm != m_i:
                return False
            if grid_r * (ck_pad // 16) * nt_g * 32 > xt_max_bytes:
                return False
            cn_strips = cn_pad // tile_d
            cgu = 2 if cst.weight_param2 is not None else 1
            cstrip_b = spec.strip_bytes(cfmt, ck_pad) * cgu
            cbase_s = (cn_strips + active_tiles - 1) // active_tiles
            cs_per_t = (cn_strips + grid_c - 1) // grid_c
            cons_extra_w += max(0, (cs_per_t - cbase_s) * cstrip_b)
        if prod_extra_w + cons_extra_w > rem_w:
            return False
        max_c = max(cons)
        for k in range(step_idx + 1, max_c):
            kst = steps[k]
            if (
                (kst.op_kind == "LINEAR_FUSED" and kst.input_tensor != st_i.output_tensor)
                or (kst.op_kind in ("NORM", "IM2COL") and kst.norm_to_xtiled)
                or (kst.op_kind == "FLASH_ATTN" and kst.out_to_xtiled)
            ):
                return False
        return True

    # Greedy-DP selection in topological order tracking each tensor's chosen placement and remaining L1 weight headroom.
    tensor_place: Dict[str, str] = {}
    placements: List[StepPlacement] = []
    sim_last_xt_tensor: Optional[str] = None
    sim_last_xt_mg: int = 1
    sim_last_xt_row_local: bool = False
    rem_extra_weight = spare_weight_budget

    src_2d_mesh = DistLayout(LayoutKind.SHARD_2D.value, grid_r, grid_c, "bf16", grid_r, grid_c)
    dst_row_mesh = DistLayout(LayoutKind.REPLICATED_ROW.value, grid_r, grid_c, "bf16", grid_r, grid_c)

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _ex = step_dims[i]
        in_p = tensor_place.get(st.input_tensor, "REPLICATED")
        src1_p = tensor_place.get(st.src1_tensor, "REPLICATED") if st.src1_tensor else "REPLICATED"
        res_p = tensor_place.get(st.residual_tensor, "REPLICATED") if st.residual_tensor else "REPLICATED"

        if st.op_kind == "LINEAR_FUSED":
            n_strips = n_pad // tile_d
            gu_mult = 2 if st.weight_param2 is not None else 1
            strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            base_s = (n_strips + active_tiles - 1) // active_tiles
            base_w = base_s * strip_b
            hw_sfpu_act = (st.bias_param is None or getattr(st, "bias_in_k", False)) and (st.activation != "NONE")
            has_epilogue_bias = (st.bias_param is not None) and (not getattr(st, "bias_in_k", False))
            im2col_xt_fed = (
                i > 0
                and steps[i - 1].op_kind == "IM2COL"
                and getattr(steps[i - 1], "norm_to_xtiled", False)
                and steps[i - 1].output_tensor == st.input_tensor
            )
            xt_base_hit = (
                (in_p == "REPLICATED")
                and (st.pre_norm == "NONE")
                and (st.input_tensor == sim_last_xt_tensor)
                and (im2col_xt_fed or (m_log * k_pad * 2 <= xt_max_bytes))
            )

            candidates: List[Tuple[float, int, StepPlacement]] = []

            # Candidate A: 1D WIDTH_SHARDED (optimal for small M <= 32, or when M>64 doesn't fit multi-group x_tiled).
            if in_p == "REPLICATED" and res_p == "REPLICATED":
                xt_hit_1d = xt_base_hit and (sim_last_xt_mg == 1) and (not sim_last_xt_row_local)
                out_xt_1d = st.out_to_xtiled and m_log <= 64
                c_w = estimate_linear_layer(
                    spec=spec,
                    m_rows=m_log,
                    k_padded=k_pad,
                    n_padded=n_pad,
                    active_tiles=active_tiles,
                    weight_format=l_fmt,
                    fidelity=l_fid,
                    l1_pinned=True,
                    has_activation=(st.activation != "NONE"),
                    has_residual=(st.residual_tensor is not None),
                    has_pre_norm=(st.pre_norm != "NONE"),
                    dual_dst_gu=(st.weight_param2 is not None),
                    xt_cached=(xt_hit_1d and m_log <= 64),
                    out_to_xtiled=out_xt_1d,
                    has_bias=has_epilogue_bias,
                    hw_sfpu_act=hw_sfpu_act,
                )
                cyc_w = c_w.total_cycles
                nat_bf16_1d = is_native_bf16_out_eligible(st, m_log, 1, 1, out_xt_1d)
                if nat_bf16_1d:
                    # Hardware TRISC2 PACR eliminates BRISC FP32->BF16 conversion loop (~10 cyc/elem).
                    elems_t = base_s * tile_d * m_log
                    cyc_w = max(1.0, cyc_w - elems_t * 10.0)
                candidates.append((
                    cyc_w,
                    0,
                    StepPlacement(
                        placement="WIDTH_SHARDED",
                        m_groups=1,
                        n_groups=active_tiles,
                        in_placement="REPLICATED",
                        src1_placement="REPLICATED",
                        res_placement="REPLICATED",
                        out_placement="REPLICATED",
                        predicted_cycles=cyc_w,
                        shared_pack=False,
                        native_bf16_out=nat_bf16_1d,
                    ),
                ))

            # Candidate B: 2D BLOCK_2D(M_G, N_G) with >=8 rows per group matching Blackhole FPU SrcB granularity.
            if (
                in_p == "REPLICATED"
                and res_p == "REPLICATED"
                and not im2col_xt_fed
                and active_tiles >= 2
                and m_log >= 16
            ):
                ng_set = set()
                ng_cur = min(n_strips, active_tiles)
                while ng_cur >= 1:
                    ng_set.add(ng_cur)
                    if ng_cur == 1:
                        break
                    ng_cur = (ng_cur + 1) // 2 if ng_cur > 2 else 1
                if full_2d_mesh and grid_c <= active_tiles:
                    ng_set.add(grid_c)
                for ng in sorted(ng_set, reverse=True):
                    mg_max = min(m_log // 8, active_tiles // ng)
                    if mg_max < 2:
                        continue
                    s_per_t = (n_strips + ng - 1) // ng
                    extra_w = max(0, s_per_t * strip_b - base_w)
                    if extra_w > rem_extra_weight:
                        continue
                    # Consider clean divisors of m_log, mg_max, producer's x_tiled mg, and grid_rows for 10x12 RLA.
                    mg_cands = {mg_max}
                    for d_mg in (2, 4, 8):
                        if 2 <= d_mg <= mg_max and (m_log % d_mg) == 0:
                            mg_cands.add(d_mg)
                    if xt_base_hit and 2 <= sim_last_xt_mg <= mg_max:
                        mg_cands.add(sim_last_xt_mg)
                    if full_2d_mesh and ng == grid_c and grid_r <= mg_max:
                        mg_cands.add(grid_r)
                    for mg in sorted(mg_cands):
                        rows_g = (m_log + mg - 1) // mg
                        nt_g = ((rows_g + 7) // 8) * 8
                        xt_tot = mg * (k_pad // 16) * nt_g * 32
                        # Local-pack BLOCK_2D (allowed when not out_to_xtiled).
                        if not st.out_to_xtiled:
                            c_2d = estimate_linear_block2d_layer(
                                spec=spec,
                                m_rows=m_log,
                                k_padded=k_pad,
                                n_padded=n_pad,
                                active_tiles=active_tiles,
                                m_groups=mg,
                                n_groups=ng,
                                weight_format=l_fmt,
                                fidelity=l_fid,
                                l1_pinned=True,
                                has_activation=(st.activation != "NONE"),
                                has_residual=(st.residual_tensor is not None),
                                has_pre_norm=(st.pre_norm != "NONE"),
                                dual_dst_gu=(st.weight_param2 is not None),
                                has_bias=has_epilogue_bias,
                                hw_sfpu_act=hw_sfpu_act,
                                out_height_sharded=False,
                                shared_pack=False,
                            )
                            candidates.append((
                                c_2d.total_cycles,
                                extra_w,
                                StepPlacement(
                                    placement="BLOCK_2D",
                                    m_groups=mg,
                                    n_groups=ng,
                                    in_placement="REPLICATED",
                                    src1_placement="REPLICATED",
                                    res_placement="REPLICATED",
                                    out_placement="REPLICATED",
                                    predicted_cycles=c_2d.total_cycles,
                                    shared_pack=False,
                                ),
                            ))
                        # Shared-pack BLOCK_2D for M > 64 (collaborative pack + native BF16 out_to_xtiled + row-local allgather).
                        if m_log > 64 and rows_g <= 64 and xt_tot <= xt_max_bytes:
                            xt_hit_2d = xt_base_hit and (sim_last_xt_mg == mg) and (
                                (not sim_last_xt_row_local) or (mg == grid_r and ng == grid_c)
                            )
                            c_sp = estimate_linear_block2d_layer(
                                spec=spec,
                                m_rows=m_log,
                                k_padded=k_pad,
                                n_padded=n_pad,
                                active_tiles=active_tiles,
                                m_groups=mg,
                                n_groups=ng,
                                weight_format=l_fmt,
                                fidelity=l_fid,
                                l1_pinned=True,
                                has_activation=(st.activation != "NONE"),
                                has_residual=(st.residual_tensor is not None),
                                has_pre_norm=(st.pre_norm != "NONE"),
                                dual_dst_gu=(st.weight_param2 is not None),
                                has_bias=has_epilogue_bias,
                                hw_sfpu_act=hw_sfpu_act,
                                out_height_sharded=False,
                                shared_pack=True,
                                xt_cached=xt_hit_2d,
                                out_to_xtiled=st.out_to_xtiled,
                            )
                            cyc_sp = c_sp.total_cycles
                            can_rla = (
                                full_2d_mesh
                                and mg == grid_r
                                and ng == grid_c
                                and _rla_lookahead_feasible(i, rem_extra_weight, extra_w)
                            )
                            if can_rla:
                                # Replace Tile-0 full-grid out_to_xtiled mcast with 10x parallel intra-row allgather.
                                tile0_out_noc = _sync_mcast_cycles(spec, active_tiles, m_log * n_pad * 2)
                                _, row_ag_noc = layout_transfer_cycles(
                                    src_2d_mesh, dst_row_mesh, m_log * n_pad * 2, spec
                                )
                                cyc_sp = max(1.0, cyc_sp - max(0.0, tile0_out_noc - row_ag_noc))
                            nat_bf16_2d = is_native_bf16_out_eligible(st, m_log, mg, mg, st.out_to_xtiled)
                            if nat_bf16_2d:
                                elems_t = s_per_t * tile_d * rows_g
                                cyc_sp = max(1.0, cyc_sp - elems_t * 8.0)
                            candidates.append((
                                cyc_sp,
                                extra_w,
                                StepPlacement(
                                    placement="BLOCK_2D",
                                    m_groups=mg,
                                    n_groups=ng,
                                    in_placement="REPLICATED",
                                    src1_placement="REPLICATED",
                                    res_placement="REPLICATED",
                                    out_placement="REPLICATED",
                                    predicted_cycles=cyc_sp,
                                    shared_pack=True,
                                    dist_layout=LayoutKind.REPLICATED_ROW.value if can_rla else LayoutKind.REPLICATED.value,
                                    collective_kind=(
                                        CollectiveKind.ROW_ALLGATHER.value
                                        if can_rla
                                        else (CollectiveKind.TILE0_GATHER_MCAST.value if active_tiles > 1 else CollectiveKind.NONE.value)
                                    ),
                                    native_bf16_out=nat_bf16_2d,
                                    row_local_allgather=can_rla,
                                ),
                            ))

            # Candidate C: HEIGHT_SHARDED(active_tiles x 1) with zero-NoC local output when eligible.
            if active_tiles >= 2 and not im2col_xt_fed and m_log >= active_tiles and (not st.out_to_xtiled) and (not st.extra_output_tensors):
                extra_w = max(0, n_strips * strip_b - base_w)
                if extra_w <= rem_extra_weight:
                    out_modes = ["HEIGHT_SHARDED", "REPLICATED"] if hs_eligible_step[i] else ["REPLICATED"]
                    for om in out_modes:
                        c_hs = estimate_linear_block2d_layer(
                            spec=spec,
                            m_rows=m_log,
                            k_padded=k_pad,
                            n_padded=n_pad,
                            active_tiles=active_tiles,
                            m_groups=active_tiles,
                            n_groups=1,
                            weight_format=l_fmt,
                            fidelity=l_fid,
                            l1_pinned=True,
                            has_activation=(st.activation != "NONE"),
                            has_residual=(st.residual_tensor is not None),
                            has_pre_norm=(st.pre_norm != "NONE"),
                            dual_dst_gu=(st.weight_param2 is not None),
                            has_bias=has_epilogue_bias,
                            hw_sfpu_act=hw_sfpu_act,
                            out_height_sharded=(om == "HEIGHT_SHARDED"),
                        )
                        candidates.append((
                            c_hs.total_cycles,
                            extra_w,
                            StepPlacement(
                                placement="HEIGHT_SHARDED",
                                m_groups=active_tiles,
                                n_groups=1,
                                in_placement=in_p,
                                src1_placement="REPLICATED",
                                res_placement=res_p,
                                out_placement=om,
                                predicted_cycles=c_hs.total_cycles,
                            ),
                        ))

            candidates.sort(key=lambda item: (item[0], item[1]))
            _best_cyc, used_extra_w, best_sp = candidates[0]
            rem_extra_weight = max(0, rem_extra_weight - used_extra_w)
            placements.append(best_sp)

            tensor_place[st.output_tensor] = best_sp.out_placement
            for et in st.extra_output_tensors:
                tensor_place[et] = best_sp.out_placement
            if best_sp.placement == "WIDTH_SHARDED" or best_sp.shared_pack:
                if st.out_to_xtiled:
                    sim_last_xt_tensor = st.output_tensor
                    sim_last_xt_mg = best_sp.m_groups if best_sp.shared_pack else 1
                    sim_last_xt_row_local = best_sp.row_local_allgather
                elif st.pre_norm == "NONE" and (m_log <= 64 or best_sp.shared_pack):
                    sim_last_xt_tensor = st.input_tensor
                    sim_last_xt_mg = best_sp.m_groups if best_sp.shared_pack else 1
                    sim_last_xt_row_local = False
                else:
                    sim_last_xt_tensor = None
                    sim_last_xt_mg = 1
                    sim_last_xt_row_local = False
            else:
                sim_last_xt_tensor = None
                sim_last_xt_mg = 1
                sim_last_xt_row_local = False
            continue

        # Non-Linear ops: evaluate HEIGHT_SHARDED (0-NoC local chain) vs REPLICATED.
        if st.op_kind == "NORM":
            if hs_eligible_step[i] and (not st.norm_to_xtiled):
                rows_per_t = (m_log + active_tiles - 1) // active_tiles
                cyc_hs = rows_per_t * k_log * 26.0
                sp = StepPlacement("HEIGHT_SHARDED", active_tiles, 1, in_p, "REPLICATED", "REPLICATED", "HEIGHT_SHARDED", cyc_hs)
            else:
                cyc_rep = estimate_norm_layer(spec, m_log, k_log, k_pad, active_tiles, st.norm_to_xtiled)
                sp = StepPlacement("REPLICATED", 1, 1, in_p, "REPLICATED", "REPLICATED", "REPLICATED", cyc_rep)
                if st.norm_to_xtiled:
                    sim_last_xt_tensor = st.output_tensor
                    sim_last_xt_mg = 1
                    sim_last_xt_row_local = False
            placements.append(sp)
            tensor_place[st.output_tensor] = sp.out_placement
            continue

        if st.op_kind == "ROPE":
            if hs_eligible_step[i]:
                rows_per_t = (m_log + active_tiles - 1) // active_tiles
                cyc_hs = rows_per_t * st.num_q_heads * st.head_dim * 16.0
                sp = StepPlacement("HEIGHT_SHARDED", active_tiles, 1, in_p, "REPLICATED", "REPLICATED", "HEIGHT_SHARDED", cyc_hs)
            else:
                cyc_rep = estimate_rope_layer(spec, m_log, st.num_q_heads, st.head_dim, active_tiles)
                sp = StepPlacement("REPLICATED", 1, 1, in_p, "REPLICATED", "REPLICATED", "REPLICATED", cyc_rep)
            placements.append(sp)
            tensor_place[st.output_tensor] = sp.out_placement
            continue

        if st.op_kind == "CONCAT_C":
            rows_per_t = (m_log + active_tiles - 1) // active_tiles
            if hs_eligible_step[i]:
                cyc_hs = rows_per_t * n_log * 6.0
                sp = StepPlacement("HEIGHT_SHARDED", active_tiles, 1, in_p, src1_p, "REPLICATED", "HEIGHT_SHARDED", cyc_hs)
            else:
                cyc_rep = 1500.0 + rows_per_t * n_log * 6.0
                sp = StepPlacement("REPLICATED", 1, 1, in_p, src1_p, "REPLICATED", "REPLICATED", cyc_rep)
            placements.append(sp)
            tensor_place[st.output_tensor] = sp.out_placement
            continue

        if st.op_kind == "GATED_ACT":
            if hs_eligible_step[i]:
                rows_per_t = (m_log + active_tiles - 1) // active_tiles
                cyc_hs = rows_per_t * n_log * 35.0
                sp = StepPlacement("HEIGHT_SHARDED", active_tiles, 1, in_p, src1_p, "REPLICATED", "HEIGHT_SHARDED", cyc_hs)
            else:
                elems_per_t = (m_log * n_log + active_tiles - 1) // active_tiles
                cyc_rep = 2000.0 + elems_per_t * 35.0
                sp = StepPlacement("REPLICATED", 1, 1, in_p, src1_p, "REPLICATED", "REPLICATED", cyc_rep)
            placements.append(sp)
            tensor_place[st.output_tensor] = sp.out_placement
            continue

        if st.op_kind == "FLASH_ATTN":
            if attn_fpu_flags[i]:
                cyc = estimate_fpu_flash_attn_layer(
                    spec, m_log, st.num_q_heads, st.num_kv_heads, st.head_dim, active_tiles, st.causal
                )
                if st.out_to_xtiled:
                    sim_last_xt_tensor = st.output_tensor
                    sim_last_xt_mg = 1
                    sim_last_xt_row_local = False
            else:
                cyc = estimate_flash_attn_layer(spec, m_log, st.num_q_heads, st.head_dim, active_tiles)
            sp = StepPlacement("REPLICATED", 1, 1, "REPLICATED", "REPLICATED", "REPLICATED", "REPLICATED", cyc)
            placements.append(sp)
            tensor_place[st.output_tensor] = "REPLICATED"
            continue

        if st.op_kind == "BMM":
            n_per_h = n_log // max(1, st.num_q_heads)
            cyc = estimate_bmm_layer(spec, m_log, st.head_dim, n_per_h, st.num_q_heads, st.num_kv_heads, active_tiles)
            sp = StepPlacement("REPLICATED", 1, 1, "REPLICATED", "REPLICATED", "REPLICATED", "REPLICATED", cyc)
            placements.append(sp)
            tensor_place[st.output_tensor] = "REPLICATED"
            continue

        # IM2COL (spatial cross-row context requires REPLICATED input; norm_to_xtiled bypasses FP32 output).
        rows_per_t = (m_log + active_tiles - 1) // active_tiles
        cyc = 2000.0 + rows_per_t * n_log * (4.0 if st.norm_to_xtiled else 8.0)
        sp = StepPlacement("REPLICATED", 1, 1, "REPLICATED", "REPLICATED", "REPLICATED", "REPLICATED", cyc)
        if st.norm_to_xtiled:
            sim_last_xt_tensor = st.output_tensor
            sim_last_xt_mg = 1
            sim_last_xt_row_local = False
        placements.append(sp)
        tensor_place[st.output_tensor] = "REPLICATED"

    # Pass 3: Post-validate M2 distributed flags against finalized consumer placements.
    finalized: List[StepPlacement] = []
    for i, st in enumerate(steps):
        sp = placements[i]
        m_log, _mp, _k, _kp, _n, n_pad, _fmt, _fid, _ex = step_dims[i]

        eff_out_xt = False
        eff_next_mg = 1
        if st.op_kind == "LINEAR_FUSED" and st.out_to_xtiled and i + 1 < n_steps:
            nxt_sp = placements[i + 1]
            nxt_mg = nxt_sp.m_groups if (nxt_sp.shared_pack and nxt_sp.m_groups > 1) else 1
            nxt_rows_g = (m_log + nxt_mg - 1) // nxt_mg
            if (m_log <= 64 and nxt_sp.m_groups == 1 and sp.m_groups == 1) or (
                (sp.shared_pack or m_log <= 64) and nxt_sp.shared_pack and nxt_rows_g <= 64
            ):
                nxt_nt_g = ((nxt_rows_g + 7) // 8) * 8
                xt_out_b = nxt_mg * (n_pad // 16) * nxt_nt_g * 32
                if xt_out_b <= xt_max_bytes:
                    eff_out_xt = True
                    eff_next_mg = nxt_mg

        rla_ok = is_row_local_allgather_eligible(
            step_idx=i,
            steps=steps,
            step_dims=step_dims,
            placements=placements,
            consumers_of=consumers_of,
            graph_outputs=graph_outputs,
            spec=spec,
            active_tiles=active_tiles,
            out_to_xtiled=eff_out_xt,
            next_m_groups=eff_next_mg,
        )
        nat_bf16_ok = is_native_bf16_out_eligible(
            st=st,
            m_logical=m_log,
            m_groups=sp.m_groups,
            next_m_groups=eff_next_mg,
            out_to_xtiled=eff_out_xt,
        )

        if rla_ok:
            dist_layout = LayoutKind.REPLICATED_ROW.value
            coll_kind = CollectiveKind.ROW_ALLGATHER.value
        elif sp.out_placement == "HEIGHT_SHARDED":
            dist_layout = LayoutKind.SHARD_H.value
            coll_kind = CollectiveKind.NONE.value
        else:
            dist_layout = LayoutKind.REPLICATED.value
            coll_kind = (
                CollectiveKind.TILE0_GATHER_MCAST.value if active_tiles > 1 else CollectiveKind.NONE.value
            )

        finalized.append(
            replace(
                sp,
                dist_layout=dist_layout,
                collective_kind=coll_kind,
                native_bf16_out=nat_bf16_ok,
                row_local_allgather=rla_ok,
            )
        )

    return finalized
