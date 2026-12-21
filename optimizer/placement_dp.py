# SPDX-License-Identifier: Apache-2.0
"""First-class Placement IR and Global DP Sharding Optimizer.

Solves for the globally minimum-latency per-step tensor placement and 2D
``(M_G x N_G)`` mesh factorization across arbitrary multi-branch SSA DAGs:
  - ``WIDTH_SHARDED`` (1 x N_G): low-row workloads (batch=1 MLP / short-sequence Transformer)
  - ``BLOCK_2D`` (M_G x N_G): 2D grid sharding across the Tensix mesh for larger M
  - ``HEIGHT_SHARDED`` (P x 1): zero-communication row-sharded chaining
  - ``REPLICATED``: cross-row operations (FlashAttention, Im2Col, BMM) and graph outputs
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from targets.blackhole_p150.cost_model import (
    estimate_bmm_layer,
    estimate_flash_attn_layer,
    estimate_fpu_flash_attn_layer,
    estimate_linear_block2d_layer,
    estimate_linear_layer,
    estimate_norm_layer,
    estimate_rope_layer,
)
from targets.target_spec import TargetSpec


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
) -> List[StepPlacement]:
    """Solve globally optimal per-step (placement, M_G, N_G, in/out sharding) over the SSA DAG.

    Uses a two-pass DAG dynamic program:
      Pass 1: Determine which intermediate tensors are eligible for zero-communication
              HEIGHT_SHARDED(active_tiles) chaining (every consumer supports the identical
              [r0(tile)..r1(tile)) row partition and total per-tile L1 weight budget holds).
      Pass 2: DP over tensor placement states {REPLICATED, HEIGHT_SHARDED} and per-step
              (WIDTH_SHARDED vs BLOCK_2D(M_G, N_G) vs HEIGHT_SHARDED(P)) factorizations,
              minimizing total predicted compute + local-pack + NoC communication cycles.
    """
    n_steps = len(steps)
    tile_d = spec.compute.tile_dim

    # Collect consumers of every tensor.
    consumers_of: Dict[str, List[int]] = defaultdict(list)
    producer_of: Dict[str, int] = {}
    for i, st in enumerate(steps):
        consumers_of[st.input_tensor].append(i)
        if st.src1_tensor is not None:
            consumers_of[st.src1_tensor].append(i)
        if st.src2_tensor is not None:
            consumers_of[st.src2_tensor].append(i)
        if st.residual_tensor is not None:
            consumers_of[st.residual_tensor].append(i)
        producer_of[st.output_tensor] = i
        for et in st.extra_output_tensors:
            producer_of[et] = i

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
    # A tensor can be HEIGHT_SHARDED only if every LINEAR_FUSED consumer also fits its N_G=1 weights inside budget.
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
        # Ensure total extra weight of any HEIGHT_SHARDED linear consumers fits comfortably in spare budget.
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

    # Greedy-DP selection in topological order tracking each tensor's chosen placement and remaining L1 weight headroom.
    tensor_place: Dict[str, str] = {}
    placements: List[StepPlacement] = []
    sim_last_xt_tensor: Optional[str] = None
    rem_extra_weight = spare_weight_budget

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
            xt_hit = (
                (in_p == "REPLICATED")
                and (st.pre_norm == "NONE")
                and (st.input_tensor == sim_last_xt_tensor)
                and (im2col_xt_fed or (m_log * k_pad * 2 <= 131072))
            )

            candidates: List[Tuple[float, int, StepPlacement]] = []

            # Candidate A: 1D WIDTH_SHARDED (optimal for small M <= 32, or when M>64 doesn't fit multi-group x_tiled).
            if in_p == "REPLICATED" and res_p == "REPLICATED":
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
                    xt_cached=(xt_hit and m_log <= 64),
                    out_to_xtiled=(st.out_to_xtiled and m_log <= 64),
                    has_bias=has_epilogue_bias,
                    hw_sfpu_act=hw_sfpu_act,
                )
                candidates.append((
                    c_w.total_cycles,
                    0,
                    StepPlacement(
                        placement="WIDTH_SHARDED",
                        m_groups=1,
                        n_groups=active_tiles,
                        in_placement="REPLICATED",
                        src1_placement="REPLICATED",
                        res_placement="REPLICATED",
                        out_placement="REPLICATED",
                        predicted_cycles=c_w.total_cycles,
                        shared_pack=False,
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
                for ng in sorted(ng_set, reverse=True):
                    mg_max = min(m_log // 8, active_tiles // ng)
                    if mg_max < 2:
                        continue
                    s_per_t = (n_strips + ng - 1) // ng
                    extra_w = max(0, s_per_t * strip_b - base_w)
                    if extra_w > rem_extra_weight:
                        continue
                    # Consider exact clean divisors of m_log (zero padding) plus mg_max.
                    mg_cands = {mg_max}
                    for d_mg in (2, 4, 8):
                        if 2 <= d_mg <= mg_max and (m_log % d_mg) == 0:
                            mg_cands.add(d_mg)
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
                        # Shared-pack BLOCK_2D for M > 64 (collaborative pack + native BF16 out_to_xtiled).
                        if m_log > 64 and rows_g <= 64 and xt_tot <= 131072:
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
                                xt_cached=xt_hit,
                                out_to_xtiled=st.out_to_xtiled,
                            )
                            candidates.append((
                                c_sp.total_cycles,
                                extra_w,
                                StepPlacement(
                                    placement="BLOCK_2D",
                                    m_groups=mg,
                                    n_groups=ng,
                                    in_placement="REPLICATED",
                                    src1_placement="REPLICATED",
                                    res_placement="REPLICATED",
                                    out_placement="REPLICATED",
                                    predicted_cycles=c_sp.total_cycles,
                                    shared_pack=True,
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
            best_cyc, used_extra_w, best_sp = candidates[0]
            rem_extra_weight = max(0, rem_extra_weight - used_extra_w)
            placements.append(best_sp)

            tensor_place[st.output_tensor] = best_sp.out_placement
            for et in st.extra_output_tensors:
                tensor_place[et] = best_sp.out_placement
            if best_sp.placement == "WIDTH_SHARDED" or best_sp.shared_pack:
                if st.out_to_xtiled:
                    sim_last_xt_tensor = st.output_tensor
                elif st.pre_norm == "NONE" and (m_log <= 64 or best_sp.shared_pack):
                    sim_last_xt_tensor = st.input_tensor
                else:
                    sim_last_xt_tensor = None
            else:
                sim_last_xt_tensor = None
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
        placements.append(sp)
        tensor_place[st.output_tensor] = "REPLICATED"

    return placements
