# SPDX-License-Identifier: Apache-2.0
"""Stage 3: AT-Turbo General Multi-Branch SSA DAG Persistent Megakernel Scheduler.

Compiles arbitrary static batch=1 SSA DAGs across the 4 orthogonal hardware
execution families into ONE Descriptor-Driven Persistent Megakernel schedule:
  - LINEAR_FUSED: [Single-consumer Norm] -> 3-TRISC STRIP_MM -> [Bias] -> [SFPU/BRISC Act] -> [Residual Add]
                  Supports Dual-DST Gated Linear (W_gate + W_up -> SwiGLU/GeGLU in TRISC1 HW SFPU),
                  Horizontal Fanout Linear Fusion (up to 3 sibling Linears sharing x_tiled, e.g. Q/K/V),
                  and Direct-to-x_tiled Linear->Linear producer-consumer fusion.
  - NORM:         Shared multi-consumer folded LayerNorm/RMSNorm (direct BF16 x_tiled fast path)
  - ROPE:         2D (head, pos)-sharded Split-Half Rotary Position Embeddings
  - FLASH_ATTN:   Head-aligned 2D-sharded Local-SRAM Multi-Head / GQA / MQA FlashAttention
  - GATED_ACT:    SwiGLU, GeGLU, elementwise Mul, or general residual Add
  - IM2COL:       NHWC row-sharded Conv2d lowering
  - CONCAT_C:     NHWC channel concatenation
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ir.at_graph import ATGraph, OpNode
from ir.at_schedule import (
    ATSchedule,
    FusedLayerPlan,
    NoCTransfer,
    SyncBarrier,
    TileShard,
    TriscDispatch,
)
from optimizer.l1_planner import (
    align_up,
    allocate_ssa_scratch,
    build_base_persistent_regions,
    plan_weights_and_handoff,
)
from targets.blackhole_p150.cost_model import (
    estimate_bmm_layer,
    estimate_flash_attn_layer,
    estimate_fpu_flash_attn_layer,
    estimate_linear_layer,
    estimate_norm_layer,
    estimate_rope_layer,
)
from targets.target_spec import TargetSpec


@dataclass
class _RawStep:
    op_kind: str  # LINEAR_FUSED | NORM | ROPE | FLASH_ATTN | GATED_ACT | IM2COL | CONCAT_C
    source_op_ids: List[str]
    input_tensor: str
    output_tensor: str
    src1_tensor: Optional[str] = None
    src2_tensor: Optional[str] = None
    residual_tensor: Optional[str] = None
    pre_norm: str = "NONE"
    norm_eps: float = 1e-5
    weight_param: str = ""
    weight_param2: Optional[str] = None
    bias_param: Optional[str] = None
    activation: str = "NONE"
    precision_hint: Optional[str] = None
    fidelity_hint: Optional[int] = None
    norm_to_xtiled: bool = False
    out_to_xtiled: bool = False
    extra_weight_params: List[str] = field(default_factory=list)
    extra_output_tensors: List[str] = field(default_factory=list)
    num_q_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    causal: bool = False
    attn_scale: float = 0.0
    rope_theta: float = 10000.0
    gated_mode: str = "NONE"
    im2col_attrs: Dict[str, int] = field(default_factory=dict)
    concat_c0: int = 0
    concat_c1: int = 0
    bmm_transpose_b: bool = False


def _lower_dag_to_steps(graph: ATGraph) -> List[_RawStep]:
    """Fuse opportunistic Linear chains while preserving arbitrary DAG branches (QKV, Gate/Up, Residuals)."""
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    prod_of: Dict[str, OpNode] = {}
    for n in graph.nodes:
        for o in n.outputs:
            prod_of[o] = n
        for inp in n.inputs:
            consumers[inp].append(n)

    # Pre-detect dual-DST fused SwiGLU/GeGLU patterns:
    #   SwiGLU(Linear(x, W_g, no_bias), Linear(x, W_u, no_bias)) -> ONE LINEAR_FUSED with TRISC1 HW SFPU!
    fused_gu_gate_ids: Dict[str, Tuple[OpNode, OpNode, OpNode]] = {}  # gate_lin_id -> (gate_lin, up_lin, glu_node)
    fused_gu_skip_ids = set()
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    for n in graph.nodes:
        if n.op_type in ("SwiGLU", "GeGLU"):
            g_t, u_t = n.inputs[0], n.inputs[1]
            pg, pu = prod_of.get(g_t), prod_of.get(u_t)
            if (
                pg is not None and pu is not None
                and pg.op_type == "Linear" and pu.op_type == "Linear"
                and pg.inputs[0] == pu.inputs[0]
                and "bias" not in pg.params and "bias" not in pu.params
                and len(consumers[g_t]) == 1 and len(consumers[u_t]) == 1
                and g_t not in graph.outputs and u_t not in graph.outputs
                and graph.tensors[g_t].shape == graph.tensors[u_t].shape
            ):
                fused_gu_gate_ids[pg.op_id] = (pg, pu, n)
                fused_gu_skip_ids.add(pu.op_id)
                fused_gu_skip_ids.add(n.op_id)

    graph_outputs = set(graph.outputs)
    consumed_ids = set()
    steps: List[_RawStep] = []

    for n in graph.nodes:
        if n.op_id in consumed_ids or n.op_id in fused_gu_skip_ids:
            continue

        # 1. LayerNorm / RMSNorm: fuse into Linear if single-consumer Linear; else emit shared NORM step.
        if n.op_type in ("LayerNorm", "RMSNorm"):
            if not n.attrs.get("affine_folded", False):
                raise ValueError(
                    f"Norm node {n.op_id} must be folded into downstream Linear before scheduling"
                )
            norm_out = n.outputs[0]
            norm_cons = consumers.get(norm_out, [])
            norm_kind = "LAYERNORM" if n.op_type == "LayerNorm" else "RMSNORM"
            eps = float(n.attrs.get("eps", 1e-5))
            if (
                len(norm_cons) == 1
                and norm_cons[0].op_type == "Linear"
                and norm_cons[0].op_id not in fused_gu_gate_ids
                and norm_out not in graph_outputs
            ):
                lin = norm_cons[0]
                consumed_ids.add(n.op_id)
                consumed_ids.add(lin.op_id)
                steps.append(_fuse_linear_tail(
                    lin, n.inputs[0], [n.op_id, lin.op_id], norm_kind, eps, consumers, graph_outputs, consumed_ids
                ))
            else:
                consumed_ids.add(n.op_id)
                only_linears = (
                    (norm_out not in graph_outputs)
                    and bool(norm_cons)
                    and all(c.op_type == "Linear" for c in norm_cons)
                )
                steps.append(
                    _RawStep(
                        op_kind="NORM",
                        source_op_ids=[n.op_id],
                        input_tensor=n.inputs[0],
                        output_tensor=norm_out,
                        pre_norm=norm_kind,
                        norm_eps=eps,
                        norm_to_xtiled=only_linears,
                    )
                )
            continue

        # 2a. Fused Dual-DST Gated Linear (W_gate + W_up -> SwiGLU/GeGLU in TRISC1 32-lane Hardware SFPU!).
        if n.op_id in fused_gu_gate_ids:
            pg, pu, glu = fused_gu_gate_ids[n.op_id]
            consumed_ids.update((pg.op_id, pu.op_id, glu.op_id))
            p_g, p_u = pg.precision_hint, pu.precision_hint
            if p_g and p_u:
                prec = p_g if fmt_rank.get(p_g, 1) >= fmt_rank.get(p_u, 1) else p_u
            else:
                prec = p_g or p_u
            f_g = int(pg.attrs["fidelity_hint"]) if "fidelity_hint" in pg.attrs else None
            f_u = int(pu.attrs["fidelity_hint"]) if "fidelity_hint" in pu.attrs else None
            fid = max(f_g, f_u) if (f_g is not None and f_u is not None) else (f_g or f_u)
            steps.append(
                _RawStep(
                    op_kind="LINEAR_FUSED",
                    source_op_ids=[pg.op_id, pu.op_id, glu.op_id],
                    input_tensor=pg.inputs[0],
                    output_tensor=glu.outputs[0],
                    weight_param=pg.params["weight"],
                    weight_param2=pu.params["weight"],
                    activation="SWIGLU_GU" if glu.op_type == "SwiGLU" else "GEGLU_GU",
                    precision_hint=prec,
                    fidelity_hint=fid,
                )
            )
            continue

        # 2b. Standalone Linear (+ optional Act + optional Residual Add).
        if n.op_type == "Linear":
            consumed_ids.add(n.op_id)
            steps.append(_fuse_linear_tail(
                n, n.inputs[0], [n.op_id], "NONE", 1e-5, consumers, graph_outputs, consumed_ids
            ))
            continue

        # 3. RoPE
        if n.op_type == "RoPE":
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="ROPE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    num_q_heads=int(n.attrs["num_heads"]),
                    head_dim=int(n.attrs["head_dim"]),
                    rope_theta=float(n.attrs.get("theta", 10000.0)),
                )
            )
            continue

        # 4. ScaledDotProductAttn (Head-aligned 2D Local-SRAM FlashAttention)
        if n.op_type == "ScaledDotProductAttn":
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="FLASH_ATTN",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    src2_tensor=n.inputs[2],
                    output_tensor=n.outputs[0],
                    num_q_heads=int(n.attrs["num_q_heads"]),
                    num_kv_heads=int(n.attrs["num_kv_heads"]),
                    head_dim=int(n.attrs["head_dim"]),
                    causal=bool(n.attrs.get("causal", False)),
                    attn_scale=float(n.attrs["scale"]),
                )
            )
            continue

        # 4b. General BatchedMatMul (3-TRISC Tensix FPU dynamic [B, H_a, M, K] @ [B, H_b, K, N])
        if n.op_type == "BatchedMatMul":
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="BMM",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    num_q_heads=int(n.attrs["num_heads_a"]),
                    num_kv_heads=int(n.attrs["num_heads_b"]),
                    head_dim=int(n.attrs["k"]),
                    attn_scale=float(n.attrs.get("scale", 1.0)),
                    bmm_transpose_b=bool(n.attrs.get("transpose_b", False)),
                )
            )
            continue

        # 5. Gated / Elementwise binary ops (SwiGLU, GeGLU, Mul, Add)
        if n.op_type in ("SwiGLU", "GeGLU", "Mul", "Add"):
            consumed_ids.add(n.op_id)
            mode = n.op_type.upper()
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    gated_mode=mode,
                )
            )
            continue

        # 6. Family-4 Data Movement: Im2Col (general Conv2d lowering)
        if n.op_type == "Im2Col":
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="IM2COL",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    im2col_attrs={k: int(v) for k, v in n.attrs.items()},
                )
            )
            continue

        # 7. Family-4 Data Movement: Concat along channel dim (2-way binary concat, chained for >2)
        if n.op_type == "Concat":
            consumed_ids.add(n.op_id)
            if len(n.inputs) != 2:
                raise NotImplementedError("Concat currently supports 2 inputs per op")
            c0 = graph.tensors[n.inputs[0]].shape[-1]
            c1 = graph.tensors[n.inputs[1]].shape[-1]
            steps.append(
                _RawStep(
                    op_kind="CONCAT_C",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    concat_c0=c0,
                    concat_c1=c1,
                )
            )
            continue

        raise NotImplementedError(f"AT-Turbo DAG scheduler: unsupported op {n.op_type!r} ({n.op_id})")

    return steps


def _fuse_horizontal_linears(steps: List[_RawStep], graph: ATGraph, spec: TargetSpec) -> List[_RawStep]:
    """General Horizontal Fanout Linear Fusion: merge up to 3 pure sibling Linear steps sharing x_tiled.

    Automatically fuses Q/K/V attention projections, multi-branch 1x1 convs, and multi-head policy outputs
    into ONE width-sharded 3-TRISC STRIP_MM step with up to 3 independent output L1 slices.
    """
    tile_d = spec.compute.tile_dim
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}

    def _eligible(st: _RawStep) -> bool:
        if st.op_kind != "LINEAR_FUSED":
            return False
        if (
            st.pre_norm != "NONE"
            or st.bias_param is not None
            or st.residual_tensor is not None
            or st.activation != "NONE"
            or st.weight_param2 is not None
            or bool(st.extra_output_tensors)
        ):
            return False
        _, n_log = _tensor_rows_cols(graph.tensors[st.output_tensor].shape)
        return (n_log > 0) and ((n_log % tile_d) == 0)

    merged: List[_RawStep] = []
    skip: set[int] = set()
    for i, st in enumerate(steps):
        if i in skip:
            continue
        if not _eligible(st):
            merged.append(st)
            continue

        group = [st]
        for j in range(i + 1, len(steps)):
            if len(group) >= 3:
                break
            if j in skip:
                continue
            cand = steps[j]
            if _eligible(cand) and cand.input_tensor == st.input_tensor:
                group.append(cand)
                skip.add(j)

        if len(group) == 1:
            merged.append(st)
            continue

        # Merge into one horizontal LINEAR_FUSED step using the safest precision/fidelity in the group.
        precs = [g.precision_hint for g in group if g.precision_hint is not None]
        prec = max(precs, key=lambda p: fmt_rank.get(p, 1)) if precs else None
        fids = [g.fidelity_hint for g in group if g.fidelity_hint is not None]
        fid = max(fids) if fids else None
        src_ids: List[str] = []
        for g in group:
            src_ids.extend(g.source_op_ids)
        merged.append(
            _RawStep(
                op_kind="LINEAR_FUSED",
                source_op_ids=src_ids,
                input_tensor=st.input_tensor,
                output_tensor=st.output_tensor,
                weight_param=st.weight_param,
                precision_hint=prec,
                fidelity_hint=fid,
                extra_weight_params=[g.weight_param for g in group[1:]],
                extra_output_tensors=[g.output_tensor for g in group[1:]],
            )
        )
    return merged


def _mark_xtiled_producer_consumer(steps: List[_RawStep], graph: ATGraph, spec: TargetSpec) -> None:
    """Enable direct-to-x_tiled BF16 handoff on NORM and LINEAR_FUSED steps when statically safe."""
    graph_outputs = set(graph.outputs)
    tile_d = spec.compute.tile_dim

    # Map tensor -> list of (step_idx, role) consumers in lowered step order.
    step_consumers: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for idx, st in enumerate(steps):
        step_consumers[st.input_tensor].append((idx, "input"))
        if st.src1_tensor is not None:
            step_consumers[st.src1_tensor].append((idx, "src1"))
        if st.src2_tensor is not None:
            step_consumers[st.src2_tensor].append((idx, "src2"))
        if st.residual_tensor is not None:
            step_consumers[st.residual_tensor].append((idx, "residual"))

    for i, st in enumerate(steps):
        if st.output_tensor in graph_outputs or st.extra_output_tensors:
            st.norm_to_xtiled = False
            st.out_to_xtiled = False
            continue

        cons = step_consumers.get(st.output_tensor, [])
        if not cons:
            st.norm_to_xtiled = False
            st.out_to_xtiled = False
            continue

        # Every consumer must be a LINEAR_FUSED reading `st.output_tensor` as `input` with pre_norm == NONE,
        # and no intervening step before the last consumer may overwrite x_tiled!
        all_lin_input = all(
            role == "input" and steps[cidx].op_kind == "LINEAR_FUSED" and steps[cidx].pre_norm == "NONE"
            for cidx, role in cons
        )
        max_cidx = max(cidx for cidx, _ in cons)
        xt_clobbered = any(
            steps[k].op_kind == "LINEAR_FUSED" and steps[k].input_tensor != st.output_tensor
            or (steps[k].op_kind == "NORM" and steps[k].norm_to_xtiled)
            for k in range(i + 1, max_cidx)
        )

        m_out_st, _ = _tensor_rows_cols(graph.tensors[st.output_tensor].shape)
        if st.op_kind == "NORM":
            st.norm_to_xtiled = all_lin_input and (not xt_clobbered) and (m_out_st <= 64)
        elif st.op_kind == "LINEAR_FUSED":
            m_out, n_log = _tensor_rows_cols(graph.tensors[st.output_tensor].shape)
            n_pad = spec.pad_n(n_log)
            k_pad_next = spec.pad_k(n_log)
            # Direct strip-to-x_tiled requires exact 16-col strip alignment, matching k_padded, and <=64 rows.
            st.out_to_xtiled = (
                all_lin_input
                and (not xt_clobbered)
                and (m_out <= 64)
                and (n_log > 0)
                and ((n_log % tile_d) == 0)
                and (n_pad == k_pad_next)
                and (len(cons) == 1)
                and (cons[0][0] == i + 1)
            )


def _fuse_linear_tail(
    lin: OpNode,
    inp_tensor: str,
    source_ids: List[str],
    pre_norm: str,
    norm_eps: float,
    consumers: Dict[str, List[OpNode]],
    graph_outputs: set,
    consumed_ids: set,
) -> _RawStep:
    out_tensor = lin.outputs[0]
    activation = "NONE"

    # Fuse single-consumer activation (GELU / SiLU / ReLU).
    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type in ("GELU", "SiLU", "ReLU"):
            act = cons[0]
            activation = act.op_type.upper()
            source_ids.append(act.op_id)
            consumed_ids.add(act.op_id)
            out_tensor = act.outputs[0]

    # Fuse single-consumer residual Add only if the other operand is ALREADY produced earlier in SSA order.
    residual_tensor: Optional[str] = None
    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type == "Add":
            add = cons[0]
            other = add.inputs[1] if add.inputs[0] == out_tensor else add.inputs[0]
            if other != out_tensor:
                residual_tensor = other
                source_ids.append(add.op_id)
                consumed_ids.add(add.op_id)
                out_tensor = add.outputs[0]

    return _RawStep(
        op_kind="LINEAR_FUSED",
        source_op_ids=source_ids,
        input_tensor=inp_tensor,
        output_tensor=out_tensor,
        residual_tensor=residual_tensor,
        pre_norm=pre_norm,
        norm_eps=norm_eps,
        weight_param=lin.params["weight"],
        bias_param=lin.params.get("bias"),
        activation=activation,
        precision_hint=lin.precision_hint,
        fidelity_hint=int(lin.attrs["fidelity_hint"]) if "fidelity_hint" in lin.attrs else None,
    )


def _tensor_rows_cols(shape: List[int]) -> Tuple[int, int]:
    m = 1
    for d in shape[:-1]:
        m *= d
    return m, shape[-1]


def _choose_active_tiles(spec: TargetSpec, max_parallelism: int, max_tiles_override: Optional[int]) -> int:
    cap = spec.grid.usable_tiles
    if max_tiles_override is not None:
        cap = min(cap, max(1, max_tiles_override))
    return max(1, min(cap, max_parallelism))


def schedule_graph(
    graph: ATGraph,
    spec: TargetSpec,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    protect_last_layer_bf16: bool = True,
) -> ATSchedule:
    """Compile a general multi-branch SSA ATGraph into a Persistent Megakernel ATSchedule."""
    graph.validate()
    wfmt_default = weight_format or spec.compute.default_weight_format
    fid_default = fidelity or spec.compute.default_fidelity

    steps = _lower_dag_to_steps(graph)
    if not steps:
        raise ValueError("Graph contains zero schedulable steps")
    steps = _fuse_horizontal_linears(steps, graph, spec)
    _mark_xtiled_producer_consumer(steps, graph, spec)

    # Identify last LINEAR_FUSED index for optional BF16 output head protection.
    last_linear_idx = max((i for i, st in enumerate(steps) if st.op_kind == "LINEAR_FUSED"), default=-1)

    # First pass: compute dimensions and parallelism across all steps.
    step_dims: List[Tuple[int, int, int, int, int, int, str, int, List[int]]] = []
    max_parallelism = 1
    max_k_padded = spec.compute.tile_dim * spec.compute.k_tile_multiple
    max_m_padded = spec.compute.min_m_group_rows

    for i, st in enumerate(steps):
        m_in, k_log = _tensor_rows_cols(graph.tensors[st.input_tensor].shape)
        m_out, n0_log = _tensor_rows_cols(graph.tensors[st.output_tensor].shape)
        extra_n_logs = [_tensor_rows_cols(graph.tensors[et].shape)[1] for et in st.extra_output_tensors]
        n_log = n0_log + sum(extra_n_logs)
        m_log = m_out
        m_pad = spec.pad_m(m_log)
        k_pad = spec.pad_k(k_log)
        n_pad = spec.pad_n(n_log)

        if st.op_kind == "LINEAR_FUSED":
            if st.precision_hint:
                l_fmt = st.precision_hint
            elif protect_last_layer_bf16 and i == last_linear_idx:
                l_fmt = "BF16"
            else:
                l_fmt = wfmt_default
            l_fid = st.fidelity_hint if st.fidelity_hint is not None else fid_default
            max_parallelism = max(max_parallelism, n_pad // spec.compute.tile_dim)
            max_k_padded = max(max_k_padded, k_pad)
            max_m_padded = max(max_m_padded, m_pad)
        else:
            l_fmt = "BF16"
            l_fid = 2 if st.op_kind in ("BMM", "FLASH_ATTN") else 1
            if st.op_kind in ("FLASH_ATTN", "ROPE", "BMM"):
                max_parallelism = max(max_parallelism, st.num_q_heads * m_log)

        step_dims.append((m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_n_logs))

    active_tiles = _choose_active_tiles(spec, max_parallelism, max_tiles)

    # Compute exact SSA tensor lifetimes [birth_step, last_use_step] across the DAG.
    birth: Dict[str, int] = {graph.inputs[0]: 0}
    last_use: Dict[str, int] = {graph.inputs[0]: 0}
    ordered_tensors: List[str] = [graph.inputs[0]]

    for i, st in enumerate(steps):
        for t in (st.input_tensor, st.src1_tensor, st.src2_tensor, st.residual_tensor):
            if t is not None:
                last_use[t] = max(last_use.get(t, 0), i)
        for out_t in [st.output_tensor, *st.extra_output_tensors]:
            birth[out_t] = i
            last_use[out_t] = i
            if out_t not in ordered_tensors:
                ordered_tensors.append(out_t)
    last_use[graph.outputs[0]] = len(steps) - 1

    tensor_lifetimes: List[Tuple[str, int, int, int]] = []
    for tname in ordered_tensors:
        td = graph.tensors[tname]
        tensor_lifetimes.append((tname, td.numel() * 4, birth[tname], last_use[tname]))

    # Compute per-step weight shards & handoff (bias / RoPE table) requirements.
    per_step_shards: List[List[Tuple[int, int, int]]] = []
    handoff_weight_reqs: List[Tuple[int, int, int, int, int]] = []
    max_strips_per_tile_global = 1

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        reuse_count = int(graph.metadata.get("reuse_steps", 1))
        if st.op_kind == "LINEAR_FUSED":
            n_strips = n_pad // spec.compute.tile_dim
            gu_mult = 2 if st.weight_param2 is not None else 1
            strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            shards_raw: List[Tuple[int, int, int]] = []
            base = n_strips // active_tiles
            rem = n_strips % active_tiles
            cursor_s = 0
            max_s = 0
            for t in range(active_tiles):
                cnt = base + (1 if t < rem else 0)
                shards_raw.append((t, cursor_s, cnt))
                cursor_s += cnt
                max_s = max(max_s, cnt)
            max_strips_per_tile_global = max(max_strips_per_tile_global, max_s)
            per_step_shards.append(shards_raw)
            bias_bytes = (n_pad * 4) if st.bias_param is not None else 0
            handoff_weight_reqs.append((i, max_s * strip_b, bias_bytes, 0, reuse_count))
        elif st.op_kind == "ROPE":
            per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
            aux_bytes = m_log * st.head_dim * 4
            handoff_weight_reqs.append((i, 0, 0, aux_bytes, reuse_count))
        else:
            per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
            handoff_weight_reqs.append((i, 0, 0, 0, reuse_count))

    # Decide FPU vs Local-SRAM FlashAttention purely from the silicon-calibrated cost model,
    # and compute exact FPU dynamic scratch requirements for FPU FlashAttention & BatchedMatMul.
    attn_fpu_flags: List[bool] = [False] * len(steps)
    fpu_dyn_bytes = 0
    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "FLASH_ATTN":
            c_sram = estimate_flash_attn_layer(spec, m_log, st.num_q_heads, st.head_dim, active_tiles)
            c_fpu = estimate_fpu_flash_attn_layer(
                spec, m_log, st.num_q_heads, st.num_kv_heads, st.head_dim, active_tiles, st.causal
            )
            use_fpu = c_fpu < c_sram
            attn_fpu_flags[i] = use_fpu
            if use_fpu:
                kt_d = max(4, ((st.head_dim + 63) // 64) * 4)
                d_strips = max(1, (st.head_dim + 15) // 16)
                tph = max(1, active_tiles // st.num_q_heads) if active_tiles >= st.num_q_heads else 1
                bq_max = min(64, (m_log + tph - 1) // tph)
                nt_max = align_up(bq_max, 8)
                need = (
                    align_up(st.num_kv_heads * 4 * kt_d * 512, 64)
                    + align_up(st.num_kv_heads * d_strips * 4 * 512, 64)
                    + align_up(kt_d * nt_max * 32, 64)
                    + align_up(4 * nt_max * 32, 64)
                    + align_up(2 * nt_max * 64, 64)
                    + align_up(bq_max * d_strips * 16 * 4, 64)
                    + align_up(2 * bq_max * 4, 64) + 64
                )
                fpu_dyn_bytes = max(fpu_dyn_bytes, need)
                max_m_padded = max(max_m_padded, nt_max)
                max_k_padded = max(max_k_padded, max(64, kt_d * 16))
        elif st.op_kind == "BMM":
            kt_k = max(4, ((st.head_dim + 63) // 64) * 4)
            tph = max(1, active_tiles // st.num_q_heads) if active_tiles >= st.num_q_heads else 1
            bm_max = min(64, (m_log + tph - 1) // tph)
            nt_max = align_up(bm_max, 8)
            need = (
                align_up(st.num_kv_heads * 4 * kt_k * 512, 64)
                + align_up(kt_k * nt_max * 32, 64)
            )
            fpu_dyn_bytes = max(fpu_dyn_bytes, need)
            max_m_padded = max(max_m_padded, nt_max)
            max_k_padded = max(max_k_padded, max(64, kt_k * 16))

    # Static L1 allocation via Lifetime Interval Coloring + Knapsack Weight Pinning inside unified 1,272 KiB arena.
    base_regions = build_base_persistent_regions(spec)
    scratch = allocate_ssa_scratch(
        spec=spec,
        tensor_lifetimes=tensor_lifetimes,
        max_k_padded=max_k_padded,
        max_m_padded=max_m_padded,
        max_strips_per_tile=max_strips_per_tile_global,
        num_steps=len(steps),
        fpu_dyn_bytes=fpu_dyn_bytes,
    )
    weight_allocs, weight_regions = plan_weights_and_handoff(
        spec, handoff_weight_reqs, arena_start=scratch.scratch_end_addr
    )

    layers: List[FusedLayerPlan] = []
    noc_transfers: List[NoCTransfer] = []
    trisc_dispatches: List[TriscDispatch] = []
    barriers: List[SyncBarrier] = []
    all_tiles_list = list(range(active_tiles))
    prev_barrier_id: Optional[str] = None
    seq_counter = 0

    total_compute_cyc = 0.0
    total_dram_cyc = 0.0
    total_noc_cyc = 0.0
    total_epilogue_cyc = 0.0
    total_cyc = 0.0

    # Track x_tiled cache mirror during cost estimation so Auto-Tuner accurately scores xt_hit!
    sim_last_xt_tensor: Optional[str] = None

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_ns = step_dims[i]
        wa = weight_allocs[i]

        in_addr = scratch.tensor_addrs[st.input_tensor]
        out_addr = scratch.tensor_addrs[st.output_tensor]
        extra_out_addrs = [scratch.tensor_addrs[et] for et in st.extra_output_tensors]
        src1_addr = scratch.tensor_addrs[st.src1_tensor] if st.src1_tensor else 0
        src2_addr = scratch.tensor_addrs[st.src2_tensor] if st.src2_tensor else 0
        res_addr = scratch.tensor_addrs[st.residual_tensor] if st.residual_tensor else 0

        tile_shards: List[TileShard] = []
        max_trips = 0

        if st.op_kind == "LINEAR_FUSED":
            gu_mult = 2 if st.weight_param2 is not None else 1
            strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            for tile_idx, s_start, s_cnt in per_step_shards[i]:
                p_bytes = align_up(s_cnt * strip_b, spec.memory.l1_align_bytes) if (wa.l1_pinned and s_cnt > 0) else 0
                d_bytes = (
                    align_up(max(s_cnt * strip_b, spec.memory.dram_min_req_bytes), spec.memory.dram_align_bytes)
                    if (not wa.l1_pinned and s_cnt > 0)
                    else 0
                )
                tile_shards.append(
                    TileShard(
                        tile_idx=tile_idx,
                        strip_start=s_start,
                        strip_count=s_cnt,
                        n_start=s_start * spec.compute.tile_dim,
                        n_count=s_cnt * spec.compute.tile_dim,
                        pin_l1_addr=wa.pin_l1_addr if (wa.l1_pinned and s_cnt > 0) else 0,
                        pin_l1_bytes=p_bytes,
                        dram_channel=wa.dram_channel,
                        dram_offset=wa.dram_offset + tile_idx * d_bytes,
                        dram_bytes=d_bytes,
                    )
                )
                max_trips = max(max_trips, s_cnt)

            if not wa.l1_pinned:
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"s{i}_dram_w_read",
                        step_idx=i,
                        direction="READ",
                        noc_id=spec.noc.read_noc,
                        src_space="DRAM",
                        dst_space="L1",
                        addr=scratch.x_tiled_addr,
                        size_bytes=max(wa.dram_bytes, spec.memory.dram_min_req_bytes),
                        guard_kind="GLOBAL_LANDED",
                        bounded_wait=True,
                        used_after=True,
                    )
                )

            trisc_dispatches.append(
                TriscDispatch(
                    step_idx=i,
                    kernel_kind="STRIP_MM",
                    trisc0_trips=max_trips,
                    trisc1_trips=max_trips,
                    trisc2_trips=max_trips,
                    cb_producers={
                        "cb_src_a_w": "TRISC0",
                        "cb_src_b_x": "TRISC0",
                        "cb_dst_acc": "TRISC1",
                        "cb_out_l1": "TRISC2",
                    },
                    bounded_wait=True,
                )
            )
            xt_hit = (st.pre_norm == "NONE") and (st.input_tensor == sim_last_xt_tensor)
            hw_sfpu_act = (st.bias_param is None) and (st.activation != "NONE")
            cost = estimate_linear_layer(
                spec=spec,
                m_rows=m_log,
                k_padded=k_pad,
                n_padded=n_pad,
                active_tiles=active_tiles,
                weight_format=l_fmt,
                fidelity=l_fid,
                l1_pinned=wa.l1_pinned,
                has_activation=(st.activation != "NONE"),
                has_residual=(st.residual_tensor is not None),
                has_pre_norm=(st.pre_norm != "NONE"),
                dual_dst_gu=(st.weight_param2 is not None),
                xt_cached=xt_hit,
                out_to_xtiled=st.out_to_xtiled,
                has_bias=(st.bias_param is not None),
                hw_sfpu_act=hw_sfpu_act,
            )
            if st.out_to_xtiled:
                sim_last_xt_tensor = st.output_tensor
            elif st.pre_norm == "NONE":
                sim_last_xt_tensor = st.input_tensor
            else:
                sim_last_xt_tensor = None
            step_cyc = cost.total_cycles
            total_compute_cyc += cost.compute_cycles
            total_dram_cyc += cost.dram_cycles
            total_noc_cyc += cost.noc_cycles
            total_epilogue_cyc += cost.epilogue_cycles
            template = "L1_PINNED_STRIP_GEMM" if wa.l1_pinned else "DRAM_STREAMED_STRIP_GEMM"
        else:
            for t in range(active_tiles):
                tile_shards.append(TileShard(t, 0, 0, 0, 0, 0, 0, 0, 0, 0))
            if st.op_kind == "FLASH_ATTN":
                if attn_fpu_flags[i]:
                    step_cyc = estimate_fpu_flash_attn_layer(
                        spec, m_log, st.num_q_heads, st.num_kv_heads, st.head_dim, active_tiles, st.causal
                    )
                    template = "L1_FLASH_ATTN_FPU_SFPU"
                    trisc_dispatches.append(
                        TriscDispatch(
                            step_idx=i,
                            kernel_kind="STRIP_MM",
                            trisc0_trips=4,
                            trisc1_trips=4,
                            trisc2_trips=4,
                            cb_producers={
                                "cb_src_a_w": "TRISC0",
                                "cb_src_b_x": "TRISC0",
                                "cb_dst_acc": "TRISC1",
                                "cb_out_l1": "TRISC2",
                            },
                            bounded_wait=True,
                        )
                    )
                else:
                    step_cyc = estimate_flash_attn_layer(spec, m_log, st.num_q_heads, st.head_dim, active_tiles)
                    template = "L1_FLASH_ATTN_HEAD_SHARDED"
            elif st.op_kind == "BMM":
                n_per_h = n_log // max(1, st.num_q_heads)
                step_cyc = estimate_bmm_layer(
                    spec, m_log, st.head_dim, n_per_h, st.num_q_heads, st.num_kv_heads, active_tiles
                )
                template = "L1_BMM_FPU_STRIP"
                trisc_dispatches.append(
                    TriscDispatch(
                        step_idx=i,
                        kernel_kind="STRIP_MM",
                        trisc0_trips=4,
                        trisc1_trips=4,
                        trisc2_trips=4,
                        cb_producers={
                            "cb_src_a_w": "TRISC0",
                            "cb_src_b_x": "TRISC0",
                            "cb_dst_acc": "TRISC1",
                            "cb_out_l1": "TRISC2",
                        },
                        bounded_wait=True,
                    )
                )
            elif st.op_kind == "ROPE":
                step_cyc = estimate_rope_layer(spec, m_log, st.num_q_heads, st.head_dim, active_tiles)
                template = "L1_ROPE_SPLIT_HALF"
            elif st.op_kind == "NORM":
                step_cyc = estimate_norm_layer(spec, m_log, k_log, k_pad, active_tiles, st.norm_to_xtiled)
                if st.norm_to_xtiled:
                    sim_last_xt_tensor = st.output_tensor
                template = f"L1_{st.pre_norm}"
            elif st.op_kind == "IM2COL":
                rows_per_tile = (m_log + active_tiles - 1) // active_tiles
                step_cyc = 2000.0 + rows_per_tile * n_log * 8.0
                template = "L1_IM2COL_NHWC"
            elif st.op_kind == "CONCAT_C":
                rows_per_tile = (m_log + active_tiles - 1) // active_tiles
                step_cyc = 1500.0 + rows_per_tile * n_log * 6.0
                template = "L1_CONCAT_CHANNEL"
            else:  # GATED_ACT
                elems_per_tile = (m_log * n_log + active_tiles - 1) // active_tiles
                step_cyc = 2000.0 + elems_per_tile * 35.0
                template = f"L1_{st.gated_mode}"
            total_epilogue_cyc += step_cyc

        total_cyc += step_cyc

        # Multi-tile gather & broadcast barriers for every step when active_tiles > 1.
        if active_tiles > 1:
            out_bytes_l1 = align_up(m_log * n_log * 4, spec.memory.l1_align_bytes)
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_gather_write",
                    step_idx=i,
                    direction="WRITE",
                    noc_id=spec.noc.write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=out_addr,
                    size_bytes=out_bytes_l1,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            seq_counter += 1
            b_gather = f"barrier_s{i}_gather"
            barriers.append(
                SyncBarrier(
                    barrier_id=b_gather,
                    step_idx=i,
                    seq_id=seq_counter,
                    participating_tiles=list(all_tiles_list),
                    depends_on_barriers=[prev_barrier_id] if prev_barrier_id else [],
                    bounded_wait=True,
                )
            )
            prev_barrier_id = b_gather

            if i + 1 < len(steps):
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"s{i}_bcast_mcast",
                        step_idx=i,
                        direction="MCAST",
                        noc_id=spec.noc.read_noc,
                        src_space="L1",
                        dst_space="L1",
                        addr=out_addr,
                        size_bytes=out_bytes_l1,
                        guard_kind="WR_ACK",
                        linked_mcast=False,
                        acked_mcast=True,
                        bounded_wait=True,
                        used_after=True,
                    )
                )
                seq_counter += 1
                b_bcast = f"barrier_s{i}_bcast"
                barriers.append(
                    SyncBarrier(
                        barrier_id=b_bcast,
                        step_idx=i,
                        seq_id=seq_counter,
                        participating_tiles=list(all_tiles_list),
                        depends_on_barriers=[prev_barrier_id],
                        bounded_wait=True,
                    )
                )
                prev_barrier_id = b_bcast

        layers.append(
            FusedLayerPlan(
                step_idx=i,
                name=f"step_{i:02d}_{st.op_kind.lower()}",
                source_op_ids=st.source_op_ids,
                kernel_template=template,
                input_tensor=st.input_tensor,
                output_tensor=st.output_tensor,
                residual_tensor=st.residual_tensor,
                m_logical=m_log,
                m_padded=m_pad,
                k_logical=k_log,
                k_padded=k_pad,
                n_logical=n_log,
                n_padded=n_pad,
                weight_param=st.weight_param,
                bias_param=st.bias_param,
                weight_format=l_fmt,
                fidelity=l_fid,
                pre_norm=st.pre_norm,
                norm_eps=st.norm_eps,
                activation=st.activation,
                l1_pinned=wa.l1_pinned,
                input_l1_addr=in_addr,
                output_l1_addr=out_addr,
                residual_l1_addr=res_addr,
                save_residual_l1_addr=0,
                bias_l1_addr=wa.bias_l1_addr,
                bias_l1_bytes=wa.bias_l1_bytes,
                shards=tile_shards,
                predicted_cycles=step_cyc,
                op_kind=st.op_kind,
                src1_l1_addr=src1_addr,
                src2_l1_addr=src2_addr,
                aux_l1_addr=wa.aux_l1_addr,
                aux_l1_bytes=wa.aux_l1_bytes,
                num_q_heads=st.num_q_heads,
                num_kv_heads=st.num_kv_heads,
                head_dim=st.head_dim,
                causal=st.causal,
                attn_scale=st.attn_scale,
                rope_theta=st.rope_theta,
                gated_mode=st.gated_mode,
                im2col_h_in=st.im2col_attrs.get("h_in", 0),
                im2col_w_in=st.im2col_attrs.get("w_in", 0),
                im2col_c_in=st.im2col_attrs.get("c_in", 0),
                im2col_h_out=st.im2col_attrs.get("h_out", 0),
                im2col_w_out=st.im2col_attrs.get("w_out", 0),
                im2col_kh=st.im2col_attrs.get("kh", 0),
                im2col_kw=st.im2col_attrs.get("kw", 0),
                im2col_sh=st.im2col_attrs.get("stride_h", 1),
                im2col_sw=st.im2col_attrs.get("stride_w", 1),
                im2col_ph=st.im2col_attrs.get("pad_h", 0),
                im2col_pw=st.im2col_attrs.get("pad_w", 0),
                concat_c0=st.concat_c0,
                concat_c1=st.concat_c1,
                weight_param2=st.weight_param2,
                norm_to_xtiled=st.norm_to_xtiled,
                out_to_xtiled=st.out_to_xtiled,
                extra_weight_params=list(st.extra_weight_params),
                extra_output_tensors=list(st.extra_output_tensors),
                extra_output_l1_addrs=extra_out_addrs,
                extra_output_n_logical=extra_ns,
                attn_fpu=attn_fpu_flags[i],
                bmm_transpose_b=st.bmm_transpose_b,
            )
        )

    linear_layers = [lyr for lyr in layers if lyr.op_kind == "LINEAR_FUSED"]
    pinned_layers = sum(1 for lyr in linear_layers if lyr.l1_pinned)
    max_scratch_end = max((r.end for r in scratch.regions), default=spec.l1_layout_defaults["scratch_base"])
    peak_scratch_used = max_scratch_end - spec.l1_layout_defaults["scratch_base"]
    persistent_used = sum(r.size for r in base_regions + weight_regions)

    summary = {
        "num_fused_layers": len(layers),
        "num_linear_layers": len(linear_layers),
        "active_tiles": active_tiles,
        "l1_pinned_layers": pinned_layers,
        "l1_pin_ratio": (pinned_layers / len(linear_layers)) if linear_layers else 1.0,
        "predicted_total_cycles": round(total_cyc, 1),
        "predicted_latency_us": round(spec.cycles_to_us(total_cyc), 2),
        "predicted_compute_cycles": round(total_compute_cyc, 1),
        "predicted_dram_cycles": round(total_dram_cyc, 1),
        "predicted_noc_cycles": round(total_noc_cyc, 1),
        "predicted_epilogue_cycles": round(total_epilogue_cyc, 1),
        "peak_scratch_bytes": peak_scratch_used,
        "l1_used_bytes_per_tile": persistent_used + peak_scratch_used,
        "l1_capacity_bytes_per_tile": spec.memory.l1_bytes_per_tile,
    }

    return ATSchedule(
        model_name=graph.model_name,
        target_id=spec.target_id,
        batch_size=graph.batch_size,
        active_tiles=active_tiles,
        input_tensor=graph.inputs[0],
        output_tensor=graph.outputs[0],
        input_logical_shape=list(graph.tensors[graph.inputs[0]].shape),
        output_logical_shape=list(graph.tensors[graph.outputs[0]].shape),
        l1_regions=base_regions + scratch.regions + weight_regions,
        layers=layers,
        noc_transfers=noc_transfers,
        trisc_dispatches=trisc_dispatches,
        overlay_loads=[],
        barriers=barriers,
        summary=summary,
    )
