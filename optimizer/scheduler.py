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

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from emitter.sfpu_codegen import (
    SfpuExpr,
    abs_,
    add,
    add_const,
    clamp,
    expr_to_dict,
    gelu_tanh,
    hard_swish,
    leaky_relu,
    mul,
    neg,
    relu,
    scale,
    sigmoid,
    silu,
    sub,
    var,
)
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import (
    ATSchedule,
    FusedLayerPlan,
    NoCTransfer,
    SyncBarrier,
    TileShard,
    TriscDispatch,
)
from ir.layout import CollectiveKind, LayoutKind
from optimizer.dram_mapper import compute_tile_dram_assignment
from optimizer.l1_planner import (
    align_up,
    allocate_ssa_scratch,
    build_base_persistent_regions,
    plan_weights_and_handoff,
)
from optimizer.placement_dp import (
    MULTI_GROUP_XT_MAX_BYTES,
    StepPlacement,
    is_native_bf16_out_eligible,
    is_row_local_allgather_eligible,
    solve_global_placements,
)
from targets.target_spec import TargetSpec


@dataclass
class _RawStep:
    op_kind: str  # LINEAR_FUSED | NORM | ROPE | FLASH_ATTN | GATED_ACT | IM2COL | CONCAT_C | BMM | POOL2D | RESIZE | GRID_SAMPLE | GATHER | ADARMS_NORM | DRAM_SPILL | DRAM_LOAD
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
    sfpu_dag: Optional[Dict[str, object]] = None
    sfpu_dual_dst: bool = False
    bias_in_k: bool = False
    extra_bias_params: List[Optional[str]] = field(default_factory=list)
    next_bias_in_k: bool = False
    aux_bytes: int = 0
    dram_channel: int = 0
    dram_offset: int = 0


def _flash_attn_opt_tph(active_tiles: int, hq: int, seq_q: int, d_pad: int) -> int:
    """Exact mirror of `at_flash_attn_opt_tph` in `runtime/auturbo_math.h`."""
    if hq <= 0 or active_tiles < hq:
        return 1
    max_tph = active_tiles // hq
    if max_tph <= 1 or seq_q < 8:
        return max_tph
    min_rows = (seq_q + max_tph - 1) // max_tph
    min_padded = align_up(min_rows, 8)
    max_rows_cap = min_padded
    if d_pad > 0 and min_rows * d_pad <= 512:
        max_rows_cap = min(max_rows_cap, 512 // d_pad)
    max_rows_cap = max(max_rows_cap, min_rows)
    best_tph = (seq_q + max_rows_cap - 1) // max_rows_cap
    return max(1, min(max_tph, best_tph))


def _infer_hwc(shape: List[int], attrs: Dict[str, object], h_key: str, w_key: str, c_key: str) -> Tuple[int, int, int]:
    c = int(attrs.get(c_key, shape[-1]))
    if h_key in attrs and w_key in attrs:
        return int(attrs[h_key]), int(attrs[w_key]), c
    if len(shape) == 4:
        return int(shape[1]), int(shape[2]), int(shape[3])
    m = 1
    for d in shape[:-1]:
        m *= d
    side = int(math.isqrt(m))
    if side * side == m:
        return side, side, c
    return 1, m, c


def _pair_attr(attrs: Dict[str, object], h_keys: Tuple[str, ...], w_keys: Tuple[str, ...],
               pair_key: str, default: int) -> Tuple[int, int]:
    vh = next((attrs[k] for k in h_keys if k in attrs), None)
    vw = next((attrs[k] for k in w_keys if k in attrs), None)
    if vh is not None or vw is not None:
        h_val = int(vh if vh is not None else vw)
        w_val = int(vw if vw is not None else vh)
        return h_val, w_val
    if pair_key in attrs:
        pv = attrs[pair_key]
        if isinstance(pv, (list, tuple)):
            return int(pv[0]), int(pv[1] if len(pv) > 1 else pv[0])
        return int(pv), int(pv)
    return default, default


_UNARY_SFPU_OPS = frozenset({
    "ReLU", "LeakyReLU", "GELU", "SiLU", "HardSwish", "Sigmoid",
    "Abs", "Neg", "Clamp", "Scale", "AddConst",
})


def _apply_unary_to_sfpu_expr(node: OpNode, x: SfpuExpr) -> SfpuExpr:
    op = node.op_type
    if op == "ReLU":
        return relu(x)
    if op == "LeakyReLU":
        return leaky_relu(x, float(node.attrs.get("negative_slope", 0.01)))
    if op == "GELU":
        return gelu_tanh(x)
    if op == "SiLU":
        return silu(x)
    if op == "HardSwish":
        return hard_swish(x)
    if op == "Sigmoid":
        return sigmoid(x)
    if op == "Abs":
        return abs_(x)
    if op == "Neg":
        return neg(x)
    if op == "Clamp":
        return clamp(x, float(node.attrs.get("min", -1e30)), float(node.attrs.get("max", 1e30)))
    if op == "Scale":
        return scale(x, float(node.attrs["alpha"]))
    if op == "AddConst":
        return add_const(x, float(node.attrs["beta"]))
    raise ValueError(f"Unsupported unary SFPU op {op!r}")


def _walk_back_to_linear(
    tname: str,
    prod_of: Dict[str, OpNode],
    consumers: Dict[str, List[OpNode]],
    graph_outputs: set,
) -> Tuple[Optional[OpNode], List[OpNode]]:
    """Walk backward from tensor `tname` through single-consumer unary SFPU ops to a bias-free Linear."""
    chain: List[OpNode] = []
    cur = tname
    while True:
        if cur in graph_outputs or len(consumers.get(cur, [])) != 1:
            return None, []
        p = prod_of.get(cur)
        if p is None:
            return None, []
        if p.op_type == "Linear":
            if "bias" in p.params:
                return None, []
            chain.reverse()
            return p, chain
        if p.op_type in _UNARY_SFPU_OPS:
            chain.append(p)
            cur = p.inputs[0]
            continue
        return None, []


def _lower_dag_to_steps(graph: ATGraph, tensor_map: Dict[str, TensorDesc]) -> List[_RawStep]:
    """Fuse opportunistic Linear chains while preserving arbitrary DAG branches (QKV, Gate/Up, Residuals)."""
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    prod_of: Dict[str, OpNode] = {}
    for n in graph.nodes:
        for o in n.outputs:
            prod_of[o] = n
        for inp in n.inputs:
            consumers[inp].append(n)

    # General dual-DST gated binary DAG fusion: fold F(unary_chain_a(Linear(x, W_a)),
    # unary_chain_b(Linear(x, W_b))) + post_chain + residual into one dual-DST SFPU step.
    graph_outputs = set(graph.outputs)
    node_order = {n.op_id: idx for idx, n in enumerate(graph.nodes)}
    fused_gu_gate_ids: Dict[str, Tuple[OpNode, OpNode, List[OpNode], str, Optional[Dict[str, object]], str, Optional[str]]] = {}
    fused_gu_skip_ids = set()
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    for n in graph.nodes:
        if n.op_type in ("SwiGLU", "GeGLU", "Mul", "Add", "Sub"):
            pg, chain_g = _walk_back_to_linear(n.inputs[0], prod_of, consumers, graph_outputs)
            pu, chain_u = _walk_back_to_linear(n.inputs[1], prod_of, consumers, graph_outputs)
            if (
                pg is not None and pu is not None
                and pg.op_id != pu.op_id
                and pg.op_id not in fused_gu_gate_ids and pg.op_id not in fused_gu_skip_ids
                and pu.op_id not in fused_gu_gate_ids and pu.op_id not in fused_gu_skip_ids
                and pg.inputs[0] == pu.inputs[0]
                and tensor_map[pg.outputs[0]].shape == tensor_map[pu.outputs[0]].shape
            ):
                # Ensure `anchor` is whichever of (pg, pu) appears earlier in topological order.
                if node_order[pu.op_id] < node_order[pg.op_id] and n.op_type in ("Mul", "Add"):
                    pg, pu = pu, pg
                    chain_g, chain_u = chain_u, chain_g
                eg: SfpuExpr = var("g")
                for u in chain_g:
                    eg = _apply_unary_to_sfpu_expr(u, eg)
                eu: SfpuExpr = var("u")
                for u in chain_u:
                    eu = _apply_unary_to_sfpu_expr(u, eu)
                if n.op_type == "SwiGLU":
                    comb = mul(silu(eg), eu)
                elif n.op_type == "GeGLU":
                    comb = mul(gelu_tanh(eg), eu)
                elif n.op_type == "Mul":
                    comb = mul(eg, eu)
                elif n.op_type == "Add":
                    comb = add(eg, eu)
                else:
                    comb = sub(eg, eu)

                out_t = n.outputs[0]
                post_nodes: List[OpNode] = []
                while out_t not in graph_outputs:
                    cons = consumers.get(out_t, [])
                    if len(cons) == 1 and cons[0].op_type in _UNARY_SFPU_OPS:
                        pn = cons[0]
                        comb = _apply_unary_to_sfpu_expr(pn, comb)
                        post_nodes.append(pn)
                        out_t = pn.outputs[0]
                    else:
                        break

                res_t: Optional[str] = None
                res_node: Optional[OpNode] = None
                if out_t not in graph_outputs:
                    cons = consumers.get(out_t, [])
                    if len(cons) == 1 and cons[0].op_type == "Add":
                        add_n = cons[0]
                        other = add_n.inputs[1] if add_n.inputs[0] == out_t else add_n.inputs[0]
                        other_p = prod_of.get(other)
                        if other != out_t and (other_p is None or node_order[other_p.op_id] < node_order[pg.op_id]):
                            res_t = other
                            res_node = add_n
                            out_t = add_n.outputs[0]

                all_extra = list(chain_g) + [pu] + list(chain_u) + [n] + post_nodes + ([res_node] if res_node else [])
                # Keep canonical SWIGLU_GU / GEGLU_GU when exact standard pattern (zero extra TRISC1 bytes).
                if n.op_type == "SwiGLU" and not chain_g and not chain_u and not post_nodes:
                    act_name, dag_dict = "SWIGLU_GU", None
                elif n.op_type == "GeGLU" and not chain_g and not chain_u and not post_nodes:
                    act_name, dag_dict = "GEGLU_GU", None
                else:
                    act_name, dag_dict = "CUSTOM_DUAL_DAG", expr_to_dict(comb)

                fused_gu_gate_ids[pg.op_id] = (pg, pu, all_extra, act_name, dag_dict, out_t, res_t)
                for ex in all_extra:
                    fused_gu_skip_ids.add(ex.op_id)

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
                    lin, n.inputs[0], [n.op_id, lin.op_id], norm_kind, eps,
                    consumers, graph_outputs, consumed_ids, prod_of, node_order,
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

        # Fused dual-DST gated linear executed in TRISC1 32-lane SFPU.
        if n.op_id in fused_gu_gate_ids:
            pg, pu, all_extra, act_name, dag_dict, out_t, res_t = fused_gu_gate_ids[n.op_id]
            consumed_ids.add(pg.op_id)
            for ex in all_extra:
                consumed_ids.add(ex.op_id)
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
                    source_op_ids=[pg.op_id] + [ex.op_id for ex in all_extra],
                    input_tensor=pg.inputs[0],
                    output_tensor=out_t,
                    residual_tensor=res_t,
                    weight_param=pg.params["weight"],
                    weight_param2=pu.params["weight"],
                    activation=act_name,
                    precision_hint=prec,
                    fidelity_hint=fid,
                    sfpu_dag=dag_dict,
                    sfpu_dual_dst=True,
                )
            )
            continue

        # 2b. Standalone Linear (+ optional Act + optional Residual Add).
        if n.op_type == "Linear":
            consumed_ids.add(n.op_id)
            steps.append(_fuse_linear_tail(
                n, n.inputs[0], [n.op_id], "NONE", 1e-5,
                consumers, graph_outputs, consumed_ids, prod_of, node_order,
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

        # 4. ScaledDotProductAttn / CrossAttn (Head-aligned 2D Local-SRAM or FPU FlashAttention)
        if n.op_type in ("ScaledDotProductAttn", "CrossAttn"):
            consumed_ids.add(n.op_id)
            hq = int(n.attrs["num_q_heads"])
            hkv = int(n.attrs.get("num_kv_heads", hq))
            _, q_cols = _tensor_rows_cols(tensor_map[n.inputs[0]].shape)
            dh = int(n.attrs.get("head_dim", q_cols // max(1, hq)))
            scale_val = float(n.attrs.get("scale", 1.0 / math.sqrt(max(1, dh))))
            steps.append(
                _RawStep(
                    op_kind="FLASH_ATTN",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    src2_tensor=n.inputs[2],
                    output_tensor=n.outputs[0],
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim=dh,
                    causal=bool(n.attrs.get("causal", False)),
                    attn_scale=scale_val,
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

        # 5. Gated / Elementwise binary or standalone activation ops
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

        if n.op_type in ("ReLU", "SiLU", "GELU"):
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode=n.op_type.upper(),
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
            c0 = tensor_map[n.inputs[0]].shape[-1]
            c1 = tensor_map[n.inputs[1]].shape[-1]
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

        # 8. M3 Extended Vision/Spatial/VLA Primitives
        if n.op_type in ("Pool2d", "MaxPool2d", "AvgPool2d"):
            consumed_ids.add(n.op_id)
            h_in, w_in, c_in = _infer_hwc(tensor_map[n.inputs[0]].shape, n.attrs, "h_in", "w_in", "c_in")
            h_out, w_out, _ = _infer_hwc(tensor_map[n.outputs[0]].shape, n.attrs, "h_out", "w_out", "c_in")
            kh, kw = _pair_attr(n.attrs, ("kh", "kernel_h"), ("kw", "kernel_w"), "kernel_size", 2)
            sh, sw = _pair_attr(n.attrs, ("stride_h", "sh"), ("stride_w", "sw"), "stride", kh)
            ph, pw = _pair_attr(n.attrs, ("pad_h", "ph"), ("pad_w", "pw"), "padding", 0)
            pmode = str(
                n.attrs.get("pool_mode", n.attrs.get("mode", "avg" if n.op_type == "AvgPool2d" else "max"))
            ).lower()
            if pmode == "max":
                gmode = "MAX"
            else:
                gmode = "AVG" if bool(n.attrs.get("count_include_pad", True)) else "AVG_NOPAD"
            steps.append(
                _RawStep(
                    op_kind="POOL2D",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode=gmode,
                    attn_scale=1.0 / float(max(1, kh * kw)),
                    im2col_attrs={
                        "h_in": h_in, "w_in": w_in, "c_in": c_in,
                        "h_out": h_out, "w_out": w_out,
                        "kh": kh, "kw": kw, "stride_h": sh, "stride_w": sw, "pad_h": ph, "pad_w": pw,
                    },
                )
            )
            continue

        if n.op_type in ("Resize", "Upsample"):
            consumed_ids.add(n.op_id)
            h_in, w_in, c_in = _infer_hwc(tensor_map[n.inputs[0]].shape, n.attrs, "h_in", "w_in", "c_in")
            h_out, w_out, _ = _infer_hwc(tensor_map[n.outputs[0]].shape, n.attrs, "h_out", "w_out", "c_in")
            rmode = str(n.attrs.get("mode", "nearest")).lower()
            ac = bool(n.attrs.get("align_corners", False))
            if rmode == "nearest":
                gmode = "NEAREST"
                sy, sx = 0.0, 0.0
            elif ac:
                gmode = "BILINEAR_AC"
                sy = float(h_in - 1) / float(h_out - 1) if h_out > 1 else 0.0
                sx = float(w_in - 1) / float(w_out - 1) if w_out > 1 else 0.0
            else:
                gmode = "BILINEAR"
                sy = float(h_in) / float(max(1, h_out))
                sx = float(w_in) / float(max(1, w_out))
            steps.append(
                _RawStep(
                    op_kind="RESIZE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode=gmode,
                    attn_scale=sy,
                    norm_eps=sx,
                    im2col_attrs={"h_in": h_in, "w_in": w_in, "c_in": c_in, "h_out": h_out, "w_out": w_out},
                )
            )
            continue

        if n.op_type == "GridSample":
            consumed_ids.add(n.op_id)
            h_in, w_in, c_in = _infer_hwc(tensor_map[n.inputs[0]].shape, n.attrs, "h_in", "w_in", "c_in")
            h_out, w_out, _ = _infer_hwc(tensor_map[n.outputs[0]].shape, n.attrs, "h_out", "w_out", "c_in")
            pad_mode = str(n.attrs.get("padding_mode", "zeros")).lower()
            ac = bool(n.attrs.get("align_corners", False))
            is_border = pad_mode == "border"
            gmode = ("BORDER_AC" if is_border else "ZEROS_AC") if ac else ("BORDER" if is_border else "ZEROS")
            steps.append(
                _RawStep(
                    op_kind="GRID_SAMPLE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    gated_mode=gmode,
                    im2col_attrs={"h_in": h_in, "w_in": w_in, "c_in": c_in, "h_out": h_out, "w_out": w_out},
                )
            )
            continue

        if n.op_type in ("Gather", "Embedding"):
            consumed_ids.add(n.op_id)
            if len(n.inputs) == 1 and "weight" in n.params:
                idx_t = n.inputs[0]
                _, c_dim = _tensor_rows_cols(tensor_map[n.outputs[0]].shape)
                vocab = int(n.attrs.get("vocab_size", n.attrs.get("num_embeddings", 0)))
                idx_dt = str(tensor_map[idx_t].dtype).upper()
                gmode = "IDX_U32" if idx_dt in ("INT32", "I32", "UINT32", "U32", "INT64", "I64") else "IDX_FP32"
                steps.append(
                    _RawStep(
                        op_kind="GATHER",
                        source_op_ids=[n.op_id],
                        input_tensor=idx_t,
                        output_tensor=n.outputs[0],
                        weight_param=n.params["weight"],
                        gated_mode=gmode,
                        im2col_attrs={"h_in": vocab, "c_in": c_dim},
                        aux_bytes=vocab * c_dim * 4,
                    )
                )
            else:
                tbl_t, idx_t = n.inputs[0], n.inputs[1]
                vocab, c_dim = _tensor_rows_cols(tensor_map[tbl_t].shape)
                idx_dt = str(tensor_map[idx_t].dtype).upper()
                gmode = "IDX_U32" if idx_dt in ("INT32", "I32", "UINT32", "U32", "INT64", "I64") else "IDX_FP32"
                steps.append(
                    _RawStep(
                        op_kind="GATHER",
                        source_op_ids=[n.op_id],
                        input_tensor=tbl_t,
                        src1_tensor=idx_t,
                        output_tensor=n.outputs[0],
                        gated_mode=gmode,
                        im2col_attrs={"h_in": vocab, "c_in": c_dim},
                    )
                )
            continue

        if n.op_type == "AdaRMSNorm":
            consumed_ids.add(n.op_id)
            x_t = n.inputs[0]
            sc_t = n.inputs[1] if len(n.inputs) >= 2 else None
            sh_t = n.inputs[2] if len(n.inputs) >= 3 else None
            m_x, k_x = _tensor_rows_cols(tensor_map[x_t].shape)
            per_row = False
            if sc_t is not None:
                m_sc, _ = _tensor_rows_cols(tensor_map[sc_t].shape)
                per_row = (m_sc > 1) and (m_sc == m_x)
            elif sh_t is not None:
                m_sh, _ = _tensor_rows_cols(tensor_map[sh_t].shape)
                per_row = (m_sh > 1) and (m_sh == m_x)
            w_param = n.params.get("weight", "")
            steps.append(
                _RawStep(
                    op_kind="ADARMS_NORM",
                    source_op_ids=[n.op_id],
                    input_tensor=x_t,
                    src1_tensor=sc_t,
                    src2_tensor=sh_t,
                    output_tensor=n.outputs[0],
                    weight_param=w_param,
                    norm_eps=float(n.attrs.get("eps", 1e-5)),
                    gated_mode="PER_ROW" if per_row else "BCAST",
                    aux_bytes=(k_x * 4) if w_param else 0,
                )
            )
            continue

        if n.op_type == "DepthwiseConv2d":
            consumed_ids.add(n.op_id)
            h_in, w_in, c_in = _infer_hwc(tensor_map[n.inputs[0]].shape, n.attrs, "h_in", "w_in", "c_in")
            h_out, w_out, _ = _infer_hwc(tensor_map[n.outputs[0]].shape, n.attrs, "h_out", "w_out", "c_in")
            kh, kw = _pair_attr(n.attrs, ("kh", "kernel_h"), ("kw", "kernel_w"), "kernel_size", 3)
            sh, sw = _pair_attr(n.attrs, ("stride_h", "sh"), ("stride_w", "sw"), "stride", 1)
            ph, pw = _pair_attr(n.attrs, ("pad_h", "ph"), ("pad_w", "pw"), "padding", kh // 2)
            col_t = f"{n.op_id}_dw_im2col"
            tensor_map[col_t] = TensorDesc(col_t, [1, h_out * w_out, kh * kw * c_in], "FP32")
            steps.append(
                _RawStep(
                    op_kind="IM2COL",
                    source_op_ids=[],
                    input_tensor=n.inputs[0],
                    output_tensor=col_t,
                    im2col_attrs={
                        "h_in": h_in, "w_in": w_in, "c_in": c_in,
                        "h_out": h_out, "w_out": w_out,
                        "kh": kh, "kw": kw, "stride_h": sh, "stride_w": sw, "pad_h": ph, "pad_w": pw,
                    },
                )
            )
            steps.append(
                _fuse_linear_tail(
                    n, col_t, [n.op_id], "NONE", 1e-5,
                    consumers, graph_outputs, consumed_ids, prod_of, node_order,
                )
            )
            continue

        if n.op_type in ("DramSpill", "DramLoad"):
            consumed_ids.add(n.op_id)
            ch = int(n.attrs.get("dram_channel", 0)) & 7
            off = int(n.attrs.get("dram_offset", 0))
            steps.append(
                _RawStep(
                    op_kind="DRAM_SPILL" if n.op_type == "DramSpill" else "DRAM_LOAD",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode=f"CH{ch}",
                    dram_channel=ch,
                    dram_offset=off,
                )
            )
            continue

        raise NotImplementedError(f"AT-Turbo DAG scheduler: unsupported op {n.op_type!r} ({n.op_id})")

    return steps


def _fuse_horizontal_linears(
    steps: List[_RawStep],
    tensor_map: Dict[str, TensorDesc],
    spec: TargetSpec,
) -> List[_RawStep]:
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
            or st.residual_tensor is not None
            or st.activation not in ("NONE", "GELU", "SILU", "RELU")
            or st.weight_param2 is not None
            or bool(st.extra_output_tensors)
        ):
            return False
        _, n_log = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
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
            if len(group) >= 4:
                break
            if j in skip:
                continue
            cand = steps[j]
            if (
                _eligible(cand)
                and cand.input_tensor == st.input_tensor
                and cand.activation == st.activation
                and (cand.bias_param is not None) == (st.bias_param is not None)
            ):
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
                bias_param=st.bias_param,
                activation=st.activation,
                precision_hint=prec,
                fidelity_hint=fid,
                extra_weight_params=[g.weight_param for g in group[1:]],
                extra_bias_params=[g.bias_param for g in group[1:]],
                extra_output_tensors=[g.output_tensor for g in group[1:]],
            )
        )
    return merged


def _fuse_horizontal_ropes(steps: List[_RawStep], tensor_map: Dict[str, TensorDesc]) -> List[_RawStep]:
    """General Horizontal Sibling RoPE Fusion: merge two independent RoPE steps sharing (seq, head_dim, theta)."""
    merged: List[_RawStep] = []
    skip: set[int] = set()
    for i, st in enumerate(steps):
        if i in skip:
            continue
        if st.op_kind != "ROPE" or st.extra_output_tensors:
            merged.append(st)
            continue
        partner_j: Optional[int] = None
        for j in range(i + 1, len(steps)):
            if j in skip:
                continue
            cand = steps[j]
            # Stop searching if an intervening step consumes st.output_tensor.
            if st.output_tensor in (cand.input_tensor, cand.src1_tensor, cand.src2_tensor, cand.residual_tensor):
                break
            if (
                cand.op_kind == "ROPE"
                and not cand.extra_output_tensors
                and cand.input_tensor != st.output_tensor
                and cand.head_dim == st.head_dim
                and float(cand.rope_theta) == float(st.rope_theta)
                and tensor_map[cand.input_tensor].shape[:-1] == tensor_map[st.input_tensor].shape[:-1]
            ):
                partner_j = j
                break
        if partner_j is None:
            merged.append(st)
            continue
        p = steps[partner_j]
        skip.add(partner_j)
        merged.append(
            _RawStep(
                op_kind="ROPE",
                source_op_ids=list(st.source_op_ids) + list(p.source_op_ids),
                input_tensor=st.input_tensor,
                src1_tensor=p.input_tensor,
                output_tensor=st.output_tensor,
                extra_output_tensors=[p.output_tensor],
                num_q_heads=st.num_q_heads,
                num_kv_heads=p.num_q_heads,
                head_dim=st.head_dim,
                rope_theta=st.rope_theta,
            )
        )
    return merged


def _fuse_single_consumer_norms(steps: List[_RawStep], graph: ATGraph) -> List[_RawStep]:
    """After Horizontal/Dual-DST fusion, fold any NORM step whose output now feeds a single LINEAR_FUSED."""
    graph_outputs = set(graph.outputs)
    step_consumers: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for idx, st in enumerate(steps):
        step_consumers[st.input_tensor].append((idx, "input"))
        if st.src1_tensor is not None:
            step_consumers[st.src1_tensor].append((idx, "src1"))
        if st.src2_tensor is not None:
            step_consumers[st.src2_tensor].append((idx, "src2"))
        if st.residual_tensor is not None:
            step_consumers[st.residual_tensor].append((idx, "residual"))

    remove_idx: set[int] = set()
    for i, st in enumerate(steps):
        if st.op_kind != "NORM" or st.output_tensor in graph_outputs:
            continue
        cons = step_consumers.get(st.output_tensor, [])
        if len(cons) == 1:
            cidx, role = cons[0]
            target = steps[cidx]
            if role == "input" and target.op_kind == "LINEAR_FUSED" and target.pre_norm == "NONE":
                target.input_tensor = st.input_tensor
                target.pre_norm = st.pre_norm
                target.norm_eps = st.norm_eps
                target.source_op_ids = list(st.source_op_ids) + list(target.source_op_ids)
                remove_idx.add(i)
    return [st for i, st in enumerate(steps) if i not in remove_idx]


def _mark_xtiled_producer_consumer(
    steps: List[_RawStep],
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
    spec: TargetSpec,
) -> None:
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
        # and no intervening step before the last consumer may overwrite x_tiled.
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

        m_out_st, _ = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
        if st.op_kind == "NORM":
            cons_biases = {steps[cidx].bias_in_k for cidx, _ in cons} if all_lin_input else set()
            st.norm_to_xtiled = all_lin_input and (not xt_clobbered) and (m_out_st <= 64) and (len(cons_biases) == 1)
            st.next_bias_in_k = next(iter(cons_biases)) if st.norm_to_xtiled else False
        elif st.op_kind == "IM2COL":
            # Fuse IM2COL directly into BF16 x_tiled when immediately feeding a single <=64-row LINEAR_FUSED.
            can_im2col_xt = (
                all_lin_input
                and (not xt_clobbered)
                and (m_out_st <= 64)
                and (len(cons) == 1)
                and (cons[0][0] == i + 1)
            )
            st.norm_to_xtiled = can_im2col_xt
            st.next_bias_in_k = steps[i + 1].bias_in_k if can_im2col_xt else False
        elif st.op_kind in ("LINEAR_FUSED", "FLASH_ATTN"):
            m_out, n_log = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
            n_pad = spec.pad_n(n_log)
            next_bias = steps[i + 1].bias_in_k if (len(cons) == 1 and cons[0][0] == i + 1) else False
            k_pad_next = spec.pad_k(n_log + (1 if next_bias else 0))
            # Direct output-to-x_tiled (single-chunk <=64 rows or multi-group BF16 <=128 KiB).
            st.out_to_xtiled = (
                all_lin_input
                and (not xt_clobbered)
                and (not next_bias)
                and (m_out * n_pad * 2 <= 131072)
                and (n_log > 0)
                and ((n_log % tile_d) == 0)
                and (n_pad == k_pad_next)
                and (len(cons) == 1)
                and (cons[0][0] == i + 1)
                and (st.op_kind == "LINEAR_FUSED" or (st.head_dim % tile_d) == 0)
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
    prod_of: Dict[str, OpNode],
    node_order: Dict[str, int],
) -> _RawStep:
    out_tensor = lin.outputs[0]
    activation = "NONE"
    sfpu_dag: Optional[Dict[str, object]] = None
    has_bias = "bias" in lin.params

    # Greedily fuse any single-consumer chain of unary/scalar SFPU ops.
    chain: List[OpNode] = []
    cur = out_tensor
    while cur not in graph_outputs:
        cons = consumers.get(cur, [])
        if len(cons) != 1:
            break
        nxt = cons[0]
        if has_bias:
            # With bias present, BRISC epilogue supports single GELU/SiLU/ReLU.
            if not chain and nxt.op_type in ("GELU", "SiLU", "ReLU"):
                chain.append(nxt)
                cur = nxt.outputs[0]
            break
        if nxt.op_type in _UNARY_SFPU_OPS:
            chain.append(nxt)
            cur = nxt.outputs[0]
        else:
            break

    if len(chain) == 1 and chain[0].op_type in ("GELU", "SiLU", "ReLU"):
        act = chain[0]
        activation = act.op_type.upper()
        source_ids.append(act.op_id)
        consumed_ids.add(act.op_id)
        out_tensor = act.outputs[0]
    elif len(chain) >= 1:
        expr: SfpuExpr = var("x")
        for u in chain:
            expr = _apply_unary_to_sfpu_expr(u, expr)
            source_ids.append(u.op_id)
            consumed_ids.add(u.op_id)
        activation = "CUSTOM_UNARY_DAG"
        sfpu_dag = expr_to_dict(expr)
        out_tensor = chain[-1].outputs[0]

    # Fuse single-consumer residual Add only if the other operand is already produced earlier in SSA order.
    residual_tensor: Optional[str] = None
    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type == "Add":
            add_n = cons[0]
            other = add_n.inputs[1] if add_n.inputs[0] == out_tensor else add_n.inputs[0]
            other_p = prod_of.get(other)
            if other != out_tensor and (other_p is None or node_order[other_p.op_id] < node_order[lin.op_id]):
                residual_tensor = other
                source_ids.append(add_n.op_id)
                consumed_ids.add(add_n.op_id)
                out_tensor = add_n.outputs[0]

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
        sfpu_dag=sfpu_dag,
        sfpu_dual_dst=False,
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
    max_pin_bytes_per_tile: Optional[int] = None,
    precision_map: Optional[Dict[str, Tuple[str, int]]] = None,
) -> ATSchedule:
    """Compile a general multi-branch SSA ATGraph into a Persistent Megakernel ATSchedule."""
    graph.validate()
    wfmt_default = weight_format or spec.compute.default_weight_format
    fid_default = fidelity or spec.compute.default_fidelity
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    tensor_map: Dict[str, TensorDesc] = dict(graph.tensors)

    steps = _lower_dag_to_steps(graph, tensor_map)
    if not steps:
        raise ValueError("Graph contains zero schedulable steps")
    steps = _fuse_horizontal_linears(steps, tensor_map, spec)
    steps = _fuse_horizontal_ropes(steps, tensor_map)
    steps = _fuse_single_consumer_norms(steps, graph)
    # Fold Linear biases homogeneously into column k_logical of W so all biased layers
    # execute bias + activation (SiLU/ReLU/GELU/custom DAG) in FPU + 32-lane hardware SFPU.
    for st in steps:
        if st.op_kind == "LINEAR_FUSED" and st.bias_param is not None and st.weight_param2 is None:
            st.bias_in_k = True
    _mark_xtiled_producer_consumer(steps, graph, tensor_map, spec)

    # Identify last LINEAR_FUSED index for optional BF16 output head protection.
    last_linear_idx = max((i for i, st in enumerate(steps) if st.op_kind == "LINEAR_FUSED"), default=-1)

    # First pass: compute dimensions and parallelism across all steps.
    step_dims: List[Tuple[int, int, int, int, int, int, str, int, List[int]]] = []
    max_parallelism = 1
    max_k_padded = spec.compute.tile_dim * spec.compute.k_tile_multiple
    max_m_padded = spec.compute.min_m_group_rows

    for i, st in enumerate(steps):
        m_in, k_log = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
        m_out, n0_log = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
        extra_n_logs = [_tensor_rows_cols(tensor_map[et].shape)[1] for et in st.extra_output_tensors]
        n_log = n0_log + sum(extra_n_logs)
        m_log = m_out
        if st.op_kind == "FLASH_ATTN" and st.src1_tensor is not None:
            seq_kv, _ = _tensor_rows_cols(tensor_map[st.src1_tensor].shape)
            k_log = seq_kv
        elif st.op_kind == "GATHER":
            k_log = min(65535, int(st.im2col_attrs.get("h_in", k_log)))
        m_pad = spec.pad_m(m_log)
        if st.op_kind == "LINEAR_FUSED" and st.bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        elif st.op_kind == "NORM" and st.norm_to_xtiled and st.next_bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        elif st.op_kind == "IM2COL" and st.norm_to_xtiled:
            k_pad = spec.pad_k(n_log + (1 if st.next_bias_in_k else 0))
        else:
            k_pad = spec.pad_k(max(1, k_log))
        n_pad = spec.pad_n(n_log)

        if st.op_kind == "LINEAR_FUSED":
            matched_prec = (
                [precision_map[oid] for oid in st.source_op_ids if oid in precision_map]
                if precision_map
                else []
            )
            if matched_prec:
                l_fmt = max((str(f).upper() for f, _ in matched_prec), key=lambda p: fmt_rank.get(p, 1))
                l_fid = max(int(fid) for _, fid in matched_prec)
                if l_fmt not in fmt_rank:
                    raise ValueError(f"Unsupported weight format {l_fmt!r} in precision_map for {st.source_op_ids}")
                if not (1 <= l_fid <= 4):
                    raise ValueError(f"Unsupported fidelity {l_fid} in precision_map for {st.source_op_ids}")
            else:
                if st.precision_hint:
                    l_fmt = st.precision_hint
                elif protect_last_layer_bf16 and i == last_linear_idx:
                    l_fmt = "BF16"
                else:
                    l_fmt = wfmt_default
                l_fid = st.fidelity_hint if st.fidelity_hint is not None else fid_default
            max_parallelism = max(max_parallelism, m_log * (n_pad // spec.compute.tile_dim))
            max_k_padded = max(max_k_padded, k_pad)
            max_m_padded = max(max_m_padded, m_pad)
        else:
            l_fmt = "BF16"
            l_fid = 2 if st.op_kind in ("BMM", "FLASH_ATTN") else 1
            if st.op_kind in ("FLASH_ATTN", "ROPE", "BMM"):
                max_parallelism = max(max_parallelism, st.num_q_heads * m_log)
            elif st.op_kind in ("POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM"):
                max_parallelism = max(max_parallelism, m_log)

        step_dims.append((m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_n_logs))

    active_tiles = _choose_active_tiles(spec, max_parallelism, max_tiles)
    dram_mapping = compute_tile_dram_assignment(
        active_tiles=active_tiles,
        grid_rows=spec.grid.usable_rows,
        grid_cols=spec.grid.usable_cols,
        dram_channels=spec.memory.dram_channels,
    )

    # Compute exact SSA tensor lifetimes [birth_step, last_use_step] across the DAG.
    birth: Dict[str, int] = {inp: 0 for inp in graph.inputs}
    last_use: Dict[str, int] = {inp: 0 for inp in graph.inputs}
    ordered_tensors: List[str] = list(graph.inputs)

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

    virtual_xt_outputs = {
        st.output_tensor
        for st in steps
        if (st.op_kind == "IM2COL" and st.norm_to_xtiled) or st.op_kind == "DRAM_SPILL"
    }
    dram_load_outputs = {st.output_tensor for st in steps if st.op_kind == "DRAM_LOAD"}
    tensor_lifetimes: List[Tuple[str, int, int, int]] = []
    for tname in ordered_tensors:
        td = tensor_map[tname]
        if tname in virtual_xt_outputs:
            nbytes = 64
        elif tname in dram_load_outputs:
            nbytes = align_up(max(td.numel() * 4, spec.memory.dram_min_req_bytes), spec.memory.dram_align_bytes)
        else:
            nbytes = td.numel() * 4
        tensor_lifetimes.append((tname, nbytes, birth[tname], last_use[tname]))

    # Compute exact per-step x_tiled bytes and FPU vs Local-SRAM FlashAttn choice before DP.
    exact_xt_bytes = 1024
    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "LINEAR_FUSED" or (st.op_kind == "NORM" and st.norm_to_xtiled):
            m_c = min(64, m_pad)
            g8_c = max(1, m_c // spec.compute.min_m_group_rows)
            kt_c = max(4, k_pad // spec.compute.tile_dim)
            exact_xt_bytes = max(exact_xt_bytes, kt_c * g8_c * 256)

    handoff_est = sum(
        align_up((step_dims[i][5] * 4) if (st.bias_param and not st.bias_in_k) else 0, 64)
        + align_up((step_dims[i][0] * st.head_dim * 4) if st.op_kind == "ROPE" else st.aux_bytes, 64)
        for i, st in enumerate(steps)
    )
    max_slot_bytes = 2048
    base_1d_weight_bytes = 0
    for i, st in enumerate(steps):
        if st.op_kind == "LINEAR_FUSED":
            _m, _mp, _k, k_pad, _n, n_pad, l_fmt, _fid, _ex = step_dims[i]
            gu_mult = 2 if st.weight_param2 is not None else 1
            slot_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            max_slot_bytes = max(max_slot_bytes, align_up(slot_b + 2048, 64))
            n_strips = n_pad // spec.compute.tile_dim
            base_1d_weight_bytes += align_up(((n_strips + active_tiles - 1) // active_tiles) * slot_b, 64)
    min_dram_ping_bytes = max(16384, max_slot_bytes)

    # Probe baseline scratch footprint before FPU dynamic scratch so FPU FlashAttention
    # checks exact L1 scratch arena availability purely from target hardware geometry.
    base_so_strips = max(
        4,
        max(
            (step_dims[i][5] // spec.compute.tile_dim for i, s in enumerate(steps) if s.op_kind == "LINEAR_FUSED"),
            default=1,
        ) // max(1, active_tiles) + 1,
    )
    base_probe_scratch = allocate_ssa_scratch(
        spec=spec,
        tensor_lifetimes=tensor_lifetimes,
        max_k_padded=max_k_padded,
        max_m_padded=max_m_padded,
        max_strips_per_tile=base_so_strips,
        num_steps=len(steps),
        fpu_dyn_bytes=0,
        exact_x_tiled_bytes=exact_xt_bytes,
    )
    avail_fpu_dyn = max(
        0,
        spec.l1_layout_defaults["trisc0_base"]
        - base_probe_scratch.scratch_end_addr
        - handoff_est
        - 2 * min_dram_ping_bytes
        - 32 * 1024,
    )

    attn_fpu_flags: List[bool] = [False] * len(steps)
    fpu_dyn_bytes = 0
    max_fpu_attn_so_bytes = 0
    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "FLASH_ATTN":
            seq_q = m_log
            seq_kv = k_log if k_log > 0 else m_log
            kt_d = max(4, ((st.head_dim + 63) // 64) * 4)
            d_strips = max(1, (st.head_dim + 15) // 16)
            d_pad = d_strips * 16
            k_blk_strips = min(4, (seq_kv + 15) // 16)
            tph = _flash_attn_opt_tph(active_tiles, st.num_q_heads, seq_q, d_pad)
            bq_max = min(64, (seq_q + tph - 1) // tph)
            nt_max = align_up(bq_max, 8)
            v_head_pad_bytes = align_up(d_strips * 4 * 512, 64) if k_blk_strips < 4 else 0
            need = (
                align_up(st.num_kv_heads * k_blk_strips * kt_d * 512, 64)
                + align_up(st.num_kv_heads * d_strips * k_blk_strips * 512, 64)
                + v_head_pad_bytes
                + align_up(kt_d * nt_max * 32, 64)
                + align_up(4 * nt_max * 32, 64)
                + align_up(2 * nt_max * 64, 64)
                + align_up(bq_max * d_pad * 4, 64)
                + 2 * align_up(bq_max * 4, 64)
            )
            so_need = d_strips * nt_max * 64
            so_extra = max(0, so_need - base_probe_scratch.strip_out_bytes)
            use_fpu = (
                (seq_q >= 16)
                and (seq_kv >= 16)
                and (st.head_dim >= 16)
                and ((st.head_dim % 16) == 0)
                and (st.num_q_heads >= 1)
                and (st.num_kv_heads >= 1)
                and ((st.num_q_heads % st.num_kv_heads) == 0)
                and (active_tiles >= st.num_q_heads)
                and (need + so_extra <= avail_fpu_dyn)
            )
            attn_fpu_flags[i] = use_fpu
            if use_fpu:
                fpu_dyn_bytes = max(fpu_dyn_bytes, need)
                max_fpu_attn_so_bytes = max(max_fpu_attn_so_bytes, so_need)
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

    m_chunk_so = min(64, max_m_padded)
    fpu_attn_so_strips = (
        (max_fpu_attn_so_bytes + m_chunk_so * 64 - 1) // (m_chunk_so * 64)
        if max_fpu_attn_so_bytes > 0
        else 1
    )

    # Probe scratch high-water mark so Placement DP knows exact L1 weight headroom.
    probe_scratch = allocate_ssa_scratch(
        spec=spec,
        tensor_lifetimes=tensor_lifetimes,
        max_k_padded=max_k_padded,
        max_m_padded=max_m_padded,
        max_strips_per_tile=max(base_so_strips, fpu_attn_so_strips),
        num_steps=len(steps),
        fpu_dyn_bytes=fpu_dyn_bytes,
        exact_x_tiled_bytes=exact_xt_bytes,
    )
    # Leave 64 KiB safety margin for strip_out growth + 64B per-layer alignment padding.
    l1_weight_budget = max(0, spec.l1_layout_defaults["trisc0_base"] - probe_scratch.scratch_end_addr - handoff_est - 64 * 1024)
    if max_pin_bytes_per_tile is not None:
        l1_weight_budget = min(l1_weight_budget, max_pin_bytes_per_tile)

    # Global DP placement optimization with exact post-scratch L1 budget refinement
    # so L1-fittable models avoid unintended DRAM spills from 2D weight replication.
    base_regions = build_base_persistent_regions(spec)

    cur_weight_budget = l1_weight_budget
    cur_xt_max_bytes = MULTI_GROUP_XT_MAX_BYTES
    for attempt in range(3):
        placements: List[StepPlacement] = solve_global_placements(
            steps=steps,
            step_dims=step_dims,
            attn_fpu_flags=attn_fpu_flags,
            graph_outputs=set(graph.outputs),
            spec=spec,
            active_tiles=active_tiles,
            l1_weight_budget_per_tile=cur_weight_budget,
            xt_max_bytes=cur_xt_max_bytes,
        )

        per_step_shards: List[List[Tuple[int, int, int]]] = []
        handoff_weight_reqs: List[Tuple[int, int, int, int, int]] = []
        max_strips_per_tile_global = max(1, fpu_attn_so_strips)
        rope_table_owner: Dict[Tuple[int, int, float], int] = {}
        rope_shared_from: Dict[int, int] = {}

        for i, st in enumerate(steps):
            m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
            sp = placements[i]
            reuse_count = int(graph.metadata.get("reuse_steps", 1))
            if st.op_kind == "LINEAR_FUSED":
                n_strips = n_pad // spec.compute.tile_dim
                gu_mult = 2 if st.weight_param2 is not None else 1
                strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
                m_g = max(1, sp.m_groups)
                n_g = sp.n_groups if m_g > 1 else active_tiles
                col_parts: List[Tuple[int, int]] = []
                base = n_strips // n_g
                rem = n_strips % n_g
                cursor_s = 0
                max_s = 0
                for ng in range(n_g):
                    cnt = base + (1 if ng < rem else 0)
                    col_parts.append((cursor_s, cnt))
                    cursor_s += cnt
                    max_s = max(max_s, cnt)
                shards_raw: List[Tuple[int, int, int]] = []
                for t in range(active_tiles):
                    mg = t // n_g
                    ng = t % n_g
                    if mg < m_g:
                        s0, sc = col_parts[ng]
                        shards_raw.append((t, s0, sc))
                    else:
                        shards_raw.append((t, 0, 0))
                max_strips_per_tile_global = max(max_strips_per_tile_global, max_s)
                per_step_shards.append(shards_raw)
                bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
                handoff_weight_reqs.append((i, max_s * strip_b, bias_bytes, 0, reuse_count))
            elif st.op_kind == "ROPE":
                per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
                rkey = (m_log, st.head_dim, float(st.rope_theta))
                if rkey in rope_table_owner:
                    rope_shared_from[i] = rope_table_owner[rkey]
                    handoff_weight_reqs.append((i, 0, 0, 0, reuse_count))
                else:
                    rope_table_owner[rkey] = i
                    aux_bytes = m_log * st.head_dim * 4
                    handoff_weight_reqs.append((i, 0, 0, aux_bytes, reuse_count))
            else:
                per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
                handoff_weight_reqs.append((i, 0, 0, st.aux_bytes, reuse_count))

        min_xt_bytes = 0
        min_cb_bytes = 0
        step_out_to_xtiled: List[bool] = [False] * len(steps)
        step_next_mg: List[int] = [1] * len(steps)
        for i, st in enumerate(steps):
            m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
            sp = placements[i]
            if st.op_kind == "LINEAR_FUSED":
                if sp.shared_pack and sp.m_groups > 1:
                    rows_g = (m_log + sp.m_groups - 1) // sp.m_groups
                    nt_g = align_up(rows_g, 8)
                    min_xt_bytes = max(min_xt_bytes, sp.m_groups * (k_pad // 16) * nt_g * 32)
                if st.out_to_xtiled and i + 1 < len(steps):
                    nxt_sp = placements[i + 1]
                    nxt_mg = nxt_sp.m_groups if (nxt_sp.shared_pack and nxt_sp.m_groups > 1) else 1
                    nxt_rows_g = (m_log + nxt_mg - 1) // nxt_mg
                    if (m_log <= 64 and nxt_sp.m_groups == 1 and sp.m_groups == 1) or (
                        (sp.shared_pack or m_log <= 64) and nxt_sp.shared_pack and nxt_rows_g <= 64
                    ):
                        nxt_nt_g = align_up(nxt_rows_g, 8)
                        xt_out_b = nxt_mg * (n_pad // 16) * nxt_nt_g * 32
                        if xt_out_b <= cur_xt_max_bytes:
                            step_out_to_xtiled[i] = True
                            step_next_mg[i] = nxt_mg
                            min_xt_bytes = max(min_xt_bytes, xt_out_b)
                            min_cb_bytes = max(min_cb_bytes, xt_out_b)
            elif st.op_kind == "FLASH_ATTN" and attn_fpu_flags[i] and st.out_to_xtiled and i + 1 < len(steps):
                nxt_sp = placements[i + 1]
                nxt_mg = nxt_sp.m_groups if (nxt_sp.shared_pack and nxt_sp.m_groups > 1) else 1
                nxt_rows_g = (m_log + nxt_mg - 1) // nxt_mg
                if (m_log <= 64 and nxt_sp.m_groups == 1) or (nxt_sp.shared_pack and nxt_rows_g <= 64):
                    nxt_nt_g = align_up(nxt_rows_g, 8)
                    xt_out_b = nxt_mg * (n_pad // 16) * nxt_nt_g * 32
                    if xt_out_b <= cur_xt_max_bytes:
                        step_out_to_xtiled[i] = True
                        step_next_mg[i] = nxt_mg
                        min_xt_bytes = max(min_xt_bytes, xt_out_b)
                        min_cb_bytes = max(min_cb_bytes, xt_out_b)

        # Reclaim dead FP32 L1 buffers for tensors handed off purely via BF16 x_tiled
        # (host proxy routes out_to_xtiled tensors through virt_xto_buf; device uses addr purely as xt_hit tag).
        graph_outputs_set_tmp = set(graph.outputs)
        all_non_in_refs: Set[str] = set()
        tensor_cons_steps: Dict[str, List[int]] = defaultdict(list)
        for idx_c, st_c in enumerate(steps):
            tensor_cons_steps[st_c.input_tensor].append(idx_c)
            if st_c.src1_tensor is not None:
                all_non_in_refs.add(st_c.src1_tensor)
                tensor_cons_steps[st_c.src1_tensor].append(idx_c)
            if st_c.src2_tensor is not None:
                all_non_in_refs.add(st_c.src2_tensor)
                tensor_cons_steps[st_c.src2_tensor].append(idx_c)
            if st_c.residual_tensor is not None:
                all_non_in_refs.add(st_c.residual_tensor)
                tensor_cons_steps[st_c.residual_tensor].append(idx_c)

        dead_fp32_xto: Set[str] = set()
        for i, st in enumerate(steps):
            if not step_out_to_xtiled[i] or i + 1 >= len(steps):
                continue
            ot = st.output_tensor
            if ot in graph_outputs_set_tmp or ot in all_non_in_refs or st.extra_output_tensors:
                continue
            if tensor_cons_steps.get(ot) == [i + 1] and steps[i + 1].op_kind == "LINEAR_FUSED":
                dead_fp32_xto.add(ot)

        try:
            eff_lifetimes = [
                (tn, 16, ls, le) if tn in dead_fp32_xto else (tn, sz, ls, le)
                for (tn, sz, ls, le) in tensor_lifetimes
            ]
            scratch = allocate_ssa_scratch(
                spec=spec,
                tensor_lifetimes=eff_lifetimes,
                max_k_padded=max_k_padded,
                max_m_padded=max_m_padded,
                max_strips_per_tile=max_strips_per_tile_global,
                num_steps=len(steps),
                fpu_dyn_bytes=fpu_dyn_bytes,
                min_x_tiled_bytes=min_xt_bytes,
                min_compact_bf16_bytes=min_cb_bytes,
                exact_x_tiled_bytes=exact_xt_bytes,
            )
            weight_allocs, weight_regions = plan_weights_and_handoff(
                spec,
                handoff_weight_reqs,
                arena_start=scratch.scratch_end_addr,
                active_tiles=active_tiles,
                max_pin_bytes_per_tile=max_pin_bytes_per_tile,
                min_dram_ping_bytes=min_dram_ping_bytes,
                dram_mapping=dram_mapping,
            )
            # run_linear_dram_pipelined only supports FP32 input/output when is_2d=True (m_groups > 1).
            needs_fp32_restore: Set[str] = set()
            for i, st in enumerate(steps):
                if not step_out_to_xtiled[i]:
                    continue
                prod_bad = (st.op_kind == "LINEAR_FUSED") and (not weight_allocs[i].l1_pinned) and (placements[i].m_groups > 1)
                cons_bad = (
                    i + 1 < len(steps)
                    and steps[i + 1].op_kind == "LINEAR_FUSED"
                    and (not weight_allocs[i + 1].l1_pinned)
                    and (placements[i + 1].m_groups > 1)
                )
                if prod_bad or cons_bad:
                    step_out_to_xtiled[i] = False
                    if st.output_tensor in dead_fp32_xto:
                        needs_fp32_restore.add(st.output_tensor)
            if needs_fp32_restore:
                dead_fp32_xto -= needs_fp32_restore
                eff_lifetimes = [
                    (tn, 16, ls, le) if tn in dead_fp32_xto else (tn, sz, ls, le)
                    for (tn, sz, ls, le) in tensor_lifetimes
                ]
                scratch = allocate_ssa_scratch(
                    spec=spec,
                    tensor_lifetimes=eff_lifetimes,
                    max_k_padded=max_k_padded,
                    max_m_padded=max_m_padded,
                    max_strips_per_tile=max_strips_per_tile_global,
                    num_steps=len(steps),
                    fpu_dyn_bytes=fpu_dyn_bytes,
                    min_x_tiled_bytes=min_xt_bytes,
                    min_compact_bf16_bytes=min_cb_bytes,
                    exact_x_tiled_bytes=exact_xt_bytes,
                )
                weight_allocs, weight_regions = plan_weights_and_handoff(
                    spec,
                    handoff_weight_reqs,
                    arena_start=scratch.scratch_end_addr,
                    active_tiles=active_tiles,
                    max_pin_bytes_per_tile=max_pin_bytes_per_tile,
                    min_dram_ping_bytes=min_dram_ping_bytes,
                    dram_mapping=dram_mapping,
                )
                for i, st in enumerate(steps):
                    if not step_out_to_xtiled[i]:
                        continue
                    prod_bad = (st.op_kind == "LINEAR_FUSED") and (not weight_allocs[i].l1_pinned) and (placements[i].m_groups > 1)
                    cons_bad = (
                        i + 1 < len(steps)
                        and steps[i + 1].op_kind == "LINEAR_FUSED"
                        and (not weight_allocs[i + 1].l1_pinned)
                        and (placements[i + 1].m_groups > 1)
                    )
                    if prod_bad or cons_bad:
                        step_out_to_xtiled[i] = False
        except MemoryError:
            if attempt == 2:
                raise
            cur_weight_budget = 0
            cur_xt_max_bytes = 131072
            continue

        spilled = any(not wa.l1_pinned for wa in weight_allocs)
        if (
            spilled
            and max_pin_bytes_per_tile is None
            and base_1d_weight_bytes <= l1_weight_budget
            and attempt < 2
        ):
            true_avail = max(0, spec.l1_layout_defaults["trisc0_base"] - scratch.scratch_end_addr - handoff_est - 16 * 1024)
            cur_weight_budget = min(true_avail, cur_weight_budget // 2) if attempt == 0 else base_1d_weight_bytes
            continue
        break
    ping_a_reg = next((r for r in weight_regions if r.name == "dram_ping_a"), None)

    # Finalize M2 distributed execution flags against settled out_to_xtiled and L1 pinning.
    step_consumers_map: Dict[str, List[int]] = defaultdict(list)
    for idx_c, st_c in enumerate(steps):
        step_consumers_map[st_c.input_tensor].append(idx_c)
        if st_c.src1_tensor is not None:
            step_consumers_map[st_c.src1_tensor].append(idx_c)
        if st_c.src2_tensor is not None:
            step_consumers_map[st_c.src2_tensor].append(idx_c)
        if st_c.residual_tensor is not None:
            step_consumers_map[st_c.residual_tensor].append(idx_c)
    graph_outputs_set = set(graph.outputs)
    l1_pinned_flags = [wa.l1_pinned for wa in weight_allocs]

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

    # Mirror runtime x_tiled cache during cost estimation for accurate xt_hit scoring.
    sim_last_xt_tensor: Optional[str] = None

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_ns = step_dims[i]
        wa = weight_allocs[i]
        sp = placements[i]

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
                d_bytes = wa.dram_bytes if (not wa.l1_pinned and s_cnt > 0) else 0
                d_ch = (
                    wa.dram_tile_channels[tile_idx]
                    if wa.dram_tile_channels is not None
                    else dram_mapping.tile_channels[tile_idx]
                )
                d_off = (
                    wa.dram_tile_offsets[tile_idx]
                    if (not wa.l1_pinned and s_cnt > 0 and wa.dram_tile_offsets is not None)
                    else (
                        wa.dram_offset + dram_mapping.tile_slots[tile_idx] * wa.dram_bytes
                        if (not wa.l1_pinned and s_cnt > 0)
                        else 0
                    )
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
                        dram_channel=d_ch,
                        dram_offset=d_off,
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
                        addr=ping_a_reg.addr if ping_a_reg is not None else scratch.x_tiled_addr,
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
            step_cyc = sp.predicted_cycles
            total_compute_cyc += step_cyc
            template = (
                f"L1_PINNED_{sp.placement}" if wa.l1_pinned else f"DRAM_STREAMED_{sp.placement}"
            )
        else:
            for t in range(active_tiles):
                if st.op_kind in ("DRAM_SPILL", "DRAM_LOAD") and t == 0:
                    eff_d = align_up(
                        max(m_log * n_log * 4, spec.memory.dram_min_req_bytes),
                        spec.memory.dram_align_bytes,
                    )
                    tile_shards.append(TileShard(t, 0, 0, 0, 0, 0, 0, st.dram_channel, st.dram_offset, eff_d))
                else:
                    tile_shards.append(TileShard(t, 0, 0, 0, 0, 0, 0, 0, 0, 0))
            if st.op_kind == "FLASH_ATTN":
                if attn_fpu_flags[i]:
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
                    template = "L1_FLASH_ATTN_HEAD_SHARDED"
            elif st.op_kind == "BMM":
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
                template = f"L1_ROPE_{sp.out_placement}"
            elif st.op_kind == "NORM":
                template = f"L1_{st.pre_norm}_{sp.out_placement}"
            elif st.op_kind == "IM2COL":
                template = "L1_IM2COL_NHWC"
            elif st.op_kind == "CONCAT_C":
                template = f"L1_CONCAT_{sp.out_placement}"
            elif st.op_kind in ("POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM"):
                template = f"L1_{st.op_kind}_{st.gated_mode}"
            elif st.op_kind == "DRAM_SPILL":
                template = "TIER3_DRAM_SPILL_NOC1"
                eff_d = align_up(max(m_log * n_log * 4, spec.memory.dram_min_req_bytes), spec.memory.dram_align_bytes)
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"s{i}_dram_act_spill",
                        step_idx=i,
                        direction="WRITE",
                        noc_id=spec.noc.write_noc,
                        src_space="L1",
                        dst_space="DRAM",
                        addr=in_addr,
                        size_bytes=eff_d,
                        guard_kind="WR_ACK",
                        bounded_wait=True,
                        used_after=True,
                    )
                )
            elif st.op_kind == "DRAM_LOAD":
                template = "TIER3_DRAM_LOAD_NOC0"
                eff_d = align_up(max(m_log * n_log * 4, spec.memory.dram_min_req_bytes), spec.memory.dram_align_bytes)
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"s{i}_dram_act_load",
                        step_idx=i,
                        direction="READ",
                        noc_id=spec.noc.read_noc,
                        src_space="DRAM",
                        dst_space="L1",
                        addr=out_addr,
                        size_bytes=eff_d,
                        guard_kind="GLOBAL_LANDED",
                        bounded_wait=True,
                        used_after=True,
                    )
                )
            else:
                template = f"L1_{st.gated_mode}_{sp.out_placement}"
            step_cyc = sp.predicted_cycles
            total_epilogue_cyc += step_cyc

        total_cyc += step_cyc

        row_local_ag_i = is_row_local_allgather_eligible(
            step_idx=i,
            steps=steps,
            step_dims=step_dims,
            placements=placements,
            consumers_of=step_consumers_map,
            graph_outputs=graph_outputs_set,
            spec=spec,
            active_tiles=active_tiles,
            out_to_xtiled=step_out_to_xtiled[i],
            next_m_groups=step_next_mg[i],
            l1_pinned_flags=l1_pinned_flags,
        )
        native_bf16_i = (
            is_native_bf16_out_eligible(
                st=st,
                m_logical=m_log,
                m_groups=sp.m_groups,
                next_m_groups=step_next_mg[i],
                out_to_xtiled=step_out_to_xtiled[i],
            )
            and (sp.m_groups == 1 or wa.l1_pinned)
        )
        if row_local_ag_i:
            dist_layout_i = LayoutKind.REPLICATED_ROW.value
            collective_kind_i = CollectiveKind.ROW_ALLGATHER.value
        elif sp.out_placement == "HEIGHT_SHARDED":
            dist_layout_i = LayoutKind.SHARD_H.value
            collective_kind_i = CollectiveKind.NONE.value
        else:
            dist_layout_i = LayoutKind.REPLICATED.value
            collective_kind_i = (
                CollectiveKind.TILE0_GATHER_MCAST.value if active_tiles > 1 else CollectiveKind.NONE.value
            )

        # Emit gather/broadcast barriers only for REPLICATED/REPLICATED_ROW outputs; HEIGHT_SHARDED stays tile-local.
        if active_tiles > 1 and sp.out_placement != "HEIGHT_SHARDED":
            if st.op_kind == "DRAM_SPILL":
                seq_counter += 1
                b_spill = f"barrier_s{i}_dram_spill"
                barriers.append(
                    SyncBarrier(
                        barrier_id=b_spill,
                        step_idx=i,
                        seq_id=seq_counter,
                        participating_tiles=list(all_tiles_list),
                        depends_on_barriers=[prev_barrier_id] if prev_barrier_id else [],
                        bounded_wait=True,
                    )
                )
                prev_barrier_id = b_spill
            elif row_local_ag_i:
                rows_g = (m_log + sp.m_groups - 1) // sp.m_groups
                nt_g = align_up(rows_g, spec.compute.min_m_group_rows)
                row_bytes = align_up((n_pad // spec.compute.tile_dim) * nt_g * 32, spec.memory.l1_align_bytes)
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"s{i}_row_gather_write",
                        step_idx=i,
                        direction="WRITE",
                        noc_id=spec.noc.write_noc,
                        src_space="L1",
                        dst_space="L1",
                        addr=scratch.compact_bf16_addr,
                        size_bytes=row_bytes,
                        guard_kind="WR_ACK",
                        bounded_wait=True,
                        used_after=True,
                    )
                )
                seq_counter += 1
                b_gather = f"barrier_s{i}_row_gather"
                barriers.append(
                    SyncBarrier(
                        barrier_id=b_gather,
                        step_idx=i,
                        seq_id=seq_counter,
                        participating_tiles=list(all_tiles_list),
                        depends_on_barriers=[prev_barrier_id] if prev_barrier_id else [],
                        bounded_wait=True,
                        tile_mask=list(all_tiles_list),
                    )
                )
                prev_barrier_id = b_gather

                if i + 1 < len(steps):
                    noc_transfers.append(
                        NoCTransfer(
                            transfer_id=f"s{i}_row_bcast_mcast",
                            step_idx=i,
                            direction="MCAST",
                            noc_id=spec.noc.write_noc,
                            src_space="L1",
                            dst_space="L1",
                            addr=scratch.x_tiled_addr,
                            size_bytes=row_bytes,
                            guard_kind="WR_ACK",
                            linked_mcast=False,
                            acked_mcast=True,
                            bounded_wait=True,
                            used_after=True,
                        )
                    )
                    seq_counter += 1
                    b_bcast = f"barrier_s{i}_row_bcast"
                    barriers.append(
                        SyncBarrier(
                            barrier_id=b_bcast,
                            step_idx=i,
                            seq_id=seq_counter,
                            participating_tiles=list(all_tiles_list),
                            depends_on_barriers=[prev_barrier_id],
                            bounded_wait=True,
                            tile_mask=list(all_tiles_list),
                        )
                    )
                    prev_barrier_id = b_bcast
            else:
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
                            noc_id=spec.noc.write_noc,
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
                aux_l1_addr=weight_allocs[rope_shared_from[i]].aux_l1_addr if i in rope_shared_from else wa.aux_l1_addr,
                aux_l1_bytes=weight_allocs[rope_shared_from[i]].aux_l1_bytes if i in rope_shared_from else wa.aux_l1_bytes,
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
                out_to_xtiled=step_out_to_xtiled[i],
                extra_weight_params=list(st.extra_weight_params),
                extra_output_tensors=list(st.extra_output_tensors),
                extra_output_l1_addrs=extra_out_addrs,
                extra_output_n_logical=extra_ns,
                attn_fpu=attn_fpu_flags[i],
                bmm_transpose_b=st.bmm_transpose_b,
                placement=sp.placement,
                m_groups=sp.m_groups,
                n_groups=sp.n_groups,
                in_placement=sp.in_placement,
                src1_placement=sp.src1_placement,
                res_placement=sp.res_placement,
                out_placement=sp.out_placement,
                sfpu_dag=st.sfpu_dag,
                sfpu_dual_dst=st.sfpu_dual_dst,
                shared_pack=sp.shared_pack,
                next_m_groups=step_next_mg[i],
                bias_in_k=st.bias_in_k,
                extra_bias_params=list(st.extra_bias_params),
                next_bias_in_k=st.next_bias_in_k,
                native_bf16_out=native_bf16_i,
                row_local_allgather=row_local_ag_i,
                dist_layout=dist_layout_i,
                collective_kind=collective_kind_i,
            )
        )

    linear_layers = [lyr for lyr in layers if lyr.op_kind == "LINEAR_FUSED"]
    pinned_layers = sum(1 for lyr in linear_layers if lyr.l1_pinned)
    native_bf16_pack_layers = sum(1 for lyr in layers if lyr.native_bf16_out)
    row_local_allgather_layers = sum(1 for lyr in layers if lyr.row_local_allgather)
    max_scratch_end = max((r.end for r in scratch.regions), default=spec.l1_layout_defaults["scratch_base"])
    peak_scratch_used = max_scratch_end - spec.l1_layout_defaults["scratch_base"]
    persistent_used = sum(r.size for r in base_regions + weight_regions)

    summary = {
        "num_fused_layers": len(layers),
        "num_linear_layers": len(linear_layers),
        "active_tiles": active_tiles,
        "l1_pinned_layers": pinned_layers,
        "l1_pin_ratio": (pinned_layers / len(linear_layers)) if linear_layers else 1.0,
        "native_bf16_pack_layers": native_bf16_pack_layers,
        "row_local_allgather_layers": row_local_allgather_layers,
        "predicted_total_cycles": round(total_cyc, 1),
        "predicted_latency_us": round(spec.cycles_to_us(total_cyc), 2),
        "predicted_compute_cycles": round(total_compute_cyc, 1),
        "predicted_dram_cycles": round(total_dram_cyc, 1),
        "predicted_noc_cycles": round(total_noc_cyc, 1),
        "predicted_epilogue_cycles": round(total_epilogue_cyc, 1),
        "peak_scratch_bytes": peak_scratch_used,
        "l1_used_bytes_per_tile": persistent_used + peak_scratch_used,
        "l1_capacity_bytes_per_tile": spec.memory.l1_bytes_per_tile,
        "dram_avg_resp_hops": dram_mapping.avg_resp_hops,
        "dram_baseline_avg_resp_hops": dram_mapping.baseline_avg_resp_hops,
        "dram_hop_reduction_pct": dram_mapping.hop_reduction_pct,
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
        dram_tile_channels=list(dram_mapping.tile_channels),
        dram_tile_slots=list(dram_mapping.tile_slots),
    )
