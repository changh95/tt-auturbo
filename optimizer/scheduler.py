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
from typing import Dict, List, Optional, Set, Tuple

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
    DramActSlot,
    align_up,
    allocate_ssa_scratch,
    allocate_tier3_dram_activations,
    build_base_persistent_regions,
    compute_tier3_stripe_geometry,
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
    op_kind: str  # LINEAR_FUSED | CONV2D_STREAM | FOCUS_S2D | NORM | ROPE | FLASH_ATTN | GATED_ACT | IM2COL | CONCAT_C | BMM | POOL2D | RESIZE | GRID_SAMPLE | GATHER | ADARMS_NORM | DRAM_SPILL | DRAM_LOAD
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
    conv_dh: int = 1
    conv_dw: int = 1
    post_res_act: bool = False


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


def _infer_tensor_spatial_hw(
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
) -> Tuple[Dict[str, Tuple[int, int]], Set[str]]:
    """Infer symbolic ``(H, W)`` dimensions for every tensor purely from graph metadata and op attrs.

    Returns ``(hw_map, spatial_tensors)`` where ``spatial_tensors`` tracks tensors with true 2D
    spatial provenance (falling back to ``(M, 1)`` for pure sequence tensors ``[1, M, C]``).
    """
    hw: Dict[str, Tuple[int, int]] = {}
    spatial: Set[str] = set()

    meta_hw = graph.metadata.get("tensor_spatial_hw")
    if isinstance(meta_hw, dict):
        for tname, pair in meta_hw.items():
            if tname in tensor_map and isinstance(pair, (list, tuple)) and len(pair) == 2:
                h_v, w_v = int(pair[0]), int(pair[1])
                m_v, _ = _tensor_rows_cols(tensor_map[tname].shape)
                if h_v > 0 and w_v > 0 and h_v * w_v == m_v:
                    hw[tname] = (h_v, w_v)
                    spatial.add(tname)

    in_nchw = graph.metadata.get("input_nchw_shape")
    if isinstance(in_nchw, (list, tuple)) and len(in_nchw) == 4 and graph.inputs:
        t0 = graph.inputs[0]
        if t0 in tensor_map:
            h_v, w_v = int(in_nchw[2]), int(in_nchw[3])
            m_v, _ = _tensor_rows_cols(tensor_map[t0].shape)
            if h_v > 0 and w_v > 0 and h_v * w_v == m_v:
                hw[t0] = (h_v, w_v)
                spatial.add(t0)

    out_nchw = graph.metadata.get("output_nchw_shape")
    if isinstance(out_nchw, (list, tuple)) and len(out_nchw) == 4 and graph.outputs:
        to0 = graph.outputs[0]
        if to0 in tensor_map:
            h_v, w_v = int(out_nchw[2]), int(out_nchw[3])
            m_v, _ = _tensor_rows_cols(tensor_map[to0].shape)
            if h_v > 0 and w_v > 0 and h_v * w_v == m_v:
                hw[to0] = (h_v, w_v)
                spatial.add(to0)

    for n in graph.nodes:
        if n.op_type in ("Im2Col", "Conv2d", "DepthwiseConv2d", "Pool2d", "MaxPool2d", "AvgPool2d", "Resize", "Upsample", "GridSample"):
            if "h_in" in n.attrs and "w_in" in n.attrs and n.inputs:
                t_in = n.inputs[0]
                if t_in in tensor_map:
                    hw[t_in] = (int(n.attrs["h_in"]), int(n.attrs["w_in"]))
                    spatial.add(t_in)
            if "h_out" in n.attrs and "w_out" in n.attrs and n.outputs:
                t_out = n.outputs[0]
                if t_out in tensor_map:
                    hw[t_out] = (int(n.attrs["h_out"]), int(n.attrs["w_out"]))
                    spatial.add(t_out)
        elif n.op_type == "Slice" and "nchw_dim" in n.attrs and "h_in" in n.attrs and "w_in" in n.attrs:
            h_in, w_in = int(n.attrs["h_in"]), int(n.attrs["w_in"])
            if n.inputs and n.inputs[0] in tensor_map:
                hw[n.inputs[0]] = (h_in, w_in)
                spatial.add(n.inputs[0])
            nd = int(n.attrs["nchw_dim"])
            st_i = int(n.attrs["start"])
            en_i = int(n.attrs["end"])
            sp_i = max(1, int(n.attrs.get("step", 1)))
            if nd == 2:
                h_o = len(range(st_i, en_i, sp_i))
                w_o = w_in
            elif nd == 3:
                h_o = h_in
                w_o = len(range(st_i, en_i, sp_i))
            else:
                h_o, w_o = h_in, w_in
            if n.outputs and n.outputs[0] in tensor_map and h_o > 0 and w_o > 0:
                hw[n.outputs[0]] = (h_o, w_o)
                spatial.add(n.outputs[0])

    # Fixed-point forward & backward propagation across shape-preserving ops.
    shape_preserving = frozenset({
        "Linear", "LayerNorm", "RMSNorm", "AdaRMSNorm",
        "GELU", "SiLU", "ReLU", "LeakyReLU", "HardSwish", "Sigmoid",
        "Abs", "Neg", "Clamp", "Scale", "AddConst", "Softmax",
        "Add", "Sub", "Mul", "SwiGLU", "GeGLU", "Concat",
    })
    changed = True
    while changed:
        changed = False
        for n in graph.nodes:
            if n.op_type not in shape_preserving:
                continue
            if n.op_type == "Concat":
                out_sh = tensor_map[n.outputs[0]].shape
                ax = int(n.attrs.get("axis", -1))
                if ax not in (-1, len(out_sh) - 1):
                    continue
            out_t = n.outputs[0]
            m_out, _ = _tensor_rows_cols(tensor_map[out_t].shape)
            if out_t not in hw:
                for inp in n.inputs:
                    if inp in hw and hw[inp][0] * hw[inp][1] == m_out:
                        hw[out_t] = hw[inp]
                        if inp in spatial:
                            spatial.add(out_t)
                        changed = True
                        break
            if out_t in hw:
                for inp in n.inputs:
                    if inp not in hw and inp in tensor_map:
                        m_in, _ = _tensor_rows_cols(tensor_map[inp].shape)
                        if hw[out_t][0] * hw[out_t][1] == m_in:
                            hw[inp] = hw[out_t]
                            if out_t in spatial:
                                spatial.add(inp)
                            changed = True

    for tname, td in tensor_map.items():
        if tname not in hw:
            if len(td.shape) == 4:
                hw[tname] = (int(td.shape[1]), int(td.shape[2]))
                spatial.add(tname)
            else:
                m_v, _ = _tensor_rows_cols(td.shape)
                hw[tname] = (m_v, 1)

    return hw, spatial


def _detect_focus_s2d_groups(
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
    prod_of: Dict[str, OpNode],
    consumers: Dict[str, List[OpNode]],
    graph_outputs: Set[str],
) -> Tuple[Dict[str, Tuple[str, str, int, int, int, List[str]]], Set[str]]:
    """Detect general 4-way 2x2 strided-2 Slice + channel-Concat patterns for FOCUS_S2D fusion.

    Matches exact 2x2 Space-to-Depth ordering ``(0::2,0::2), (1::2,0::2), (0::2,1::2), (1::2,1::2)``
    across balanced binary trees, left-deep chains, or flat 4-input channel Concats, and handles
    both dim-2-first and dim-3-first slice orders as well as shared intermediate slices.
    """
    expected_quads = [(0, 0), (1, 0), (0, 1), (1, 1)]

    def _is_chan_concat(nd: OpNode) -> bool:
        if nd.op_type != "Concat" or not nd.outputs:
            return False
        out_sh = tensor_map[nd.outputs[0]].shape
        ax = int(nd.attrs.get("axis", -1))
        return ax in (-1, len(out_sh) - 1)

    def _collect_concat_leaves(nd: OpNode, visited_c: List[OpNode]) -> Optional[List[str]]:
        visited_c.append(nd)
        leaves: List[str] = []
        for inp in nd.inputs:
            p = prod_of.get(inp)
            if (
                p is not None
                and _is_chan_concat(p)
                and inp not in graph_outputs
                and len(consumers.get(inp, [])) == 1
            ):
                sub = _collect_concat_leaves(p, visited_c)
                if sub is None:
                    return None
                leaves.extend(sub)
            else:
                leaves.append(inp)
            if len(leaves) > 4:
                return None
        return leaves

    def _trace_stride2_leaf(tname: str) -> Optional[Tuple[str, int, int, int, int, int, List[OpNode]]]:
        s2 = prod_of.get(tname)
        if s2 is None or s2.op_type != "Slice" or int(s2.attrs.get("step", 1)) != 2:
            return None
        d2 = s2.attrs.get("nchw_dim")
        if d2 not in (2, 3):
            return None
        s1 = prod_of.get(s2.inputs[0])
        if s1 is None or s1.op_type != "Slice" or int(s1.attrs.get("step", 1)) != 2:
            return None
        d1 = s1.attrs.get("nchw_dim")
        if d1 not in (2, 3) or d1 == d2:
            return None
        st1 = int(s1.attrs.get("start", -1))
        st2 = int(s2.attrs.get("start", -1))
        if st1 not in (0, 1) or st2 not in (0, 1):
            return None
        h_in = int(s1.attrs["h_in"])
        w_in = int(s1.attrs["w_in"])
        c_in = int(s1.attrs["c_in"])
        if h_in < 2 or w_in < 2 or (h_in % 2) != 0 or (w_in % 2) != 0:
            return None
        y_off = st1 if d1 == 2 else st2
        x_off = st2 if d2 == 3 else st1
        y_end = int(s1.attrs["end"]) if d1 == 2 else int(s2.attrs["end"])
        x_end = int(s2.attrs["end"]) if d2 == 3 else int(s1.attrs["end"])
        if len(range(y_off, y_end, 2)) != (h_in // 2) or len(range(x_off, x_end, 2)) != (w_in // 2):
            return None
        leaf_sh = tensor_map[tname].shape
        if leaf_sh != [1, (h_in // 2) * (w_in // 2), c_in]:
            return None
        return s1.inputs[0], y_off, x_off, h_in, w_in, c_in, [s1, s2]

    focus_by_root: Dict[str, Tuple[str, str, int, int, int, List[str]]] = {}
    focus_skip_ids: Set[str] = set()
    claimed_ids: Set[str] = set()

    for root in graph.nodes:
        if not _is_chan_concat(root) or root.op_id in claimed_ids:
            continue
        concat_nodes: List[OpNode] = []
        leaves = _collect_concat_leaves(root, concat_nodes)
        if leaves is None or len(leaves) != 4:
            continue

        traced = [_trace_stride2_leaf(lt) for lt in leaves]
        if any(t is None for t in traced):
            continue
        src_x = traced[0][0]
        h_in, w_in, c_in = traced[0][3], traced[0][4], traced[0][5]
        if any(t[0] != src_x or (t[3], t[4], t[5]) != (h_in, w_in, c_in) for t in traced):
            continue
        quads = [(t[1], t[2]) for t in traced]
        if quads != expected_quads:
            continue

        out_t = root.outputs[0]
        if tensor_map[out_t].shape != [1, (h_in // 2) * (w_in // 2), 4 * c_in]:
            continue

        group_nodes: Dict[str, OpNode] = {cn.op_id: cn for cn in concat_nodes}
        for t in traced:
            for sn in t[6]:
                group_nodes[sn.op_id] = sn
        group_ids = set(group_nodes.keys())
        if group_ids & claimed_ids:
            continue

        # Every intermediate tensor produced inside the group must stay strictly internal.
        internal_ok = True
        for oid, gnd in group_nodes.items():
            for o_name in gnd.outputs:
                if o_name == out_t:
                    continue
                if o_name in graph_outputs:
                    internal_ok = False
                    break
                if any(c.op_id not in group_ids for c in consumers.get(o_name, [])):
                    internal_ok = False
                    break
            if not internal_ok:
                break
        if not internal_ok:
            continue

        ordered_src_ids = [nd.op_id for nd in graph.nodes if nd.op_id in group_ids]
        focus_by_root[root.op_id] = (src_x, out_t, h_in, w_in, c_in, ordered_src_ids)
        claimed_ids.update(group_ids)
        for oid in group_ids:
            if oid != root.op_id:
                focus_skip_ids.add(oid)

    return focus_by_root, focus_skip_ids


def _fuse_conv_tail(
    anchor_node: OpNode,
    out_node: OpNode,
    inp_tensor: str,
    source_ids: List[str],
    im2col_attrs: Dict[str, int],
    conv_dh: int,
    conv_dw: int,
    consumers: Dict[str, List[OpNode]],
    graph_outputs: Set[str],
    consumed_ids: Set[str],
    prod_of: Dict[str, OpNode],
    node_order: Dict[str, int],
) -> _RawStep:
    """Fuse Conv2d/Im2Col+Linear with optional Activation (NONE|SILU|RELU|GELU) and Residual Add."""
    out_tensor = out_node.outputs[0]
    activation = "NONE"

    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type in ("GELU", "SiLU", "ReLU"):
            act = cons[0]
            activation = act.op_type.upper()
            source_ids.append(act.op_id)
            consumed_ids.add(act.op_id)
            out_tensor = act.outputs[0]

    residual_tensor: Optional[str] = None
    post_res_act = False
    earliest_order = min(node_order[anchor_node.op_id], node_order[out_node.op_id])
    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type == "Add" and cons[0].op_id not in consumed_ids:
            add_n = cons[0]
            other = add_n.inputs[1] if add_n.inputs[0] == out_tensor else add_n.inputs[0]
            other_p = prod_of.get(other)
            if other != out_tensor and (other_p is None or node_order[other_p.op_id] < earliest_order):
                residual_tensor = other
                source_ids.append(add_n.op_id)
                consumed_ids.add(add_n.op_id)
                out_tensor = add_n.outputs[0]
                if activation == "NONE" and out_tensor not in graph_outputs:
                    post_cons = consumers.get(out_tensor, [])
                    if (
                        len(post_cons) == 1
                        and post_cons[0].op_type in ("GELU", "SiLU", "ReLU")
                        and post_cons[0].op_id not in consumed_ids
                    ):
                        post_act = post_cons[0]
                        activation = post_act.op_type.upper()
                        post_res_act = True
                        source_ids.append(post_act.op_id)
                        consumed_ids.add(post_act.op_id)
                        out_tensor = post_act.outputs[0]

    return _RawStep(
        op_kind="CONV2D_STREAM",
        source_op_ids=source_ids,
        input_tensor=inp_tensor,
        output_tensor=out_tensor,
        residual_tensor=residual_tensor,
        weight_param=out_node.params["weight"],
        bias_param=out_node.params.get("bias"),
        activation=activation,
        precision_hint=out_node.precision_hint or anchor_node.precision_hint,
        fidelity_hint=(
            int(out_node.attrs["fidelity_hint"])
            if "fidelity_hint" in out_node.attrs
            else (int(anchor_node.attrs["fidelity_hint"]) if "fidelity_hint" in anchor_node.attrs else None)
        ),
        im2col_attrs=dict(im2col_attrs),
        conv_dh=int(conv_dh),
        conv_dw=int(conv_dw),
        post_res_act=post_res_act,
    )


def _lower_dag_to_steps(
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
    tier3_mode: bool = False,
) -> List[_RawStep]:
    """Fuse opportunistic Linear/Conv chains while preserving arbitrary DAG branches."""
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    prod_of: Dict[str, OpNode] = {}
    for n in graph.nodes:
        for o in n.outputs:
            prod_of[o] = n
        for inp in n.inputs:
            consumers[inp].append(n)

    # Detect 4-way 2x2 strided-2 Slice + Concat patterns -> FOCUS_S2D.
    graph_outputs = set(graph.outputs)
    focus_by_root, focus_skip_ids = _detect_focus_s2d_groups(
        graph, tensor_map, prod_of, consumers, graph_outputs
    )

    # General dual-DST gated binary DAG fusion: fold F(unary_chain_a(Linear(x, W_a)),
    # unary_chain_b(Linear(x, W_b))) + post_chain + residual into one dual-DST SFPU step.
    node_order = {n.op_id: idx for idx, n in enumerate(graph.nodes)}
    fused_gu_gate_ids: Dict[str, Tuple[OpNode, OpNode, List[OpNode], str, Optional[Dict[str, object]], str, Optional[str]]] = {}
    fused_gu_skip_ids = set()
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    for n in graph.nodes:
        if n.op_id in focus_skip_ids or n.op_id in focus_by_root:
            continue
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
        if n.op_id in consumed_ids or n.op_id in fused_gu_skip_ids or n.op_id in focus_skip_ids:
            continue

        # 0. Fused 4-way 2x2 Space-to-Depth (Slice(step=2) + Concat -> FOCUS_S2D).
        if n.op_id in focus_by_root:
            src_x, out_t, h_in, w_in, c_in, src_ids = focus_by_root[n.op_id]
            for oid in src_ids:
                consumed_ids.add(oid)
            steps.append(
                _RawStep(
                    op_kind="FOCUS_S2D",
                    source_op_ids=src_ids,
                    input_tensor=src_x,
                    output_tensor=out_t,
                    im2col_attrs={
                        "h_in": h_in,
                        "w_in": w_in,
                        "c_in": c_in,
                        "h_out": h_in // 2,
                        "w_out": w_in // 2,
                    },
                )
            )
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
                allow_custom_sfpu=(not tier3_mode),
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

        if n.op_type in ("ReLU", "SiLU", "GELU", "Sigmoid", "Softmax"):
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

        # 6. Family-4 Data Movement: Im2Col (fused into CONV2D_STREAM in Tier-3 mode; L1 IM2COL otherwise)
        if n.op_type == "Im2Col":
            col_t = n.outputs[0]
            col_cons = consumers.get(col_t, [])
            if (
                tier3_mode
                and col_t not in graph_outputs
                and len(col_cons) == 1
                and col_cons[0].op_type == "Linear"
                and col_cons[0].op_id not in fused_gu_gate_ids
                and col_cons[0].op_id not in consumed_ids
            ):
                lin = col_cons[0]
                consumed_ids.add(n.op_id)
                consumed_ids.add(lin.op_id)
                im_attrs = {k: int(v) for k, v in n.attrs.items()}
                dh = int(im_attrs.pop("dilation_h", 1))
                dw = int(im_attrs.pop("dilation_w", 1))
                steps.append(
                    _fuse_conv_tail(
                        n,
                        lin,
                        n.inputs[0],
                        [n.op_id, lin.op_id],
                        im_attrs,
                        dh,
                        dw,
                        consumers,
                        graph_outputs,
                        consumed_ids,
                        prod_of,
                        node_order,
                    )
                )
                continue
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

        # 6b. Direct Conv2d (e.g. dilated Conv2d with groups == 1) -> CONV2D_STREAM (zero Im2Col buffer)
        if n.op_type == "Conv2d":
            groups = int(n.attrs.get("groups", 1))
            if groups != 1:
                raise NotImplementedError(f"AT-Turbo DAG scheduler: grouped Conv2d groups={groups} ({n.op_id})")
            consumed_ids.add(n.op_id)
            h_in, w_in, c_in = _infer_hwc(tensor_map[n.inputs[0]].shape, n.attrs, "h_in", "w_in", "c_in")
            h_out, w_out, _ = _infer_hwc(tensor_map[n.outputs[0]].shape, n.attrs, "h_out", "w_out", "c_in")
            kh, kw = _pair_attr(n.attrs, ("kh", "kernel_h"), ("kw", "kernel_w"), "kernel_size", 3)
            sh, sw = _pair_attr(n.attrs, ("stride_h", "sh"), ("stride_w", "sw"), "stride", 1)
            ph, pw = _pair_attr(n.attrs, ("pad_h", "ph"), ("pad_w", "pw"), "padding", 0)
            dh, dw = _pair_attr(n.attrs, ("dilation_h", "dh"), ("dilation_w", "dw"), "dilation", 1)
            steps.append(
                _fuse_conv_tail(
                    n,
                    n,
                    n.inputs[0],
                    [n.op_id],
                    {
                        "h_in": h_in,
                        "w_in": w_in,
                        "c_in": c_in,
                        "h_out": h_out,
                        "w_out": w_out,
                        "kh": kh,
                        "kw": kw,
                        "stride_h": sh,
                        "stride_w": sw,
                        "pad_h": ph,
                        "pad_w": pw,
                    },
                    dh,
                    dw,
                    consumers,
                    graph_outputs,
                    consumed_ids,
                    prod_of,
                    node_order,
                )
            )
            continue

        # 7. Family-4 Data Movement: Concat along channel dim (2-way binary concat, chained for >2)
        if n.op_type == "Concat":
            consumed_ids.add(n.op_id)
            if len(n.inputs) != 2:
                raise NotImplementedError("Concat currently supports 2 inputs per op")
            out_sh = tensor_map[n.outputs[0]].shape
            ax = int(n.attrs.get("axis", -1))
            if ax not in (-1, len(out_sh) - 1):
                steps.append(
                    _RawStep(
                        op_kind="GATED_ACT",
                        source_op_ids=[n.op_id],
                        input_tensor=n.inputs[0],
                        src1_tensor=n.inputs[1],
                        output_tensor=n.outputs[0],
                        gated_mode="CONCAT_M",
                    )
                )
                continue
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
            dh, dw = _pair_attr(n.attrs, ("dilation_h", "dh"), ("dilation_w", "dw"), "dilation", 1)
            if tier3_mode:
                steps.append(
                    _fuse_conv_tail(
                        n,
                        n,
                        n.inputs[0],
                        [n.op_id],
                        {
                            "h_in": h_in,
                            "w_in": w_in,
                            "c_in": c_in,
                            "h_out": h_out,
                            "w_out": w_out,
                            "kh": kh,
                            "kw": kw,
                            "stride_h": sh,
                            "stride_w": sw,
                            "pad_h": ph,
                            "pad_w": pw,
                        },
                        dh,
                        dw,
                        consumers,
                        graph_outputs,
                        consumed_ids,
                        prod_of,
                        node_order,
                    )
                )
                continue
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
    allow_custom_sfpu: bool = True,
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
        if has_bias or not allow_custom_sfpu:
            # With bias present or CONV2D_STREAM mode, epilogue supports single GELU/SiLU/ReLU.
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


def _estimate_tier3_step_cycles(
    st: _RawStep,
    m_log: int,
    k_pad: int,
    n_pad: int,
    l_fmt: str,
    l_fid: int,
    active_tiles: int,
    l1_pinned: bool,
    in_slot: Optional[DramActSlot],
    out_slot: Optional[DramActSlot],
    src1_slot: Optional[DramActSlot],
    res_slot: Optional[DramActSlot],
    spec: TargetSpec,
) -> float:
    """Physics-grounded cycle estimator for Tier-3 DRAM-streaming and spatial ops."""
    nt = max(1, active_tiles)
    dram_b_per_cyc = max(1.0, spec.memory.dram_sustained_gbps / max(0.1, spec.clock_ghz))

    if st.op_kind == "CONV2D_STREAM":
        h_out = max(1, int(st.im2col_attrs.get("h_out", m_log)))
        w_out = max(1, int(st.im2col_attrs.get("w_out", 1)))
        kh = max(1, int(st.im2col_attrs.get("kh", 1)))
        rows_per_t = (h_out + nt - 1) // nt
        active_used = min(nt, h_out)
        macs_per_t = rows_per_t * w_out * k_pad * n_pad
        eff_macs_cyc = max(1.0, float(spec.compute.fpu_macs_per_cycle_lofi) / float(max(1, l_fid)))
        fpu_cyc = macs_per_t / eff_macs_cyc

        act_io = 0
        if in_slot is not None:
            act_io += h_out * kh * in_slot.row_stride
        if out_slot is not None:
            act_io += out_slot.num_stripes * out_slot.row_stride
        if res_slot is not None:
            act_io += res_slot.num_stripes * res_slot.row_stride
        w_io = 0
        if not l1_pinned:
            n_strips = n_pad // spec.compute.tile_dim
            w_bytes = n_strips * spec.strip_bytes(l_fmt, k_pad)
            chunks_per_t = max(1, (rows_per_t * w_out + 63) // 64)
            w_io = active_used * chunks_per_t * w_bytes
        dram_cyc = float(act_io + w_io) / dram_b_per_cyc
        return max(fpu_cyc, dram_cyc) + 1200.0

    act_io = 0
    if in_slot is not None:
        act_io += in_slot.num_stripes * in_slot.row_stride
    if src1_slot is not None:
        act_io += src1_slot.num_stripes * src1_slot.row_stride
    if out_slot is not None:
        act_io += out_slot.num_stripes * out_slot.row_stride
    dram_cyc = float(act_io) / dram_b_per_cyc
    elems_per_t = (m_log * max(1, n_pad) + nt - 1) // nt
    work_cyc = float(elems_per_t) * (4.0 if st.op_kind in ("FOCUS_S2D", "CONCAT_C", "RESIZE") else 8.0)
    return max(dram_cyc, work_cyc) + 1000.0


_UNARY_GATED_MODES = frozenset({"RELU", "SILU", "GELU", "SIGMOID", "SOFTMAX"})


def _fuse_tier3_conv_post_ops(
    steps: List[_RawStep],
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
) -> List[_RawStep]:
    """Fuse deferred single-consumer Add and post-residual ReLU/SiLU/GELU into CONV2D_STREAM.

    Preserves strict SSA dominance:
      - Sinking a sole-consumer CONV2D_STREAM to its downstream Add is valid because nothing
        between the conv and Add reads the conv output and all SSA inputs remain immutable.
      - Hoisting a sole-consumer unary ReLU/SiLU/GELU onto its producer CONV2D_STREAM is valid
        because the activation has no other inputs and sets ``post_res_act = True`` whenever
        the producer already has a fused residual.
    """
    graph_outputs = set(graph.outputs)
    out = list(steps)

    def _build_index(cur_steps: List[_RawStep]) -> Tuple[Dict[str, int], Dict[str, int]]:
        prod_idx: Dict[str, int] = {}
        cons_cnt: Dict[str, int] = defaultdict(int)
        for idx, st in enumerate(cur_steps):
            for ot in (st.output_tensor, *st.extra_output_tensors):
                prod_idx[ot] = idx
            cons_cnt[st.input_tensor] += 1
            if st.src1_tensor is not None:
                # Unary GATED_ACT mirrors input_tensor into src1_tensor; count as a single operand.
                if not (st.op_kind == "GATED_ACT" and st.gated_mode in _UNARY_GATED_MODES):
                    cons_cnt[st.src1_tensor] += 1
            if st.src2_tensor is not None:
                cons_cnt[st.src2_tensor] += 1
            if st.residual_tensor is not None:
                cons_cnt[st.residual_tensor] += 1
        return prod_idx, cons_cnt

    changed = True
    while changed:
        changed = False
        prod_idx, cons_cnt = _build_index(out)

        # 1. SSA producer-sink fusion: fold sole-consumer CONV2D_STREAM into downstream Add.
        for j, add_st in enumerate(out):
            if add_st.op_kind != "GATED_ACT" or add_st.gated_mode != "ADD":
                continue
            if add_st.src1_tensor is None or add_st.input_tensor == add_st.src1_tensor:
                continue
            best_i = -1
            best_other: Optional[str] = None
            for cand_t, other_t in (
                (add_st.input_tensor, add_st.src1_tensor),
                (add_st.src1_tensor, add_st.input_tensor),
            ):
                if cand_t in graph_outputs or cons_cnt.get(cand_t, 0) != 1:
                    continue
                i = prod_idx.get(cand_t, -1)
                if i < 0 or i >= j:
                    continue
                conv_st = out[i]
                if (
                    conv_st.op_kind == "CONV2D_STREAM"
                    and conv_st.residual_tensor is None
                    and not conv_st.extra_output_tensors
                    and conv_st.output_tensor == cand_t
                    and tensor_map[cand_t].shape == tensor_map[other_t].shape
                    and tensor_map[cand_t].shape == tensor_map[add_st.output_tensor].shape
                ):
                    if i > best_i:
                        best_i = i
                        best_other = other_t
            if best_i >= 0 and best_other is not None:
                conv_st = out[best_i]
                conv_st.residual_tensor = best_other
                conv_st.output_tensor = add_st.output_tensor
                conv_st.source_op_ids = list(conv_st.source_op_ids) + list(add_st.source_op_ids)
                out[j] = conv_st
                del out[best_i]
                changed = True
                break
        if changed:
            continue

        # 2. Absorb sole-consumer ReLU/SiLU/GELU onto CONV2D_STREAM (setting post_res_act when residual present).
        for j, act_st in enumerate(out):
            if act_st.op_kind != "GATED_ACT" or act_st.gated_mode not in ("RELU", "SILU", "GELU"):
                continue
            t_in = act_st.input_tensor
            if t_in in graph_outputs or cons_cnt.get(t_in, 0) != 1:
                continue
            i = prod_idx.get(t_in, -1)
            if i < 0 or i >= j:
                continue
            conv_st = out[i]
            if (
                conv_st.op_kind == "CONV2D_STREAM"
                and conv_st.activation == "NONE"
                and not conv_st.extra_output_tensors
                and conv_st.output_tensor == t_in
            ):
                conv_st.activation = act_st.gated_mode
                conv_st.post_res_act = conv_st.residual_tensor is not None
                conv_st.output_tensor = act_st.output_tensor
                conv_st.source_op_ids = list(conv_st.source_op_ids) + list(act_st.source_op_ids)
                del out[j]
                changed = True
                break

    return out


def _schedule_graph_tier3(
    graph: ATGraph,
    spec: TargetSpec,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    protect_last_layer_bf16: bool = True,
    max_pin_bytes_per_tile: Optional[int] = None,
    precision_map: Optional[Dict[str, Tuple[str, int]]] = None,
    force_tier3: bool = False,
) -> ATSchedule:
    """Automatic Tier-3 large-activation scheduler using row-striped BF16 GDDR6 and CONV2D_STREAM."""
    wfmt_default = weight_format or spec.compute.default_weight_format
    fid_default = fidelity or spec.compute.default_fidelity
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    tensor_map: Dict[str, TensorDesc] = dict(graph.tensors)
    tensor_hw, spatial_tensors = _infer_tensor_spatial_hw(graph, tensor_map)

    steps = _lower_dag_to_steps(graph, tensor_map, tier3_mode=True)
    if not steps:
        raise ValueError("Graph contains zero schedulable steps")

    # Classify tensors promoted to Tier-3 DRAM_RESIDENT BF16 purely from hardware capacity & spatial topology.
    tier3_act_threshold = min(256 * 1024, spec.l1_layout_defaults["scratch_bytes"])
    l1_only_ops = frozenset({"NORM", "ROPE", "FLASH_ATTN", "BMM", "GATHER", "ADARMS_NORM"})
    tier3_capable_ops = frozenset({
        "CONV2D_STREAM", "FOCUS_S2D", "POOL2D", "RESIZE", "CONCAT_C", "GATED_ACT", "GRID_SAMPLE",
    })

    step_prods: Dict[str, _RawStep] = {}
    step_cons: Dict[str, List[_RawStep]] = defaultdict(list)
    for st in steps:
        for ot in [st.output_tensor, *st.extra_output_tensors]:
            step_prods[ot] = st
        for it in (st.input_tensor, st.src1_tensor, st.src2_tensor, st.residual_tensor):
            if it is not None:
                step_cons[it].append(st)

    def _can_convert_linear_to_conv(st: _RawStep) -> bool:
        return (
            st.op_kind == "LINEAR_FUSED"
            and st.pre_norm == "NONE"
            and st.weight_param2 is None
            and not st.extra_output_tensors
            and st.activation in ("NONE", "SILU", "RELU", "GELU")
        )

    def _op_supports_dram(st: _RawStep) -> bool:
        return st.op_kind in tier3_capable_ops or _can_convert_linear_to_conv(st)

    all_active_tensors: Set[str] = set(graph.inputs) | set(graph.outputs)
    for st in steps:
        all_active_tensors.add(st.input_tensor)
        all_active_tensors.add(st.output_tensor)
        all_active_tensors.update(st.extra_output_tensors)
        for it in (st.src1_tensor, st.src2_tensor, st.residual_tensor):
            if it is not None:
                all_active_tensors.add(it)

    dram_tensors: Set[str] = set()
    for tname in all_active_tensors:
        td = tensor_map[tname]
        fp32_bytes = td.numel() * 4
        prod_st = step_prods.get(tname)
        cons_sts = step_cons.get(tname, [])
        has_l1_only_user = any(c.op_kind in l1_only_ops for c in cons_sts) or (
            prod_st is not None and prod_st.op_kind in l1_only_ops
        )
        if fp32_bytes > tier3_act_threshold:
            dram_tensors.add(tname)
        elif force_tier3 and not has_l1_only_user:
            dram_tensors.add(tname)
        elif tname in spatial_tensors and not has_l1_only_user:
            # Promote all spatial feature maps in a Tier-3 spatial graph to uniform DRAM_RESIDENT BF16.
            if (prod_st is None or _op_supports_dram(prod_st)) and all(_op_supports_dram(c) for c in cons_sts):
                dram_tensors.add(tname)

    # Propagate DRAM residency across binary spatial ops (CONCAT_C, GATED_ACT) so operands stay uniform.
    changed = True
    while changed:
        changed = False
        for st in steps:
            if st.op_kind in ("CONCAT_C", "GATED_ACT"):
                related = [t for t in (st.input_tensor, st.src1_tensor, st.output_tensor) if t is not None]
                if any(t in dram_tensors for t in related):
                    for t in related:
                        if t not in dram_tensors:
                            p_st = step_prods.get(t)
                            c_sts = step_cons.get(t, [])
                            if (p_st is None or _op_supports_dram(p_st)) and all(_op_supports_dram(c) for c in c_sts):
                                dram_tensors.add(t)
                                changed = True

    # Lower 1x1 Conv2d / DRAM-touching Linear steps directly into CONV2D_STREAM (kh=1, kw=1).
    for st in steps:
        if _can_convert_linear_to_conv(st):
            touches_dram = (
                st.input_tensor in dram_tensors
                or st.output_tensor in dram_tensors
                or (st.residual_tensor is not None and st.residual_tensor in dram_tensors)
            )
            if touches_dram:
                h_in, w_in = tensor_hw[st.input_tensor]
                h_out, w_out = tensor_hw[st.output_tensor]
                _, c_in = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
                st.op_kind = "CONV2D_STREAM"
                st.im2col_attrs = {
                    "h_in": h_in,
                    "w_in": w_in,
                    "c_in": c_in,
                    "h_out": h_out,
                    "w_out": w_out,
                    "kh": 1,
                    "kw": 1,
                    "stride_h": 1,
                    "stride_w": 1,
                    "pad_h": 0,
                    "pad_w": 0,
                }
                st.conv_dh = 1
                st.conv_dw = 1
                st.bias_in_k = False

    # Fuse deferred residual Add and post-residual ReLU/SiLU/GELU patterns into CONV2D_STREAM.
    steps = _fuse_tier3_conv_post_ops(steps, graph, tensor_map)

    # Populate spatial (H, W, C) attrs on CONCAT_C and GATED_ACT for row-striped DRAM streaming.
    for st in steps:
        if st.op_kind in ("CONCAT_C", "GATED_ACT") and not st.im2col_attrs:
            h_in, w_in = tensor_hw[st.input_tensor]
            h_out, w_out = tensor_hw[st.output_tensor]
            _, c_in = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
            st.im2col_attrs = {
                "h_in": h_in,
                "w_in": w_in,
                "c_in": c_in,
                "h_out": h_out,
                "w_out": w_out,
            }

    # Preserve non-DRAM Linear/RoPE/Norm fusions for hybrid CNN+Transformer models.
    if any(st.op_kind == "LINEAR_FUSED" for st in steps):
        steps = _fuse_horizontal_linears(steps, tensor_map, spec)
    steps = _fuse_horizontal_ropes(steps, tensor_map)
    steps = _fuse_single_consumer_norms(steps, graph)
    # Fold bias homogeneously into column k_logical of W for LINEAR_FUSED and CONV2D_STREAM
    # (within the 256-k_tile single-substrip limit for CONV2D_STREAM) to unlock 32-lane HW SFPU
    # activations, direct hardware PACR BF16 output, and zero bias L1 handoff overhead.
    substrip_k_cap = 256 * spec.compute.tile_dim
    for st in steps:
        if st.op_kind == "LINEAR_FUSED" and st.bias_param is not None and st.weight_param2 is None:
            st.bias_in_k = True
        elif st.op_kind == "CONV2D_STREAM" and st.bias_param is not None:
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            kw = max(1, int(st.im2col_attrs.get("kw", 1)))
            _, c_in_fb = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
            c_in = max(1, int(st.im2col_attrs.get("c_in", c_in_fb)))
            st.bias_in_k = (kh * kw * c_in) < substrip_k_cap

    last_weight_idx = max(
        (i for i, st in enumerate(steps) if st.op_kind in ("CONV2D_STREAM", "LINEAR_FUSED")),
        default=-1,
    )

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

        if st.op_kind == "CONV2D_STREAM":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            kw = max(1, int(st.im2col_attrs.get("kw", 1)))
            c_in = max(1, int(st.im2col_attrs.get("c_in", k_log)))
            h_out = max(1, int(st.im2col_attrs.get("h_out", m_out)))
            w_out = max(1, int(st.im2col_attrs.get("w_out", 1)))
            m_log = h_out * w_out
            k_log = kh * kw * c_in
        elif st.op_kind == "FOCUS_S2D":
            h_out = max(1, int(st.im2col_attrs.get("h_out", m_out)))
            w_out = max(1, int(st.im2col_attrs.get("w_out", 1)))
            c_in = max(1, int(st.im2col_attrs.get("c_in", k_log)))
            m_log = h_out * w_out
            k_log = c_in
        elif st.op_kind == "FLASH_ATTN" and st.src1_tensor is not None:
            seq_kv, _ = _tensor_rows_cols(tensor_map[st.src1_tensor].shape)
            k_log = seq_kv
        elif st.op_kind == "GATHER":
            k_log = min(65535, int(st.im2col_attrs.get("h_in", k_log)))

        m_pad = spec.pad_m(m_log)
        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") and st.bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        elif st.op_kind == "NORM" and st.norm_to_xtiled and st.next_bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        else:
            k_pad = spec.pad_k(max(1, k_log))
        n_pad = spec.pad_n(n_log)

        if st.op_kind in ("CONV2D_STREAM", "LINEAR_FUSED"):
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
                elif protect_last_layer_bf16 and i == last_weight_idx:
                    l_fmt = "BF16"
                else:
                    l_fmt = wfmt_default
                l_fid = st.fidelity_hint if st.fidelity_hint is not None else fid_default
            max_parallelism = max(max_parallelism, m_log * max(1, n_pad // spec.compute.tile_dim))
            max_k_padded = max(max_k_padded, k_pad)
            max_m_padded = max(max_m_padded, m_pad)
        else:
            l_fmt = "BF16"
            l_fid = 2 if st.op_kind in ("BMM", "FLASH_ATTN") else 1
            if st.op_kind in ("FLASH_ATTN", "ROPE", "BMM"):
                max_parallelism = max(max_parallelism, st.num_q_heads * m_log)
            else:
                max_parallelism = max(max_parallelism, m_log)

        step_dims.append((m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_n_logs))

    active_tiles = _choose_active_tiles(spec, max_parallelism, max_tiles)
    dram_mapping = compute_tile_dram_assignment(
        active_tiles=active_tiles,
        grid_rows=spec.grid.usable_rows,
        grid_cols=spec.grid.usable_cols,
        dram_channels=spec.memory.dram_channels,
    )

    # Exact SSA lifetimes across the lowered DAG (inputs stay immutable across repeated runs).
    birth: Dict[str, int] = {inp: 0 for inp in graph.inputs}
    last_use: Dict[str, int] = {inp: len(steps) - 1 for inp in graph.inputs}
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
    for out_t in graph.outputs:
        last_use[out_t] = len(steps) - 1

    # Precompute row_stride and stripe counts for every DRAM_RESIDENT tensor purely from (H, W, C, spec).
    dram_row_strides: Dict[str, int] = {}
    dram_num_stripes: Dict[str, int] = {}
    for tname in ordered_tensors:
        if tname in dram_tensors:
            h_t, w_t = tensor_hw[tname]
            c_t = tensor_map[tname].shape[-1]
            _rps, r_stride, n_stripes_t, _pcb = compute_tier3_stripe_geometry(h_t, w_t, c_t, spec)
            dram_row_strides[tname] = r_stride
            dram_num_stripes[tname] = n_stripes_t

    # Compute exact tight per-layer L1 row-staging requirement (kh-slot LRU cache + output + residual)
    # inside scratch_fpu_dyn so L1 weight pinning is never starved by oversized global staging.
    tier3_staging_bytes = spec.memory.dram_min_req_bytes if dram_tensors else 0
    for i, st in enumerate(steps):
        in_rs = dram_row_strides.get(st.input_tensor, 0)
        out_rs = dram_row_strides.get(st.output_tensor, 0)
        src1_rs = dram_row_strides.get(st.src1_tensor, 0) if st.src1_tensor else 0
        res_rs = dram_row_strides.get(st.residual_tensor, 0) if st.residual_tensor else 0
        if st.op_kind == "CONV2D_STREAM":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            need = min(kh, 8) * in_rs + out_rs + res_rs
        elif st.op_kind == "FOCUS_S2D":
            need = 2 * in_rs + out_rs
        elif st.op_kind == "POOL2D":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            need = min(max(kh, 2), 6) * in_rs + out_rs
        elif st.op_kind == "RESIZE":
            need = 2 * in_rs + out_rs
        elif st.op_kind == "GRID_SAMPLE":
            need = 2 * in_rs + src1_rs + out_rs
        elif st.op_kind in ("CONCAT_C", "GATED_ACT"):
            need = in_rs + src1_rs + out_rs
        else:
            need = in_rs + out_rs
        tier3_staging_bytes = max(tier3_staging_bytes, need)
    if tier3_staging_bytes > 0:
        tier3_staging_bytes = align_up(tier3_staging_bytes, 4096)

    # Precompute per-layer DRAM ping-pong slot size and exact x_tiled requirement so L1 weight
    # pinning priority accurately models single-load vs multi-batch DRAM reload physics.
    tile_d = spec.compute.tile_dim
    min_m = spec.compute.min_m_group_rows
    xt_unit = tile_d * min_m * 2
    max_slot_bytes = spec.memory.dram_min_req_bytes
    xt_est_64 = 1024
    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "CONV2D_STREAM":
            strip_b = spec.strip_bytes(l_fmt, k_pad)
            max_slot_bytes = max(
                max_slot_bytes,
                align_up(strip_b + spec.memory.dram_min_req_bytes, spec.memory.dram_align_bytes),
            )
            w_out_i = max(1, int(st.im2col_attrs.get("w_out", 1)))
            mb_cap_i = min(w_out_i, 16) if k_pad > 2048 else min(64, w_out_i)
            nt_i = align_up(mb_cap_i, min_m)
            kt_i = max(4, k_pad // tile_d)
            xt_est_64 = max(xt_est_64, kt_i * (nt_i // min_m) * xt_unit)
        elif st.op_kind == "LINEAR_FUSED":
            gu_mult = 2 if st.weight_param2 is not None else 1
            strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            max_slot_bytes = max(
                max_slot_bytes,
                align_up(strip_b + spec.memory.dram_min_req_bytes, spec.memory.dram_align_bytes),
            )
            nt_i = align_up(min(64, m_pad), min_m)
            kt_i = max(4, k_pad // tile_d)
            xt_est_64 = max(xt_est_64, kt_i * (nt_i // min_m) * xt_unit)

    min_dram_ping_bytes = max(16384, max_slot_bytes)
    ping_cap_est = align_up(min_dram_ping_bytes, spec.memory.l1_align_bytes) & ~63

    # Build per-step shards and L1 weight/handoff requirements.
    # CONV2D_STREAM uses HEIGHT_SHARDED (m_groups=active_tiles, n_groups=1): every tile gets ALL n_strips.
    per_step_shards: List[List[Tuple[int, int, int]]] = []
    handoff_weight_reqs: List[Tuple[int, int, int, int, int]] = []
    rope_table_owner: Dict[Tuple[int, int, float], int] = {}
    rope_shared_from: Dict[int, int] = {}
    base_reuse = int(graph.metadata.get("reuse_steps", 1))

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "CONV2D_STREAM":
            n_strips = n_pad // tile_d
            strip_b = spec.strip_bytes(l_fmt, k_pad)
            per_step_shards.append([(t, 0, n_strips) for t in range(active_tiles)])
            bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
            # Prioritize conv layers with the highest DRAM weight reloads saved per L1 byte
            # (multi-batch high-res spatial reuse first, then highest h_out * w_out reuse).
            h_out_i = max(1, int(st.im2col_attrs.get("h_out", m_log)))
            w_out_i = max(1, int(st.im2col_attrs.get("w_out", 1)))
            max_b = max(1, ping_cap_est // max(1, strip_b))
            n_batches = (n_strips + max_b - 1) // max_b
            if n_batches == 1:
                num_os = dram_num_stripes.get(st.output_tensor, h_out_i)
                reloads_per_byte = max(1, min(active_tiles, num_os))
            else:
                kt_i = max(4, k_pad // tile_d)
                max_nt_i = min(64, max(min_m, (xt_est_64 // (kt_i * tile_d * 2)) & ~(min_m - 1)))
                mb_i = min(w_out_i, max_nt_i)
                nt_i = align_up(mb_i, min_m)
                chunk_b = kt_i * nt_i * tile_d * 2
                n_xc = min(8, max(1, xt_est_64 // max(1, chunk_b))) if w_out_i > max_nt_i else 1
                chunks_per_row = (w_out_i + n_xc * max_nt_i - 1) // max(1, n_xc * max_nt_i)
                reloads_per_byte = max(1, h_out_i * chunks_per_row)
            spatial_tie = min(1023, max(1, (m_log + 63) // 64))
            conv_reuse = max(1, base_reuse * (reloads_per_byte * 1024 + spatial_tie))
            handoff_weight_reqs.append((i, n_strips * strip_b, bias_bytes, 0, conv_reuse))
        elif st.op_kind == "LINEAR_FUSED":
            n_strips = n_pad // tile_d
            gu_mult = 2 if st.weight_param2 is not None else 1
            strip_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            base_s = n_strips // active_tiles
            rem_s = n_strips % active_tiles
            cursor_s = 0
            max_s = 0
            shards_raw: List[Tuple[int, int, int]] = []
            for t in range(active_tiles):
                cnt = base_s + (1 if t < rem_s else 0)
                shards_raw.append((t, cursor_s, cnt))
                cursor_s += cnt
                max_s = max(max_s, cnt)
            per_step_shards.append(shards_raw)
            bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
            handoff_weight_reqs.append((i, max_s * strip_b, bias_bytes, 0, base_reuse))
        elif st.op_kind == "ROPE":
            per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
            rkey = (m_log, st.head_dim, float(st.rope_theta))
            if rkey in rope_table_owner:
                rope_shared_from[i] = rope_table_owner[rkey]
                handoff_weight_reqs.append((i, 0, 0, 0, base_reuse))
            else:
                rope_table_owner[rkey] = i
                handoff_weight_reqs.append((i, 0, 0, m_log * st.head_dim * 4, base_reuse))
        else:
            per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
            handoff_weight_reqs.append((i, 0, 0, st.aux_bytes, base_reuse))

    # Every DRAM_RESIDENT tensor gets a tiny 16 B SSA tag slot in L1 scratch (disjoint non-zero addresses),
    # while any remaining L1-resident tensor gets its full FP32 size.
    l1_tensor_lifetimes: List[Tuple[str, int, int, int]] = []
    for tname in ordered_tensors:
        td = tensor_map[tname]
        if tname in dram_tensors:
            nbytes = spec.memory.l1_align_bytes
        else:
            nbytes = td.numel() * 4
        l1_tensor_lifetimes.append((tname, nbytes, birth[tname], last_use[tname]))

    base_regions = build_base_persistent_regions(spec)

    # Allocate L1 scratch + L1/DRAM weights using exact per-layer x_tiled & strip_out sizing;
    # step down m_chunk_cap only if an extreme wide-K/C layer exceeds L1.
    scratch = None
    weight_allocs = None
    weight_regions = None
    last_mem_err: Optional[MemoryError] = None
    for m_chunk_cap in (64, 32, 16, 8):
        eff_max_m = min(max_m_padded, m_chunk_cap)
        conv_xt_req = 0
        lin_xt_req = 0
        conv_so_bytes = 0
        lin_so_strips = 0
        for i, st in enumerate(steps):
            _m_log, m_pad, _k_log, k_pad, _n_log, n_pad, _l_fmt, _l_fid, _ex = step_dims[i]
            if st.op_kind == "CONV2D_STREAM":
                w_out_i = max(1, int(st.im2col_attrs.get("w_out", 1)))
                mb_cap_i = min(m_chunk_cap, 16) if k_pad > 2048 else m_chunk_cap
                nt_i = align_up(min(mb_cap_i, w_out_i), min_m)
                kt_i = max(4, k_pad // tile_d)
                conv_xt_req = max(conv_xt_req, kt_i * (nt_i // min_m) * xt_unit)
                conv_so_bytes = max(conv_so_bytes, (n_pad // tile_d) * nt_i * tile_d * 4)
            elif st.op_kind == "LINEAR_FUSED":
                nt_i = align_up(min(m_chunk_cap, m_pad), min_m)
                kt_i = max(4, k_pad // tile_d)
                lin_xt_req = max(lin_xt_req, kt_i * (nt_i // min_m) * xt_unit)
                lin_so_strips = max(lin_so_strips, max((sc for _, _, sc in per_step_shards[i]), default=0))
        exact_xt_b = max(1024, conv_xt_req, lin_xt_req)
        strip_chunk_bytes = max(1, eff_max_m * tile_d * 4)
        conv_so_strips = (
            max(4, (min(conv_so_bytes, 65536) + strip_chunk_bytes - 1) // strip_chunk_bytes)
            if conv_so_bytes > 0
            else 4
        )
        eff_so_strips = max(conv_so_strips, lin_so_strips)
        try:
            cand_scratch = allocate_ssa_scratch(
                spec=spec,
                tensor_lifetimes=l1_tensor_lifetimes,
                max_k_padded=max_k_padded,
                max_m_padded=eff_max_m,
                max_strips_per_tile=eff_so_strips,
                num_steps=len(steps),
                fpu_dyn_bytes=tier3_staging_bytes,
                exact_x_tiled_bytes=exact_xt_b,
            )
            cand_wa, cand_wr = plan_weights_and_handoff(
                spec,
                handoff_weight_reqs,
                arena_start=cand_scratch.scratch_end_addr,
                active_tiles=active_tiles,
                max_pin_bytes_per_tile=max_pin_bytes_per_tile,
                min_dram_ping_bytes=min_dram_ping_bytes,
                dram_mapping=dram_mapping,
            )
            scratch = cand_scratch
            weight_allocs = cand_wa
            weight_regions = cand_wr
            break
        except MemoryError as exc:
            last_mem_err = exc
            continue
    if scratch is None or weight_allocs is None or weight_regions is None:
        assert last_mem_err is not None
        raise last_mem_err

    ping_a_reg = next((r for r in weight_regions if r.name == "dram_ping_a"), None)

    # Strictly disjoint Activation DRAM starts at align_up(max_weight_dram_end, 4096).
    max_weight_dram_end = 0
    for wa in weight_allocs:
        if not wa.l1_pinned and wa.dram_bytes > 0:
            if wa.dram_tile_offsets:
                max_weight_dram_end = max(max_weight_dram_end, max(wa.dram_tile_offsets) + wa.dram_bytes)
            else:
                max_weight_dram_end = max(max_weight_dram_end, wa.dram_offset + wa.dram_bytes)
    dram_act_start = align_up(max_weight_dram_end, 4096)

    dram_tensor_specs: List[Tuple[str, int, int, int, int, int]] = []
    for tname in ordered_tensors:
        if tname in dram_tensors:
            h_t, w_t = tensor_hw[tname]
            c_t = tensor_map[tname].shape[-1]
            dram_tensor_specs.append((tname, h_t, w_t, c_t, birth[tname], last_use[tname]))
    dram_act_slots, dram_act_total_bytes = allocate_tier3_dram_activations(
        dram_tensor_specs, dram_act_start, spec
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

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, extra_ns = step_dims[i]
        wa = weight_allocs[i]

        in_addr = scratch.tensor_addrs[st.input_tensor]
        out_addr = scratch.tensor_addrs[st.output_tensor]
        extra_out_addrs = [scratch.tensor_addrs[et] for et in st.extra_output_tensors]
        src1_addr = scratch.tensor_addrs[st.src1_tensor] if st.src1_tensor else 0
        src2_addr = scratch.tensor_addrs[st.src2_tensor] if st.src2_tensor else 0
        res_addr = scratch.tensor_addrs[st.residual_tensor] if st.residual_tensor else 0

        in_slot = dram_act_slots.get(st.input_tensor)
        out_slot = dram_act_slots.get(st.output_tensor)
        src1_slot = dram_act_slots.get(st.src1_tensor) if st.src1_tensor else None
        res_slot = dram_act_slots.get(st.residual_tensor) if st.residual_tensor else None

        in_in_dram = in_slot is not None
        out_in_dram = out_slot is not None
        src1_in_dram = src1_slot is not None
        res_in_dram = res_slot is not None

        staging_l1_addr = scratch.fpu_dyn_addr if scratch.fpu_dyn_addr > 0 else scratch.x_tiled_addr

        # Record Tier-3 NoC 0 DRAM READs (Design A GLOBAL_LANDED_NOC0, SYS-1419 >= 2048 B).
        if in_slot is not None:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_in_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=staging_l1_addr,
                    size_bytes=in_slot.row_stride,
                    guard_kind="GLOBAL_LANDED_NOC0",
                    bounded_wait=True,
                    used_after=True,
                )
            )
        if src1_slot is not None:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_src1_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=staging_l1_addr,
                    size_bytes=src1_slot.row_stride,
                    guard_kind="GLOBAL_LANDED_NOC0",
                    bounded_wait=True,
                    used_after=True,
                )
            )
        if res_slot is not None:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_res_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=staging_l1_addr,
                    size_bytes=res_slot.row_stride,
                    guard_kind="GLOBAL_LANDED_NOC0",
                    bounded_wait=True,
                    used_after=True,
                )
            )

        tile_shards: List[TileShard] = []
        max_trips = 0

        if st.op_kind in ("CONV2D_STREAM", "LINEAR_FUSED"):
            gu_mult = 2 if (st.op_kind == "LINEAR_FUSED" and st.weight_param2 is not None) else 1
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
                        guard_kind="GLOBAL_LANDED_NOC0",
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
            step_cyc = _estimate_tier3_step_cycles(
                st, m_log, k_pad, n_pad, l_fmt, l_fid, active_tiles,
                wa.l1_pinned, in_slot, out_slot, src1_slot, res_slot, spec,
            )
            total_compute_cyc += step_cyc
            if st.op_kind == "CONV2D_STREAM":
                placement_i = "HEIGHT_SHARDED"
                m_groups_i = active_tiles
                n_groups_i = 1
                template = (
                    "TIER3_CONV2D_STREAM_L1W" if wa.l1_pinned else "TIER3_CONV2D_STREAM_DRAMW"
                )
            else:
                placement_i = "WIDTH_SHARDED"
                m_groups_i = 1
                n_groups_i = active_tiles
                template = f"L1_PINNED_{placement_i}" if wa.l1_pinned else f"DRAM_STREAMED_{placement_i}"
        else:
            for t in range(active_tiles):
                tile_shards.append(TileShard(t, 0, 0, 0, 0, 0, 0, 0, 0, 0))
            placement_i = "HEIGHT_SHARDED" if out_in_dram else "REPLICATED"
            m_groups_i = active_tiles if out_in_dram else 1
            n_groups_i = 1
            if st.op_kind == "FOCUS_S2D":
                template = "TIER3_FOCUS_S2D_DRAM" if out_in_dram else "L1_FOCUS_S2D"
            elif st.op_kind in ("POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM"):
                template = (
                    f"TIER3_{st.op_kind}_{st.gated_mode}" if out_in_dram else f"L1_{st.op_kind}_{st.gated_mode}"
                )
            elif st.op_kind == "CONCAT_C":
                template = "TIER3_CONCAT_C_DRAM" if out_in_dram else "L1_CONCAT_REPLICATED"
            elif st.op_kind == "ROPE":
                template = "L1_ROPE_REPLICATED"
            elif st.op_kind == "NORM":
                template = f"L1_{st.pre_norm}_REPLICATED"
            elif st.op_kind == "FLASH_ATTN":
                template = "L1_FLASH_ATTN_HEAD_SHARDED"
            else:
                template = (
                    f"TIER3_{st.gated_mode}_DRAM" if out_in_dram else f"L1_{st.gated_mode}_REPLICATED"
                )
            step_cyc = _estimate_tier3_step_cycles(
                st, m_log, k_pad, n_pad, l_fmt, l_fid, active_tiles,
                True, in_slot, out_slot, src1_slot, res_slot, spec,
            )
            total_epilogue_cyc += step_cyc

        # Record Tier-3 NoC 1 DRAM WRITE (WR_ACK, SYS-1419 >= 2048 B) + active-tile sync barrier.
        if out_slot is not None:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_out_write",
                    step_idx=i,
                    direction="WRITE",
                    noc_id=spec.noc.write_noc,
                    src_space="L1",
                    dst_space="DRAM",
                    addr=staging_l1_addr,
                    size_bytes=out_slot.row_stride,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            if active_tiles > 1:
                seq_counter += 1
                b_t3 = f"barrier_s{i}_tier3_dram_sync"
                barriers.append(
                    SyncBarrier(
                        barrier_id=b_t3,
                        step_idx=i,
                        seq_id=seq_counter,
                        participating_tiles=list(all_tiles_list),
                        depends_on_barriers=[prev_barrier_id] if prev_barrier_id else [],
                        bounded_wait=True,
                    )
                )
                prev_barrier_id = b_t3
        elif active_tiles > 1:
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

        total_cyc += step_cyc

        dist_layout_i = LayoutKind.DRAM_TILED.value if out_in_dram else LayoutKind.REPLICATED.value
        collective_kind_i = (
            CollectiveKind.SUBGRID_SYNC.value
            if (out_in_dram and active_tiles > 1)
            else (CollectiveKind.TILE0_GATHER_MCAST.value if active_tiles > 1 else CollectiveKind.NONE.value)
        )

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
                norm_to_xtiled=False,
                out_to_xtiled=False,
                extra_weight_params=list(st.extra_weight_params),
                extra_output_tensors=list(st.extra_output_tensors),
                extra_output_l1_addrs=extra_out_addrs,
                extra_output_n_logical=extra_ns,
                attn_fpu=False,
                bmm_transpose_b=st.bmm_transpose_b,
                placement=placement_i,
                m_groups=m_groups_i,
                n_groups=n_groups_i,
                in_placement="DRAM_RESIDENT" if in_in_dram else "REPLICATED",
                src1_placement="DRAM_RESIDENT" if src1_in_dram else "REPLICATED",
                res_placement="DRAM_RESIDENT" if res_in_dram else "REPLICATED",
                out_placement="DRAM_RESIDENT" if out_in_dram else "REPLICATED",
                sfpu_dag=st.sfpu_dag,
                sfpu_dual_dst=st.sfpu_dual_dst,
                shared_pack=False,
                next_m_groups=1,
                bias_in_k=st.bias_in_k,
                extra_bias_params=list(st.extra_bias_params),
                next_bias_in_k=False,
                native_bf16_out=False,
                row_local_allgather=False,
                dist_layout=dist_layout_i,
                collective_kind=collective_kind_i,
                in_in_dram=in_in_dram,
                in_dram_base=in_slot.base if in_slot is not None else 0,
                in_dram_row_stride=in_slot.row_stride if in_slot is not None else 0,
                in_dram_rows_per_stripe=in_slot.rows_per_stripe if in_slot is not None else 1,
                out_in_dram=out_in_dram,
                out_dram_base=out_slot.base if out_slot is not None else 0,
                out_dram_row_stride=out_slot.row_stride if out_slot is not None else 0,
                out_dram_rows_per_stripe=out_slot.rows_per_stripe if out_slot is not None else 1,
                src1_in_dram=src1_in_dram,
                src1_dram_base=src1_slot.base if src1_slot is not None else 0,
                src1_dram_row_stride=src1_slot.row_stride if src1_slot is not None else 0,
                src1_dram_rows_per_stripe=src1_slot.rows_per_stripe if src1_slot is not None else 1,
                res_in_dram=res_in_dram,
                res_dram_base=res_slot.base if res_slot is not None else 0,
                res_dram_row_stride=res_slot.row_stride if res_slot is not None else 0,
                res_dram_rows_per_stripe=res_slot.rows_per_stripe if res_slot is not None else 1,
                conv_dh=st.conv_dh,
                conv_dw=st.conv_dw,
                post_res_act=st.post_res_act,
            )
        )

    # Emit verifier-ready 4-Zone L1 + Tier-3 GDDR6 activation specs for Stage 4 at-verify-rs v0.4.
    lay = spec.l1_layout_defaults
    arena_base = lay["scratch_base"]
    arena_end = lay["trisc0_base"]
    z1_base = arena_base
    z1_end = scratch.scratch_end_addr
    handoff_regs = [r for r in weight_regions if r.kind == "handoff"]
    z2_base = z1_end
    z2_end = max((r.end for r in handoff_regs), default=z2_base)
    pin_regs = [r for r in weight_regions if r.kind == "pinned_weight"]
    z3_base = z2_end
    z3_end = max((r.end for r in pin_regs), default=z3_base)
    ping_regs = [r for r in weight_regions if r.name in ("dram_ping_a", "dram_ping_b")]
    z4_base = min((r.addr for r in ping_regs), default=arena_end)
    z4_end = arena_end

    tier3_verif_specs = [
        {
            "tensor_name": slot.name,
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
            "spill_noc_id": spec.noc.write_noc,
            "load_noc_id": spec.noc.read_noc,
            "load_guard_kind": "GLOBAL_LANDED_NOC0",
            "dram_bytes": slot.per_channel_bytes,
            "dram_offset": slot.base,
            "dram_min_req": spec.memory.dram_min_req_bytes,
            "dram_align": spec.memory.dram_align_bytes,
            "l1_align": spec.memory.l1_align_bytes,
        }
        for slot in dram_act_slots.values()
    ]

    weight_layers = [lyr for lyr in layers if lyr.op_kind in ("CONV2D_STREAM", "LINEAR_FUSED")]
    conv_stream_layers = [lyr for lyr in layers if lyr.op_kind == "CONV2D_STREAM"]
    pinned_layers = sum(1 for lyr in weight_layers if lyr.l1_pinned)
    max_scratch_end = max((r.end for r in scratch.regions), default=arena_base)
    peak_scratch_used = max_scratch_end - arena_base
    persistent_used = sum(r.size for r in base_regions + weight_regions)

    in_top = dram_act_slots.get(graph.inputs[0])
    out_top = dram_act_slots.get(graph.outputs[0])

    summary = {
        "num_fused_layers": len(layers),
        "num_linear_layers": len(weight_layers),
        "num_conv_stream_layers": len(conv_stream_layers),
        "num_focus_s2d_layers": sum(1 for lyr in layers if lyr.op_kind == "FOCUS_S2D"),
        "active_tiles": active_tiles,
        "l1_pinned_layers": pinned_layers,
        "l1_pin_ratio": (pinned_layers / len(weight_layers)) if weight_layers else 1.0,
        "bias_in_k_layers": sum(1 for lyr in weight_layers if lyr.bias_in_k),
        "post_res_act_layers": sum(1 for lyr in conv_stream_layers if lyr.post_res_act),
        "native_bf16_pack_layers": 0,
        "row_local_allgather_layers": 0,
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
        "tier3_mode": True,
        "dram_act_start_offset": dram_act_start,
        "dram_act_per_channel_bytes": dram_act_total_bytes,
        "dram_act_total_bytes_8ch": dram_act_total_bytes * spec.memory.dram_channels,
        "dram_act_tensor_count": len(dram_act_slots),
        "tier3_activations": tier3_verif_specs,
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
        input_in_dram=(in_top is not None),
        input_dram_base=in_top.base if in_top is not None else 0,
        input_dram_row_stride=in_top.row_stride if in_top is not None else 0,
        input_dram_rows_per_stripe=in_top.rows_per_stripe if in_top is not None else 1,
        output_in_dram=(out_top is not None),
        output_dram_base=out_top.base if out_top is not None else 0,
        output_dram_row_stride=out_top.row_stride if out_top is not None else 0,
        output_dram_rows_per_stripe=out_top.rows_per_stripe if out_top is not None else 1,
        dram_act_total_bytes=dram_act_total_bytes,
    )


def schedule_graph(
    graph: ATGraph,
    spec: TargetSpec,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    protect_last_layer_bf16: bool = True,
    max_pin_bytes_per_tile: Optional[int] = None,
    precision_map: Optional[Dict[str, Tuple[str, int]]] = None,
    force_tier3: bool = False,
) -> ATSchedule:
    """Compile a general multi-branch SSA ATGraph into a Persistent Megakernel ATSchedule."""
    graph.validate()
    if force_tier3:
        return _schedule_graph_tier3(
            graph=graph,
            spec=spec,
            weight_format=weight_format,
            fidelity=fidelity,
            max_tiles=max_tiles,
            protect_last_layer_bf16=protect_last_layer_bf16,
            max_pin_bytes_per_tile=max_pin_bytes_per_tile,
            precision_map=precision_map,
            force_tier3=True,
        )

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
    # Fold Linear and CONV2D_STREAM biases homogeneously into column k_logical of W so all biased layers
    # execute bias + activation (SiLU/ReLU/GELU/custom DAG) in FPU + 32-lane hardware SFPU.
    substrip_k_cap = 256 * spec.compute.tile_dim
    for st in steps:
        if st.op_kind == "LINEAR_FUSED" and st.bias_param is not None and st.weight_param2 is None:
            st.bias_in_k = True
        elif st.op_kind == "CONV2D_STREAM" and st.bias_param is not None:
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            kw = max(1, int(st.im2col_attrs.get("kw", 1)))
            _, c_in_fb = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
            c_in = max(1, int(st.im2col_attrs.get("c_in", c_in_fb)))
            st.bias_in_k = (kh * kw * c_in) < substrip_k_cap
    _mark_xtiled_producer_consumer(steps, graph, tensor_map, spec)

    # Identify last weight-bearing index for optional BF16 output head protection.
    last_linear_idx = max(
        (i for i, st in enumerate(steps) if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM")),
        default=-1,
    )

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
        if st.op_kind == "CONV2D_STREAM":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            kw = max(1, int(st.im2col_attrs.get("kw", 1)))
            c_in = max(1, int(st.im2col_attrs.get("c_in", k_log)))
            h_out = max(1, int(st.im2col_attrs.get("h_out", m_out)))
            w_out = max(1, int(st.im2col_attrs.get("w_out", 1)))
            m_log = h_out * w_out
            k_log = kh * kw * c_in
        elif st.op_kind == "FOCUS_S2D":
            h_out = max(1, int(st.im2col_attrs.get("h_out", m_out)))
            w_out = max(1, int(st.im2col_attrs.get("w_out", 1)))
            c_in = max(1, int(st.im2col_attrs.get("c_in", k_log)))
            m_log = h_out * w_out
            k_log = c_in
        elif st.op_kind == "FLASH_ATTN" and st.src1_tensor is not None:
            seq_kv, _ = _tensor_rows_cols(tensor_map[st.src1_tensor].shape)
            k_log = seq_kv
        elif st.op_kind == "GATHER":
            k_log = min(65535, int(st.im2col_attrs.get("h_in", k_log)))
        m_pad = spec.pad_m(m_log)
        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") and st.bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        elif st.op_kind == "NORM" and st.norm_to_xtiled and st.next_bias_in_k:
            k_pad = spec.pad_k(k_log + 1)
        elif st.op_kind == "IM2COL" and st.norm_to_xtiled:
            k_pad = spec.pad_k(n_log + (1 if st.next_bias_in_k else 0))
        else:
            k_pad = spec.pad_k(max(1, k_log))
        n_pad = spec.pad_n(n_log)

        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM"):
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
            elif st.op_kind in ("POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM", "FOCUS_S2D"):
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
    for out_t in graph.outputs:
        last_use[out_t] = len(steps) - 1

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

    # Automatic Tier-3 large-activation trigger purely from hardware L1 capacity.
    tier3_act_threshold = min(256 * 1024, spec.l1_layout_defaults["scratch_bytes"])
    if any(nbytes > tier3_act_threshold for _tn, nbytes, _b, _e in tensor_lifetimes):
        return _schedule_graph_tier3(
            graph=graph,
            spec=spec,
            weight_format=weight_format,
            fidelity=fidelity,
            max_tiles=max_tiles,
            protect_last_layer_bf16=protect_last_layer_bf16,
            max_pin_bytes_per_tile=max_pin_bytes_per_tile,
            precision_map=precision_map,
            force_tier3=False,
        )

    # Compute exact per-step x_tiled bytes and FPU vs Local-SRAM FlashAttn choice before DP.
    exact_xt_bytes = 1024
    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") or (st.op_kind == "NORM" and st.norm_to_xtiled):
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
        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM"):
            _m, _mp, _k, k_pad, _n, n_pad, l_fmt, _fid, _ex = step_dims[i]
            gu_mult = 2 if (st.op_kind == "LINEAR_FUSED" and st.weight_param2 is not None) else 1
            slot_b = spec.strip_bytes(l_fmt, k_pad) * gu_mult
            max_slot_bytes = max(max_slot_bytes, align_up(slot_b + 2048, 64))
            n_strips = n_pad // spec.compute.tile_dim
            if st.op_kind == "CONV2D_STREAM":
                base_1d_weight_bytes += align_up(n_strips * slot_b, 64)
            else:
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
        max(
            (step_dims[i][5] // spec.compute.tile_dim for i, s in enumerate(steps) if s.op_kind == "CONV2D_STREAM"),
            default=1,
        ),
    )
    try:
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
    except MemoryError:
        return _schedule_graph_tier3(
            graph=graph,
            spec=spec,
            weight_format=weight_format,
            fidelity=fidelity,
            max_tiles=max_tiles,
            protect_last_layer_bf16=protect_last_layer_bf16,
            max_pin_bytes_per_tile=max_pin_bytes_per_tile,
            precision_map=precision_map,
            force_tier3=False,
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
    try:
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
    except MemoryError:
        return _schedule_graph_tier3(
            graph=graph,
            spec=spec,
            weight_format=weight_format,
            fidelity=fidelity,
            max_tiles=max_tiles,
            protect_last_layer_bf16=protect_last_layer_bf16,
            max_pin_bytes_per_tile=max_pin_bytes_per_tile,
            precision_map=precision_map,
            force_tier3=False,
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
            if st.op_kind == "CONV2D_STREAM":
                n_strips = n_pad // spec.compute.tile_dim
                strip_b = spec.strip_bytes(l_fmt, k_pad)
                placements[i] = StepPlacement(
                    placement="HEIGHT_SHARDED",
                    m_groups=active_tiles,
                    n_groups=1,
                    in_placement="REPLICATED",
                    src1_placement="REPLICATED",
                    res_placement="REPLICATED",
                    out_placement="REPLICATED",
                    predicted_cycles=_estimate_tier3_step_cycles(
                        st, m_log, k_pad, n_pad, l_fmt, l_fid, active_tiles,
                        True, None, None, None, None, spec,
                    ),
                )
                per_step_shards.append([(t, 0, n_strips) for t in range(active_tiles)])
                max_strips_per_tile_global = max(max_strips_per_tile_global, n_strips)
                bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
                handoff_weight_reqs.append((i, n_strips * strip_b, bias_bytes, 0, max(1, reuse_count * max(1, (m_log + 63) // 64))))
            elif st.op_kind == "LINEAR_FUSED":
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
                return _schedule_graph_tier3(
                    graph=graph,
                    spec=spec,
                    weight_format=weight_format,
                    fidelity=fidelity,
                    max_tiles=max_tiles,
                    protect_last_layer_bf16=protect_last_layer_bf16,
                    max_pin_bytes_per_tile=max_pin_bytes_per_tile,
                    precision_map=precision_map,
                    force_tier3=False,
                )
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

        if st.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM"):
            gu_mult = 2 if (st.op_kind == "LINEAR_FUSED" and st.weight_param2 is not None) else 1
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
            elif st.op_kind == "FOCUS_S2D":
                template = f"L1_FOCUS_S2D_{sp.out_placement}"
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
                conv_dh=st.conv_dh,
                conv_dw=st.conv_dw,
                post_res_act=st.post_res_act,
            )
        )

    linear_layers = [lyr for lyr in layers if lyr.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM")]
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
