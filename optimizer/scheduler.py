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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from emitter.sfpu_codegen import (
    SfpuExpr,
    abs_,
    add,
    add_const,
    clamp,
    cos,
    div,
    erf,
    exp,
    expr_to_dict,
    gelu_tanh,
    hard_swish,
    leaky_relu,
    log,
    mul,
    neg,
    pow_,
    rcp,
    relu,
    rsqrt,
    scale,
    sigmoid,
    silu,
    sin,
    sub,
    tanh,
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
    allocate_tier3_readonly_dram,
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
    op_kind: str  # LINEAR_FUSED | CONV2D_STREAM | FOCUS_S2D | NORM | ROPE | FLASH_ATTN | GATED_ACT | IM2COL | CONCAT_C | BMM | POOL2D | RESIZE | GRID_SAMPLE | GATHER | ADARMS_NORM | DRAM_SPILL | DRAM_LOAD | SLICE | TRANSPOSE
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
    in_logical_shape: Optional[List[int]] = None
    src1_logical_shape: Optional[List[int]] = None
    src2_logical_shape: Optional[List[int]] = None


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
    "Rcp", "Rsqrt", "Exp", "Log", "Pow", "Tanh", "Sin", "Cos", "Erf",
})

_BINARY_SFPU_OPS = frozenset({
    "Add", "Sub", "Mul", "Div", "SwiGLU", "GeGLU",
})


def _pow_exponent(node: OpNode) -> Optional[float]:
    for key in ("exponent", "exp", "power", "p"):
        if key in node.attrs and node.attrs[key] is not None:
            return float(node.attrs[key])
    return None


def _is_unary_sfpu_node(node: OpNode) -> bool:
    if len(node.inputs) != 1:
        return False
    if node.op_type == "Pow":
        return _pow_exponent(node) is not None
    if node.op_type == "Div":
        return "divisor" in node.attrs and float(node.attrs["divisor"]) != 0.0
    return node.op_type in _UNARY_SFPU_OPS


def _is_binary_sfpu_node(node: OpNode) -> bool:
    return node.op_type in _BINARY_SFPU_OPS and len(node.inputs) == 2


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
    if op == "Rcp":
        return rcp(x)
    if op == "Rsqrt":
        return rsqrt(x)
    if op == "Exp":
        return exp(x)
    if op == "Log":
        return log(x)
    if op == "Pow":
        p = _pow_exponent(node)
        if p is None:
            raise ValueError(f"Pow node {node.op_id} missing scalar exponent")
        return pow_(x, p)
    if op == "Tanh":
        return tanh(x)
    if op == "Sin":
        return sin(x)
    if op == "Cos":
        return cos(x)
    if op == "Erf":
        return erf(x)
    if op == "Div" and "divisor" in node.attrs:
        return scale(x, 1.0 / float(node.attrs["divisor"]))
    raise ValueError(f"Unsupported unary SFPU op {op!r}")


def _apply_binary_to_sfpu_expr(node: OpNode, a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    op = node.op_type
    if op == "Add":
        return add(a, b)
    if op == "Sub":
        return sub(a, b)
    if op == "Mul":
        return mul(a, b)
    if op == "Div":
        return div(a, b)
    if op == "SwiGLU":
        return mul(silu(a), b)
    if op == "GeGLU":
        return mul(gelu_tanh(a), b)
    raise ValueError(f"Unsupported binary SFPU op {op!r}")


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
        if _is_unary_sfpu_node(p):
            chain.append(p)
            cur = p.inputs[0]
            continue
        return None, []


def _coalesce_transpose_to_4d(
    in_shape: Sequence[int],
    perm: Sequence[int],
) -> Tuple[List[int], List[int]]:
    """Coalesce >4D Transpose shape/perm down to <=4D by dropping unit dims and merging adjacent runs."""
    sh = [int(d) for d in in_shape]
    p = [int(a) for a in perm]
    if len(sh) <= 4:
        return sh, p

    # Step 1: drop unit-size axes (moving size-1 axes never changes flat row-major order).
    keep = [i for i, d in enumerate(sh) if d != 1]
    if not keep:
        return [1], [0]
    old_to_new = {old: idx for idx, old in enumerate(keep)}
    sh = [sh[i] for i in keep]
    p = [old_to_new[a] for a in p if a in old_to_new]

    # Step 2: merge adjacent axes (a, a+1) that stay adjacent in output order.
    while len(sh) > 4:
        merged_k = -1
        for k in range(len(p) - 1):
            if p[k + 1] == p[k] + 1:
                merged_k = k
                break
        if merged_k < 0:
            raise NotImplementedError(
                f"AT-Turbo DAG scheduler: cannot coalesce >4D Transpose shape={in_shape} perm={perm} to <=4D"
            )
        a = p[merged_k]
        sh[a] = sh[a] * sh[a + 1]
        del sh[a + 1]
        del p[merged_k + 1]
        p = [ax - 1 if ax > a else ax for ax in p]
    return sh, p


def _lower_slice_params(
    in_shape: Sequence[int],
    attrs: Dict[str, Any],
    in_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, int, int, int]:
    """Lower any contiguous tensor Slice of arbitrary rank/axis to canonical 2-case (dim, start, len, rows, cols)."""
    step = int(attrs.get("step", 1))
    if step != 1:
        raise NotImplementedError(f"AT-Turbo DAG scheduler: non-unit Slice step={step} must be fused")

    if "nchw_dim" in attrs and "h_in" in attrs and "w_in" in attrs and "c_in" in attrs:
        eff_shape = [1, int(attrs["h_in"]), int(attrs["w_in"]), int(attrs["c_in"])]
        nd = int(attrs["nchw_dim"])
        nhwc_map = {0: 0, 1: 3, 2: 1, 3: 2}
        if nd not in nhwc_map:
            raise NotImplementedError(f"AT-Turbo DAG scheduler: invalid nchw_dim={nd}")
        norm_dim = nhwc_map[nd]
    else:
        eff_shape = [int(d) for d in in_shape]
        norm_dim = int(attrs.get("dim", 0)) % len(eff_shape)

    dim_size = eff_shape[norm_dim]
    start = int(attrs.get("start", 0))
    end = int(attrs.get("end", dim_size))
    if start < 0:
        start += dim_size
    if end < 0:
        end += dim_size
    start = max(0, min(dim_size, start))
    end = max(start, min(dim_size, end))

    outer = math.prod(eff_shape[:norm_dim])
    if outer == 1 and norm_dim < len(eff_shape) - 1:
        inner_rows = math.prod(eff_shape[norm_dim + 1 : -1])
        src_cols = eff_shape[-1]
        slice_dim = 0
        slice_src_rows = dim_size * inner_rows
        slice_src_cols = src_cols
        slice_start = start * inner_rows
        slice_len = (end - start) * inner_rows
        if in_hw is not None:
            h_hw, w_hw = in_hw
            if (
                w_hw > 1
                and h_hw * w_hw == slice_src_rows
                and (slice_start % w_hw) == 0
                and (slice_len % w_hw) == 0
            ):
                slice_src_rows = h_hw
                slice_src_cols = w_hw * src_cols
                slice_start //= w_hw
                slice_len //= w_hw
        return slice_dim, slice_start, slice_len, slice_src_rows, slice_src_cols

    inner_cols = math.prod(eff_shape[norm_dim + 1 :])
    slice_dim = 1
    slice_src_rows = outer
    slice_src_cols = dim_size * inner_cols
    slice_start = start * inner_cols
    slice_len = (end - start) * inner_cols
    return slice_dim, slice_start, slice_len, slice_src_rows, slice_src_cols


def _infer_tensor_spatial_hw(
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
) -> Tuple[Dict[str, Tuple[int, int]], Set[str]]:
    """Infer symbolic ``(H, W)`` dimensions for every tensor purely from graph metadata and op attrs.

    Returns ``(hw_map, spatial_tensors)`` where ``spatial_tensors`` tracks tensors with true 2D
    spatial provenance (falling back to ``(M, 1)`` for pure sequence tensors ``[1, M, C]``),
    strictly preserving ``H * W * shape[-1] == numel`` for every tensor.
    """
    hw: Dict[str, Tuple[int, int]] = {}
    spatial: Set[str] = set()

    def _try_set_hw(tname: str, h_v: int, w_v: int) -> bool:
        if tname not in tensor_map or h_v <= 0 or w_v <= 0:
            return False
        m_v, _ = _tensor_rows_cols(tensor_map[tname].shape)
        if h_v * w_v != m_v:
            return False
        hw[tname] = (h_v, w_v)
        spatial.add(tname)
        return True

    meta_hw = graph.metadata.get("tensor_spatial_hw")
    if isinstance(meta_hw, dict):
        for tname, pair in meta_hw.items():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                _try_set_hw(tname, int(pair[0]), int(pair[1]))

    in_nchw = graph.metadata.get("input_nchw_shape")
    if isinstance(in_nchw, (list, tuple)) and len(in_nchw) == 4 and graph.inputs:
        _try_set_hw(graph.inputs[0], int(in_nchw[2]), int(in_nchw[3]))

    out_nchw = graph.metadata.get("output_nchw_shape")
    if isinstance(out_nchw, (list, tuple)) and len(out_nchw) == 4 and graph.outputs:
        _try_set_hw(graph.outputs[0], int(out_nchw[2]), int(out_nchw[3]))

    for n in graph.nodes:
        if n.op_type in ("Im2Col", "Conv2d", "DepthwiseConv2d", "Pool2d", "MaxPool2d", "AvgPool2d", "Resize", "Upsample", "GridSample"):
            if str(n.attrs.get("layout", "NHWC")).upper() == "NCHW" or int(n.attrs.get("n_batch", 1)) > 1:
                continue
            if n.inputs and n.inputs[0] in tensor_map:
                t_in = n.inputs[0]
                if "h_in" in n.attrs and "w_in" in n.attrs:
                    _try_set_hw(t_in, int(n.attrs["h_in"]), int(n.attrs["w_in"]))
                else:
                    sh_in = tensor_map[t_in].shape
                    if len(sh_in) == 4 and sh_in[0] == 1:
                        _try_set_hw(t_in, int(sh_in[1]), int(sh_in[2]))
            if n.outputs and n.outputs[0] in tensor_map:
                t_out = n.outputs[0]
                if "h_out" in n.attrs and "w_out" in n.attrs:
                    _try_set_hw(t_out, int(n.attrs["h_out"]), int(n.attrs["w_out"]))
                    if n.op_type == "GridSample" and len(n.inputs) >= 2 and n.inputs[1] in tensor_map:
                        _try_set_hw(n.inputs[1], int(n.attrs["h_out"]), int(n.attrs["w_out"]))
                else:
                    sh_out = tensor_map[t_out].shape
                    if len(sh_out) == 4 and sh_out[0] == 1:
                        _try_set_hw(t_out, int(sh_out[1]), int(sh_out[2]))
        elif n.op_type == "Slice" and "nchw_dim" in n.attrs and "h_in" in n.attrs and "w_in" in n.attrs:
            h_in, w_in = int(n.attrs["h_in"]), int(n.attrs["w_in"])
            if n.inputs:
                _try_set_hw(n.inputs[0], h_in, w_in)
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
            if n.outputs:
                _try_set_hw(n.outputs[0], h_o, w_o)

    # Tensors directly consumed or produced by 1D token-sequence attention/RoPE ops
    # terminate 2D spatial (H, W) propagation so attention tensors stay flat [S, C].
    seq_only_ops = frozenset({
        "QKNorm", "RoPE", "ScaledDotProductAttn", "CrossAttn",
    })
    seq_boundary: Set[str] = set()
    for n in graph.nodes:
        if n.op_type in seq_only_ops:
            seq_boundary.update(n.inputs)
            seq_boundary.update(n.outputs)

    # Fixed-point forward & backward propagation across shape-preserving ops.
    # LayerNorm/RMSNorm preserve (H, W) between input and output so run_norm_tier3 sees uniform
    # row strides on PatchEmbed -> Norm boundaries, while attention/RoPE ops stay flat [S, C].
    shape_preserving = frozenset({
        "Linear", "LayerNorm", "RMSNorm", "AdaRMSNorm",
        "GELU", "SiLU", "ReLU", "LeakyReLU", "HardSwish", "Sigmoid",
        "Abs", "Neg", "Clamp", "Scale", "AddConst", "Softmax",
        "Rcp", "Rsqrt", "Exp", "Log", "Pow", "Tanh", "Sin", "Cos", "Erf",
        "Add", "Sub", "Mul", "Div", "SwiGLU", "GeGLU", "Concat",
    })
    changed = True
    while changed:
        changed = False
        for n in graph.nodes:
            if n.op_type == "Slice" and "nchw_dim" not in n.attrs and n.inputs and n.outputs:
                in_t, out_t = n.inputs[0], n.outputs[0]
                if (
                    in_t in hw
                    and in_t in spatial
                    and in_t not in seq_boundary
                    and out_t not in hw
                    and out_t not in seq_boundary
                    and out_t in tensor_map
                ):
                    m_in, _ = _tensor_rows_cols(tensor_map[in_t].shape)
                    m_out, _ = _tensor_rows_cols(tensor_map[out_t].shape)
                    if m_out == m_in:
                        hw[out_t] = hw[in_t]
                        spatial.add(out_t)
                        changed = True
                    elif hw[in_t][1] > 1 and (m_out % hw[in_t][1]) == 0 and m_out > 0:
                        hw[out_t] = (m_out // hw[in_t][1], hw[in_t][1])
                        spatial.add(out_t)
                        changed = True
                continue
            if n.op_type not in shape_preserving:
                continue
            if n.op_type == "Concat":
                out_sh = tensor_map[n.outputs[0]].shape
                ax = int(n.attrs.get("axis", -1))
                if ax not in (-1, len(out_sh) - 1):
                    continue
            out_t = n.outputs[0]
            m_out, _ = _tensor_rows_cols(tensor_map[out_t].shape)
            if out_t not in hw and out_t not in seq_boundary:
                for inp in n.inputs:
                    if inp in hw and inp not in seq_boundary and hw[inp][0] * hw[inp][1] == m_out:
                        hw[out_t] = hw[inp]
                        if inp in spatial:
                            spatial.add(out_t)
                        changed = True
                        break
            if out_t in hw and out_t not in seq_boundary:
                for inp in n.inputs:
                    if inp not in hw and inp not in seq_boundary and inp in tensor_map:
                        m_in, _ = _tensor_rows_cols(tensor_map[inp].shape)
                        if hw[out_t][0] * hw[out_t][1] == m_in:
                            hw[inp] = hw[out_t]
                            if out_t in spatial:
                                spatial.add(inp)
                            changed = True

    for tname, td in tensor_map.items():
        if tname not in hw:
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
    tensor_map: Optional[Dict[str, TensorDesc]] = None,
    orig_inputs_by_id: Optional[Dict[str, List[str]]] = None,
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
            other_idx = 1 if add_n.inputs[0] == out_tensor else 0
            other = add_n.inputs[other_idx]
            other_p = prod_of.get(other)
            shape_ok = True
            if tensor_map is not None:
                orig_inps = orig_inputs_by_id.get(add_n.op_id, add_n.inputs) if orig_inputs_by_id else add_n.inputs
                orig_other = orig_inps[other_idx]
                out_td = tensor_map[out_tensor]
                other_td = tensor_map[orig_other]
                add_out_td = tensor_map[add_n.outputs[0]]
                shape_ok = (
                    out_td.numel() == other_td.numel()
                    and out_td.numel() == add_out_td.numel()
                    and _tensor_rows_cols(out_td.shape) == _tensor_rows_cols(other_td.shape)
                )
            if (
                shape_ok
                and other != out_tensor
                and (other_p is None or node_order[other_p.op_id] < earliest_order)
            ):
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


def _emit_scale_steps(
    source_op_ids: List[str],
    src_t: str,
    out_t: str,
    alpha: float,
    tensor_map: Dict[str, TensorDesc],
    orig_in_shape: Optional[List[int]] = None,
) -> List[_RawStep]:
    """Lower a standalone real scalar multiply into GATED_ACT(SCALE / NEG)."""
    _ = tensor_map
    if abs(alpha + 1.0) < 1e-12:
        return [
            _RawStep(
                op_kind="GATED_ACT",
                source_op_ids=source_op_ids,
                input_tensor=src_t,
                src1_tensor=src_t,
                output_tensor=out_t,
                gated_mode="NEG",
                in_logical_shape=orig_in_shape,
            )
        ]
    return [
        _RawStep(
            op_kind="GATED_ACT",
            source_op_ids=source_op_ids,
            input_tensor=src_t,
            src1_tensor=src_t,
            output_tensor=out_t,
            gated_mode="SCALE",
            scalar_const=float(alpha),
            in_logical_shape=orig_in_shape,
        )
    ]


def _emit_broadcast_steps(
    node: OpNode,
    tensor_map: Dict[str, TensorDesc],
    orig_in_shape: Optional[List[int]] = None,
) -> List[_RawStep]:
    """Lower standalone 1-input Broadcast into identity copy, CONCAT_M doubling, or RESIZE expansion(s)."""
    if len(node.inputs) != 1:
        raise NotImplementedError(
            f"AT-Turbo DAG scheduler: constant/0-input Broadcast ({node.op_id}) must be registered in const_tensor_params"
        )
    src_t = node.inputs[0]
    out_t = node.outputs[0]
    in_sh = list(orig_in_shape) if orig_in_shape is not None else list(tensor_map[src_t].shape)
    out_sh = list(tensor_map[out_t].shape)
    in_numel = math.prod(in_sh)
    out_numel = math.prod(out_sh)

    if in_numel == out_numel:
        return [
            _RawStep(
                op_kind="GATED_ACT",
                source_op_ids=[node.op_id],
                input_tensor=src_t,
                src1_tensor=src_t,
                output_tensor=out_t,
                gated_mode="NONE",
                in_logical_shape=in_sh,
            )
        ]

    # Left-pad input shape with 1s to match output rank and group contiguous expanded axes.
    rank = max(len(in_sh), len(out_sh))
    in_pad = [1] * (rank - len(in_sh)) + in_sh
    out_pad = [1] * (rank - len(out_sh)) + out_sh
    exp_runs: List[Tuple[int, int]] = []
    d = 0
    while d < rank:
        if in_pad[d] == 1 and out_pad[d] > 1:
            start = d
            while d < rank and in_pad[d] == 1 and out_pad[d] > 1:
                d += 1
            exp_runs.append((start, d))
        elif in_pad[d] == out_pad[d]:
            d += 1
        else:
            raise NotImplementedError(
                f"AT-Turbo DAG scheduler: incompatible Broadcast {in_sh} -> {out_sh} ({node.op_id})"
            )

    if not exp_runs:
        return [
            _RawStep(
                op_kind="GATED_ACT",
                source_op_ids=[node.op_id],
                input_tensor=src_t,
                src1_tensor=src_t,
                output_tensor=out_t,
                gated_mode="NONE",
                in_logical_shape=in_sh,
            )
        ]

    out_steps: List[_RawStep] = []
    cur_t = src_t
    cur_sh = list(in_pad)
    bcast_tmp_idx = 0
    for idx, (a0, a1) in enumerate(exp_runs):
        is_last = idx == len(exp_runs) - 1
        outer = math.prod(cur_sh[:a0])
        rep = math.prod(out_pad[a0:a1])
        inner = math.prod(cur_sh[a1:])
        nxt_sh = list(cur_sh)
        for k in range(a0, a1):
            nxt_sh[k] = out_pad[k]
        nxt_t = out_t if is_last else f"{node.op_id}_bcast_{idx}"
        if not is_last:
            tensor_map[nxt_t] = TensorDesc(nxt_t, list(nxt_sh), tensor_map[out_t].dtype)

        inner_rows = math.prod(cur_sh[a1:-1]) if a1 < rank else 1
        c_last = cur_sh[-1]
        # When repeating a multi-row block along the leading axis (e.g. [1, S, C] -> [B, S, C]),
        # use O(log2(rep)) CONCAT_M doubling to preserve compact [M, C] row_stride without wide c_in.
        if outer == 1 and a1 < rank and inner_rows > 1:
            powers: List[Tuple[int, str]] = [(1, cur_t)]
            cur_mult = 1
            while cur_mult * 2 <= rep:
                prev_m, prev_t = powers[-1]
                dbl_m = prev_m * 2
                is_exact_final = is_last and (dbl_m == rep)
                dst_p = nxt_t if is_exact_final else f"{node.op_id}_bc_p{bcast_tmp_idx}"
                bcast_tmp_idx += 1
                if not is_exact_final:
                    p_sh = list(cur_sh)
                    p_sh[a1 - 1] = dbl_m * inner_rows if a1 == rank - 1 else p_sh[a1 - 1]
                    tensor_map[dst_p] = TensorDesc(dst_p, [dbl_m * inner_rows, c_last], tensor_map[out_t].dtype)
                out_steps.append(
                    _RawStep(
                        op_kind="GATED_ACT",
                        source_op_ids=[node.op_id] if is_exact_final else [],
                        input_tensor=prev_t,
                        src1_tensor=prev_t,
                        output_tensor=dst_p,
                        gated_mode="CONCAT_M",
                        src1_rows=prev_m * inner_rows,
                        src1_cols=c_last,
                    )
                )
                powers.append((dbl_m, dst_p))
                cur_mult = dbl_m
            if cur_mult < rep:
                rem = rep
                parts: List[Tuple[int, str]] = []
                for pm, pt in reversed(powers):
                    if pm <= rem:
                        parts.append((pm, pt))
                        rem -= pm
                acc_m, acc_t = parts[0]
                for pi, (pm, pt) in enumerate(parts[1:]):
                    is_final_comb = is_last and (pi == len(parts) - 2)
                    acc_m_new = acc_m + pm
                    dst_c = nxt_t if is_final_comb else f"{node.op_id}_bc_c{bcast_tmp_idx}"
                    bcast_tmp_idx += 1
                    if not is_final_comb:
                        tensor_map[dst_c] = TensorDesc(dst_c, [acc_m_new * inner_rows, c_last], tensor_map[out_t].dtype)
                    out_steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[node.op_id] if is_final_comb else [],
                            input_tensor=acc_t,
                            src1_tensor=pt,
                            output_tensor=dst_c,
                            gated_mode="CONCAT_M",
                            src1_rows=pm * inner_rows,
                            src1_cols=c_last,
                        )
                    )
                    acc_m, acc_t = acc_m_new, dst_c
            cur_t = nxt_t
            cur_sh = nxt_sh
            continue

        # Row-aligned nearest-neighbor repeat: [outer, 1, inner] -> [outer * rep, 1, inner]
        # keeps w_in == w_out == 1 so Tier-3 DRAM row geometry matches [M, C] identically.
        if outer == 1:
            h_in_r, w_in_r, h_out_r, w_out_r = 1, 1, rep, 1
        elif a1 < rank:
            h_in_r, w_in_r, h_out_r, w_out_r = outer, 1, outer * rep, 1
        else:
            h_in_r, w_in_r, h_out_r, w_out_r = outer, 1, outer, rep
        out_steps.append(
            _RawStep(
                op_kind="RESIZE",
                source_op_ids=[node.op_id] if is_last else [],
                input_tensor=cur_t,
                output_tensor=nxt_t,
                gated_mode="NEAREST",
                attn_scale=0.0,
                norm_eps=0.0,
                im2col_attrs={
                    "h_in": h_in_r, "w_in": w_in_r, "c_in": inner,
                    "h_out": h_out_r, "w_out": w_out_r,
                },
            )
        )
        cur_t = nxt_t
        cur_sh = nxt_sh
    return out_steps


def _pick_reduce_chunk(length: int) -> int:
    """Pick a uint8-safe pooling window <= 255 for multi-stage reduction."""
    for cand in range(min(255, length), 1, -1):
        if length % cand == 0:
            return cand
    return 128


def _emit_reduce_steps(
    node: OpNode,
    tensor_map: Dict[str, TensorDesc],
    orig_in_shape: Optional[List[int]] = None,
    tier3_mode: bool = False,
) -> List[_RawStep]:
    """Lower ReduceMean, ReduceSum, and ReduceMax into uint8-safe POOL2D or outer-slice ADD stage(s)."""
    src_t = node.inputs[0]
    out_t = node.outputs[0]
    in_sh = list(orig_in_shape) if orig_in_shape is not None else list(tensor_map[src_t].shape)
    rank = len(in_sh)
    raw_axes = node.attrs.get("axes")
    if raw_axes is None:
        axes = list(range(rank))
    else:
        axes = sorted({int(a) % rank for a in raw_axes})

    # Group contiguous non-trivial reduced axes so multi-axis reductions chain cleanly.
    axis_runs: List[Tuple[int, int]] = []
    for ax in axes:
        if in_sh[ax] <= 1:
            continue
        if axis_runs and axis_runs[-1][1] == ax:
            axis_runs[-1] = (axis_runs[-1][0], ax + 1)
        else:
            axis_runs.append((ax, ax + 1))

    if not axis_runs:
        return [
            _RawStep(
                op_kind="GATED_ACT",
                source_op_ids=[node.op_id],
                input_tensor=src_t,
                src1_tensor=src_t,
                output_tensor=out_t,
                gated_mode="NONE",
                in_logical_shape=in_sh,
            )
        ]

    is_mean = node.op_type == "ReduceMean"
    pool_mode = "MAX" if node.op_type == "ReduceMax" else "AVG"
    total_reduce = 1
    for a0, a1 in axis_runs:
        for d in in_sh[a0:a1]:
            total_reduce *= d

    out_steps: List[_RawStep] = []
    cur_t = src_t
    cur_sh = list(in_sh)
    stage_idx = 0

    for run_i, (a0, a1) in enumerate(axis_runs):
        is_last_run = run_i == len(axis_runs) - 1
        outer = math.prod(cur_sh[:a0])
        cur_r = math.prod(cur_sh[a0:a1])
        inner = math.prod(cur_sh[a1:])

        # When reducing a leading axis over a large multi-row inner block (e.g. [R, M, C] -> [M, C]),
        # slice the R contiguous row chunks and sum pairwise via GATED_ACT(ADD) to avoid wide c_in.
        if (
            outer == 1
            and inner > 4096
            and a1 < len(cur_sh) - 1
            and node.op_type in ("ReduceSum", "ReduceMean")
        ):
            inner_rows = math.prod(cur_sh[a1:-1])
            c_last = cur_sh[-1]
            chunk_ts: List[str] = []
            for r_idx in range(cur_r):
                ct = f"{node.op_id}_rsl_{stage_idx}"
                stage_idx += 1
                tensor_map[ct] = TensorDesc(ct, [inner_rows, c_last], tensor_map[out_t].dtype)
                out_steps.append(
                    _RawStep(
                        op_kind="SLICE",
                        source_op_ids=[],
                        input_tensor=cur_t,
                        output_tensor=ct,
                        slice_dim=0,
                        slice_start=r_idx * inner_rows,
                        slice_len=inner_rows,
                        slice_src_rows=cur_r * inner_rows,
                        slice_src_cols=c_last,
                    )
                )
                chunk_ts.append(ct)
            nxt_sh = list(cur_sh)
            for k in range(a0, a1):
                nxt_sh[k] = 1
            needs_final_scale = is_mean and is_last_run
            red_dst = f"{node.op_id}_rsum_{stage_idx}" if (needs_final_scale or not is_last_run) else out_t
            if red_dst != out_t:
                stage_idx += 1
                tensor_map[red_dst] = TensorDesc(red_dst, list(nxt_sh), tensor_map[out_t].dtype)
            # Balanced pairwise reduction tree over chunk_ts.
            level = list(chunk_ts)
            while len(level) > 1:
                next_level: List[str] = []
                for pi in range(0, len(level), 2):
                    if pi + 1 >= len(level):
                        next_level.append(level[pi])
                        continue
                    is_root_add = (len(level) == 2)
                    dst_a = red_dst if is_root_add else f"{node.op_id}_radd_{stage_idx}"
                    if not is_root_add:
                        stage_idx += 1
                        tensor_map[dst_a] = TensorDesc(dst_a, [inner_rows, c_last], tensor_map[out_t].dtype)
                    out_steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[node.op_id] if (is_root_add and is_last_run and not needs_final_scale) else [],
                            input_tensor=level[pi],
                            src1_tensor=level[pi + 1],
                            output_tensor=dst_a,
                            gated_mode="ADD",
                            src1_rows=inner_rows,
                            src1_cols=c_last,
                        )
                    )
                    next_level.append(dst_a)
                level = next_level
            if needs_final_scale:
                out_steps.append(
                    _RawStep(
                        op_kind="GATED_ACT",
                        source_op_ids=[node.op_id],
                        input_tensor=red_dst,
                        src1_tensor=red_dst,
                        output_tensor=out_t,
                        gated_mode="SCALE",
                        scalar_const=1.0 / float(total_reduce),
                    )
                )
                cur_t = out_t
            else:
                cur_t = red_dst
            cur_sh = nxt_sh
            continue

        while cur_r > 255:
            chunk = _pick_reduce_chunk(cur_r)
            next_r = (cur_r + chunk - 1) // chunk
            tmp_t = f"{node.op_id}_red_{stage_idx}"
            stage_idx += 1
            tensor_map[tmp_t] = TensorDesc(tmp_t, [1, outer * next_r, inner], tensor_map[out_t].dtype)
            out_steps.append(
                _RawStep(
                    op_kind="POOL2D",
                    source_op_ids=[],
                    input_tensor=cur_t,
                    output_tensor=tmp_t,
                    gated_mode=pool_mode,
                    attn_scale=1.0,
                    im2col_attrs={
                        "h_in": outer, "w_in": cur_r, "c_in": inner,
                        "h_out": outer, "w_out": next_r,
                        "kh": 1, "kw": chunk, "stride_h": 1, "stride_w": chunk,
                        "pad_h": 0, "pad_w": 0,
                    },
                )
            )
            cur_t = tmp_t
            cur_r = next_r

        nxt_sh = list(cur_sh)
        for k in range(a0, a1):
            nxt_sh[k] = 1
        out_rows, out_cols = _tensor_rows_cols(tensor_map[out_t].shape)
        needs_repack = bool(tier3_mode and is_last_run and (outer != out_rows or inner != out_cols))
        nxt_t = (
            f"{node.op_id}_red_{stage_idx}"
            if (not is_last_run or needs_repack)
            else out_t
        )
        if nxt_t != out_t:
            stage_idx += 1
            nxt_desc_sh = [outer, inner] if needs_repack else list(nxt_sh)
            tensor_map[nxt_t] = TensorDesc(nxt_t, nxt_desc_sh, tensor_map[out_t].dtype)
        inv_scale = (1.0 / float(total_reduce)) if (is_mean and is_last_run) else 1.0
        out_steps.append(
            _RawStep(
                op_kind="POOL2D",
                source_op_ids=[node.op_id] if (is_last_run and not needs_repack) else [],
                input_tensor=cur_t,
                output_tensor=nxt_t,
                gated_mode=pool_mode,
                attn_scale=inv_scale,
                im2col_attrs={
                    "h_in": outer, "w_in": cur_r, "c_in": inner,
                    "h_out": outer, "w_out": 1,
                    "kh": 1, "kw": cur_r, "stride_h": 1, "stride_w": cur_r,
                    "pad_h": 0, "pad_w": 0,
                },
            )
        )
        if needs_repack:
            out_steps.append(
                _RawStep(
                    op_kind="TRANSPOSE",
                    source_op_ids=[node.op_id],
                    input_tensor=nxt_t,
                    output_tensor=out_t,
                    transpose_perm=[0, 1],
                    transpose_in_shape=[outer, inner],
                    in_logical_shape=[outer, inner],
                )
            )
            cur_t = out_t
        else:
            cur_t = nxt_t
        cur_sh = nxt_sh

    return out_steps


def _encode_nd_row_broadcast(
    out_sh: Sequence[int],
    b_sh: Sequence[int],
) -> Tuple[int, List[int], List[int]]:
    """Compress arbitrary NumPy row-axis broadcasting into a <=4D (dims, flags) descriptor.

    Returns ``(1, dims4, flags4)`` when any row axis (excluding the last axis) broadcasts
    and fits in <= 4 compressed dimensions; otherwise ``(0, [], [])``.
    """
    if len(out_sh) <= 1:
        return 0, [], []
    rank = len(out_sh)
    pb = ([1] * max(0, rank - len(b_sh))) + list(b_sh)[-rank:]
    out_r = [int(d) for d in out_sh[:-1]]
    b_r = [int(d) for d in pb[:-1]]
    if out_r == b_r:
        return 0, [], []
    runs: List[Tuple[int, int]] = []
    has_bcast = False
    for od, bd in zip(out_r, b_r):
        if od <= 1:
            continue
        is_bc = 1 if (bd == 1 and od > 1) else 0
        if is_bc:
            has_bcast = True
        if runs and runs[-1][1] == is_bc:
            runs[-1] = (runs[-1][0] * od, is_bc)
        else:
            runs.append((od, is_bc))
    if not has_bcast or len(runs) > 4:
        return 0, [], []
    pad_n = 4 - len(runs)
    dims4 = ([1] * pad_n) + [d for d, _ in runs]
    flags4 = ([0] * pad_n) + [f for _, f in runs]
    return 1, dims4, flags4


def _lower_dag_to_steps(
    graph: ATGraph,
    tensor_map: Dict[str, TensorDesc],
    tier3_mode: bool = False,
    tensor_hw: Optional[Dict[str, Tuple[int, int]]] = None,
    const_tensor_params: Optional[Dict[str, str]] = None,
) -> List[_RawStep]:
    """Fuse opportunistic Linear/Conv chains while preserving arbitrary DAG branches."""
    graph_outputs = set(graph.outputs)

    # Save original un-aliased input tensor names per op_id so downstream shape queries
    # (Slice, Transpose, Concat, GridSample, BatchedMatMul, Linear, binary ops) inspect
    # logical shapes BEFORE zero-copy alias resolution.
    orig_inputs_by_id: Dict[str, List[str]] = {n.op_id: list(n.inputs) for n in graph.nodes}

    # Zero-copy alias elimination for internal Reshape & shape-preserving Broadcast nodes,
    # plus static constant tensor registration for 0-input Broadcast(is_const=True).
    alias_of: Dict[str, str] = {}
    alias_skip_ids: Set[str] = set()
    alias_op_sources: List[Tuple[str, str]] = []
    const_op_sources: List[Tuple[str, str]] = []
    if const_tensor_params is None:
        const_tensor_params = {}

    def _resolve_alias(tname: str) -> str:
        cur = tname
        while cur in alias_of:
            cur = alias_of[cur]
        return cur

    def _orig_in_shape(node: OpNode, idx: int) -> List[int]:
        orig_inps = orig_inputs_by_id.get(node.op_id, node.inputs)
        t_orig = orig_inps[idx]
        if t_orig in tensor_map:
            return list(tensor_map[t_orig].shape)
        return list(tensor_map[node.inputs[idx]].shape)

    for n in graph.nodes:
        if n.op_type == "Broadcast" and len(n.inputs) == 0 and "const" in n.params:
            dst_t = n.outputs[0]
            if dst_t not in graph_outputs:
                const_tensor_params[dst_t] = n.params["const"]
                alias_skip_ids.add(n.op_id)
                const_op_sources.append((n.op_id, dst_t))
            continue
        if n.op_type == "Reshape" and len(n.inputs) == 1:
            src_r = _resolve_alias(n.inputs[0])
            dst_t = n.outputs[0]
            if dst_t not in graph_outputs and src_r in tensor_map and dst_t in tensor_map:
                # In Tier-3 8-channel row-striped GDDR6, changing (rows, cols) alters stripe
                # geometry and requires a concrete row-repacking step rather than zero-copy aliasing.
                same_rc = (
                    (not tier3_mode)
                    or (_tensor_rows_cols(tensor_map[src_r].shape) == _tensor_rows_cols(tensor_map[dst_t].shape))
                )
                if same_rc:
                    alias_of[dst_t] = src_r
                    alias_skip_ids.add(n.op_id)
                    alias_op_sources.append((n.op_id, src_r))
            continue
        if n.op_type == "Broadcast" and len(n.inputs) == 1:
            src_r = _resolve_alias(n.inputs[0])
            dst_t = n.outputs[0]
            if (
                dst_t not in graph_outputs
                and src_r in tensor_map
                and dst_t in tensor_map
                and tensor_map[src_r].shape == tensor_map[dst_t].shape
            ):
                alias_of[dst_t] = src_r
                alias_skip_ids.add(n.op_id)
                alias_op_sources.append((n.op_id, src_r))

    if alias_of or alias_skip_ids:
        work_nodes = [
            OpNode(
                op_id=n.op_id,
                op_type=n.op_type,
                inputs=[_resolve_alias(inp) for inp in n.inputs],
                outputs=list(n.outputs),
                attrs=n.attrs,
                params=n.params,
                precision_hint=n.precision_hint,
            )
            for n in graph.nodes
            if n.op_id not in alias_skip_ids
        ]
        work_graph = ATGraph(
            model_name=graph.model_name,
            batch_size=graph.batch_size,
            inputs=graph.inputs,
            outputs=graph.outputs,
            tensors=graph.tensors,
            nodes=work_nodes,
            folded_transforms=graph.folded_transforms,
            metadata=graph.metadata,
        )
    else:
        work_nodes = graph.nodes
        work_graph = graph

    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    prod_of: Dict[str, OpNode] = {}
    for n in work_nodes:
        for o in n.outputs:
            prod_of[o] = n
        for inp in n.inputs:
            consumers[inp].append(n)

    # Detect 4-way 2x2 strided-2 Slice + Concat patterns -> FOCUS_S2D.
    focus_by_root, focus_skip_ids = _detect_focus_s2d_groups(
        work_graph, tensor_map, prod_of, consumers, graph_outputs
    )

    # General dual-DST gated binary DAG fusion: fold F(unary_chain_a(Linear(x, W_a)),
    # unary_chain_b(Linear(x, W_b))) + post_chain + residual into one dual-DST SFPU step.
    node_order = {n.op_id: idx for idx, n in enumerate(work_nodes)}
    fused_gu_gate_ids: Dict[str, Tuple[OpNode, OpNode, List[OpNode], str, Optional[Dict[str, object]], str, Optional[str]]] = {}
    fused_gu_skip_ids = set()
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    for n in work_nodes:
        if n.op_id in focus_skip_ids or n.op_id in focus_by_root:
            continue
        if _is_binary_sfpu_node(n):
            sh_a = _orig_in_shape(n, 0)
            sh_b = _orig_in_shape(n, 1)
            if sh_a != sh_b or sh_a != list(tensor_map[n.outputs[0]].shape):
                continue
            pg, chain_g = _walk_back_to_linear(n.inputs[0], prod_of, consumers, graph_outputs)
            pu, chain_u = _walk_back_to_linear(n.inputs[1], prod_of, consumers, graph_outputs)
            if (
                pg is not None and pu is not None
                and pg.op_id != pu.op_id
                and pg.op_id not in fused_gu_gate_ids and pg.op_id not in fused_gu_skip_ids
                and pu.op_id not in fused_gu_gate_ids and pu.op_id not in fused_gu_skip_ids
                and pg.inputs[0] == pu.inputs[0]
                and _orig_in_shape(pg, 0) == _orig_in_shape(pu, 0)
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
                comb = _apply_binary_to_sfpu_expr(n, eg, eu)

                out_t = n.outputs[0]
                post_nodes: List[OpNode] = []
                if not tier3_mode:
                    while out_t not in graph_outputs:
                        cons = consumers.get(out_t, [])
                        if len(cons) == 1 and _is_unary_sfpu_node(cons[0]):
                            pn = cons[0]
                            comb = _apply_unary_to_sfpu_expr(pn, comb)
                            post_nodes.append(pn)
                            out_t = pn.outputs[0]
                        else:
                            break

                # Keep canonical SWIGLU_GU / GEGLU_GU when exact standard pattern (zero extra TRISC1 bytes).
                if n.op_type == "SwiGLU" and not chain_g and not chain_u and not post_nodes:
                    act_name, dag_dict = "SWIGLU_GU", None
                elif n.op_type == "GeGLU" and not chain_g and not chain_u and not post_nodes:
                    act_name, dag_dict = "GEGLU_GU", None
                else:
                    if tier3_mode:
                        continue
                    act_name, dag_dict = "CUSTOM_DUAL_DAG", expr_to_dict(comb)

                res_t: Optional[str] = None
                res_node: Optional[OpNode] = None
                if out_t not in graph_outputs:
                    cons = consumers.get(out_t, [])
                    if len(cons) == 1 and cons[0].op_type == "Add":
                        add_n = cons[0]
                        other_idx = 1 if add_n.inputs[0] == out_t else 0
                        other = add_n.inputs[other_idx]
                        other_p = prod_of.get(other)
                        other_sh = _orig_in_shape(add_n, other_idx)
                        out_sh_cur = tensor_map[out_t].shape
                        add_out_sh = tensor_map[add_n.outputs[0]].shape
                        same_res_shape = (
                            math.prod(other_sh) == math.prod(out_sh_cur)
                            and math.prod(other_sh) == math.prod(add_out_sh)
                            and _tensor_rows_cols(other_sh) == _tensor_rows_cols(out_sh_cur)
                        )
                        if (
                            same_res_shape
                            and other != out_t
                            and (other_p is None or node_order[other_p.op_id] < node_order[pg.op_id])
                        ):
                            res_t = other
                            res_node = add_n
                            out_t = add_n.outputs[0]

                all_extra = list(chain_g) + [pu] + list(chain_u) + [n] + post_nodes + ([res_node] if res_node else [])
                fused_gu_gate_ids[pg.op_id] = (pg, pu, all_extra, act_name, dag_dict, out_t, res_t)
                for ex in all_extra:
                    fused_gu_skip_ids.add(ex.op_id)

    consumed_ids: Set[str] = set()
    tail_blocked_ids: Set[str] = fused_gu_skip_ids | focus_skip_ids | set(fused_gu_gate_ids.keys()) | set(focus_by_root.keys())
    steps: List[_RawStep] = []

    for n in work_nodes:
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

        # 0b. Non-aliased Reshape (graph output or Tier-3 row/col stripe-geometry change).
        if n.op_type == "Reshape":
            consumed_ids.add(n.op_id)
            out_t = n.outputs[0]
            src_rows, src_cols = _tensor_rows_cols(tensor_map[n.inputs[0]].shape)
            dst_rows, dst_cols = _tensor_rows_cols(tensor_map[out_t].shape)
            if src_rows == dst_rows and src_cols == dst_cols:
                steps.append(
                    _RawStep(
                        op_kind="SLICE",
                        source_op_ids=[n.op_id],
                        input_tensor=n.inputs[0],
                        output_tensor=out_t,
                        slice_dim=1,
                        slice_start=0,
                        slice_len=dst_cols,
                        slice_src_rows=dst_rows,
                        slice_src_cols=dst_cols,
                        in_logical_shape=_orig_in_shape(n, 0),
                    )
                )
            else:
                steps.append(
                    _RawStep(
                        op_kind="TRANSPOSE",
                        source_op_ids=[n.op_id],
                        input_tensor=n.inputs[0],
                        output_tensor=out_t,
                        transpose_perm=[0, 1, 2, 3],
                        transpose_in_shape=[1, 1, src_rows, src_cols],
                        in_logical_shape=[1, 1, src_rows, src_cols],
                    )
                )
            continue

        # 0c. General contiguous Slice -> SLICE.
        if n.op_type == "Slice":
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            in_hw = tensor_hw.get(n.inputs[0]) if tensor_hw is not None else None
            s_dim, s_start, s_len, s_rows, s_cols = _lower_slice_params(orig_sh, n.attrs, in_hw=in_hw)
            steps.append(
                _RawStep(
                    op_kind="SLICE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    slice_dim=s_dim,
                    slice_start=s_start,
                    slice_len=s_len,
                    slice_src_rows=s_rows,
                    slice_src_cols=s_cols,
                    in_logical_shape=orig_sh,
                )
            )
            continue

        # 0d. General Transpose -> TRANSPOSE (coalesced to <=4D if >4D).
        if n.op_type == "Transpose":
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            sh_4d, perm_4d = _coalesce_transpose_to_4d(orig_sh, n.attrs["perm"])
            steps.append(
                _RawStep(
                    op_kind="TRANSPOSE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    transpose_perm=perm_4d,
                    transpose_in_shape=sh_4d,
                    in_logical_shape=orig_sh,
                )
            )
            continue

        # 1. LayerNorm / RMSNorm: fuse into Linear if affine-folded single-consumer Linear; else standalone NORM.
        if n.op_type in ("LayerNorm", "RMSNorm"):
            orig_sh = _orig_in_shape(n, 0)
            norm_out = n.outputs[0]
            norm_cons = consumers.get(norm_out, [])
            norm_kind = "LAYERNORM" if n.op_type == "LayerNorm" else "RMSNORM"
            eps = float(n.attrs.get("eps", 1e-5))
            w_param = n.params.get("weight")
            b_param = n.params.get("bias")
            has_affine = (w_param is not None) or (b_param is not None)
            if (
                (not has_affine)
                and bool(n.attrs.get("affine_folded", False))
                and len(norm_cons) == 1
                and norm_cons[0].op_type == "Linear"
                and norm_cons[0].op_id not in fused_gu_gate_ids
                and norm_out not in graph_outputs
                and _orig_in_shape(norm_cons[0], 0)[-1] == orig_sh[-1]
            ):
                lin = norm_cons[0]
                consumed_ids.add(n.op_id)
                consumed_ids.add(lin.op_id)
                steps.append(_fuse_linear_tail(
                    lin, n.inputs[0], [n.op_id, lin.op_id], norm_kind, eps,
                    consumers, graph_outputs, consumed_ids, prod_of, node_order,
                    allow_custom_sfpu=(not tier3_mode),
                    blocked_ids=tail_blocked_ids,
                    tensor_map=tensor_map,
                    orig_inputs_by_id=orig_inputs_by_id,
                    in_logical_shape=orig_sh,
                ))
            else:
                consumed_ids.add(n.op_id)
                only_linears = (
                    (not has_affine)
                    and (norm_out not in graph_outputs)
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
                        aux_param=w_param,
                        aux_param2=b_param,
                        head_dim=0,
                        in_logical_shape=orig_sh,
                    )
                )
            continue

        # 1b. QKNorm -> per-head RMSNORM with optional weight parameter.
        if n.op_type == "QKNorm":
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            _, qk_cols = _tensor_rows_cols(orig_sh)
            dh = int(n.attrs["head_dim"])
            n_heads = int(n.attrs.get("num_heads", qk_cols // max(1, dh)))
            steps.append(
                _RawStep(
                    op_kind="NORM",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    pre_norm="RMSNORM",
                    norm_eps=float(n.attrs.get("eps", 1e-5)),
                    num_q_heads=n_heads,
                    head_dim=dh,
                    aux_param=n.params.get("weight"),
                    in_logical_shape=orig_sh,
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
                    in_logical_shape=_orig_in_shape(pg, 0),
                )
            )
            continue

        # 2b. Standalone Linear (+ optional Act/SFPU DAG + optional Residual Add).
        if n.op_type == "Linear":
            consumed_ids.add(n.op_id)
            steps.append(_fuse_linear_tail(
                n, n.inputs[0], [n.op_id], "NONE", 1e-5,
                consumers, graph_outputs, consumed_ids, prod_of, node_order,
                allow_custom_sfpu=(not tier3_mode),
                blocked_ids=tail_blocked_ids,
                tensor_map=tensor_map,
                orig_inputs_by_id=orig_inputs_by_id,
                in_logical_shape=_orig_in_shape(n, 0),
            ))
            continue

        # 3. RoPE (both legacy theta and precomputed cos/sin table styles: HALF_SPLIT / ROTATE_HALF)
        if n.op_type == "RoPE":
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            has_tables = bool(n.attrs.get("has_tables", False)) or ("cos" in n.params and "sin" in n.params)
            if has_tables:
                r_style = str(n.attrs.get("rope_style", "HALF_SPLIT")).upper()
                a_param = n.params.get("cos")
                a_param2 = n.params.get("sin")
            else:
                r_style = "THETA"
                a_param = None
                a_param2 = None
            steps.append(
                _RawStep(
                    op_kind="ROPE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    num_q_heads=int(n.attrs["num_heads"]),
                    head_dim=int(n.attrs["head_dim"]),
                    rope_theta=float(n.attrs.get("theta", 10000.0)),
                    rope_style=r_style,
                    aux_param=a_param,
                    aux_param2=a_param2,
                    in_logical_shape=orig_sh,
                )
            )
            continue

        # 4. ScaledDotProductAttn / CrossAttn (Head-aligned 2D Local-SRAM or FPU FlashAttention)
        if n.op_type in ("ScaledDotProductAttn", "CrossAttn"):
            consumed_ids.add(n.op_id)
            q_sh = _orig_in_shape(n, 0)
            k_sh = _orig_in_shape(n, 1)
            v_sh = _orig_in_shape(n, 2)
            hq = int(n.attrs["num_q_heads"])
            hkv = int(n.attrs.get("num_kv_heads", hq))
            _, q_cols = _tensor_rows_cols(q_sh)
            seq_kv, k_cols = _tensor_rows_cols(k_sh)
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
                    src1_rows=seq_kv,
                    src1_cols=k_cols,
                    in_logical_shape=q_sh,
                    src1_logical_shape=k_sh,
                    src2_logical_shape=v_sh,
                )
            )
            continue

        # 4b. General BatchedMatMul (3-TRISC Tensix FPU dynamic [B, H_a, M, K] @ [B, H_b, K, N])
        if n.op_type == "BatchedMatMul":
            consumed_ids.add(n.op_id)
            a_sh = _orig_in_shape(n, 0)
            b_sh = _orig_in_shape(n, 1)
            b_rows, b_cols = _tensor_rows_cols(b_sh)
            ha = int(n.attrs["num_heads_a"])
            hb = int(n.attrs["num_heads_b"])
            a_in_t = n.inputs[0]
            # When LHS broadcasts across RHS heads (ha < hb, hb % ha == 0), expand LHS via
            # O(log2(rep)) CONCAT_M doubling so BMM always satisfies ha >= hb and ha % hb == 0.
            if ha < hb and ha > 0 and (hb % ha) == 0:
                rep = hb // ha
                a_rows_base, a_cols_base = _tensor_rows_cols(a_sh)
                powers: List[Tuple[int, str]] = [(1, a_in_t)]
                cur_m = 1
                bmm_tmp = 0
                while cur_m * 2 <= rep:
                    pm, pt = powers[-1]
                    dm = pm * 2
                    dst_p = f"{n.op_id}_bmm_a_p{bmm_tmp}"
                    bmm_tmp += 1
                    tensor_map[dst_p] = TensorDesc(dst_p, [dm * a_rows_base, a_cols_base], tensor_map[n.outputs[0]].dtype)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[],
                            input_tensor=pt,
                            src1_tensor=pt,
                            output_tensor=dst_p,
                            gated_mode="CONCAT_M",
                            src1_rows=pm * a_rows_base,
                            src1_cols=a_cols_base,
                        )
                    )
                    powers.append((dm, dst_p))
                    cur_m = dm
                if cur_m < rep:
                    rem = rep
                    parts: List[Tuple[int, str]] = []
                    for pm, pt in reversed(powers):
                        if pm <= rem:
                            parts.append((pm, pt))
                            rem -= pm
                    acc_m, acc_t = parts[0]
                    for pm, pt in parts[1:]:
                        acc_m += pm
                        dst_c = f"{n.op_id}_bmm_a_c{bmm_tmp}"
                        bmm_tmp += 1
                        tensor_map[dst_c] = TensorDesc(dst_c, [acc_m * a_rows_base, a_cols_base], tensor_map[n.outputs[0]].dtype)
                        steps.append(
                            _RawStep(
                                op_kind="GATED_ACT",
                                source_op_ids=[],
                                input_tensor=acc_t,
                                src1_tensor=pt,
                                output_tensor=dst_c,
                                gated_mode="CONCAT_M",
                                src1_rows=pm * a_rows_base,
                                src1_cols=a_cols_base,
                            )
                        )
                        acc_t = dst_c
                    a_in_t = acc_t
                else:
                    a_in_t = powers[-1][1]
                a_sh = [rep * a_rows_base, a_cols_base]
                ha = hb
            steps.append(
                _RawStep(
                    op_kind="BMM",
                    source_op_ids=[n.op_id],
                    input_tensor=a_in_t,
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    num_q_heads=ha,
                    num_kv_heads=hb,
                    head_dim=int(n.attrs["k"]),
                    attn_scale=float(n.attrs.get("scale", 1.0)),
                    bmm_transpose_b=bool(n.attrs.get("transpose_b", False)),
                    src1_rows=b_rows,
                    src1_cols=b_cols,
                    batch_views=max(1, max(ha, hb)),
                    in_logical_shape=a_sh,
                    src1_logical_shape=b_sh,
                )
            )
            continue

        # 5. Gated / Elementwise binary or standalone activation/math ops
        if n.op_type in ("SwiGLU", "GeGLU", "Mul", "Add", "Sub"):
            consumed_ids.add(n.op_id)
            mode = n.op_type.upper()
            in0, in1 = n.inputs[0], n.inputs[1]
            sh0, sh1 = _orig_in_shape(n, 0), _orig_in_shape(n, 1)
            out_sh = list(tensor_map[n.outputs[0]].shape)
            # For commutative Add/Mul, keep the full-sized operand as input_tensor and
            # the broadcast operand as src1_tensor so src1_rows/src1_cols encode broadcast cleanly.
            if n.op_type in ("Add", "Mul") and math.prod(sh0) < math.prod(sh1):
                in0, in1 = in1, in0
                sh0, sh1 = sh1, sh0
            s1_rows, s1_cols = _tensor_rows_cols(sh1)
            nd_bc_flag, nd_bc_dims, nd_bc_flags = (
                _encode_nd_row_broadcast(out_sh, sh1)
                if n.op_type in ("Mul", "Add", "Sub")
                else (0, [], [])
            )
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=in0,
                    src1_tensor=in1,
                    output_tensor=n.outputs[0],
                    gated_mode=mode,
                    src1_rows=s1_rows,
                    src1_cols=s1_cols,
                    slice_start=nd_bc_flag,
                    transpose_in_shape=nd_bc_dims,
                    transpose_perm=nd_bc_flags,
                    in_logical_shape=sh0,
                    src1_logical_shape=sh1,
                )
            )
            continue

        if n.op_type == "Div":
            consumed_ids.add(n.op_id)
            if len(n.inputs) >= 2:
                sh0, sh1 = _orig_in_shape(n, 0), _orig_in_shape(n, 1)
                out_sh = list(tensor_map[n.outputs[0]].shape)
                s1_rows, s1_cols = _tensor_rows_cols(sh1)
                nd_bc_flag, nd_bc_dims, nd_bc_flags = _encode_nd_row_broadcast(out_sh, sh1)
                steps.append(
                    _RawStep(
                        op_kind="GATED_ACT",
                        source_op_ids=[n.op_id],
                        input_tensor=n.inputs[0],
                        src1_tensor=n.inputs[1],
                        output_tensor=n.outputs[0],
                        gated_mode="DIV",
                        src1_rows=s1_rows,
                        src1_cols=s1_cols,
                        slice_start=nd_bc_flag,
                        transpose_in_shape=nd_bc_dims,
                        transpose_perm=nd_bc_flags,
                        in_logical_shape=sh0,
                        src1_logical_shape=sh1,
                    )
                )
            elif "divisor" in n.attrs and float(n.attrs["divisor"]) != 0.0:
                steps.extend(
                    _emit_scale_steps(
                        [n.op_id], n.inputs[0], n.outputs[0],
                        1.0 / float(n.attrs["divisor"]), tensor_map,
                        orig_in_shape=_orig_in_shape(n, 0),
                    )
                )
            else:
                raise NotImplementedError(f"AT-Turbo DAG scheduler: invalid Div node ({n.op_id})")
            continue

        if n.op_type in ("ReLU", "SiLU", "GELU", "Sigmoid", "Softmax", "Rsqrt", "Rcp", "Exp", "Log", "Tanh"):
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode=n.op_type.upper(),
                    in_logical_shape=_orig_in_shape(n, 0),
                )
            )
            continue

        if n.op_type == "AddConst":
            consumed_ids.add(n.op_id)
            beta = float(n.attrs.get("beta", n.attrs.get("value", 0.0)))
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode="ADD_CONST",
                    scalar_const=beta,
                    in_logical_shape=_orig_in_shape(n, 0),
                )
            )
            continue

        if n.op_type == "Clamp":
            consumed_ids.add(n.op_id)
            raw_min = n.attrs.get("min")
            raw_max = n.attrs.get("max")
            min_v = float(raw_min) if raw_min is not None else -3.40282347e38
            max_v = float(raw_max) if raw_max is not None else 3.40282347e38
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode="CLAMP",
                    scalar_const=min_v,
                    scalar_const2=max_v,
                    in_logical_shape=_orig_in_shape(n, 0),
                )
            )
            continue

        if n.op_type == "Pow":
            consumed_ids.add(n.op_id)
            exp_val = _pow_exponent(n) if len(n.inputs) == 1 else None
            src_t = n.inputs[0]
            out_t = n.outputs[0]
            orig_sh = _orig_in_shape(n, 0)
            if exp_val is not None:
                if abs(exp_val - 2.0) < 1e-7:
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=out_t,
                            gated_mode="SQUARE",
                            in_logical_shape=orig_sh,
                        )
                    )
                    continue
                if abs(exp_val + 0.5) < 1e-7:
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=out_t,
                            gated_mode="RSQRT",
                            in_logical_shape=orig_sh,
                        )
                    )
                    continue
                if abs(exp_val + 1.0) < 1e-7:
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=out_t,
                            gated_mode="RCP",
                            in_logical_shape=orig_sh,
                        )
                    )
                    continue
                if abs(exp_val - 0.5) < 1e-7:
                    tmp_t = f"{n.op_id}_rsqrt"
                    tensor_map[tmp_t] = TensorDesc(tmp_t, list(tensor_map[out_t].shape), tensor_map[out_t].dtype)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=tmp_t,
                            gated_mode="RSQRT",
                            in_logical_shape=orig_sh,
                        )
                    )
                    o_rows, o_cols = _tensor_rows_cols(tensor_map[out_t].shape)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=src_t,
                            src1_tensor=tmp_t,
                            output_tensor=out_t,
                            gated_mode="MUL",
                            src1_rows=o_rows,
                            src1_cols=o_cols,
                            in_logical_shape=orig_sh,
                        )
                    )
                    continue
                if abs(exp_val + 2.0) < 1e-7:
                    tmp_t = f"{n.op_id}_sq"
                    tensor_map[tmp_t] = TensorDesc(tmp_t, list(tensor_map[out_t].shape), tensor_map[out_t].dtype)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=tmp_t,
                            gated_mode="SQUARE",
                            in_logical_shape=orig_sh,
                        )
                    )
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=tmp_t,
                            src1_tensor=tmp_t,
                            output_tensor=out_t,
                            gated_mode="RCP",
                        )
                    )
                    continue
                if abs(exp_val - 3.0) < 1e-7:
                    tmp_t = f"{n.op_id}_sq"
                    tensor_map[tmp_t] = TensorDesc(tmp_t, list(tensor_map[out_t].shape), tensor_map[out_t].dtype)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=tmp_t,
                            gated_mode="SQUARE",
                            in_logical_shape=orig_sh,
                        )
                    )
                    o_rows, o_cols = _tensor_rows_cols(tensor_map[out_t].shape)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=tmp_t,
                            src1_tensor=src_t,
                            output_tensor=out_t,
                            gated_mode="MUL",
                            src1_rows=o_rows,
                            src1_cols=o_cols,
                        )
                    )
                    continue
                if abs(exp_val - 1.0) < 1e-7:
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=out_t,
                            gated_mode="NONE",
                            in_logical_shape=orig_sh,
                        )
                    )
                    continue
                if math.isfinite(exp_val):
                    lg_t = f"{n.op_id}_log"
                    sc_t = f"{n.op_id}_scl"
                    tensor_map[lg_t] = TensorDesc(lg_t, list(tensor_map[out_t].shape), tensor_map[out_t].dtype)
                    tensor_map[sc_t] = TensorDesc(sc_t, list(tensor_map[out_t].shape), tensor_map[out_t].dtype)
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[],
                            input_tensor=src_t,
                            src1_tensor=src_t,
                            output_tensor=lg_t,
                            gated_mode="LOG",
                            in_logical_shape=orig_sh,
                        )
                    )
                    steps.extend(_emit_scale_steps([], lg_t, sc_t, exp_val, tensor_map))
                    steps.append(
                        _RawStep(
                            op_kind="GATED_ACT",
                            source_op_ids=[n.op_id],
                            input_tensor=sc_t,
                            src1_tensor=sc_t,
                            output_tensor=out_t,
                            gated_mode="EXP",
                        )
                    )
                    continue
            raise NotImplementedError(
                f"AT-Turbo DAG scheduler: standalone Pow exponent={exp_val!r} ({n.op_id})"
            )

        if n.op_type == "Scale":
            consumed_ids.add(n.op_id)
            alpha = float(n.attrs.get("alpha", n.attrs.get("factor", n.attrs.get("scale", 1.0))))
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode="SCALE",
                    scalar_const=alpha,
                    in_logical_shape=_orig_in_shape(n, 0),
                )
            )
            continue

        if n.op_type == "Neg":
            consumed_ids.add(n.op_id)
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[0],
                    output_tensor=n.outputs[0],
                    gated_mode="NEG",
                    in_logical_shape=_orig_in_shape(n, 0),
                )
            )
            continue

        if n.op_type == "Abs":
            consumed_ids.add(n.op_id)
            in_t = n.inputs[0]
            out_t = n.outputs[0]
            orig_sh = _orig_in_shape(n, 0)
            in_td = tensor_map[in_t]
            pos_t = f"{n.op_id}_abs_pos"
            neg_t = f"{n.op_id}_abs_neg"
            npos_t = f"{n.op_id}_abs_npos"
            for syn in (pos_t, neg_t, npos_t):
                tensor_map[syn] = TensorDesc(syn, list(orig_sh), in_td.dtype)
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[],
                    input_tensor=in_t,
                    src1_tensor=in_t,
                    output_tensor=pos_t,
                    gated_mode="RELU",
                    in_logical_shape=orig_sh,
                )
            )
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[],
                    input_tensor=in_t,
                    src1_tensor=in_t,
                    output_tensor=neg_t,
                    gated_mode="NEG",
                    in_logical_shape=orig_sh,
                )
            )
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[],
                    input_tensor=neg_t,
                    src1_tensor=neg_t,
                    output_tensor=npos_t,
                    gated_mode="RELU",
                )
            )
            o_rows, o_cols = _tensor_rows_cols(orig_sh)
            steps.append(
                _RawStep(
                    op_kind="GATED_ACT",
                    source_op_ids=[n.op_id],
                    input_tensor=pos_t,
                    src1_tensor=npos_t,
                    output_tensor=out_t,
                    gated_mode="ADD",
                    src1_rows=o_rows,
                    src1_cols=o_cols,
                )
            )
            continue

        if n.op_type == "Broadcast":
            consumed_ids.add(n.op_id)
            if len(n.inputs) == 0 and "const" in n.params:
                # Graph-output constant tensor: stage via read-only const source + full SLICE copy.
                dst_t = n.outputs[0]
                dst_td = tensor_map[dst_t]
                src_c = f"{dst_t}__const_src"
                tensor_map[src_c] = TensorDesc(src_c, list(dst_td.shape), dst_td.dtype)
                const_tensor_params[src_c] = n.params["const"]
                dst_rows, dst_cols = _tensor_rows_cols(dst_td.shape)
                steps.append(
                    _RawStep(
                        op_kind="SLICE",
                        source_op_ids=[n.op_id],
                        input_tensor=src_c,
                        output_tensor=dst_t,
                        slice_dim=1,
                        slice_start=0,
                        slice_len=dst_cols,
                        slice_src_rows=dst_rows,
                        slice_src_cols=dst_cols,
                        in_logical_shape=list(dst_td.shape),
                    )
                )
            else:
                steps.extend(_emit_broadcast_steps(n, tensor_map, orig_in_shape=_orig_in_shape(n, 0)))
            continue

        if n.op_type in ("ReduceMean", "ReduceSum", "ReduceMax"):
            consumed_ids.add(n.op_id)
            steps.extend(
                _emit_reduce_steps(
                    n, tensor_map, orig_in_shape=_orig_in_shape(n, 0), tier3_mode=tier3_mode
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
                        tensor_map=tensor_map,
                        orig_inputs_by_id=orig_inputs_by_id,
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
            orig_sh = _orig_in_shape(n, 0)
            h_in, w_in, c_in = _infer_hwc(orig_sh, n.attrs, "h_in", "w_in", "c_in")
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
                    tensor_map=tensor_map,
                    orig_inputs_by_id=orig_inputs_by_id,
                )
            )
            continue

        # 7. Family-4 Data Movement: General Concat along any axis (2-way or balanced binary tree for >2 inputs)
        if n.op_type == "Concat":
            consumed_ids.add(n.op_id)
            if len(n.inputs) < 2:
                raise NotImplementedError(f"Concat requires >= 2 inputs ({n.op_id})")
            out_t = n.outputs[0]
            out_sh = list(tensor_map[out_t].shape)
            norm_ax = int(n.attrs.get("axis", -1)) % len(out_sh)
            outer = math.prod(out_sh[:norm_ax])
            inner = math.prod(out_sh[norm_ax + 1 :])
            is_row_concat = (outer == 1) and (norm_ax < len(out_sh) - 1)

            items: List[Tuple[str, List[int]]] = [
                (n.inputs[idx_k], _orig_in_shape(n, idx_k)) for idx_k in range(len(n.inputs))
            ]
            cat_tmp_idx = 0
            while len(items) > 1:
                next_items: List[Tuple[str, List[int]]] = []
                for pi in range(0, len(items), 2):
                    if pi + 1 >= len(items):
                        next_items.append(items[pi])
                        continue
                    t_a, sh_a = items[pi]
                    t_b, sh_b = items[pi + 1]
                    is_final_cat = (len(items) == 2)
                    comb_sh = list(sh_a)
                    comb_sh[norm_ax] = sh_a[norm_ax] + sh_b[norm_ax]
                    dst_c = out_t if is_final_cat else f"{n.op_id}_cat_{cat_tmp_idx}"
                    if not is_final_cat:
                        cat_tmp_idx += 1
                        tensor_map[dst_c] = TensorDesc(dst_c, comb_sh, tensor_map[out_t].dtype)
                    src_ids_c = [n.op_id] if is_final_cat else []
                    if is_row_concat:
                        rows_b, cols_b = _tensor_rows_cols(sh_b)
                        steps.append(
                            _RawStep(
                                op_kind="GATED_ACT",
                                source_op_ids=src_ids_c,
                                input_tensor=t_a,
                                src1_tensor=t_b,
                                output_tensor=dst_c,
                                gated_mode="CONCAT_M",
                                src1_rows=rows_b,
                                src1_cols=cols_b,
                                in_logical_shape=sh_a,
                                src1_logical_shape=sh_b,
                            )
                        )
                    else:
                        c0 = sh_a[norm_ax] * inner
                        c1 = sh_b[norm_ax] * inner
                        steps.append(
                            _RawStep(
                                op_kind="CONCAT_C",
                                source_op_ids=src_ids_c,
                                input_tensor=t_a,
                                src1_tensor=t_b,
                                output_tensor=dst_c,
                                concat_c0=c0,
                                concat_c1=c1,
                                in_logical_shape=sh_a,
                                src1_logical_shape=sh_b,
                            )
                        )
                    next_items.append((dst_c, comb_sh))
                items = next_items
            continue

        # 8. M3 Extended Vision/Spatial/VLA Primitives
        if n.op_type in ("Pool2d", "MaxPool2d", "AvgPool2d"):
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            h_in, w_in, c_in = _infer_hwc(orig_sh, n.attrs, "h_in", "w_in", "c_in")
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
                    in_logical_shape=orig_sh,
                )
            )
            continue

        if n.op_type in ("Resize", "Upsample"):
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            h_in, w_in, c_in = _infer_hwc(orig_sh, n.attrs, "h_in", "w_in", "c_in")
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
                    in_logical_shape=orig_sh,
                )
            )
            continue

        if n.op_type == "GridSample":
            consumed_ids.add(n.op_id)
            orig_in_sh = _orig_in_shape(n, 0)
            orig_grid_sh = _orig_in_shape(n, 1)
            out_sh = list(tensor_map[n.outputs[0]].shape)
            layout = str(n.attrs.get("layout", "NHWC")).upper()
            pad_mode = str(n.attrs.get("padding_mode", "zeros")).lower()
            ac = bool(n.attrs.get("align_corners", False))
            is_border = pad_mode == "border"
            gmode = ("BORDER_AC" if is_border else "ZEROS_AC") if ac else ("BORDER" if is_border else "ZEROS")
            if layout == "NCHW" and len(orig_in_sh) == 4:
                b_views = int(n.attrs.get("n_batch", orig_in_sh[0]))
                c_in = int(orig_in_sh[1])
                h_in = int(n.attrs.get("h_in", orig_in_sh[2]))
                w_in = int(n.attrs.get("w_in", orig_in_sh[3]))
                h_out_grid = int(n.attrs.get("h_out", out_sh[2]))
                # Encode NCHW output [N, C, H_out, W_out] as (m_logical = (N*C)*H_out, n_logical = W_out)
                # so im2col_h_out * im2col_w_out == m_logical holds while preserving all 6 dims.
                h_out = b_views * c_in
                w_out = h_out_grid
                gmode = f"{gmode}_NCHW"
            else:
                b_views = int(n.attrs.get("n_batch", 1))
                h_in, w_in, c_in = _infer_hwc(orig_in_sh, n.attrs, "h_in", "w_in", "c_in")
                h_out, w_out, _ = _infer_hwc(out_sh, n.attrs, "h_out", "w_out", "c_in")
            steps.append(
                _RawStep(
                    op_kind="GRID_SAMPLE",
                    source_op_ids=[n.op_id],
                    input_tensor=n.inputs[0],
                    src1_tensor=n.inputs[1],
                    output_tensor=n.outputs[0],
                    gated_mode=gmode,
                    im2col_attrs={"h_in": h_in, "w_in": w_in, "c_in": c_in, "h_out": h_out, "w_out": w_out},
                    batch_views=b_views,
                    in_logical_shape=orig_in_sh,
                    src1_logical_shape=orig_grid_sh,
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
                        aux_param=n.params["weight"],
                        gated_mode=gmode,
                        im2col_attrs={"h_in": vocab, "c_in": c_dim},
                        aux_bytes=vocab * c_dim * 4,
                        in_logical_shape=_orig_in_shape(n, 0),
                    )
                )
            elif len(n.inputs) == 1 and "indices" in n.params:
                tbl_t = n.inputs[0]
                orig_in_sh = _orig_in_shape(n, 0)
                out_sh = list(tensor_map[n.outputs[0]].shape)
                dim = int(n.attrs.get("dim", 0)) % len(orig_in_sh)
                outer = math.prod(orig_in_sh[:dim])
                src_dim = orig_in_sh[dim]
                dst_dim = out_sh[dim]
                inner = math.prod(orig_in_sh[dim + 1 :])
                steps.append(
                    _RawStep(
                        op_kind="GATHER",
                        source_op_ids=[n.op_id],
                        input_tensor=tbl_t,
                        output_tensor=n.outputs[0],
                        aux_param=n.params["indices"],
                        gated_mode="CONST_IDX",
                        im2col_attrs={
                            "h_in": src_dim,
                            "w_in": outer,
                            "c_in": inner,
                            "h_out": dst_dim,
                            "w_out": outer,
                        },
                        aux_bytes=dst_dim * 4,
                        batch_views=outer,
                        in_logical_shape=orig_in_sh,
                    )
                )
            else:
                tbl_t, idx_t = n.inputs[0], n.inputs[1]
                orig_tbl_sh = _orig_in_shape(n, 0)
                vocab, c_dim = _tensor_rows_cols(orig_tbl_sh)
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
                        in_logical_shape=orig_tbl_sh,
                        src1_logical_shape=_orig_in_shape(n, 1),
                    )
                )
            continue

        if n.op_type == "AdaRMSNorm":
            consumed_ids.add(n.op_id)
            x_t = n.inputs[0]
            sc_t = n.inputs[1] if len(n.inputs) >= 2 else None
            sh_t = n.inputs[2] if len(n.inputs) >= 3 else None
            x_sh = _orig_in_shape(n, 0)
            sc_sh = _orig_in_shape(n, 1) if sc_t is not None else None
            sh_sh = _orig_in_shape(n, 2) if sh_t is not None else None
            m_x, k_x = _tensor_rows_cols(x_sh)
            per_row = False
            if sc_sh is not None:
                m_sc, _ = _tensor_rows_cols(sc_sh)
                per_row = (m_sc > 1) and (m_sc == m_x)
            elif sh_sh is not None:
                m_sh, _ = _tensor_rows_cols(sh_sh)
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
                    aux_param=w_param if w_param else None,
                    norm_eps=float(n.attrs.get("eps", 1e-5)),
                    gated_mode="PER_ROW" if per_row else "BCAST",
                    aux_bytes=(k_x * 4) if w_param else 0,
                    in_logical_shape=x_sh,
                    src1_logical_shape=sc_sh,
                    src2_logical_shape=sh_sh,
                )
            )
            continue

        if n.op_type == "DepthwiseConv2d":
            consumed_ids.add(n.op_id)
            orig_sh = _orig_in_shape(n, 0)
            h_in, w_in, c_in = _infer_hwc(orig_sh, n.attrs, "h_in", "w_in", "c_in")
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
                        tensor_map=tensor_map,
                        orig_inputs_by_id=orig_inputs_by_id,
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
                    allow_custom_sfpu=(not tier3_mode),
                    blocked_ids=tail_blocked_ids,
                    tensor_map=tensor_map,
                    orig_inputs_by_id=orig_inputs_by_id,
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

    all_deferred_sources = alias_op_sources + const_op_sources
    if all_deferred_sources and steps:
        prod_step_by_out: Dict[str, _RawStep] = {}
        for st in steps:
            if st.output_tensor:
                prod_step_by_out[st.output_tensor] = st
            for et in st.extra_output_tensors:
                prod_step_by_out[et] = st
        cons_step_by_in: Dict[str, _RawStep] = {}
        for st in steps:
            for it in (st.input_tensor, st.src1_tensor, st.src2_tensor, st.residual_tensor):
                if it is not None and it not in cons_step_by_in:
                    cons_step_by_in[it] = st
        for op_id, src_r in all_deferred_sources:
            target_st = prod_step_by_out.get(src_r) or cons_step_by_in.get(src_r) or steps[0]
            if op_id not in target_st.source_op_ids:
                target_st.source_op_ids.append(op_id)

    return steps


def _dedup_pure_steps(
    steps: List[_RawStep],
    tensor_map: Dict[str, TensorDesc],
    graph_outputs: Set[str],
    tensor_hw: Optional[Dict[str, Tuple[int, int]]] = None,
) -> List[_RawStep]:
    """Model-agnostic Pure-Op Common Subexpression Elimination (CSE).

    Deduplicates identical deterministic single-output steps (e.g. repeated unary/norm/slice/linear
    projections on a shared conditioning tensor) while preserving exact SSA provenance and bit-exactness.
    """
    alias: Dict[str, str] = {}
    seen: Dict[Tuple[Any, ...], _RawStep] = {}
    out: List[_RawStep] = []

    def _remap(t: Optional[str]) -> Optional[str]:
        return alias.get(t, t) if t is not None else None

    for st in steps:
        st.input_tensor = _remap(st.input_tensor)  # type: ignore[assignment]
        st.src1_tensor = _remap(st.src1_tensor)
        st.src2_tensor = _remap(st.src2_tensor)
        st.residual_tensor = _remap(st.residual_tensor)

        can_cse = (
            (not st.extra_output_tensors)
            and (st.output_tensor not in graph_outputs)
            and (st.residual_tensor is None)
            and (st.sfpu_dag is None)
            and (not st.norm_to_xtiled)
            and (not st.out_to_xtiled)
        )
        key: Optional[Tuple[Any, ...]] = None
        if can_cse:
            out_sh = tuple(tensor_map[st.output_tensor].shape) if st.output_tensor in tensor_map else ()
            out_hw = tensor_hw.get(st.output_tensor) if tensor_hw is not None else None
            in_sh = tuple(st.in_logical_shape) if st.in_logical_shape is not None else None
            if st.op_kind == "GATED_ACT":
                key = (
                    "GATED_ACT",
                    st.gated_mode,
                    st.input_tensor,
                    st.src1_tensor,
                    st.src2_tensor,
                    float(st.scalar_const),
                    int(st.src1_rows),
                    int(st.src1_cols),
                    in_sh,
                    out_sh,
                    out_hw,
                )
            elif st.op_kind == "NORM":
                key = (
                    "NORM",
                    st.pre_norm,
                    st.input_tensor,
                    st.aux_param,
                    st.aux_param2,
                    float(st.norm_eps),
                    int(st.num_q_heads),
                    int(st.head_dim),
                    in_sh,
                    out_sh,
                    out_hw,
                )
            elif st.op_kind == "SLICE":
                key = (
                    "SLICE",
                    st.input_tensor,
                    int(st.slice_dim),
                    int(st.slice_start),
                    int(st.slice_len),
                    int(st.slice_src_rows),
                    int(st.slice_src_cols),
                    in_sh,
                    out_sh,
                    out_hw,
                )
            elif st.op_kind == "LINEAR_FUSED":
                key = (
                    "LINEAR_FUSED",
                    st.input_tensor,
                    st.weight_param,
                    st.weight_param2,
                    st.bias_param,
                    st.pre_norm,
                    st.activation,
                    st.aux_param,
                    st.aux_param2,
                    float(st.norm_eps),
                    st.precision_hint,
                    st.fidelity_hint,
                    in_sh,
                    out_sh,
                    out_hw,
                )

        if key is not None and key in seen:
            prev = seen[key]
            prev.source_op_ids = list(prev.source_op_ids) + list(st.source_op_ids)
            alias[st.output_tensor] = prev.output_tensor
            continue

        if key is not None:
            seen[key] = st
        out.append(st)

    return out


def _fuse_linear_column_slices(
    steps: List[_RawStep],
    tensor_map: Dict[str, TensorDesc],
    spec: TargetSpec,
    graph_outputs: Set[str],
    dram_tensors: Optional[Set[str]] = None,
    tensor_hw: Optional[Dict[str, Tuple[int, int]]] = None,
    dram_rps: Optional[Dict[str, int]] = None,
    rps_active_cap: int = 0,
) -> List[_RawStep]:
    """Model-agnostic Packed-Linear -> Contiguous Column-Slice Multi-Output Fusion.

    Converts `Linear(X, W[sum(N_i), K]) -> [Slice_0..Slice_{k-1}]` (2 <= k <= 4, tile_d-aligned)
    directly into a single multi-output `LINEAR_FUSED` with zero weight duplication and zero
    intermediate tensor allocation/copy overhead.
    """
    tile_d = spec.compute.tile_dim
    consumers_by_tensor: Dict[str, List[int]] = {}
    for idx, st in enumerate(steps):
        for t in (st.input_tensor, st.src1_tensor, st.src2_tensor, st.residual_tensor):
            if t is not None:
                consumers_by_tensor.setdefault(t, []).append(idx)

    skip: Set[int] = set()
    merged: List[_RawStep] = []
    for i, st in enumerate(steps):
        if i in skip:
            continue
        if (
            st.op_kind != "LINEAR_FUSED"
            or st.residual_tensor is not None
            or st.weight_param2 is not None
            or bool(st.extra_output_tensors)
            or st.activation not in ("NONE", "GELU", "SILU", "RELU")
            or st.output_tensor in graph_outputs
        ):
            merged.append(st)
            continue

        cons_idxs = consumers_by_tensor.get(st.output_tensor, [])
        if not (2 <= len(cons_idxs) <= 4):
            merged.append(st)
            continue
        if any(ci <= i or ci in skip or steps[ci].op_kind != "SLICE" for ci in cons_idxs):
            merged.append(st)
            continue

        m_log, n_total = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
        sl_pairs = sorted(((steps[ci].slice_start, ci, steps[ci]) for ci in cons_idxs), key=lambda x: x[0])
        st_in_dram = (dram_tensors is not None) and (st.output_tensor in dram_tensors)
        st_hw = tensor_hw.get(st.output_tensor) if tensor_hw is not None else None

        cur_col = 0
        ok = True
        out_names: List[str] = []
        grp_rps: List[int] = []
        for s_start, _ci, sl in sl_pairs:
            if (
                sl.input_tensor != st.output_tensor
                or sl.slice_dim != 1
                or sl.slice_start != cur_col
                or sl.slice_len <= 0
                or (sl.slice_len % tile_d) != 0
                or sl.slice_src_rows != m_log
                or sl.slice_src_cols != n_total
                or sl.output_tensor in out_names
            ):
                ok = False
                break
            sl_m, sl_n = _tensor_rows_cols(tensor_map[sl.output_tensor].shape)
            if sl_m != m_log or sl_n != sl.slice_len:
                ok = False
                break
            if dram_tensors is not None and ((sl.output_tensor in dram_tensors) != st_in_dram):
                ok = False
                break
            if tensor_hw is not None and tensor_hw.get(sl.output_tensor) != st_hw:
                ok = False
                break
            if st_in_dram and dram_rps is not None:
                grp_rps.append(dram_rps.get(sl.output_tensor, 1))
            out_names.append(sl.output_tensor)
            cur_col += sl.slice_len

        if ok and cur_col == n_total:
            if st_in_dram and dram_rps is not None and rps_active_cap > 0 and grp_rps:
                if math.lcm(*grp_rps) > rps_active_cap * min(grp_rps):
                    ok = False
        else:
            ok = False

        if not ok:
            merged.append(st)
            continue

        old_out = st.output_tensor
        src_ids = list(st.source_op_ids)
        for _s0, ci, sl in sl_pairs:
            skip.add(ci)
            src_ids.extend(sl.source_op_ids)
        st.source_op_ids = src_ids
        st.output_tensor = out_names[0]
        st.extra_output_tensors = out_names[1:]
        if dram_tensors is not None:
            dram_tensors.discard(old_out)
        merged.append(st)

    return merged


def _fuse_horizontal_linears(
    steps: List[_RawStep],
    tensor_map: Dict[str, TensorDesc],
    spec: TargetSpec,
    dram_tensors: Optional[Set[str]] = None,
    tensor_hw: Optional[Dict[str, Tuple[int, int]]] = None,
    dram_rps: Optional[Dict[str, int]] = None,
    rps_active_cap: int = 0,
) -> List[_RawStep]:
    """General Horizontal Fanout Linear Fusion: merge up to 4 pure sibling Linear steps sharing x_tiled.

    Automatically fuses Q/K/V attention projections, multi-branch 1x1 convs, and multi-head policy outputs
    into ONE width-sharded 3-TRISC STRIP_MM step with up to 4 independent L1 or Tier-3 DRAM outputs.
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
            or st.aux_param is not None
            or st.aux_param2 is not None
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

        st_in_dram = (dram_tensors is not None) and (st.output_tensor in dram_tensors)
        st_hw = tensor_hw.get(st.output_tensor) if tensor_hw is not None else None
        grp_rps = [dram_rps.get(st.output_tensor, 1)] if (st_in_dram and dram_rps is not None) else []

        group = [st]
        for j in range(i + 1, len(steps)):
            if len(group) >= 4:
                break
            if j in skip:
                continue
            cand = steps[j]
            if not (
                _eligible(cand)
                and cand.input_tensor == st.input_tensor
                and cand.in_logical_shape == st.in_logical_shape
                and cand.activation == st.activation
                and (cand.bias_param is not None) == (st.bias_param is not None)
            ):
                continue
            if dram_tensors is not None and ((cand.output_tensor in dram_tensors) != st_in_dram):
                continue
            if tensor_hw is not None and tensor_hw.get(cand.output_tensor) != st_hw:
                continue
            if st_in_dram and dram_rps is not None and rps_active_cap > 0:
                c_rps = dram_rps.get(cand.output_tensor, 1)
                trial_rps = grp_rps + [c_rps]
                lcm_v = math.lcm(*trial_rps)
                if lcm_v > rps_active_cap * min(trial_rps):
                    continue
                grp_rps.append(c_rps)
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
                in_logical_shape=st.in_logical_shape,
                im2col_attrs=dict(st.im2col_attrs),
            )
        )
    return merged


def _fuse_horizontal_ropes(
    steps: List[_RawStep],
    tensor_map: Dict[str, TensorDesc],
    dram_tensors: Optional[Set[str]] = None,
) -> List[_RawStep]:
    """General Horizontal Sibling RoPE Fusion: merge two independent RoPE steps sharing (seq, head_dim, style, tables)."""
    merged: List[_RawStep] = []
    skip: set[int] = set()
    for i, st in enumerate(steps):
        if i in skip:
            continue
        if st.op_kind != "ROPE" or st.extra_output_tensors:
            merged.append(st)
            continue
        st_in_dr = (dram_tensors is not None) and (st.input_tensor in dram_tensors)
        st_out_dr = (dram_tensors is not None) and (st.output_tensor in dram_tensors)
        produced_between: Set[str] = set()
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
                and cand.input_tensor not in produced_between
                and cand.head_dim == st.head_dim
                and cand.rope_style == st.rope_style
                and cand.aux_param == st.aux_param
                and cand.aux_param2 == st.aux_param2
                and float(cand.rope_theta) == float(st.rope_theta)
                and tensor_map[cand.input_tensor].shape[:-1] == tensor_map[st.input_tensor].shape[:-1]
                and (
                    dram_tensors is None
                    or (
                        (cand.input_tensor in dram_tensors) == st_in_dr
                        and (cand.output_tensor in dram_tensors) == st_out_dr
                    )
                )
            ):
                partner_j = j
                break
            produced_between.add(cand.output_tensor)
            produced_between.update(cand.extra_output_tensors)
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
                rope_style=st.rope_style,
                aux_param=st.aux_param,
                aux_param2=st.aux_param2,
                in_logical_shape=st.in_logical_shape,
                src1_logical_shape=p.in_logical_shape,
            )
        )
    return merged


def _fuse_single_consumer_norms(
    steps: List[_RawStep],
    graph: ATGraph,
    allow_param_norm: bool = False,
    dram_tensors: Optional[Set[str]] = None,
    tensor_map: Optional[Dict[str, TensorDesc]] = None,
) -> List[_RawStep]:
    """After Horizontal/Dual-DST fusion, fold any single-consumer NORM onto its downstream LINEAR_FUSED."""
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
        if st.op_kind != "NORM" or st.output_tensor in graph_outputs or st.head_dim > 0:
            continue
        has_params = (st.aux_param is not None) or (st.aux_param2 is not None)
        if has_params:
            if not allow_param_norm or dram_tensors is None or st.input_tensor not in dram_tensors:
                continue
            if tensor_map is not None:
                in_sh = st.in_logical_shape if st.in_logical_shape is not None else list(tensor_map[st.input_tensor].shape)
                _, k_norm = _tensor_rows_cols(in_sh)
                if k_norm > 8192:
                    continue
        cons = step_consumers.get(st.output_tensor, [])
        if len(cons) == 1:
            cidx, role = cons[0]
            target = steps[cidx]
            same_k = (
                st.in_logical_shape is None
                or target.in_logical_shape is None
                or st.in_logical_shape[-1] == target.in_logical_shape[-1]
            )
            if (
                role == "input"
                and target.op_kind == "LINEAR_FUSED"
                and target.pre_norm == "NONE"
                and target.aux_param is None
                and target.aux_param2 is None
                and same_k
            ):
                target.input_tensor = st.input_tensor
                target.in_logical_shape = st.in_logical_shape
                target.pre_norm = st.pre_norm
                target.norm_eps = st.norm_eps
                if has_params:
                    target.aux_param = st.aux_param
                    target.aux_param2 = st.aux_param2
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
            st.norm_to_xtiled = (
                all_lin_input
                and (not xt_clobbered)
                and (m_out_st <= 64)
                and (len(cons_biases) == 1)
                and (st.aux_param is None)
                and (st.aux_param2 is None)
                and (st.head_dim == 0)
            )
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
    blocked_ids: Optional[Set[str]] = None,
    tensor_map: Optional[Dict[str, TensorDesc]] = None,
    orig_inputs_by_id: Optional[Dict[str, List[str]]] = None,
    in_logical_shape: Optional[List[int]] = None,
) -> _RawStep:
    out_tensor = lin.outputs[0]
    activation = "NONE"
    sfpu_dag: Optional[Dict[str, object]] = None
    blocked = consumed_ids if blocked_ids is None else (consumed_ids | blocked_ids)

    if not allow_custom_sfpu:
        # In Tier-3 / CONV2D_STREAM mode, epilogue supports single canonical GELU/SiLU/ReLU.
        if out_tensor not in graph_outputs:
            cons = consumers.get(out_tensor, [])
            if len(cons) == 1 and cons[0].op_type in ("GELU", "SiLU", "ReLU") and cons[0].op_id not in blocked:
                act = cons[0]
                activation = act.op_type.upper()
                source_ids.append(act.op_id)
                consumed_ids.add(act.op_id)
                out_tensor = act.outputs[0]
    else:
        # General single-root elementwise SFPU DAG fuser: fuses arbitrary-depth unary chains AND
        # reconvergent single-root diamond DAGs (e.g. Linear -> Clamp -> Log(x / (1 - x)),
        # exact Erf GELU, sqrt, Pow) into ONE 32-lane hardware SFPU kernel with zero L1 roundtrips.
        root_t = out_tensor
        if root_t not in graph_outputs:
            expr_map: Dict[str, SfpuExpr] = {root_t: var("x")}
            dag_nodes: List[OpNode] = []
            dag_id_set: Set[str] = set()
            best_nodes: List[OpNode] = []
            best_exit: str = root_t
            best_expr: SfpuExpr = var("x")

            def _find_single_exit() -> Optional[str]:
                exits: List[str] = []
                for t in expr_map:
                    ext = [c for c in consumers.get(t, []) if c.op_id not in dag_id_set]
                    if t in graph_outputs or ext:
                        exits.append(t)
                if len(exits) == 1 and exits[0] != root_t:
                    return exits[0]
                return None

            while len(dag_nodes) < 24:
                cands: List[OpNode] = []
                seen_cand: Set[str] = set()
                for t in expr_map:
                    for nd in consumers.get(t, []):
                        oid = nd.op_id
                        if oid in seen_cand or oid in dag_id_set or oid in blocked:
                            continue
                        seen_cand.add(oid)
                        if not nd.outputs:
                            continue
                        out_nd = nd.outputs[0]
                        if out_nd not in graph_outputs and not consumers.get(out_nd):
                            continue
                        if _is_unary_sfpu_node(nd) and nd.inputs[0] in expr_map:
                            cands.append(nd)
                        elif _is_binary_sfpu_node(nd) and nd.inputs[0] in expr_map and nd.inputs[1] in expr_map:
                            cands.append(nd)
                if not cands:
                    break
                cands.sort(key=lambda nd: node_order[nd.op_id])
                nxt = cands[0]
                if _is_unary_sfpu_node(nxt):
                    new_expr = _apply_unary_to_sfpu_expr(nxt, expr_map[nxt.inputs[0]])
                else:
                    new_expr = _apply_binary_to_sfpu_expr(nxt, expr_map[nxt.inputs[0]], expr_map[nxt.inputs[1]])
                dag_nodes.append(nxt)
                dag_id_set.add(nxt.op_id)
                expr_map[nxt.outputs[0]] = new_expr
                ex = _find_single_exit()
                if ex is not None:
                    best_nodes = list(dag_nodes)
                    best_exit = ex
                    best_expr = expr_map[ex]

            if len(best_nodes) == 1 and best_nodes[0].op_type in ("GELU", "SiLU", "ReLU"):
                act = best_nodes[0]
                activation = act.op_type.upper()
                source_ids.append(act.op_id)
                consumed_ids.add(act.op_id)
                out_tensor = act.outputs[0]
            elif len(best_nodes) >= 1:
                for u in best_nodes:
                    source_ids.append(u.op_id)
                    consumed_ids.add(u.op_id)
                activation = "CUSTOM_UNARY_DAG"
                sfpu_dag = expr_to_dict(best_expr)
                out_tensor = best_exit

    # Fuse single-consumer residual Add only if the other operand is already produced earlier in SSA order
    # and matches the output tensor's exact elementwise shape (never fuse broadcast Add).
    residual_tensor: Optional[str] = None
    if out_tensor not in graph_outputs:
        cons = consumers.get(out_tensor, [])
        if len(cons) == 1 and cons[0].op_type == "Add" and cons[0].op_id not in blocked:
            add_n = cons[0]
            other_idx = 1 if add_n.inputs[0] == out_tensor else 0
            other = add_n.inputs[other_idx]
            other_p = prod_of.get(other)
            shape_ok = True
            if tensor_map is not None:
                orig_inps = orig_inputs_by_id.get(add_n.op_id, add_n.inputs) if orig_inputs_by_id else add_n.inputs
                orig_other = orig_inps[other_idx]
                out_td = tensor_map[out_tensor]
                other_td = tensor_map[orig_other]
                add_out_td = tensor_map[add_n.outputs[0]]
                shape_ok = (
                    out_td.numel() == other_td.numel()
                    and out_td.numel() == add_out_td.numel()
                    and _tensor_rows_cols(out_td.shape) == _tensor_rows_cols(other_td.shape)
                )
            if (
                shape_ok
                and other != out_tensor
                and (other_p is None or node_order[other_p.op_id] < node_order[lin.op_id])
            ):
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
        in_logical_shape=in_logical_shape,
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
    src2_slot: Optional[DramActSlot] = None,
) -> float:
    """Physics-grounded cycle estimator for Tier-3 DRAM-streaming, linear, and spatial ops."""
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

    if st.op_kind == "LINEAR_FUSED":
        gu_mult = 2 if st.weight_param2 is not None else 1
        n_strips = max(1, n_pad // spec.compute.tile_dim)
        max_strips_t = (n_strips + nt - 1) // nt
        macs_per_t = m_log * k_pad * (max_strips_t * spec.compute.tile_dim) * gu_mult
        eff_macs_cyc = max(1.0, float(spec.compute.fpu_macs_per_cycle_lofi) / float(max(1, l_fid)))
        fpu_cyc = macs_per_t / eff_macs_cyc

        act_io = 0
        if in_slot is not None:
            act_io += in_slot.num_stripes * in_slot.row_stride
        if out_slot is not None:
            act_io += out_slot.num_stripes * out_slot.row_stride
        if res_slot is not None:
            act_io += res_slot.num_stripes * res_slot.row_stride
        # Column-sharded weight-stationary Tier-3 Linear reads weights exactly 1x from GDDR6.
        w_io = 0 if l1_pinned else (n_strips * spec.strip_bytes(l_fmt, k_pad) * gu_mult)
        dram_cyc = float(act_io + w_io) / dram_b_per_cyc
        return max(fpu_cyc, dram_cyc) + 1200.0

    act_io = 0
    if in_slot is not None:
        act_io += in_slot.num_stripes * in_slot.row_stride
    if src1_slot is not None:
        act_io += src1_slot.num_stripes * src1_slot.row_stride
    if src2_slot is not None:
        act_io += src2_slot.num_stripes * src2_slot.row_stride
    if out_slot is not None:
        act_io += out_slot.num_stripes * out_slot.row_stride
    dram_cyc = float(act_io) / dram_b_per_cyc
    elems_per_t = (m_log * max(1, n_pad) + nt - 1) // nt
    work_cyc = float(elems_per_t) * (4.0 if st.op_kind in ("FOCUS_S2D", "CONCAT_C", "RESIZE", "SLICE", "TRANSPOSE") else 8.0)
    return max(dram_cyc, work_cyc) + 1000.0


_UNARY_GATED_MODES = frozenset({
    "NONE", "RELU", "SILU", "GELU", "SIGMOID", "SOFTMAX",
    "RSQRT", "RCP", "EXP", "LOG", "TANH", "SQUARE",
    "SCALE", "ADD_CONST", "CLAMP", "NEG",
})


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
    """Universal model-agnostic Tier-3 GDDR6 activation engine scheduler across all primitive op families."""
    _ = force_tier3
    wfmt_default = weight_format or spec.compute.default_weight_format
    fid_default = fidelity or spec.compute.default_fidelity
    fmt_rank = {"BFP4": 0, "BFP8": 1, "BF16": 2}
    tensor_map: Dict[str, TensorDesc] = dict(graph.tensors)
    tensor_hw, spatial_tensors = _infer_tensor_spatial_hw(graph, tensor_map)
    const_tensor_params: Dict[str, str] = {}

    steps = _lower_dag_to_steps(
        graph,
        tensor_map,
        tier3_mode=True,
        tensor_hw=tensor_hw,
        const_tensor_params=const_tensor_params,
    )
    if not steps:
        raise ValueError("Graph contains zero schedulable steps")
    steps = _dedup_pure_steps(steps, tensor_map, set(graph.outputs), tensor_hw=tensor_hw)

    # Populate spatial (H, W) entries for any synthetic intermediate or const tensors created during lowering.
    # Never overwrite 1D sequence-attention/RoPE/AdaRMS/BMM tensors with 2D spatial (H, W).
    seq_step_ops = frozenset({"FLASH_ATTN", "ROPE", "ADARMS_NORM", "BMM"})
    seq_locked: Set[str] = set()
    for st in steps:
        if st.op_kind in seq_step_ops:
            for t in (st.input_tensor, st.output_tensor, st.src1_tensor, st.src2_tensor, *st.extra_output_tensors):
                if t is not None:
                    seq_locked.add(t)
    # Propagate sequence-flat lock downstream from sequence ops through non-spatial layers.
    spatial_step_ops = frozenset({"CONV2D_STREAM", "FOCUS_S2D", "POOL2D", "RESIZE", "GRID_SAMPLE"})
    changed_seq = True
    while changed_seq:
        changed_seq = False
        for st in steps:
            if st.op_kind in spatial_step_ops:
                continue
            if st.input_tensor in seq_locked:
                for ot in (st.output_tensor, *st.extra_output_tensors):
                    if ot not in seq_locked:
                        seq_locked.add(ot)
                        changed_seq = True
    for tname in seq_locked:
        if tname in tensor_map:
            m_t, _ = _tensor_rows_cols(tensor_map[tname].shape)
            tensor_hw[tname] = (m_t, 1)
            spatial_tensors.discard(tname)

    for tname, td in tensor_map.items():
        if tname not in tensor_hw:
            m_t, _ = _tensor_rows_cols(td.shape)
            tensor_hw[tname] = (m_t, 1)
    for st in steps:
        if st.op_kind in seq_step_ops:
            continue
        for ot in (st.output_tensor, *st.extra_output_tensors):
            if ot in tensor_map and ot not in spatial_tensors and ot not in seq_locked:
                m_ot, _ = _tensor_rows_cols(tensor_map[ot].shape)
                in_hw = tensor_hw.get(st.input_tensor)
                if st.input_tensor in spatial_tensors and in_hw is not None and in_hw[0] * in_hw[1] == m_ot:
                    tensor_hw[ot] = in_hw
                    spatial_tensors.add(ot)
                elif (
                    st.op_kind in spatial_step_ops
                    and st.batch_views == 1
                    and "h_out" in st.im2col_attrs
                    and "w_out" in st.im2col_attrs
                ):
                    h_o, w_o = int(st.im2col_attrs["h_out"]), int(st.im2col_attrs["w_out"])
                    if h_o > 0 and w_o > 0 and h_o * w_o == m_ot:
                        tensor_hw[ot] = (h_o, w_o)

    all_active_tensors: Set[str] = set(graph.inputs) | set(graph.outputs)
    for st in steps:
        all_active_tensors.add(st.input_tensor)
        all_active_tensors.add(st.output_tensor)
        all_active_tensors.update(st.extra_output_tensors)
        for it in (st.src1_tensor, st.src2_tensor, st.residual_tensor):
            if it is not None:
                all_active_tensors.add(it)

    # Universal Tier-3 residency: every active non-const tensor lives in mutable row-striped BF16 GDDR6,
    # and every referenced static constant tensor lives in read-only row-striped BF16 GDDR6.
    referenced_consts: Set[str] = {t for t in const_tensor_params if t in all_active_tensors}
    dram_tensors: Set[str] = all_active_tensors - referenced_consts

    def _can_convert_linear_to_conv(st: _RawStep) -> bool:
        return (
            st.op_kind == "LINEAR_FUSED"
            and st.pre_norm == "NONE"
            and st.weight_param2 is None
            and not st.extra_output_tensors
            and st.activation in ("NONE", "SILU", "RELU", "GELU")
        )

    # Smart physics-based LINEAR_FUSED vs CONV2D_STREAM(1x1) selection:
    #   - Pure spatial 1x1 convs (2D spatial feature maps) use CONV2D_STREAM(1x1) to stream
    #     native (H, W, C) rows and unlock post-residual activation fusion, except oversized
    #     weights (> single-tile L1 pin budget) inside attention/transformer graphs which stay
    #     LINEAR_FUSED for 1x GDDR6 weight reads instead of 120x weight replication.
    #   - Non-spatial Linears stay LINEAR_FUSED (column-sharded, 1x GDDR6 weight read!) unless
    #     m_logical >= 256, n_strips < active_tiles, and small weights fit comfortably in L1 pin budget.
    tile_d = spec.compute.tile_dim
    active_cap = spec.grid.usable_tiles if max_tiles is None else min(spec.grid.usable_tiles, max(1, max_tiles))
    has_transformer_ops = any(st.op_kind in ("FLASH_ATTN", "ROPE", "NORM", "ADARMS_NORM") for st in steps)
    pin_bytes_cap = spec.l1_layout_defaults["pin_bytes"]
    nonspatial_conv_budget = (
        0
        if (max_pin_bytes_per_tile is not None and max_pin_bytes_per_tile <= 0)
        else min(
            pin_bytes_cap // 2,
            max_pin_bytes_per_tile if max_pin_bytes_per_tile is not None else pin_bytes_cap // 2,
        )
    )
    nonspatial_conv_used = 0
    nonspatial_conv_steps: Set[int] = set()

    for idx_s, st in enumerate(steps):
        if not _can_convert_linear_to_conv(st):
            continue
        in_sh_log = st.in_logical_shape if st.in_logical_shape is not None else list(tensor_map[st.input_tensor].shape)
        m_in_log, k_in_log = _tensor_rows_cols(in_sh_log)
        m_out_log, n_out_log = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
        _, k_in_phys = _tensor_rows_cols(tensor_map[st.input_tensor].shape)
        h_in, w_in = tensor_hw[st.input_tensor]
        h_out, w_out = tensor_hw[st.output_tensor]
        if k_in_phys != k_in_log or h_in * w_in != m_in_log or h_out * w_out != m_out_log:
            continue

        n_pad_est = spec.pad_n(n_out_log)
        k_pad_est = spec.pad_k(k_in_log + (1 if st.bias_param is not None else 0))
        n_strips_est = n_pad_est // tile_d
        fmt_est = st.precision_hint or wfmt_default
        w_total_est = n_strips_est * spec.strip_bytes(fmt_est, k_pad_est)

        is_spatial_1x1 = (st.input_tensor in spatial_tensors) and (st.output_tensor in spatial_tensors)
        convert = False
        if is_spatial_1x1:
            if (not has_transformer_ops) or (w_total_est <= pin_bytes_cap):
                convert = True
        elif m_out_log >= 256:
            # Roofline-based Height-Sharded 1x1 selection: when column-sharding would leave >=50%
            # of tiles idle (n_strips < active_cap // 2) and weights fit cleanly in a single L1
            # batch (<= 192 KiB), CONV2D_STREAM(1x1) eliminates all inter-tile mcast/scatter traffic
            # while activating 100% of tiles (L1-pinned when within budget, else 1x DRAM/tile).
            if n_strips_est < max(1, active_cap // 2) and w_total_est <= 192 * 1024:
                convert = True
                if (
                    nonspatial_conv_budget > 0
                    and (nonspatial_conv_used + align_up(w_total_est, spec.memory.l1_align_bytes))
                    <= nonspatial_conv_budget
                ):
                    nonspatial_conv_used += align_up(w_total_est, spec.memory.l1_align_bytes)
                    nonspatial_conv_steps.add(idx_s)
            elif (
                nonspatial_conv_budget > 0
                and n_strips_est < active_cap
                and w_total_est <= 128 * 1024
                and (nonspatial_conv_used + align_up(w_total_est, spec.memory.l1_align_bytes))
                <= nonspatial_conv_budget
            ):
                convert = True
                nonspatial_conv_used += align_up(w_total_est, spec.memory.l1_align_bytes)
                nonspatial_conv_steps.add(idx_s)

        if convert:
            st.op_kind = "CONV2D_STREAM"
            st.im2col_attrs = {
                "h_in": h_in,
                "w_in": w_in,
                "c_in": k_in_log,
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

    # Populate (H, W, C) attrs on CONCAT_C, GATED_ACT, LINEAR_FUSED, and NORM for row-striped DRAM streaming.
    for st in steps:
        if st.op_kind == "CONCAT_C" and not st.im2col_attrs:
            h_in, w_in = tensor_hw[st.input_tensor]
            h_out, w_out = tensor_hw[st.output_tensor]
            m_out_c, n_out_c = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
            c_tot = st.concat_c0 + st.concat_c1
            if c_tot > 0 and c_tot != n_out_c and (m_out_c * n_out_c) % c_tot == 0:
                rows_eff = (m_out_c * n_out_c) // c_tot
                h_in, w_in, h_out, w_out = rows_eff, 1, rows_eff, 1
                c_in_eff = st.concat_c0
            else:
                c_in_eff = st.concat_c0 if st.concat_c0 > 0 else tensor_map[st.input_tensor].shape[-1]
            st.im2col_attrs = {
                "h_in": h_in,
                "w_in": w_in,
                "c_in": c_in_eff,
                "h_out": h_out,
                "w_out": w_out,
            }
        elif st.op_kind in ("GATED_ACT", "LINEAR_FUSED", "NORM") and not st.im2col_attrs:
            h_out, w_out = tensor_hw[st.output_tensor]
            h_in, w_in = tensor_hw[st.input_tensor]
            _, c_out = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
            st.im2col_attrs = {
                "h_in": h_in,
                "w_in": w_in,
                "c_in": c_out,
                "h_out": h_out,
                "w_out": w_out,
            }

    # Tier-3 Horizontal Multi-Output Linear Fusion (e.g. Q+K+V, multi-branch projections) +
    # single-consumer NORM folding (including parameterized RMSNorm/LayerNorm gamma/beta).
    prelim_dram_rps: Dict[str, int] = {}
    for tname in dram_tensors:
        if tname in tensor_hw and tname in tensor_map:
            h_t, w_t = tensor_hw[tname]
            c_t = tensor_map[tname].shape[-1]
            rps_t, _rs, _ns, _pcb = compute_tier3_stripe_geometry(h_t, w_t, c_t, spec)
            prelim_dram_rps[tname] = rps_t
    rps_cap = min(spec.grid.usable_cols, max_tiles) if max_tiles is not None else spec.grid.usable_cols
    steps = _fuse_linear_column_slices(
        steps,
        tensor_map,
        spec,
        set(graph.outputs),
        dram_tensors=dram_tensors,
        tensor_hw=tensor_hw,
        dram_rps=prelim_dram_rps,
        rps_active_cap=max(1, rps_cap),
    )
    steps = _fuse_horizontal_linears(
        steps,
        tensor_map,
        spec,
        dram_tensors=dram_tensors,
        tensor_hw=tensor_hw,
        dram_rps=prelim_dram_rps,
        rps_active_cap=max(1, rps_cap),
    )
    steps = _fuse_horizontal_ropes(steps, tensor_map, dram_tensors=dram_tensors)
    steps = _fuse_single_consumer_norms(
        steps,
        graph,
        allow_param_norm=True,
        dram_tensors=dram_tensors,
        tensor_map=tensor_map,
    )

    # Fold bias homogeneously into column k_logical of W for LINEAR_FUSED and CONV2D_STREAM
    # (within the 256-k_tile single-substrip limit for CONV2D_STREAM) to unlock 32-lane HW SFPU
    # activations, direct hardware PACR BF16 output, and zero bias L1 handoff overhead.
    substrip_k_cap = 256 * tile_d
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
    arena_total_bytes = spec.l1_layout_defaults["trisc0_base"] - spec.l1_layout_defaults["scratch_base"]

    step_dims: List[Tuple[int, int, int, int, int, int, str, int, List[int]]] = []
    max_parallelism = 1
    max_k_padded = tile_d * spec.compute.k_tile_multiple
    max_m_padded = spec.compute.min_m_group_rows

    for i, st in enumerate(steps):
        in_sh_eff = st.in_logical_shape if st.in_logical_shape is not None else list(tensor_map[st.input_tensor].shape)
        m_in, k_log = _tensor_rows_cols(in_sh_eff)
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
            k_sh_eff = st.src1_logical_shape if st.src1_logical_shape is not None else list(tensor_map[st.src1_tensor].shape)
            seq_kv, _ = _tensor_rows_cols(k_sh_eff)
            k_log = seq_kv
        elif st.op_kind == "SLICE":
            if st.slice_dim == 0:
                m_log = st.slice_len
                n_log = st.slice_src_cols
                k_log = st.slice_src_cols
            else:
                m_log = st.slice_src_rows
                n_log = st.slice_len
                k_log = st.slice_src_cols
        elif st.op_kind == "BMM":
            k_log = max(1, int(st.head_dim))
        elif st.op_kind == "GATHER":
            k_log = max(1, int(st.im2col_attrs.get("h_in", k_log)))
        elif st.op_kind == "GRID_SAMPLE" and st.batch_views > 1:
            h_o = max(1, int(st.im2col_attrs.get("h_out", 1)))
            w_o = max(1, int(st.im2col_attrs.get("w_out", 1)))
            c_i = max(1, int(st.im2col_attrs.get("c_in", n0_log)))
            m_log = h_o * w_o
            if not str(st.gated_mode).upper().endswith("_NCHW"):
                n_log = c_i
        elif st.op_kind == "CONCAT_C":
            c_tot = st.concat_c0 + st.concat_c1
            if c_tot > 0 and c_tot != n0_log and (m_out * n0_log) % c_tot == 0:
                n_log = c_tot
                m_log = (m_out * n0_log) // c_tot
        elif st.op_kind in ("POOL2D", "RESIZE"):
            h_o = int(st.im2col_attrs.get("h_out", 0))
            w_o = int(st.im2col_attrs.get("w_out", 0))
            c_i = int(st.im2col_attrs.get("c_in", 0))
            if h_o > 0 and w_o > 0 and c_i > 0 and h_o * w_o * c_i == m_out * n0_log:
                m_log = h_o * w_o
                n_log = c_i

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
                    gu_m = 2 if (st.op_kind == "LINEAR_FUSED" and st.weight_param2 is not None) else 1
                    bf16_ping = align_up(
                        spec.strip_bytes("BF16", k_pad) * gu_m + spec.memory.dram_min_req_bytes,
                        spec.memory.dram_align_bytes,
                    )
                    min_xt_bf16 = max(4, k_pad // tile_d) * 256
                    if (2 * bf16_ping + min_xt_bf16 + 64 * 1024) <= arena_total_bytes:
                        l_fmt = "BF16"
                    else:
                        l_fmt = wfmt_default
                else:
                    l_fmt = wfmt_default
                l_fid = st.fidelity_hint if st.fidelity_hint is not None else fid_default
            max_parallelism = max(max_parallelism, m_log * max(1, n_pad // tile_d))
            max_k_padded = max(max_k_padded, k_pad)
            max_m_padded = max(max_m_padded, m_pad)
        else:
            l_fmt = "BF16"
            l_fid = 2 if st.op_kind in ("BMM", "FLASH_ATTN") else 1
            if st.op_kind in ("FLASH_ATTN", "ROPE", "BMM"):
                max_parallelism = max(max_parallelism, max(1, st.num_q_heads) * m_log)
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

    # Exact SSA lifetimes across the lowered DAG (graph inputs stay immutable across repeated runs;
    # static constant tensors live read-only from step 0 through their final consuming step).
    birth: Dict[str, int] = {inp: 0 for inp in graph.inputs}
    last_use: Dict[str, int] = {inp: len(steps) - 1 for inp in graph.inputs}
    ordered_tensors: List[str] = list(graph.inputs)
    for c_t in sorted(referenced_consts):
        birth[c_t] = 0
        last_use[c_t] = 0
        if c_t not in ordered_tensors:
            ordered_tensors.append(c_t)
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

    # Precompute row_stride and stripe counts for every DRAM tensor (both mutable and read-only consts).
    dram_row_strides: Dict[str, int] = {}
    dram_num_stripes: Dict[str, int] = {}
    for tname in ordered_tensors:
        if tname in dram_tensors or tname in referenced_consts:
            h_t, w_t = tensor_hw[tname]
            c_t = tensor_map[tname].shape[-1]
            _rps, r_stride, n_stripes_t, _pcb = compute_tier3_stripe_geometry(h_t, w_t, c_t, spec)
            dram_row_strides[tname] = r_stride
            dram_num_stripes[tname] = n_stripes_t

    # Collect deduplicated replicated read-only aux DRAM blobs (ROPE cos/sin, NORM/QKNorm gamma/beta,
    # AdaRMSNorm gamma, Gather index/embedding tables) so zero aux bytes consume precious L1 SRAM.
    step_aux_key: Dict[int, str] = {}
    aux_specs_map: Dict[str, int] = {}
    aux_specs: List[Tuple[str, int]] = []

    def _reg_aux(step_i: int, akey: str, raw_b: int) -> None:
        step_aux_key[step_i] = akey
        if akey not in aux_specs_map:
            aux_specs_map[akey] = raw_b
            aux_specs.append((akey, raw_b))

    for i, st in enumerate(steps):
        m_log, _mp, k_log, _kp, _n_log, _np, _lf, _fid, _ex = step_dims[i]
        if st.op_kind == "ROPE":
            raw_b = (2 * m_log * st.head_dim * 4) if st.rope_style == "ROTATE_HALF" else (m_log * st.head_dim * 4)
            akey = f"rope:{st.rope_style}:{st.aux_param}:{st.aux_param2}:{m_log}:{st.head_dim}:{st.rope_theta}"
            _reg_aux(i, akey, raw_b)
        elif (
            st.op_kind == "NORM"
            or (st.op_kind == "LINEAR_FUSED" and st.pre_norm != "NONE")
        ) and (st.aux_param is not None or st.aux_param2 is not None):
            vec_len = st.head_dim if (st.op_kind == "NORM" and st.head_dim > 0) else k_log
            raw_b = (2 * vec_len * 4) if (st.aux_param2 is not None) else (vec_len * 4)
            akey = f"norm:{st.aux_param}:{st.aux_param2}:{vec_len}"
            _reg_aux(i, akey, raw_b)
        elif st.op_kind == "ADARMS_NORM" and (st.aux_param or st.weight_param):
            w_p = st.aux_param or st.weight_param
            raw_b = k_log * 4
            akey = f"adarms:{w_p}:{k_log}"
            _reg_aux(i, akey, raw_b)
        elif st.op_kind == "GATHER" and (st.aux_param or st.weight_param) and st.aux_bytes > 0:
            a_p = st.aux_param or st.weight_param
            akey = f"gather:{a_p}:{st.aux_bytes}"
            _reg_aux(i, akey, st.aux_bytes)

    # Compute exact tight per-layer L1 row-staging requirement inside scratch_fpu_dyn.
    tier3_staging_bytes = spec.memory.dram_min_req_bytes if (dram_tensors or referenced_consts) else 0
    for i, st in enumerate(steps):
        in_rs = dram_row_strides.get(st.input_tensor, 0)
        out_rs = dram_row_strides.get(st.output_tensor, 0)
        src1_rs = dram_row_strides.get(st.src1_tensor, 0) if st.src1_tensor else 0
        src2_rs = dram_row_strides.get(st.src2_tensor, 0) if st.src2_tensor else 0
        res_rs = dram_row_strides.get(st.residual_tensor, 0) if st.residual_tensor else 0
        if st.op_kind == "CONV2D_STREAM":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            need = min(kh, 8) * in_rs + out_rs + res_rs
        elif st.op_kind == "LINEAR_FUSED":
            extra_out_rs = sum(dram_row_strides.get(et, 0) for et in st.extra_output_tensors)
            aux_need_i = (
                align_up(max(spec.memory.dram_min_req_bytes, aux_specs_map[step_aux_key[i]]), spec.memory.dram_align_bytes)
                if i in step_aux_key
                else 0
            )
            need = in_rs + out_rs + extra_out_rs + res_rs + aux_need_i
        elif st.op_kind == "FOCUS_S2D":
            need = 2 * in_rs + out_rs
        elif st.op_kind == "POOL2D":
            kh = max(1, int(st.im2col_attrs.get("kh", 1)))
            need = min(max(kh, 2), 6) * in_rs + out_rs
        elif st.op_kind == "RESIZE":
            need = 2 * in_rs + out_rs
        elif st.op_kind == "GRID_SAMPLE":
            need = 2 * in_rs + src1_rs + out_rs
        elif st.op_kind in ("FLASH_ATTN", "ADARMS_NORM"):
            need = in_rs + src1_rs + src2_rs + out_rs
        elif st.op_kind in ("CONCAT_C", "GATED_ACT", "BMM"):
            need = in_rs + src1_rs + out_rs
        else:
            need = in_rs + src1_rs + out_rs
        tier3_staging_bytes = max(tier3_staging_bytes, need)
    if tier3_staging_bytes > 0:
        tier3_staging_bytes = align_up(tier3_staging_bytes, 4096)

    # Precompute per-layer DRAM ping-pong slot size and exact x_tiled requirement.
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
            mb_cap_i = min(m_pad, 16) if k_pad > 4096 else min(64, m_pad)
            nt_i = align_up(mb_cap_i, min_m)
            kt_i = max(4, k_pad // tile_d)
            xt_est_64 = max(xt_est_64, kt_i * (nt_i // min_m) * xt_unit)

    min_dram_ping_bytes = max(16384, max_slot_bytes)
    ping_cap_est = align_up(min_dram_ping_bytes, spec.memory.l1_align_bytes) & ~63

    # Build per-step shards and L1 weight/handoff requirements.
    # CONV2D_STREAM uses HEIGHT_SHARDED (m_groups=active_tiles, n_groups=1): every tile gets ALL n_strips.
    # LINEAR_FUSED uses row-parallel BLOCK_2D (m_groups=grid_rows, n_groups=grid_cols) when DRAM-resident
    # activations benefit from 10x row-local mcast/tilize/scatter and weights fit in 1-chunk or K-streamed L1,
    # otherwise WIDTH_SHARDED (m_groups=1, n_groups=active_tiles) for 1x GDDR6 weight traffic on giant MLPs.
    per_step_shards: List[List[Tuple[int, int, int]]] = []
    handoff_weight_reqs: List[Tuple[int, int, int, int, int]] = []
    step_2d_dims: List[Tuple[int, int]] = []
    step_2d_w_buf_need: List[int] = []
    base_reuse = int(graph.metadata.get("reuse_steps", 1))
    can_2d_grid = (
        active_tiles == spec.grid.usable_rows * spec.grid.usable_cols
        and spec.grid.usable_rows > 1
        and spec.grid.usable_cols > 1
    )

    for i, st in enumerate(steps):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid, _extra_ns = step_dims[i]
        if st.op_kind == "CONV2D_STREAM":
            step_2d_dims.append((1, active_tiles))
            step_2d_w_buf_need.append(0)
            n_strips = n_pad // tile_d
            strip_b = spec.strip_bytes(l_fmt, k_pad)
            per_step_shards.append([(t, 0, n_strips) for t in range(active_tiles)])
            bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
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
            chosen_mg, chosen_ng = 1, active_tiles
            w_buf_need_i = 0
            if (
                can_2d_grid
                and st.input_tensor in dram_tensors
                and st.output_tensor in dram_tensors
                and all(et in dram_tensors for et in st.extra_output_tensors)
            ):
                h_out_i = max(1, int(st.im2col_attrs.get("h_out", m_log)))
                w_out_i = max(1, int(st.im2col_attrs.get("w_out", 1)))
                out_rps_list = [prelim_dram_rps.get(ot, 1) for ot in (st.output_tensor, *st.extra_output_tensors)]
                lcm_rps_i = math.lcm(*out_rps_list) if out_rps_list else 1
                min_rps_i = min(out_rps_list) if out_rps_list else 1
                m_g10 = spec.grid.usable_rows
                n_g12 = spec.grid.usable_cols
                can_pair = (m_g10 % 2) == 0 and m_g10 >= 2
                m_g5 = m_g10 // 2
                n_g24 = n_g12 * 2
                total_w_1x = n_strips * strip_b
                kt_i = max(4, k_pad // tile_d)
                w_face_b = 512 if l_fmt == "BF16" else (272 if l_fmt == "BFP8" else 144)
                k_tail = kt_i % 256
                k_tail_ok = (k_tail == 0) or (k_tail * w_face_b >= spec.memory.dram_min_req_bytes)

                # Pure physics roofline comparison across (1x120), (5x24), and (10x12) BLOCK_2D:
                # balances GDDR6 weight streaming (mg * total_w_1x) vs leader gather/mcast/barrier work (1/mg).
                fpu_gflops = 420000.0 if (l_fid <= 1) else (210000.0 if l_fid == 2 else 140000.0)
                k_blks_i = (kt_i + 255) // 256
                k_blk_cap_i = 256 if kt_i > 256 else kt_i
                has_norm_i = 1.0 if (st.pre_norm != "NONE") else 0.0

                def _est_2d_ns(mg: int, ng: int, n_wc: int, w_used_est: int = 0) -> float:
                    dram_bw = 420.0 if mg == 1 else (400.0 if mg == 5 else 390.0)
                    t_w = (mg * total_w_1x) / dram_bw
                    m_per_g = (m_log + mg - 1) // mg
                    m_eff = mg * align_up(m_per_g, 8)
                    t_fpu = (2.0 * m_eff * k_pad * n_pad * gu_mult) / fpu_gflops
                    # Pre-norm executes across all active tiles (M / active_tiles rows/tile), invariant to mg.
                    t_norm = ((m_log / float(max(1, active_tiles))) * (k_log * 2.0) / 0.14 * n_wc) if has_norm_i else 0.0
                    mcast_bw = 10.0 if mg == 1 else (12.0 if mg == 5 else 26.0)
                    t_act_in = (m_per_g * k_log * 2.0 * n_wc) / mcast_bw + t_norm
                    out_bw = 70.0 if mg == 1 else (40.0 if mg == 5 else 35.0)
                    t_act_out = (m_per_g * n_log * 2.0) / out_bw
                    m_cap = min(64, max(16, (524288 // max(1, k_blk_cap_i * 64)) & ~7))
                    if n_wc == 1 and w_used_est > 0 and 524288 > w_used_est:
                        m_wt = min(64, ((524288 - w_used_est) // max(1, k_blk_cap_i * 32)) & ~7)
                        if m_wt > m_cap:
                            m_cap = m_wt
                    n_mb = max(1, (m_per_g + m_cap - 1) // m_cap)
                    b_ns = 26000.0 if mg == 1 else (7500.0 if mg == 5 else 3500.0)
                    t_sync = b_ns * n_mb * n_wc * k_blks_i
                    return t_w + t_fpu + t_act_in + t_act_out + t_sync

                strips_120 = (n_strips + active_tiles - 1) // active_tiles
                whole_120 = strips_120 * strip_b
                n_wc_120 = 1 if whole_120 <= 655360 else ((whole_120 + 655359) // 655360)
                best_ns = _est_2d_ns(1, active_tiles, n_wc_120, whole_120 if n_wc_120 == 1 else 0)

                # Candidate A: 10x12 row-parallel BLOCK_2D (1-chunk or k-stream)
                strips_12 = (n_strips + n_g12 - 1) // n_g12
                whole_12 = strips_12 * strip_b
                if (
                    st.weight_param2 is None
                    and m_log >= 16 * m_g10
                    and h_out_i >= m_g10 * lcm_rps_i
                    and lcm_rps_i <= n_g12 * min_rps_i
                ):
                    if whole_12 <= 626688 and total_w_1x <= 24 * 1024 * 1024:
                        c10 = _est_2d_ns(m_g10, n_g12, 1, whole_12)
                        if c10 < best_ns:
                            best_ns = c10
                            chosen_mg, chosen_ng = m_g10, n_g12
                            w_buf_need_i = whole_12
                    elif kt_i > 256 and k_tail_ok and total_w_1x <= 40 * 1024 * 1024:
                        n_h_u10 = (h_out_i + lcm_rps_i - 1) // lcm_rps_i
                        max_row_h10 = ((n_h_u10 + m_g10 - 1) // m_g10) * lcm_rps_i
                        grp_m_est10 = align_up(max_row_h10 * w_out_i + 8, 8)
                        acc10 = strips_12 * grp_m_est10 * 64
                        sw10 = max(0, (626688 - acc10) // max(1, 256 * w_face_b))
                        if sw10 >= 2:
                            n_sw10 = (strips_12 + sw10 - 1) // sw10
                            c10 = _est_2d_ns(m_g10, n_g12, n_sw10)
                            if c10 < best_ns:
                                best_ns = c10
                                chosen_mg, chosen_ng = m_g10, n_g12
                                w_buf_need_i = min(626688, min(strips_12, sw10) * 256 * w_face_b + acc10)

                # Candidate B: 5x24 pair-row BLOCK_2D (2x less DRAM than 10x12, 5x faster act than 1x120!)
                if (
                    can_pair
                    and m_log >= 8 * m_g5
                    and h_out_i >= m_g5 * lcm_rps_i
                    and lcm_rps_i <= n_g24 * min_rps_i
                ):
                    strips_24 = (n_strips + n_g24 - 1) // n_g24
                    whole_24 = strips_24 * strip_b
                    n_h_u5 = (h_out_i + lcm_rps_i - 1) // lcm_rps_i
                    max_row_h5 = ((n_h_u5 + m_g5 - 1) // m_g5) * lcm_rps_i
                    grp_m_est5 = align_up(max_row_h5 * w_out_i + 16, 8)
                    if whole_24 <= 655360 and total_w_1x <= 24 * 1024 * 1024:
                        c5 = _est_2d_ns(m_g5, n_g24, 1, whole_24)
                        if c5 < best_ns:
                            best_ns = c5
                            chosen_mg, chosen_ng = m_g5, n_g24
                            w_buf_need_i = whole_24
                    elif (
                        st.weight_param2 is None
                        and kt_i > 256
                        and k_tail_ok
                        and total_w_1x <= 48 * 1024 * 1024
                    ):
                        acc5 = strips_24 * grp_m_est5 * 64
                        sw5 = max(0, (655360 - acc5) // max(1, 256 * w_face_b))
                        if sw5 >= 2:
                            n_sw5 = (strips_24 + sw5 - 1) // sw5
                            c5 = _est_2d_ns(m_g5, n_g24, n_sw5)
                            if c5 < best_ns:
                                best_ns = c5
                                chosen_mg, chosen_ng = m_g5, n_g24
                                w_buf_need_i = min(655360, min(strips_24, sw5) * 256 * w_face_b + acc5)
                    elif strip_b <= 557056 and total_w_1x <= 40 * 1024 * 1024:
                        max_ws24 = max(1, 557056 // max(1, strip_b))
                        n_wc_24 = (strips_24 + max_ws24 - 1) // max_ws24
                        c5 = _est_2d_ns(m_g5, n_g24, n_wc_24)
                        if c5 < best_ns:
                            best_ns = c5
                            chosen_mg, chosen_ng = m_g5, n_g24
                            w_buf_need_i = min(557056, max_ws24 * strip_b)

            step_2d_dims.append((chosen_mg, chosen_ng))
            step_2d_w_buf_need.append(w_buf_need_i)
            shards_raw: List[Tuple[int, int, int]] = []
            max_s = 0
            if chosen_mg > 1:
                base_s = n_strips // chosen_ng
                rem_s = n_strips % chosen_ng
                for mg in range(chosen_mg):
                    cursor_s = 0
                    for ng in range(chosen_ng):
                        cnt = base_s + (1 if ng < rem_s else 0)
                        shards_raw.append((mg * chosen_ng + ng, cursor_s, cnt))
                        cursor_s += cnt
                        max_s = max(max_s, cnt)
            else:
                base_s = n_strips // active_tiles
                rem_s = n_strips % active_tiles
                cursor_s = 0
                for t in range(active_tiles):
                    cnt = base_s + (1 if t < rem_s else 0)
                    shards_raw.append((t, cursor_s, cnt))
                    cursor_s += cnt
                    max_s = max(max_s, cnt)
            per_step_shards.append(shards_raw)
            bias_bytes = (n_pad * 4) if (st.bias_param is not None and not st.bias_in_k) else 0
            handoff_weight_reqs.append((i, max_s * strip_b, bias_bytes, 0, base_reuse))
        else:
            step_2d_dims.append((1, active_tiles))
            step_2d_w_buf_need.append(0)
            per_step_shards.append([(t, 0, 0) for t in range(active_tiles)])
            handoff_weight_reqs.append((i, 0, 0, 0, base_reuse))

    # Every DRAM tensor (mutable or read-only const) gets a compact 16 B SSA tag slot in L1 scratch.
    l1_tensor_lifetimes: List[Tuple[str, int, int, int]] = []
    for tname in ordered_tensors:
        td = tensor_map[tname]
        if tname in dram_tensors or tname in referenced_consts:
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
                kh_i = max(1, int(st.im2col_attrs.get("kh", 1)))
                kw_i = max(1, int(st.im2col_attrs.get("kw", 1)))
                mb_cap_i = min(m_chunk_cap, 16) if k_pad > 2048 else m_chunk_cap
                rows_eff_i = m_pad if (w_out_i == 1 and kh_i == 1 and kw_i == 1) else w_out_i
                nt_i = align_up(min(mb_cap_i, rows_eff_i), min_m)
                kt_i = max(4, k_pad // tile_d)
                conv_xt_req = max(conv_xt_req, kt_i * (nt_i // min_m) * xt_unit)
                conv_so_bytes = max(conv_so_bytes, (n_pad // tile_d) * nt_i * tile_d * 4)
            elif st.op_kind == "LINEAR_FUSED":
                nt_i = align_up(min(m_chunk_cap, m_pad), min_m)
                # Size x_tiled to hold BOTH x_tiled + compact_base (2x) up to 512 KiB so HW Tensix Tilize
                # runs at full m_chunk_cap across all K widths (including K=1152/2048/4096/16384 split-K).
                kt_eff = min(256, max(4, k_pad // tile_d))
                lin_xt_need = min(524288, 2 * kt_eff * (nt_i // min_m) * xt_unit)
                lin_xt_req = max(lin_xt_req, lin_xt_need)
                lin_so_strips = max(lin_so_strips, min(16, max((sc for _, _, sc in per_step_shards[i]), default=0)))
        fa_xt_req = 73728 if any(st.op_kind == "FLASH_ATTN" for st in steps) else 0
        exact_xt_b = max(1024, conv_xt_req, lin_xt_req, fa_xt_req)
        strip_chunk_bytes = max(1, eff_max_m * tile_d * 4)
        conv_so_strips = (
            max(4, (min(conv_so_bytes, 65536) + strip_chunk_bytes - 1) // strip_chunk_bytes)
            if conv_so_bytes > 0
            else 4
        )
        # Ensure strip_out holds at least 64 KiB when m_chunk_cap >= 32 (32 KiB fallback) so
        # HW 32-lane SFPU Attention (1-shot P@V for dh<=256, bq=64) and multi-strip linear chunks fit cleanly.
        has_fa_or_lin = any(st.op_kind in ("FLASH_ATTN", "LINEAR_FUSED") for st in steps)
        so_floor_bytes = 65536 if m_chunk_cap >= 32 else 32768
        min_so_strips = (
            max(4, (so_floor_bytes + strip_chunk_bytes - 1) // strip_chunk_bytes)
            if has_fa_or_lin
            else 4
        )
        eff_so_strips = max(conv_so_strips, lin_so_strips, min_so_strips)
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
            # Prioritize single-chunk weight-stationary ping capacity (2 * ping >= max_tile_shard)
            # whenever DRAM-streamed LINEAR_FUSED layers (including row-parallel BLOCK_2D) fit in L1.
            # If trimming x_tiled (keeping >= max(256 KiB, conv/fa req)) unlocks 1-chunk weight residency,
            # trade a small slice of x_tiled to eliminate an entire second activation pass.
            avail_w_arena = spec.l1_layout_defaults["trisc0_base"] - cand_scratch.scratch_end_addr
            all_lin_w_needs = [
                (step_2d_w_buf_need[idx_w] if step_2d_dims[idx_w][0] > 1 else w_b)
                for idx_w, w_b, _, _, _ in handoff_weight_reqs
                if steps[idx_w].op_kind == "LINEAR_FUSED"
            ]
            fa_w_needs = []
            for idx_fa, st_fa in enumerate(steps):
                if st_fa.op_kind != "FLASH_ATTN":
                    continue
                seq_q_fa = step_dims[idx_fa][0]
                hq_fa = max(1, st_fa.num_q_heads)
                hkv_fa = max(1, st_fa.num_kv_heads or st_fa.num_q_heads)
                dh_fa = max(16, st_fa.head_dim)
                d_pad_fa = align_up(dh_fa, tile_d)
                kv_mc = align_up(64 * hkv_fa * dh_fa * 2, 64)
                bq_fa = 64 if seq_q_fa >= 128 else (32 if seq_q_fa >= 64 else 16)
                n_qb_fa = (seq_q_fa + bq_fa - 1) // bq_fa
                hg_fa = max(1, min(hq_fa, active_tiles // max(1, n_qb_fa)))
                mhc_fa = (hq_fa + hg_fa - 1) // hg_fa
                q_loc = mhc_fa * align_up((d_pad_fa // tile_d) * bq_fa * 32, 64)
                oa_loc = align_up(mhc_fa * bq_fa * d_pad_fa * 4, 64)
                p_loc = align_up(mhc_fa * 4 * bq_fa * 32, 64)
                ml_loc = align_up(mhc_fa * 4 * bq_fa * 4, 64)
                fa_pair = 2 * kv_mc + q_loc + oa_loc + p_loc + ml_loc
                if fa_pair <= 524288:
                    fa_w_needs.append(fa_pair)
                fa_qmc = 2 * kv_mc + q_loc + align_up(min(seq_q_fa, 256) * hq_fa * dh_fa * 2, 64)
                if fa_qmc <= 491520:
                    fa_w_needs.append(fa_qmc)
            all_lin_w_needs.extend(fa_w_needs)
            min_keep_xt = max(262144, conv_xt_req, fa_xt_req)
            if exact_xt_b > min_keep_xt and all_lin_w_needs:
                max_reclaim = exact_xt_b - min_keep_xt
                unlockable = [
                    n_w for n_w in all_lin_w_needs
                    if (n_w + 8192 > avail_w_arena) and (n_w + 8192 <= avail_w_arena + max_reclaim)
                ]
                if unlockable:
                    target_w = max(unlockable)
                    need_reclaim = align_up(target_w + 8192 - avail_w_arena, 4096)
                    trimmed_xt = exact_xt_b - need_reclaim
                    if trimmed_xt >= min_keep_xt:
                        cand_scratch = allocate_ssa_scratch(
                            spec=spec,
                            tensor_lifetimes=l1_tensor_lifetimes,
                            max_k_padded=max_k_padded,
                            max_m_padded=eff_max_m,
                            max_strips_per_tile=eff_so_strips,
                            num_steps=len(steps),
                            fpu_dyn_bytes=tier3_staging_bytes,
                            exact_x_tiled_bytes=trimmed_xt,
                        )
                        avail_w_arena = spec.l1_layout_defaults["trisc0_base"] - cand_scratch.scratch_end_addr
            cand_w_needs = [n_w for n_w in all_lin_w_needs if n_w + 8192 <= avail_w_arena]
            max_lin_tile_w = max(cand_w_needs, default=0)
            eff_min_ping = min_dram_ping_bytes
            if max_lin_tile_w > 2 * eff_min_ping and max_lin_tile_w + 8192 <= avail_w_arena:
                eff_min_ping = align_up((max_lin_tile_w + 1) // 2, spec.memory.l1_align_bytes)
            cand_wa, cand_wr = plan_weights_and_handoff(
                spec,
                handoff_weight_reqs,
                arena_start=cand_scratch.scratch_end_addr,
                active_tiles=active_tiles,
                max_pin_bytes_per_tile=max_pin_bytes_per_tile,
                min_dram_ping_bytes=eff_min_ping,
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

    # Strictly disjoint 3-band GDDR6 layout:
    #   Band 1: Weight DRAM         [0, max_weight_dram_end)
    #   Band 2: Read-only Const/Aux [align_up(max_weight_dram_end, 4096), readonly_dram_end)
    #   Band 3: Mutable Activations [align_up(readonly_dram_end, 4096), ...)
    max_weight_dram_end = 0
    for wa in weight_allocs:
        if not wa.l1_pinned and wa.dram_bytes > 0:
            if wa.dram_tile_offsets:
                max_weight_dram_end = max(max_weight_dram_end, max(wa.dram_tile_offsets) + wa.dram_bytes)
            else:
                max_weight_dram_end = max(max_weight_dram_end, wa.dram_offset + wa.dram_bytes)

    # Deduplicate read-only constant tensors by (param_key, H, W, C) to eliminate redundant GDDR6 copies.
    const_dedup_key_of: Dict[str, str] = {}
    const_dedup_rep: Dict[str, Tuple[str, str]] = {}
    const_specs: List[Tuple[str, int, int, int]] = []
    for c_t in ordered_tensors:
        if c_t not in referenced_consts:
            continue
        p_key = const_tensor_params[c_t]
        h_c, w_c = tensor_hw[c_t]
        c_c = tensor_map[c_t].shape[-1]
        dkey = f"{p_key}@{h_c}x{w_c}x{c_c}"
        const_dedup_key_of[c_t] = dkey
        if dkey not in const_dedup_rep:
            const_dedup_rep[dkey] = (c_t, p_key)
            const_specs.append((dkey, h_c, w_c, c_c))

    ro_const_by_key, aux_dram_map, readonly_dram_end = allocate_tier3_readonly_dram(
        const_specs=const_specs,
        aux_specs=aux_specs,
        weight_dram_end=max_weight_dram_end,
        spec=spec,
    )
    const_dram_slots: Dict[str, DramActSlot] = {
        c_t: ro_const_by_key[const_dedup_key_of[c_t]]
        for c_t in const_dedup_key_of
    }

    dram_act_start = align_up(readonly_dram_end, 4096)
    dram_tensor_specs: List[Tuple[str, int, int, int, int, int]] = []
    for tname in ordered_tensors:
        if tname in dram_tensors:
            h_t, w_t = tensor_hw[tname]
            c_t = tensor_map[tname].shape[-1]
            dram_tensor_specs.append((tname, h_t, w_t, c_t, birth[tname], last_use[tname]))
    dram_act_slots, dram_act_total_bytes = allocate_tier3_dram_activations(
        dram_tensor_specs, dram_act_start, spec
    )
    all_dram_slots: Dict[str, DramActSlot] = {**const_dram_slots, **dram_act_slots}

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

        in_slot = all_dram_slots.get(st.input_tensor)
        out_slot = dram_act_slots.get(st.output_tensor)
        extra_out_slots = [dram_act_slots.get(et) for et in st.extra_output_tensors]
        src1_slot = all_dram_slots.get(st.src1_tensor) if st.src1_tensor else None
        src2_slot = all_dram_slots.get(st.src2_tensor) if st.src2_tensor else None
        res_slot = all_dram_slots.get(st.residual_tensor) if st.residual_tensor else None

        in_in_dram = in_slot is not None
        out_in_dram = out_slot is not None
        src1_in_dram = src1_slot is not None
        src2_in_dram = src2_slot is not None
        res_in_dram = res_slot is not None

        aux_key_i = step_aux_key.get(i)
        aux_in_dram = aux_key_i is not None
        aux_dram_base, aux_dram_bytes = aux_dram_map[aux_key_i] if aux_key_i is not None else (0, 0)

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
        if src2_slot is not None:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_src2_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=staging_l1_addr,
                    size_bytes=src2_slot.row_stride,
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
        if aux_in_dram and aux_dram_bytes > 0:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"s{i}_tier3_aux_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=staging_l1_addr,
                    size_bytes=aux_dram_bytes,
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
                        n_start=s_start * tile_d,
                        n_count=s_cnt * tile_d,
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
                mg_i, ng_i = step_2d_dims[i]
                if mg_i > 1:
                    placement_i = "BLOCK_2D"
                    m_groups_i = mg_i
                    n_groups_i = ng_i
                else:
                    placement_i = "WIDTH_SHARDED"
                    m_groups_i = 1
                    n_groups_i = active_tiles
                if in_in_dram or out_in_dram:
                    template = "TIER3_LINEAR_WS_L1W" if wa.l1_pinned else "TIER3_LINEAR_WS_DRAMW"
                else:
                    template = f"L1_PINNED_{placement_i}" if wa.l1_pinned else f"DRAM_STREAMED_{placement_i}"
        else:
            for t in range(active_tiles):
                tile_shards.append(TileShard(t, 0, 0, 0, 0, 0, 0, 0, 0, 0))
            placement_i = "HEIGHT_SHARDED" if out_in_dram else "REPLICATED"
            m_groups_i = active_tiles if out_in_dram else 1
            n_groups_i = 1
            if st.op_kind == "FOCUS_S2D":
                template = "TIER3_FOCUS_S2D_DRAM" if out_in_dram else "L1_FOCUS_S2D"
            elif st.op_kind == "SLICE":
                template = "TIER3_SLICE_DRAM" if out_in_dram else "L1_SLICE"
            elif st.op_kind == "TRANSPOSE":
                template = "TIER3_TRANSPOSE_DRAM" if out_in_dram else "L1_TRANSPOSE"
            elif st.op_kind in ("POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM"):
                template = (
                    f"TIER3_{st.op_kind}_{st.gated_mode}" if out_in_dram else f"L1_{st.op_kind}_{st.gated_mode}"
                )
            elif st.op_kind == "CONCAT_C":
                template = "TIER3_CONCAT_C_DRAM" if out_in_dram else "L1_CONCAT_REPLICATED"
            elif st.op_kind == "ROPE":
                template = f"TIER3_ROPE_{st.rope_style}_DRAM" if out_in_dram else "L1_ROPE_REPLICATED"
            elif st.op_kind == "NORM":
                template = f"TIER3_{st.pre_norm}_DRAM" if out_in_dram else f"L1_{st.pre_norm}_REPLICATED"
            elif st.op_kind == "FLASH_ATTN":
                template = "TIER3_FLASH_ATTN_DRAM" if out_in_dram else "L1_FLASH_ATTN_HEAD_SHARDED"
            elif st.op_kind == "BMM":
                template = "TIER3_BMM_DRAM" if out_in_dram else "L1_BMM_FPU_STRIP"
            else:
                template = (
                    f"TIER3_{st.gated_mode}_DRAM" if out_in_dram else f"L1_{st.gated_mode}_REPLICATED"
                )
            step_cyc = _estimate_tier3_step_cycles(
                st, m_log, k_pad, n_pad, l_fmt, l_fid, active_tiles,
                True, in_slot, out_slot, src1_slot, res_slot, spec, src2_slot=src2_slot,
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
            for ei, eslot in enumerate(extra_out_slots):
                if eslot is not None:
                    noc_transfers.append(
                        NoCTransfer(
                            transfer_id=f"s{i}_tier3_out{ei + 1}_write",
                            step_idx=i,
                            direction="WRITE",
                            noc_id=spec.noc.write_noc,
                            src_space="L1",
                            dst_space="DRAM",
                            addr=staging_l1_addr,
                            size_bytes=eslot.row_stride,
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

        h_in_emit = st.im2col_attrs.get("h_in", 0)
        w_in_emit = st.im2col_attrs.get("w_in", 0)
        c_in_emit = st.im2col_attrs.get("c_in", 0)
        h_out_emit = st.im2col_attrs.get("h_out", 0)
        w_out_emit = st.im2col_attrs.get("w_out", 0)
        if st.op_kind == "TRANSPOSE":
            if in_slot is not None:
                h_in_emit, w_in_emit, c_in_emit = in_slot.num_rows, in_slot.num_cols, in_slot.channels
            if out_slot is not None:
                h_out_emit, w_out_emit = out_slot.num_rows, out_slot.num_cols
        elif st.op_kind == "SLICE":
            if in_slot is not None and in_slot.channels == (st.slice_src_cols or k_log):
                h_in_emit, w_in_emit, c_in_emit = in_slot.num_rows, in_slot.num_cols, in_slot.channels
            if out_slot is not None and out_slot.channels == n_log and out_slot.num_rows * out_slot.num_cols == m_log:
                h_out_emit, w_out_emit = out_slot.num_rows, out_slot.num_cols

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
                im2col_h_in=h_in_emit,
                im2col_w_in=w_in_emit,
                im2col_c_in=c_in_emit,
                im2col_h_out=h_out_emit,
                im2col_w_out=w_out_emit,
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
                attn_fpu=(st.op_kind == "FLASH_ATTN" and k_log >= 16 and 0 < st.head_dim <= 256),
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
                src2_in_dram=src2_in_dram,
                src2_dram_base=src2_slot.base if src2_slot is not None else 0,
                src2_dram_row_stride=src2_slot.row_stride if src2_slot is not None else 0,
                src2_dram_rows_per_stripe=src2_slot.rows_per_stripe if src2_slot is not None else 1,
                aux_in_dram=aux_in_dram,
                aux_dram_base=aux_dram_base,
                aux_dram_bytes=aux_dram_bytes,
                aux_param=st.aux_param,
                aux_param2=st.aux_param2,
                rope_style=st.rope_style,
                slice_dim=st.slice_dim,
                slice_start=st.slice_start,
                slice_len=st.slice_len,
                slice_src_rows=st.slice_src_rows,
                slice_src_cols=st.slice_src_cols,
                transpose_perm=list(st.transpose_perm),
                transpose_in_shape=list(st.transpose_in_shape),
                scalar_const=st.scalar_const,
                scalar_const2=st.scalar_const2,
                src1_rows=st.src1_rows,
                src1_cols=st.src1_cols,
                batch_views=st.batch_views,
                extra_out_dram_bases=[es.base for es in extra_out_slots if es is not None] if out_in_dram else [],
                extra_out_dram_row_strides=[es.row_stride for es in extra_out_slots if es is not None] if out_in_dram else [],
                extra_out_dram_rows_per_stripe=[es.rows_per_stripe for es in extra_out_slots if es is not None] if out_in_dram else [],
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

    const_param_slots: List[Dict[str, Any]] = []
    for dkey, (rep_tname, p_key) in const_dedup_rep.items():
        slot = ro_const_by_key[dkey]
        const_param_slots.append(
            {
                "tensor_name": rep_tname,
                "param_key": p_key,
                "shape": list(tensor_map[rep_tname].shape),
                "dram_base": slot.base,
                "row_stride": slot.row_stride,
                "rows_per_stripe": slot.rows_per_stripe,
                "num_rows": slot.num_rows,
                "num_cols": slot.num_cols,
                "channels": slot.channels,
                "h": slot.num_rows,
                "w": slot.num_cols,
                "c": slot.channels,
                "h_rows": slot.num_rows,
                "row_elems": slot.num_cols * slot.channels,
                "elems": slot.num_rows * slot.num_cols * slot.channels,
                "num_stripes": slot.num_stripes,
                "per_channel_bytes": slot.per_channel_bytes,
            }
        )

    def _build_io_slot_dict(tname: str) -> Dict[str, Any]:
        slot = all_dram_slots.get(tname)
        hw_t = tensor_hw.get(tname, _tensor_rows_cols(graph.tensors[tname].shape))
        h_v = slot.num_rows if slot is not None else hw_t[0]
        w_v = slot.num_cols if slot is not None else hw_t[1]
        c_v = slot.channels if slot is not None else graph.tensors[tname].shape[-1]
        return {
            "tensor_name": tname,
            "shape": list(graph.tensors[tname].shape),
            "in_dram": slot is not None,
            "dram_base": slot.base if slot is not None else 0,
            "row_stride": slot.row_stride if slot is not None else 0,
            "rows_per_stripe": slot.rows_per_stripe if slot is not None else 1,
            "num_rows": h_v,
            "num_cols": w_v,
            "channels": c_v,
            "h": h_v,
            "w": w_v,
            "c": c_v,
            "h_rows": h_v,
            "row_elems": w_v * c_v,
            "elems": h_v * w_v * c_v,
            "num_stripes": slot.num_stripes if slot is not None else 0,
            "per_channel_bytes": slot.per_channel_bytes if slot is not None else 0,
            "l1_addr": scratch.tensor_addrs.get(tname, 0),
        }

    tier3_inputs = [_build_io_slot_dict(tname) for tname in graph.inputs]
    tier3_outputs = [_build_io_slot_dict(tname) for tname in graph.outputs]

    weight_layers = [lyr for lyr in layers if lyr.op_kind in ("CONV2D_STREAM", "LINEAR_FUSED")]
    conv_stream_layers = [lyr for lyr in layers if lyr.op_kind == "CONV2D_STREAM"]
    pinned_layers = sum(1 for lyr in weight_layers if lyr.l1_pinned)
    max_scratch_end = max((r.end for r in scratch.regions), default=arena_base)
    peak_scratch_used = max_scratch_end - arena_base
    persistent_used = sum(r.size for r in base_regions + weight_regions)

    in_top = all_dram_slots.get(graph.inputs[0])
    out_top = all_dram_slots.get(graph.outputs[0])
    readonly_start = align_up(max_weight_dram_end, 4096) if (const_specs or aux_specs) else max_weight_dram_end
    readonly_bytes_per_ch = max(0, readonly_dram_end - readonly_start)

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
        "weight_dram_end": max_weight_dram_end,
        "readonly_dram_start_offset": readonly_start,
        "readonly_dram_end_offset": readonly_dram_end,
        "readonly_dram_per_channel_bytes": readonly_bytes_per_ch,
        "const_param_slot_count": len(const_param_slots),
        "aux_dram_blob_count": len(aux_dram_map),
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
        const_param_slots=const_param_slots,
        tier3_inputs=tier3_inputs,
        tier3_outputs=tier3_outputs,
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
    const_tensor_params: Dict[str, str] = {}

    steps = _lower_dag_to_steps(
        graph,
        tensor_map,
        tier3_mode=False,
        const_tensor_params=const_tensor_params,
    )
    if not steps:
        raise ValueError("Graph contains zero schedulable steps")

    def _step_requires_tier3(st: _RawStep) -> bool:
        if st.op_kind in ("SLICE", "TRANSPOSE"):
            return True
        if st.op_kind == "ROPE" and st.rope_style != "THETA":
            return True
        if st.op_kind == "NORM" and (
            st.aux_param is not None or st.aux_param2 is not None or st.head_dim > 0
        ):
            return True
        if st.op_kind == "GATHER" and st.aux_param is not None and not st.weight_param:
            return True
        if st.op_kind == "GRID_SAMPLE" and (st.batch_views > 1 or str(st.gated_mode).upper().endswith("_NCHW")):
            return True
        if st.op_kind == "GATED_ACT" and st.gated_mode in ("SCALE", "ADD_CONST", "CLAMP", "NEG"):
            return True
        if st.op_kind == "GATED_ACT" and st.gated_mode in ("ADD", "MUL", "SUB", "DIV"):
            m_o, n_o = _tensor_rows_cols(tensor_map[st.output_tensor].shape)
            if (st.src1_rows > 0 and st.src1_rows != m_o) or (st.src1_cols > 0 and st.src1_cols != n_o):
                return True
        return False

    if (
        bool(const_tensor_params)
        or len(graph.outputs) > 1
        or any(_step_requires_tier3(st) for st in steps)
    ):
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
    steps = _dedup_pure_steps(steps, tensor_map, set(graph.outputs))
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
        in_sh_eff = st.in_logical_shape if st.in_logical_shape is not None else list(tensor_map[st.input_tensor].shape)
        m_in, k_log = _tensor_rows_cols(in_sh_eff)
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
            k_sh_eff = st.src1_logical_shape if st.src1_logical_shape is not None else list(tensor_map[st.src1_tensor].shape)
            seq_kv, _ = _tensor_rows_cols(k_sh_eff)
            k_log = seq_kv
        elif st.op_kind == "SLICE":
            if st.slice_dim == 0:
                m_log = st.slice_len
                n_log = st.slice_src_cols
                k_log = st.slice_src_cols
            else:
                m_log = st.slice_src_rows
                n_log = st.slice_len
                k_log = st.slice_src_cols
        elif st.op_kind == "BMM":
            k_log = max(1, int(st.head_dim))
        elif st.op_kind == "GATHER":
            k_log = max(1, int(st.im2col_attrs.get("h_in", k_log)))
        elif st.op_kind == "CONCAT_C":
            c_tot = st.concat_c0 + st.concat_c1
            if c_tot > 0 and c_tot != n0_log and (m_out * n0_log) % c_tot == 0:
                n_log = c_tot
                m_log = (m_out * n0_log) // c_tot
        elif st.op_kind in ("POOL2D", "RESIZE"):
            h_o = int(st.im2col_attrs.get("h_out", 0))
            w_o = int(st.im2col_attrs.get("w_out", 0))
            c_i = int(st.im2col_attrs.get("c_in", 0))
            if h_o > 0 and w_o > 0 and c_i > 0 and h_o * w_o * c_i == m_out * n0_log:
                m_log = h_o * w_o
                n_log = c_i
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
                aux_param=st.aux_param,
                aux_param2=st.aux_param2,
                rope_style=st.rope_style,
                scalar_const=st.scalar_const,
                scalar_const2=st.scalar_const2,
                src1_rows=st.src1_rows,
                src1_cols=st.src1_cols,
                batch_views=st.batch_views,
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
