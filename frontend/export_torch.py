# SPDX-License-Identifier: Apache-2.0
"""Stage 1: PyTorch (torch.export) -> static batch=1 AT-Graph exporter.

Supports general multi-branch SSA DAGs across the complete 4-layer model-agnostic basis:
  - Layer 1 (Semantic Pattern Lifting): unfused RMSNorm (pow/mul -> mean -> add_eps -> rsqrt
    -> mul -> optional affine/1+w, with optional float32 casts) -> RMSNorm;
    RMSNorm(x) * (1 + scale) + shift -> AdaRMSNorm; per-head reshaped RMSNorm -> QKNorm;
    precomputed-table half-split and rotate_half RoPE -> flat RoPE;
    Mul(GELU/SiLU(g), u) -> GeGLU/SwiGLU; fused-projection split and layout simplification
  - Layer 2 (Static Constant Folding & Core ATen Canonical Decomposition): compile-time
    constant folding for arange/linspace/full/zeros/ones/scalar_tensor and pure-constant
    expressions; canonical lowerings for stack, select, expand, mean, rsub, div, index,
    and canonical SFPU math primitives (Rcp, Rsqrt, Exp, Log, Pow, Tanh, Sin, Cos, Erf,
    Div, Broadcast, ReduceMean); automatic Core ATen decomposition fallback for unseen ops
  - Contractions & Spatial: Linear, BatchedMatMul, Conv2d (standard & grouped/dilated),
    DepthwiseConv2d, BatchNorm2d, Pool2d, Resize, GridSample, Embedding, Gather, Slice,
    Concat, Pad, Softmax, ReduceSum, ReduceMax, ScaledDotProductAttn, CrossAttn, RoPE, QKNorm
  - FP32 pre-quantization algebraic folding + numerical verification vs eager PyTorch
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import operator
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union
import numpy as np
import torch

from frontend.fold_fp32 import eval_at_graph_fp32, fold_batchnorm_and_lower_conv2d, fold_norm_into_linear
from ir.at_graph import ATGraph, OpNode, TensorDesc

_GRID_SAMPLE_MODES = {0: "bilinear", 1: "nearest", 2: "bicubic"}
_GRID_SAMPLE_PADS = {0: "zeros", 1: "border", 2: "reflection"}

# Exact set of canonical ATen / custom op targets lowered directly by export_pytorch_model
# (via Layer 1 lifting, Layer 2 static constant folding / canonical decomposition, or direct emit).
EXPORTER_SUPPORTED_ATEN_OPS: FrozenSet[str] = frozenset({
    # Contractions
    "aten.linear.default",
    "aten.mm.default",
    "aten.addmm.default",
    "aten.matmul.default",
    "aten.bmm.default",
    "aten.conv2d.default",
    "aten.convolution.default",
    # Normalizations
    "aten.layer_norm.default",
    "aten.native_layer_norm.default",
    "aten.rms_norm.default",
    "aten.batch_norm.default",
    "aten._native_batch_norm_legit_no_training.default",
    "aten.cudnn_batch_norm.default",
    # Attention & positional encodings
    "tt_auturbo.rope.default",
    "aten.scaled_dot_product_attention.default",
    "aten._scaled_dot_product_flash_attention_for_cpu.default",
    # Spatial, pooling, indexing, data movement
    "aten.max_pool2d.default",
    "aten.max_pool2d_with_indices.default",
    "aten.avg_pool2d.default",
    "aten.adaptive_avg_pool2d.default",
    "aten._adaptive_avg_pool2d.default",
    "aten.upsample_nearest2d.vec",
    "aten.upsample_nearest2d.default",
    "aten.upsample_bilinear2d.vec",
    "aten.upsample_bilinear2d.default",
    "aten.grid_sampler_2d.default",
    "aten.grid_sampler.default",
    "aten.embedding.default",
    "aten.index_select.default",
    "aten.gather.default",
    "aten.index.Tensor",
    "aten._unsafe_index.Tensor",
    "aten.cat.default",
    "aten.stack.default",
    "aten.slice.Tensor",
    "aten.narrow.default",
    "aten.split.Tensor",
    "aten.split_with_sizes.default",
    "aten.chunk.default",
    "aten.select.int",
    "aten.expand.default",
    "aten.expand_copy.default",
    "aten.broadcast_to.default",
    "aten.constant_pad_nd.default",
    "aten.pad.default",
    # Activations, elementwise & canonical SFPU math
    "aten.gelu.default",
    "aten.hardswish.default",
    "aten.hardswish_.default",
    "aten.silu.default",
    "aten.silu_.default",
    "aten.leaky_relu.default",
    "aten.relu.default",
    "aten.relu_.default",
    "aten.sigmoid.default",
    "aten.sigmoid_.default",
    "aten.tanh.default",
    "aten.tanh_.default",
    "aten.abs.default",
    "aten.abs_.default",
    "aten.neg.default",
    "aten.neg_.default",
    "aten.clamp.default",
    "aten.clamp.Tensor",
    "aten.clamp_min.default",
    "aten.clamp_max.default",
    "aten.hardtanh.default",
    "aten.hardtanh_.default",
    "aten.add.Tensor",
    "aten.add_.Tensor",
    "aten.add.Scalar",
    "aten.add_.Scalar",
    "aten.sub.Tensor",
    "aten.sub_.Tensor",
    "aten.sub.Scalar",
    "aten.sub_.Scalar",
    "aten.rsub.Scalar",
    "aten.rsub.Tensor",
    "aten.mul.Tensor",
    "aten.mul_.Tensor",
    "aten.mul.Scalar",
    "aten.mul_.Scalar",
    "aten.div.Tensor",
    "aten.div.Scalar",
    "aten.true_divide.Tensor",
    "aten.true_divide.Scalar",
    "aten.divide.Tensor",
    "aten.divide.Scalar",
    "aten.reciprocal.default",
    "aten.rsqrt.default",
    "aten.sqrt.default",
    "aten.exp.default",
    "aten.log.default",
    "aten.pow.Tensor_Scalar",
    "aten.pow.Tensor_Tensor",
    "aten.sin.default",
    "aten.cos.default",
    "aten.erf.default",
    # Reductions & softmax
    "aten._softmax.default",
    "aten.softmax.int",
    "aten._log_softmax.default",
    "aten.log_softmax.int",
    "aten.sum.dim_IntList",
    "aten.sum.default",
    "aten.mean.dim",
    "aten.mean.default",
    "aten.amax.default",
    "aten.max.dim",
    # Static constant creation (Layer 2 compile-time constant folding)
    "aten.arange.default",
    "aten.arange.start",
    "aten.arange.start_step",
    "aten.linspace.default",
    "aten.full.default",
    "aten.full_like.default",
    "aten.zeros.default",
    "aten.zeros_like.default",
    "aten.ones.default",
    "aten.ones_like.default",
    "aten.scalar_tensor.default",
    # Shape / layout views & dtype casts
    "aten.view.default",
    "aten._unsafe_view.default",
    "aten.reshape.default",
    "aten.flatten.using_ints",
    "aten.unsqueeze.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.contiguous.default",
    "aten.clone.default",
    "aten.detach.default",
    "aten.detach_.default",
    "aten.alias.default",
    "aten.transpose.int",
    "aten.permute.default",
    "aten.t.default",
    "aten.to.dtype",
    "aten.to.dtype_layout",
    "aten._to_copy.default",
    "aten.copy.default",
    "aten.lift_fresh_copy.default",
})

_NOOP_ASSERT_ATENS: FrozenSet[str] = frozenset({
    "aten._assert_tensor_metadata.default",
    "aten._assert_scalar.default",
    "aten._assert_async.msg",
    "aten.sym_constrain_range.default",
    "aten.sym_constrain_range_for_size.default",
})

_CONST_CREATION_ATENS: FrozenSet[str] = frozenset({
    "aten.arange.default",
    "aten.arange.start",
    "aten.arange.start_step",
    "aten.linspace.default",
    "aten.full.default",
    "aten.full_like.default",
    "aten.zeros.default",
    "aten.zeros_like.default",
    "aten.ones.default",
    "aten.ones_like.default",
    "aten.scalar_tensor.default",
})

_CONST_FOLDABLE_ATENS: FrozenSet[str] = _CONST_CREATION_ATENS | frozenset({
    "aten.lift_fresh_copy.default",
    "aten.to.dtype",
    "aten.to.dtype_layout",
    "aten._to_copy.default",
    "aten.copy.default",
    "aten.clone.default",
    "aten.detach.default",
    "aten.detach_.default",
    "aten.alias.default",
    "aten.contiguous.default",
    "aten.view.default",
    "aten._unsafe_view.default",
    "aten.reshape.default",
    "aten.flatten.using_ints",
    "aten.unsqueeze.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.transpose.int",
    "aten.permute.default",
    "aten.t.default",
    "aten.slice.Tensor",
    "aten.narrow.default",
    "aten.select.int",
    "aten.expand.default",
    "aten.expand_copy.default",
    "aten.broadcast_to.default",
    "aten.cat.default",
    "aten.stack.default",
    "aten.index_select.default",
    "aten.gather.default",
    "aten.index.Tensor",
    "aten._unsafe_index.Tensor",
    "aten.add.Tensor",
    "aten.add.Scalar",
    "aten.sub.Tensor",
    "aten.sub.Scalar",
    "aten.rsub.Scalar",
    "aten.rsub.Tensor",
    "aten.mul.Tensor",
    "aten.mul.Scalar",
    "aten.div.Tensor",
    "aten.div.Scalar",
    "aten.true_divide.Tensor",
    "aten.true_divide.Scalar",
    "aten.divide.Tensor",
    "aten.divide.Scalar",
    "aten.pow.Tensor_Scalar",
    "aten.pow.Tensor_Tensor",
    "aten.neg.default",
    "aten.abs.default",
    "aten.reciprocal.default",
    "aten.rsqrt.default",
    "aten.sqrt.default",
    "aten.exp.default",
    "aten.log.default",
    "aten.tanh.default",
    "aten.sin.default",
    "aten.cos.default",
    "aten.erf.default",
    "aten.sigmoid.default",
    "aten.relu.default",
    "aten.silu.default",
    "aten.gelu.default",
    "aten.clamp.default",
    "aten.clamp.Tensor",
    "aten.clamp_min.default",
    "aten.clamp_max.default",
    "aten.hardtanh.default",
    "aten.sum.dim_IntList",
    "aten.sum.default",
    "aten.mean.dim",
    "aten.mean.default",
    "aten.amax.default",
})

_V1_EVAL_OPS = frozenset({
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "GELU",
    "SiLU",
    "ReLU",
    "LeakyReLU",
    "HardSwish",
    "Sigmoid",
    "Abs",
    "Neg",
    "Clamp",
    "Scale",
    "AddConst",
    "Sub",
    "Add",
    "Mul",
    "GeGLU",
    "SwiGLU",
    "RoPE",
    "ScaledDotProductAttn",
    "BatchedMatMul",
    "Im2Col",
    "Concat",
    "Reshape",
})


@torch.library.custom_op("tt_auturbo::rope", mutates_args=())
def tt_auturbo_rope(x: torch.Tensor, num_heads: int, head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Split-half Rotary Position Embedding on flat [1, S, num_heads * head_dim] tensor."""
    orig_shape = x.shape
    seq = x.shape[-2]
    xr = x.reshape(seq, num_heads, head_dim)
    half = head_dim // 2
    pos = torch.arange(seq, device=x.device, dtype=torch.float32)[:, None]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    ang = pos * inv_freq[None, :]
    c = torch.cos(ang)[:, None, :]
    s = torch.sin(ang)[:, None, :]
    x1, x2 = xr[:, :, :half], xr[:, :, half:]
    y = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return y.reshape(orig_shape).to(x.dtype)


@tt_auturbo_rope.register_fake
def _tt_auturbo_rope_fake(x: torch.Tensor, num_heads: int, head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    return torch.empty_like(x)


def _tensor_shape(node: torch.fx.Node) -> List[int]:
    val = node.meta.get("val")
    if val is None:
        raise ValueError(f"FX node {node.name} lacks shape metadata")
    if isinstance(val, (tuple, list)):
        val = val[0]
    return [int(d) for d in val.shape]


def _tensor_dtype_str(node: torch.fx.Node) -> str:
    val = node.meta.get("val")
    if isinstance(val, (tuple, list)):
        val = val[0]
    if val is None or not hasattr(val, "dtype"):
        return "FP32"
    dt = val.dtype
    if dt == torch.int64:
        return "INT64"
    if dt == torch.int32:
        return "INT32"
    if dt == torch.int16:
        return "INT16"
    if dt == torch.int8:
        return "INT8"
    if dt == torch.uint8:
        return "UINT8"
    if dt == torch.bool:
        return "BOOL"
    return "FP32"


def _torch_to_numpy_preserve_int(tensor: torch.Tensor) -> np.ndarray:
    cpu = tensor.detach().cpu()
    if cpu.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
        return np.ascontiguousarray(cpu.numpy())
    return np.ascontiguousarray(cpu.numpy().astype(np.float32))


def _pair(val: Any, default: Sequence[int]) -> List[int]:
    if val is None:
        return [int(default[0]), int(default[1])]
    if isinstance(val, int):
        return [int(val), int(val)]
    seq = list(val)
    if len(seq) == 0:
        return [int(default[0]), int(default[1])]
    if len(seq) == 1:
        return [int(seq[0]), int(seq[0])]
    return [int(seq[0]), int(seq[1])]


def _normalize_slice_bounds(start: Any, end: Any, step: Any, dim_size: int) -> Tuple[int, int, int]:
    st_i = None if start is None else int(start)
    en_i = None if end is None else int(end)
    sp_i = 1 if step is None else int(step)
    s0, e0, p0 = slice(st_i, en_i, sp_i).indices(dim_size)
    return int(s0), int(e0), int(p0)


def _numpy_dtype_str(arr: np.ndarray) -> str:
    dt = arr.dtype
    if dt == np.int64:
        return "INT64"
    if dt == np.int32:
        return "INT32"
    if dt == np.int16:
        return "INT16"
    if dt == np.int8:
        return "INT8"
    if dt == np.uint8:
        return "UINT8"
    if dt == np.bool_:
        return "BOOL"
    return "FP32"


def _canonical_fx_target(target: Any) -> str:
    if target is operator.getitem:
        return "operator.getitem"
    raw = str(target)
    if raw.startswith("aten.") or raw.startswith("tt_auturbo.") or raw.startswith("prims."):
        return raw
    mod = getattr(target, "__module__", "")
    name = getattr(target, "__name__", raw)
    if mod and not name.startswith(mod):
        return f"{mod}.{name}"
    return name


def _has_unhandled_fx_ops(gm: torch.fx.GraphModule) -> bool:
    for fx_node in gm.graph.nodes:
        if fx_node.op != "call_function":
            continue
        if fx_node.target is operator.getitem:
            continue
        canon = _canonical_fx_target(fx_node.target)
        if canon in _NOOP_ASSERT_ATENS or canon in EXPORTER_SUPPORTED_ATEN_OPS:
            continue
        return True
    return False


def _build_core_aten_decomp_table() -> Dict[Any, Callable[..., Any]]:
    """Build Core ATen decomposition table excluding ops preserved for direct lowering."""
    from torch._decomp import core_aten_decompositions

    raw_table = core_aten_decompositions()
    filtered: Dict[Any, Callable[..., Any]] = {}
    for op_overload, fn in raw_table.items():
        canon = _canonical_fx_target(op_overload)
        if canon in EXPORTER_SUPPORTED_ATEN_OPS or canon in _NOOP_ASSERT_ATENS:
            continue
        filtered[op_overload] = fn
    return filtered


def _try_fold_const_fx_node(
    fx_node: torch.fx.Node,
    const_env: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    """Compile-time constant folding for creation ops and pure-constant sub-expressions."""
    canon = _canonical_fx_target(fx_node.target)
    if canon not in _CONST_FOLDABLE_ATENS:
        return None

    val = fx_node.meta.get("val")
    out_tensor_meta = val[0] if isinstance(val, (tuple, list)) and val else val
    out_shape = [int(d) for d in out_tensor_meta.shape] if isinstance(out_tensor_meta, torch.Tensor) else None
    out_numel = int(math.prod(out_shape)) if out_shape is not None else 0
    out_dtype = out_tensor_meta.dtype if isinstance(out_tensor_meta, torch.Tensor) else None

    if canon in ("aten.zeros_like.default", "aten.ones_like.default", "aten.full_like.default"):
        if out_shape is None or out_numel > 65536:
            return None
        dt = out_dtype if out_dtype is not None else torch.float32
        with torch.no_grad():
            if canon == "aten.zeros_like.default":
                t_out = torch.zeros(out_shape, dtype=dt)
            elif canon == "aten.ones_like.default":
                t_out = torch.ones(out_shape, dtype=dt)
            else:
                fill_val = fx_node.args[1] if len(fx_node.args) > 1 else 0
                t_out = torch.full(out_shape, fill_val, dtype=dt)
        return _torch_to_numpy_preserve_int(t_out)

    if canon in ("aten.full.default", "aten.zeros.default", "aten.ones.default") and out_numel > 65536:
        return None

    # Verify all FX node operands exist in const_env.
    def _all_const(obj: Any) -> bool:
        if isinstance(obj, torch.fx.Node):
            return obj.name in const_env
        if isinstance(obj, (list, tuple)):
            return all(_all_const(item) for item in obj)
        return True

    if not _all_const(fx_node.args) or not all(_all_const(v) for v in fx_node.kwargs.values()):
        return None

    if canon in ("aten.expand.default", "aten.expand_copy.default", "aten.broadcast_to.default"):
        src_arg = fx_node.args[0]
        if isinstance(src_arg, torch.fx.Node) and src_arg.name in const_env:
            src_size = int(const_env[src_arg.name].size)
            if out_numel > 65536 and out_numel > 16 * max(1, src_size):
                return None

    def _to_cpu_arg(obj: Any) -> Any:
        if isinstance(obj, torch.fx.Node):
            return torch.from_numpy(np.array(const_env[obj.name], copy=True))
        if isinstance(obj, list):
            return [_to_cpu_arg(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu_arg(item) for item in obj)
        if isinstance(obj, torch.device):
            return torch.device("cpu")
        return obj

    cpu_args = tuple(_to_cpu_arg(a) for a in fx_node.args)
    cpu_kwargs: Dict[str, Any] = {}
    for k, v in fx_node.kwargs.items():
        if k == "device":
            cpu_kwargs[k] = torch.device("cpu")
        elif k == "pin_memory":
            cpu_kwargs[k] = False
        else:
            cpu_kwargs[k] = _to_cpu_arg(v)

    with torch.no_grad():
        res = fx_node.target(*cpu_args, **cpu_kwargs)
    if isinstance(res, torch.Tensor):
        return _torch_to_numpy_preserve_int(res)
    return None


def _dce_at_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Eliminate nodes unreachable from graph outputs and prune unused tensors/params."""
    producer_of: Dict[str, OpNode] = {}
    for node in graph.nodes:
        for o in node.outputs:
            producer_of[o] = node

    live_ops: Set[str] = set()
    stack = list(graph.outputs)
    while stack:
        t = stack.pop()
        prod = producer_of.get(t)
        if prod is not None and prod.op_id not in live_ops:
            live_ops.add(prod.op_id)
            stack.extend(prod.inputs)

    pruned_nodes = [n for n in graph.nodes if n.op_id in live_ops]
    used_tensors = set(graph.inputs) | set(graph.outputs)
    used_params: Set[str] = set()
    for n in pruned_nodes:
        used_tensors.update(n.inputs)
        used_tensors.update(n.outputs)
        used_params.update(n.params.values())

    out = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors={k: v for k, v in graph.tensors.items() if k in used_tensors},
        nodes=pruned_nodes,
        folded_transforms=list(graph.folded_transforms),
        metadata=dict(graph.metadata),
    )
    out.validate()
    return out, {k: v for k, v in params.items() if k in used_params}


def _lift_unfused_rmsnorm(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Layer 1 model-agnostic lifter for unfused RMSNorm and AdaRMSNorm subgraphs.

    Recognizes any unfused RMSNorm sequence:
      ``sq = x*x | pow(x, 2) -> m = mean(sq, dim=-1, keepdim=True) -> m_eps = m + eps
        -> r = rsqrt(m_eps) | 1/sqrt(m_eps) -> normed = x * r [-> normed * static_gamma]``
    and lifts it into a single ``RMSNorm`` node. Subsequently lifts any
    ``RMSNorm(x) * (1 + scale) + shift`` sequence into a single ``AdaRMSNorm`` node.
    """
    params_out: Dict[str, np.ndarray] = dict(params)
    folded_logs = list(graph.folded_transforms)
    graph_outputs_set = set(graph.outputs)

    def _is_const_bcast(nd: Optional[OpNode]) -> bool:
        return nd is not None and nd.op_type == "Broadcast" and len(nd.inputs) == 0 and "const" in nd.params

    def _scalar_const_val(t_name: str, prod_of: Dict[str, OpNode]) -> Optional[float]:
        nd = prod_of.get(t_name)
        if _is_const_bcast(nd) and nd is not None:
            arr = params_out[nd.params["const"]]
            if arr.size == 1:
                return float(arr.reshape(-1)[0])
        return None

    def _extract_rms_eps(
        r_node: Optional[OpNode],
        prod_of: Dict[str, OpNode],
    ) -> Optional[Tuple[str, float]]:
        if r_node is None:
            return None
        m_eps_t: Optional[str] = None
        if r_node.op_type == "Rsqrt" and len(r_node.inputs) == 1:
            m_eps_t = r_node.inputs[0]
        elif r_node.op_type == "Rcp" and len(r_node.inputs) == 1:
            sq_root = prod_of.get(r_node.inputs[0])
            if sq_root is not None and sq_root.op_type == "Mul" and len(sq_root.inputs) == 2:
                for a_t, b_t in ((sq_root.inputs[0], sq_root.inputs[1]), (sq_root.inputs[1], sq_root.inputs[0])):
                    bn = prod_of.get(b_t)
                    if bn is not None and bn.op_type == "Rsqrt" and len(bn.inputs) == 1:
                        src_r = bn.inputs[0]
                        if src_r == a_t:
                            m_eps_t = a_t
                            break
                        cn = prod_of.get(src_r)
                        if cn is not None and cn.op_type == "Clamp" and cn.inputs[0] == a_t:
                            m_eps_t = a_t
                            break
        if m_eps_t is None:
            return None
        add_node = prod_of.get(m_eps_t)
        if add_node is None:
            return None
        eps: Optional[float] = None
        m_t: Optional[str] = None
        if add_node.op_type == "AddConst" and len(add_node.inputs) == 1:
            eps = float(add_node.attrs.get("beta", 0.0))
            m_t = add_node.inputs[0]
        elif add_node.op_type == "Add" and len(add_node.inputs) == 2:
            c0 = _scalar_const_val(add_node.inputs[0], prod_of)
            c1 = _scalar_const_val(add_node.inputs[1], prod_of)
            if c1 is not None:
                eps, m_t = c1, add_node.inputs[0]
            elif c0 is not None:
                eps, m_t = c0, add_node.inputs[1]
        if eps is None or m_t is None or eps <= 0.0:
            return None
        return m_t, eps

    def _matches_lastdim_mean_sq(
        m_t: str,
        x_t: str,
        x_shape: Sequence[int],
        prod_of: Dict[str, OpNode],
    ) -> bool:
        x_rank = len(x_shape)
        if x_rank == 0:
            return False
        last_dim = int(x_shape[-1])
        if last_dim <= 0:
            return False
        m_node = prod_of.get(m_t)
        if m_node is None:
            return False
        sq_t: Optional[str] = None
        if m_node.op_type == "ReduceMean" and len(m_node.inputs) == 1:
            if not bool(m_node.attrs.get("keepdim", False)):
                return False
            axes = m_node.attrs.get("axes")
            if axes is None or len(axes) != 1 or (int(axes[0]) % x_rank) != (x_rank - 1):
                return False
            sq_t = m_node.inputs[0]
        elif m_node.op_type == "Scale" and len(m_node.inputs) == 1:
            expected_alpha = 1.0 / float(last_dim)
            alpha = float(m_node.attrs.get("alpha", 0.0))
            if abs(alpha - expected_alpha) > 1e-6 * max(1.0, expected_alpha):
                return False
            s_node = prod_of.get(m_node.inputs[0])
            if s_node is None or s_node.op_type != "ReduceSum" or len(s_node.inputs) != 1:
                return False
            if not bool(s_node.attrs.get("keepdim", False)):
                return False
            axes = s_node.attrs.get("axes")
            if axes is None or len(axes) != 1 or (int(axes[0]) % x_rank) != (x_rank - 1):
                return False
            sq_t = s_node.inputs[0]
        if sq_t is None:
            return False
        sq_node = prod_of.get(sq_t)
        if sq_node is None:
            return False
        if sq_node.op_type == "Mul" and len(sq_node.inputs) == 2 and sq_node.inputs[0] == x_t and sq_node.inputs[1] == x_t:
            return True
        if (
            sq_node.op_type == "Pow"
            and len(sq_node.inputs) == 1
            and sq_node.inputs[0] == x_t
            and abs(float(sq_node.attrs.get("exponent", 0.0)) - 2.0) < 1e-7
        ):
            return True
        return False

    def _ensure_1d_gamma(param_key: str, last_dim: int) -> str:
        arr = params_out[param_key]
        if arr.ndim == 1 and arr.shape[0] == last_dim and arr.dtype == np.float32:
            return param_key
        new_key = f"{param_key}.rmsnorm_1d"
        idx_k = 0
        while new_key in params_out:
            idx_k += 1
            new_key = f"{param_key}.rmsnorm_1d_{idx_k}"
        params_out[new_key] = np.ascontiguousarray(arr.reshape(last_dim), dtype=np.float32)
        return new_key

    # Pass 1A: Lift unfused RMSNorm subgraphs -> RMSNorm.
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    replacements: Dict[str, OpNode] = {}
    for n in graph.nodes:
        if n.op_type != "Mul" or len(n.inputs) != 2:
            continue
        matched: Optional[Tuple[str, float, Optional[str]]] = None
        out_t = n.outputs[0]
        out_sh = graph.tensors[out_t].shape
        for x_t, rhs_t in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
            if graph.tensors[x_t].shape != out_sh:
                continue
            rhs_node = prod_of.get(rhs_t)
            direct = _extract_rms_eps(rhs_node, prod_of)
            if direct is not None:
                m_t, eps = direct
                if _matches_lastdim_mean_sq(m_t, x_t, out_sh, prod_of):
                    matched = (x_t, eps, None)
                    break
            if rhs_node is not None and rhs_node.op_type == "Mul" and len(rhs_node.inputs) == 2:
                for ra_t, wa_t in ((rhs_node.inputs[0], rhs_node.inputs[1]), (rhs_node.inputs[1], rhs_node.inputs[0])):
                    wa_node = prod_of.get(wa_t)
                    if not _is_const_bcast(wa_node) or wa_node is None:
                        continue
                    w_arr = params_out[wa_node.params["const"]]
                    if w_arr.size != int(out_sh[-1]):
                        continue
                    prescaled = _extract_rms_eps(prod_of.get(ra_t), prod_of)
                    if prescaled is not None:
                        m_t, eps = prescaled
                        if _matches_lastdim_mean_sq(m_t, x_t, out_sh, prod_of):
                            matched = (x_t, eps, wa_node.params["const"])
                            break
                if matched is not None:
                    break
        if matched is None:
            continue

        x_t, eps, inline_w_key = matched
        last_dim = int(out_sh[-1])
        target_node = n
        weight_key: Optional[str] = inline_w_key

        if weight_key is None and out_t not in graph_outputs_set and len(consumers[out_t]) == 1:
            cons_node = consumers[out_t][0]
            if cons_node.op_type == "Mul" and len(cons_node.inputs) == 2:
                other_t = cons_node.inputs[1] if cons_node.inputs[0] == out_t else cons_node.inputs[0]
                other_node = prod_of.get(other_t)
                if _is_const_bcast(other_node) and other_node is not None:
                    w_arr = params_out[other_node.params["const"]]
                    if w_arr.size == last_dim and graph.tensors[cons_node.outputs[0]].shape == out_sh:
                        weight_key = other_node.params["const"]
                        target_node = cons_node

        rms_params: Dict[str, str] = {}
        affine_folded = True
        if weight_key is not None:
            rms_params["weight"] = _ensure_1d_gamma(weight_key, last_dim)
            affine_folded = False

        rms_op_id = target_node.op_id.replace("_mul", "_rmsnorm")
        if rms_op_id == target_node.op_id:
            rms_op_id = f"{target_node.op_id}_rmsnorm"
        replacements[target_node.op_id] = OpNode(
            op_id=rms_op_id,
            op_type="RMSNorm",
            inputs=[x_t],
            outputs=list(target_node.outputs),
            attrs={"eps": float(eps), "affine_folded": affine_folded},
            params=rms_params,
        )
        folded_logs.append(f"lift_rmsnorm:{rms_op_id}")

    if replacements:
        lifted_nodes = [replacements.get(n.op_id, n) for n in graph.nodes]
        mid_graph = ATGraph(
            model_name=graph.model_name,
            batch_size=graph.batch_size,
            inputs=list(graph.inputs),
            outputs=list(graph.outputs),
            tensors=dict(graph.tensors),
            nodes=lifted_nodes,
            folded_transforms=folded_logs,
            metadata=dict(graph.metadata),
        )
        graph, params_out = _dce_at_graph(mid_graph, params_out)
        folded_logs = list(graph.folded_transforms)

    # Pass 1B: Lift RMSNorm(x) * (1 + scale) + shift -> AdaRMSNorm(x, scale, shift).
    prod_of = {n.outputs[0]: n for n in graph.nodes}
    consumers = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    ada_replacements: Dict[str, OpNode] = {}
    for n in graph.nodes:
        if n.op_type != "Add" or len(n.inputs) != 2:
            continue
        out_sh = graph.tensors[n.outputs[0]].shape
        for scaled_t, shift_t in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
            if scaled_t in graph_outputs_set or len(consumers[scaled_t]) != 1:
                continue
            mul_sc = prod_of.get(scaled_t)
            if mul_sc is None or mul_sc.op_type != "Mul" or len(mul_sc.inputs) != 2:
                continue
            found_ada = False
            for normed_t, one_plus_t in ((mul_sc.inputs[0], mul_sc.inputs[1]), (mul_sc.inputs[1], mul_sc.inputs[0])):
                if normed_t in graph_outputs_set or len(consumers[normed_t]) != 1:
                    continue
                if one_plus_t in graph_outputs_set or len(consumers[one_plus_t]) != 1:
                    continue
                rms_nd = prod_of.get(normed_t)
                add1_nd = prod_of.get(one_plus_t)
                if rms_nd is None or rms_nd.op_type != "RMSNorm":
                    continue
                if add1_nd is None or add1_nd.op_type != "AddConst":
                    continue
                if abs(float(add1_nd.attrs.get("beta", 0.0)) - 1.0) > 1e-6:
                    continue
                x_t = rms_nd.inputs[0]
                scale_t = add1_nd.inputs[0]
                x_sh = graph.tensors[x_t].shape
                sc_sh = graph.tensors[scale_t].shape
                sh_sh = graph.tensors[shift_t].shape
                if (
                    out_sh != x_sh
                    or not sc_sh
                    or not sh_sh
                    or sc_sh[-1] != x_sh[-1]
                    or sh_sh[-1] != x_sh[-1]
                    or len(sc_sh) > len(x_sh)
                    or len(sh_sh) > len(x_sh)
                ):
                    continue
                ada_op_id = n.op_id.replace("_add", "_adarmsnorm")
                if ada_op_id == n.op_id:
                    ada_op_id = f"{n.op_id}_adarmsnorm"
                ada_replacements[n.op_id] = OpNode(
                    op_id=ada_op_id,
                    op_type="AdaRMSNorm",
                    inputs=[x_t, scale_t, shift_t],
                    outputs=list(n.outputs),
                    attrs={"eps": float(rms_nd.attrs.get("eps", 1e-5))},
                    params=dict(rms_nd.params),
                )
                folded_logs.append(f"lift_adarmsnorm:{ada_op_id}")
                found_ada = True
                break
            if found_ada:
                break

    if ada_replacements:
        ada_nodes = [ada_replacements.get(n.op_id, n) for n in graph.nodes]
        ada_graph = ATGraph(
            model_name=graph.model_name,
            batch_size=graph.batch_size,
            inputs=list(graph.inputs),
            outputs=list(graph.outputs),
            tensors=dict(graph.tensors),
            nodes=ada_nodes,
            folded_transforms=folded_logs,
            metadata=dict(graph.metadata),
        )
        graph, params_out = _dce_at_graph(ada_graph, params_out)

    return graph, params_out


def _fresh_tensor_name(base: str, tensors: Dict[str, TensorDesc]) -> str:
    if base not in tensors:
        return base
    idx = 1
    while f"{base}_{idx}" in tensors:
        idx += 1
    return f"{base}_{idx}"


def _fresh_op_id(base: str, used_ids: Set[str]) -> str:
    if base not in used_ids:
        used_ids.add(base)
        return base
    idx = 1
    while f"{base}_{idx}" in used_ids:
        idx += 1
    out = f"{base}_{idx}"
    used_ids.add(out)
    return out


def _extract_const_array(
    t_name: str,
    prod_of: Dict[str, OpNode],
    params: Dict[str, np.ndarray],
) -> Optional[Tuple[np.ndarray, Optional[str]]]:
    """Resolve a compile-time constant SSA tensor to ``(float32_ndarray, optional_param_key)``."""
    nd = prod_of.get(t_name)
    if nd is None:
        return None
    if nd.op_type == "Broadcast" and len(nd.inputs) == 0 and "const" in nd.params:
        pk = nd.params["const"]
        arr = np.asarray(params[pk], dtype=np.float32)
        target_sh = tuple(int(d) for d in nd.attrs.get("target_shape", arr.shape))
        if tuple(arr.shape) != target_sh:
            return np.ascontiguousarray(np.broadcast_to(arr, target_sh), dtype=np.float32), None
        return arr, pk
    if nd.op_type == "Broadcast" and len(nd.inputs) == 1:
        sub = _extract_const_array(nd.inputs[0], prod_of, params)
        if sub is None:
            return None
        arr, _ = sub
        target_sh = tuple(int(d) for d in nd.attrs["target_shape"])
        return np.ascontiguousarray(np.broadcast_to(arr, target_sh), dtype=np.float32), None
    if nd.op_type == "Reshape" and len(nd.inputs) == 1:
        sub = _extract_const_array(nd.inputs[0], prod_of, params)
        if sub is None:
            return None
        arr, pk = sub
        target_sh = tuple(int(d) for d in nd.attrs["shape"])
        return np.ascontiguousarray(arr.reshape(target_sh), dtype=np.float32), pk
    if nd.op_type == "Slice" and len(nd.inputs) == 1 and "nchw_dim" not in nd.attrs:
        sub = _extract_const_array(nd.inputs[0], prod_of, params)
        if sub is None:
            return None
        arr, _ = sub
        return np.ascontiguousarray(_eval_slice(arr, nd.attrs), dtype=np.float32), None
    if nd.op_type == "Transpose" and len(nd.inputs) == 1:
        sub = _extract_const_array(nd.inputs[0], prod_of, params)
        if sub is None:
            return None
        arr, _ = sub
        perm = tuple(int(a) for a in nd.attrs["perm"])
        return np.ascontiguousarray(np.transpose(arr, perm), dtype=np.float32), None
    return None


def _canonicalize_fused_qkv_splits(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Canonicalize fused multi-branch head projections into flat last-dim Slice + Reshape + Transpose.

    Rewrites the general layout pattern:
      ``x_flat ([..., S, K*H*dh]) -> Reshape([..., S, K, H, dh]) -> Transpose(K first, H, S, dh)
        -> Slice(dim=0, i..i+1) -> Reshape([..., H, S, dh])``
    into the equivalent canonical form:
      ``Slice(x_flat, dim=-1, i*H*dh..(i+1)*H*dh) -> Reshape([..., S, H, dh]) -> Transpose(swap S, H)``
    so downstream QKNorm, RoPE, and layout cancellation passes apply uniformly to both fused
    and unfused attention projections.
    """
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    tensors_out: Dict[str, TensorDesc] = dict(graph.tensors)
    used_ids: Set[str] = {n.op_id for n in graph.nodes}
    folded_logs = list(graph.folded_transforms)
    new_nodes: List[OpNode] = []
    changed = False

    for n in graph.nodes:
        if n.op_type != "Reshape" or len(n.inputs) != 1:
            new_nodes.append(n)
            continue
        sl_nd = prod_of.get(n.inputs[0])
        if (
            sl_nd is None
            or sl_nd.op_type != "Slice"
            or len(sl_nd.inputs) != 1
            or "nchw_dim" in sl_nd.attrs
        ):
            new_nodes.append(n)
            continue
        tr_nd = prod_of.get(sl_nd.inputs[0])
        if tr_nd is None or tr_nd.op_type != "Transpose" or len(tr_nd.inputs) != 1:
            new_nodes.append(n)
            continue
        r1_nd = prod_of.get(tr_nd.inputs[0])
        if r1_nd is None or r1_nd.op_type != "Reshape" or len(r1_nd.inputs) != 1:
            new_nodes.append(n)
            continue

        x_flat = r1_nd.inputs[0]
        x_sh = tensors_out[x_flat].shape
        r1_sh = tensors_out[r1_nd.outputs[0]].shape
        tr_sh = tensors_out[tr_nd.outputs[0]].shape
        out_t = n.outputs[0]
        out_sh = tensors_out[out_t].shape
        perm = [int(a) for a in tr_nd.attrs["perm"]]
        sl_dim = int(sl_nd.attrs["dim"]) % len(tr_sh)
        sl_start = int(sl_nd.attrs["start"])
        sl_end = int(sl_nd.attrs["end"])
        sl_step = int(sl_nd.attrs.get("step", 1))

        if sl_dim != 0 or sl_step != 1 or sl_end - sl_start != 1:
            new_nodes.append(n)
            continue

        matched_case: Optional[Tuple[int, int, int, int, List[int], List[int], List[int]]] = None
        if (
            len(x_sh) == 2
            and len(r1_sh) == 4
            and perm == [1, 2, 0, 3]
            and len(out_sh) == 3
        ):
            seq_i, k_ways, h_i, dh_i = r1_sh
            if (
                k_ways >= 2
                and x_sh == [seq_i, k_ways * h_i * dh_i]
                and out_sh == [h_i, seq_i, dh_i]
            ):
                matched_case = (1, seq_i, h_i, dh_i, [seq_i, h_i * dh_i], [seq_i, h_i, dh_i], [1, 0, 2])
        elif (
            len(x_sh) == 3
            and x_sh[0] == 1
            and len(r1_sh) == 5
            and r1_sh[0] == 1
            and perm == [2, 0, 3, 1, 4]
            and len(out_sh) == 4
            and out_sh[0] == 1
        ):
            _, seq_i, k_ways, h_i, dh_i = r1_sh
            if (
                k_ways >= 2
                and x_sh == [1, seq_i, k_ways * h_i * dh_i]
                and out_sh == [1, h_i, seq_i, dh_i]
            ):
                matched_case = (2, seq_i, h_i, dh_i, [1, seq_i, h_i * dh_i], [1, seq_i, h_i, dh_i], [0, 2, 1, 3])

        if matched_case is None:
            new_nodes.append(n)
            continue

        last_dim, _seq_i, h_i, dh_i, flat_br_sh, shd_sh, tr_back_perm = matched_case
        branch_d = h_i * dh_i
        dt_str = tensors_out[out_t].dtype
        t_sl = _fresh_tensor_name(f"{out_t}_flat_sl", tensors_out)
        t_shd = _fresh_tensor_name(f"{out_t}_shd", tensors_out)
        tensors_out[t_sl] = TensorDesc(name=t_sl, shape=flat_br_sh, dtype=dt_str)
        tensors_out[t_shd] = TensorDesc(name=t_shd, shape=shd_sh, dtype=dt_str)

        op_sl = _fresh_op_id(f"{n.op_id}_flat_slice", used_ids)
        op_rs = _fresh_op_id(f"{n.op_id}_shd_reshape", used_ids)
        op_tr = _fresh_op_id(f"{n.op_id}_hsd_transpose", used_ids)
        new_nodes.extend([
            OpNode(
                op_id=op_sl,
                op_type="Slice",
                inputs=[x_flat],
                outputs=[t_sl],
                attrs={"dim": last_dim, "start": sl_start * branch_d, "end": sl_end * branch_d},
            ),
            OpNode(
                op_id=op_rs,
                op_type="Reshape",
                inputs=[t_sl],
                outputs=[t_shd],
                attrs={"shape": shd_sh},
            ),
            OpNode(
                op_id=op_tr,
                op_type="Transpose",
                inputs=[t_shd],
                outputs=[out_t],
                attrs={"perm": tr_back_perm},
            ),
        ])
        folded_logs.append(f"canonicalize_fused_split:{op_sl}")
        changed = True

    if not changed:
        return graph, params

    mid_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors=tensors_out,
        nodes=new_nodes,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    return _dce_at_graph(mid_graph, params)


def _lift_qknorm(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Layer 1 model-agnostic lifter for per-head QK RMSNorm.

    Detects ``Reshape([1, S, H, dh]) [-> Transpose(0,2,1,3)] -> RMSNorm(weight=[dh], eps)``
    (and unbatched ``[S, H*dh] -> Reshape([S, H, dh]) [-> Transpose(1,0,2)] -> RMSNorm``)
    whose output feeds head-layout ops (``Transpose``, ``Reshape`` back to flat, or ``RoPE``
    slices/muls), and lifts it into a single ``QKNorm`` operating directly on the flat tensor.
    """
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)
    graph_outputs_set = set(graph.outputs)

    tensors_out: Dict[str, TensorDesc] = dict(graph.tensors)
    used_ids: Set[str] = {n.op_id for n in graph.nodes}
    folded_logs = list(graph.folded_transforms)
    new_nodes: List[OpNode] = []
    changed = False

    for n in graph.nodes:
        if n.op_type != "RMSNorm" or len(n.inputs) != 1:
            new_nodes.append(n)
            continue
        x_in = n.inputs[0]
        t_out = n.outputs[0]
        out_sh = tensors_out[t_out].shape
        rank = len(out_sh)
        if rank not in (3, 4) or (rank == 4 and out_sh[0] != 1):
            new_nodes.append(n)
            continue
        dh = int(out_sh[-1])
        if dh <= 0:
            new_nodes.append(n)
            continue
        if "weight" in n.params and int(params[n.params["weight"]].size) != dh:
            new_nodes.append(n)
            continue
        if t_out in graph_outputs_set or not consumers[t_out]:
            new_nodes.append(n)
            continue

        prod_in = prod_of.get(x_in)
        if prod_in is None:
            new_nodes.append(n)
            continue

        x_flat: Optional[str] = None
        flat_sh: List[int] = []
        bshd_sh: List[int] = []
        num_heads = 0
        pre_tr_perm: Optional[List[int]] = None

        if prod_in.op_type == "Reshape" and len(prod_in.inputs) == 1:
            cand_flat = prod_in.inputs[0]
            cand_sh = tensors_out[cand_flat].shape
            if (
                rank == 4
                and len(cand_sh) == 3
                and cand_sh[0] == 1
                and cand_sh[1] == out_sh[1]
                and cand_sh[2] == out_sh[2] * dh
            ):
                x_flat = cand_flat
                flat_sh = list(cand_sh)
                bshd_sh = list(out_sh)
                num_heads = int(out_sh[2])
            elif (
                rank == 3
                and len(cand_sh) == 2
                and cand_sh[0] == out_sh[0]
                and cand_sh[1] == out_sh[1] * dh
            ):
                x_flat = cand_flat
                flat_sh = list(cand_sh)
                bshd_sh = list(out_sh)
                num_heads = int(out_sh[1])
        elif prod_in.op_type == "Transpose" and len(prod_in.inputs) == 1:
            perm_in = [int(a) for a in prod_in.attrs["perm"]]
            expected_perm = [0, 2, 1, 3] if rank == 4 else [1, 0, 2]
            if perm_in == expected_perm:
                r_nd = prod_of.get(prod_in.inputs[0])
                if r_nd is not None and r_nd.op_type == "Reshape" and len(r_nd.inputs) == 1:
                    r_sh = tensors_out[r_nd.outputs[0]].shape
                    cand_flat = r_nd.inputs[0]
                    cand_sh = tensors_out[cand_flat].shape
                    if (
                        rank == 4
                        and len(cand_sh) == 3
                        and cand_sh[0] == 1
                        and cand_sh[1] == r_sh[1]
                        and cand_sh[2] == r_sh[2] * dh
                    ):
                        x_flat = cand_flat
                        flat_sh = list(cand_sh)
                        bshd_sh = list(r_sh)
                        num_heads = int(r_sh[2])
                        pre_tr_perm = perm_in
                    elif (
                        rank == 3
                        and len(cand_sh) == 2
                        and cand_sh[0] == r_sh[0]
                        and cand_sh[1] == r_sh[1] * dh
                    ):
                        x_flat = cand_flat
                        flat_sh = list(cand_sh)
                        bshd_sh = list(r_sh)
                        num_heads = int(r_sh[1])
                        pre_tr_perm = perm_in

        if x_flat is None or num_heads <= 0:
            new_nodes.append(n)
            continue

        expected_swap_perm = [0, 2, 1, 3] if rank == 4 else [1, 0, 2]

        def _is_head_consumer(c_nd: OpNode) -> bool:
            if c_nd.op_type == "Transpose" and [int(a) for a in c_nd.attrs["perm"]] == expected_swap_perm:
                return True
            if c_nd.op_type == "Reshape" and tensors_out[c_nd.outputs[0]].shape == flat_sh:
                return True
            if c_nd.op_type in ("Slice", "Mul", "Neg"):
                return True
            return False

        if not all(_is_head_consumer(c_nd) for c_nd in consumers[t_out]):
            new_nodes.append(n)
            continue

        dt_str = tensors_out[t_out].dtype
        t_qk = _fresh_tensor_name(f"{t_out}_qknorm", tensors_out)
        tensors_out[t_qk] = TensorDesc(name=t_qk, shape=flat_sh, dtype=dt_str)

        qk_op_id = n.op_id.replace("_rmsnorm", "_qknorm")
        if qk_op_id == n.op_id:
            qk_op_id = f"{n.op_id}_qknorm"
        qk_op_id = _fresh_op_id(qk_op_id, used_ids)

        qk_node = OpNode(
            op_id=qk_op_id,
            op_type="QKNorm",
            inputs=[x_flat],
            outputs=[t_qk],
            attrs={
                "num_heads": int(num_heads),
                "head_dim": int(dh),
                "eps": float(n.attrs.get("eps", 1e-5)),
            },
            params=dict(n.params),
        )
        if pre_tr_perm is None:
            unflat_id = _fresh_op_id(f"{qk_op_id}_unflat", used_ids)
            new_nodes.extend([
                qk_node,
                OpNode(
                    op_id=unflat_id,
                    op_type="Reshape",
                    inputs=[t_qk],
                    outputs=[t_out],
                    attrs={"shape": list(out_sh)},
                ),
            ])
        else:
            t_bshd = _fresh_tensor_name(f"{t_out}_qk_bshd", tensors_out)
            tensors_out[t_bshd] = TensorDesc(name=t_bshd, shape=bshd_sh, dtype=dt_str)
            unflat_id = _fresh_op_id(f"{qk_op_id}_unflat", used_ids)
            tr_id = _fresh_op_id(f"{qk_op_id}_tr", used_ids)
            new_nodes.extend([
                qk_node,
                OpNode(
                    op_id=unflat_id,
                    op_type="Reshape",
                    inputs=[t_qk],
                    outputs=[t_bshd],
                    attrs={"shape": list(bshd_sh)},
                ),
                OpNode(
                    op_id=tr_id,
                    op_type="Transpose",
                    inputs=[t_bshd],
                    outputs=[t_out],
                    attrs={"perm": list(pre_tr_perm)},
                ),
            ])
        folded_logs.append(f"lift_qknorm:{qk_op_id}")
        changed = True

    if not changed:
        return graph, params

    mid_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors=tensors_out,
        nodes=new_nodes,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    return _dce_at_graph(mid_graph, params)


def _axis_is_constant(arr: np.ndarray, axis: int) -> bool:
    if arr.shape[axis] <= 1:
        return True
    idx0: List[Any] = [slice(None)] * arr.ndim
    idx0[axis] = slice(0, 1)
    return bool(np.array_equal(arr, np.broadcast_to(arr[tuple(idx0)], arr.shape)))


def _resolve_rope_table_layout(
    x_t: str,
    x_sh: Sequence[int],
    cos_arr: np.ndarray,
    sin_arr: np.ndarray,
    expected_last: int,
    prod_of: Dict[str, OpNode],
    tensors: Dict[str, TensorDesc],
) -> Optional[Tuple[str, int, int, np.ndarray, np.ndarray]]:
    """Determine ``(layout, num_heads, seq_len, cos_2d, sin_2d)`` from tensor & table shapes."""
    rank = len(x_sh)
    if rank not in (3, 4) or (rank == 4 and x_sh[0] != 1):
        return None
    if cos_arr.ndim == 0 or sin_arr.ndim == 0 or cos_arr.ndim > rank or sin_arr.ndim > rank:
        return None
    if int(cos_arr.shape[-1]) != expected_last or int(sin_arr.shape[-1]) != expected_last:
        return None

    c_pad = cos_arr.reshape((1,) * (rank - cos_arr.ndim) + tuple(cos_arr.shape))
    s_pad = sin_arr.reshape((1,) * (rank - sin_arr.ndim) + tuple(sin_arr.shape))
    for d_idx in range(rank - 1):
        if c_pad.shape[d_idx] not in (1, x_sh[d_idx]) or s_pad.shape[d_idx] not in (1, x_sh[d_idx]):
            return None

    a0, a1 = (1, 2) if rank == 4 else (0, 1)
    a0_sh_is_1 = (c_pad.shape[a0] == 1 and s_pad.shape[a0] == 1)
    a1_sh_is_1 = (c_pad.shape[a1] == 1 and s_pad.shape[a1] == 1)
    a0_sh_full = (c_pad.shape[a0] == x_sh[a0] and s_pad.shape[a0] == x_sh[a0] and x_sh[a0] > 1)
    a1_sh_full = (c_pad.shape[a1] == x_sh[a1] and s_pad.shape[a1] == x_sh[a1] and x_sh[a1] > 1)

    a0_const = _axis_is_constant(c_pad, a0) and _axis_is_constant(s_pad, a0)
    a1_const = _axis_is_constant(c_pad, a1) and _axis_is_constant(s_pad, a1)

    head_first: Optional[bool] = None
    if a0_sh_is_1 and a1_sh_full:
        head_first = True
    elif a1_sh_is_1 and a0_sh_full:
        head_first = False
    else:
        x_prod = prod_of.get(x_t)
        if x_prod is not None and x_prod.op_type == "Transpose":
            perm = [int(a) for a in x_prod.attrs["perm"]]
            if (rank == 4 and perm == [0, 2, 1, 3]) or (rank == 3 and perm == [1, 0, 2]):
                head_first = True
        elif x_prod is not None and x_prod.op_type == "Reshape" and len(x_prod.inputs) == 1:
            in_sh = tensors[x_prod.inputs[0]].shape
            if (
                rank == 4
                and len(in_sh) == 3
                and in_sh[0] == 1
                and in_sh[1] == x_sh[1]
                and in_sh[2] == x_sh[2] * x_sh[3]
            ) or (
                rank == 3
                and len(in_sh) == 2
                and in_sh[0] == x_sh[0]
                and in_sh[1] == x_sh[1] * x_sh[2]
            ):
                head_first = False

    if head_first is True and not a0_const:
        head_first = None
    elif head_first is False and not a1_const:
        head_first = None

    if head_first is None:
        if a0_const and not a1_const:
            head_first = True
        elif a1_const and not a0_const:
            head_first = False
        elif a0_const and a1_const:
            head_first = True
        else:
            return None

    if head_first:
        head_axis, seq_axis = a0, a1
        layout = "BHSD" if rank == 4 else "HSD"
    else:
        head_axis, seq_axis = a1, a0
        layout = "BSHD" if rank == 4 else "SHD"

    num_heads = int(x_sh[head_axis])
    seq_len = int(x_sh[seq_axis])

    def _to_2d(tbl: np.ndarray) -> np.ndarray:
        sl_idx: List[Any] = [0] * rank
        sl_idx[seq_axis] = slice(None)
        sl_idx[rank - 1] = slice(None)
        out_2d = tbl[tuple(sl_idx)]
        if out_2d.shape[0] == 1 and seq_len > 1:
            out_2d = np.broadcast_to(out_2d, (seq_len, expected_last))
        return np.ascontiguousarray(out_2d, dtype=np.float32)

    cos_2d = _to_2d(c_pad)
    sin_2d = _to_2d(s_pad)
    if cos_2d.shape != (seq_len, expected_last) or sin_2d.shape != (seq_len, expected_last):
        return None
    return layout, num_heads, seq_len, cos_2d, sin_2d


def _lift_rope(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Layer 1 model-agnostic lifter for precomputed-table RoPE (half-split and rotate_half).

    Detects BOTH standard RoPE formulations with compile-time/buffer ``(cos, sin)`` tables:
      1. Half-split: ``cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)``
      2. Rotate-half: ``x * cos + cat([-x2, x1], dim=-1) * sin``
    across 4D ``[1, H, S, dh]`` / ``[1, S, H, dh]`` and 3D ``[H, S, dh]`` / ``[S, H, dh]``
    layouts, lifting each match into a single flat ``RoPE`` node operating on ``[1, S, H*dh]``
    (or ``[S, H*dh]``) with deduplicated FP32 ``params["cos"]`` and ``params["sin"]`` tables.
    """
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    tensors_out: Dict[str, TensorDesc] = dict(graph.tensors)
    params_out: Dict[str, np.ndarray] = dict(params)
    used_ids: Set[str] = {n.op_id for n in graph.nodes}
    folded_logs = list(graph.folded_transforms)

    table_cache: Dict[Tuple[Tuple[int, ...], bytes], str] = {}
    tbl_counter = 0

    def _store_rope_table(arr: np.ndarray, orig_pk: Optional[str], tag: str) -> str:
        nonlocal tbl_counter
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        digest = hashlib.sha256(arr_f32.tobytes()).digest()
        cache_key = (tuple(arr_f32.shape), digest)
        if cache_key in table_cache:
            return table_cache[cache_key]
        if (
            orig_pk is not None
            and orig_pk in params_out
            and params_out[orig_pk].shape == arr_f32.shape
            and params_out[orig_pk].dtype == np.float32
            and np.array_equal(params_out[orig_pk], arr_f32)
        ):
            table_cache[cache_key] = orig_pk
            return orig_pk
        base_key = f"{orig_pk}.rope_{tag}" if orig_pk else f"_rope_{tag}"
        cand_key = base_key
        while cand_key in params_out:
            tbl_counter += 1
            cand_key = f"{base_key}_{tbl_counter}"
        params_out[cand_key] = arr_f32
        table_cache[cache_key] = cand_key
        return cand_key

    def _match_half_slice(t_name: str) -> Optional[Tuple[str, int]]:
        nd = prod_of.get(t_name)
        if nd is None or nd.op_type != "Slice" or len(nd.inputs) != 1 or "nchw_dim" in nd.attrs:
            return None
        src = nd.inputs[0]
        src_sh = tensors_out[src].shape
        rank = len(src_sh)
        if rank not in (3, 4):
            return None
        dh = int(src_sh[-1])
        if dh < 2 or (dh % 2) != 0:
            return None
        half = dh // 2
        dim = int(nd.attrs["dim"]) % rank
        start = int(nd.attrs["start"])
        end = int(nd.attrs["end"])
        step = int(nd.attrs.get("step", 1))
        if dim != rank - 1 or step != 1:
            return None
        if start == 0 and end == half:
            return src, 0
        if start == half and end == dh:
            return src, 1
        return None

    def _is_neg_op(nd: Optional[OpNode]) -> bool:
        if nd is None or len(nd.inputs) != 1:
            return False
        if nd.op_type == "Neg":
            return True
        if nd.op_type == "Scale" and abs(float(nd.attrs.get("alpha", 0.0)) + 1.0) < 1e-7:
            return True
        return False

    def _match_neg_second_half(t_name: str) -> Optional[str]:
        nd = prod_of.get(t_name)
        if _is_neg_op(nd) and nd is not None:
            sl = _match_half_slice(nd.inputs[0])
            if sl is not None and sl[1] == 1:
                return sl[0]
        sl_direct = _match_half_slice(t_name)
        if sl_direct is not None and sl_direct[1] == 1:
            neg_src = prod_of.get(sl_direct[0])
            if _is_neg_op(neg_src) and neg_src is not None:
                return neg_src.inputs[0]
        return None

    def _match_mul_const(t_name: str) -> Optional[Tuple[str, np.ndarray, Optional[str]]]:
        nd = prod_of.get(t_name)
        if nd is None or nd.op_type != "Mul" or len(nd.inputs) != 2:
            return None
        a_t, b_t = nd.inputs[0], nd.inputs[1]
        c_b = _extract_const_array(b_t, prod_of, params_out)
        if c_b is not None and _extract_const_array(a_t, prod_of, params_out) is None:
            return a_t, c_b[0], c_b[1]
        c_a = _extract_const_array(a_t, prod_of, params_out)
        if c_a is not None and _extract_const_array(b_t, prod_of, params_out) is None:
            return b_t, c_a[0], c_a[1]
        return None

    def _match_half_split(
        node: OpNode,
    ) -> Optional[Tuple[str, str, str, int, int, int, np.ndarray, np.ndarray, Optional[str], Optional[str]]]:
        if node.op_type != "Concat" or len(node.inputs) != 2:
            return None
        out_t = node.outputs[0]
        out_sh = tensors_out[out_t].shape
        rank = len(out_sh)
        if rank not in (3, 4) or (rank == 4 and out_sh[0] != 1):
            return None
        axis = int(node.attrs.get("axis", -1)) % rank
        if axis != rank - 1:
            return None
        dh = int(out_sh[-1])
        if dh < 2 or (dh % 2) != 0:
            return None
        half = dh // 2

        y1_nd = prod_of.get(node.inputs[0])
        y2_nd = prod_of.get(node.inputs[1])
        if y1_nd is None or y2_nd is None or y2_nd.op_type != "Add" or len(y2_nd.inputs) != 2:
            return None

        # Match y1 = x1 * cos - x2 * sin.
        y1_pairs: List[Tuple[Tuple[str, np.ndarray, Optional[str]], Tuple[str, np.ndarray, Optional[str]]]] = []
        if y1_nd.op_type == "Sub" and len(y1_nd.inputs) == 2:
            p1 = _match_mul_const(y1_nd.inputs[0])
            p2 = _match_mul_const(y1_nd.inputs[1])
            if p1 is not None and p2 is not None:
                y1_pairs.append((p1, p2))
        elif y1_nd.op_type == "Add" and len(y1_nd.inputs) == 2:
            for pos_t, neg_t in ((y1_nd.inputs[0], y1_nd.inputs[1]), (y1_nd.inputs[1], y1_nd.inputs[0])):
                p1 = _match_mul_const(pos_t)
                if p1 is None:
                    continue
                neg_nd = prod_of.get(neg_t)
                if _is_neg_op(neg_nd) and neg_nd is not None:
                    p2 = _match_mul_const(neg_nd.inputs[0])
                    if p2 is not None:
                        y1_pairs.append((p1, p2))
                else:
                    p2_raw = _match_mul_const(neg_t)
                    if p2_raw is not None:
                        neg_v = prod_of.get(p2_raw[0])
                        if _is_neg_op(neg_v) and neg_v is not None:
                            y1_pairs.append((p1, (neg_v.inputs[0], p2_raw[1], p2_raw[2])))

        for (x1_a, cos_1, cos_pk1), (x2_a, sin_1, sin_pk1) in y1_pairs:
            s1_a = _match_half_slice(x1_a)
            s2_a = _match_half_slice(x2_a)
            if s1_a is None or s2_a is None or s1_a[1] != 0 or s2_a[1] != 1 or s1_a[0] != s2_a[0]:
                continue
            x_t = s1_a[0]
            if tensors_out[x_t].shape != out_sh:
                continue

            # Match y2 = x1 * sin + x2 * cos (commutative).
            for t_sin, t_cos in ((y2_nd.inputs[0], y2_nd.inputs[1]), (y2_nd.inputs[1], y2_nd.inputs[0])):
                q1 = _match_mul_const(t_sin)
                q2 = _match_mul_const(t_cos)
                if q1 is None or q2 is None:
                    continue
                x1_b, sin_2, sin_pk2 = q1
                x2_b, cos_2, cos_pk2 = q2
                s1_b = _match_half_slice(x1_b)
                s2_b = _match_half_slice(x2_b)
                if s1_b != (x_t, 0) or s2_b != (x_t, 1):
                    continue
                if cos_1.shape != cos_2.shape or not np.array_equal(cos_1, cos_2):
                    continue
                if sin_1.shape != sin_2.shape or not np.array_equal(sin_1, sin_2):
                    continue
                resolved = _resolve_rope_table_layout(
                    x_t, out_sh, cos_1, sin_1, half, prod_of, tensors_out
                )
                if resolved is None:
                    continue
                layout, num_heads, seq_len, cos_2d, sin_2d = resolved
                return (
                    x_t,
                    "half_split",
                    layout,
                    num_heads,
                    seq_len,
                    dh,
                    cos_2d,
                    sin_2d,
                    cos_pk1 or cos_pk2,
                    sin_pk1 or sin_pk2,
                )
        return None

    def _match_rotate_half(
        node: OpNode,
    ) -> Optional[Tuple[str, str, str, int, int, int, np.ndarray, np.ndarray, Optional[str], Optional[str]]]:
        if node.op_type != "Add" or len(node.inputs) != 2:
            return None
        out_t = node.outputs[0]
        out_sh = tensors_out[out_t].shape
        rank = len(out_sh)
        if rank not in (3, 4) or (rank == 4 and out_sh[0] != 1):
            return None
        dh = int(out_sh[-1])
        if dh < 2 or (dh % 2) != 0:
            return None
        half = dh // 2

        for t_cos_term, t_sin_term in ((node.inputs[0], node.inputs[1]), (node.inputs[1], node.inputs[0])):
            m_cos = _match_mul_const(t_cos_term)
            m_sin = _match_mul_const(t_sin_term)
            if m_cos is None or m_sin is None:
                continue
            x_t, cos_arr, cos_pk = m_cos
            rot_t, sin_arr, sin_pk = m_sin
            if tensors_out[x_t].shape != out_sh:
                continue
            rot_nd = prod_of.get(rot_t)
            if rot_nd is None or rot_nd.op_type != "Concat" or len(rot_nd.inputs) != 2:
                continue
            rot_axis = int(rot_nd.attrs.get("axis", -1)) % rank
            if rot_axis != rank - 1:
                continue
            if _match_neg_second_half(rot_nd.inputs[0]) != x_t:
                continue
            if _match_half_slice(rot_nd.inputs[1]) != (x_t, 0):
                continue
            resolved = _resolve_rope_table_layout(
                x_t, out_sh, cos_arr, sin_arr, dh, prod_of, tensors_out
            )
            if resolved is None:
                continue
            layout, num_heads, seq_len, cos_2d, sin_2d = resolved
            if (
                np.array_equal(cos_2d[:, :half], cos_2d[:, half:])
                and np.array_equal(sin_2d[:, :half], sin_2d[:, half:])
            ):
                cos_store = np.ascontiguousarray(cos_2d[:, :half], dtype=np.float32)
                sin_store = np.ascontiguousarray(sin_2d[:, :half], dtype=np.float32)
            else:
                cos_store = cos_2d
                sin_store = sin_2d
            return (
                x_t,
                "rotate_half",
                layout,
                num_heads,
                seq_len,
                dh,
                cos_store,
                sin_store,
                cos_pk,
                sin_pk,
            )
        return None

    new_nodes: List[OpNode] = []
    changed = False

    for n in graph.nodes:
        matched = _match_half_split(n)
        if matched is None:
            matched = _match_rotate_half(n)
        if matched is None:
            new_nodes.append(n)
            continue

        x_t, rope_style, layout, num_heads, seq_len, dh, cos_store, sin_store, cos_pk, sin_pk = matched
        out_t = n.outputs[0]
        dt_str = tensors_out[out_t].dtype
        cos_fqn = _store_rope_table(cos_store, cos_pk, "cos")
        sin_fqn = _store_rope_table(sin_store, sin_pk, "sin")

        is_4d = layout in ("BHSD", "BSHD")
        flat_sh = [1, seq_len, num_heads * dh] if is_4d else [seq_len, num_heads * dh]
        bshd_sh = [1, seq_len, num_heads, dh] if is_4d else [seq_len, num_heads, dh]
        swap_perm = [0, 2, 1, 3] if is_4d else [1, 0, 2]

        rope_base = n.op_id.replace("_concat", "_rope").replace("_add", "_rope")
        if rope_base == n.op_id:
            rope_base = f"{n.op_id}_rope"
        rope_op_id = _fresh_op_id(rope_base, used_ids)

        # Convert x_t -> flat_in ([1, S, H*dh] or [S, H*dh]).
        if layout in ("BHSD", "HSD"):
            t_in_bshd = _fresh_tensor_name(f"{out_t}_rope_in_shd", tensors_out)
            tensors_out[t_in_bshd] = TensorDesc(name=t_in_bshd, shape=bshd_sh, dtype=dt_str)
            new_nodes.append(
                OpNode(
                    op_id=_fresh_op_id(f"{rope_op_id}_in_tr", used_ids),
                    op_type="Transpose",
                    inputs=[x_t],
                    outputs=[t_in_bshd],
                    attrs={"perm": list(swap_perm)},
                )
            )
            flat_src_in = t_in_bshd
        else:
            flat_src_in = x_t

        t_flat_in = _fresh_tensor_name(f"{out_t}_rope_in_flat", tensors_out)
        tensors_out[t_flat_in] = TensorDesc(name=t_flat_in, shape=flat_sh, dtype=dt_str)
        new_nodes.append(
            OpNode(
                op_id=_fresh_op_id(f"{rope_op_id}_in_flat", used_ids),
                op_type="Reshape",
                inputs=[flat_src_in],
                outputs=[t_flat_in],
                attrs={"shape": list(flat_sh)},
            )
        )

        # Flat RoPE node.
        t_flat_out = _fresh_tensor_name(f"{out_t}_rope_out_flat", tensors_out)
        tensors_out[t_flat_out] = TensorDesc(name=t_flat_out, shape=flat_sh, dtype=dt_str)
        new_nodes.append(
            OpNode(
                op_id=rope_op_id,
                op_type="RoPE",
                inputs=[t_flat_in],
                outputs=[t_flat_out],
                attrs={
                    "num_heads": int(num_heads),
                    "head_dim": int(dh),
                    "rope_style": rope_style,
                    "has_tables": True,
                },
                params={"cos": cos_fqn, "sin": sin_fqn},
            )
        )

        # Convert flat_out -> out_t in original layout (canceled downstream by _simplify_layout_ops).
        if layout in ("BHSD", "HSD"):
            t_out_bshd = _fresh_tensor_name(f"{out_t}_rope_out_shd", tensors_out)
            tensors_out[t_out_bshd] = TensorDesc(name=t_out_bshd, shape=bshd_sh, dtype=dt_str)
            new_nodes.append(
                OpNode(
                    op_id=_fresh_op_id(f"{rope_op_id}_out_unflat", used_ids),
                    op_type="Reshape",
                    inputs=[t_flat_out],
                    outputs=[t_out_bshd],
                    attrs={"shape": list(bshd_sh)},
                )
            )
            new_nodes.append(
                OpNode(
                    op_id=_fresh_op_id(f"{rope_op_id}_out_tr", used_ids),
                    op_type="Transpose",
                    inputs=[t_out_bshd],
                    outputs=[out_t],
                    attrs={"perm": list(swap_perm)},
                )
            )
        else:
            new_nodes.append(
                OpNode(
                    op_id=_fresh_op_id(f"{rope_op_id}_out_unflat", used_ids),
                    op_type="Reshape",
                    inputs=[t_flat_out],
                    outputs=[out_t],
                    attrs={"shape": list(bshd_sh)},
                )
            )

        folded_logs.append(f"lift_rope_{rope_style}:{rope_op_id}")
        changed = True

    if not changed:
        return graph, params

    mid_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors=tensors_out,
        nodes=new_nodes,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    return _dce_at_graph(mid_graph, params_out)


def _simplify_layout_ops(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Cancel inverse/redundant Reshape and Transpose pairs to a fixed point."""
    cur_graph = graph
    cur_params = params

    for _ in range(16):
        tensors_out: Dict[str, TensorDesc] = dict(cur_graph.tensors)
        used_ids: Set[str] = {n.op_id for n in cur_graph.nodes}
        graph_outputs_set = set(cur_graph.outputs)
        prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in cur_graph.nodes}
        consumers: Dict[str, List[OpNode]] = defaultdict(list)
        for n in cur_graph.nodes:
            for inp in n.inputs:
                consumers[inp].append(n)

        alias: Dict[str, str] = {}

        def _res(t_name: str) -> str:
            while t_name in alias:
                t_name = alias[t_name]
            return t_name

        new_nodes: List[OpNode] = []
        new_prod_of: Dict[str, OpNode] = {}
        changed = False

        def _emit(nd: OpNode) -> None:
            new_nodes.append(nd)
            for o in nd.outputs:
                new_prod_of[o] = nd

        for n in cur_graph.nodes:
            inps = [_res(i) for i in n.inputs]
            out_t = n.outputs[0]

            # Rule 1: Transpose simplification (identity, unit-dim -> Reshape, compose, or across unit-dim Reshape).
            if n.op_type == "Transpose" and len(inps) == 1:
                src_t = inps[0]
                in_sh = tensors_out[src_t].shape
                out_sh = tensors_out[out_t].shape
                perm = [int(a) for a in n.attrs["perm"]]
                if perm == list(range(len(in_sh))):
                    alias[out_t] = src_t
                    changed = True
                    continue
                if [a for a in perm if in_sh[a] > 1] == [i for i, d in enumerate(in_sh) if d > 1]:
                    if in_sh == out_sh:
                        alias[out_t] = src_t
                    else:
                        _emit(
                            OpNode(
                                op_id=_fresh_op_id(f"{n.op_id}_to_rs", used_ids),
                                op_type="Reshape",
                                inputs=[src_t],
                                outputs=[out_t],
                                attrs={"shape": list(out_sh)},
                            )
                        )
                    changed = True
                    continue

                p_nd = new_prod_of.get(src_t)
                if p_nd is not None and p_nd.op_type == "Transpose" and len(p_nd.inputs) == 1:
                    p1 = [int(a) for a in p_nd.attrs["perm"]]
                    root_t = _res(p_nd.inputs[0])
                    composed = [p1[a] for a in perm]
                    if composed == list(range(len(composed))):
                        alias[out_t] = root_t
                    else:
                        _emit(
                            OpNode(
                                op_id=n.op_id,
                                op_type="Transpose",
                                inputs=[root_t],
                                outputs=[out_t],
                                attrs={"perm": composed},
                            )
                        )
                    changed = True
                    continue

                if p_nd is not None and p_nd.op_type == "Reshape" and len(p_nd.inputs) == 1:
                    t1_src = _res(p_nd.inputs[0])
                    t1_nd = new_prod_of.get(t1_src)
                    if t1_nd is not None and t1_nd.op_type == "Transpose" and len(t1_nd.inputs) == 1:
                        x_t = _res(t1_nd.inputs[0])
                        x_sh = tensors_out[x_t].shape
                        s1 = tensors_out[t1_nd.outputs[0]].shape
                        sr = tensors_out[src_t].shape
                        p1 = [int(a) for a in t1_nd.attrs["perm"]]
                        if sr == [1] + s1:
                            p1_u = [0] + [a + 1 for a in p1]
                            composed = [p1_u[a] for a in perm]
                            u_sh = [1] + list(x_sh)
                            if composed == list(range(len(composed))):
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_u_rs", used_ids),
                                        op_type="Reshape",
                                        inputs=[x_t],
                                        outputs=[out_t],
                                        attrs={"shape": list(out_sh)},
                                    )
                                )
                            else:
                                t_u = _fresh_tensor_name(f"{out_t}_u1", tensors_out)
                                tensors_out[t_u] = TensorDesc(
                                    name=t_u, shape=u_sh, dtype=tensors_out[out_t].dtype
                                )
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_u_rs", used_ids),
                                        op_type="Reshape",
                                        inputs=[x_t],
                                        outputs=[t_u],
                                        attrs={"shape": u_sh},
                                    )
                                )
                                _emit(
                                    OpNode(
                                        op_id=n.op_id,
                                        op_type="Transpose",
                                        inputs=[t_u],
                                        outputs=[out_t],
                                        attrs={"perm": composed},
                                    )
                                )
                            changed = True
                            continue
                        if s1 == [1] + sr and p1[0] == 0 and x_sh[0] == 1:
                            p1_s = [a - 1 for a in p1[1:]]
                            composed = [p1_s[a] for a in perm]
                            s_sh = list(x_sh[1:])
                            if composed == list(range(len(composed))):
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_s_rs", used_ids),
                                        op_type="Reshape",
                                        inputs=[x_t],
                                        outputs=[out_t],
                                        attrs={"shape": list(out_sh)},
                                    )
                                )
                            else:
                                t_s = _fresh_tensor_name(f"{out_t}_s1", tensors_out)
                                tensors_out[t_s] = TensorDesc(
                                    name=t_s, shape=s_sh, dtype=tensors_out[out_t].dtype
                                )
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_s_rs", used_ids),
                                        op_type="Reshape",
                                        inputs=[x_t],
                                        outputs=[t_s],
                                        attrs={"shape": s_sh},
                                    )
                                )
                                _emit(
                                    OpNode(
                                        op_id=n.op_id,
                                        op_type="Transpose",
                                        inputs=[t_s],
                                        outputs=[out_t],
                                        attrs={"perm": composed},
                                    )
                                )
                            changed = True
                            continue

            # Rule 2: Reshape simplification (identity, back-to-back, BHSD Concat(axis=2) push-through).
            if n.op_type == "Reshape" and len(inps) == 1:
                src_t = inps[0]
                in_sh = tensors_out[src_t].shape
                out_sh = tensors_out[out_t].shape
                if in_sh == out_sh:
                    alias[out_t] = src_t
                    changed = True
                    continue
                p_nd = new_prod_of.get(src_t)
                if p_nd is not None and p_nd.op_type == "Reshape" and len(p_nd.inputs) == 1:
                    root_t = _res(p_nd.inputs[0])
                    if tensors_out[root_t].shape == out_sh:
                        alias[out_t] = root_t
                    else:
                        _emit(
                            OpNode(
                                op_id=n.op_id,
                                op_type="Reshape",
                                inputs=[root_t],
                                outputs=[out_t],
                                attrs={"shape": list(out_sh)},
                            )
                        )
                    changed = True
                    continue

                if (
                    len(out_sh) == 3
                    and out_sh[0] == 1
                    and p_nd is not None
                    and p_nd.op_type == "Transpose"
                    and len(p_nd.inputs) == 1
                    and [int(a) for a in p_nd.attrs["perm"]] == [0, 2, 1, 3]
                ):
                    cat_src = _res(p_nd.inputs[0])
                    cat_nd = new_prod_of.get(cat_src)
                    if (
                        cat_nd is not None
                        and cat_nd.op_type == "Concat"
                        and len(cat_nd.inputs) == 2
                        and cat_src not in graph_outputs_set
                        and len(consumers[cat_src]) == 1
                    ):
                        cat_sh = tensors_out[cat_src].shape
                        if (
                            len(cat_sh) == 4
                            and cat_sh[0] == 1
                            and (int(cat_nd.attrs.get("axis", -1)) % 4) == 2
                            and out_sh == [1, cat_sh[2], cat_sh[1] * cat_sh[3]]
                        ):
                            dt_str = tensors_out[out_t].dtype
                            flat_branches: List[str] = []
                            for bi, b_raw in enumerate(cat_nd.inputs):
                                b_t = _res(b_raw)
                                b_sh = tensors_out[b_t].shape
                                _, b_h, b_s, b_dh = b_sh
                                t_tr = _fresh_tensor_name(f"{out_t}_cat_tr{bi}", tensors_out)
                                t_fl = _fresh_tensor_name(f"{out_t}_cat_fl{bi}", tensors_out)
                                tensors_out[t_tr] = TensorDesc(
                                    name=t_tr, shape=[1, b_s, b_h, b_dh], dtype=dt_str
                                )
                                tensors_out[t_fl] = TensorDesc(
                                    name=t_fl, shape=[1, b_s, b_h * b_dh], dtype=dt_str
                                )
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_ctr{bi}", used_ids),
                                        op_type="Transpose",
                                        inputs=[b_t],
                                        outputs=[t_tr],
                                        attrs={"perm": [0, 2, 1, 3]},
                                    )
                                )
                                _emit(
                                    OpNode(
                                        op_id=_fresh_op_id(f"{n.op_id}_cfl{bi}", used_ids),
                                        op_type="Reshape",
                                        inputs=[t_tr],
                                        outputs=[t_fl],
                                        attrs={"shape": [1, b_s, b_h * b_dh]},
                                    )
                                )
                                flat_branches.append(t_fl)
                            _emit(
                                OpNode(
                                    op_id=_fresh_op_id(f"{n.op_id}_flat_cat", used_ids),
                                    op_type="Concat",
                                    inputs=flat_branches,
                                    outputs=[out_t],
                                    attrs={"axis": 1},
                                )
                            )
                            changed = True
                            continue

            if inps != n.inputs:
                _emit(
                    OpNode(
                        op_id=n.op_id,
                        op_type=n.op_type,
                        inputs=inps,
                        outputs=list(n.outputs),
                        attrs=dict(n.attrs),
                        params=dict(n.params),
                        precision_hint=n.precision_hint,
                    )
                )
            else:
                _emit(n)

        if not changed:
            break

        new_outputs = [_res(o) for o in cur_graph.outputs]
        mid_graph = ATGraph(
            model_name=cur_graph.model_name,
            batch_size=cur_graph.batch_size,
            inputs=list(cur_graph.inputs),
            outputs=new_outputs,
            tensors=tensors_out,
            nodes=new_nodes,
            folded_transforms=list(cur_graph.folded_transforms),
            metadata=dict(cur_graph.metadata),
        )
        cur_graph, cur_params = _dce_at_graph(mid_graph, cur_params)

    return cur_graph, cur_params


def _canonicalize_gated_activations(graph: ATGraph) -> ATGraph:
    """Fuse Mul(GELU(g), u) -> GeGLU(g, u) and Mul(SiLU(g), u) -> SwiGLU(g, u)."""
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    skip_ids: Set[str] = set()
    new_nodes: List[OpNode] = []
    for n in graph.nodes:
        if n.op_id in skip_ids:
            continue
        if n.op_type == "Mul":
            a_name, b_name = n.inputs[0], n.inputs[1]
            pa = prod_of.get(a_name)
            pb = prod_of.get(b_name)
            fused = None
            if pa is not None and pa.op_type in ("GELU", "SiLU") and len(consumers[a_name]) == 1:
                fused = ("GeGLU" if pa.op_type == "GELU" else "SwiGLU", pa, pa.inputs[0], b_name)
            elif pb is not None and pb.op_type in ("GELU", "SiLU") and len(consumers[b_name]) == 1:
                fused = ("GeGLU" if pb.op_type == "GELU" else "SwiGLU", pb, pb.inputs[0], a_name)
            if fused is not None:
                ftype, act_node, gate_in, up_in = fused
                new_nodes = [x for x in new_nodes if x.op_id != act_node.op_id]
                skip_ids.add(act_node.op_id)
                fused_attrs = (
                    {"approximate": act_node.attrs.get("approximate", "tanh")}
                    if ftype == "GeGLU" and "approximate" in act_node.attrs
                    else {}
                )
                new_nodes.append(
                    OpNode(
                        op_id=n.op_id.replace("_mul", f"_{ftype.lower()}"),
                        op_type=ftype,
                        inputs=[gate_in, up_in],
                        outputs=list(n.outputs),
                        attrs=fused_attrs,
                    )
                )
                continue
        new_nodes.append(n)

    used_tensors = set(graph.inputs) | set(graph.outputs)
    for n in new_nodes:
        used_tensors.update(n.inputs)
        used_tensors.update(n.outputs)
    out = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors={k: v for k, v in graph.tensors.items() if k in used_tensors},
        nodes=new_nodes,
        folded_transforms=list(graph.folded_transforms),
        metadata=dict(graph.metadata),
    )
    out.validate()
    return out


def _fold_bn_into_dw_or_grouped_conv(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Fold BatchNorm2d into DepthwiseConv2d or grouped/dilated Conv2d in FP64 -> FP32."""
    params_out: Dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in params.items()}
    nodes = [
        OpNode(n.op_id, n.op_type, list(n.inputs), list(n.outputs), dict(n.attrs), dict(n.params), n.precision_hint)
        for n in graph.nodes
    ]
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    alias: Dict[str, str] = {}
    folded_logs = list(graph.folded_transforms)
    out_nodes: List[OpNode] = []
    for n in nodes:
        n.inputs = [alias.get(inp, inp) for inp in n.inputs]
        if n.op_type == "BatchNorm2d":
            src_t = n.inputs[0]
            conv = prod_of.get(src_t)
            is_dw_or_grouped = conv is not None and (
                conv.op_type == "DepthwiseConv2d"
                or (
                    conv.op_type == "Conv2d"
                    and (int(conv.attrs.get("groups", 1)) > 1 or list(conv.attrs.get("dilation", [1, 1])) != [1, 1])
                )
            )
            if is_dw_or_grouped and conv is not None and len(consumers[src_t]) == 1:
                w_key = conv.params["weight"]
                w = params_out[w_key].astype(np.float64)
                c_out = w.shape[0]
                b = (
                    params_out[conv.params["bias"]].astype(np.float64)
                    if "bias" in conv.params
                    else np.zeros(c_out, dtype=np.float64)
                )
                mean = params_out[n.params["running_mean"]].astype(np.float64)
                var = params_out[n.params["running_var"]].astype(np.float64)
                gamma = (
                    params_out[n.params["weight"]].astype(np.float64)
                    if "weight" in n.params
                    else np.ones(c_out, dtype=np.float64)
                )
                beta = (
                    params_out[n.params["bias"]].astype(np.float64)
                    if "bias" in n.params
                    else np.zeros(c_out, dtype=np.float64)
                )
                eps = float(n.attrs.get("eps", 1e-5))
                scale = gamma / np.sqrt(var + eps)
                params_out[w_key] = (w * scale[:, None, None, None]).astype(np.float32)
                b_key = conv.params.get("bias", f"{conv.op_id}.bn_folded_bias")
                conv.params["bias"] = b_key
                params_out[b_key] = ((b - mean) * scale + beta).astype(np.float32)
                alias[n.outputs[0]] = src_t
                folded_logs.append(f"fold_batchnorm2d:{n.op_id}->{conv.op_id}")
                continue
        out_nodes.append(n)

    graph_outputs = [alias.get(o, o) for o in graph.outputs]
    used_params = {pk for nd in out_nodes for pk in nd.params.values()}
    used_tensors = set(graph.inputs) | set(graph_outputs)
    for nd in out_nodes:
        used_tensors.update(nd.inputs)
        used_tensors.update(nd.outputs)
    out_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=graph_outputs,
        tensors={k: TensorDesc(v.name, list(v.shape), v.dtype) for k, v in graph.tensors.items() if k in used_tensors},
        nodes=out_nodes,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    out_graph.validate()
    return out_graph, {k: v for k, v in params_out.items() if k in used_params}


def _apply_folding_preserving_grouped_conv(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Run FP32 BN/Conv2d/Norm folding while preserving grouped/dilated Conv2d and int params."""
    int_params = {k: v for k, v in params.items() if not np.issubdtype(v.dtype, np.floating)}
    graph, params = _fold_bn_into_dw_or_grouped_conv(graph, params)

    has_special_conv = any(
        n.op_type == "Conv2d"
        and (int(n.attrs.get("groups", 1)) > 1 or list(n.attrs.get("dilation", [1, 1])) != [1, 1])
        for n in graph.nodes
    )
    if not has_special_conv:
        graph, params = fold_batchnorm_and_lower_conv2d(graph, params)
    else:
        # Temporarily shield grouped/dilated Conv2d from standard groups=1 Im2Col lowering.
        shielded_ids: Set[str] = set()
        for n in graph.nodes:
            if n.op_type == "Conv2d" and (
                int(n.attrs.get("groups", 1)) > 1 or list(n.attrs.get("dilation", [1, 1])) != [1, 1]
            ):
                n.op_type = "DepthwiseConv2d"
                n.attrs["_shielded_grouped_conv"] = True
                shielded_ids.add(n.op_id)
        graph, params = fold_batchnorm_and_lower_conv2d(graph, params)
        for n in graph.nodes:
            if n.op_id in shielded_ids and n.attrs.pop("_shielded_grouped_conv", False):
                n.op_type = "Conv2d"

    graph, params = fold_norm_into_linear(graph, params)
    for k, v in int_params.items():
        if k in params:
            params[k] = v
    return graph, params


def _conv_valid_axis_slices(
    in_len: int,
    out_len: int,
    stride: int,
    pad: int,
    dilation: int,
    k_idx: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Return contiguous ``(out_start, out_end, in_start, in_end)`` slices for kernel tap ``k_idx``."""
    offset = k_idx * dilation - pad
    oy0 = max(0, (-offset + stride - 1) // stride)
    oy1 = min(out_len, (in_len - 1 - offset) // stride + 1)
    if oy0 >= oy1:
        return None
    iy0 = oy0 * stride + offset
    iy1 = (oy1 - 1) * stride + offset + 1
    return oy0, oy1, iy0, iy1


def _eval_im2col_fast(x: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    """Vectorized NumPy reference evaluator for NHWC Im2Col with optional dilation."""
    h_in, w_in, c_in = int(attrs["h_in"]), int(attrs["w_in"]), int(attrs["c_in"])
    h_out, w_out = int(attrs["h_out"]), int(attrs["w_out"])
    kh, kw = int(attrs["kh"]), int(attrs["kw"])
    sh, sw = int(attrs["stride_h"]), int(attrs["stride_w"])
    ph, pw = int(attrs["pad_h"]), int(attrs["pad_w"])
    dh, dw = int(attrs.get("dilation_h", 1)), int(attrs.get("dilation_w", 1))
    x_img = x.reshape(h_in, w_in, c_in)
    cols = np.zeros((h_out, w_out, kh, kw, c_in), dtype=np.float32)
    for ky in range(kh):
        ys = _conv_valid_axis_slices(h_in, h_out, sh, ph, dh, ky)
        if ys is None:
            continue
        oy0, oy1, iy0, iy1 = ys
        for kx in range(kw):
            xs = _conv_valid_axis_slices(w_in, w_out, sw, pw, dw, kx)
            if xs is None:
                continue
            ox0, ox1, ix0, ix1 = xs
            cols[oy0:oy1, ox0:ox1, ky, kx, :] = x_img[iy0:iy1:sh, ix0:ix1:sw, :]
    return cols.reshape(1, h_out * w_out, kh * kw * c_in)


def _eval_pool2d(x: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    h_in, w_in = int(attrs["h_in"]), int(attrs["w_in"])
    h_out, w_out = int(attrs["h_out"]), int(attrs["w_out"])
    c = x.shape[-1]
    x_img = x.reshape(h_in, w_in, c)
    mode = str(attrs["pool_mode"])

    if attrs.get("adaptive", False):
        out = np.empty((h_out, w_out, c), dtype=np.float32)
        for oy in range(h_out):
            iy0 = (oy * h_in) // h_out
            iy1 = ((oy + 1) * h_in + h_out - 1) // h_out
            for ox in range(w_out):
                ix0 = (ox * w_in) // w_out
                ix1 = ((ox + 1) * w_in + w_out - 1) // w_out
                patch = x_img[iy0:iy1, ix0:ix1, :]
                out[oy, ox, :] = patch.mean(axis=(0, 1)) if mode == "avg" else patch.max(axis=(0, 1))
        return out.reshape(1, h_out * w_out, c)

    kh, kw = int(attrs["kernel_size"][0]), int(attrs["kernel_size"][1])
    sh, sw = int(attrs["stride"][0]), int(attrs["stride"][1])
    ph, pw = int(attrs["padding"][0]), int(attrs["padding"][1])
    dh, dw = int(attrs.get("dilation", [1, 1])[0]), int(attrs.get("dilation", [1, 1])[1])
    count_include_pad = bool(attrs.get("count_include_pad", True))

    if mode == "max":
        out = np.full((h_out, w_out, c), -np.inf, dtype=np.float32)
        for ky in range(kh):
            ys = _conv_valid_axis_slices(h_in, h_out, sh, ph, dh, ky)
            if ys is None:
                continue
            oy0, oy1, iy0, iy1 = ys
            for kx in range(kw):
                xs = _conv_valid_axis_slices(w_in, w_out, sw, pw, dw, kx)
                if xs is None:
                    continue
                ox0, ox1, ix0, ix1 = xs
                np.maximum(
                    out[oy0:oy1, ox0:ox1, :],
                    x_img[iy0:iy1:sh, ix0:ix1:sw, :],
                    out=out[oy0:oy1, ox0:ox1, :],
                )
        return out.reshape(1, h_out * w_out, c)

    acc = np.zeros((h_out, w_out, c), dtype=np.float64)
    valid = np.zeros((h_out, w_out), dtype=np.int64)
    for ky in range(kh):
        ys = _conv_valid_axis_slices(h_in, h_out, sh, ph, dh, ky)
        if ys is None:
            continue
        oy0, oy1, iy0, iy1 = ys
        for kx in range(kw):
            xs = _conv_valid_axis_slices(w_in, w_out, sw, pw, dw, kx)
            if xs is None:
                continue
            ox0, ox1, ix0, ix1 = xs
            acc[oy0:oy1, ox0:ox1, :] += x_img[iy0:iy1:sh, ix0:ix1:sw, :]
            valid[oy0:oy1, ox0:ox1] += 1

    if count_include_pad:
        oy_a = np.arange(h_out, dtype=np.int64)
        ox_a = np.arange(w_out, dtype=np.int64)
        hstart = oy_a * sh - ph
        wstart = ox_a * sw - pw
        hend = np.minimum(hstart + kh, h_in + ph)
        wend = np.minimum(wstart + kw, w_in + pw)
        denom = np.maximum(1, (hend - hstart)[:, None] * (wend - wstart)[None, :]).astype(np.float64)
    else:
        denom = np.maximum(1, valid).astype(np.float64)
    out = (acc / denom[:, :, None]).astype(np.float32)
    return out.reshape(1, h_out * w_out, c)


def _eval_resize(x: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    h_in, w_in = int(attrs["h_in"]), int(attrs["w_in"])
    h_out, w_out = int(attrs["h_out"]), int(attrs["w_out"])
    c = x.shape[-1]
    x_img = x.reshape(h_in, w_in, c)
    mode = str(attrs["mode"])
    align_corners = bool(attrs.get("align_corners", False))
    scale_h = attrs.get("scale_h")
    scale_w = attrs.get("scale_w")

    if mode == "nearest":
        rh = (1.0 / float(scale_h)) if scale_h is not None else (float(h_in) / float(h_out))
        rw = (1.0 / float(scale_w)) if scale_w is not None else (float(w_in) / float(w_out))
        iy = np.minimum(np.floor(np.arange(h_out, dtype=np.float64) * rh).astype(np.int64), h_in - 1)
        ix = np.minimum(np.floor(np.arange(w_out, dtype=np.float64) * rw).astype(np.int64), w_in - 1)
        out = x_img[np.ix_(iy, ix)]
        return np.ascontiguousarray(out, dtype=np.float32).reshape(1, h_out * w_out, c)

    if mode == "bilinear":
        if align_corners:
            sy = (float(h_in - 1) / float(h_out - 1)) if h_out > 1 else 0.0
            sx = (float(w_in - 1) / float(w_out - 1)) if w_out > 1 else 0.0
            ry = np.arange(h_out, dtype=np.float64) * sy
            rx = np.arange(w_out, dtype=np.float64) * sx
        else:
            sy = (1.0 / float(scale_h)) if scale_h is not None else (float(h_in) / float(h_out))
            sx = (1.0 / float(scale_w)) if scale_w is not None else (float(w_in) / float(w_out))
            ry = np.maximum(0.0, sy * (np.arange(h_out, dtype=np.float64) + 0.5) - 0.5)
            rx = np.maximum(0.0, sx * (np.arange(w_out, dtype=np.float64) + 0.5) - 0.5)

        y0 = np.floor(ry).astype(np.int64)
        x0 = np.floor(rx).astype(np.int64)
        y1 = np.minimum(y0 + 1, h_in - 1)
        x1 = np.minimum(x0 + 1, w_in - 1)
        wy1 = np.where(y0 == y1, 0.0, ry - y0)[:, None, None]
        wx1 = np.where(x0 == x1, 0.0, rx - x0)[None, :, None]
        wy0 = 1.0 - wy1
        wx0 = 1.0 - wx1

        v00 = x_img[np.ix_(y0, x0)].astype(np.float64)
        v01 = x_img[np.ix_(y0, x1)].astype(np.float64)
        v10 = x_img[np.ix_(y1, x0)].astype(np.float64)
        v11 = x_img[np.ix_(y1, x1)].astype(np.float64)
        out = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11)
        return np.ascontiguousarray(out, dtype=np.float32).reshape(1, h_out * w_out, c)

    raise NotImplementedError(f"Resize mode {mode!r} not implemented in FP32 reference")


def _eval_grid_sample(x: np.ndarray, grid: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    h_in, w_in = int(attrs["h_in"]), int(attrs["w_in"])
    h_out, w_out = int(attrs["h_out"]), int(attrs["w_out"])
    is_nchw = (str(attrs.get("layout", "")).upper() == "NCHW") or (x.ndim == 4)
    if is_nchw:
        n_batch, c = int(x.shape[0]), int(x.shape[1])
        x_img = x.transpose(0, 2, 3, 1).astype(np.float64)
    else:
        n_batch = int(x.shape[0]) if x.ndim >= 3 else 1
        c = int(x.shape[-1])
        x_img = x.reshape(n_batch, h_in, w_in, c).astype(np.float64)
    g = grid.reshape(n_batch, h_out, w_out, 2).astype(np.float64)
    mode = str(attrs.get("mode", "bilinear"))
    pad_mode = str(attrs.get("padding_mode", "zeros"))
    align_corners = bool(attrs.get("align_corners", False))

    gx = g[..., 0]
    gy = g[..., 1]
    if align_corners:
        ix = ((gx + 1.0) * 0.5) * float(w_in - 1)
        iy = ((gy + 1.0) * 0.5) * float(h_in - 1)
    else:
        ix = ((gx + 1.0) * float(w_in) - 1.0) * 0.5
        iy = ((gy + 1.0) * float(h_in) - 1.0) * 0.5

    if pad_mode == "border":
        ix = np.clip(ix, 0.0, float(w_in - 1))
        iy = np.clip(iy, 0.0, float(h_in - 1))

    n_idx = np.arange(n_batch, dtype=np.int64)[:, None, None]

    def _fetch(py: np.ndarray, px: np.ndarray) -> np.ndarray:
        if pad_mode == "border":
            py_c = np.clip(py, 0, h_in - 1)
            px_c = np.clip(px, 0, w_in - 1)
            return x_img[n_idx, py_c, px_c, :]
        in_bounds = (py >= 0) & (py < h_in) & (px >= 0) & (px < w_in)
        py_s = np.clip(py, 0, h_in - 1)
        px_s = np.clip(px, 0, w_in - 1)
        vals = x_img[n_idx, py_s, px_s, :]
        return np.where(in_bounds[..., None], vals, 0.0)

    if mode == "nearest":
        ix_n = np.rint(ix).astype(np.int64)
        iy_n = np.rint(iy).astype(np.int64)
        out = _fetch(iy_n, ix_n)
    elif mode == "bilinear":
        ix_nw = np.floor(ix).astype(np.int64)
        iy_nw = np.floor(iy).astype(np.int64)
        ix_ne = ix_nw + 1
        iy_ne = iy_nw
        ix_sw = ix_nw
        iy_sw = iy_nw + 1
        ix_se = ix_nw + 1
        iy_se = iy_nw + 1

        nw = ((ix_se - ix) * (iy_se - iy))[..., None]
        ne = ((ix - ix_sw) * (iy_sw - iy))[..., None]
        sw = ((ix_ne - ix) * (iy - iy_ne))[..., None]
        se = ((ix - ix_nw) * (iy - iy_nw))[..., None]

        out = (
            nw * _fetch(iy_nw, ix_nw)
            + ne * _fetch(iy_ne, ix_ne)
            + sw * _fetch(iy_sw, ix_sw)
            + se * _fetch(iy_se, ix_se)
        )
    else:
        raise NotImplementedError(f"GridSample mode {mode!r} not implemented in FP32 reference")

    if is_nchw:
        return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32)
    return np.ascontiguousarray(out, dtype=np.float32).reshape(n_batch, h_out * w_out, c)


def _eval_conv2d_general(
    x: np.ndarray,
    weight: np.ndarray,
    bias: Optional[np.ndarray],
    attrs: Dict[str, Any],
) -> np.ndarray:
    """Vectorized reference FP32 evaluator for DepthwiseConv2d and general grouped/dilated Conv2d."""
    h_in, w_in = int(attrs["h_in"]), int(attrs["w_in"])
    h_out, w_out = int(attrs["h_out"]), int(attrs["w_out"])
    sh, sw = int(attrs["stride"][0]), int(attrs["stride"][1])
    ph, pw = int(attrs["padding"][0]), int(attrs["padding"][1])
    dh, dw = int(attrs.get("dilation", [1, 1])[0]), int(attrs.get("dilation", [1, 1])[1])
    groups = int(attrs.get("groups", 1))

    c_out, c_in_g, kh, kw = weight.shape
    c_in = c_in_g * groups
    c_out_g = c_out // groups
    x_img = x.reshape(h_in, w_in, c_in).astype(np.float64)
    w_f64 = weight.astype(np.float64)
    out = np.zeros((h_out, w_out, c_out), dtype=np.float64)

    for ky in range(kh):
        ys = _conv_valid_axis_slices(h_in, h_out, sh, ph, dh, ky)
        if ys is None:
            continue
        oy0, oy1, iy0, iy1 = ys
        for kx in range(kw):
            xs = _conv_valid_axis_slices(w_in, w_out, sw, pw, dw, kx)
            if xs is None:
                continue
            ox0, ox1, ix0, ix1 = xs
            patch = x_img[iy0:iy1:sh, ix0:ix1:sw, :]
            if groups == c_in == c_out:
                out[oy0:oy1, ox0:ox1, :] += patch * w_f64[:, 0, ky, kx][None, None, :]
            else:
                for g in range(groups):
                    ci0 = g * c_in_g
                    co0 = g * c_out_g
                    out[oy0:oy1, ox0:ox1, co0 : co0 + c_out_g] += (
                        patch[:, :, ci0 : ci0 + c_in_g] @ w_f64[co0 : co0 + c_out_g, :, ky, kx].T
                    )
    if bias is not None:
        out += bias.astype(np.float64)[None, None, :]
    return np.ascontiguousarray(out, dtype=np.float32).reshape(1, h_out * w_out, c_out)


def _eval_slice(x: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    start = int(attrs["start"])
    end = int(attrs["end"])
    step = int(attrs.get("step", 1))
    nchw_dim = attrs.get("nchw_dim")
    if nchw_dim is not None:
        h_in = int(attrs["h_in"])
        w_in = int(attrs["w_in"])
        c_in = int(attrs["c_in"])
        x4 = x.reshape(1, h_in, w_in, c_in)
        if int(nchw_dim) == 2:
            y4 = x4[:, start:end:step, :, :]
        elif int(nchw_dim) == 3:
            y4 = x4[:, :, start:end:step, :]
        else:
            y4 = x4[:, :, :, start:end:step]
        return np.ascontiguousarray(y4.reshape(1, y4.shape[1] * y4.shape[2], y4.shape[3]))

    dim = int(attrs["dim"]) % x.ndim
    sl = [slice(None)] * x.ndim
    sl[dim] = slice(start, end, step)
    return np.ascontiguousarray(x[tuple(sl)])


def _eval_cross_attn(q: np.ndarray, k: np.ndarray, v: np.ndarray, attrs: Dict[str, Any]) -> np.ndarray:
    hq = int(attrs["num_q_heads"])
    hkv = int(attrs["num_kv_heads"])
    dh = int(attrs["head_dim"])
    causal = bool(attrs.get("causal", False))
    scale = float(attrs.get("scale", 1.0 / math.sqrt(float(dh))))
    seq_q = q.shape[-2]
    seq_kv = k.shape[-2]
    qr = q.reshape(seq_q, hq, dh).transpose(1, 0, 2).astype(np.float64)
    kr = k.reshape(seq_kv, hkv, dh).transpose(1, 0, 2).astype(np.float64)
    vr = v.reshape(seq_kv, hkv, dh).transpose(1, 0, 2).astype(np.float64)
    rep = hq // hkv
    out = np.zeros_like(qr)
    for h in range(hq):
        kvh = h // rep
        scores = (qr[h] @ kr[kvh].T) * scale
        if causal:
            mask = np.triu(np.ones((seq_q, seq_kv), dtype=bool), k=1)
            scores = np.where(mask, -1e9, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p = p / p.sum(axis=-1, keepdims=True)
        out[h] = p @ vr[kvh]
    return np.ascontiguousarray(out.transpose(1, 0, 2).reshape(1, seq_q, hq * dh), dtype=np.float32)


def eval_at_graph_fp32_extended(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    input_values: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Reference FP32 evaluator covering all v0.1, M3 (v0.4), and canonical math primitive ops."""
    has_int_input = any(
        np.issubdtype(np.asarray(v).dtype, np.integer) or np.asarray(v).dtype == np.bool_
        for v in input_values.values()
    )
    has_ext_v1_op = any(
        (n.op_type == "RoPE" and (n.attrs.get("has_tables", False) or "cos" in n.params))
        or (n.op_type in ("GELU", "GeGLU") and n.attrs.get("approximate", "tanh") == "none")
        or n.op_type == "BatchedMatMul"
        or n.op_type == "Im2Col"
        for n in graph.nodes
    )
    if not has_int_input and not has_ext_v1_op and all(n.op_type in _V1_EVAL_OPS for n in graph.nodes):
        return eval_at_graph_fp32(graph, params, input_values)

    env: Dict[str, np.ndarray] = {}
    for k, v in input_values.items():
        arr = np.asarray(v)
        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            env[k] = np.array(arr, copy=True)
        else:
            env[k] = np.array(arr, dtype=np.float32, copy=True)

    last_use_idx: Dict[str, int] = {}
    for ni, node in enumerate(graph.nodes):
        for inp in node.inputs:
            last_use_idx[inp] = ni
    keep_outputs = set(graph.outputs)

    for ni, node in enumerate(graph.nodes):
        op = node.op_type
        if op == "Im2Col":
            env[node.outputs[0]] = _eval_im2col_fast(env[node.inputs[0]], node.attrs)
        elif op == "RoPE":
            x = env[node.inputs[0]].astype(np.float64)
            n_heads = int(node.attrs["num_heads"])
            head_dim = int(node.attrs["head_dim"])
            orig_shape = x.shape
            seq = int(x.shape[-2])
            xr = x.reshape(seq, n_heads, head_dim)
            half = head_dim // 2
            x1, x2 = xr[:, :, :half], xr[:, :, half:]
            if node.attrs.get("has_tables", False) or ("cos" in node.params and "sin" in node.params):
                c_tbl = params[node.params["cos"]].astype(np.float64)
                s_tbl = params[node.params["sin"]].astype(np.float64)
                if c_tbl.shape[-1] == half:
                    c = c_tbl[:, None, :]
                    s = s_tbl[:, None, :]
                    y = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
                elif c_tbl.shape[-1] == head_dim:
                    c1, c2 = c_tbl[:, None, :half], c_tbl[:, None, half:]
                    s1, s2 = s_tbl[:, None, :half], s_tbl[:, None, half:]
                    y = np.concatenate([x1 * c1 - x2 * s1, x2 * c2 + x1 * s2], axis=-1)
                else:
                    raise ValueError(
                        f"RoPE table width {c_tbl.shape[-1]} does not match head_dim={head_dim} or half={half}"
                    )
            else:
                theta = float(node.attrs.get("theta", 10000.0))
                pos = np.arange(seq, dtype=np.float32)[:, None]
                inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
                ang = pos * inv_freq[None, :]
                c = np.cos(ang)[:, None, :].astype(np.float64)
                s = np.sin(ang)[:, None, :].astype(np.float64)
                y = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
            env[node.outputs[0]] = np.ascontiguousarray(y.reshape(orig_shape), dtype=np.float32)
        elif op == "BatchedMatMul":
            a = env[node.inputs[0]].astype(np.float64)
            b = env[node.inputs[1]].astype(np.float64)
            ha = int(node.attrs["num_heads_a"])
            hb = int(node.attrs["num_heads_b"])
            m = int(node.attrs["m"])
            k = int(node.attrs["k"])
            n = int(node.attrs["n"])
            tb = bool(node.attrs.get("transpose_b", False))
            scale = float(node.attrs.get("scale", 1.0))
            out_sh = tuple(graph.tensors[node.outputs[0]].shape)
            is_flat_heads = (
                a.ndim == 3
                and b.ndim == 3
                and a.shape == (1, m, ha * k)
                and b.shape == ((1, n, hb * k) if tb else (1, k, hb * n))
                and out_sh == (1, m, max(ha, hb) * n)
                and (ha > 1 or hb > 1)
            )
            if is_flat_heads:
                ar = a.reshape(m, ha, k).transpose(1, 0, 2)
                br = (b.reshape(n, hb, k) if tb else b.reshape(k, hb, n)).transpose(1, 0, 2)
                h_out = max(ha, hb)
                out_arr = np.zeros((h_out, m, n), dtype=np.float64)
                for h_i in range(h_out):
                    ah = h_i // (h_out // ha) if ha < h_out else h_i
                    bh = h_i // (h_out // hb) if hb < h_out else h_i
                    mat = (ar[ah] @ br[bh].T) if tb else (ar[ah] @ br[bh])
                    out_arr[h_i] = mat * scale
                y_bmm = out_arr.transpose(1, 0, 2).reshape(out_sh)
            else:
                b_rhs = np.swapaxes(b, -2, -1) if tb else b
                y_bmm = np.matmul(a, b_rhs) * scale
                if tuple(y_bmm.shape) != out_sh:
                    y_bmm = y_bmm.reshape(out_sh)
            env[node.outputs[0]] = np.ascontiguousarray(y_bmm, dtype=np.float32)
        elif op == "GELU" and node.attrs.get("approximate", "tanh") == "none":
            x_f32 = np.ascontiguousarray(env[node.inputs[0]], dtype=np.float32)
            env[node.outputs[0]] = np.ascontiguousarray(
                torch.nn.functional.gelu(torch.from_numpy(x_f32), approximate="none").numpy(),
                dtype=np.float32,
            )
        elif op == "GeGLU" and node.attrs.get("approximate", "tanh") == "none":
            g_f32 = np.ascontiguousarray(env[node.inputs[0]], dtype=np.float32)
            u_f32 = np.ascontiguousarray(env[node.inputs[1]], dtype=np.float32)
            act = torch.nn.functional.gelu(torch.from_numpy(g_f32), approximate="none").numpy()
            env[node.outputs[0]] = np.ascontiguousarray(act * u_f32, dtype=np.float32)
        elif op == "Reshape":
            src = env[node.inputs[0]]
            shape = tuple(int(d) for d in node.attrs["shape"])
            if np.issubdtype(src.dtype, np.integer) or src.dtype == np.bool_:
                env[node.outputs[0]] = np.ascontiguousarray(src.reshape(shape))
            else:
                env[node.outputs[0]] = np.ascontiguousarray(src.reshape(shape), dtype=np.float32)
        elif op == "Concat":
            axis = int(node.attrs.get("axis", -1))
            arrs = [env[i] for i in node.inputs]
            if all(np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_ for a in arrs):
                env[node.outputs[0]] = np.ascontiguousarray(np.concatenate(arrs, axis=axis))
            else:
                env[node.outputs[0]] = np.ascontiguousarray(np.concatenate(arrs, axis=axis), dtype=np.float32)
        elif op in _V1_EVAL_OPS:
            sub_tensors = {t: graph.tensors[t] for t in set(node.inputs) | set(node.outputs)}
            sub_graph = ATGraph(
                model_name=graph.model_name,
                batch_size=graph.batch_size,
                inputs=list(dict.fromkeys(node.inputs)),
                outputs=list(node.outputs),
                tensors=sub_tensors,
                nodes=[node],
            )
            sub_out = eval_at_graph_fp32(sub_graph, params, {t: env[t] for t in sub_graph.inputs})
            env.update(sub_out)
        elif op == "AdaRMSNorm":
            x = env[node.inputs[0]].astype(np.float64)
            eps = float(node.attrs.get("eps", 1e-5))
            rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            y = x / rms
            if "weight" in node.params:
                y = y * params[node.params["weight"]].astype(np.float64)
            if len(node.inputs) >= 2:
                y = y * (1.0 + env[node.inputs[1]].astype(np.float64))
            if len(node.inputs) >= 3:
                y = y + env[node.inputs[2]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(y, dtype=np.float32)
        elif op == "Rcp":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(1.0 / x, dtype=np.float32)
        elif op == "Rsqrt":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(1.0 / np.sqrt(x), dtype=np.float32)
        elif op == "Exp":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(np.exp(x), dtype=np.float32)
        elif op == "Log":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(np.log(x), dtype=np.float32)
        elif op == "Pow":
            x = env[node.inputs[0]].astype(np.float64)
            if len(node.inputs) >= 2:
                y = np.power(x, env[node.inputs[1]].astype(np.float64))
            else:
                y = np.power(x, float(node.attrs.get("exponent", 2.0)))
            env[node.outputs[0]] = np.ascontiguousarray(y, dtype=np.float32)
        elif op == "Tanh":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(np.tanh(x), dtype=np.float32)
        elif op == "Sin":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(np.sin(x), dtype=np.float32)
        elif op == "Cos":
            x = env[node.inputs[0]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(np.cos(x), dtype=np.float32)
        elif op == "Erf":
            x_f32 = np.ascontiguousarray(env[node.inputs[0]], dtype=np.float32)
            env[node.outputs[0]] = np.ascontiguousarray(
                torch.erf(torch.from_numpy(x_f32)).numpy(), dtype=np.float32
            )
        elif op == "Div":
            a = env[node.inputs[0]].astype(np.float64)
            b = env[node.inputs[1]].astype(np.float64) if len(node.inputs) >= 2 else float(node.attrs["divisor"])
            env[node.outputs[0]] = np.ascontiguousarray(a / b, dtype=np.float32)
        elif op == "Broadcast":
            target_shape = tuple(int(d) for d in node.attrs["target_shape"])
            src = np.asarray(params[node.params["const"]]) if "const" in node.params else env[node.inputs[0]]
            out = np.broadcast_to(src, target_shape)
            if np.issubdtype(src.dtype, np.integer) or src.dtype == np.bool_:
                env[node.outputs[0]] = np.ascontiguousarray(out)
            else:
                env[node.outputs[0]] = np.ascontiguousarray(out, dtype=np.float32)
        elif op == "ReduceMean":
            x = env[node.inputs[0]].astype(np.float64)
            axes = node.attrs.get("axes")
            keepdim = bool(node.attrs.get("keepdim", False))
            if axes is None:
                y = np.mean(x, keepdims=keepdim)
            else:
                y = np.mean(x, axis=tuple(int(a) for a in axes), keepdims=keepdim)
            target_sh = tuple(graph.tensors[node.outputs[0]].shape)
            if tuple(np.asarray(y).shape) != target_sh:
                y = np.asarray(y).reshape(target_sh)
            env[node.outputs[0]] = np.ascontiguousarray(y, dtype=np.float32)
        elif op == "Pad":
            x = env[node.inputs[0]]
            raw_pad = [int(p) for p in node.attrs.get("pad", [])]
            val = float(node.attrs.get("value", 0.0))
            pad_width = [(0, 0)] * x.ndim
            for pi in range(0, len(raw_pad), 2):
                axis = x.ndim - 1 - (pi // 2)
                if axis >= 0:
                    pad_width[axis] = (raw_pad[pi], raw_pad[pi + 1])
            out = np.pad(x, pad_width, mode="constant", constant_values=val)
            env[node.outputs[0]] = np.ascontiguousarray(out, dtype=x.dtype)
        elif op == "Pool2d":
            env[node.outputs[0]] = _eval_pool2d(env[node.inputs[0]], node.attrs)
        elif op == "Resize":
            env[node.outputs[0]] = _eval_resize(env[node.inputs[0]], node.attrs)
        elif op == "GridSample":
            env[node.outputs[0]] = _eval_grid_sample(env[node.inputs[0]], env[node.inputs[1]], node.attrs)
        elif op == "Embedding":
            if "weight" in node.params:
                w = np.asarray(params[node.params["weight"]], dtype=np.float32)
                idx = np.asarray(env[node.inputs[0]], dtype=np.int64)
            else:
                w = np.asarray(env[node.inputs[0]], dtype=np.float32)
                idx = np.asarray(env[node.inputs[1]], dtype=np.int64)
            env[node.outputs[0]] = np.ascontiguousarray(w[idx], dtype=np.float32)
        elif op == "Gather":
            x = env[node.inputs[0]]
            dim = int(node.attrs.get("dim", 0)) % x.ndim
            mode = str(node.attrs.get("gather_mode", "index_select"))
            if "indices" in node.params:
                idx = np.asarray(params[node.params["indices"]], dtype=np.int64)
            else:
                idx = np.asarray(env[node.inputs[1]], dtype=np.int64)
            is_int_x = np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_
            if mode == "gather":
                gathered = np.take_along_axis(x, idx, axis=dim)
            else:
                gathered = np.take(x, idx, axis=dim)
            env[node.outputs[0]] = (
                np.ascontiguousarray(gathered) if is_int_x else np.ascontiguousarray(gathered, dtype=np.float32)
            )
        elif op in ("DepthwiseConv2d", "Conv2d"):
            w = np.asarray(params[node.params["weight"]], dtype=np.float32)
            b = np.asarray(params[node.params["bias"]], dtype=np.float32) if "bias" in node.params else None
            env[node.outputs[0]] = _eval_conv2d_general(env[node.inputs[0]], w, b, node.attrs)
        elif op == "BatchNorm2d":
            x = env[node.inputs[0]].astype(np.float64)
            mean = params[node.params["running_mean"]].astype(np.float64)
            var = params[node.params["running_var"]].astype(np.float64)
            gamma = params[node.params["weight"]].astype(np.float64) if "weight" in node.params else 1.0
            beta = params[node.params["bias"]].astype(np.float64) if "bias" in node.params else 0.0
            eps = float(node.attrs.get("eps", 1e-5))
            env[node.outputs[0]] = (((x - mean) / np.sqrt(var + eps)) * gamma + beta).astype(np.float32)
        elif op == "Slice":
            env[node.outputs[0]] = _eval_slice(env[node.inputs[0]], node.attrs)
        elif op == "CrossAttn":
            env[node.outputs[0]] = _eval_cross_attn(
                env[node.inputs[0]], env[node.inputs[1]], env[node.inputs[2]], node.attrs
            )
        elif op == "Transpose":
            perm = tuple(int(a) for a in node.attrs["perm"])
            env[node.outputs[0]] = np.ascontiguousarray(np.transpose(env[node.inputs[0]], perm))
        elif op == "QKNorm":
            x = env[node.inputs[0]].astype(np.float64)
            eps = float(node.attrs.get("eps", 1e-5))
            hd = int(node.attrs.get("head_dim", x.shape[-1]))
            orig = x.shape
            xr = x.reshape(*orig[:-1], -1, hd)
            rms = np.sqrt((xr * xr).mean(axis=-1, keepdims=True) + eps)
            y = xr / rms
            if "weight" in node.params:
                y = y * params[node.params["weight"]].astype(np.float64)
            env[node.outputs[0]] = np.ascontiguousarray(y.reshape(orig), dtype=np.float32)
        elif op == "Softmax":
            x = env[node.inputs[0]].astype(np.float64)
            axis = int(node.attrs.get("axis", -1))
            x_max = np.max(x, axis=axis, keepdims=True)
            ex = np.exp(x - x_max)
            env[node.outputs[0]] = np.ascontiguousarray(
                ex / np.sum(ex, axis=axis, keepdims=True), dtype=np.float32
            )
        elif op == "ReduceSum":
            x = env[node.inputs[0]].astype(np.float64)
            axes = node.attrs.get("axes")
            keepdim = bool(node.attrs.get("keepdim", False))
            if axes is None:
                y = np.sum(x, keepdims=keepdim)
            else:
                y = np.sum(x, axis=tuple(int(a) for a in axes), keepdims=keepdim)
            target_sh = tuple(graph.tensors[node.outputs[0]].shape)
            if tuple(np.asarray(y).shape) != target_sh:
                y = np.asarray(y).reshape(target_sh)
            env[node.outputs[0]] = np.ascontiguousarray(y, dtype=np.float32)
        elif op == "ReduceMax":
            x = env[node.inputs[0]].astype(np.float64)
            axes = node.attrs.get("axes")
            keepdim = bool(node.attrs.get("keepdim", False))
            if axes is None:
                y = np.max(x, keepdims=keepdim)
            else:
                y = np.max(x, axis=tuple(int(a) for a in axes), keepdims=keepdim)
            target_sh = tuple(graph.tensors[node.outputs[0]].shape)
            if tuple(np.asarray(y).shape) != target_sh:
                y = np.asarray(y).reshape(target_sh)
            env[node.outputs[0]] = np.ascontiguousarray(y, dtype=np.float32)
        else:
            raise NotImplementedError(f"eval_at_graph_fp32_extended does not implement {op!r}")

        for inp in node.inputs:
            if inp not in keep_outputs and last_use_idx.get(inp, -1) == ni:
                env.pop(inp, None)
    return {o: env[o] for o in graph.outputs}


def _is_head_view_for_attn_or_bmm(fx_node: torch.fx.Node) -> bool:
    """Return True when a 4D view only feeds transpose/permute -> SDPA or BatchedMatMul."""
    if not fx_node.users:
        return False
    seen: Set[str] = set()
    stack = list(fx_node.users)
    saw_leaf = False
    while stack:
        u = stack.pop()
        if u.name in seen:
            continue
        seen.add(u.name)
        if u.op != "call_function":
            return False
        un = getattr(u.target, "__name__", str(u.target))
        if any(k in un for k in ("scaled_dot_product_attention", "matmul", "bmm")):
            saw_leaf = True
            continue
        if any(k in un for k in ("transpose", "permute", "clone", "detach", "contiguous", "to.dtype", "_to_copy")):
            if not u.users:
                return False
            stack.extend(u.users)
            continue
        return False
    return saw_leaf


def _is_chw_to_hwc_transpose(fx_node: torch.fx.Node) -> bool:
    """Return True when ``fx_node`` transposes a 3D [1, C, H*W] tensor to [1, H*W, C]."""
    if fx_node.op != "call_function":
        return False
    un = getattr(fx_node.target, "__name__", str(fx_node.target))
    if "transpose" in un and len(fx_node.args) >= 3:
        d0 = int(fx_node.args[1]) % 3
        d1 = int(fx_node.args[2]) % 3
        return {d0, d1} == {1, 2}
    if "permute" in un and len(fx_node.args) >= 2:
        dims = [int(d) % 3 for d in fx_node.args[1]]
        return dims == [0, 2, 1]
    return False


def _is_chw_flat_consumed_as_hwc(fx_node: torch.fx.Node) -> bool:
    """Return True when every user of a [1, C, H*W] node transposes to [1, H*W, C] (directly or via cat(dim=2))."""
    if not fx_node.users:
        return False
    for u in fx_node.users:
        if _is_chw_to_hwc_transpose(u):
            continue
        if u.op == "call_function":
            un = getattr(u.target, "__name__", str(u.target))
            if un in ("cat.default", "cat"):
                cat_dim = int(u.args[1]) if len(u.args) > 1 else 0
                if (cat_dim % 3) == 2 and u.users and all(_is_chw_to_hwc_transpose(uu) for uu in u.users):
                    continue
        return False
    return True


def export_pytorch_model(
    model: torch.nn.Module,
    example_input: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    model_name: str,
    apply_folding: bool = True,
    verify_tol: float = 1e-4,
    verify_fp32: bool = True,
    allow_non_unit_batch: bool = False,
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Export a PyTorch module with static shapes into (ATGraph, FP32 params)."""
    example_args: Tuple[torch.Tensor, ...] = (
        example_input if isinstance(example_input, tuple) else (example_input,)
    )
    if not example_args:
        raise ValueError("export_pytorch_model requires at least one example input tensor")
    if not allow_non_unit_batch and example_args[0].ndim >= 1 and example_args[0].shape[0] != 1:
        raise ValueError(f"tt-auturbo requires batch=1 input, got shape {tuple(example_args[0].shape)}")

    model.eval()
    ref_outs_raw: List[np.ndarray] = []
    if verify_fp32:
        with torch.no_grad():
            raw_ref = model(*example_args)
        if isinstance(raw_ref, (tuple, list)):
            ref_outs_raw = [t.detach().cpu().numpy().astype(np.float32) for t in raw_ref]
        else:
            ref_outs_raw = [raw_ref.detach().cpu().numpy().astype(np.float32)]

    ep = torch.export.export(model, example_args)
    if _has_unhandled_fx_ops(ep.graph_module):
        ep = ep.run_decompositions(_build_core_aten_decomp_table())
    gm = ep.graph_module
    state_dict = ep.state_dict
    sig = ep.graph_signature

    param_map: Dict[str, str] = {}
    for spec in sig.input_specs:
        if spec.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            param_map[spec.arg.name] = spec.target

    # Pre-scan 4D non-NCHW tensors (grid_sample grids [1, H_out, W_out, 2]).
    non_nchw_4d_nodes: Set[str] = set()
    for fx_node in gm.graph.nodes:
        if fx_node.op == "call_function":
            fn_name = getattr(fx_node.target, "__name__", str(fx_node.target))
            if "grid_sampler" in fn_name and len(fx_node.args) > 1 and isinstance(fx_node.args[1], torch.fx.Node):
                cur = fx_node.args[1]
                while isinstance(cur, torch.fx.Node):
                    non_nchw_4d_nodes.add(cur.name)
                    cur_fn = getattr(cur.target, "__name__", str(cur.target)) if cur.op == "call_function" else ""
                    if cur.op == "call_function" and any(k in cur_fn for k in ("contiguous", "clone", "detach")):
                        cur = cur.args[0]
                    else:
                        break

    tensors: Dict[str, TensorDesc] = {}
    params: Dict[str, np.ndarray] = {}
    nodes: List[OpNode] = []
    graph_inputs: List[str] = []
    graph_outputs: List[str] = []
    alias_map: Dict[str, str] = {}
    head_view_origin: Dict[str, Tuple[str, int, int]] = {}
    transposed_last2: Dict[str, str] = {}
    nchw_spatial: Dict[str, Tuple[int, int, int]] = {}
    nchw_flat_chw: Dict[str, str] = {}
    split_origins: Dict[str, Tuple[str, int, List[Tuple[int, int]], List[int]]] = {}
    const_env: Dict[str, np.ndarray] = {}
    const_param_key: Dict[str, str] = {}
    materialized_const_ssa: Dict[Tuple[str, bool], str] = {}
    const_counter = 0
    op_counter = 0

    def reg_tensor(name: str, shape: List[int], dtype: str = "FP32", force_raw_4d: bool = False) -> None:
        if len(shape) == 4 and shape[0] == 1 and not force_raw_4d:
            # Convert PyTorch 4D NCHW [1, C, H, W] to NHWC flat [1, H*W, C] for contiguous channels on Tensix.
            c, h, w = shape[1], shape[2], shape[3]
            nchw_spatial[name] = (h, w, c)
            tensors[name] = TensorDesc(name=name, shape=[1, h * w, c], dtype=dtype)
        else:
            tensors[name] = TensorDesc(name=name, shape=shape, dtype=dtype)

    def resolve(arg: Any) -> str:
        name = arg.name if isinstance(arg, torch.fx.Node) else str(arg)
        while name in alias_map:
            name = alias_map[name]
        return name

    def store_const_param(arr: np.ndarray, existing_name: Optional[str] = None) -> str:
        nonlocal const_counter
        if existing_name is not None and existing_name in const_param_key:
            return const_param_key[existing_name]
        const_counter += 1
        key = f"_const_{const_counter:04d}"
        while key in params:
            const_counter += 1
            key = f"_const_{const_counter:04d}"
        params[key] = np.ascontiguousarray(arr)
        if existing_name is not None:
            const_param_key[existing_name] = key
        return key

    def materialize_const(name: str, expected_nchw: bool = False) -> str:
        nonlocal op_counter
        arr = const_env[name]
        use_nhwc = bool(expected_nchw and arr.ndim == 4 and arr.shape[0] == 1)
        cache_key = (name, use_nhwc)
        if cache_key in materialized_const_ssa:
            return materialized_const_ssa[cache_key]
        if use_nhwc:
            _, c_k, h_k, w_k = arr.shape
            arr_store = np.ascontiguousarray(arr.transpose(0, 2, 3, 1).reshape(1, h_k * w_k, c_k))
            p_key = store_const_param(arr_store)
            ssa_name = f"{name}_nhwc_const" if name in tensors else name
            nchw_spatial[ssa_name] = (h_k, w_k, c_k)
        else:
            arr_store = arr
            p_key = store_const_param(arr_store, existing_name=name)
            ssa_name = name if name not in tensors else f"{name}_const_{const_counter}"
        op_counter += 1
        out_sh = list(arr_store.shape)
        tensors[ssa_name] = TensorDesc(name=ssa_name, shape=out_sh, dtype=_numpy_dtype_str(arr_store))
        nodes.append(
            OpNode(
                op_id=f"op_{op_counter:03d}_const",
                op_type="Broadcast",
                inputs=[],
                outputs=[ssa_name],
                attrs={"target_shape": out_sh, "is_const": True},
                params={"const": p_key},
            )
        )
        materialized_const_ssa[cache_key] = ssa_name
        return ssa_name

    def resolve_or_materialize(arg: Any, expected_nchw: bool = False) -> str:
        name = resolve(arg)
        if name in const_env and name not in tensors:
            return materialize_const(name, expected_nchw=expected_nchw)
        return name

    def extract_scalar_value(arg: Any) -> Optional[float]:
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            return float(arg)
        if isinstance(arg, torch.fx.Node):
            rname = resolve(arg)
            if rname in const_env and const_env[rname].size == 1:
                return float(const_env[rname].reshape(-1)[0])
        return None

    def emit_slice_node(
        out_name: str,
        src_name: str,
        in_shape: List[int],
        out_shape: List[int],
        raw_dim: int,
        start_i: int,
        end_i: int,
        step_i: int = 1,
        dtype: str = "FP32",
    ) -> None:
        nonlocal op_counter
        op_counter += 1
        norm_dim = raw_dim % len(in_shape)
        attrs: Dict[str, Any]
        if src_name in nchw_spatial and len(in_shape) == 4:
            h_in, w_in, c_in = nchw_spatial[src_name]
            if norm_dim == 1:
                attrs = {"dim": 2, "start": start_i, "end": end_i}
                if step_i != 1:
                    attrs["step"] = step_i
            elif norm_dim == 2 and step_i == 1:
                attrs = {"dim": 1, "start": start_i * w_in, "end": end_i * w_in}
            else:
                attrs = {
                    "dim": norm_dim,
                    "start": start_i,
                    "end": end_i,
                    "nchw_dim": norm_dim,
                    "h_in": h_in,
                    "w_in": w_in,
                    "c_in": c_in,
                }
                if step_i != 1:
                    attrs["step"] = step_i
            reg_tensor(out_name, out_shape, dtype=dtype)
        else:
            attrs = {"dim": norm_dim, "start": start_i, "end": end_i}
            if step_i != 1:
                attrs["step"] = step_i
            reg_tensor(
                out_name,
                out_shape,
                dtype=dtype,
                force_raw_4d=(out_name in non_nchw_4d_nodes or src_name not in nchw_spatial),
            )
        nodes.append(
            OpNode(
                op_id=f"op_{op_counter:03d}_slice",
                op_type="Slice",
                inputs=[src_name],
                outputs=[out_name],
                attrs=attrs,
            )
        )

    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            if fx_node.name in param_map:
                fqn = param_map[fx_node.name]
                raw_t = state_dict[fqn] if fqn in state_dict else ep.constants[fqn]
                arr = _torch_to_numpy_preserve_int(raw_t)
                params[fqn] = arr
                const_env[fx_node.name] = arr
                const_param_key[fx_node.name] = fqn
            else:
                shape = _tensor_shape(fx_node)
                dt = _tensor_dtype_str(fx_node)
                reg_tensor(
                    fx_node.name,
                    shape,
                    dtype=dt,
                    force_raw_4d=(fx_node.name in non_nchw_4d_nodes),
                )
                graph_inputs.append(fx_node.name)

        elif fx_node.op == "call_function":
            target = fx_node.target
            tname = getattr(target, "__name__", str(target))
            canon_name = _canonical_fx_target(target)

            if canon_name in _NOOP_ASSERT_ATENS:
                continue

            # Layer 2: Compile-time constant folding for creation ops and pure-constant expressions.
            folded_const = _try_fold_const_fx_node(fx_node, const_env)
            if folded_const is not None:
                const_env[fx_node.name] = folded_const
                if canon_name in (
                    "aten.lift_fresh_copy.default",
                    "aten.clone.default",
                    "aten.detach.default",
                    "aten.detach_.default",
                    "aten.alias.default",
                    "aten.contiguous.default",
                    "aten.to.dtype",
                    "aten.to.dtype_layout",
                    "aten._to_copy.default",
                    "aten.copy.default",
                ) and fx_node.args and isinstance(fx_node.args[0], torch.fx.Node):
                    src_c = fx_node.args[0].name
                    if src_c in const_param_key and folded_const.shape == const_env[src_c].shape and folded_const.dtype == const_env[src_c].dtype:
                        const_param_key[fx_node.name] = const_param_key[src_c]
                continue

            if tname == "getitem":
                src = fx_node.args[0]
                idx = int(fx_node.args[1])
                if isinstance(src, torch.fx.Node) and src.name in split_origins:
                    src_t, raw_dim, ranges, full_in_shape = split_origins[src.name]
                    s0, e0 = ranges[idx]
                    out_shape = _tensor_shape(fx_node)
                    emit_slice_node(
                        fx_node.name,
                        src_t,
                        full_in_shape,
                        out_shape,
                        raw_dim,
                        s0,
                        e0,
                        dtype=_tensor_dtype_str(fx_node),
                    )
                elif idx == 0:
                    alias_map[fx_node.name] = resolve(src)
                continue

            if tname in ("split.Tensor", "split_with_sizes.default", "chunk.default"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[2]) if len(fx_node.args) > 2 else 0
                norm_dim = raw_dim % len(in_shape)
                dim_len = in_shape[norm_dim]
                ranges: List[Tuple[int, int]] = []
                if tname == "split.Tensor":
                    split_sz = int(fx_node.args[1])
                    for pos in range(0, dim_len, split_sz):
                        ranges.append((pos, min(pos + split_sz, dim_len)))
                elif tname == "split_with_sizes.default":
                    cur = 0
                    for sz in fx_node.args[1]:
                        sz_i = int(sz)
                        ranges.append((cur, cur + sz_i))
                        cur += sz_i
                else:
                    n_chunks = int(fx_node.args[1])
                    chunk_sz = max(1, (dim_len + n_chunks - 1) // n_chunks)
                    for pos in range(0, dim_len, chunk_sz):
                        ranges.append((pos, min(pos + chunk_sz, dim_len)))
                split_origins[fx_node.name] = (src_t, norm_dim, ranges, in_shape)
                continue

            if any(k in tname for k in ("clone", "detach")) or canon_name in (
                "aten.to.dtype",
                "aten.to.dtype_layout",
                "aten._to_copy.default",
                "aten.copy.default",
                "aten.alias.default",
                "aten.lift_fresh_copy.default",
            ):
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                if src_name in head_view_origin:
                    head_view_origin[fx_node.name] = head_view_origin[src_name]
                elif src_name in nchw_flat_chw:
                    nchw_flat_chw[fx_node.name] = nchw_flat_chw[src_name]
                else:
                    alias_map[fx_node.name] = resolve(src_node)
                continue

            if "flatten" in tname:
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                out_shape = _tensor_shape(fx_node)
                if src_t in nchw_spatial and len(in_shape) == 4:
                    h_s, w_s, c_s = nchw_spatial[src_t]
                    if len(out_shape) == 3 and out_shape == [1, c_s, h_s * w_s]:
                        if _is_chw_flat_consumed_as_hwc(fx_node):
                            nchw_flat_chw[fx_node.name] = src_t
                        else:
                            op_counter += 1
                            tensors[fx_node.name] = TensorDesc(
                                name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                            )
                            nodes.append(
                                OpNode(
                                    op_id=f"op_{op_counter:03d}_transpose",
                                    op_type="Transpose",
                                    inputs=[src_t],
                                    outputs=[fx_node.name],
                                    attrs={"perm": [0, 2, 1]},
                                )
                            )
                        continue
                if src_t in tensors and tensors[src_t].shape == out_shape:
                    alias_map[fx_node.name] = src_t
                else:
                    op_counter += 1
                    tensors[fx_node.name] = TensorDesc(
                        name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                    )
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[src_t],
                            outputs=[fx_node.name],
                            attrs={"shape": list(out_shape)},
                        )
                    )
                continue

            if tname in ("unsqueeze.default", "unsqueeze", "squeeze.default", "squeeze.dim", "squeeze.dims", "squeeze"):
                src_node = fx_node.args[0]
                in_shape = _tensor_shape(src_node) if isinstance(src_node, torch.fx.Node) else []
                out_shape = _tensor_shape(fx_node)
                if (
                    isinstance(src_node, torch.fx.Node)
                    and src_node.name in head_view_origin
                    and len(in_shape) == 4
                    and len(out_shape) == 3
                    and in_shape[0] == 1
                ):
                    head_view_origin[fx_node.name] = head_view_origin[src_node.name]
                    continue
                src_t = resolve_or_materialize(src_node)
                if src_t in tensors and tensors[src_t].shape == out_shape:
                    alias_map[fx_node.name] = src_t
                else:
                    op_counter += 1
                    tensors[fx_node.name] = TensorDesc(
                        name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                    )
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[src_t],
                            outputs=[fx_node.name],
                            attrs={"shape": list(out_shape)},
                        )
                    )
                continue

            # Transparently track [1, S, H*dh] <-> [1, S, H, dh] <-> [1, H, S, dh] attention layout views.
            if any(k in tname for k in ("view", "reshape", "contiguous")):
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                in_shape = _tensor_shape(src_node) if isinstance(src_node, torch.fx.Node) else []
                out_shape = _tensor_shape(fx_node)
                if src_name in head_view_origin:
                    flat_src, hh, dh = head_view_origin[src_name]
                    if len(out_shape) in (2, 3) and out_shape[-1] == hh * dh:
                        if flat_src in tensors and tensors[flat_src].shape == out_shape:
                            alias_map[fx_node.name] = flat_src
                        else:
                            op_counter += 1
                            tensors[fx_node.name] = TensorDesc(
                                name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                            )
                            nodes.append(
                                OpNode(
                                    op_id=f"op_{op_counter:03d}_reshape",
                                    op_type="Reshape",
                                    inputs=[flat_src],
                                    outputs=[fx_node.name],
                                    attrs={"shape": list(out_shape)},
                                )
                            )
                    else:
                        head_view_origin[fx_node.name] = (flat_src, hh, dh)
                else:
                    flat_src = resolve_or_materialize(src_node)
                    if (
                        flat_src in nchw_spatial
                        and len(in_shape) == 4
                        and len(out_shape) == 3
                        and out_shape == [1, nchw_spatial[flat_src][2], nchw_spatial[flat_src][0] * nchw_spatial[flat_src][1]]
                        and _is_chw_flat_consumed_as_hwc(fx_node)
                    ):
                        nchw_flat_chw[fx_node.name] = flat_src
                    elif (
                        len(out_shape) == 4
                        and fx_node.name not in non_nchw_4d_nodes
                        and flat_src not in nchw_spatial
                        and _is_head_view_for_attn_or_bmm(fx_node)
                    ):
                        head_view_origin[fx_node.name] = (flat_src, out_shape[2], out_shape[3])
                    elif "contiguous" in tname or (flat_src in tensors and tensors[flat_src].shape == out_shape):
                        alias_map[fx_node.name] = flat_src
                    else:
                        reshape_in = flat_src
                        if flat_src in nchw_spatial and len(in_shape) == 4 and len(out_shape) != 4:
                            h_s, w_s, c_s = nchw_spatial[flat_src]
                            if h_s * w_s > 1 and c_s > 1:
                                op_counter += 1
                                t_chw = f"{fx_node.name}_chw"
                                tensors[t_chw] = TensorDesc(
                                    name=t_chw, shape=[1, c_s, h_s * w_s], dtype=_tensor_dtype_str(fx_node)
                                )
                                nodes.append(
                                    OpNode(
                                        op_id=f"op_{op_counter:03d}_transpose",
                                        op_type="Transpose",
                                        inputs=[flat_src],
                                        outputs=[t_chw],
                                        attrs={"perm": [0, 2, 1]},
                                    )
                                )
                                reshape_in = t_chw
                        op_counter += 1
                        tensors[fx_node.name] = TensorDesc(
                            name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                        )
                        nodes.append(
                            OpNode(
                                op_id=f"op_{op_counter:03d}_reshape",
                                op_type="Reshape",
                                inputs=[reshape_in],
                                outputs=[fx_node.name],
                                attrs={"shape": list(out_shape)},
                            )
                        )
                continue

            if "transpose" in tname or "permute" in tname or tname in ("t.default", "t"):
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                in_shape = _tensor_shape(src_node) if isinstance(src_node, torch.fx.Node) else []
                out_shape = _tensor_shape(fx_node)
                ndim = len(in_shape)
                is_last2 = False
                perm = list(range(ndim))
                if tname in ("t.default", "t") and ndim == 2:
                    perm = [1, 0]
                    is_last2 = True
                elif "transpose" in tname and len(fx_node.args) >= 3 and ndim >= 2:
                    d0 = int(fx_node.args[1]) % ndim
                    d1 = int(fx_node.args[2]) % ndim
                    perm[d0], perm[d1] = perm[d1], perm[d0]
                    is_last2 = ({d0, d1} == {ndim - 2, ndim - 1})
                elif "permute" in tname and len(fx_node.args) >= 2:
                    perm = [int(d) % ndim for d in fx_node.args[1]]
                if is_last2:
                    transposed_last2[fx_node.name] = src_name
                if src_name in nchw_flat_chw and _is_chw_to_hwc_transpose(fx_node):
                    alias_map[fx_node.name] = nchw_flat_chw[src_name]
                elif src_name in head_view_origin:
                    head_view_origin[fx_node.name] = head_view_origin[src_name]
                elif is_last2 and fx_node.users and all(
                    u.op == "call_function"
                    and any(k in getattr(u.target, "__name__", str(u.target)) for k in ("matmul", "bmm"))
                    and len(u.args) >= 2
                    and u.args[1] is fx_node
                    for u in fx_node.users
                ):
                    alias_map[fx_node.name] = resolve_or_materialize(src_node)
                elif perm == list(range(ndim)):
                    alias_map[fx_node.name] = resolve_or_materialize(src_node)
                else:
                    src_t = resolve_or_materialize(src_node)
                    if src_t in nchw_spatial and ndim == 4:
                        h_s, w_s, c_s = nchw_spatial[src_t]
                        if perm == [0, 2, 3, 1]:
                            # src_t is already stored in flattened NHWC [1, H*W, C].
                            alias_map[fx_node.name] = src_t
                        else:
                            nchw_to_nhwc_axis = {0: 0, 1: 3, 2: 1, 3: 2}
                            adj_perm = [nchw_to_nhwc_axis[a] for a in perm]
                            unflat_name = f"{fx_node.name}_nhwc4d"
                            op_counter += 1
                            tensors[unflat_name] = TensorDesc(
                                name=unflat_name,
                                shape=[1, h_s, w_s, c_s],
                                dtype=tensors[src_t].dtype,
                            )
                            nodes.append(
                                OpNode(
                                    op_id=f"op_{op_counter:03d}_reshape",
                                    op_type="Reshape",
                                    inputs=[src_t],
                                    outputs=[unflat_name],
                                    attrs={"shape": [1, h_s, w_s, c_s]},
                                )
                            )
                            op_counter += 1
                            tensors[fx_node.name] = TensorDesc(
                                name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                            )
                            nodes.append(
                                OpNode(
                                    op_id=f"op_{op_counter:03d}_transpose",
                                    op_type="Transpose",
                                    inputs=[unflat_name],
                                    outputs=[fx_node.name],
                                    attrs={"perm": adj_perm},
                                )
                            )
                    else:
                        op_counter += 1
                        tensors[fx_node.name] = TensorDesc(
                            name=fx_node.name, shape=out_shape, dtype=_tensor_dtype_str(fx_node)
                        )
                        nodes.append(
                            OpNode(
                                op_id=f"op_{op_counter:03d}_transpose",
                                op_type="Transpose",
                                inputs=[src_t],
                                outputs=[fx_node.name],
                                attrs={"perm": perm},
                            )
                        )
                continue

            if tname == "slice.Tensor":
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                out_shape = _tensor_shape(fx_node)
                raw_dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else 0
                norm_dim = raw_dim % len(in_shape)
                raw_start = fx_node.args[2] if len(fx_node.args) > 2 else None
                raw_end = fx_node.args[3] if len(fx_node.args) > 3 else None
                raw_step = fx_node.args[4] if len(fx_node.args) > 4 else 1
                s0, e0, p0 = _normalize_slice_bounds(raw_start, raw_end, raw_step, in_shape[norm_dim])
                if s0 == 0 and e0 == in_shape[norm_dim] and p0 == 1:
                    alias_map[fx_node.name] = src_t
                    continue
                emit_slice_node(
                    fx_node.name,
                    src_t,
                    in_shape,
                    out_shape,
                    norm_dim,
                    s0,
                    e0,
                    step_i=p0,
                    dtype=_tensor_dtype_str(fx_node),
                )
                continue

            if tname == "narrow.default":
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                out_shape = _tensor_shape(fx_node)
                raw_dim = int(fx_node.args[1])
                norm_dim = raw_dim % len(in_shape)
                start_i = int(fx_node.args[2])
                if start_i < 0:
                    start_i += in_shape[norm_dim]
                length_i = int(fx_node.args[3])
                emit_slice_node(
                    fx_node.name,
                    src_t,
                    in_shape,
                    out_shape,
                    norm_dim,
                    start_i,
                    start_i + length_i,
                    dtype=_tensor_dtype_str(fx_node),
                )
                continue

            if tname in ("select.int", "select"):
                src_node = fx_node.args[0]
                in_shape = _tensor_shape(src_node)
                out_shape = _tensor_shape(fx_node)
                raw_dim = int(fx_node.args[1])
                norm_dim = raw_dim % len(in_shape)
                idx = int(fx_node.args[2])
                if idx < 0:
                    idx += in_shape[norm_dim]
                if (
                    isinstance(src_node, torch.fx.Node)
                    and src_node.name in head_view_origin
                    and len(in_shape) == 4
                    and norm_dim == 0
                    and in_shape[0] == 1
                    and idx == 0
                ):
                    head_view_origin[fx_node.name] = head_view_origin[src_node.name]
                    continue
                src_t = resolve_or_materialize(src_node)
                dt_str = _tensor_dtype_str(fx_node)
                if src_t in nchw_spatial and len(in_shape) == 4 and norm_dim == 0:
                    h_s, w_s, c_s = nchw_spatial[src_t]
                    op_counter += 1
                    t_chw = f"{fx_node.name}_chw"
                    tensors[t_chw] = TensorDesc(name=t_chw, shape=[1, c_s, h_s * w_s], dtype=dt_str)
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_transpose",
                            op_type="Transpose",
                            inputs=[src_t],
                            outputs=[t_chw],
                            attrs={"perm": [0, 2, 1]},
                        )
                    )
                    op_counter += 1
                    tensors[fx_node.name] = TensorDesc(name=fx_node.name, shape=out_shape, dtype=dt_str)
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[t_chw],
                            outputs=[fx_node.name],
                            attrs={"shape": list(out_shape)},
                        )
                    )
                else:
                    slice_shape = list(in_shape)
                    slice_shape[norm_dim] = 1
                    sl_name = f"{fx_node.name}_sel_sl"
                    emit_slice_node(
                        sl_name,
                        src_t,
                        in_shape,
                        slice_shape,
                        norm_dim,
                        idx,
                        idx + 1,
                        dtype=dt_str,
                    )
                    op_counter += 1
                    tensors[fx_node.name] = TensorDesc(name=fx_node.name, shape=out_shape, dtype=dt_str)
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[sl_name],
                            outputs=[fx_node.name],
                            attrs={"shape": list(out_shape)},
                        )
                    )
                continue

            if tname in ("expand.default", "expand_copy.default", "broadcast_to.default", "expand"):
                src_node = fx_node.args[0]
                out_shape = _tensor_shape(fx_node)
                dt_str = _tensor_dtype_str(fx_node)
                src_t = resolve_or_materialize(src_node)
                src_actual = list(tensors[src_t].shape)
                if src_t in nchw_spatial and len(out_shape) == 4 and out_shape[0] == 1:
                    target_nhwc = [1, out_shape[2] * out_shape[3], out_shape[1]]
                    if src_actual == target_nhwc:
                        alias_map[fx_node.name] = src_t
                    else:
                        op_counter += 1
                        reg_tensor(fx_node.name, out_shape, dtype=dt_str)
                        nodes.append(
                            OpNode(
                                op_id=f"op_{op_counter:03d}_broadcast",
                                op_type="Broadcast",
                                inputs=[src_t],
                                outputs=[fx_node.name],
                                attrs={"target_shape": target_nhwc},
                            )
                        )
                elif src_actual == out_shape:
                    alias_map[fx_node.name] = src_t
                else:
                    op_counter += 1
                    tensors[fx_node.name] = TensorDesc(name=fx_node.name, shape=out_shape, dtype=dt_str)
                    nodes.append(
                        OpNode(
                            op_id=f"op_{op_counter:03d}_broadcast",
                            op_type="Broadcast",
                            inputs=[src_t],
                            outputs=[fx_node.name],
                            attrs={"target_shape": list(out_shape)},
                        )
                    )
                continue

            op_counter += 1
            out_name = fx_node.name
            out_shape = _tensor_shape(fx_node)

            if tname in ("linear.default", "linear"):
                x_name = resolve_or_materialize(fx_node.args[0])
                w_arg = fx_node.args[1]
                w_fqn = param_map[w_arg.name] if w_arg.name in param_map else store_const_param(const_env[w_arg.name], w_arg.name)
                p = {"weight": w_fqn}
                if len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    b_arg = fx_node.args[2]
                    p["bias"] = param_map[b_arg.name] if b_arg.name in param_map else store_const_param(const_env[b_arg.name], b_arg.name)
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_linear",
                    op_type="Linear",
                    inputs=[x_name],
                    outputs=[out_name],
                    params=p,
                ))

            elif tname in ("mm.default", "addmm.default"):
                if tname == "addmm.default":
                    bias_node, a_node, b_node = fx_node.args[0], fx_node.args[1], fx_node.args[2]
                else:
                    bias_node, a_node, b_node = None, fx_node.args[0], fx_node.args[1]
                x_name = resolve_or_materialize(a_node)
                b_res = resolve(b_node)
                if b_res in const_env and const_env[b_res].ndim == 2:
                    w_t = np.ascontiguousarray(const_env[b_res].T, dtype=np.float32)
                    p = {"weight": store_const_param(w_t)}
                    if bias_node is not None:
                        b_name = resolve(bias_node)
                        if b_name in const_env:
                            p["bias"] = store_const_param(const_env[b_name].astype(np.float32), b_name)
                    tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_linear",
                        op_type="Linear",
                        inputs=[x_name],
                        outputs=[out_name],
                        params=p,
                    ))
                else:
                    b_name = resolve_or_materialize(b_node)
                    a_sh = _tensor_shape(a_node)
                    mm_out = f"{out_name}_mm" if bias_node is not None else out_name
                    tensors[mm_out] = TensorDesc(name=mm_out, shape=out_shape, dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_bmm",
                        op_type="BatchedMatMul",
                        inputs=[x_name, b_name],
                        outputs=[mm_out],
                        attrs={
                            "num_heads_a": 1,
                            "num_heads_b": 1,
                            "m": int(a_sh[-2]),
                            "k": int(a_sh[-1]),
                            "n": int(out_shape[-1]),
                            "transpose_b": bool(b_node.name in transposed_last2),
                            "scale": 1.0,
                        },
                    ))
                    if bias_node is not None:
                        op_counter += 1
                        tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_add",
                            op_type="Add",
                            inputs=[mm_out, resolve_or_materialize(bias_node)],
                            outputs=[out_name],
                        ))

            elif "layer_norm" in tname:
                x_name = resolve_or_materialize(fx_node.args[0])
                w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
                b_node = fx_node.args[3] if len(fx_node.args) > 3 else None
                eps = float(fx_node.args[4]) if len(fx_node.args) > 4 else 1e-5
                p = {}
                if w_node is not None:
                    p["weight"] = param_map[w_node.name]
                if b_node is not None:
                    p["bias"] = param_map[b_node.name]
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_layernorm",
                    op_type="LayerNorm",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={"eps": eps, "affine_folded": False},
                    params=p,
                ))

            elif "rms_norm" in tname:
                x_name = resolve_or_materialize(fx_node.args[0])
                w_node = fx_node.args[2] if len(fx_node.args) > 2 else None
                eps = float(fx_node.args[3]) if len(fx_node.args) > 3 and fx_node.args[3] is not None else 1e-5
                p = {}
                if w_node is not None:
                    p["weight"] = param_map[w_node.name]
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_rmsnorm",
                    op_type="RMSNorm",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={"eps": eps, "affine_folded": False},
                    params=p,
                ))

            elif "tt_auturbo.rope" in str(target) or tname == "rope.default":
                x_name = resolve(fx_node.args[0])
                n_heads = int(fx_node.args[1])
                head_dim = int(fx_node.args[2])
                theta = float(fx_node.args[3]) if len(fx_node.args) > 3 else 10000.0
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_rope",
                    op_type="RoPE",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={"num_heads": n_heads, "head_dim": head_dim, "theta": theta},
                ))

            elif "scaled_dot_product_attention" in tname:
                q_node, k_node, v_node = fx_node.args[0], fx_node.args[1], fx_node.args[2]
                q_sh = _tensor_shape(q_node)
                k_sh = _tensor_shape(k_node)
                v_sh = _tensor_shape(v_node)

                def _flatten_4d_bhsd(src_fx: torch.fx.Node, sh4: List[int], tag: str) -> Tuple[str, int, int]:
                    nonlocal op_counter
                    hh_i, sq_i, dh_i = int(sh4[1]), int(sh4[2]), int(sh4[3])
                    target_flat = [1, sq_i, hh_i * dh_i]
                    if src_fx.name in head_view_origin:
                        flat_t, h_orig, dh_orig = head_view_origin[src_fx.name]
                        if tensors[flat_t].shape != target_flat:
                            op_counter += 1
                            t_b1 = f"{out_name}_{tag}_b1"
                            tensors[t_b1] = TensorDesc(name=t_b1, shape=target_flat, dtype="FP32")
                            nodes.append(OpNode(
                                op_id=f"op_{op_counter:03d}_reshape",
                                op_type="Reshape",
                                inputs=[flat_t],
                                outputs=[t_b1],
                                attrs={"shape": target_flat},
                            ))
                            return t_b1, h_orig, dh_orig
                        return flat_t, h_orig, dh_orig
                    src_t = resolve_or_materialize(src_fx)
                    if tensors[src_t].shape == target_flat:
                        return src_t, hh_i, dh_i
                    if tensors[src_t].shape == [sq_i, hh_i * dh_i]:
                        op_counter += 1
                        t_b1 = f"{out_name}_{tag}_b1"
                        tensors[t_b1] = TensorDesc(name=t_b1, shape=target_flat, dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[src_t],
                            outputs=[t_b1],
                            attrs={"shape": target_flat},
                        ))
                        return t_b1, hh_i, dh_i
                    op_counter += 1
                    t_perm = f"{out_name}_{tag}_bshd"
                    tensors[t_perm] = TensorDesc(name=t_perm, shape=[1, sq_i, hh_i, dh_i], dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_transpose",
                        op_type="Transpose",
                        inputs=[src_t],
                        outputs=[t_perm],
                        attrs={"perm": [0, 2, 1, 3]},
                    ))
                    op_counter += 1
                    t_flat = f"{out_name}_{tag}_flat"
                    tensors[t_flat] = TensorDesc(name=t_flat, shape=target_flat, dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_reshape",
                        op_type="Reshape",
                        inputs=[t_perm],
                        outputs=[t_flat],
                        attrs={"shape": target_flat},
                    ))
                    return t_flat, hh_i, dh_i

                q_flat, hq, dh = _flatten_4d_bhsd(q_node, q_sh, "q")
                k_flat, hkv, dh_k = _flatten_4d_bhsd(k_node, k_sh, "k")
                v_flat, hkv_v, dh_v = _flatten_4d_bhsd(v_node, v_sh, "v")
                assert dh == dh_k == dh_v and hkv == hkv_v
                is_causal = bool(fx_node.kwargs.get("is_causal", False))
                if len(fx_node.args) > 5 and fx_node.args[5] is not None:
                    is_causal = bool(fx_node.args[5])
                scale = fx_node.kwargs.get("scale", None)
                if scale is None:
                    scale = 1.0 / math.sqrt(float(dh))
                seq_q = int(q_sh[2])
                seq_kv = int(k_sh[2])
                flat_out_shape = [1, seq_q, hq * dh]
                tensors[out_name] = TensorDesc(name=out_name, shape=flat_out_shape, dtype="FP32")
                head_view_origin[out_name] = (out_name, hq, dh)
                if seq_q != seq_kv:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_cross_attn",
                        op_type="CrossAttn",
                        inputs=[q_flat, k_flat, v_flat],
                        outputs=[out_name],
                        attrs={
                            "num_q_heads": hq,
                            "num_kv_heads": hkv,
                            "head_dim": dh,
                            "seq_q": seq_q,
                            "seq_kv": seq_kv,
                            "causal": is_causal,
                            "scale": float(scale),
                            "is_cross": True,
                        },
                    ))
                else:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_sdpa",
                        op_type="ScaledDotProductAttn",
                        inputs=[q_flat, k_flat, v_flat],
                        outputs=[out_name],
                        attrs={
                            "num_q_heads": hq,
                            "num_kv_heads": hkv,
                            "head_dim": dh,
                            "causal": is_causal,
                            "scale": float(scale),
                        },
                    ))

            elif tname in ("matmul", "bmm") or tname.startswith("matmul.") or tname.startswith("bmm."):
                a_node, b_node = fx_node.args[0], fx_node.args[1]
                tb = b_node.name in transposed_last2
                if a_node.name in head_view_origin and b_node.name in head_view_origin:
                    a_flat, ha, k_dim = head_view_origin[a_node.name]
                    b_flat, hb, _b_last = head_view_origin[b_node.name]
                    m_dim = out_shape[2]
                    n_dim = out_shape[3]
                    flat_out_shape = [1, m_dim, ha * n_dim]
                    tensors[out_name] = TensorDesc(name=out_name, shape=flat_out_shape, dtype="FP32")
                    head_view_origin[out_name] = (out_name, ha, n_dim)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_bmm",
                        op_type="BatchedMatMul",
                        inputs=[a_flat, b_flat],
                        outputs=[out_name],
                        attrs={
                            "num_heads_a": int(ha),
                            "num_heads_b": int(hb),
                            "m": int(m_dim),
                            "k": int(k_dim),
                            "n": int(n_dim),
                            "transpose_b": bool(tb),
                            "scale": 1.0,
                        },
                    ))
                elif resolve(b_node) in const_env and const_env[resolve(b_node)].ndim == 2 and not tb:
                    a_flat = resolve_or_materialize(a_node)
                    if a_flat in nchw_spatial:
                        h_s, w_s, c_s = nchw_spatial[a_flat]
                        op_counter += 1
                        t_chw = f"{out_name}_a_chw"
                        tensors[t_chw] = TensorDesc(name=t_chw, shape=[1, c_s, h_s * w_s], dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_transpose",
                            op_type="Transpose",
                            inputs=[a_flat],
                            outputs=[t_chw],
                            attrs={"perm": [0, 2, 1]},
                        ))
                        op_counter += 1
                        t_nchw = f"{out_name}_a_nchw"
                        tensors[t_nchw] = TensorDesc(name=t_nchw, shape=[1, c_s, h_s, w_s], dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[t_chw],
                            outputs=[t_nchw],
                            attrs={"shape": [1, c_s, h_s, w_s]},
                        ))
                        a_flat = t_nchw
                    b_arr = const_env[resolve(b_node)]
                    w_t = np.ascontiguousarray(b_arr.T, dtype=np.float32)
                    tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_linear",
                        op_type="Linear",
                        inputs=[a_flat],
                        outputs=[out_name],
                        params={"weight": store_const_param(w_t)},
                    ))
                else:
                    def _to_nchw_if_spatial(t_name: str, tag: str) -> str:
                        nonlocal op_counter
                        if t_name not in nchw_spatial:
                            return t_name
                        h_s, w_s, c_s = nchw_spatial[t_name]
                        op_counter += 1
                        t_chw = f"{out_name}_{tag}_chw"
                        tensors[t_chw] = TensorDesc(name=t_chw, shape=[1, c_s, h_s * w_s], dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_transpose",
                            op_type="Transpose",
                            inputs=[t_name],
                            outputs=[t_chw],
                            attrs={"perm": [0, 2, 1]},
                        ))
                        op_counter += 1
                        t_nchw = f"{out_name}_{tag}_nchw"
                        tensors[t_nchw] = TensorDesc(name=t_nchw, shape=[1, c_s, h_s, w_s], dtype="FP32")
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_reshape",
                            op_type="Reshape",
                            inputs=[t_chw],
                            outputs=[t_nchw],
                            attrs={"shape": [1, c_s, h_s, w_s]},
                        ))
                        return t_nchw

                    a_flat = _to_nchw_if_spatial(resolve_or_materialize(a_node), "a")
                    b_flat = _to_nchw_if_spatial(resolve_or_materialize(b_node), "b")
                    a_sh = _tensor_shape(a_node)
                    b_sh = _tensor_shape(b_node)
                    ha = int(math.prod(a_sh[:-2])) if len(a_sh) > 2 else 1
                    hb = int(math.prod(b_sh[:-2])) if len(b_sh) > 2 else 1
                    m_dim = int(a_sh[-2])
                    k_dim = int(a_sh[-1])
                    n_dim = int(out_shape[-1])
                    tensors[out_name] = TensorDesc(name=out_name, shape=list(out_shape), dtype="FP32")
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_bmm",
                        op_type="BatchedMatMul",
                        inputs=[a_flat, b_flat],
                        outputs=[out_name],
                        attrs={
                            "num_heads_a": ha,
                            "num_heads_b": hb,
                            "m": m_dim,
                            "k": k_dim,
                            "n": n_dim,
                            "transpose_b": bool(tb),
                            "scale": 1.0,
                        },
                    ))

            elif "conv2d" in tname or tname in ("convolution.default", "convolution"):
                x_name = resolve_or_materialize(fx_node.args[0], expected_nchw=True)
                w_arg = fx_node.args[1]
                w_fqn = param_map[w_arg.name] if w_arg.name in param_map else store_const_param(const_env[w_arg.name], w_arg.name)
                p = {"weight": w_fqn}
                if len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    b_arg = fx_node.args[2]
                    p["bias"] = param_map[b_arg.name] if b_arg.name in param_map else store_const_param(const_env[b_arg.name], b_arg.name)
                stride = _pair(fx_node.args[3] if len(fx_node.args) > 3 else None, [1, 1])
                padding = _pair(fx_node.args[4] if len(fx_node.args) > 4 else None, [0, 0])
                dilation = _pair(fx_node.args[5] if len(fx_node.args) > 5 else None, [1, 1])
                if "convolution" in tname:
                    groups = int(fx_node.args[8]) if len(fx_node.args) > 8 else 1
                else:
                    groups = int(fx_node.args[6]) if len(fx_node.args) > 6 else 1
                h_in, w_in, c_in = nchw_spatial[x_name]
                c_out, h_out, w_out = out_shape[1], out_shape[2], out_shape[3]
                kh, kw = int(params[w_fqn].shape[2]), int(params[w_fqn].shape[3])
                reg_tensor(out_name, out_shape)
                if groups > 1 and groups == c_in == c_out:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_dwconv2d",
                        op_type="DepthwiseConv2d",
                        inputs=[x_name],
                        outputs=[out_name],
                        attrs={
                            "groups": groups,
                            "kernel_size": [kh, kw],
                            "stride": stride,
                            "padding": padding,
                            "dilation": dilation,
                            "h_in": h_in,
                            "w_in": w_in,
                            "h_out": h_out,
                            "w_out": w_out,
                        },
                        params=p,
                    ))
                else:
                    conv_attrs: Dict[str, Any] = {
                        "stride": stride,
                        "padding": padding,
                        "dilation": dilation,
                        "kernel_size": [kh, kw],
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    }
                    if groups > 1:
                        conv_attrs["groups"] = groups
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_conv2d",
                        op_type="Conv2d",
                        inputs=[x_name],
                        outputs=[out_name],
                        attrs=conv_attrs,
                        params=p,
                    ))

            elif tname in ("max_pool2d.default", "max_pool2d_with_indices.default", "max_pool2d"):
                x_name = resolve(fx_node.args[0])
                ks = _pair(fx_node.args[1], [2, 2])
                stride = _pair(fx_node.args[2] if len(fx_node.args) > 2 else None, ks)
                padding = _pair(fx_node.args[3] if len(fx_node.args) > 3 else None, [0, 0])
                dilation = _pair(fx_node.args[4] if len(fx_node.args) > 4 else None, [1, 1])
                ceil_mode = bool(fx_node.args[5]) if len(fx_node.args) > 5 else False
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_maxpool2d",
                    op_type="Pool2d",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={
                        "pool_mode": "max",
                        "kernel_size": ks,
                        "stride": stride,
                        "padding": padding,
                        "dilation": dilation,
                        "ceil_mode": ceil_mode,
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    },
                ))

            elif tname in ("avg_pool2d.default", "avg_pool2d"):
                x_name = resolve(fx_node.args[0])
                ks = _pair(fx_node.args[1], [2, 2])
                stride = _pair(fx_node.args[2] if len(fx_node.args) > 2 else None, ks)
                padding = _pair(fx_node.args[3] if len(fx_node.args) > 3 else None, [0, 0])
                ceil_mode = bool(fx_node.args[4]) if len(fx_node.args) > 4 else False
                count_include_pad = bool(fx_node.args[5]) if len(fx_node.args) > 5 else True
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_avgpool2d",
                    op_type="Pool2d",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={
                        "pool_mode": "avg",
                        "kernel_size": ks,
                        "stride": stride,
                        "padding": padding,
                        "ceil_mode": ceil_mode,
                        "count_include_pad": count_include_pad,
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    },
                ))

            elif tname in ("adaptive_avg_pool2d.default", "adaptive_avg_pool2d"):
                x_name = resolve(fx_node.args[0])
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                sh = max(1, h_in // max(1, h_out))
                sw = max(1, w_in // max(1, w_out))
                kh = h_in - (h_out - 1) * sh
                kw = w_in - (w_out - 1) * sw
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_adaptive_avgpool2d",
                    op_type="Pool2d",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={
                        "pool_mode": "avg",
                        "adaptive": True,
                        "kernel_size": [kh, kw],
                        "stride": [sh, sw],
                        "padding": [0, 0],
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    },
                ))

            elif tname in (
                "upsample_nearest2d.vec",
                "upsample_nearest2d.default",
                "upsample_bilinear2d.vec",
                "upsample_bilinear2d.default",
            ):
                x_name = resolve(fx_node.args[0])
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                is_bilinear = "bilinear" in tname
                mode_str = "bilinear" if is_bilinear else "nearest"
                align_corners = bool(fx_node.args[2]) if (is_bilinear and len(fx_node.args) > 2) else False
                scale_h: Optional[float] = None
                scale_w: Optional[float] = None
                if tname == "upsample_nearest2d.vec" and len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    sf = list(fx_node.args[2])
                    scale_h, scale_w = float(sf[0]), float(sf[1])
                elif tname == "upsample_nearest2d.default" and len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    scale_h = float(fx_node.args[2])
                    scale_w = float(fx_node.args[3]) if len(fx_node.args) > 3 and fx_node.args[3] is not None else scale_h
                elif tname == "upsample_bilinear2d.vec" and len(fx_node.args) > 3 and fx_node.args[3] is not None:
                    sf = list(fx_node.args[3])
                    scale_h, scale_w = float(sf[0]), float(sf[1])
                elif tname == "upsample_bilinear2d.default" and len(fx_node.args) > 3 and fx_node.args[3] is not None:
                    scale_h = float(fx_node.args[3])
                    scale_w = float(fx_node.args[4]) if len(fx_node.args) > 4 and fx_node.args[4] is not None else scale_h
                resize_attrs: Dict[str, Any] = {
                    "mode": mode_str,
                    "h_in": h_in,
                    "w_in": w_in,
                    "h_out": h_out,
                    "w_out": w_out,
                    "align_corners": align_corners,
                }
                if scale_h is not None and scale_w is not None:
                    resize_attrs["scale_h"] = scale_h
                    resize_attrs["scale_w"] = scale_w
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_resize",
                    op_type="Resize",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs=resize_attrs,
                ))

            elif tname in ("grid_sampler_2d.default", "grid_sampler.default"):
                x_name = resolve_or_materialize(fx_node.args[0])
                grid_arg = fx_node.args[1]
                if isinstance(grid_arg, torch.fx.Node) and grid_arg.name in head_view_origin:
                    grid_name = head_view_origin[grid_arg.name][0]
                else:
                    grid_name = resolve_or_materialize(grid_arg)
                raw_mode = fx_node.args[2] if len(fx_node.args) > 2 else 0
                raw_pad = fx_node.args[3] if len(fx_node.args) > 3 else 0
                align_corners = bool(fx_node.args[4]) if len(fx_node.args) > 4 else False
                mode_str = _GRID_SAMPLE_MODES.get(int(raw_mode), "bilinear") if isinstance(raw_mode, int) else str(raw_mode)
                pad_str = _GRID_SAMPLE_PADS.get(int(raw_pad), "zeros") if isinstance(raw_pad, int) else str(raw_pad)
                is_nchw_spatial = x_name in nchw_spatial
                if is_nchw_spatial:
                    h_in, w_in, _c_in = nchw_spatial[x_name]
                else:
                    in_shape = _tensor_shape(fx_node.args[0])
                    h_in, w_in = int(in_shape[2]), int(in_shape[3])
                h_out, w_out = int(out_shape[2]), int(out_shape[3])
                reg_tensor(out_name, out_shape, force_raw_4d=(not is_nchw_spatial))
                gs_attrs: Dict[str, Any] = {
                    "mode": mode_str,
                    "padding_mode": pad_str,
                    "align_corners": align_corners,
                    "h_in": h_in,
                    "w_in": w_in,
                    "h_out": h_out,
                    "w_out": w_out,
                }
                if not is_nchw_spatial:
                    gs_attrs["layout"] = "NCHW"
                    gs_attrs["n_batch"] = int(out_shape[0])
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_grid_sample",
                    op_type="GridSample",
                    inputs=[x_name, grid_name],
                    outputs=[out_name],
                    attrs=gs_attrs,
                ))

            elif tname in ("embedding.default", "embedding"):
                w_node = fx_node.args[0]
                idx_node = fx_node.args[1]
                idx_name = resolve(idx_node)
                p = {}
                emb_inputs: List[str]
                if isinstance(w_node, torch.fx.Node) and w_node.name in param_map:
                    w_fqn = param_map[w_node.name]
                    p["weight"] = w_fqn
                    w_sh = list(params[w_fqn].shape)
                    emb_inputs = [idx_name]
                else:
                    w_name = resolve(w_node)
                    w_sh = _tensor_shape(w_node)
                    emb_inputs = [w_name, idx_name]
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_embedding",
                    op_type="Embedding",
                    inputs=emb_inputs,
                    outputs=[out_name],
                    attrs={"num_embeddings": int(w_sh[0]), "embedding_dim": int(w_sh[1])},
                    params=p,
                ))

            elif tname in ("index_select.default", "gather.default"):
                src_node = fx_node.args[0]
                x_name = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[1]) % len(in_shape)
                mapped_dim = 2 if (x_name in nchw_spatial and len(in_shape) == 4 and raw_dim == 1) else raw_dim
                idx_node = fx_node.args[2]
                g_inputs = [x_name]
                g_params: Dict[str, str] = {}
                idx_res = resolve(idx_node)
                if isinstance(idx_node, torch.fx.Node) and idx_node.name in param_map:
                    g_params["indices"] = param_map[idx_node.name]
                elif idx_res in const_env:
                    idx_arr = np.ascontiguousarray(const_env[idx_res], dtype=np.int64)
                    g_params["indices"] = store_const_param(idx_arr, existing_name=idx_res)
                else:
                    g_inputs.append(resolve_or_materialize(idx_node))
                reg_tensor(
                    out_name,
                    out_shape,
                    dtype=_tensor_dtype_str(fx_node),
                    force_raw_4d=(x_name not in nchw_spatial),
                )
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_gather",
                    op_type="Gather",
                    inputs=g_inputs,
                    outputs=[out_name],
                    attrs={
                        "dim": mapped_dim,
                        "gather_mode": "gather" if "gather" in tname else "index_select",
                    },
                    params=g_params,
                ))

            elif tname in ("index.Tensor", "_unsafe_index.Tensor"):
                src_node = fx_node.args[0]
                x_name = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                idx_list = list(fx_node.args[1]) if len(fx_node.args) > 1 else []
                non_none = [(d, idx_arg) for d, idx_arg in enumerate(idx_list) if idx_arg is not None]
                if len(non_none) != 1:
                    raise NotImplementedError(
                        f"export_pytorch_model: aten.index.Tensor with {len(non_none)} index tensors "
                        f"is not supported (node={fx_node.name})"
                    )
                raw_dim, idx_node = non_none[0]
                norm_dim = raw_dim % len(in_shape)
                mapped_dim = 2 if (x_name in nchw_spatial and len(in_shape) == 4 and norm_dim == 1) else norm_dim
                g_inputs = [x_name]
                g_params = {}
                idx_res = resolve(idx_node)
                if isinstance(idx_node, torch.fx.Node) and idx_node.name in param_map:
                    g_params["indices"] = param_map[idx_node.name]
                elif idx_res in const_env:
                    idx_arr = np.ascontiguousarray(const_env[idx_res], dtype=np.int64)
                    g_params["indices"] = store_const_param(idx_arr, existing_name=idx_res)
                else:
                    g_inputs.append(resolve_or_materialize(idx_node))
                reg_tensor(
                    out_name,
                    out_shape,
                    dtype=_tensor_dtype_str(fx_node),
                    force_raw_4d=(x_name not in nchw_spatial),
                )
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_gather",
                    op_type="Gather",
                    inputs=g_inputs,
                    outputs=[out_name],
                    attrs={
                        "dim": mapped_dim,
                        "gather_mode": "index_select",
                    },
                    params=g_params,
                ))

            elif "batch_norm" in tname:
                x_name = resolve_or_materialize(fx_node.args[0], expected_nchw=True)
                p = {
                    "running_mean": param_map[fx_node.args[3].name],
                    "running_var": param_map[fx_node.args[4].name],
                }
                if fx_node.args[1] is not None:
                    p["weight"] = param_map[fx_node.args[1].name]
                if fx_node.args[2] is not None:
                    p["bias"] = param_map[fx_node.args[2].name]
                eps = float(fx_node.args[7]) if len(fx_node.args) > 7 else 1e-5
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_batchnorm2d",
                    op_type="BatchNorm2d",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={"eps": eps},
                    params=p,
                ))

            elif tname in ("cat.default", "cat"):
                raw_cat_args = list(fx_node.args[0])
                dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else 0
                is_chw_flat_cat = (
                    len(out_shape) == 3
                    and (dim % 3) == 2
                    and bool(raw_cat_args)
                    and all(isinstance(a, torch.fx.Node) and a.name in nchw_flat_chw for a in raw_cat_args)
                    and bool(fx_node.users)
                    and all(_is_chw_to_hwc_transpose(u) for u in fx_node.users)
                )
                if is_chw_flat_cat:
                    in_list = [nchw_flat_chw[a.name] for a in raw_cat_args]
                    axis = 1
                    eff_out_shape = [out_shape[0], out_shape[2], out_shape[1]]
                    any_nchw_cat = True
                else:
                    any_nchw_cat = any(resolve(a) in nchw_spatial for a in raw_cat_args)
                    in_list = [resolve_or_materialize(a, expected_nchw=any_nchw_cat) for a in raw_cat_args]
                    axis = -1 if (len(out_shape) == 4 and dim == 1 and any_nchw_cat) else dim
                    eff_out_shape = out_shape

                if len(in_list) == 1:
                    if is_chw_flat_cat:
                        nchw_flat_chw[out_name] = in_list[0]
                    else:
                        alias_map[out_name] = in_list[0]
                elif len(in_list) == 2:
                    reg_tensor(out_name, eff_out_shape, force_raw_4d=(len(eff_out_shape) == 4 and not any_nchw_cat))
                    if is_chw_flat_cat:
                        nchw_flat_chw[out_name] = out_name
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_concat",
                        op_type="Concat",
                        inputs=in_list,
                        outputs=[out_name],
                        attrs={"axis": axis},
                    ))
                else:
                    # Balanced binary tree of 2-input Concat nodes so CONCAT_C handles any N branches.
                    level = list(in_list)
                    tree_idx = 0
                    while len(level) > 2:
                        nxt_level: List[str] = []
                        li = 0
                        while li < len(level):
                            if li + 1 < len(level):
                                a_t, b_t = level[li], level[li + 1]
                                a_sh = list(tensors[a_t].shape)
                                b_sh = list(tensors[b_t].shape)
                                norm_ax = axis % len(a_sh)
                                new_sh = list(a_sh)
                                new_sh[norm_ax] = a_sh[norm_ax] + b_sh[norm_ax]
                                tree_idx += 1
                                t_mid = f"{out_name}_c{tree_idx}"
                                tensors[t_mid] = TensorDesc(
                                    name=t_mid, shape=new_sh, dtype=tensors[a_t].dtype
                                )
                                if len(eff_out_shape) == 4 and dim == 1 and a_t in nchw_spatial:
                                    h_s, w_s, _ = nchw_spatial[a_t]
                                    nchw_spatial[t_mid] = (h_s, w_s, new_sh[-1])
                                op_counter += 1
                                nodes.append(OpNode(
                                    op_id=f"op_{op_counter:03d}_concat",
                                    op_type="Concat",
                                    inputs=[a_t, b_t],
                                    outputs=[t_mid],
                                    attrs={"axis": axis},
                                ))
                                nxt_level.append(t_mid)
                                li += 2
                            else:
                                nxt_level.append(level[li])
                                li += 1
                        level = nxt_level
                    reg_tensor(out_name, eff_out_shape, force_raw_4d=(len(eff_out_shape) == 4 and not any_nchw_cat))
                    if is_chw_flat_cat:
                        nchw_flat_chw[out_name] = out_name
                    op_counter += 1
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_concat",
                        op_type="Concat",
                        inputs=level,
                        outputs=[out_name],
                        attrs={"axis": axis},
                    ))

            elif tname in ("stack.default", "stack"):
                raw_stack_args = list(fx_node.args[0])
                raw_dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else 0
                norm_dim = raw_dim % len(out_shape)
                dt_str = _tensor_dtype_str(fx_node)
                unsq_names: List[str] = []
                for si, s_arg in enumerate(raw_stack_args):
                    st_name = resolve_or_materialize(s_arg)
                    st_sh = list(tensors[st_name].shape)
                    u_sh = st_sh[:norm_dim] + [1] + st_sh[norm_dim:]
                    u_name = out_name if len(raw_stack_args) == 1 else f"{out_name}_u{si}"
                    op_counter += 1
                    tensors[u_name] = TensorDesc(name=u_name, shape=u_sh, dtype=dt_str)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_reshape",
                        op_type="Reshape",
                        inputs=[st_name],
                        outputs=[u_name],
                        attrs={"shape": u_sh},
                    ))
                    unsq_names.append(u_name)

                if len(unsq_names) == 2:
                    op_counter += 1
                    tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype=dt_str)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_concat",
                        op_type="Concat",
                        inputs=unsq_names,
                        outputs=[out_name],
                        attrs={"axis": norm_dim},
                    ))
                elif len(unsq_names) > 2:
                    level = list(unsq_names)
                    tree_idx = 0
                    while len(level) > 2:
                        nxt_level = []
                        li = 0
                        while li < len(level):
                            if li + 1 < len(level):
                                a_t, b_t = level[li], level[li + 1]
                                a_sh = list(tensors[a_t].shape)
                                b_sh = list(tensors[b_t].shape)
                                new_sh = list(a_sh)
                                new_sh[norm_dim] = a_sh[norm_dim] + b_sh[norm_dim]
                                tree_idx += 1
                                t_mid = f"{out_name}_sc{tree_idx}"
                                tensors[t_mid] = TensorDesc(name=t_mid, shape=new_sh, dtype=dt_str)
                                op_counter += 1
                                nodes.append(OpNode(
                                    op_id=f"op_{op_counter:03d}_concat",
                                    op_type="Concat",
                                    inputs=[a_t, b_t],
                                    outputs=[t_mid],
                                    attrs={"axis": norm_dim},
                                ))
                                nxt_level.append(t_mid)
                                li += 2
                            else:
                                nxt_level.append(level[li])
                                li += 1
                        level = nxt_level
                    op_counter += 1
                    tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype=dt_str)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_concat",
                        op_type="Concat",
                        inputs=level,
                        outputs=[out_name],
                        attrs={"axis": norm_dim},
                    ))

            elif tname in ("_log_softmax.default", "log_softmax.int", "log_softmax"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else -1
                raw_4d_flag = src_t not in nchw_spatial
                if src_t in nchw_spatial and len(in_shape) == 4:
                    norm_d = raw_dim % 4
                    axis = -1 if norm_d == 1 else norm_d
                else:
                    norm_d = raw_dim % len(in_shape)
                    axis = norm_d
                red_shape = list(tensors[src_t].shape)
                red_shape[axis] = 1
                m_name = f"{out_name}_lsm_max"
                tensors[m_name] = TensorDesc(name=m_name, shape=red_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_reduce_max",
                    op_type="ReduceMax",
                    inputs=[src_t],
                    outputs=[m_name],
                    attrs={"axes": [axis], "keepdim": True},
                ))
                op_counter += 1
                sh_name = f"{out_name}_lsm_sub"
                reg_tensor(sh_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_sub",
                    op_type="Sub",
                    inputs=[src_t, m_name],
                    outputs=[sh_name],
                ))
                op_counter += 1
                ex_name = f"{out_name}_lsm_exp"
                reg_tensor(ex_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_exp",
                    op_type="Exp",
                    inputs=[sh_name],
                    outputs=[ex_name],
                ))
                op_counter += 1
                s_name = f"{out_name}_lsm_sum"
                tensors[s_name] = TensorDesc(name=s_name, shape=red_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_reduce_sum",
                    op_type="ReduceSum",
                    inputs=[ex_name],
                    outputs=[s_name],
                    attrs={"axes": [axis], "keepdim": True},
                ))
                op_counter += 1
                lg_name = f"{out_name}_lsm_log"
                tensors[lg_name] = TensorDesc(name=lg_name, shape=red_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_log",
                    op_type="Log",
                    inputs=[s_name],
                    outputs=[lg_name],
                ))
                op_counter += 1
                reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_sub",
                    op_type="Sub",
                    inputs=[sh_name, lg_name],
                    outputs=[out_name],
                ))

            elif tname in ("softmax.int", "_softmax.default", "softmax"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else -1
                if src_t in nchw_spatial and len(in_shape) == 4:
                    norm_d = raw_dim % 4
                    axis = -1 if norm_d == 1 else norm_d
                else:
                    norm_d = raw_dim % len(in_shape)
                    axis = -1 if norm_d == len(in_shape) - 1 else norm_d
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_softmax",
                    op_type="Softmax",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"axis": axis},
                ))

            elif tname in ("sum.dim_IntList", "sum.default", "sum"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dims = fx_node.args[1] if len(fx_node.args) > 1 else None
                keepdim = bool(fx_node.args[2]) if len(fx_node.args) > 2 else bool(fx_node.kwargs.get("keepdim", False))
                axes: Optional[List[int]] = None
                if raw_dims is not None:
                    dim_list = [int(d) % len(in_shape) for d in (raw_dims if isinstance(raw_dims, (list, tuple)) else [raw_dims])]
                    if src_t in nchw_spatial and len(in_shape) == 4:
                        if dim_list == [1]:
                            axes = [-1]
                        elif sorted(dim_list) == [2, 3]:
                            axes = [1]
                        else:
                            axes = dim_list
                    else:
                        axes = dim_list
                reg_tensor(out_name, out_shape, force_raw_4d=(len(out_shape) == 4 and not (src_t in nchw_spatial and axes in ([-1], [1]))))
                sum_attrs: Dict[str, Any] = {"keepdim": keepdim}
                if axes is not None:
                    sum_attrs["axes"] = axes
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_reduce_sum",
                    op_type="ReduceSum",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs=sum_attrs,
                ))

            elif tname in ("mean.dim", "mean.default", "mean"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dims = fx_node.args[1] if len(fx_node.args) > 1 else None
                keepdim = bool(fx_node.args[2]) if len(fx_node.args) > 2 else bool(fx_node.kwargs.get("keepdim", False))
                axes = None
                if raw_dims is None or (isinstance(raw_dims, (list, tuple)) and len(raw_dims) == 0):
                    reduced_numel = int(math.prod(in_shape))
                else:
                    dim_list = [int(d) % len(in_shape) for d in (raw_dims if isinstance(raw_dims, (list, tuple)) else [raw_dims])]
                    reduced_numel = int(math.prod(in_shape[d] for d in set(dim_list)))
                    if src_t in nchw_spatial and len(in_shape) == 4:
                        if dim_list == [1]:
                            axes = [-1]
                        elif sorted(dim_list) == [2, 3]:
                            axes = [1]
                        else:
                            axes = dim_list
                    else:
                        axes = dim_list
                sum_name = f"{out_name}_mean_sum"
                raw_4d_flag = len(out_shape) == 4 and not (src_t in nchw_spatial and axes in ([-1], [1]))
                reg_tensor(sum_name, out_shape, force_raw_4d=raw_4d_flag)
                sum_attrs = {"keepdim": keepdim}
                if axes is not None:
                    sum_attrs["axes"] = axes
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_reduce_sum",
                    op_type="ReduceSum",
                    inputs=[src_t],
                    outputs=[sum_name],
                    attrs=sum_attrs,
                ))
                op_counter += 1
                reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_scale",
                    op_type="Scale",
                    inputs=[sum_name],
                    outputs=[out_name],
                    attrs={"alpha": 1.0 / float(max(1, reduced_numel))},
                ))

            elif tname in ("amax.default", "max.dim"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dims = fx_node.args[1] if len(fx_node.args) > 1 else None
                keepdim = bool(fx_node.args[2]) if len(fx_node.args) > 2 else bool(fx_node.kwargs.get("keepdim", False))
                axes = None
                if raw_dims is not None:
                    dim_list = [int(d) % len(in_shape) for d in (raw_dims if isinstance(raw_dims, (list, tuple)) else [raw_dims])]
                    if src_t in nchw_spatial and len(in_shape) == 4:
                        if dim_list == [1]:
                            axes = [-1]
                        elif sorted(dim_list) == [2, 3]:
                            axes = [1]
                        else:
                            axes = dim_list
                    else:
                        axes = dim_list
                reg_tensor(out_name, out_shape, force_raw_4d=(len(out_shape) == 4 and not (src_t in nchw_spatial and axes in ([-1], [1]))))
                max_attrs: Dict[str, Any] = {"keepdim": keepdim}
                if axes is not None:
                    max_attrs["axes"] = axes
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_reduce_max",
                    op_type="ReduceMax",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs=max_attrs,
                ))

            elif tname in ("constant_pad_nd.default", "pad.default"):
                src_node = fx_node.args[0]
                src_t = resolve_or_materialize(src_node)
                pad_vals = [int(v) for v in fx_node.args[1]]
                pad_const = float(fx_node.args[2]) if len(fx_node.args) > 2 and fx_node.args[2] is not None else 0.0
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_pad",
                    op_type="Pad",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"pad": pad_vals, "value": pad_const},
                ))

            elif "gelu" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_gelu",
                    op_type="GELU",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"approximate": fx_node.kwargs.get("approximate", "none")},
                ))

            elif "hardswish" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_hardswish",
                    op_type="HardSwish",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif "silu" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_silu",
                    op_type="SiLU",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif "leaky_relu" in tname:
                slope = float(fx_node.args[1]) if len(fx_node.args) > 1 and fx_node.args[1] is not None else 0.01
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_leaky_relu",
                    op_type="LeakyReLU",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"negative_slope": slope},
                ))

            elif "relu" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_relu",
                    op_type="ReLU",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif "sigmoid" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_sigmoid",
                    op_type="Sigmoid",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("tanh.default", "tanh_.default", "tanh"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_tanh",
                    op_type="Tanh",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("abs.default", "abs_.default", "abs"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_abs",
                    op_type="Abs",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("neg.default", "neg_.default", "neg"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_neg",
                    op_type="Neg",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("log.default", "log"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_log",
                    op_type="Log",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("exp.default", "exp"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_exp",
                    op_type="Exp",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("rsqrt.default", "rsqrt"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_rsqrt",
                    op_type="Rsqrt",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("reciprocal.default", "reciprocal"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_rcp",
                    op_type="Rcp",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("sqrt.default", "sqrt"):
                src_t = resolve_or_materialize(fx_node.args[0])
                raw_4d_flag = src_t not in nchw_spatial
                src_prod = next((nd for nd in reversed(nodes) if nd.outputs and nd.outputs[0] == src_t), None)
                known_pos = (
                    src_prod is not None
                    and src_prod.op_type == "AddConst"
                    and float(src_prod.attrs.get("beta", 0.0)) > 0.0
                )
                rsqrt_in = src_t
                if not known_pos:
                    rsqrt_in = f"{out_name}_sqrt_pos"
                    reg_tensor(rsqrt_in, out_shape, force_raw_4d=raw_4d_flag)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_clamp",
                        op_type="Clamp",
                        inputs=[src_t],
                        outputs=[rsqrt_in],
                        attrs={"min": 1e-37, "max": 1e30},
                    ))
                    op_counter += 1
                r_name = f"{out_name}_rsqrt"
                reg_tensor(r_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_rsqrt",
                    op_type="Rsqrt",
                    inputs=[rsqrt_in],
                    outputs=[r_name],
                ))
                op_counter += 1
                reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_mul",
                    op_type="Mul",
                    inputs=[src_t, r_name],
                    outputs=[out_name],
                ))

            elif tname in ("pow.Tensor_Scalar", "pow.Tensor_Tensor", "pow"):
                src_t = resolve_or_materialize(fx_node.args[0])
                raw_4d_flag = src_t not in nchw_spatial
                exp_sc = extract_scalar_value(fx_node.args[1])
                reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                if exp_sc is not None:
                    if abs(exp_sc - 2.0) < 1e-7:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_mul",
                            op_type="Mul",
                            inputs=[src_t, src_t],
                            outputs=[out_name],
                        ))
                    elif abs(exp_sc + 1.0) < 1e-7:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_rcp",
                            op_type="Rcp",
                            inputs=[src_t],
                            outputs=[out_name],
                        ))
                    elif abs(exp_sc + 0.5) < 1e-7:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_rsqrt",
                            op_type="Rsqrt",
                            inputs=[src_t],
                            outputs=[out_name],
                        ))
                    else:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_pow",
                            op_type="Pow",
                            inputs=[src_t],
                            outputs=[out_name],
                            attrs={"exponent": float(exp_sc)},
                        ))
                else:
                    exp_t = resolve_or_materialize(fx_node.args[1], expected_nchw=(not raw_4d_flag))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_pow",
                        op_type="Pow",
                        inputs=[src_t, exp_t],
                        outputs=[out_name],
                    ))

            elif tname in ("sin.default", "sin"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_sin",
                    op_type="Sin",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("cos.default", "cos"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_cos",
                    op_type="Cos",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif tname in ("erf.default", "erf"):
                src_t = resolve_or_materialize(fx_node.args[0])
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_erf",
                    op_type="Erf",
                    inputs=[src_t],
                    outputs=[out_name],
                ))

            elif "clamp" in tname or "hardtanh" in tname:
                src_t = resolve_or_materialize(fx_node.args[0])
                if "clamp_min" in tname:
                    lo_val = extract_scalar_value(fx_node.args[1]) if len(fx_node.args) > 1 else None
                    lo = -1e30 if lo_val is None else lo_val
                    hi = 1e30
                elif "clamp_max" in tname:
                    hi_val = extract_scalar_value(fx_node.args[1]) if len(fx_node.args) > 1 else None
                    lo = -1e30
                    hi = 1e30 if hi_val is None else hi_val
                else:
                    default_lo = -1.0 if "hardtanh" in tname else -1e30
                    default_hi = 1.0 if "hardtanh" in tname else 1e30
                    raw_lo = fx_node.args[1] if len(fx_node.args) > 1 and fx_node.args[1] is not None else fx_node.kwargs.get("min", default_lo)
                    raw_hi = fx_node.args[2] if len(fx_node.args) > 2 and fx_node.args[2] is not None else fx_node.kwargs.get("max", default_hi)
                    lo_val = extract_scalar_value(raw_lo)
                    hi_val = extract_scalar_value(raw_hi)
                    lo = default_lo if lo_val is None else lo_val
                    hi = default_hi if hi_val is None else hi_val
                reg_tensor(out_name, out_shape, force_raw_4d=(src_t not in nchw_spatial))
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_clamp",
                    op_type="Clamp",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"min": float(lo), "max": float(hi)},
                ))

            elif tname in ("rsub.Scalar", "rsub.Tensor", "rsub"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                alpha_v = float(fx_node.kwargs.get("alpha", fx_node.args[2] if len(fx_node.args) > 2 else 1.0))
                x_t = resolve_or_materialize(a0)
                raw_4d_flag = x_t not in nchw_spatial
                other_sc = extract_scalar_value(a1)
                if other_sc is not None:
                    neg_name = f"{out_name}_rsub_neg"
                    reg_tensor(neg_name, out_shape, force_raw_4d=raw_4d_flag)
                    if abs(alpha_v - 1.0) < 1e-7:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_neg",
                            op_type="Neg",
                            inputs=[x_t],
                            outputs=[neg_name],
                        ))
                    else:
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_scale",
                            op_type="Scale",
                            inputs=[x_t],
                            outputs=[neg_name],
                            attrs={"alpha": -alpha_v},
                        ))
                    op_counter += 1
                    reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[neg_name],
                        outputs=[out_name],
                        attrs={"beta": float(other_sc)},
                    ))
                else:
                    other_t = resolve_or_materialize(a1, expected_nchw=(not raw_4d_flag))
                    sub_rhs = x_t
                    if abs(alpha_v - 1.0) >= 1e-7:
                        sub_rhs = f"{out_name}_rsub_sc"
                        reg_tensor(sub_rhs, tensors[x_t].shape, force_raw_4d=raw_4d_flag)
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_scale",
                            op_type="Scale",
                            inputs=[x_t],
                            outputs=[sub_rhs],
                            attrs={"alpha": alpha_v},
                        ))
                        op_counter += 1
                    reg_tensor(out_name, out_shape, force_raw_4d=(raw_4d_flag and other_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_sub",
                        op_type="Sub",
                        inputs=[other_t, sub_rhs],
                        outputs=[out_name],
                    ))

            elif tname in (
                "div.Tensor",
                "div.Scalar",
                "true_divide.Tensor",
                "true_divide.Scalar",
                "divide.Tensor",
                "divide.Scalar",
                "div",
            ):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                sc_div = extract_scalar_value(a1)
                sc_num = extract_scalar_value(a0)
                if sc_div is not None:
                    x_t = resolve_or_materialize(a0)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_scale",
                        op_type="Scale",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"alpha": 1.0 / float(sc_div)},
                    ))
                elif sc_num is not None:
                    b_t = resolve_or_materialize(a1)
                    raw_4d_flag = b_t not in nchw_spatial
                    if abs(sc_num - 1.0) < 1e-7:
                        reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_rcp",
                            op_type="Rcp",
                            inputs=[b_t],
                            outputs=[out_name],
                        ))
                    else:
                        rcp_name = f"{out_name}_rcp"
                        reg_tensor(rcp_name, out_shape, force_raw_4d=raw_4d_flag)
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_rcp",
                            op_type="Rcp",
                            inputs=[b_t],
                            outputs=[rcp_name],
                        ))
                        op_counter += 1
                        reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_scale",
                            op_type="Scale",
                            inputs=[rcp_name],
                            outputs=[out_name],
                            attrs={"alpha": float(sc_num)},
                        ))
                else:
                    a_t = resolve_or_materialize(a0)
                    a_nchw = a_t in nchw_spatial
                    b_res = resolve(a1)
                    if b_res in const_env and np.all(const_env[b_res] != 0):
                        inv_b = (1.0 / const_env[b_res].astype(np.float64)).astype(np.float32)
                        inv_name = f"{out_name}_inv_const"
                        const_env[inv_name] = inv_b
                        inv_ssa = materialize_const(inv_name, expected_nchw=a_nchw)
                        reg_tensor(out_name, out_shape, force_raw_4d=(not a_nchw))
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_mul",
                            op_type="Mul",
                            inputs=[a_t, inv_ssa],
                            outputs=[out_name],
                        ))
                    else:
                        b_t = resolve_or_materialize(a1, expected_nchw=a_nchw)
                        rcp_name = f"{out_name}_rcp"
                        b_sh = list(tensors[b_t].shape)
                        tensors[rcp_name] = TensorDesc(name=rcp_name, shape=b_sh, dtype="FP32")
                        if b_t in nchw_spatial:
                            nchw_spatial[rcp_name] = nchw_spatial[b_t]
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_rcp",
                            op_type="Rcp",
                            inputs=[b_t],
                            outputs=[rcp_name],
                        ))
                        op_counter += 1
                        reg_tensor(out_name, out_shape, force_raw_4d=(not (a_nchw or b_t in nchw_spatial)))
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_mul",
                            op_type="Mul",
                            inputs=[a_t, rcp_name],
                            outputs=[out_name],
                        ))

            elif tname in ("add.Tensor", "add.Scalar", "add_.Tensor", "add_.Scalar", "add"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                sc1 = extract_scalar_value(a1)
                sc0 = extract_scalar_value(a0)
                if sc1 is not None:
                    x_t = resolve_or_materialize(a0)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"beta": float(sc1)},
                    ))
                elif sc0 is not None:
                    x_t = resolve_or_materialize(a1)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"beta": float(sc0)},
                    ))
                else:
                    r0, r1 = resolve(a0), resolve(a1)
                    any_nchw = (r0 in nchw_spatial) or (r1 in nchw_spatial)
                    t0 = resolve_or_materialize(a0, expected_nchw=any_nchw)
                    t1 = resolve_or_materialize(a1, expected_nchw=any_nchw)
                    reg_tensor(out_name, out_shape, force_raw_4d=(not any_nchw))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_add",
                        op_type="Add",
                        inputs=[t0, t1],
                        outputs=[out_name],
                    ))

            elif tname in ("sub.Tensor", "sub.Scalar", "sub_.Tensor", "sub_.Scalar", "sub"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                sc1 = extract_scalar_value(a1)
                sc0 = extract_scalar_value(a0)
                if sc1 is not None:
                    x_t = resolve_or_materialize(a0)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"beta": -float(sc1)},
                    ))
                elif sc0 is not None:
                    x_t = resolve_or_materialize(a1)
                    raw_4d_flag = x_t not in nchw_spatial
                    neg_name = f"{out_name}_sub_neg"
                    reg_tensor(neg_name, out_shape, force_raw_4d=raw_4d_flag)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_neg",
                        op_type="Neg",
                        inputs=[x_t],
                        outputs=[neg_name],
                    ))
                    op_counter += 1
                    reg_tensor(out_name, out_shape, force_raw_4d=raw_4d_flag)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[neg_name],
                        outputs=[out_name],
                        attrs={"beta": float(sc0)},
                    ))
                else:
                    r0, r1 = resolve(a0), resolve(a1)
                    any_nchw = (r0 in nchw_spatial) or (r1 in nchw_spatial)
                    t0 = resolve_or_materialize(a0, expected_nchw=any_nchw)
                    t1 = resolve_or_materialize(a1, expected_nchw=any_nchw)
                    reg_tensor(out_name, out_shape, force_raw_4d=(not any_nchw))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_sub",
                        op_type="Sub",
                        inputs=[t0, t1],
                        outputs=[out_name],
                    ))

            elif tname in ("mul.Tensor", "mul.Scalar", "mul_.Tensor", "mul_.Scalar", "mul"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                sc1 = extract_scalar_value(a1)
                sc0 = extract_scalar_value(a0)
                if sc1 is not None:
                    x_t = resolve_or_materialize(a0)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_scale",
                        op_type="Scale",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"alpha": float(sc1)},
                    ))
                elif sc0 is not None:
                    x_t = resolve_or_materialize(a1)
                    reg_tensor(out_name, out_shape, force_raw_4d=(x_t not in nchw_spatial))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_scale",
                        op_type="Scale",
                        inputs=[x_t],
                        outputs=[out_name],
                        attrs={"alpha": float(sc0)},
                    ))
                else:
                    r0, r1 = resolve(a0), resolve(a1)
                    any_nchw = (r0 in nchw_spatial) or (r1 in nchw_spatial)
                    t0 = resolve_or_materialize(a0, expected_nchw=any_nchw)
                    t1 = resolve_or_materialize(a1, expected_nchw=any_nchw)
                    reg_tensor(out_name, out_shape, force_raw_4d=(not any_nchw))
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_mul",
                        op_type="Mul",
                        inputs=[t0, t1],
                        outputs=[out_name],
                    ))

            elif canon_name in (
                "aten.full.default",
                "aten.zeros.default",
                "aten.ones.default",
                "aten.full_like.default",
                "aten.zeros_like.default",
                "aten.ones_like.default",
            ):
                if "zeros" in canon_name:
                    fill_v = 0.0
                elif "ones" in canon_name:
                    fill_v = 1.0
                else:
                    fill_v = float(fx_node.args[1]) if len(fx_node.args) > 1 else 0.0
                dt_str = _tensor_dtype_str(fx_node)
                sc_arr = (
                    np.array([int(fill_v)], dtype=np.int64)
                    if dt_str in ("INT64", "INT32", "INT16", "INT8", "UINT8")
                    else np.array([fill_v], dtype=np.float32)
                )
                p_key = store_const_param(sc_arr)
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype=dt_str)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_const",
                    op_type="Broadcast",
                    inputs=[],
                    outputs=[out_name],
                    attrs={"target_shape": list(out_shape), "is_const": True},
                    params={"const": p_key},
                ))

            else:
                raise NotImplementedError(
                    f"export_pytorch_model: unsupported ATen op {tname!r} (node={fx_node.name})"
                )

        elif fx_node.op == "output":
            outs = fx_node.args[0]
            if not isinstance(outs, (tuple, list)):
                outs = (outs,)
            for o in outs:
                graph_outputs.append(resolve_or_materialize(o))

    graph = ATGraph(
        model_name=model_name,
        batch_size=1,
        inputs=graph_inputs,
        outputs=graph_outputs,
        tensors=tensors,
        nodes=nodes,
        metadata={"source": "torch.export"},
    )
    graph.validate()
    graph = _canonicalize_gated_activations(graph)
    graph, params = _lift_unfused_rmsnorm(graph, params)
    graph, params = _canonicalize_fused_qkv_splits(graph, params)
    graph, params = _lift_qknorm(graph, params)
    graph, params = _lift_rope(graph, params)
    graph, params = _simplify_layout_ops(graph, params)

    if apply_folding:
        graph, params = _apply_folding_preserving_grouped_conv(graph, params)

    spatial_hw_meta = {
        tname: [int(h_s), int(w_s)]
        for tname, (h_s, w_s, _c_s) in nchw_spatial.items()
        if tname in graph.tensors
    }
    if spatial_hw_meta:
        graph.metadata["tensor_spatial_hw"] = spatial_hw_meta

    if graph.inputs and example_args[0].ndim == 4 and graph.inputs[0] in nchw_spatial:
        graph.metadata["input_layout"] = "NHWC_FROM_NCHW"
        graph.metadata["input_nchw_shape"] = list(example_args[0].shape)
    if graph.outputs and graph.outputs[0] in nchw_spatial:
        h_o, w_o, c_o = nchw_spatial[graph.outputs[0]]
        graph.metadata["output_layout"] = "NHWC_FROM_NCHW"
        graph.metadata["output_nchw_shape"] = [1, int(c_o), int(h_o), int(w_o)]

    if verify_fp32:
        input_np_map: Dict[str, np.ndarray] = {}
        for inp_name, ex_t in zip(graph.inputs, example_args):
            inp_np = _torch_to_numpy_preserve_int(ex_t)
            if inp_np.ndim == 4 and inp_name in nchw_spatial:
                _, c_i, h_i, w_i = inp_np.shape
                inp_np = np.ascontiguousarray(inp_np.transpose(0, 2, 3, 1).reshape(1, h_i * w_i, c_i))
            input_np_map[inp_name] = inp_np

        ref_cmps: List[np.ndarray] = []
        for out_name, ref_o in zip(graph.outputs, ref_outs_raw):
            ref_cmp = ref_o
            if ref_cmp.ndim == 4 and out_name in nchw_spatial:
                _, c_o, h_o, w_o = ref_cmp.shape
                ref_cmp = np.ascontiguousarray(ref_cmp.transpose(0, 2, 3, 1).reshape(1, h_o * w_o, c_o))
            ref_cmps.append(ref_cmp)

        got_map = eval_at_graph_fp32_extended(graph, params, input_np_map)
        max_diff = 0.0
        min_pcc = 1.0
        for out_name, ref_cmp in zip(graph.outputs, ref_cmps):
            got = got_map[out_name]
            diff = float(np.max(np.abs(got - ref_cmp)))
            max_diff = max(max_diff, diff)
            if got.size > 1 and float(np.std(got)) > 0.0 and float(np.std(ref_cmp)) > 0.0:
                pcc = float(np.corrcoef(got.ravel(), ref_cmp.ravel())[0, 1])
                min_pcc = min(min_pcc, pcc)

        graph.metadata["fp32_fold_max_abs_diff"] = max_diff
        graph.metadata["fp32_fold_pcc"] = min_pcc
        if max_diff > verify_tol:
            raise RuntimeError(
                f"AT-Graph FP32 verification failed: max_abs_diff={max_diff:.6e} > {verify_tol:.6e}"
            )
    return graph, params


def save_exported(graph: ATGraph, params: Dict[str, np.ndarray], out_dir: Path) -> Tuple[Path, Path]:
    """Write an exported ``ATGraph`` JSON and companion ``.params.npz`` archive to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = out_dir / f"{graph.model_name}.atgraph.json"
    params_path = out_dir / f"{graph.model_name}.params.npz"
    graph.save(graph_path)
    np.savez(params_path, **params)
    return graph_path, params_path
