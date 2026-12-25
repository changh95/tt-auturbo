#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Model-Agnostic Gap Audit CLI for arbitrary PyTorch models and the real 5-model suite.

Traces any PyTorch ``nn.Module`` (or all five full-resolution production models
via ``--suite real5``) with ``torch.export`` — automatically using the ``meta``
device for multi-billion-parameter stages so host RAM stays below ``1 GiB`` —
and produces a comprehensive Markdown + JSON hardware/compiler gap audit:

  - Every ATen op type encountered, classified as ``supported`` vs ``unsupported``
    against ``ir.at_graph.SUPPORTED_OPS`` (plus Stage-1 exporter coverage).
  - Exact parameter count and exact MAC FLOPs (``2 * MACs``) across stage repeats.
  - Peak single activation tensor bytes (FP32 and BF16) and count of activation
    tensors exceeding the per-tile L1 threshold (``> 512 KiB``).
  - Target-derived physics Speed-of-Light (SoL) floors on Tenstorrent Blackhole
    p150b (``HiFi2`` & ``LoFi`` FPU compute floors + ``440 GB/s`` GDDR6 DRAM floor).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import importlib
import json
import operator
from pathlib import Path
import resource
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.real_models import (
    REAL5_ORDER,
    REAL_MODELS,
    REAL_STAGE_MODELS,
    RealModelSpec,
    RealStageSpec,
    resolve_real_model_spec,
)
from frontend.export_torch import EXPORTER_SUPPORTED_ATEN_OPS
from frontend.partition_host_device import V1_DEVICE_OPS
import ir.at_graph as at_graph_ir
from targets.target_spec import TargetSpec, get_target

DEFAULT_L1_THRESHOLD_BYTES = 512 * 1024  # 512 KiB per-tile L1 warning threshold
BFP8_BYTES_PER_PARAM = 17.0 / 16.0  # 1.0625 B/param (272 B / 256 elements)
BFP4_BYTES_PER_PARAM = 9.0 / 16.0   # 0.5625 B/param (144 B / 256 elements)

# Exact ATen op -> AT-Graph primitive mapping aligned with ir.at_graph.SUPPORTED_OPS
# (covering Layer 1 pattern lifting, Layer 2 static constant folding & canonical lowerings).
_ATEN_TO_ATGRAPH: Dict[str, str] = {
    # Contractions
    "aten.linear.default": "Linear",
    "aten.mm.default": "Linear",
    "aten.addmm.default": "Linear",
    "aten.bmm.default": "BatchedMatMul",
    "aten.matmul.default": "BatchedMatMul",
    "aten.conv2d.default": "Conv2d",
    "aten.convolution.default": "Conv2d",
    # Normalizations
    "aten.batch_norm.default": "BatchNorm2d",
    "aten._native_batch_norm_legit_no_training.default": "BatchNorm2d",
    "aten.cudnn_batch_norm.default": "BatchNorm2d",
    "aten.layer_norm.default": "LayerNorm",
    "aten.native_layer_norm.default": "LayerNorm",
    "aten.rms_norm.default": "RMSNorm",
    # Attention & positional encodings
    "aten.scaled_dot_product_attention.default": "ScaledDotProductAttn",
    "aten._scaled_dot_product_flash_attention_for_cpu.default": "ScaledDotProductAttn",
    "tt_auturbo.rope.default": "RoPE",
    # Activations, elementwise & canonical SFPU math primitives
    "aten.gelu.default": "GELU",
    "aten.silu.default": "SiLU",
    "aten.silu_.default": "SiLU",
    "aten.relu.default": "ReLU",
    "aten.relu_.default": "ReLU",
    "aten.leaky_relu.default": "LeakyReLU",
    "aten.hardswish.default": "HardSwish",
    "aten.hardswish_.default": "HardSwish",
    "aten.sigmoid.default": "Sigmoid",
    "aten.sigmoid_.default": "Sigmoid",
    "aten.tanh.default": "Tanh",
    "aten.tanh_.default": "Tanh",
    "aten.abs.default": "Abs",
    "aten.abs_.default": "Abs",
    "aten.neg.default": "Neg",
    "aten.neg_.default": "Neg",
    "aten.clamp.default": "Clamp",
    "aten.clamp.Tensor": "Clamp",
    "aten.clamp_min.default": "Clamp",
    "aten.clamp_max.default": "Clamp",
    "aten.hardtanh.default": "Clamp",
    "aten.hardtanh_.default": "Clamp",
    "aten.add.Tensor": "Add",
    "aten.add_.Tensor": "Add",
    "aten.add.Scalar": "AddConst",
    "aten.add_.Scalar": "AddConst",
    "aten.sub.Tensor": "Sub",
    "aten.sub_.Tensor": "Sub",
    "aten.sub.Scalar": "AddConst",
    "aten.sub_.Scalar": "AddConst",
    "aten.rsub.Scalar": "Neg",
    "aten.rsub.Tensor": "Sub",
    "aten.mul.Tensor": "Mul",
    "aten.mul_.Tensor": "Mul",
    "aten.mul.Scalar": "Scale",
    "aten.mul_.Scalar": "Scale",
    "aten.div.Tensor": "Div",
    "aten.div.Scalar": "Scale",
    "aten.true_divide.Tensor": "Div",
    "aten.true_divide.Scalar": "Scale",
    "aten.divide.Tensor": "Div",
    "aten.divide.Scalar": "Scale",
    "aten.reciprocal.default": "Rcp",
    "aten.rsqrt.default": "Rsqrt",
    "aten.sqrt.default": "Rsqrt",
    "aten.exp.default": "Exp",
    "aten.log.default": "Log",
    "aten.pow.Tensor_Scalar": "Pow",
    "aten.pow.Tensor_Tensor": "Pow",
    "aten.sin.default": "Sin",
    "aten.cos.default": "Cos",
    "aten.erf.default": "Erf",
    # Reductions & softmax
    "aten._softmax.default": "Softmax",
    "aten.softmax.int": "Softmax",
    "aten._log_softmax.default": "Log",
    "aten.log_softmax.int": "Log",
    "aten.sum.dim_IntList": "ReduceSum",
    "aten.sum.default": "ReduceSum",
    "aten.mean.dim": "ReduceMean",
    "aten.mean.default": "ReduceMean",
    "aten.amax.default": "ReduceMax",
    "aten.max.dim": "ReduceMax",
    # Static constant creation (Layer 2 compile-time constant folding -> Broadcast/params)
    "aten.arange.default": "Broadcast",
    "aten.arange.start": "Broadcast",
    "aten.arange.start_step": "Broadcast",
    "aten.linspace.default": "Broadcast",
    "aten.full.default": "Broadcast",
    "aten.full_like.default": "Broadcast",
    "aten.zeros.default": "Broadcast",
    "aten.zeros_like.default": "Broadcast",
    "aten.ones.default": "Broadcast",
    "aten.ones_like.default": "Broadcast",
    "aten.scalar_tensor.default": "Broadcast",
    # Spatial, pooling, indexing, data movement
    "aten.max_pool2d.default": "Pool2d",
    "aten.max_pool2d_with_indices.default": "Pool2d",
    "aten.avg_pool2d.default": "Pool2d",
    "aten.adaptive_avg_pool2d.default": "Pool2d",
    "aten._adaptive_avg_pool2d.default": "Pool2d",
    "aten.upsample_nearest2d.vec": "Resize",
    "aten.upsample_nearest2d.default": "Resize",
    "aten.upsample_bilinear2d.vec": "Resize",
    "aten.upsample_bilinear2d.default": "Resize",
    "aten.grid_sampler_2d.default": "GridSample",
    "aten.grid_sampler.default": "GridSample",
    "aten.embedding.default": "Embedding",
    "aten.index_select.default": "Gather",
    "aten.gather.default": "Gather",
    "aten.index.Tensor": "Gather",
    "aten._unsafe_index.Tensor": "Gather",
    "aten.cat.default": "Concat",
    "aten.stack.default": "Concat",
    "aten.slice.Tensor": "Slice",
    "aten.narrow.default": "Slice",
    "aten.split.Tensor": "Slice",
    "aten.split_with_sizes.default": "Slice",
    "aten.chunk.default": "Slice",
    "aten.select.int": "Slice",
    "aten.expand.default": "Broadcast",
    "aten.expand_copy.default": "Broadcast",
    "aten.broadcast_to.default": "Broadcast",
    "aten.constant_pad_nd.default": "Pad",
    "aten.pad.default": "Pad",
    # Shape / layout views & dtype casts
    "aten.view.default": "Reshape",
    "aten._unsafe_view.default": "Reshape",
    "aten.reshape.default": "Reshape",
    "aten.flatten.using_ints": "Reshape",
    "aten.unsqueeze.default": "Reshape",
    "aten.squeeze.default": "Reshape",
    "aten.squeeze.dim": "Reshape",
    "aten.squeeze.dims": "Reshape",
    "aten.contiguous.default": "Reshape",
    "aten.clone.default": "Reshape",
    "aten.detach.default": "Reshape",
    "aten.detach_.default": "Reshape",
    "aten.alias.default": "Reshape",
    "aten.to.dtype": "Reshape",
    "aten.to.dtype_layout": "Reshape",
    "aten._to_copy.default": "Reshape",
    "aten.copy.default": "Reshape",
    "aten.lift_fresh_copy.default": "Reshape",
    "aten.transpose.int": "Transpose",
    "aten.permute.default": "Transpose",
    "aten.t.default": "Transpose",
}

ATEN_TO_AT_OP: Dict[str, str] = _ATEN_TO_ATGRAPH

# Synchronized directly with frontend/export_torch.py::EXPORTER_SUPPORTED_ATEN_OPS.
_EXPORTER_LOWERED_ATEN_OPS: Set[str] = set(EXPORTER_SUPPORTED_ATEN_OPS)
EXPORTER_HANDLED_ATENS: Set[str] = _EXPORTER_LOWERED_ATEN_OPS

_STRUCTURAL_FX_ATENS: Set[str] = {
    "operator.getitem",
    "aten._assert_tensor_metadata.default",
    "aten._assert_scalar.default",
    "aten._assert_async.msg",
    "aten.sym_constrain_range.default",
    "aten.sym_constrain_range_for_size.default",
}


# =============================================================================
# Data Structures
# =============================================================================


@dataclass
class PhysicsSoL:
    """Target-derived compute and GDDR6 bandwidth Speed-of-Light floors (ms)."""

    target_id: str
    hifi2_tflops_peak: float
    lofi_tflops_peak: float
    dram_sustained_gbps: float
    chip_l1_pin_cap_bytes: int
    chip_l1_arena_bytes: int
    hifi2_compute_ms: float
    lofi_compute_ms: float
    dram_bfp8_ms: float
    dram_bfp4_ms: float
    dram_cold_bfp8_ms: float
    sol_hifi2_ms: float
    sol_lofi_ms: float
    l1_pin_feasible_bfp8: bool
    l1_pin_feasible_bfp4: bool
    bottleneck_hifi2: str
    bottleneck_lofi: str


@dataclass
class StageAuditReport:
    """Gap audit report for one traced PyTorch ``nn.Module`` stage."""

    stage_name: str
    repeat_count: int
    execution_kind: str
    trace_device: str
    trace_seconds: float
    param_count: int
    flops_per_call: int
    total_flops: int
    elem_flops_per_call: int
    total_fx_op_nodes: int
    supported_op_instances: int
    unsupported_op_instances: int
    exporter_supported_instances: int
    exporter_gap_instances: int
    v1_device_op_instances: int
    aten_op_counts: Dict[str, int]
    supported_aten_ops: Dict[str, int]
    unsupported_aten_ops: Dict[str, int]
    exporter_gap_aten_ops: Dict[str, int]
    aten_to_atgraph: Dict[str, Optional[str]]
    atgraph_op_counts: Dict[str, int]
    structural_op_counts: Dict[str, int]
    total_activation_tensors: int
    peak_activation_fp32_bytes: int
    peak_activation_bf16_bytes: int
    peak_activation_shape: List[int]
    peak_activation_node: str
    peak_activation_op: str
    l1_threshold_bytes: int
    tensors_over_512kib_fp32: int
    tensors_over_512kib_bf16: int
    tensors_over_tile_l1_fp32: int
    physics_sol: PhysicsSoL


@dataclass
class ModelAuditReport:
    """Aggregated gap audit report for a single-stage or multi-stage model."""

    model_name: str
    display_name: str
    domain: str
    input_summary: str
    published_baseline_label: str
    published_baseline_ms: Optional[float]
    active_param_count: int
    extra_vocab_params: int
    total_param_count: int
    total_checkpoint_params: Optional[int]
    total_flops: int
    total_gflops: float
    total_tflops: float
    total_fx_op_nodes: int
    supported_op_instances: int
    unsupported_op_instances: int
    ir_op_coverage_pct: float
    exporter_op_coverage_pct: float
    supported_aten_ops: Dict[str, int]
    unsupported_aten_ops: Dict[str, int]
    exporter_gap_aten_ops: Dict[str, int]
    aten_to_atgraph: Dict[str, Optional[str]]
    atgraph_op_counts: Dict[str, int]
    total_activation_tensors: int
    peak_activation_fp32_bytes: int
    peak_activation_bf16_bytes: int
    peak_activation_shape: List[int]
    peak_activation_stage: str
    peak_activation_node: str
    l1_threshold_bytes: int
    tensors_over_512kib_fp32: int
    tensors_over_512kib_bf16: int
    tensors_over_tile_l1_fp32: int
    physics_sol: PhysicsSoL
    stages: List[StageAuditReport] = field(default_factory=list)
    peak_host_rss_mb: float = 0.0
    notes: List[str] = field(default_factory=list)


# =============================================================================
# Core Model-Agnostic FX Graph Inspection Helpers
# =============================================================================


def _canonical_target_name(target: Any) -> str:
    """Return a stable string identifier for an FX ``call_function`` target."""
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


def _extract_val_tensors(val: Any) -> List[torch.Tensor]:
    """Extract all tensor objects from a node's ``meta['val']`` payload."""
    if isinstance(val, torch.Tensor):
        return [val]
    if isinstance(val, (tuple, list)):
        out: List[torch.Tensor] = []
        for item in val:
            if isinstance(item, torch.Tensor):
                out.append(item)
        return out
    return []


def _node_shape(arg: Any) -> Optional[Tuple[int, ...]]:
    """Return static shape tuple of an FX node if available."""
    if not isinstance(arg, torch.fx.Node):
        return None
    tensors = _extract_val_tensors(arg.meta.get("val"))
    if not tensors:
        return None
    return tuple(int(d) for d in tensors[0].shape)


def _numel(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _unwrap_cast_fx_node(node: Any) -> Any:
    """Walk backward through dtype-cast / clone / detach no-op FX wrappers."""
    cur = node
    while isinstance(cur, torch.fx.Node) and cur.op == "call_function":
        cname = _canonical_target_name(cur.target)
        if cname in (
            "aten.to.dtype",
            "aten.to.dtype_layout",
            "aten._to_copy.default",
            "aten.clone.default",
            "aten.detach.default",
            "aten.detach_.default",
            "aten.alias.default",
        ):
            cur = cur.args[0]
            continue
        break
    return cur


def _detect_unfused_rmsnorm_fx_nodes(gm: torch.fx.GraphModule) -> Dict[str, str]:
    """Model-agnostic FX pattern detector matching Layer 1 unfused RMSNorm / AdaRMSNorm lifting.

    Returns a mapping from FX node name -> lifted AT-Graph op type (``RMSNorm`` or ``AdaRMSNorm``).
    Works identically on both ``cpu`` and ``meta`` traced graphs.
    """
    lifted: Dict[str, str] = {}

    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if _canonical_target_name(node.target) != "aten.mul.Tensor" or len(node.args) < 2:
            continue
        for x_arg, r_arg in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
            if not isinstance(x_arg, torch.fx.Node) or not isinstance(r_arg, torch.fx.Node):
                continue
            r_node = _unwrap_cast_fx_node(r_arg)
            if not isinstance(r_node, torch.fx.Node) or r_node.op != "call_function":
                continue
            if _canonical_target_name(r_node.target) != "aten.rsqrt.default":
                continue
            add_node = _unwrap_cast_fx_node(r_node.args[0])
            if not isinstance(add_node, torch.fx.Node) or add_node.op != "call_function":
                continue
            add_name = _canonical_target_name(add_node.target)
            if add_name not in ("aten.add.Tensor", "aten.add.Scalar") or len(add_node.args) < 2:
                continue
            if isinstance(add_node.args[1], (int, float)) and float(add_node.args[1]) > 0.0:
                mean_node = _unwrap_cast_fx_node(add_node.args[0])
            elif isinstance(add_node.args[0], (int, float)) and float(add_node.args[0]) > 0.0:
                mean_node = _unwrap_cast_fx_node(add_node.args[1])
            else:
                continue
            if not isinstance(mean_node, torch.fx.Node) or mean_node.op != "call_function":
                continue
            if _canonical_target_name(mean_node.target) != "aten.mean.dim":
                continue
            keepdim = bool(mean_node.args[2]) if len(mean_node.args) > 2 else bool(mean_node.kwargs.get("keepdim", False))
            if not keepdim:
                continue
            x_base = _unwrap_cast_fx_node(x_arg)
            x_sh = _node_shape(x_base)
            if x_sh is None or len(x_sh) == 0:
                continue
            raw_dims = mean_node.args[1] if len(mean_node.args) > 1 else None
            if not isinstance(raw_dims, (list, tuple)) or len(raw_dims) != 1:
                continue
            if (int(raw_dims[0]) % len(x_sh)) != (len(x_sh) - 1):
                continue
            sq_node = _unwrap_cast_fx_node(mean_node.args[0])
            if not isinstance(sq_node, torch.fx.Node) or sq_node.op != "call_function":
                continue
            sq_name = _canonical_target_name(sq_node.target)
            is_sq = (
                sq_name == "aten.pow.Tensor_Scalar"
                and len(sq_node.args) >= 2
                and _unwrap_cast_fx_node(sq_node.args[0]) is x_base
                and isinstance(sq_node.args[1], (int, float))
                and abs(float(sq_node.args[1]) - 2.0) < 1e-7
            ) or (
                sq_name == "aten.mul.Tensor"
                and len(sq_node.args) >= 2
                and _unwrap_cast_fx_node(sq_node.args[0]) is x_base
                and _unwrap_cast_fx_node(sq_node.args[1]) is x_base
            )
            if not is_sq:
                continue

            # Determine whether this RMSNorm feeds AdaRMSNorm: normed * (1 + scale) + shift.
            label = "RMSNorm"
            if len(node.users) == 1:
                u_mul = next(iter(node.users))
                if u_mul.op == "call_function" and _canonical_target_name(u_mul.target) == "aten.mul.Tensor":
                    other_u = u_mul.args[1] if u_mul.args[0] is node else u_mul.args[0]
                    if (
                        isinstance(other_u, torch.fx.Node)
                        and other_u.op == "call_function"
                        and _canonical_target_name(other_u.target) in ("aten.add.Tensor", "aten.add.Scalar")
                        and len(other_u.args) >= 2
                        and (
                            (isinstance(other_u.args[0], (int, float)) and abs(float(other_u.args[0]) - 1.0) < 1e-6)
                            or (isinstance(other_u.args[1], (int, float)) and abs(float(other_u.args[1]) - 1.0) < 1e-6)
                        )
                        and len(u_mul.users) == 1
                    ):
                        u_add = next(iter(u_mul.users))
                        if u_add.op == "call_function" and _canonical_target_name(u_add.target) == "aten.add.Tensor":
                            label = "AdaRMSNorm"
            for comp in (sq_node, mean_node, add_node, r_node, node):
                lifted[comp.name] = label
            break

    return lifted


def _classify_fx_node(
    node: torch.fx.Node,
    lifted_node_ops: Optional[Dict[str, str]] = None,
) -> Tuple[str, Optional[str], bool, bool]:
    """Classify an FX ``call_function`` node against live ``ir.at_graph.SUPPORTED_OPS``.

    Returns ``(aten_name, at_graph_op, is_structural, exporter_supported)``.
    """
    if node.target is operator.getitem:
        return "operator.getitem", None, True, True

    aten_name = _canonical_target_name(node.target)
    if aten_name in _STRUCTURAL_FX_ATENS:
        return aten_name, None, True, True

    # Layer 1 lifted pattern override (e.g., unfused RMSNorm / AdaRMSNorm) takes precedence.
    at_op: Optional[str] = (
        lifted_node_ops[node.name]
        if (lifted_node_ops is not None and node.name in lifted_node_ops)
        else _ATEN_TO_ATGRAPH.get(aten_name)
    )

    if aten_name in ("aten.conv2d.default", "aten.convolution.default"):
        groups = int(node.args[6]) if (aten_name == "aten.conv2d.default" and len(node.args) > 6) else (
            int(node.args[8]) if (aten_name == "aten.convolution.default" and len(node.args) > 8) else 1
        )
        in_sh = _node_shape(node.args[0]) if len(node.args) > 0 else None
        out_sh = _node_shape(node)
        if groups > 1 and in_sh is not None and out_sh is not None and len(in_sh) >= 2 and len(out_sh) >= 2:
            if groups == in_sh[1] == out_sh[1]:
                at_op = "DepthwiseConv2d"

    elif aten_name in (
        "aten.scaled_dot_product_attention.default",
        "aten._scaled_dot_product_flash_attention_for_cpu.default",
    ):
        q_sh = _node_shape(node.args[0]) if len(node.args) > 0 else None
        k_sh = _node_shape(node.args[1]) if len(node.args) > 1 else None
        if q_sh is not None and k_sh is not None and len(q_sh) >= 3 and len(k_sh) >= 3:
            if q_sh[-2] != k_sh[-2]:
                at_op = "CrossAttn"

    elif aten_name in ("aten.add.Tensor", "aten.sub.Tensor") and at_op not in ("RMSNorm", "AdaRMSNorm"):
        if len(node.args) >= 2 and (isinstance(node.args[0], (int, float)) or isinstance(node.args[1], (int, float))):
            at_op = "AddConst"

    elif aten_name == "aten.mul.Tensor" and at_op not in ("RMSNorm", "AdaRMSNorm"):
        if len(node.args) >= 2 and (isinstance(node.args[0], (int, float)) or isinstance(node.args[1], (int, float))):
            at_op = "Scale"

    elif aten_name in ("aten.div.Tensor", "aten.true_divide.Tensor", "aten.divide.Tensor"):
        if len(node.args) >= 2 and isinstance(node.args[1], (int, float)):
            at_op = "Scale"

    # Dynamically query ir.at_graph.SUPPORTED_OPS so IR classification stays authoritative.
    live_supported_ops = at_graph_ir.SUPPORTED_OPS
    if at_op is not None and at_op not in live_supported_ops:
        at_op = None

    exporter_supported = aten_name in _EXPORTER_LOWERED_ATEN_OPS
    return aten_name, at_op, False, exporter_supported


def _einsum_mac_flops(equation: str, operand_shapes: Sequence[Tuple[int, ...]]) -> int:
    """Compute ``2 * MACs`` for a two-operand einsum equation."""
    if "->" not in equation or len(operand_shapes) != 2:
        return 0
    lhs, _rhs = equation.replace(" ", "").split("->", 1)
    subs = lhs.split(",")
    if len(subs) != 2:
        return 0
    dim_sizes: Dict[str, int] = {}
    for sub, sh in zip(subs, operand_shapes):
        if len(sub) != len(sh):
            return 0
        for ch, size in zip(sub, sh):
            dim_sizes[ch] = int(size)
    prod = 1
    for size in dim_sizes.values():
        prod *= size
    return 2 * prod


def _estimate_fx_node_flops(node: torch.fx.Node, aten_name: str) -> Tuple[int, int]:
    """Compute exact ``(mac_flops, elem_flops)`` for an FX ``call_function`` node."""
    out_sh = _node_shape(node)
    if out_sh is None:
        return 0, 0
    out_numel = _numel(out_sh)

    if aten_name in ("aten.conv2d.default", "aten.convolution.default"):
        w_sh = _node_shape(node.args[1]) if len(node.args) > 1 else None
        if w_sh is not None and len(out_sh) == 4 and len(w_sh) == 4:
            n, c_out, h_out, w_out = out_sh
            c_in_g, kh, kw = w_sh[1], w_sh[2], w_sh[3]
            return 2 * n * c_out * h_out * w_out * c_in_g * kh * kw, 0
        if w_sh is not None and len(out_sh) == 5 and len(w_sh) == 5:
            n, c_out, d_out, h_out, w_out = out_sh
            c_in_g, kd, kh, kw = w_sh[1], w_sh[2], w_sh[3], w_sh[4]
            return 2 * n * c_out * d_out * h_out * w_out * c_in_g * kd * kh * kw, 0
        return 0, 0

    if aten_name == "aten.linear.default":
        x_sh = _node_shape(node.args[0])
        w_sh = _node_shape(node.args[1])
        if x_sh is not None and w_sh is not None and len(w_sh) == 2:
            n_out, k = w_sh
            m = _numel(x_sh[:-1]) if len(x_sh) > 1 else 1
            return 2 * m * k * n_out, 0
        return 0, 0

    if aten_name == "aten.mm.default":
        a_sh = _node_shape(node.args[0])
        b_sh = _node_shape(node.args[1])
        if a_sh is not None and b_sh is not None and len(a_sh) == 2 and len(b_sh) == 2:
            return 2 * a_sh[0] * a_sh[1] * b_sh[1], 0
        return 0, 0

    if aten_name == "aten.addmm.default":
        a_sh = _node_shape(node.args[1])
        b_sh = _node_shape(node.args[2])
        if a_sh is not None and b_sh is not None and len(a_sh) == 2 and len(b_sh) == 2:
            return 2 * a_sh[0] * a_sh[1] * b_sh[1], 0
        return 0, 0

    if aten_name == "aten.bmm.default":
        a_sh = _node_shape(node.args[0])
        b_sh = _node_shape(node.args[1])
        if a_sh is not None and b_sh is not None and len(a_sh) == 3 and len(b_sh) == 3:
            return 2 * a_sh[0] * a_sh[1] * a_sh[2] * b_sh[2], 0
        return 0, 0

    if aten_name == "aten.matmul.default":
        a_sh = _node_shape(node.args[0])
        b_sh = _node_shape(node.args[1])
        if a_sh is not None and b_sh is not None:
            if len(a_sh) == 1 and len(b_sh) == 1:
                return 2 * a_sh[0], 0
            if len(a_sh) >= 2 and len(b_sh) >= 2:
                k = a_sh[-1]
                m = a_sh[-2]
                n = b_sh[-1]
                batch = _numel(out_sh[:-2]) if len(out_sh) > 2 else 1
                return 2 * batch * m * k * n, 0
            if len(a_sh) >= 2 and len(b_sh) == 1:
                return 2 * _numel(a_sh), 0
        return 0, 0

    if aten_name in (
        "aten.scaled_dot_product_attention.default",
        "aten._scaled_dot_product_flash_attention_for_cpu.default",
    ):
        q_sh = _node_shape(node.args[0])
        k_sh = _node_shape(node.args[1])
        v_sh = _node_shape(node.args[2])
        if q_sh is not None and k_sh is not None and v_sh is not None and len(q_sh) >= 3:
            sq, d_qk = q_sh[-2], q_sh[-1]
            skv = k_sh[-2]
            d_v = v_sh[-1]
            bh = _numel(q_sh[:-2])
            return 2 * bh * sq * skv * (d_qk + d_v), 5 * bh * sq * skv
        return 0, 0

    if aten_name == "aten.einsum.default":
        eq = str(node.args[0])
        ops = node.args[1] if len(node.args) > 1 else ()
        shapes = [_node_shape(a) for a in ops]
        if all(s is not None for s in shapes):
            return _einsum_mac_flops(eq, [s for s in shapes if s is not None]), 0
        return 0, 0

    # Non-MAC elementwise / norm / pooling / sampling work tracked separately.
    if aten_name in (
        "aten.layer_norm.default",
        "aten.native_layer_norm.default",
        "aten.rms_norm.default",
        "aten._softmax.default",
        "aten.softmax.int",
    ):
        return 0, 5 * out_numel
    if aten_name in ("aten.grid_sampler_2d.default", "aten.grid_sampler.default"):
        return 0, 8 * out_numel
    if aten_name in (
        "aten.batch_norm.default",
        "aten._native_batch_norm_legit_no_training.default",
        "aten.gelu.default",
        "aten.silu.default",
        "aten.sigmoid.default",
        "aten.tanh.default",
        "aten.exp.default",
        "aten.log.default",
        "aten.rsqrt.default",
        "aten.sqrt.default",
        "aten.reciprocal.default",
        "aten.sin.default",
        "aten.cos.default",
        "aten.erf.default",
        "aten.pow.Tensor_Scalar",
        "aten.pow.Tensor_Tensor",
    ):
        return 0, 4 * out_numel
    if aten_name in (
        "aten.relu.default",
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
        "aten.mean.dim",
        "aten.mean.default",
    ):
        return 0, out_numel
    return 0, 0


def compute_physics_sol(
    total_flops: int,
    stage_param_repeats: Sequence[Tuple[int, int]],
    target_spec: TargetSpec,
) -> PhysicsSoL:
    """Compute target-derived compute and GDDR6 bandwidth Speed-of-Light floors.

    ``stage_param_repeats`` lists ``(param_count, repeat_count)`` per stage.
    When total model weights fit inside aggregate on-chip L1 pinning capacity,
    steady-state DRAM weight streaming is zero; otherwise each stage streams its
    unpinned excess weight bytes across ``repeat_count`` executions at
    ``target_spec.memory.dram_sustained_gbps``.
    """
    lofi_tflops = (
        target_spec.grid.usable_tiles
        * target_spec.compute.fpu_macs_per_cycle_lofi
        * 2.0
        * target_spec.clock_ghz
        / 1000.0
    )
    hifi2_tflops = lofi_tflops / 2.0
    dram_gbps = float(target_spec.memory.dram_sustained_gbps)

    pin_per_tile = int(target_spec.l1_layout_defaults.get("pin_bytes", 843776))
    scratch_base = int(target_spec.l1_layout_defaults.get("scratch_base", 196608))
    trisc0_base = int(target_spec.l1_layout_defaults.get("trisc0_base", 1499136))
    chip_l1_pin_cap = int(target_spec.grid.usable_tiles * pin_per_tile)
    chip_l1_arena = int(target_spec.grid.usable_tiles * max(0, trisc0_base - scratch_base))

    hifi2_compute_ms = (float(total_flops) / (hifi2_tflops * 1e12)) * 1e3
    lofi_compute_ms = (float(total_flops) / (lofi_tflops * 1e12)) * 1e3

    total_params = sum(p for p, _ in stage_param_repeats)
    total_bfp8_bytes = total_params * BFP8_BYTES_PER_PARAM
    total_bfp4_bytes = total_params * BFP4_BYTES_PER_PARAM

    l1_pin_bfp8 = total_bfp8_bytes <= chip_l1_pin_cap
    l1_pin_bfp4 = total_bfp4_bytes <= chip_l1_pin_cap

    def _streamed_bytes(bytes_per_param: float, all_fit_l1: bool) -> float:
        if all_fit_l1:
            return 0.0
        streamed = 0.0
        for p_cnt, rep in stage_param_repeats:
            stage_b = float(p_cnt) * bytes_per_param
            if stage_b <= chip_l1_pin_cap:
                # Stage weights fit in L1 once loaded for this stage.
                streamed += stage_b
            else:
                # Pin up to L1 capacity across loop iterations; stream remainder each step.
                pinned = float(chip_l1_pin_cap)
                unpinned = stage_b - pinned
                streamed += pinned + unpinned * float(max(1, rep))
        return streamed

    streamed_bfp8 = _streamed_bytes(BFP8_BYTES_PER_PARAM, l1_pin_bfp8)
    streamed_bfp4 = _streamed_bytes(BFP4_BYTES_PER_PARAM, l1_pin_bfp4)

    dram_bfp8_ms = (streamed_bfp8 / (dram_gbps * 1e9)) * 1e3
    dram_bfp4_ms = (streamed_bfp4 / (dram_gbps * 1e9)) * 1e3
    dram_cold_bfp8_ms = (total_bfp8_bytes / (dram_gbps * 1e9)) * 1e3

    sol_hifi2_ms = max(hifi2_compute_ms, dram_bfp8_ms)
    sol_lofi_ms = max(lofi_compute_ms, dram_bfp4_ms)

    return PhysicsSoL(
        target_id=target_spec.target_id,
        hifi2_tflops_peak=round(hifi2_tflops, 3),
        lofi_tflops_peak=round(lofi_tflops, 3),
        dram_sustained_gbps=dram_gbps,
        chip_l1_pin_cap_bytes=chip_l1_pin_cap,
        chip_l1_arena_bytes=chip_l1_arena,
        hifi2_compute_ms=hifi2_compute_ms,
        lofi_compute_ms=lofi_compute_ms,
        dram_bfp8_ms=dram_bfp8_ms,
        dram_bfp4_ms=dram_bfp4_ms,
        dram_cold_bfp8_ms=dram_cold_bfp8_ms,
        sol_hifi2_ms=sol_hifi2_ms,
        sol_lofi_ms=sol_lofi_ms,
        l1_pin_feasible_bfp8=l1_pin_bfp8,
        l1_pin_feasible_bfp4=l1_pin_bfp4,
        bottleneck_hifi2="compute" if hifi2_compute_ms >= dram_bfp8_ms else "dram_bw",
        bottleneck_lofi="compute" if lofi_compute_ms >= dram_bfp4_ms else "dram_bw",
    )


def _read_peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB (immune to Linux fork inheritance)."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def count_unique_params(model: nn.Module) -> int:
    """Count unique parameters in a PyTorch module (works on both CPU and ``meta``)."""
    seen: Set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += int(p.numel())
    return total


def audit_module(
    model: nn.Module,
    example_inputs: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    stage_name: str = "model",
    *,
    target_spec: Optional[TargetSpec] = None,
    repeat_count: int = 1,
    execution_kind: str = "SINGLE",
    l1_threshold_bytes: int = DEFAULT_L1_THRESHOLD_BYTES,
) -> StageAuditReport:
    """Run a strictly model-agnostic ``torch.export`` gap audit on ANY PyTorch ``nn.Module``."""
    spec = target_spec if target_spec is not None else get_target("blackhole_p150")
    args = example_inputs if isinstance(example_inputs, tuple) else (example_inputs,)
    if not args:
        raise ValueError("audit_module requires at least one example input tensor")

    trace_device = str(args[0].device.type)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        ep = torch.export.export(model, args)
    trace_seconds = time.perf_counter() - t0

    gm = ep.graph_module
    sig = ep.graph_signature
    non_activation_placeholders: Set[str] = {
        s.arg.name for s in sig.input_specs if s.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR")
    }

    param_count = count_unique_params(model)
    aten_counts: Counter[str] = Counter()
    supported_aten: Counter[str] = Counter()
    unsupported_aten: Counter[str] = Counter()
    exporter_gap_aten: Counter[str] = Counter()
    atgraph_counts: Counter[str] = Counter()
    structural_counts: Counter[str] = Counter()
    aten_to_atgraph_sets: Dict[str, Set[str]] = {}

    total_fx_ops = 0
    supported_instances = 0
    unsupported_instances = 0
    exporter_supported_instances = 0
    exporter_gap_instances = 0
    v1_device_instances = 0

    mac_flops = 0
    elem_flops = 0

    tile_usable_l1 = int(
        spec.l1_layout_defaults.get("trisc0_base", 1499136)
        - spec.l1_layout_defaults.get("scratch_base", 196608)
    )
    total_act_tensors = 0
    peak_fp32_bytes = 0
    peak_bf16_bytes = 0
    peak_shape: List[int] = []
    peak_node = ""
    peak_op = ""
    over_512k_fp32 = 0
    over_512k_bf16 = 0
    over_tile_l1_fp32 = 0

    def _record_activation(t: torch.Tensor, node_name: str, op_label: str) -> None:
        nonlocal total_act_tensors, peak_fp32_bytes, peak_bf16_bytes
        nonlocal peak_shape, peak_node, peak_op
        nonlocal over_512k_fp32, over_512k_bf16, over_tile_l1_fp32
        sh = [int(d) for d in t.shape]
        n_el = _numel(sh)
        fp32_b = n_el * 4
        bf16_b = n_el * 2
        total_act_tensors += 1
        if fp32_b > l1_threshold_bytes:
            over_512k_fp32 += 1
        if bf16_b > l1_threshold_bytes:
            over_512k_bf16 += 1
        if fp32_b > tile_usable_l1:
            over_tile_l1_fp32 += 1
        if fp32_b > peak_fp32_bytes:
            peak_fp32_bytes = fp32_b
            peak_bf16_bytes = bf16_b
            peak_shape = sh
            peak_node = node_name
            peak_op = op_label

    lifted_node_ops = _detect_unfused_rmsnorm_fx_nodes(gm)
    live_supported_ops = at_graph_ir.SUPPORTED_OPS

    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            if fx_node.name not in non_activation_placeholders:
                for t in _extract_val_tensors(fx_node.meta.get("val")):
                    _record_activation(t, fx_node.name, "input")
            continue

        if fx_node.op != "call_function":
            continue

        aten_name, at_op, is_structural, exporter_ok = _classify_fx_node(fx_node, lifted_node_ops)
        if is_structural:
            structural_counts[aten_name] += 1
            continue

        total_fx_ops += 1
        aten_counts[aten_name] += 1
        if at_op is not None and at_op in live_supported_ops:
            aten_to_atgraph_sets.setdefault(aten_name, set()).add(at_op)
            supported_instances += 1
            supported_aten[aten_name] += 1
            atgraph_counts[at_op] += 1
            if at_op in V1_DEVICE_OPS:
                v1_device_instances += 1
        else:
            aten_to_atgraph_sets.setdefault(aten_name, set())
            unsupported_instances += 1
            unsupported_aten[aten_name] += 1

        if exporter_ok:
            exporter_supported_instances += 1
        else:
            exporter_gap_instances += 1
            exporter_gap_aten[aten_name] += 1

        n_mac, n_elem = _estimate_fx_node_flops(fx_node, aten_name)
        mac_flops += n_mac
        elem_flops += n_elem

        for t in _extract_val_tensors(fx_node.meta.get("val")):
            _record_activation(t, fx_node.name, aten_name)

    total_flops = mac_flops * int(repeat_count)
    sol = compute_physics_sol(total_flops, [(param_count, int(repeat_count))], spec)
    aten_to_atgraph: Dict[str, Optional[str]] = {
        k: ("|".join(sorted(v)) if v else None) for k, v in sorted(aten_to_atgraph_sets.items())
    }

    return StageAuditReport(
        stage_name=stage_name,
        repeat_count=int(repeat_count),
        execution_kind=execution_kind,
        trace_device=trace_device,
        trace_seconds=round(trace_seconds, 4),
        param_count=param_count,
        flops_per_call=mac_flops,
        total_flops=total_flops,
        elem_flops_per_call=elem_flops,
        total_fx_op_nodes=total_fx_ops,
        supported_op_instances=supported_instances,
        unsupported_op_instances=unsupported_instances,
        exporter_supported_instances=exporter_supported_instances,
        exporter_gap_instances=exporter_gap_instances,
        v1_device_op_instances=v1_device_instances,
        aten_op_counts=dict(sorted(aten_counts.items())),
        supported_aten_ops=dict(sorted(supported_aten.items())),
        unsupported_aten_ops=dict(sorted(unsupported_aten.items())),
        exporter_gap_aten_ops=dict(sorted(exporter_gap_aten.items())),
        aten_to_atgraph=dict(sorted(aten_to_atgraph.items())),
        atgraph_op_counts=dict(sorted(atgraph_counts.items())),
        structural_op_counts=dict(sorted(structural_counts.items())),
        total_activation_tensors=total_act_tensors,
        peak_activation_fp32_bytes=peak_fp32_bytes,
        peak_activation_bf16_bytes=peak_bf16_bytes,
        peak_activation_shape=peak_shape,
        peak_activation_node=peak_node,
        peak_activation_op=peak_op,
        l1_threshold_bytes=l1_threshold_bytes,
        tensors_over_512kib_fp32=over_512k_fp32,
        tensors_over_512kib_bf16=over_512k_bf16,
        tensors_over_tile_l1_fp32=over_tile_l1_fp32,
        physics_sol=sol,
    )


def audit_stage_spec(
    stage: RealStageSpec,
    *,
    target_spec: Optional[TargetSpec] = None,
    device: str = "auto",
    l1_threshold_bytes: int = DEFAULT_L1_THRESHOLD_BYTES,
) -> StageAuditReport:
    """Instantiate ``stage`` on ``meta`` or ``cpu`` and run ``audit_module``."""
    use_dev = stage.preferred_device if device == "auto" else device
    if use_dev == "meta":
        with torch.device("meta"):
            model = stage.builder().eval()
        inputs = stage.make_inputs("meta")
    else:
        model = stage.builder().eval()
        inputs = stage.make_inputs("cpu")
    return audit_module(
        model,
        inputs,
        stage_name=stage.stage_name,
        target_spec=target_spec,
        repeat_count=stage.repeat_count,
        execution_kind=stage.execution_kind,
        l1_threshold_bytes=l1_threshold_bytes,
    )


def audit_real_model(
    model_spec: RealModelSpec,
    *,
    target_spec: Optional[TargetSpec] = None,
    device: str = "auto",
    l1_threshold_bytes: int = DEFAULT_L1_THRESHOLD_BYTES,
) -> ModelAuditReport:
    """Audit all stages of a ``RealModelSpec`` and aggregate global gap metrics."""
    spec = target_spec if target_spec is not None else get_target("blackhole_p150")
    stage_reports: List[StageAuditReport] = []
    for st in model_spec.stages:
        stage_reports.append(
            audit_stage_spec(
                st,
                target_spec=spec,
                device=device,
                l1_threshold_bytes=l1_threshold_bytes,
            )
        )

    active_params = sum(sr.param_count for sr in stage_reports)
    total_params = active_params + int(model_spec.extra_vocab_params)
    total_flops = sum(sr.total_flops for sr in stage_reports)

    total_fx_ops = sum(sr.total_fx_op_nodes for sr in stage_reports)
    supported_inst = sum(sr.supported_op_instances for sr in stage_reports)
    unsupported_inst = sum(sr.unsupported_op_instances for sr in stage_reports)
    exporter_supported_inst = sum(sr.exporter_supported_instances for sr in stage_reports)

    sup_aten: Counter[str] = Counter()
    unsup_aten: Counter[str] = Counter()
    exp_gap_aten: Counter[str] = Counter()
    atgraph_ops: Counter[str] = Counter()
    aten_map_sets: Dict[str, Set[str]] = {}
    for sr in stage_reports:
        sup_aten.update(sr.supported_aten_ops)
        unsup_aten.update(sr.unsupported_aten_ops)
        exp_gap_aten.update(sr.exporter_gap_aten_ops)
        atgraph_ops.update(sr.atgraph_op_counts)
        for k, v in sr.aten_to_atgraph.items():
            s = aten_map_sets.setdefault(k, set())
            if v:
                s.update(v.split("|"))
    aten_map: Dict[str, Optional[str]] = {
        k: ("|".join(sorted(v)) if v else None) for k, v in sorted(aten_map_sets.items())
    }

    peak_stage = max(stage_reports, key=lambda s: s.peak_activation_fp32_bytes)
    sol = compute_physics_sol(
        total_flops,
        [(sr.param_count, sr.repeat_count) for sr in stage_reports],
        spec,
    )
    rss_mb = _read_peak_rss_mb()

    ir_cov = (100.0 * supported_inst / total_fx_ops) if total_fx_ops > 0 else 100.0
    exp_cov = (100.0 * exporter_supported_inst / total_fx_ops) if total_fx_ops > 0 else 100.0

    return ModelAuditReport(
        model_name=model_spec.name,
        display_name=model_spec.display_name,
        domain=model_spec.domain,
        input_summary=model_spec.input_summary,
        published_baseline_label=model_spec.published_baseline_label,
        published_baseline_ms=model_spec.published_baseline_ms,
        active_param_count=active_params,
        extra_vocab_params=int(model_spec.extra_vocab_params),
        total_param_count=total_params,
        total_checkpoint_params=model_spec.total_checkpoint_params,
        total_flops=total_flops,
        total_gflops=total_flops / 1e9,
        total_tflops=total_flops / 1e12,
        total_fx_op_nodes=total_fx_ops,
        supported_op_instances=supported_inst,
        unsupported_op_instances=unsupported_inst,
        ir_op_coverage_pct=round(ir_cov, 2),
        exporter_op_coverage_pct=round(exp_cov, 2),
        supported_aten_ops=dict(sorted(sup_aten.items())),
        unsupported_aten_ops=dict(sorted(unsup_aten.items())),
        exporter_gap_aten_ops=dict(sorted(exp_gap_aten.items())),
        aten_to_atgraph=dict(sorted(aten_map.items())),
        atgraph_op_counts=dict(sorted(atgraph_ops.items())),
        total_activation_tensors=sum(sr.total_activation_tensors for sr in stage_reports),
        peak_activation_fp32_bytes=peak_stage.peak_activation_fp32_bytes,
        peak_activation_bf16_bytes=peak_stage.peak_activation_bf16_bytes,
        peak_activation_shape=list(peak_stage.peak_activation_shape),
        peak_activation_stage=peak_stage.stage_name,
        peak_activation_node=peak_stage.peak_activation_node,
        l1_threshold_bytes=l1_threshold_bytes,
        tensors_over_512kib_fp32=sum(sr.tensors_over_512kib_fp32 for sr in stage_reports),
        tensors_over_512kib_bf16=sum(sr.tensors_over_512kib_bf16 for sr in stage_reports),
        tensors_over_tile_l1_fp32=sum(sr.tensors_over_tile_l1_fp32 for sr in stage_reports),
        physics_sol=sol,
        stages=stage_reports,
        peak_host_rss_mb=round(rss_mb, 1),
        notes=list(model_spec.notes),
    )


def audit_custom_module_spec(
    module_factory_spec: str,
    *,
    target_spec: Optional[TargetSpec] = None,
    l1_threshold_bytes: int = DEFAULT_L1_THRESHOLD_BYTES,
) -> ModelAuditReport:
    """Load an arbitrary ``pkg.module:factory`` returning ``(nn.Module, inputs)`` and audit it."""
    if ":" not in module_factory_spec:
        raise ValueError(f"--module expects 'pkg.module:factory', got {module_factory_spec!r}")
    mod_path, attr_name = module_factory_spec.split(":", 1)
    mod = importlib.import_module(mod_path)
    factory: Callable[[], Tuple[nn.Module, Union[torch.Tensor, Tuple[torch.Tensor, ...]]]] = getattr(mod, attr_name)
    model, example_inputs = factory()
    args = example_inputs if isinstance(example_inputs, tuple) else (example_inputs,)
    spec = target_spec if target_spec is not None else get_target("blackhole_p150")
    stage_rep = audit_module(
        model,
        args,
        stage_name=attr_name,
        target_spec=spec,
        l1_threshold_bytes=l1_threshold_bytes,
    )
    rss_mb = _read_peak_rss_mb()
    in_summary = " + ".join(str(list(t.shape)) for t in args)
    ir_cov = (
        100.0 * stage_rep.supported_op_instances / stage_rep.total_fx_op_nodes
        if stage_rep.total_fx_op_nodes > 0
        else 100.0
    )
    exp_cov = (
        100.0 * stage_rep.exporter_supported_instances / stage_rep.total_fx_op_nodes
        if stage_rep.total_fx_op_nodes > 0
        else 100.0
    )
    return ModelAuditReport(
        model_name=attr_name,
        display_name=f"{mod_path}:{attr_name}",
        domain="Custom PyTorch Module",
        input_summary=in_summary,
        published_baseline_label="-",
        published_baseline_ms=None,
        active_param_count=stage_rep.param_count,
        extra_vocab_params=0,
        total_param_count=stage_rep.param_count,
        total_checkpoint_params=None,
        total_flops=stage_rep.total_flops,
        total_gflops=stage_rep.total_flops / 1e9,
        total_tflops=stage_rep.total_flops / 1e12,
        total_fx_op_nodes=stage_rep.total_fx_op_nodes,
        supported_op_instances=stage_rep.supported_op_instances,
        unsupported_op_instances=stage_rep.unsupported_op_instances,
        ir_op_coverage_pct=round(ir_cov, 2),
        exporter_op_coverage_pct=round(exp_cov, 2),
        supported_aten_ops=dict(stage_rep.supported_aten_ops),
        unsupported_aten_ops=dict(stage_rep.unsupported_aten_ops),
        exporter_gap_aten_ops=dict(stage_rep.exporter_gap_aten_ops),
        aten_to_atgraph=dict(stage_rep.aten_to_atgraph),
        atgraph_op_counts=dict(stage_rep.atgraph_op_counts),
        total_activation_tensors=stage_rep.total_activation_tensors,
        peak_activation_fp32_bytes=stage_rep.peak_activation_fp32_bytes,
        peak_activation_bf16_bytes=stage_rep.peak_activation_bf16_bytes,
        peak_activation_shape=list(stage_rep.peak_activation_shape),
        peak_activation_stage=stage_rep.stage_name,
        peak_activation_node=stage_rep.peak_activation_node,
        l1_threshold_bytes=l1_threshold_bytes,
        tensors_over_512kib_fp32=stage_rep.tensors_over_512kib_fp32,
        tensors_over_512kib_bf16=stage_rep.tensors_over_512kib_bf16,
        tensors_over_tile_l1_fp32=stage_rep.tensors_over_tile_l1_fp32,
        physics_sol=stage_rep.physics_sol,
        stages=[stage_rep],
        peak_host_rss_mb=round(rss_mb, 1),
    )


# =============================================================================
# Formatting (Markdown Table + JSON Report)
# =============================================================================


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.3f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _fmt_flops(flops: int) -> str:
    if flops >= 1_000_000_000_000:
        return f"{flops / 1e12:.3f} TF"
    if flops >= 1_000_000_000:
        return f"{flops / 1e9:.2f} GF"
    return f"{flops / 1e6:.2f} MF"


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def format_markdown_report(
    reports: Sequence[ModelAuditReport],
    target_spec: TargetSpec,
) -> str:
    """Render a clean Markdown summary table and per-model ATen gap breakdown."""
    lofi_tflops = (
        target_spec.grid.usable_tiles
        * target_spec.compute.fpu_macs_per_cycle_lofi
        * 2.0
        * target_spec.clock_ghz
        / 1000.0
    )
    hifi2_tflops = lofi_tflops / 2.0
    lines: List[str] = [
        f"# tt-auturbo Model-Agnostic Gap Audit ({target_spec.display_name})",
        "",
        (
            f"- **Target SoL**: `{target_spec.grid.usable_tiles}` tiles @ `{target_spec.clock_ghz:.2f} GHz` | "
            f"`HiFi2={hifi2_tflops:.2f} TFLOPS` | `LoFi={lofi_tflops:.2f} TFLOPS` | "
            f"`DRAM={target_spec.memory.dram_sustained_gbps:.0f} GB/s` sustained | "
            f"`L1 threshold = {DEFAULT_L1_THRESHOLD_BYTES // 1024} KiB`"
        ),
        "",
        (
            "| Model | Params (Active / Total) | Exact FLOPs | Peak Act (FP32 / BF16) | "
            "Tensors >512KiB (FP32 / BF16) | IR Op Cov | Exporter Cov | "
            "SoL HiFi2/BFP8 (ms) | SoL LoFi/BFP4 (ms) | DRAM Floor BFP8/BFP4 (ms) | Published Baseline |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in reports:
        sol = r.physics_sol
        p_str = (
            f"{_fmt_params(r.active_param_count)} / {_fmt_params(r.total_param_count)}"
            if r.extra_vocab_params > 0
            else _fmt_params(r.active_param_count)
        )
        lines.append(
            f"| `{r.model_name}` | {p_str} | {_fmt_flops(r.total_flops)} | "
            f"{_fmt_bytes(r.peak_activation_fp32_bytes)} / {_fmt_bytes(r.peak_activation_bf16_bytes)} | "
            f"{r.tensors_over_512kib_fp32} / {r.tensors_over_512kib_bf16} (of {r.total_activation_tensors}) | "
            f"{r.ir_op_coverage_pct:.1f}% ({r.supported_op_instances}/{r.total_fx_op_nodes}) | "
            f"{r.exporter_op_coverage_pct:.1f}% | "
            f"{sol.sol_hifi2_ms:.3f} ({sol.bottleneck_hifi2}) | "
            f"{sol.sol_lofi_ms:.3f} ({sol.bottleneck_lofi}) | "
            f"{sol.dram_bfp8_ms:.3f} / {sol.dram_bfp4_ms:.3f} | "
            f"{r.published_baseline_label} |"
        )

    lines.append("")
    lines.append("## Per-Model ATen Op Coverage & Gap Breakdown")
    lines.append("")

    for r in reports:
        lines.append(f"### `{r.model_name}` — {r.display_name}")
        lines.append(
            f"- **Inputs**: `{r.input_summary}` | **Peak Activation**: `{r.peak_activation_shape}` "
            f"(`{_fmt_bytes(r.peak_activation_fp32_bytes)}` FP32 / `{_fmt_bytes(r.peak_activation_bf16_bytes)}` BF16) "
            f"at `{r.peak_activation_stage}:{r.peak_activation_node}` | **Peak Host RSS**: `{r.peak_host_rss_mb:.1f} MiB`"
        )
        lines.append(
            f"- **Compute SoL**: `HiFi2={r.physics_sol.hifi2_compute_ms:.3f} ms`, "
            f"`LoFi={r.physics_sol.lofi_compute_ms:.3f} ms` | "
            f"**DRAM SoL (440 GB/s)**: `BFP8={r.physics_sol.dram_bfp8_ms:.3f} ms` "
            f"(cold `{r.physics_sol.dram_cold_bfp8_ms:.3f} ms`), "
            f"`BFP4={r.physics_sol.dram_bfp4_ms:.3f} ms` | "
            f"**L1-Pin Feasible (BFP8)**: `{r.physics_sol.l1_pin_feasible_bfp8}`"
        )
        if r.unsupported_aten_ops:
            unsup_str = ", ".join(f"`{k}` ({v})" for k, v in sorted(r.unsupported_aten_ops.items()))
            lines.append(f"- **Unsupported ATen Ops (vs `SUPPORTED_OPS`)**: {unsup_str}")
        else:
            lines.append("- **Unsupported ATen Ops (vs `SUPPORTED_OPS`)**: none (`100%` IR coverage)")

        if r.exporter_gap_aten_ops:
            exp_str = ", ".join(f"`{k}` ({v})" for k, v in sorted(r.exporter_gap_aten_ops.items()))
            lines.append(f"- **Stage-1 Exporter Gaps (`export_torch.py`)**: {exp_str}")
        else:
            lines.append("- **Stage-1 Exporter Gaps (`export_torch.py`)**: none")

        sup_str = ", ".join(
            f"`{k}`->{r.aten_to_atgraph.get(k)} ({v})"
            for k, v in sorted(r.supported_aten_ops.items())
        )
        lines.append(f"- **Supported ATen Ops**: {sup_str}")
        lines.append("")

    return "\n".join(lines)


def reports_to_json(
    reports: Sequence[ModelAuditReport],
    target_spec: TargetSpec,
) -> Dict[str, Any]:
    """Serialize audit reports and hardware parameters to a structured JSON dict."""
    return {
        "schema_version": "1.0",
        "target_id": target_spec.target_id,
        "target_display_name": target_spec.display_name,
        "supported_ir_ops": sorted(at_graph_ir.SUPPORTED_OPS),
        "models": [asdict(r) for r in reports],
    }


# =============================================================================
# CLI Entry Point
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the model-agnostic gap audit tool."""
    parser = argparse.ArgumentParser(
        description="Model-Agnostic Gap Audit CLI for PyTorch nn.Modules and the real 5-model suite."
    )
    parser.add_argument(
        "--suite",
        choices=("real5",),
        default=None,
        help="Audit all 5 full-resolution production models.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Specific real production models or stage aliases to audit "
            f"(available full: {', '.join(REAL5_ORDER)}; stages: {', '.join(sorted(REAL_STAGE_MODELS.keys()))})."
        ),
    )
    parser.add_argument(
        "--module",
        action="append",
        default=None,
        help="Arbitrary PyTorch factory 'pkg.module:factory' returning (nn.Module, example_inputs).",
    )
    parser.add_argument(
        "--target",
        default="blackhole_p150",
        help="Target hardware identifier under targets/<id>/spec.json (default: blackhole_p150).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "meta", "cpu"),
        default="auto",
        help="Tracing device: 'meta' uses zero weight RAM; 'auto' picks meta for large models (default: auto).",
    )
    parser.add_argument(
        "--l1-threshold-kib",
        type=int,
        default=512,
        help="Per-tile L1 activation warning threshold in KiB (default: 512).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Stdout report format (default: markdown).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the model-agnostic gap audit CLI and print Markdown and/or JSON reports."""
    args = parse_args(argv)
    target_spec = get_target(args.target)
    l1_threshold_bytes = int(args.l1_threshold_kib) * 1024

    selected_specs: List[RealModelSpec] = []
    if args.suite == "real5":
        selected_specs.extend(REAL_MODELS[name] for name in REAL5_ORDER)
    if args.models:
        for name in args.models:
            selected_specs.append(resolve_real_model_spec(name))

    reports: List[ModelAuditReport] = []
    for mspec in selected_specs:
        reports.append(
            audit_real_model(
                mspec,
                target_spec=target_spec,
                device=args.device,
                l1_threshold_bytes=l1_threshold_bytes,
            )
        )

    if args.module:
        for mod_spec in args.module:
            reports.append(
                audit_custom_module_spec(
                    mod_spec,
                    target_spec=target_spec,
                    l1_threshold_bytes=l1_threshold_bytes,
                )
            )

    if not reports:
        # Default to auditing all 5 real production models when invoked with no selector.
        for name in REAL5_ORDER:
            reports.append(
                audit_real_model(
                    REAL_MODELS[name],
                    target_spec=target_spec,
                    device=args.device,
                    l1_threshold_bytes=l1_threshold_bytes,
                )
            )

    payload = reports_to_json(reports, target_spec)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.format in ("markdown", "both"):
        print(format_markdown_report(reports, target_spec))
    if args.format in ("json", "both"):
        print(json.dumps(payload, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
