# SPDX-License-Identifier: Apache-2.0
"""Stage 1: PyTorch (torch.export) -> static batch=1 AT-Graph exporter.

Supports general multi-branch SSA DAGs across the complete M3 primitive basis:
  - Linear, LayerNorm, RMSNorm, GELU, SiLU, ReLU, LeakyReLU, HardSwish, Sigmoid,
    Abs, Neg, Clamp, Scale, AddConst, Add, Sub, Mul, Concat
  - Conv2d (standard & grouped), DepthwiseConv2d, BatchNorm2d
  - Pool2d (max, avg, adaptive avg), Resize (nearest, bilinear), GridSample
  - Embedding, Gather (index_select, gather), Slice (slice, narrow, split, chunk)
  - Multi-Head / GQA / MQA ScaledDotProductAttn and CrossAttn (seq_q != seq_kv)
  - Split-half Rotary Position Embeddings (`tt_auturbo::rope`)
  - Fused GeGLU / SwiGLU detection (`Mul(GELU(g), u)` / `Mul(SiLU(g), u)`)
  - FP32 pre-quantization algebraic folding + numerical verification vs eager PyTorch
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np
import torch

from frontend.fold_fp32 import eval_at_graph_fp32, fold_batchnorm_and_lower_conv2d, fold_norm_into_linear
from ir.at_graph import ATGraph, OpNode, TensorDesc

_GRID_SAMPLE_MODES = {0: "bilinear", 1: "nearest", 2: "bicubic"}
_GRID_SAMPLE_PADS = {0: "zeros", 1: "border", 2: "reflection"}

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
                new_nodes.append(
                    OpNode(
                        op_id=n.op_id.replace("_mul", f"_{ftype.lower()}"),
                        op_type=ftype,
                        inputs=[gate_in, up_in],
                        outputs=list(n.outputs),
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
    c = x.shape[-1]
    x_img = x.reshape(h_in, w_in, c).astype(np.float64)
    g = grid.reshape(h_out, w_out, 2).astype(np.float64)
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

    def _fetch(py: np.ndarray, px: np.ndarray) -> np.ndarray:
        if pad_mode == "border":
            py_c = np.clip(py, 0, h_in - 1)
            px_c = np.clip(px, 0, w_in - 1)
            return x_img[py_c, px_c, :]
        in_bounds = (py >= 0) & (py < h_in) & (px >= 0) & (px < w_in)
        py_s = np.clip(py, 0, h_in - 1)
        px_s = np.clip(px, 0, w_in - 1)
        vals = x_img[py_s, px_s, :]
        return np.where(in_bounds[..., None], vals, 0.0)

    if mode == "nearest":
        ix_n = np.rint(ix).astype(np.int64)
        iy_n = np.rint(iy).astype(np.int64)
        out = _fetch(iy_n, ix_n)
        return np.ascontiguousarray(out, dtype=np.float32).reshape(1, h_out * w_out, c)

    if mode == "bilinear":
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
        return np.ascontiguousarray(out, dtype=np.float32).reshape(1, h_out * w_out, c)

    raise NotImplementedError(f"GridSample mode {mode!r} not implemented in FP32 reference")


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
    """Reference FP32 evaluator covering all v0.1 and M3 (v0.4) primitive ops."""
    if all(n.op_type in _V1_EVAL_OPS and n.op_type != "Im2Col" for n in graph.nodes):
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
            if mode == "gather":
                env[node.outputs[0]] = np.ascontiguousarray(np.take_along_axis(x, idx, axis=dim), dtype=np.float32)
            else:
                env[node.outputs[0]] = np.ascontiguousarray(np.take(x, idx, axis=dim), dtype=np.float32)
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
            x = env[node.inputs[0]]
            eps = float(node.attrs.get("eps", 1e-5))
            hd = int(node.attrs.get("head_dim", x.shape[-1]))
            orig = x.shape
            xr = x.reshape(*orig[:-1], -1, hd)
            rms = np.sqrt((xr * xr).mean(axis=-1, keepdims=True) + eps)
            y = xr / rms
            if "weight" in node.params:
                y = y * params[node.params["weight"]]
            env[node.outputs[0]] = y.reshape(orig).astype(np.float32)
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
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Export a PyTorch module with batch=1 static shapes into (ATGraph, FP32 params)."""
    example_args: Tuple[torch.Tensor, ...] = (
        example_input if isinstance(example_input, tuple) else (example_input,)
    )
    if not example_args:
        raise ValueError("export_pytorch_model requires at least one example input tensor")
    if example_args[0].ndim >= 1 and example_args[0].shape[0] != 1:
        raise ValueError(f"tt-auturbo requires batch=1 input, got shape {tuple(example_args[0].shape)}")

    model.eval()
    with torch.no_grad():
        raw_ref = model(*example_args)
    if isinstance(raw_ref, (tuple, list)):
        ref_outs_raw = [t.detach().cpu().numpy().astype(np.float32) for t in raw_ref]
    else:
        ref_outs_raw = [raw_ref.detach().cpu().numpy().astype(np.float32)]

    ep = torch.export.export(model, example_args)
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
    op_counter = 0

    def reg_tensor(name: str, shape: List[int], dtype: str = "FP32", force_raw_4d: bool = False) -> None:
        if len(shape) == 4 and not force_raw_4d:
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
            reg_tensor(out_name, out_shape, dtype=dtype, force_raw_4d=(out_name in non_nchw_4d_nodes))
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
                params[fqn] = _torch_to_numpy_preserve_int(raw_t)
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
                src_t = resolve(src_node)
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

            if any(k in tname for k in ("clone", "detach")):
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                if src_name in head_view_origin:
                    head_view_origin[fx_node.name] = head_view_origin[src_name]
                else:
                    alias_map[fx_node.name] = resolve(src_node)
                continue

            if "flatten" in tname:
                src_node = fx_node.args[0]
                src_t = resolve(src_node)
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
                src_t = resolve(src_node)
                out_shape = _tensor_shape(fx_node)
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
                    if len(out_shape) == 3 and out_shape[-1] == hh * dh:
                        alias_map[fx_node.name] = flat_src
                    else:
                        head_view_origin[fx_node.name] = (flat_src, hh, dh)
                else:
                    flat_src = resolve(src_node)
                    if (
                        flat_src in nchw_spatial
                        and len(in_shape) == 4
                        and len(out_shape) == 3
                        and out_shape == [1, nchw_spatial[flat_src][2], nchw_spatial[flat_src][0] * nchw_spatial[flat_src][1]]
                        and _is_chw_flat_consumed_as_hwc(fx_node)
                    ):
                        nchw_flat_chw[fx_node.name] = flat_src
                    elif len(out_shape) == 4 and fx_node.name not in non_nchw_4d_nodes:
                        head_view_origin[fx_node.name] = (flat_src, out_shape[2], out_shape[3])
                    else:
                        alias_map[fx_node.name] = flat_src
                continue

            if "transpose" in tname or "permute" in tname:
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                in_shape = _tensor_shape(src_node) if isinstance(src_node, torch.fx.Node) else []
                ndim = len(in_shape)
                is_last2 = False
                if "transpose" in tname and len(fx_node.args) >= 3 and ndim >= 2:
                    d0 = int(fx_node.args[1]) % ndim
                    d1 = int(fx_node.args[2]) % ndim
                    is_last2 = ({d0, d1} == {ndim - 2, ndim - 1})
                if is_last2:
                    transposed_last2[fx_node.name] = src_name
                if src_name in nchw_flat_chw and _is_chw_to_hwc_transpose(fx_node):
                    alias_map[fx_node.name] = nchw_flat_chw[src_name]
                elif src_name in head_view_origin:
                    head_view_origin[fx_node.name] = head_view_origin[src_name]
                else:
                    alias_map[fx_node.name] = resolve(src_node)
                continue

            if tname == "slice.Tensor":
                src_node = fx_node.args[0]
                src_t = resolve(src_node)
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
                src_t = resolve(src_node)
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

            op_counter += 1
            out_name = fx_node.name
            out_shape = _tensor_shape(fx_node)

            if tname in ("linear.default", "linear"):
                x_name = resolve(fx_node.args[0])
                w_fqn = param_map[fx_node.args[1].name]
                p = {"weight": w_fqn}
                if len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    p["bias"] = param_map[fx_node.args[2].name]
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_linear",
                    op_type="Linear",
                    inputs=[x_name],
                    outputs=[out_name],
                    params=p,
                ))

            elif "layer_norm" in tname:
                x_name = resolve(fx_node.args[0])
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
                x_name = resolve(fx_node.args[0])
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
                if q_node.name in head_view_origin:
                    q_flat, hq, dh = head_view_origin[q_node.name]
                else:
                    q_flat, hq, dh = resolve(q_node), int(q_sh[1]), int(q_sh[3])
                if k_node.name in head_view_origin:
                    k_flat, hkv, dh_k = head_view_origin[k_node.name]
                else:
                    k_flat, hkv, dh_k = resolve(k_node), int(k_sh[1]), int(k_sh[3])
                if v_node.name in head_view_origin:
                    v_flat, hkv_v, dh_v = head_view_origin[v_node.name]
                else:
                    v_sh = _tensor_shape(v_node)
                    v_flat, hkv_v, dh_v = resolve(v_node), int(v_sh[1]), int(v_sh[3])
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
                else:
                    a_flat = resolve(a_node)
                    b_flat = resolve(b_node)
                    a_sh = _tensor_shape(a_node)
                    ha = 1
                    hb = 1
                    m_dim = a_sh[-2]
                    k_dim = a_sh[-1]
                    n_dim = out_shape[-1]
                    tensors[out_name] = TensorDesc(name=out_name, shape=[1, m_dim, n_dim], dtype="FP32")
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

            elif "conv2d" in tname:
                x_name = resolve(fx_node.args[0])
                w_fqn = param_map[fx_node.args[1].name]
                p = {"weight": w_fqn}
                if len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    p["bias"] = param_map[fx_node.args[2].name]
                stride = _pair(fx_node.args[3] if len(fx_node.args) > 3 else None, [1, 1])
                padding = _pair(fx_node.args[4] if len(fx_node.args) > 4 else None, [0, 0])
                dilation = _pair(fx_node.args[5] if len(fx_node.args) > 5 else None, [1, 1])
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
                x_name = resolve(fx_node.args[0])
                grid_arg = fx_node.args[1]
                if isinstance(grid_arg, torch.fx.Node) and grid_arg.name in head_view_origin:
                    grid_name = head_view_origin[grid_arg.name][0]
                else:
                    grid_name = resolve(grid_arg)
                raw_mode = fx_node.args[2] if len(fx_node.args) > 2 else 0
                raw_pad = fx_node.args[3] if len(fx_node.args) > 3 else 0
                align_corners = bool(fx_node.args[4]) if len(fx_node.args) > 4 else False
                mode_str = _GRID_SAMPLE_MODES.get(int(raw_mode), "bilinear") if isinstance(raw_mode, int) else str(raw_mode)
                pad_str = _GRID_SAMPLE_PADS.get(int(raw_pad), "zeros") if isinstance(raw_pad, int) else str(raw_pad)
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_grid_sample",
                    op_type="GridSample",
                    inputs=[x_name, grid_name],
                    outputs=[out_name],
                    attrs={
                        "mode": mode_str,
                        "padding_mode": pad_str,
                        "align_corners": align_corners,
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    },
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
                x_name = resolve(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[1]) % len(in_shape)
                mapped_dim = 2 if (x_name in nchw_spatial and len(in_shape) == 4 and raw_dim == 1) else raw_dim
                idx_node = fx_node.args[2]
                g_inputs = [x_name]
                g_params: Dict[str, str] = {}
                if isinstance(idx_node, torch.fx.Node) and idx_node.name in param_map:
                    g_params["indices"] = param_map[idx_node.name]
                else:
                    g_inputs.append(resolve(idx_node))
                reg_tensor(out_name, out_shape, dtype=_tensor_dtype_str(fx_node))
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

            elif "batch_norm" in tname:
                x_name = resolve(fx_node.args[0])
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
                else:
                    in_list = [resolve(a) for a in raw_cat_args]
                    axis = -1 if (len(out_shape) == 4 and dim == 1) else dim
                    eff_out_shape = out_shape

                if len(in_list) == 1:
                    if is_chw_flat_cat:
                        nchw_flat_chw[out_name] = in_list[0]
                    else:
                        alias_map[out_name] = in_list[0]
                elif len(in_list) == 2:
                    reg_tensor(out_name, eff_out_shape)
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
                    reg_tensor(out_name, eff_out_shape)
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

            elif tname in ("softmax.int", "_softmax.default", "softmax"):
                src_node = fx_node.args[0]
                src_t = resolve(src_node)
                in_shape = _tensor_shape(src_node)
                raw_dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else -1
                if src_t in nchw_spatial and len(in_shape) == 4:
                    norm_d = raw_dim % 4
                    axis = -1 if norm_d == 1 else norm_d
                else:
                    norm_d = raw_dim % len(in_shape)
                    axis = -1 if norm_d == len(in_shape) - 1 else norm_d
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_softmax",
                    op_type="Softmax",
                    inputs=[src_t],
                    outputs=[out_name],
                    attrs={"axis": axis},
                ))

            elif tname in ("sum.dim_IntList", "sum.default", "sum"):
                src_node = fx_node.args[0]
                src_t = resolve(src_node)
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
                reg_tensor(out_name, out_shape, force_raw_4d=(len(out_shape) == 4 and not (src_t in nchw_spatial and axes == [-1])))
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

            elif "gelu" in tname:
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_gelu",
                    op_type="GELU",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                    attrs={"approximate": fx_node.kwargs.get("approximate", "tanh")},
                ))

            elif "hardswish" in tname:
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_hardswish",
                    op_type="HardSwish",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif "silu" in tname:
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_silu",
                    op_type="SiLU",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif "leaky_relu" in tname:
                slope = float(fx_node.args[1]) if len(fx_node.args) > 1 and fx_node.args[1] is not None else 0.01
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_leaky_relu",
                    op_type="LeakyReLU",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                    attrs={"negative_slope": slope},
                ))

            elif "relu" in tname:
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_relu",
                    op_type="ReLU",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif "sigmoid" in tname:
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_sigmoid",
                    op_type="Sigmoid",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif tname in ("abs.default", "abs_.default", "abs"):
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_abs",
                    op_type="Abs",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif tname in ("neg.default", "neg_.default", "neg"):
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_neg",
                    op_type="Neg",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif "clamp" in tname:
                lo = fx_node.args[1] if len(fx_node.args) > 1 and fx_node.args[1] is not None else fx_node.kwargs.get("min", -1e30)
                hi = fx_node.args[2] if len(fx_node.args) > 2 and fx_node.args[2] is not None else fx_node.kwargs.get("max", 1e30)
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_clamp",
                    op_type="Clamp",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                    attrs={"min": float(lo), "max": float(hi)},
                ))

            elif tname in ("add.Tensor", "add.Scalar", "add_.Tensor", "add_.Scalar", "add"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                reg_tensor(out_name, out_shape)
                if isinstance(a1, (int, float)):
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[resolve(a0)],
                        outputs=[out_name],
                        attrs={"beta": float(a1)},
                    ))
                elif isinstance(a0, (int, float)):
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[resolve(a1)],
                        outputs=[out_name],
                        attrs={"beta": float(a0)},
                    ))
                else:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_add",
                        op_type="Add",
                        inputs=[resolve(a0), resolve(a1)],
                        outputs=[out_name],
                    ))

            elif tname in ("sub.Tensor", "sub.Scalar", "sub_.Tensor", "sub_.Scalar", "sub"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                reg_tensor(out_name, out_shape)
                if isinstance(a1, (int, float)):
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_addc",
                        op_type="AddConst",
                        inputs=[resolve(a0)],
                        outputs=[out_name],
                        attrs={"beta": -float(a1)},
                    ))
                else:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_sub",
                        op_type="Sub",
                        inputs=[resolve(a0), resolve(a1)],
                        outputs=[out_name],
                    ))

            elif tname in ("mul.Tensor", "mul.Scalar", "mul_.Tensor", "mul_.Scalar", "mul"):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                reg_tensor(out_name, out_shape)
                if isinstance(a1, (int, float)):
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_scale",
                        op_type="Scale",
                        inputs=[resolve(a0)],
                        outputs=[out_name],
                        attrs={"alpha": float(a1)},
                    ))
                elif isinstance(a0, (int, float)):
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_scale",
                        op_type="Scale",
                        inputs=[resolve(a1)],
                        outputs=[out_name],
                        attrs={"alpha": float(a0)},
                    ))
                else:
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_mul",
                        op_type="Mul",
                        inputs=[resolve(a0), resolve(a1)],
                        outputs=[out_name],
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
                graph_outputs.append(resolve(o))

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

    if apply_folding:
        graph, params = _apply_folding_preserving_grouped_conv(graph, params)

    spatial_hw_meta = {
        tname: [int(h_s), int(w_s)]
        for tname, (h_s, w_s, _c_s) in nchw_spatial.items()
        if tname in graph.tensors
    }
    if spatial_hw_meta:
        graph.metadata["tensor_spatial_hw"] = spatial_hw_meta

    input_np_map: Dict[str, np.ndarray] = {}
    for idx, (inp_name, ex_t) in enumerate(zip(graph.inputs, example_args)):
        inp_np = _torch_to_numpy_preserve_int(ex_t)
        if inp_np.ndim == 4 and inp_name in nchw_spatial:
            _, c_i, h_i, w_i = inp_np.shape
            inp_np = np.ascontiguousarray(inp_np.transpose(0, 2, 3, 1).reshape(1, h_i * w_i, c_i))
            if idx == 0:
                graph.metadata["input_layout"] = "NHWC_FROM_NCHW"
                graph.metadata["input_nchw_shape"] = list(ex_t.shape)
        input_np_map[inp_name] = inp_np

    ref_cmps: List[np.ndarray] = []
    for idx, (out_name, ref_o) in enumerate(zip(graph.outputs, ref_outs_raw)):
        ref_cmp = ref_o
        if ref_cmp.ndim == 4 and out_name in nchw_spatial:
            _, c_o, h_o, w_o = ref_cmp.shape
            ref_cmp = np.ascontiguousarray(ref_cmp.transpose(0, 2, 3, 1).reshape(1, h_o * w_o, c_o))
            if idx == 0:
                graph.metadata["output_layout"] = "NHWC_FROM_NCHW"
                graph.metadata["output_nchw_shape"] = list(ref_o.shape)
        ref_cmps.append(ref_cmp)

    if verify_fp32:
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
