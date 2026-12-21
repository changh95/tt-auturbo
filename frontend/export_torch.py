# SPDX-License-Identifier: Apache-2.0
"""Stage 1: PyTorch (torch.export) -> static batch=1 AT-Graph exporter.

Supports general multi-branch SSA DAGs including:
  - Linear, LayerNorm, RMSNorm, GELU, SiLU, ReLU, Add, Mul
  - Multi-Head / GQA / MQA Scaled Dot-Product Attention (`F.scaled_dot_product_attention`)
  - Split-half Rotary Position Embeddings (`at_rope` custom op or helper)
  - Fused GeGLU / SwiGLU detection (`Mul(GELU(g), u)` / `Mul(SiLU(g), u)`)
  - FP32 pre-quantization algebraic folding + numerical verification vs eager PyTorch
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import math
import numpy as np
import torch

from ir.at_graph import ATGraph, OpNode, TensorDesc
from frontend.fold_fp32 import eval_at_graph_fp32, fold_batchnorm_and_lower_conv2d, fold_norm_into_linear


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


def _canonicalize_gated_activations(graph: ATGraph) -> ATGraph:
    """Fuse Mul(GELU(g), u) -> GeGLU(g, u) and Mul(SiLU(g), u) -> SwiGLU(g, u)."""
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in graph.nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    skip_ids = set()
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
                # Remove already-appended act_node if it came before Mul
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


def export_pytorch_model(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    model_name: str,
    apply_folding: bool = True,
    verify_tol: float = 1e-4,
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Export a PyTorch module with batch=1 static shapes into (ATGraph, FP32 params)."""
    if example_input.shape[0] != 1:
        raise ValueError(f"tt-auturbo requires batch=1 input, got shape {tuple(example_input.shape)}")

    model.eval()
    with torch.no_grad():
        ref_out = model(example_input).detach().cpu().numpy().astype(np.float32)

    ep = torch.export.export(model, (example_input,))
    gm = ep.graph_module
    state_dict = ep.state_dict
    sig = ep.graph_signature

    param_map: Dict[str, str] = {}
    for spec in sig.input_specs:
        if spec.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            param_map[spec.arg.name] = spec.target

    tensors: Dict[str, TensorDesc] = {}
    params: Dict[str, np.ndarray] = {}
    nodes: List[OpNode] = []
    graph_inputs: List[str] = []
    graph_outputs: List[str] = []
    alias_map: Dict[str, str] = {}
    # Track 4D [1, H, S, dh] view/transpose origins so SDPA reads flat [1, S, H*dh] directly.
    head_view_origin: Dict[str, Tuple[str, int, int]] = {}  # fx_name -> (flat_tensor_name, H, dh)
    # Track nodes whose last two dimensions were transposed (e.g. K.transpose(-2, -1) for BMM).
    transposed_last2: Dict[str, str] = {}
    # Track spatial (H, W) of NCHW tensors represented in NHWC flat [1, H*W, C] inside AT-Graph.
    nchw_spatial: Dict[str, Tuple[int, int, int]] = {}  # tensor_name -> (H, W, C)
    op_counter = 0

    def reg_tensor(name: str, shape: List[int]) -> None:
        if len(shape) == 4:
            # Convert PyTorch 4D NCHW [1, C, H, W] to NHWC flat [1, H*W, C] for contiguous channels on Tensix.
            c, h, w = shape[1], shape[2], shape[3]
            nchw_spatial[name] = (h, w, c)
            tensors[name] = TensorDesc(name=name, shape=[1, h * w, c], dtype="FP32")
        else:
            tensors[name] = TensorDesc(name=name, shape=shape, dtype="FP32")

    def resolve(arg: Any) -> str:
        name = arg.name if isinstance(arg, torch.fx.Node) else str(arg)
        while name in alias_map:
            name = alias_map[name]
        return name

    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            if fx_node.name in param_map:
                fqn = param_map[fx_node.name]
                if fqn in state_dict:
                    arr = state_dict[fqn].detach().cpu().numpy().astype(np.float32)
                else:
                    arr = ep.constants[fqn].detach().cpu().numpy().astype(np.float32)
                params[fqn] = arr
            else:
                shape = _tensor_shape(fx_node)
                reg_tensor(fx_node.name, shape)
                graph_inputs.append(fx_node.name)

        elif fx_node.op == "call_function":
            target = fx_node.target
            tname = getattr(target, "__name__", str(target))

            if tname == "getitem":
                src = fx_node.args[0]
                if fx_node.args[1] == 0:
                    alias_map[fx_node.name] = resolve(src)
                continue

            # Transparently track [1, S, H*dh] <-> [1, S, H, dh] <-> [1, H, S, dh] attention layout views.
            if any(k in tname for k in ("view", "reshape", "contiguous")):
                src_node = fx_node.args[0]
                src_name = src_node.name if isinstance(src_node, torch.fx.Node) else str(src_node)
                out_shape = _tensor_shape(fx_node)
                if src_name in head_view_origin:
                    flat_src, hh, dh = head_view_origin[src_name]
                    if len(out_shape) == 3 and out_shape[-1] == hh * dh:
                        alias_map[fx_node.name] = flat_src
                    else:
                        head_view_origin[fx_node.name] = (flat_src, hh, dh)
                else:
                    flat_src = resolve(src_node)
                    if len(out_shape) == 4:
                        # [1, S, H, dh]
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
                if src_name in head_view_origin:
                    head_view_origin[fx_node.name] = head_view_origin[src_name]
                else:
                    alias_map[fx_node.name] = resolve(src_node)
                continue

            op_counter += 1
            out_name = fx_node.name
            out_shape = _tensor_shape(fx_node)

            if "linear" in tname:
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
                q_flat, hq, dh = head_view_origin[q_node.name]
                k_flat, hkv, dh_k = head_view_origin[k_node.name]
                v_flat, hkv_v, dh_v = head_view_origin[v_node.name]
                assert dh == dh_k == dh_v and hkv == hkv_v
                is_causal = bool(fx_node.kwargs.get("is_causal", False))
                if len(fx_node.args) > 5 and fx_node.args[5] is not None:
                    is_causal = bool(fx_node.args[5])
                scale = fx_node.kwargs.get("scale", None)
                if scale is None:
                    scale = 1.0 / math.sqrt(float(dh))
                seq_len = out_shape[2]
                flat_out_shape = [1, seq_len, hq * dh]
                tensors[out_name] = TensorDesc(name=out_name, shape=flat_out_shape, dtype="FP32")
                head_view_origin[out_name] = (out_name, hq, dh)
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
                    b_flat, hb, b_last = head_view_origin[b_node.name]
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
                stride = list(fx_node.args[3]) if len(fx_node.args) > 3 else [1, 1]
                padding = list(fx_node.args[4]) if len(fx_node.args) > 4 else [0, 0]
                h_in, w_in, _c_in = nchw_spatial[x_name]
                h_out, w_out = out_shape[2], out_shape[3]
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_conv2d",
                    op_type="Conv2d",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={
                        "stride": stride,
                        "padding": padding,
                        "h_in": h_in,
                        "w_in": w_in,
                        "h_out": h_out,
                        "w_out": w_out,
                    },
                    params=p,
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
                in_list = [resolve(a) for a in fx_node.args[0]]
                dim = int(fx_node.args[1]) if len(fx_node.args) > 1 else 0
                if len(out_shape) == 4 and dim == 1:
                    axis = -1  # Channel dim in NHWC flat [1, H*W, C]
                else:
                    axis = dim
                if len(in_list) <= 2:
                    reg_tensor(out_name, out_shape)
                    nodes.append(OpNode(
                        op_id=f"op_{op_counter:03d}_concat",
                        op_type="Concat",
                        inputs=in_list,
                        outputs=[out_name],
                        attrs={"axis": axis},
                    ))
                else:
                    # Lower N-way concat into chained binary Concats.
                    cur = in_list[0]
                    cur_shape = list(tensors[cur].shape)
                    for ci, nxt in enumerate(in_list[1:], 1):
                        nxt_shape = list(tensors[nxt].shape)
                        new_shape = list(cur_shape)
                        new_shape[-1] = cur_shape[-1] + nxt_shape[-1]
                        is_last = (ci == len(in_list) - 1)
                        t_out = out_name if is_last else f"{out_name}_c{ci}"
                        if is_last:
                            reg_tensor(t_out, out_shape)
                        else:
                            tensors[t_out] = TensorDesc(name=t_out, shape=new_shape, dtype="FP32")
                        op_counter += 1
                        nodes.append(OpNode(
                            op_id=f"op_{op_counter:03d}_concat",
                            op_type="Concat",
                            inputs=[cur, nxt],
                            outputs=[t_out],
                            attrs={"axis": axis},
                        ))
                        cur = t_out
                        cur_shape = new_shape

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

            elif tname in ("abs.default", "abs"):
                reg_tensor(out_name, out_shape)
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_abs",
                    op_type="Abs",
                    inputs=[resolve(fx_node.args[0])],
                    outputs=[out_name],
                ))

            elif tname in ("neg.default", "neg"):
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

            elif tname in ("add.Tensor", "add.Scalar", "add"):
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

            elif tname in ("sub.Tensor", "sub.Scalar", "sub"):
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

            elif tname in ("mul.Tensor", "mul.Scalar", "mul"):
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
        graph, params = fold_batchnorm_and_lower_conv2d(graph, params)
        graph, params = fold_norm_into_linear(graph, params)

    inp_np = example_input.detach().cpu().numpy().astype(np.float32)
    ref_cmp = ref_out
    if inp_np.ndim == 4:
        # Convert PyTorch NCHW [1, C, H, W] -> NHWC flat [1, H*W, C] matching AT-Graph tensor layout.
        _, c_i, h_i, w_i = inp_np.shape
        inp_np = np.ascontiguousarray(inp_np.transpose(0, 2, 3, 1).reshape(1, h_i * w_i, c_i))
        graph.metadata["input_layout"] = "NHWC_FROM_NCHW"
        graph.metadata["input_nchw_shape"] = list(example_input.shape)
    if ref_cmp.ndim == 4:
        _, c_o, h_o, w_o = ref_cmp.shape
        ref_cmp = np.ascontiguousarray(ref_cmp.transpose(0, 2, 3, 1).reshape(1, h_o * w_o, c_o))
        graph.metadata["output_layout"] = "NHWC_FROM_NCHW"
        graph.metadata["output_nchw_shape"] = list(ref_out.shape)

    got_map = eval_at_graph_fp32(graph, params, {graph.inputs[0]: inp_np})
    got = got_map[graph.outputs[0]]
    max_diff = float(np.max(np.abs(got - ref_cmp)))
    pcc = float(np.corrcoef(got.ravel(), ref_cmp.ravel())[0, 1]) if got.size > 1 else 1.0
    graph.metadata["fp32_fold_max_abs_diff"] = max_diff
    graph.metadata["fp32_fold_pcc"] = pcc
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
