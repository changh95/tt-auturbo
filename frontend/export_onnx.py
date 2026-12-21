# SPDX-License-Identifier: Apache-2.0
"""Stage 1: ONNX -> static batch=1 AT-Graph exporter.

Loads an ONNX model, runs shape inference, resolves `Identity` & `Constant`
aliases, fuses decomposed ONNX `GELU(tanh)` subgraphs and native `Gelu`,
extracts static batch=1 shapes & FP32 initializers, and applies FP32 folding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

from ir.at_graph import ATGraph, OpNode, TensorDesc
from frontend.fold_fp32 import fold_norm_into_linear


def _extract_shapes(model: onnx.ModelProto) -> Dict[str, List[int]]:
    shapes: Dict[str, List[int]] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        ttype = vi.type.tensor_type
        if ttype.HasField("shape"):
            dims = []
            for d in ttype.shape.dim:
                dims.append(int(d.dim_value) if d.HasField("dim_value") else 1)
            shapes[vi.name] = dims
    return shapes


def _match_decomposed_gelu_tanh(onodes: List[onnx.NodeProto], idx: int, inits: Dict[str, np.ndarray]) -> Tuple[int, str, str] | None:
    """Recognize the standard PyTorch ONNX opset<=19 13-node GELU(approximate='tanh') expansion."""
    # Pattern: Mul(x,x), Mul(x,x2), Const(0.044715), Mul(c,x3), Add(x,cx3),
    #          Const(sqrt(2/pi)), Mul(c2,sum), Tanh, Const(1), Add(1,t), Mul(x,1+t), Const(0.5), Mul(0.5,prod)
    if idx + 12 >= len(onodes):
        return None
    seq = [onodes[idx + k].op_type for k in range(13)]
    expected = [
        "Mul", "Mul", "Constant", "Mul", "Add",
        "Constant", "Mul", "Tanh", "Constant", "Add", "Mul", "Constant", "Mul",
    ]
    if seq != expected:
        return None
    x = onodes[idx].input[0]
    if onodes[idx].input[1] != x:
        return None
    out_name = onodes[idx + 12].output[0]
    return (13, x, out_name)


def export_onnx_model(
    onnx_path: Path,
    model_name: str | None = None,
    apply_folding: bool = True,
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Export a static batch=1 ONNX model file into an ``(ATGraph, params)`` pair."""
    model = onnx.load(str(onnx_path))
    model = shape_inference.infer_shapes(model)
    shapes = _extract_shapes(model)

    inits: Dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init).astype(np.float32)
        for init in model.graph.initializer
    }
    graph_inputs = [vi.name for vi in model.graph.input if vi.name not in inits]
    graph_outputs = [vi.name for vi in model.graph.output]

    if not graph_inputs:
        raise ValueError("ONNX model has no non-initializer inputs")
    if shapes[graph_inputs[0]][0] != 1:
        raise ValueError(f"tt-auturbo requires batch=1, got ONNX input shape {shapes[graph_inputs[0]]}")

    tensors: Dict[str, TensorDesc] = {}
    for name in graph_inputs:
        tensors[name] = TensorDesc(name=name, shape=shapes[name], dtype="FP32")

    params: Dict[str, np.ndarray] = {}
    nodes: List[OpNode] = []
    aliases: Dict[str, str] = {}
    op_counter = 0

    def resolve(name: str) -> str:
        while name in aliases:
            name = aliases[name]
        return name

    onodes = list(model.graph.node)
    idx = 0
    while idx < len(onodes):
        # Match decomposed GELU(tanh) subgraph first.
        m_gelu = _match_decomposed_gelu_tanh(onodes, idx, inits)
        if m_gelu is not None:
            step, x_raw, out_name = m_gelu
            op_counter += 1
            x_name = resolve(x_raw)
            if out_name in shapes:
                tensors[out_name] = TensorDesc(name=out_name, shape=shapes[out_name], dtype="FP32")
            else:
                tensors[out_name] = TensorDesc(name=out_name, shape=list(tensors[x_name].shape), dtype="FP32")
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_gelu",
                op_type="GELU",
                inputs=[x_name],
                outputs=[out_name],
                attrs={"approximate": "tanh"},
            ))
            idx += step
            continue

        onode = onodes[idx]
        idx += 1
        otype = onode.op_type
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in onode.attribute}

        if otype == "Identity":
            src = resolve(onode.input[0])
            dst = onode.output[0]
            if src in inits:
                inits[dst] = inits[src].copy()
            else:
                aliases[dst] = src
            continue

        if otype == "Constant":
            if "value" in attrs:
                inits[onode.output[0]] = numpy_helper.to_array(attrs["value"]).astype(np.float32)
            continue

        op_counter += 1
        out_name = onode.output[0]
        if out_name in shapes:
            tensors[out_name] = TensorDesc(name=out_name, shape=shapes[out_name], dtype="FP32")

        if otype == "Gemm":
            x_name = resolve(onode.input[0])
            w_name = resolve(onode.input[1])
            w = inits[w_name]
            if not attrs.get("transB", 0):
                w = w.T.copy()
            w_key = f"onnx.{w_name}.{op_counter}"
            params[w_key] = w
            p = {"weight": w_key}
            if len(onode.input) > 2 and onode.input[2]:
                b_name = resolve(onode.input[2])
                b_key = f"onnx.{b_name}.{op_counter}"
                params[b_key] = inits[b_name].copy()
                p["bias"] = b_key
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_linear",
                op_type="Linear",
                inputs=[x_name],
                outputs=[out_name],
                params=p,
            ))

        elif otype == "LayerNormalization":
            x_name = resolve(onode.input[0])
            p = {}
            if len(onode.input) > 1 and resolve(onode.input[1]) in inits:
                wn = resolve(onode.input[1])
                k = f"onnx.{wn}.{op_counter}"
                params[k] = inits[wn].copy()
                p["weight"] = k
            if len(onode.input) > 2 and resolve(onode.input[2]) in inits:
                bn = resolve(onode.input[2])
                k = f"onnx.{bn}.{op_counter}"
                params[k] = inits[bn].copy()
                p["bias"] = k
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_layernorm",
                op_type="LayerNorm",
                inputs=[x_name],
                outputs=[out_name],
                attrs={"eps": float(attrs.get("epsilon", 1e-5)), "affine_folded": False},
                params=p,
            ))

        elif otype == "Gelu":
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_gelu",
                op_type="GELU",
                inputs=[resolve(onode.input[0])],
                outputs=[out_name],
                attrs={"approximate": str(attrs.get("approximate", b"tanh"))},
            ))

        elif otype == "Relu":
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_relu",
                op_type="ReLU",
                inputs=[resolve(onode.input[0])],
                outputs=[out_name],
            ))

        elif otype == "Add":
            nodes.append(OpNode(
                op_id=f"op_{op_counter:03d}_add",
                op_type="Add",
                inputs=[resolve(onode.input[0]), resolve(onode.input[1])],
                outputs=[out_name],
            ))

        else:
            raise NotImplementedError(f"export_onnx_model: unsupported ONNX op {otype!r}")

    graph = ATGraph(
        model_name=model_name or onnx_path.stem,
        batch_size=1,
        inputs=graph_inputs,
        outputs=[resolve(o) for o in graph_outputs],
        tensors=tensors,
        nodes=nodes,
        metadata={"source": f"onnx:{onnx_path.name}"},
    )
    graph.validate()
    if apply_folding:
        graph, params = fold_norm_into_linear(graph, params)
    return graph, params
