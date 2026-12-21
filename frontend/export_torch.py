# SPDX-License-Identifier: Apache-2.0
"""Stage 1: PyTorch (torch.export) -> static batch=1 AT-Graph exporter.

Exports a PyTorch nn.Module with a concrete batch=1 example input via
`torch.export.export`, normalizes ATen operators into AT-Graph primitives,
applies FP32 pre-quantization algebraic folding, and numerically verifies the
folded AT-Graph against eager PyTorch FP32.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

from ir.at_graph import ATGraph, OpNode, TensorDesc
from frontend.fold_fp32 import eval_at_graph_fp32, fold_norm_into_linear


def _tensor_shape(node: torch.fx.Node) -> List[int]:
    val = node.meta.get("val")
    if val is None:
        raise ValueError(f"FX node {node.name} lacks shape metadata")
    if isinstance(val, (tuple, list)):
        val = val[0]
    return [int(d) for d in val.shape]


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

    # Map placeholder node name -> (kind, fqn)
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
    op_counter = 0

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
                tensors[fx_node.name] = TensorDesc(name=fx_node.name, shape=shape, dtype="FP32")
                graph_inputs.append(fx_node.name)

        elif fx_node.op == "call_function":
            target = fx_node.target
            tname = getattr(target, "__name__", str(target))
            # Handle operator.getitem on multi-output ops like native_layer_norm
            if tname == "getitem":
                src = fx_node.args[0]
                idx = fx_node.args[1]
                if idx == 0:
                    alias_map[fx_node.name] = resolve(src)
                continue

            op_counter += 1
            out_name = fx_node.name
            out_shape = _tensor_shape(fx_node)

            if "linear" in tname:
                x_name = resolve(fx_node.args[0])
                w_node = fx_node.args[1]
                w_fqn = param_map[w_node.name]
                p = {"weight": w_fqn}
                if len(fx_node.args) > 2 and fx_node.args[2] is not None:
                    b_fqn = param_map[fx_node.args[2].name]
                    p["bias"] = b_fqn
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
                # aten.layer_norm(x, normalized_shape, weight, bias, eps) or native_layer_norm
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

            elif "gelu" in tname:
                x_name = resolve(fx_node.args[0])
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_gelu",
                    op_type="GELU",
                    inputs=[x_name],
                    outputs=[out_name],
                    attrs={"approximate": fx_node.kwargs.get("approximate", "tanh")},
                ))

            elif "silu" in tname:
                x_name = resolve(fx_node.args[0])
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_silu",
                    op_type="SiLU",
                    inputs=[x_name],
                    outputs=[out_name],
                ))

            elif "relu" in tname:
                x_name = resolve(fx_node.args[0])
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_relu",
                    op_type="ReLU",
                    inputs=[x_name],
                    outputs=[out_name],
                ))

            elif tname in ("add.Tensor", "add"):
                a_name = resolve(fx_node.args[0])
                b_name = resolve(fx_node.args[1])
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_add",
                    op_type="Add",
                    inputs=[a_name, b_name],
                    outputs=[out_name],
                ))

            elif tname in ("mul.Tensor", "mul"):
                a_name = resolve(fx_node.args[0])
                b_name = resolve(fx_node.args[1])
                tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype="FP32")
                nodes.append(OpNode(
                    op_id=f"op_{op_counter:03d}_mul",
                    op_type="Mul",
                    inputs=[a_name, b_name],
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

    if apply_folding:
        graph, params = fold_norm_into_linear(graph, params)

    # Gate 1a: Numerical equivalence check between PyTorch FP32 and folded AT-Graph FP32.
    inp_np = example_input.detach().cpu().numpy().astype(np.float32)
    got_map = eval_at_graph_fp32(graph, params, {graph.inputs[0]: inp_np})
    got = got_map[graph.outputs[0]]
    max_diff = float(np.max(np.abs(got - ref_out)))
    pcc = float(np.corrcoef(got.ravel(), ref_out.ravel())[0, 1]) if got.size > 1 else 1.0
    graph.metadata["fp32_fold_max_abs_diff"] = max_diff
    graph.metadata["fp32_fold_pcc"] = pcc
    if max_diff > verify_tol:
        raise RuntimeError(
            f"AT-Graph FP32 verification failed: max_abs_diff={max_diff:.6e} > {verify_tol:.6e}"
        )
    return graph, params


def save_exported(graph: ATGraph, params: Dict[str, np.ndarray], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = out_dir / f"{graph.model_name}.atgraph.json"
    params_path = out_dir / f"{graph.model_name}.params.npz"
    graph.save(graph_path)
    np.savez(params_path, **params)
    return graph_path, params_path
