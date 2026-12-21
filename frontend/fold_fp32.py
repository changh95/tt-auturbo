# SPDX-License-Identifier: Apache-2.0
"""FP32 Pre-Quantization Algebraic Folding and Graph Cleanup Passes.

Implements exact FP32 graph rewrites before weight quantization:
  1. LayerNorm(x, gamma, beta) -> Linear(W, b) folds gamma, beta into (W', b'):
       W' = W * gamma[None, :]
       b' = b + W @ beta
     leaving a parameter-free unit-variance LayerNorm (affine_folded=True).
  2. RMSNorm(x, gamma) -> Linear(W, b) folds gamma into W' = W * gamma[None, :].
  3. Dead-node elimination (removes ops unreachable from graph outputs).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set, Tuple
import numpy as np

from ir.at_graph import ATGraph, OpNode


def fold_norm_into_linear(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Fold LayerNorm/RMSNorm affine parameters into downstream Linear layers in FP32."""
    params_out: Dict[str, np.ndarray] = {k: np.array(v, dtype=np.float32, copy=True) for k, v in params.items()}

    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for node in graph.nodes:
        for inp in node.inputs:
            consumers[inp].append(node)

    graph_outputs = set(graph.outputs)
    folded_logs = list(graph.folded_transforms)
    new_nodes: List[OpNode] = []

    for node in graph.nodes:
        n = OpNode(
            op_id=node.op_id,
            op_type=node.op_type,
            inputs=list(node.inputs),
            outputs=list(node.outputs),
            attrs=dict(node.attrs),
            params=dict(node.params),
            precision_hint=node.precision_hint,
        )
        new_nodes.append(n)

    # Rebuild consumer map over copied nodes.
    consumers_new: Dict[str, List[OpNode]] = defaultdict(list)
    for node in new_nodes:
        for inp in node.inputs:
            consumers_new[inp].append(node)

    for node in new_nodes:
        if node.op_type not in ("LayerNorm", "RMSNorm"):
            continue
        if node.attrs.get("affine_folded", False):
            continue
        out_name = node.outputs[0]
        if out_name in graph_outputs:
            continue
        cons = consumers_new.get(out_name, [])
        if not cons or not all(c.op_type == "Linear" for c in cons):
            continue

        gamma_key = node.params.get("weight")
        beta_key = node.params.get("bias")
        gamma = params_out[gamma_key].astype(np.float64) if gamma_key else None
        beta = params_out[beta_key].astype(np.float64) if beta_key else None

        for lin in cons:
            w_key = lin.params["weight"]
            w = params_out[w_key].astype(np.float64)  # [N, K]
            if beta is not None:
                delta_b = w @ beta
                if "bias" in lin.params:
                    b_key = lin.params["bias"]
                    params_out[b_key] = (params_out[b_key].astype(np.float64) + delta_b).astype(np.float32)
                else:
                    b_key = f"{lin.op_id}.folded_bias"
                    lin.params["bias"] = b_key
                    params_out[b_key] = delta_b.astype(np.float32)
            if gamma is not None:
                params_out[w_key] = (w * gamma[None, :]).astype(np.float32)

        node.attrs["affine_folded"] = True
        node.params.pop("weight", None)
        node.params.pop("bias", None)
        folded_logs.append(
            f"fold_{node.op_type.lower()}:{node.op_id}->[{','.join(c.op_id for c in cons)}]"
        )

    # Dead-node elimination: walk backward from graph outputs.
    producer_of: Dict[str, OpNode] = {}
    for node in new_nodes:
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

    pruned_nodes = [n for n in new_nodes if n.op_id in live_ops]
    if len(pruned_nodes) < len(new_nodes):
        folded_logs.append(f"dce:removed_{len(new_nodes) - len(pruned_nodes)}_nodes")

    # Keep only referenced params and tensors.
    used_params: Set[str] = set()
    used_tensors: Set[str] = set(graph.inputs) | set(graph.outputs)
    for n in pruned_nodes:
        used_params.update(n.params.values())
        used_tensors.update(n.inputs)
        used_tensors.update(n.outputs)

    folded_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        tensors={k: v for k, v in graph.tensors.items() if k in used_tensors},
        nodes=pruned_nodes,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    folded_graph.validate()
    filtered_params = {k: v for k, v in params_out.items() if k in used_params}
    return folded_graph, filtered_params


def eval_at_graph_fp32(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    input_values: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Reference FP32 evaluator for ATGraph (used to verify frontend & folding)."""
    env: Dict[str, np.ndarray] = {
        k: np.array(v, dtype=np.float32, copy=True) for k, v in input_values.items()
    }
    for node in graph.nodes:
        op = node.op_type
        if op == "Linear":
            x = env[node.inputs[0]]
            w = params[node.params["weight"]]
            y = x @ w.T
            if "bias" in node.params:
                y = y + params[node.params["bias"]]
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "LayerNorm":
            x = env[node.inputs[0]]
            eps = float(node.attrs.get("eps", 1e-5))
            mean = x.mean(axis=-1, keepdims=True)
            var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
            y = (x - mean) / np.sqrt(var + eps)
            if not node.attrs.get("affine_folded", False):
                if "weight" in node.params:
                    y = y * params[node.params["weight"]]
                if "bias" in node.params:
                    y = y + params[node.params["bias"]]
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "RMSNorm":
            x = env[node.inputs[0]]
            eps = float(node.attrs.get("eps", 1e-5))
            rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
            y = x / rms
            if not node.attrs.get("affine_folded", False) and "weight" in node.params:
                y = y * params[node.params["weight"]]
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "GELU":
            x = env[node.inputs[0]]
            # tanh approximation matching PyTorch GELU(approximate='tanh') and Blackhole SFPU
            c = np.sqrt(2.0 / np.pi).astype(np.float32)
            y = 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "SiLU":
            x = env[node.inputs[0]]
            y = x / (1.0 + np.exp(-x))
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "ReLU":
            env[node.outputs[0]] = np.maximum(env[node.inputs[0]], 0.0).astype(np.float32)
        elif op == "Add":
            env[node.outputs[0]] = (env[node.inputs[0]] + env[node.inputs[1]]).astype(np.float32)
        elif op == "Mul":
            env[node.outputs[0]] = (env[node.inputs[0]] * env[node.inputs[1]]).astype(np.float32)
        elif op == "GeGLU":
            g = env[node.inputs[0]]
            u = env[node.inputs[1]]
            c = np.sqrt(2.0 / np.pi).astype(np.float32)
            act = 0.5 * g * (1.0 + np.tanh(c * (g + 0.044715 * (g ** 3))))
            env[node.outputs[0]] = (act * u).astype(np.float32)
        elif op == "SwiGLU":
            g = env[node.inputs[0]]
            u = env[node.inputs[1]]
            act = g / (1.0 + np.exp(-g))
            env[node.outputs[0]] = (act * u).astype(np.float32)
        elif op == "RoPE":
            x = env[node.inputs[0]]
            n_heads = int(node.attrs["num_heads"])
            head_dim = int(node.attrs["head_dim"])
            theta = float(node.attrs.get("theta", 10000.0))
            orig_shape = x.shape
            seq = x.shape[-2]
            xr = x.reshape(seq, n_heads, head_dim)
            half = head_dim // 2
            pos = np.arange(seq, dtype=np.float32)[:, None]
            inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
            ang = pos * inv_freq[None, :]
            c = np.cos(ang)[:, None, :]
            s = np.sin(ang)[:, None, :]
            x1, x2 = xr[:, :, :half], xr[:, :, half:]
            y = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
            env[node.outputs[0]] = y.reshape(orig_shape).astype(np.float32)
        elif op == "ScaledDotProductAttn":
            q = env[node.inputs[0]]
            k = env[node.inputs[1]]
            v = env[node.inputs[2]]
            hq = int(node.attrs["num_q_heads"])
            hkv = int(node.attrs["num_kv_heads"])
            dh = int(node.attrs["head_dim"])
            causal = bool(node.attrs.get("causal", False))
            scale = float(node.attrs.get("scale", 1.0 / np.sqrt(dh)))
            orig_shape = q.shape
            seq = q.shape[-2]
            qr = q.reshape(seq, hq, dh).transpose(1, 0, 2)
            kr = k.reshape(seq, hkv, dh).transpose(1, 0, 2)
            vr = v.reshape(seq, hkv, dh).transpose(1, 0, 2)
            rep = hq // hkv
            out = np.zeros_like(qr)
            for h in range(hq):
                kvh = h // rep
                scores = (qr[h] @ kr[kvh].T) * scale
                if causal:
                    mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
                    scores = np.where(mask, -1e9, scores)
                scores = scores - scores.max(axis=-1, keepdims=True)
                p = np.exp(scores)
                p = p / p.sum(axis=-1, keepdims=True)
                out[h] = p @ vr[kvh]
            env[node.outputs[0]] = out.transpose(1, 0, 2).reshape(orig_shape).astype(np.float32)
        elif op == "Reshape":
            shape = tuple(node.attrs["shape"])
            env[node.outputs[0]] = env[node.inputs[0]].reshape(shape).astype(np.float32)
        else:
            raise NotImplementedError(f"eval_at_graph_fp32 does not yet implement {op!r}")
    return {o: env[o] for o in graph.outputs}
