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

from ir.at_graph import ATGraph, OpNode, TensorDesc


def fold_batchnorm_and_lower_conv2d(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Fold BatchNorm2d into preceding Conv2d in FP64->FP32, then lower Conv2d -> [Im2Col] + Linear (NHWC)."""
    params_out: Dict[str, np.ndarray] = {k: np.array(v, dtype=np.float32, copy=True) for k, v in params.items()}
    tensors_out: Dict[str, TensorDesc] = {k: TensorDesc(v.name, list(v.shape), v.dtype) for k, v in graph.tensors.items()}
    folded_logs = list(graph.folded_transforms)

    nodes = [
        OpNode(n.op_id, n.op_type, list(n.inputs), list(n.outputs), dict(n.attrs), dict(n.params), n.precision_hint)
        for n in graph.nodes
    ]

    # Pass 1: Fold BatchNorm2d(Conv2d(x)) into Conv2d's (weight, bias) in FP64 -> FP32.
    prod_of: Dict[str, OpNode] = {n.outputs[0]: n for n in nodes}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    alias: Dict[str, str] = {}
    after_bn: List[OpNode] = []
    for n in nodes:
        n.inputs = [alias.get(inp, inp) for inp in n.inputs]
        if n.op_type == "BatchNorm2d":
            src_t = n.inputs[0]
            conv = prod_of.get(src_t)
            if conv is not None and conv.op_type == "Conv2d" and len(consumers[src_t]) == 1:
                w_key = conv.params["weight"]
                w = params_out[w_key].astype(np.float64)  # [C_out, C_in, kH, kW]
                c_out = w.shape[0]
                b = params_out[conv.params["bias"]].astype(np.float64) if "bias" in conv.params else np.zeros(c_out, dtype=np.float64)

                mean = params_out[n.params["running_mean"]].astype(np.float64)
                var = params_out[n.params["running_var"]].astype(np.float64)
                gamma = params_out[n.params["weight"]].astype(np.float64) if "weight" in n.params else np.ones(c_out, dtype=np.float64)
                beta = params_out[n.params["bias"]].astype(np.float64) if "bias" in n.params else np.zeros(c_out, dtype=np.float64)
                eps = float(n.attrs.get("eps", 1e-5))

                scale = gamma / np.sqrt(var + eps)
                params_out[w_key] = (w * scale[:, None, None, None]).astype(np.float32)
                b_new = ((b - mean) * scale + beta).astype(np.float32)
                b_key = conv.params.get("bias", f"{conv.op_id}.bn_folded_bias")
                conv.params["bias"] = b_key
                params_out[b_key] = b_new

                alias[n.outputs[0]] = src_t
                folded_logs.append(f"fold_batchnorm2d:{n.op_id}->{conv.op_id}")
                continue
        after_bn.append(n)

    graph_outputs = [alias.get(o, o) for o in graph.outputs]

    # Pass 2: Lower Conv2d -> Linear (1x1 stride=1 pad=0) or Im2Col + Linear (general kH x kW).
    lowered: List[OpNode] = []
    for n in after_bn:
        if n.op_type != "Conv2d":
            lowered.append(n)
            continue
        w_key = n.params["weight"]
        w = params_out[w_key]  # [C_out, C_in, kH, kW]
        c_out, c_in, kh, kw = w.shape
        sh, sw = int(n.attrs["stride"][0]), int(n.attrs["stride"][1])
        ph, pw = int(n.attrs["padding"][0]), int(n.attrs["padding"][1])
        h_in, w_in = int(n.attrs["h_in"]), int(n.attrs["w_in"])
        h_out, w_out = int(n.attrs["h_out"]), int(n.attrs["w_out"])

        # Convert weight [C_out, C_in, kH, kW] -> [C_out, kH * kW * C_in] matching NHWC Im2Col order (kh, kw, cin).
        w_lin = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(c_out, kh * kw * c_in), dtype=np.float32)
        w_lin_key = f"{w_key}.nhwc_lin"
        params_out[w_lin_key] = w_lin
        lin_params = {"weight": w_lin_key}
        if "bias" in n.params:
            lin_params["bias"] = n.params["bias"]

        if kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0:
            lowered.append(
                OpNode(
                    op_id=n.op_id.replace("_conv2d", "_linear"),
                    op_type="Linear",
                    inputs=list(n.inputs),
                    outputs=list(n.outputs),
                    params=lin_params,
                    precision_hint=n.precision_hint,
                )
            )
            folded_logs.append(f"lower_conv1x1:{n.op_id}->Linear")
        else:
            col_tensor = f"{n.op_id}_im2col"
            tensors_out[col_tensor] = TensorDesc(col_tensor, [1, h_out * w_out, kh * kw * c_in], "FP32")
            lowered.append(
                OpNode(
                    op_id=f"{n.op_id}_im2col",
                    op_type="Im2Col",
                    inputs=list(n.inputs),
                    outputs=[col_tensor],
                    attrs={
                        "h_in": h_in, "w_in": w_in, "c_in": c_in,
                        "h_out": h_out, "w_out": w_out,
                        "kh": kh, "kw": kw,
                        "stride_h": sh, "stride_w": sw,
                        "pad_h": ph, "pad_w": pw,
                    },
                )
            )
            lowered.append(
                OpNode(
                    op_id=n.op_id.replace("_conv2d", "_linear"),
                    op_type="Linear",
                    inputs=[col_tensor],
                    outputs=list(n.outputs),
                    params=lin_params,
                    precision_hint=n.precision_hint,
                )
            )
            folded_logs.append(f"lower_conv2d:{n.op_id}->Im2Col+Linear")

    used_params = {pk for nd in lowered for pk in nd.params.values()}
    used_tensors = set(graph.inputs) | set(graph_outputs)
    for nd in lowered:
        used_tensors.update(nd.inputs)
        used_tensors.update(nd.outputs)

    out_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=graph_outputs,
        tensors={k: v for k, v in tensors_out.items() if k in used_tensors},
        nodes=lowered,
        folded_transforms=folded_logs,
        metadata=dict(graph.metadata),
    )
    out_graph.validate()
    return out_graph, {k: v for k, v in params_out.items() if k in used_params}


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
        elif op == "LeakyReLU":
            x = env[node.inputs[0]]
            slope = float(node.attrs.get("negative_slope", 0.01))
            env[node.outputs[0]] = np.where(x >= 0.0, x, x * slope).astype(np.float32)
        elif op == "HardSwish":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)
        elif op == "Sigmoid":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (1.0 / (1.0 + np.exp(-np.clip(x, -86.0, 86.0)))).astype(np.float32)
        elif op == "Abs":
            env[node.outputs[0]] = np.abs(env[node.inputs[0]]).astype(np.float32)
        elif op == "Neg":
            env[node.outputs[0]] = (-env[node.inputs[0]]).astype(np.float32)
        elif op == "Clamp":
            lo = float(node.attrs.get("min", -1e30))
            hi = float(node.attrs.get("max", 1e30))
            env[node.outputs[0]] = np.clip(env[node.inputs[0]], lo, hi).astype(np.float32)
        elif op == "Scale":
            alpha = float(node.attrs["alpha"])
            env[node.outputs[0]] = (env[node.inputs[0]] * alpha).astype(np.float32)
        elif op == "AddConst":
            beta = float(node.attrs["beta"])
            env[node.outputs[0]] = (env[node.inputs[0]] + beta).astype(np.float32)
        elif op == "Sub":
            env[node.outputs[0]] = (env[node.inputs[0]] - env[node.inputs[1]]).astype(np.float32)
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
        elif op == "BatchedMatMul":
            a = env[node.inputs[0]]
            b = env[node.inputs[1]]
            ha = int(node.attrs["num_heads_a"])
            hb = int(node.attrs["num_heads_b"])
            m = int(node.attrs["m"])
            k = int(node.attrs["k"])
            n = int(node.attrs["n"])
            tb = bool(node.attrs.get("transpose_b", False))
            scale = float(node.attrs.get("scale", 1.0))
            ar = a.reshape(m, ha, k).transpose(1, 0, 2)
            if tb:
                br = b.reshape(n, hb, k).transpose(1, 0, 2)
            else:
                br = b.reshape(k, hb, n).transpose(1, 0, 2)
            rep = ha // hb
            out = np.zeros((ha, m, n), dtype=np.float32)
            for h in range(ha):
                bh = h // rep
                mat = (ar[h] @ br[bh].T) if tb else (ar[h] @ br[bh])
                out[h] = mat * scale
            env[node.outputs[0]] = out.transpose(1, 0, 2).reshape(1, m, ha * n).astype(np.float32)
        elif op == "Im2Col":
            x = env[node.inputs[0]]  # [1, h_in*w_in, c_in]
            h_in, w_in, c_in = int(node.attrs["h_in"]), int(node.attrs["w_in"]), int(node.attrs["c_in"])
            h_out, w_out = int(node.attrs["h_out"]), int(node.attrs["w_out"])
            kh, kw = int(node.attrs["kh"]), int(node.attrs["kw"])
            sh, sw = int(node.attrs["stride_h"]), int(node.attrs["stride_w"])
            ph, pw = int(node.attrs["pad_h"]), int(node.attrs["pad_w"])
            x_img = x.reshape(h_in, w_in, c_in)
            cols = np.zeros((h_out * w_out, kh * kw * c_in), dtype=np.float32)
            for oy in range(h_out):
                for ox in range(w_out):
                    row = oy * w_out + ox
                    for ky in range(kh):
                        iy = oy * sh + ky - ph
                        if iy < 0 or iy >= h_in:
                            continue
                        for kx in range(kw):
                            ix = ox * sw + kx - pw
                            if ix < 0 or ix >= w_in:
                                continue
                            c0 = (ky * kw + kx) * c_in
                            cols[row, c0 : c0 + c_in] = x_img[iy, ix, :]
            env[node.outputs[0]] = cols.reshape(1, h_out * w_out, kh * kw * c_in)
        elif op == "Concat":
            axis = int(node.attrs.get("axis", -1))
            env[node.outputs[0]] = np.concatenate([env[i] for i in node.inputs], axis=axis).astype(np.float32)
        elif op == "Reshape":
            shape = tuple(node.attrs["shape"])
            env[node.outputs[0]] = env[node.inputs[0]].reshape(shape).astype(np.float32)
        else:
            raise NotImplementedError(f"eval_at_graph_fp32 does not yet implement {op!r}")
    return {o: env[o] for o in graph.outputs}
