# SPDX-License-Identifier: Apache-2.0
"""Offline Mixed-Precision Auto-Quantizer (100% SW-only, zero silicon needed).

Given an ATGraph, FP32 folded parameters, calibration input(s), and a target
accuracy floor (e.g. PCC >= 0.999), evaluates per-layer sensitivity using a
fast Blackhole strip-quantization simulator (`BFP4/LoFi`, `BFP8/HiFi2`,
`BFP8/HiFi3`, `BF16/HiFi2`, `BF16/HiFi3`) and greedily promotes the highest
sensitivity-per-latency-cost layer until the accuracy gate passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from emitter.emit_p150 import _pack_bf16_u16, pack_strip_16
from ir.at_graph import ATGraph
from targets.target_spec import TargetSpec


# Precision ladder ordered from fastest/smallest to highest accuracy.
PRECISION_LADDER: List[Tuple[str, int]] = [
    ("BFP4", 1),
    ("BFP8", 2),
    ("BFP8", 3),
    ("BF16", 2),
    ("BF16", 3),
]


def _bf16_quant_dequant(arr: np.ndarray) -> np.ndarray:
    u16 = _pack_bf16_u16(arr)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _dequant_strip_16(strip: bytes, k_padded: int, fmt: str) -> np.ndarray:
    """Fast vectorized dequantization of a Blackhole hardware 16-row strip to FP32 [16, k_padded]."""
    kt = k_padded // 16
    if fmt == "BF16":
        u16 = np.frombuffer(strip, dtype="<u2").reshape(kt, 16, 16)
        # Hardware layout: [kt][k_in_face][row] -> [row][kt][k_in_face] -> [16, k_padded]
        u32 = u16.transpose(2, 0, 1).astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(16, k_padded)

    if kt > 256:
        face_b = 272 if fmt == "BFP8" else 144
        cols = []
        for kb in range(0, kt, 256):
            kc = min(256, kt - kb)
            cols.append(_dequant_strip_16(strip[kb * face_b : (kb + kc) * face_b], kc * 16, fmt))
        return np.concatenate(cols, axis=1)

    raw = np.frombuffer(strip, dtype=np.uint8)
    exps = raw[: kt * 16].reshape(kt, 16).astype(np.int32)  # [kt, 16]
    if fmt == "BFP8":
        dat = raw[kt * 16 : kt * 16 + kt * 256].reshape(kt, 16, 16)
        sign = np.where((dat >> 7) != 0, -1.0, 1.0).astype(np.float32)
        mag = (dat & 0x7F).astype(np.float32)
        scale = np.ldexp(np.ones_like(exps, dtype=np.float32), exps - 127 - 6)
        vals = sign * mag * scale[:, :, None]
    else:  # BFP4
        nib = raw[kt * 16 : kt * 16 + kt * 128].reshape(kt, 16, 8)
        lo = nib & 0x0F
        hi = nib >> 4
        dat = np.empty((kt, 16, 16), dtype=np.uint8)
        dat[:, :, 0::2] = lo
        dat[:, :, 1::2] = hi
        sign = np.where((dat >> 3) != 0, -1.0, 1.0).astype(np.float32)
        mag = (dat & 0x07).astype(np.float32)
        scale = np.ldexp(np.ones_like(exps, dtype=np.float32), exps - 127 - 2)
        vals = sign * mag * scale[:, :, None]
    return vals.transpose(1, 0, 2).reshape(16, k_padded).astype(np.float32)


def quant_dequant_weight_matrix(w: np.ndarray, spec: TargetSpec, fmt: str) -> np.ndarray:
    """Quantize and dequantize FP32 weight [N, K] through exact Blackhole strip packing."""
    n_log, k_log = w.shape
    n_pad = spec.pad_n(n_log)
    k_pad = spec.pad_k(k_log)
    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_log, :k_log] = w
    out = np.zeros((n_pad, k_pad), dtype=np.float32)
    for s in range(n_pad // 16):
        sb = pack_strip_16(w_pad[s * 16 : (s + 1) * 16, :], k_pad, fmt)
        out[s * 16 : (s + 1) * 16, :] = _dequant_strip_16(sb, k_pad, fmt)
    return out[:n_log, :k_log]


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    if x.size <= 1:
        return 1.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 0.0 else 1.0


def eval_quantized_graph_fast(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    quant_weights_cache: Dict[Tuple[str, str], np.ndarray],
    op_precision: Dict[str, Tuple[str, int]],
    input_values: Dict[str, np.ndarray],
    spec: TargetSpec,
) -> np.ndarray:
    """Fast SW-only Blackhole-quantized graph evaluator (BF16 activations + BFP4/BFP8/BF16 weights)."""
    env: Dict[str, np.ndarray] = {
        k: np.array(v, dtype=np.float32, copy=True) for k, v in input_values.items()
    }
    for node in graph.nodes:
        op = node.op_type
        if op == "Linear":
            x = _bf16_quant_dequant(env[node.inputs[0]])
            w_key = node.params["weight"]
            fmt, fid = op_precision.get(node.op_id, (spec.compute.default_weight_format, spec.compute.default_fidelity))
            cache_k = (w_key, fmt)
            if cache_k not in quant_weights_cache:
                quant_weights_cache[cache_k] = quant_dequant_weight_matrix(params[w_key], spec, fmt)
            wq = quant_weights_cache[cache_k]
            # Fidelity-1 (LoFi) truncates low mantissa bits of inputs/weights (~1 extra BF16 rounding ULP).
            if fid == 1:
                x = _bf16_quant_dequant(x)
            y = x @ wq.T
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
        elif op == "RoPE":
            x = env[node.inputs[0]]  # [1, S, H*D] or [S, H*D]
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
        elif op == "GELU":
            x = env[node.inputs[0]]
            c = np.sqrt(2.0 / np.pi).astype(np.float32)
            env[node.outputs[0]] = (0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))).astype(np.float32)
        elif op == "SiLU":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (x / (1.0 + np.exp(-x))).astype(np.float32)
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
        elif op == "Im2Col":
            x = env[node.inputs[0]]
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
        else:
            raise NotImplementedError(f"eval_quantized_graph_fast: unsupported op {op!r}")
    return env[graph.outputs[0]]


@dataclass
class AutoQuantResult:
    """Output of offline sensitivity-guided mixed-precision quantization."""

    op_precision: Dict[str, Tuple[str, int]]  # op_id -> (format, fidelity)
    achieved_pcc: float
    max_abs_diff: float
    promotions: List[str]
    total_weight_bytes: int


def auto_quantize_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    calib_inputs: List[np.ndarray],
    golden_outputs: List[np.ndarray],
    target_pcc: float = 0.999,
    min_rung: int = 0,
) -> AutoQuantResult:
    """Greedy sensitivity-per-byte mixed-precision search (100% SW-only on CPU)."""
    linear_nodes = [n for n in graph.nodes if n.op_type == "Linear"]
    rung_idx: Dict[str, int] = {n.op_id: min_rung for n in linear_nodes}
    w_cache: Dict[Tuple[str, str], np.ndarray] = {}

    def eval_cfg(rungs: Dict[str, int]) -> Tuple[float, float]:
        cfg = {oid: PRECISION_LADDER[r] for oid, r in rungs.items()}
        pccs = []
        diffs = []
        for x_np, g_np in zip(calib_inputs, golden_outputs):
            got = eval_quantized_graph_fast(graph, params, w_cache, cfg, {graph.inputs[0]: x_np}, spec)
            pccs.append(_pcc(got, g_np))
            diffs.append(float(np.max(np.abs(got - g_np))))
        return float(min(pccs)), float(max(diffs))

    def layer_bytes(node, fmt: str) -> int:
        w = params[node.params["weight"]]
        n_strips = spec.pad_n(w.shape[0]) // spec.compute.tile_dim
        return n_strips * spec.strip_bytes(fmt, spec.pad_k(w.shape[1]))

    cur_pcc, cur_diff = eval_cfg(rung_idx)
    promotions: List[str] = []

    while cur_pcc < target_pcc:
        best_oid: Optional[str] = None
        best_score = -1.0
        best_pcc = cur_pcc
        best_diff = cur_diff

        for n in linear_nodes:
            r = rung_idx[n.op_id]
            if r + 1 >= len(PRECISION_LADDER):
                continue
            trial = dict(rung_idx)
            trial[n.op_id] = r + 1
            t_pcc, t_diff = eval_cfg(trial)
            gain = t_pcc - cur_pcc
            if gain <= 0.0:
                continue
            cur_fmt, cur_fid = PRECISION_LADDER[r]
            nxt_fmt, nxt_fid = PRECISION_LADDER[r + 1]
            # Cost penalty favors smaller weight growth and lower fidelity cost.
            delta_b = max(1024, layer_bytes(n, nxt_fmt) - layer_bytes(n, cur_fmt))
            delta_fid = max(0.25, float(nxt_fid - cur_fid + 0.5))
            score = gain / (delta_b * delta_fid)
            if score > best_score:
                best_score = score
                best_oid = n.op_id
                best_pcc = t_pcc
                best_diff = t_diff

        if best_oid is None:
            # Fallback: promote lowest-rung node if gain was flat on single-step lookahead.
            candidates = [n.op_id for n in linear_nodes if rung_idx[n.op_id] + 1 < len(PRECISION_LADDER)]
            if not candidates:
                break
            best_oid = candidates[-1]
            rung_idx[best_oid] += 1
            cur_pcc, cur_diff = eval_cfg(rung_idx)
            promotions.append(f"{best_oid}->{PRECISION_LADDER[rung_idx[best_oid]]} (pcc={cur_pcc:.6f})")
        else:
            rung_idx[best_oid] += 1
            cur_pcc, cur_diff = best_pcc, best_diff
            promotions.append(f"{best_oid}->{PRECISION_LADDER[rung_idx[best_oid]]} (pcc={cur_pcc:.6f})")

    final_cfg = {oid: PRECISION_LADDER[r] for oid, r in rung_idx.items()}
    total_b = sum(layer_bytes(n, final_cfg[n.op_id][0]) for n in linear_nodes)
    return AutoQuantResult(
        op_precision=final_cfg,
        achieved_pcc=cur_pcc,
        max_abs_diff=cur_diff,
        promotions=promotions,
        total_weight_bytes=total_b,
    )


def apply_precision_hints(graph: ATGraph, op_precision: Dict[str, Tuple[str, int]]) -> None:
    """Stamp auto-quantized (format, fidelity) choices directly onto ATGraph nodes."""
    for n in graph.nodes:
        if n.op_id in op_precision:
            fmt, fid = op_precision[n.op_id]
            n.precision_hint = fmt
            n.attrs["fidelity_hint"] = fid
