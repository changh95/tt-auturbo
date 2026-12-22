# SPDX-License-Identifier: Apache-2.0
"""Offline Mixed-Precision Auto-Quantizer (100% SW-only, zero silicon needed).

Given an ATGraph, FP32 folded parameters, calibration input(s), and a target
accuracy floor (e.g. PCC >= 0.995 or >= 0.999), evaluates per-layer sensitivity
using a fast Blackhole strip-quantization simulator (``BFP2/LoFi``,
``BFP4/LoFi``, ``BFP8/LoFi``, ``BFP8/HiFi2``, ``BFP8/HiFi3``, ``BF16/HiFi2``,
``BF16/HiFi3``) and greedily promotes the highest sensitivity-per-cost layers
until the end-to-end PCC gate passes.

Exposes both the original ``auto_quantize_graph`` API (100% backward compatible)
and the Milestone M4 sensitivity-ranked ``auto_quantize_mixed_precision`` pass
supporting ``Linear`` and ``Conv2d`` layers, ``BFP2``/``BFP4``/``BFP8``/``BF16``
formats, ``LoFi``/``HiFi2`` fidelity selection, and L1-pinning cliff awareness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from emitter.emit_p150 import _pack_bf16_u16, pack_strip_16
from ir.at_graph import ATGraph, OpNode
from optimizer.hadamard_bfp2 import BFP2_FACE_BYTES, quantize_bfp2_matrix
from targets.target_spec import TargetSpec

# Precision ladder ordered from fastest/smallest to highest accuracy (v0.1 API).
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


def _lofi_srca_quant_dequant(arr: np.ndarray) -> np.ndarray:
    """Simulate Blackhole LoFi 5-bit SrcA mantissa rounding (drops bottom 2 BF16 bits)."""
    u16 = _pack_bf16_u16(arr).astype(np.uint32)
    is_special = (u16 & np.uint32(0x7F80)) == np.uint32(0x7F80)
    # Round-to-nearest-even from 7-bit BF16 mantissa to 5-bit LoFi SrcA mantissa.
    lsb = (u16 >> np.uint32(2)) & np.uint32(1)
    rounded = (u16 + np.uint32(1) + lsb) & np.uint32(0xFFFC)
    u16_lofi = np.where(is_special, u16, rounded).astype(np.uint32)
    return (u16_lofi << np.uint32(16)).view(np.float32)


def _strip_bytes_for_format(spec: TargetSpec, fmt: str, k_padded: int) -> int:
    """Return packed 16-row strip size in bytes for BF16/BFP8/BFP4/BFP2."""
    if fmt == "BFP2":
        return (k_padded // spec.compute.tile_dim) * BFP2_FACE_BYTES
    return spec.strip_bytes(fmt, k_padded)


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
    if fmt == "BFP2":
        return quantize_bfp2_matrix(w, use_hadamard=True, use_gptq_diag=False).dequantize()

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


def _quant_dequant_conv2d_weight(w: np.ndarray, spec: TargetSpec, fmt: str) -> np.ndarray:
    """Quantize and dequantize a 4D Conv2d weight ``[C_out, C_in_g, kH, kW]``."""
    c_out, c_in_g, kh, kw = w.shape
    w_2d = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(c_out, kh * kw * c_in_g), dtype=np.float32)
    wq_2d = quant_dequant_weight_matrix(w_2d, spec, fmt)
    return np.ascontiguousarray(wq_2d.reshape(c_out, kh, kw, c_in_g).transpose(0, 3, 1, 2), dtype=np.float32)


def _eval_conv2d_fast(
    x: np.ndarray,
    weight: np.ndarray,
    bias: Optional[np.ndarray],
    attrs: Dict[str, object],
) -> np.ndarray:
    """Vectorized NumPy Conv2d supporting both flattened NHWC ``[1, H*W, C]`` and NCHW ``[1, C, H, W]``."""
    c_out, c_in_g, kh, kw = weight.shape
    groups = int(attrs.get("groups", 1))
    c_in = c_in_g * groups
    c_out_g = c_out // groups

    stride = attrs.get("stride", [1, 1])
    padding = attrs.get("padding", [0, 0])
    dilation = attrs.get("dilation", [1, 1])
    sh, sw = int(stride[0]), int(stride[1])  # type: ignore[index]
    ph, pw = int(padding[0]), int(padding[1])  # type: ignore[index]
    dh, dw = int(dilation[0]), int(dilation[1])  # type: ignore[index]

    is_nchw = x.ndim == 4 and x.shape[1] == c_in
    if is_nchw:
        h_in, w_in = int(x.shape[2]), int(x.shape[3])
        x_hwc = np.ascontiguousarray(x[0].transpose(1, 2, 0), dtype=np.float32)
    else:
        h_in = int(attrs["h_in"])  # type: ignore[arg-type]
        w_in = int(attrs["w_in"])  # type: ignore[arg-type]
        x_hwc = np.ascontiguousarray(x.reshape(h_in, w_in, c_in), dtype=np.float32)

    h_out = int(attrs.get("h_out", (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1))  # type: ignore[arg-type]
    w_out = int(attrs.get("w_out", (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1))  # type: ignore[arg-type]

    if ph > 0 or pw > 0:
        x_pad = np.pad(x_hwc, ((ph, ph), (pw, pw), (0, 0)), mode="constant", constant_values=0.0)
    else:
        x_pad = x_hwc

    out = np.zeros((h_out, w_out, c_out), dtype=np.float32)
    for ky in range(kh):
        y0 = ky * dh
        y1 = y0 + h_out * sh
        for kx in range(kw):
            x0 = kx * dw
            x1 = x0 + w_out * sw
            patch = x_pad[y0:y1:sh, x0:x1:sw, :]  # [h_out, w_out, c_in]
            if groups == 1:
                out += np.tensordot(patch, weight[:, :, ky, kx], axes=([-1], [1]))
            else:
                for g in range(groups):
                    ci0 = g * c_in_g
                    co0 = g * c_out_g
                    out[:, :, co0 : co0 + c_out_g] += np.tensordot(
                        patch[:, :, ci0 : ci0 + c_in_g],
                        weight[co0 : co0 + c_out_g, :, ky, kx],
                        axes=([-1], [1]),
                    )

    if bias is not None:
        out += bias.astype(np.float32)[None, None, :]

    if is_nchw:
        return np.ascontiguousarray(out.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)
    return np.ascontiguousarray(out.reshape(1, h_out * w_out, c_out), dtype=np.float32)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    if x.size <= 1:
        return 1.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 0.0 else 1.0


def _eval_graph_core(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    quant_weights_cache: Optional[Dict[Tuple[str, str], np.ndarray]],
    op_precision: Optional[Dict[str, Tuple[str, int]]],
    input_values: Dict[str, np.ndarray],
    spec: Optional[TargetSpec],
    quantize: bool,
    simulate_lofi_srca: bool,
) -> np.ndarray:
    """Shared fast NumPy graph evaluator for FP32 golden and Blackhole quantized modes."""
    env: Dict[str, np.ndarray] = {
        k: np.array(v, dtype=np.float32, copy=True) for k, v in input_values.items()
    }
    for node in graph.nodes:
        op = node.op_type
        if op == "Linear":
            x = env[node.inputs[0]]
            w_key = node.params["weight"]
            if quantize and spec is not None and quant_weights_cache is not None and op_precision is not None:
                fmt, fid = op_precision.get(
                    node.op_id, (spec.compute.default_weight_format, spec.compute.default_fidelity)
                )
                x = _lofi_srca_quant_dequant(x) if (fid == 1 and simulate_lofi_srca) else _bf16_quant_dequant(x)
                cache_k = (w_key, fmt)
                if cache_k not in quant_weights_cache:
                    quant_weights_cache[cache_k] = quant_dequant_weight_matrix(params[w_key], spec, fmt)
                wq = quant_weights_cache[cache_k]
            else:
                wq = np.asarray(params[w_key], dtype=np.float32)
            y = x @ wq.T
            if "bias" in node.params:
                y = y + params[node.params["bias"]]
            env[node.outputs[0]] = y.astype(np.float32)
        elif op == "Conv2d":
            x = env[node.inputs[0]]
            w_key = node.params["weight"]
            if quantize and spec is not None and quant_weights_cache is not None and op_precision is not None:
                fmt, fid = op_precision.get(
                    node.op_id, (spec.compute.default_weight_format, spec.compute.default_fidelity)
                )
                x = _lofi_srca_quant_dequant(x) if (fid == 1 and simulate_lofi_srca) else _bf16_quant_dequant(x)
                cache_k = (w_key, fmt)
                if cache_k not in quant_weights_cache:
                    quant_weights_cache[cache_k] = _quant_dequant_conv2d_weight(params[w_key], spec, fmt)
                wq = quant_weights_cache[cache_k]
            else:
                wq = np.asarray(params[w_key], dtype=np.float32)
            b = np.asarray(params[node.params["bias"]], dtype=np.float32) if "bias" in node.params else None
            env[node.outputs[0]] = _eval_conv2d_fast(x, wq, b, node.attrs)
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
        elif op in ("ScaledDotProductAttn", "CrossAttn"):
            q = env[node.inputs[0]]
            k = env[node.inputs[1]]
            v = env[node.inputs[2]]
            hq = int(node.attrs["num_q_heads"])
            hkv = int(node.attrs["num_kv_heads"])
            dh = int(node.attrs["head_dim"])
            causal = bool(node.attrs.get("causal", False))
            scale = float(node.attrs.get("scale", 1.0 / np.sqrt(dh)))
            orig_shape = q.shape
            seq_q = q.shape[-2]
            seq_kv = k.shape[-2]
            qr = q.reshape(seq_q, hq, dh).transpose(1, 0, 2)
            kr = k.reshape(seq_kv, hkv, dh).transpose(1, 0, 2)
            vr = v.reshape(seq_kv, hkv, dh).transpose(1, 0, 2)
            rep = hq // hkv
            out = np.zeros_like(qr)
            for h in range(hq):
                kvh = h // rep
                scores = (qr[h] @ kr[kvh].T) * scale
                if causal and seq_q == seq_kv:
                    mask = np.triu(np.ones((seq_q, seq_kv), dtype=bool), k=1)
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
            env[node.outputs[0]] = (x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)
        elif op == "ReLU":
            env[node.outputs[0]] = np.maximum(env[node.inputs[0]], 0.0).astype(np.float32)
        elif op == "LeakyReLU":
            x = env[node.inputs[0]]
            slope = float(node.attrs.get("negative_slope", 0.01))
            env[node.outputs[0]] = np.where(x >= 0.0, x, x * slope).astype(np.float32)
        elif op == "Sigmoid":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)
        elif op == "HardSwish":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)
        elif op == "Clamp":
            x = env[node.inputs[0]]
            lo = node.attrs.get("min", None)
            hi = node.attrs.get("max", None)
            env[node.outputs[0]] = np.clip(x, lo, hi).astype(np.float32)
        elif op == "Scale":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (x * float(node.attrs.get("factor", node.attrs.get("scale", 1.0)))).astype(np.float32)
        elif op == "AddConst":
            x = env[node.inputs[0]]
            env[node.outputs[0]] = (x + float(node.attrs.get("value", node.attrs.get("const", 0.0)))).astype(np.float32)
        elif op == "Abs":
            env[node.outputs[0]] = np.abs(env[node.inputs[0]]).astype(np.float32)
        elif op == "Neg":
            env[node.outputs[0]] = (-env[node.inputs[0]]).astype(np.float32)
        elif op == "Add":
            env[node.outputs[0]] = (env[node.inputs[0]] + env[node.inputs[1]]).astype(np.float32)
        elif op == "Sub":
            env[node.outputs[0]] = (env[node.inputs[0]] - env[node.inputs[1]]).astype(np.float32)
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
            act = g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))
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
        elif op == "Reshape":
            shape = tuple(int(d) for d in node.attrs["shape"])
            env[node.outputs[0]] = np.ascontiguousarray(env[node.inputs[0]].reshape(shape), dtype=np.float32)
        elif op == "Transpose":
            perm = tuple(int(a) for a in node.attrs["perm"])
            env[node.outputs[0]] = np.ascontiguousarray(np.transpose(env[node.inputs[0]], perm), dtype=np.float32)
        else:
            raise NotImplementedError(f"eval_quantized_graph_fast: unsupported op {op!r}")
    return env[graph.outputs[0]]


def eval_graph_fp32_fast(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    input_values: Dict[str, np.ndarray],
) -> np.ndarray:
    """Fast pure-FP32 golden reference evaluator for an ``ATGraph``."""
    return _eval_graph_core(
        graph=graph,
        params=params,
        quant_weights_cache=None,
        op_precision=None,
        input_values=input_values,
        spec=None,
        quantize=False,
        simulate_lofi_srca=False,
    )


def eval_quantized_graph_fast(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    quant_weights_cache: Dict[Tuple[str, str], np.ndarray],
    op_precision: Dict[str, Tuple[str, int]],
    input_values: Dict[str, np.ndarray],
    spec: TargetSpec,
) -> np.ndarray:
    """Fast SW-only Blackhole-quantized graph evaluator (BF16 activations + BFP2/BFP4/BFP8/BF16 weights)."""
    return _eval_graph_core(
        graph=graph,
        params=params,
        quant_weights_cache=quant_weights_cache,
        op_precision=op_precision,
        input_values=input_values,
        spec=spec,
        quantize=True,
        simulate_lofi_srca=False,
    )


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

    def layer_bytes(node: OpNode, fmt: str) -> int:
        w = params[node.params["weight"]]
        n_strips = spec.pad_n(w.shape[0]) // spec.compute.tile_dim
        return n_strips * _strip_bytes_for_format(spec, fmt, spec.pad_k(w.shape[1]))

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


@dataclass
class MixedQuantReport:
    """Report returned by M4 sensitivity-ranked ``auto_quantize_mixed_precision``."""

    precision_map: Dict[str, Tuple[str, int]]  # op_id -> (weight_format, fidelity)
    measured_pcc: float
    total_weight_bytes_bfp8: int
    total_weight_bytes_mixed: int
    dram_reduction_ratio: float
    extra_l1_pinned_layers: int
    target_pcc: float = 0.995
    max_abs_diff: float = 0.0
    pinned_layers_bfp8: int = 0
    pinned_layers_mixed: int = 0
    l1_budget_bytes: int = 0
    layer_sensitivity: Dict[str, float] = field(default_factory=dict)
    promotions: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True iff end-to-end quantized PCC meets or exceeds ``target_pcc``."""
        return self.measured_pcc >= self.target_pcc


def _node_weight_dims(node: OpNode, params: Dict[str, np.ndarray]) -> Tuple[int, int]:
    """Return effective ``(N, K)`` GEMM dimensions for a ``Linear`` or ``Conv2d`` weight."""
    w = params[node.params["weight"]]
    if node.op_type == "Conv2d" and w.ndim == 4:
        c_out, c_in_g, kh, kw = w.shape
        return int(c_out), int(c_in_g * kh * kw)
    return int(w.shape[0]), int(w.shape[1])


def _node_weight_bytes(node: OpNode, params: Dict[str, np.ndarray], spec: TargetSpec, fmt: str) -> int:
    n_log, k_log = _node_weight_dims(node, params)
    n_strips = spec.pad_n(n_log) // spec.compute.tile_dim
    return n_strips * _strip_bytes_for_format(spec, fmt, spec.pad_k(k_log))


def _find_boundary_quant_nodes(graph: ATGraph, quant_ids: Set[str]) -> Set[str]:
    """Identify input-boundary and output-boundary quantizable nodes purely from SSA edges."""
    if not quant_ids:
        return set()

    producer: Dict[str, str] = {}
    consumers: Dict[str, List[str]] = {}
    node_by_id: Dict[str, OpNode] = {}
    for n in graph.nodes:
        node_by_id[n.op_id] = n
        for out in n.outputs:
            producer[out] = n.op_id
        for inp in n.inputs:
            consumers.setdefault(inp, []).append(n.op_id)

    # First-layer detection: reachable from graph.inputs without crossing another quant node.
    has_upstream_quant: Dict[str, bool] = {}
    for n in graph.nodes:
        up = False
        for inp in n.inputs:
            p_oid = producer.get(inp)
            if p_oid is not None:
                if p_oid in quant_ids or has_upstream_quant.get(p_oid, False):
                    up = True
                    break
        has_upstream_quant[n.op_id] = up

    # Last-layer detection: reaches graph.outputs without crossing another downstream quant node.
    has_downstream_quant: Dict[str, bool] = {}
    for n in reversed(graph.nodes):
        dn = False
        for out in n.outputs:
            for c_oid in consumers.get(out, []):
                if c_oid in quant_ids or has_downstream_quant.get(c_oid, False):
                    dn = True
                    break
            if dn:
                break
        has_downstream_quant[n.op_id] = dn

    boundary: Set[str] = set()
    for oid in quant_ids:
        if not has_upstream_quant.get(oid, False) or not has_downstream_quant.get(oid, False):
            boundary.add(oid)
    return boundary


def _count_l1_pinned_layers(layer_sizes: List[int], budget_bytes: int) -> int:
    """Maximum count of layers fitting into ``budget_bytes`` (greedy smallest-first is optimal)."""
    if budget_bytes <= 0 or not layer_sizes:
        return 0
    used = 0
    pinned = 0
    for sz in sorted(layer_sizes):
        if used + sz <= budget_bytes:
            used += sz
            pinned += 1
        else:
            break
    return pinned


def _build_mixed_precision_ladder(
    allow_bfp2: bool,
    allow_bfp4: bool,
    allow_lofi: bool,
) -> List[Tuple[str, int]]:
    """Build strictly-increasing accuracy precision+fidelity ladder from allowed knobs."""
    ladder: List[Tuple[str, int]] = []
    if allow_bfp2:
        ladder.append(("BFP2", 1 if allow_lofi else 2))
    if allow_bfp4:
        ladder.append(("BFP4", 1 if allow_lofi else 2))
    if allow_lofi:
        ladder.append(("BFP8", 1))
    ladder.append(("BFP8", 2))
    ladder.append(("BF16", 2))
    return ladder


def _synthesize_calib_inputs(
    graph: ATGraph,
    num_samples: int,
    seed: int,
) -> List[Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    samples: List[Dict[str, np.ndarray]] = []
    for _ in range(max(1, num_samples)):
        feed: Dict[str, np.ndarray] = {}
        for inp_name in graph.inputs:
            td = graph.tensors[inp_name]
            feed[inp_name] = rng.standard_normal(td.shape).astype(np.float32)
        samples.append(feed)
    return samples


def auto_quantize_mixed_precision(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    target_pcc: float = 0.995,
    allow_bfp4: bool = True,
    allow_lofi: bool = True,
    allow_bfp2: bool = False,
    l1_budget_bytes: Optional[int] = None,
    calib_inputs: Optional[List[np.ndarray]] = None,
    golden_outputs: Optional[List[np.ndarray]] = None,
    num_calib_samples: int = 2,
    seed: int = 0,
) -> MixedQuantReport:
    """Model-agnostic sensitivity-ranked mixed-precision + fidelity auto-quantizer.

    Scores every ``Linear`` and ``Conv2d`` layer by ``weight_bytes * sensitivity``,
    starts wide projections aggressively at the lowest permitted rung (e.g.
    ``BFP4 LoFi`` or ``BFP2 LoFi``), evaluates end-to-end quantized PCC against
    FP32 golden outputs, and iteratively promotes the highest sensitivity-per-cost
    layers (``BFP4 LoFi -> BFP8 LoFi -> BFP8 HiFi2 -> BF16 HiFi2``) until
    ``measured_pcc >= target_pcc``, maximizing L1-pinning and DRAM reduction.
    """
    if l1_budget_bytes is None:
        per_tile_pin = int(
            spec.l1_layout_defaults.get("pin_bytes", spec.memory.l1_bytes_per_tile // 2)
        )
        eff_l1_budget = per_tile_pin * int(spec.grid.usable_tiles)
    else:
        eff_l1_budget = int(l1_budget_bytes)

    q_nodes = [
        n for n in graph.nodes if n.op_type in ("Linear", "Conv2d") and "weight" in n.params
    ]
    if not q_nodes:
        return MixedQuantReport(
            precision_map={},
            measured_pcc=1.0,
            total_weight_bytes_bfp8=0,
            total_weight_bytes_mixed=0,
            dram_reduction_ratio=1.0,
            extra_l1_pinned_layers=0,
            target_pcc=float(target_pcc),
            max_abs_diff=0.0,
            pinned_layers_bfp8=0,
            pinned_layers_mixed=0,
            l1_budget_bytes=eff_l1_budget,
            layer_sensitivity={},
            promotions=[],
        )

    # Prepare calibration input feeds and FP32 golden reference outputs.
    if calib_inputs is not None:
        feeds: List[Dict[str, np.ndarray]] = [
            {graph.inputs[0]: np.asarray(x, dtype=np.float32)} for x in calib_inputs
        ]
    else:
        feeds = _synthesize_calib_inputs(graph, num_samples=num_calib_samples, seed=seed)

    if golden_outputs is not None:
        goldens = [np.asarray(g, dtype=np.float32) for g in golden_outputs]
    else:
        goldens = [eval_graph_fp32_fast(graph, params, feed) for feed in feeds]

    ladder = _build_mixed_precision_ladder(
        allow_bfp2=allow_bfp2,
        allow_bfp4=allow_bfp4,
        allow_lofi=allow_lofi,
    )
    w_cache: Dict[Tuple[str, str], np.ndarray] = {}

    def eval_cfg(cfg: Dict[str, Tuple[str, int]]) -> Tuple[float, float]:
        pccs: List[float] = []
        diffs: List[float] = []
        for feed, gold in zip(feeds, goldens):
            got = _eval_graph_core(
                graph=graph,
                params=params,
                quant_weights_cache=w_cache,
                op_precision=cfg,
                input_values=feed,
                spec=spec,
                quantize=True,
                simulate_lofi_srca=True,
            )
            pccs.append(_pcc(got, gold))
            diffs.append(float(np.max(np.abs(got - gold))))
        return float(min(pccs)), float(max(diffs))

    bfp8_bytes_by_op: Dict[str, int] = {
        n.op_id: _node_weight_bytes(n, params, spec, "BFP8") for n in q_nodes
    }
    total_bfp8_bytes = sum(bfp8_bytes_by_op.values())
    median_bfp8_bytes = float(np.median(list(bfp8_bytes_by_op.values())))
    boundary_ids = _find_boundary_quant_nodes(graph, {n.op_id for n in q_nodes})

    # Per-layer empirical sensitivity: quantize one layer at a time to floor rung.
    floor_choice = ladder[0]
    ceil_choice = ladder[-1]
    single_layer_drop: Dict[str, float] = {}
    layer_sensitivity: Dict[str, float] = {}
    for n in q_nodes:
        probe_cfg = {m.op_id: ceil_choice for m in q_nodes}
        probe_cfg[n.op_id] = floor_choice
        pcc_i, _ = eval_cfg(probe_cfg)
        drop_i = max(1e-9, 1.0 - pcc_i)
        single_layer_drop[n.op_id] = drop_i
        layer_sensitivity[n.op_id] = float(bfp8_bytes_by_op[n.op_id]) * drop_i

    # Start aggressively at the lowest allowed rung across all quantizable layers.
    rung_idx: Dict[str, int] = {n.op_id: 0 for n in q_nodes}
    node_by_id = {n.op_id: n for n in q_nodes}

    def rungs_to_cfg(rungs: Dict[str, int]) -> Dict[str, Tuple[str, int]]:
        return {oid: ladder[r] for oid, r in rungs.items()}

    def cfg_layer_sizes(rungs: Dict[str, int]) -> List[int]:
        return [_node_weight_bytes(node_by_id[oid], params, spec, ladder[r][0]) for oid, r in rungs.items()]

    cur_pcc, cur_diff = eval_cfg(rungs_to_cfg(rung_idx))
    promotions: List[str] = []

    while cur_pcc < target_pcc:
        cur_pinned = _count_l1_pinned_layers(cfg_layer_sizes(rung_idx), eff_l1_budget)
        best_oid: Optional[str] = None
        best_score = -1.0
        best_pcc = cur_pcc
        best_diff = cur_diff

        for n in q_nodes:
            r = rung_idx[n.op_id]
            if r + 1 >= len(ladder):
                continue
            trial = dict(rung_idx)
            trial[n.op_id] = r + 1
            t_pcc, t_diff = eval_cfg(rungs_to_cfg(trial))
            gain = t_pcc - cur_pcc
            if gain <= 0.0:
                continue

            cur_fmt, cur_fid = ladder[r]
            nxt_fmt, nxt_fid = ladder[r + 1]
            cur_b = _node_weight_bytes(n, params, spec, cur_fmt)
            nxt_b = _node_weight_bytes(n, params, spec, nxt_fmt)
            delta_b = max(0, nxt_b - cur_b)
            delta_fid = max(0, nxt_fid - cur_fid)

            # Favor large PCC gains per relative byte & fidelity cost, prioritizing
            # boundary / compact projections and avoiding crossing the L1 pinning cliff.
            byte_cost = (float(delta_b) / max(1.0, float(total_bfp8_bytes))) + 0.015
            fid_cost = 1.0 + 0.35 * float(delta_fid)
            prior_boost = 1.0
            if n.op_id in boundary_ids:
                prior_boost *= 1.5
            if float(bfp8_bytes_by_op[n.op_id]) <= median_bfp8_bytes:
                prior_boost *= 1.25

            trial_pinned = _count_l1_pinned_layers(cfg_layer_sizes(trial), eff_l1_budget)
            l1_factor = 0.5 if trial_pinned < cur_pinned else 1.0

            score = (gain * prior_boost * l1_factor) / (byte_cost * fid_cost)
            if score > best_score:
                best_score = score
                best_oid = n.op_id
                best_pcc = t_pcc
                best_diff = t_diff

        if best_oid is None:
            # Fallback on flat single-step plateau: promote highest-sensitivity remaining layer.
            remaining = [n.op_id for n in q_nodes if rung_idx[n.op_id] + 1 < len(ladder)]
            if not remaining:
                break
            best_oid = max(
                remaining,
                key=lambda oid: (
                    single_layer_drop[oid] * (1.5 if oid in boundary_ids else 1.0)
                    / max(1.0, float(bfp8_bytes_by_op[oid])),
                    -rung_idx[oid],
                ),
            )
            rung_idx[best_oid] += 1
            cur_pcc, cur_diff = eval_cfg(rungs_to_cfg(rung_idx))
            promotions.append(f"{best_oid}->{ladder[rung_idx[best_oid]]} (pcc={cur_pcc:.6f})")
        else:
            rung_idx[best_oid] += 1
            cur_pcc, cur_diff = best_pcc, best_diff
            promotions.append(f"{best_oid}->{ladder[rung_idx[best_oid]]} (pcc={cur_pcc:.6f})")

    final_map = rungs_to_cfg(rung_idx)
    mixed_sizes = cfg_layer_sizes(rung_idx)
    bfp8_sizes = [bfp8_bytes_by_op[n.op_id] for n in q_nodes]
    total_mixed_bytes = sum(mixed_sizes)

    pinned_bfp8 = _count_l1_pinned_layers(bfp8_sizes, eff_l1_budget)
    pinned_mixed = _count_l1_pinned_layers(mixed_sizes, eff_l1_budget)
    dram_ratio = (
        float(total_bfp8_bytes) / float(total_mixed_bytes)
        if total_mixed_bytes > 0
        else 1.0
    )

    return MixedQuantReport(
        precision_map=final_map,
        measured_pcc=cur_pcc,
        total_weight_bytes_bfp8=total_bfp8_bytes,
        total_weight_bytes_mixed=total_mixed_bytes,
        dram_reduction_ratio=dram_ratio,
        extra_l1_pinned_layers=pinned_mixed - pinned_bfp8,
        target_pcc=float(target_pcc),
        max_abs_diff=cur_diff,
        pinned_layers_bfp8=pinned_bfp8,
        pinned_layers_mixed=pinned_mixed,
        l1_budget_bytes=eff_l1_budget,
        layer_sensitivity=layer_sensitivity,
        promotions=promotions,
    )


def apply_precision_hints(graph: ATGraph, op_precision: Dict[str, Tuple[str, int]]) -> None:
    """Stamp auto-quantized (format, fidelity) choices directly onto ATGraph nodes."""
    for n in graph.nodes:
        if n.op_id in op_precision:
            fmt, fid = op_precision[n.op_id]
            n.precision_hint = fmt
            n.attrs["fidelity_hint"] = fid
