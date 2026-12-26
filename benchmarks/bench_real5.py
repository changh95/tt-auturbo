#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full-scale on-chip E2E Blackhole p150b benchmark suite for all 5 real production models.

Measures ALL 12 unmodified full-resolution production stages across ALL 5 models in
``benchmarks/real_models.py`` head-to-head on one Tenstorrent Blackhole p150b chip
(120 Tensix tiles @ 1.35 GHz, batch=1, identical deterministic weights & inputs):

  1. ``real_yolox_s_640``     — YOLOX-S 640x640 (8.97M, 26.69 GF, 1 stage)
  2. ``real_meteor2_8cam``    — METEOR 2 8x1152x648 + 400x250 BEV (19.53M, 1.432 TF, 2 stages)
  3. ``real_bevformer_small`` — BEVFormer-Small 6x1280x736 + 150x150 BEV + DETR (59.41M, 1.943 TF, 2 stages)
  4. ``real_pi05_3b``         — Pi-0.5 3.617B (2x27L SigLIP + 18L PaliGemma-2B + 10x18L AdaRMS, 3.809 TF, 3 stages)
  5. ``real_groot_n17_3b``    — GR00T-N1.7-3B (4x24L Qwen3-VL + 16L Qwen3-2B + 4L VLA + 4x32L DiT, 2.900 TF, 4 stages)

Usage:
    # tt-nn Traced baseline on Blackhole p150b (requires source tt-env.sh + devrun)
    python benchmarks/bench_real5.py --stack ttnn --iters 10 --json-out /dev/shm/auturbo_real5/ttnn_real5.json

    # tt-auturbo compile-only (CPU)
    python benchmarks/bench_real5.py --stack auturbo --mode compile --out /dev/shm/auturbo_real5

    # tt-auturbo on Blackhole p150b silicon (research-venv + devrun, reset card between stacks)
    python benchmarks/bench_real5.py --stack auturbo --mode device --precision bfp8_hifi2 --iters 10 \\
        --out /dev/shm/auturbo_real5 --json-out /dev/shm/auturbo_real5/auturbo_real5_bfp8.json

    # Merge JSON results into a head-to-head Markdown table
    python benchmarks/bench_real5.py --merge /dev/shm/auturbo_real5/ttnn_real5.json \\
        /dev/shm/auturbo_real5/auturbo_real5_bfp8.json /dev/shm/auturbo_real5/auturbo_real5_bfp4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_real_models import (
    _fold_conv_bn_fp32,
    _import_ttnn,
    _precision_to_auturbo,
    _ttnn_prep_conv2d,
    _ttnn_run_conv,
    _ttnn_run_max_pool2d,
    _ttnn_run_upsample_nearest,
    _ttnn_to_vec,
    _ttnn_to_weight,
    parse_auturbo_stdout,
    parse_stackcheck_file,
    run_ttnn_real_suite,
)
from benchmarks.models import compute_pcc, count_params, to_device_layout
from benchmarks.real_models import (
    REAL5_ORDER,
    REAL_MODELS,
    RealModelSpec,
    RealStageSpec,
    load_bevformer_metadata,
    load_groot_n17_metadata,
    load_meteor2_metadata,
    load_pi05_metadata,
)

DEFAULT_SEED: int = 2026


# =============================================================================
# Shared Deterministic Initialization for All 12 Real Production Stages
# =============================================================================


def _make_rope_table_np(seq: int, dim: int, full_dim: bool, theta: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate exact finite trigonometric RoPE (cos, sin) tables."""
    head_dim = dim if full_dim else (dim * 2)
    pos = np.arange(seq, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    ang = pos * inv_freq[None, :]
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    if full_dim:
        c = np.concatenate([c, c], axis=-1)
        s = np.concatenate([s, s], axis=-1)
    return c, s


def init_real_stage_deterministic(
    stage: RealStageSpec,
    seed: int = DEFAULT_SEED,
) -> Tuple[nn.Module, Tuple[torch.Tensor, ...]]:
    """Instantiate one real production stage with finite, deterministic weights & inputs.

    Replaces any ``torch.empty(...)`` parameters/buffers (originally allocated for
    meta-device tracing in ``benchmarks/real_models.py``) with clean deterministic
    values (valid trigonometric RoPE tables, well-conditioned norm weights, small
    Gaussian weights) identically for both ``tt-auturbo`` and ``tt-nn`` Traced.
    """
    torch.manual_seed(seed)
    mod = stage.builder().eval()

    # Deterministically initialize all uninitialized torch.empty() parameters/buffers
    # (never depend on raw uninitialized heap memory contents!).
    empty_param_tokens = (
        "embed", "query_embedding", "pos_interp", "position_embedding",
        "conv2.weight", "conv2.bias",
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 17)
    with torch.no_grad():
        for name, param in mod.named_parameters():
            lname = name.lower()
            if any(k in lname for k in ("ln_weight", "final_norm_weight")):
                # Gemma-style (weight + 1.0) RMSNorm
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
            elif any(k in lname for k in ("input_ln", "post_ln", "q_norm", "k_norm")):
                # Qwen3-style weight * rms
                param.copy_(1.0 + torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
            elif (
                any(k in lname for k in empty_param_tokens)
                or not torch.isfinite(param).all()
                or float(param.abs().max()) > 50.0
                or float(param.abs().max()) == 0.0
            ):
                if "bias" in lname:
                    param.zero_()
                elif param.ndim == 1 and "norm" in lname:
                    param.fill_(1.0)
                else:
                    scale = 1.0 / math.sqrt(max(1, param.shape[-1])) if param.ndim >= 2 else 0.02
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * min(0.05, scale))

        for name, buf in mod.named_buffers():
            lname = name.lower()
            if lname.endswith("cos") or lname.endswith(".cos"):
                seq = int(buf.shape[-2])
                dim = int(buf.shape[-1])
                full_dim = dim >= 64 and ("groot" in stage.stage_name)
                c_np, _ = _make_rope_table_np(seq, dim, full_dim=full_dim)
                buf.copy_(torch.from_numpy(c_np).reshape(buf.shape).to(buf.dtype))
            elif lname.endswith("sin") or lname.endswith(".sin"):
                seq = int(buf.shape[-2])
                dim = int(buf.shape[-1])
                full_dim = dim >= 64 and ("groot" in stage.stage_name)
                _, s_np = _make_rope_table_np(seq, dim, full_dim=full_dim)
                buf.copy_(torch.from_numpy(s_np).reshape(buf.shape).to(buf.dtype))
            elif "pos_interp" in lname or "kin_p" in lname or "path_" in lname:
                buf.copy_(torch.randn(buf.shape, generator=gen, dtype=buf.dtype) * 0.05)
            elif not torch.isfinite(buf).all() or float(buf.abs().max()) > 50.0:
                buf.copy_(torch.randn(buf.shape, generator=gen, dtype=buf.dtype) * 0.05)

    # Generate realistic, well-conditioned inputs for each stage.
    in_gen = torch.Generator(device="cpu")
    in_gen.manual_seed(seed + 101)
    dtypes = stage.input_dtypes or ("float32",) * len(stage.input_shapes)
    inputs: List[torch.Tensor] = []
    for idx, (shape, dt_name) in enumerate(zip(stage.input_shapes, dtypes)):
        dt = getattr(torch, dt_name)
        if stage.stage_name == "bevformer_transformer" and idx in (3, 4):
            # Reference coordinates in [0.1, 0.9] for valid bilinear grid_sample
            t = torch.rand(shape, generator=in_gen, dtype=dt) * 0.8 + 0.1
        elif stage.stage_name == "bevformer_transformer" and idx == 5:
            # Normalized camera visibility mask in [0, 1]
            t = torch.full(shape, 1.0 / max(1, shape[0]), dtype=dt)
        else:
            t = torch.randn(shape, generator=in_gen, dtype=dt) * 0.1
        inputs.append(t)

    return mod, tuple(inputs)


def _flatten_outputs_fp32(raw_out: Any) -> Tuple[List[np.ndarray], np.ndarray]:
    """Convert single or tuple PyTorch outputs into a list of FP32 arrays and one concatenated vector."""
    if isinstance(raw_out, (tuple, list)):
        arrs = [t.detach().cpu().numpy().astype(np.float32) for t in raw_out]
    else:
        arrs = [raw_out.detach().cpu().numpy().astype(np.float32)]
    flat = np.concatenate([np.ascontiguousarray(a).ravel() for a in arrs]).astype(np.float32)
    return arrs, flat


def _compute_outputs_pcc(got_list: Sequence[np.ndarray], ref_list: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Compute global PCC and max_abs_diff over a list of output tensors."""
    g_flat = np.concatenate([np.ascontiguousarray(a, dtype=np.float32).ravel() for a in got_list])
    r_flat = np.concatenate([np.ascontiguousarray(a, dtype=np.float32).ravel() for a in ref_list])
    pcc = compute_pcc(g_flat, r_flat)
    max_abs = float(np.max(np.abs(g_flat - r_flat)))
    return pcc, max_abs


# =============================================================================
# Stack 1: tt-nn Traced Runners for All 12 Real Production Stages
# =============================================================================


def _ttnn_compute_config(ttnn: Any, device: Any, precision: str) -> Tuple[Any, Any]:
    """Return ``(weights_dtype, compute_kernel_config)`` matching tt-nn Traced protocol."""
    if precision == "bfp4_lofi":
        weights_dtype = ttnn.bfloat4_b
        fidelity = ttnn.MathFidelity.LoFi
    else:
        weights_dtype = ttnn.bfloat8_b
        fidelity = ttnn.MathFidelity.HiFi2
    ccfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    return weights_dtype, ccfg


def _ttnn_prep_linear(ttnn: Any, lin: nn.Linear, device: Any, weights_dtype: Any) -> Dict[str, Any]:
    w = _ttnn_to_weight(ttnn, lin.weight.detach().cpu().numpy(), device, weights_dtype)
    b = _ttnn_to_vec(ttnn, lin.bias.detach().cpu().numpy(), device) if lin.bias is not None else None
    return {"w": w, "b": b}


def _ttnn_run_linear(ttnn: Any, x: Any, d: Dict[str, Any], ccfg: Any, act: Optional[str] = None) -> Any:
    y = ttnn.linear(x, d["w"], bias=d["b"], compute_kernel_config=ccfg)
    if act == "gelu_tanh":
        return ttnn.gelu(y, fast_and_approximate_mode=True)
    if act == "gelu":
        return ttnn.gelu(y, fast_and_approximate_mode=False)
    if act == "silu":
        return ttnn.silu(y)
    if act == "relu":
        return ttnn.relu(y)
    return y


def _ttnn_prep_ln(ttnn: Any, ln: nn.LayerNorm, device: Any) -> Dict[str, Any]:
    w = _ttnn_to_vec(ttnn, ln.weight.detach().cpu().numpy(), device) if ln.weight is not None else None
    b = _ttnn_to_vec(ttnn, ln.bias.detach().cpu().numpy(), device) if ln.bias is not None else None
    return {"w": w, "b": b, "eps": float(ln.eps)}


def _ttnn_run_ln(ttnn: Any, x: Any, d: Dict[str, Any], ccfg: Any) -> Any:
    return ttnn.layer_norm(x, epsilon=d["eps"], weight=d["w"], bias=d["b"], compute_kernel_config=ccfg)


def _ttnn_prep_conv_general(
    ttnn: Any,
    conv: nn.Conv2d,
    h_in: int,
    w_in: int,
    device: Any,
    ccfg: Any,
    weights_dtype: Any,
) -> Dict[str, Any]:
    """Prepare general Conv2d (supporting arbitrary kernel/stride/padding/dilation) for tt-nn."""
    w_np = conv.weight.detach().cpu().numpy().astype(np.float32)
    b_np = conv.bias.detach().cpu().numpy().astype(np.float32) if conv.bias is not None else None
    c_out, c_in, kh, kw = w_np.shape
    sh, sw = conv.stride if isinstance(conv.stride, tuple) else (conv.stride, conv.stride)
    ph, pw = conv.padding if isinstance(conv.padding, tuple) else (conv.padding, conv.padding)
    dh, dw = conv.dilation if isinstance(conv.dilation, tuple) else (conv.dilation, conv.dilation)
    h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0 and dh == 1 and dw == 1:
        return {
            "kind": "1x1",
            "w": _ttnn_to_weight(ttnn, w_np.reshape(c_out, c_in), device, weights_dtype),
            "b": _ttnn_to_vec(ttnn, b_np, device) if b_np is not None else None,
            "h_in": h_in, "w_in": w_in, "h_out": h_out, "w_out": w_out,
            "c_in": c_in, "c_out": c_out,
        }
    w_t = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_np)), dtype=ttnn.bfloat16)
    b_t = (
        ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(b_np.reshape(1, 1, 1, c_out))), dtype=ttnn.bfloat16)
        if b_np is not None
        else None
    )
    return {
        "kind": "conv2d",
        "w": w_t, "b": b_t,
        "h_in": h_in, "w_in": w_in, "h_out": h_out, "w_out": w_out,
        "c_in": c_in, "c_out": c_out,
        "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": ph, "pw": pw, "dh": dh, "dw": dw,
        "conv_cfg": ttnn.Conv2dConfig(weights_dtype=weights_dtype),
        "prepared": False,
    }


def _ttnn_run_conv_general(
    ttnn: Any,
    x_tile: Any,
    lyr: Dict[str, Any],
    device: Any,
    ccfg: Any,
    act: str = "none",
    input_is_4d_rm: bool = False,
) -> Any:
    if lyr["kind"] == "1x1":
        y = ttnn.linear(x_tile, lyr["w"], bias=lyr["b"], compute_kernel_config=ccfg)
    else:
        if input_is_4d_rm:
            x_4d = x_tile
        else:
            x_rm = ttnn.to_layout(x_tile, ttnn.ROW_MAJOR_LAYOUT)
            x_4d = ttnn.reshape(x_rm, (1, lyr["h_in"], lyr["w_in"], lyr["c_in"]))
        res = ttnn.conv2d(
            input_tensor=x_4d,
            weight_tensor=lyr["w"],
            bias_tensor=lyr["b"],
            device=device,
            in_channels=lyr["c_in"],
            out_channels=lyr["c_out"],
            batch_size=1,
            input_height=lyr["h_in"],
            input_width=lyr["w_in"],
            kernel_size=(lyr["kh"], lyr["kw"]),
            stride=(lyr["sh"], lyr["sw"]),
            padding=(lyr["ph"], lyr["pw"]),
            dilation=(lyr["dh"], lyr["dw"]),
            conv_config=lyr["conv_cfg"],
            compute_config=ccfg,
            return_weights_and_bias=not lyr["prepared"],
        )
        if not lyr["prepared"]:
            y_out, (w_dev, b_dev) = res
            lyr["w"] = w_dev
            lyr["b"] = b_dev
            lyr["prepared"] = True
        else:
            y_out = res
        y = ttnn.to_layout(y_out, ttnn.TILE_LAYOUT)
        if tuple(y.shape) != (1, 1, lyr["h_out"] * lyr["w_out"], lyr["c_out"]):
            y = ttnn.reshape(y, (1, 1, lyr["h_out"] * lyr["w_out"], lyr["c_out"]))
    if act == "relu":
        return ttnn.relu(y)
    if act == "silu":
        return ttnn.silu(y)
    return y


def _ttnn_sdpa(
    ttnn: Any,
    q: Any,
    k: Any,
    v: Any,
    is_causal: bool,
    scale: float,
    ccfg: Any,
) -> Any:
    """Execute ``ttnn.transformer.scaled_dot_product_attention`` (falling back to matmul+softmax when head_dim % 32 != 0)."""
    nq = int(q.shape[1])
    nkv = int(k.shape[1])
    hd = int(q.shape[-1])
    if nkv != nq:
        rep = nq // nkv
        k = ttnn.repeat_interleave(k, rep, dim=1)
        v = ttnn.repeat_interleave(v, rep, dim=1)
    if hd % 32 != 0:
        scores = ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=ccfg)
        scores = ttnn.mul(scores, scale)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ccfg)
        return ttnn.matmul(probs, v, compute_kernel_config=ccfg)
    return ttnn.transformer.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, scale=scale, compute_kernel_config=ccfg
    )


def _ttnn_apply_rope_half_split(ttnn: Any, x4: Any, cos_t: Any, sin_t: Any, head_dim: int) -> Any:
    """Apply Gemma/PaliGemma half-split RoPE on ``[1, H, S, dh]``."""
    half = head_dim // 2
    b, h, s, _ = [int(d) for d in x4.shape]
    x1 = ttnn.slice(x4, [0, 0, 0, 0], [b, h, s, half])
    x2 = ttnn.slice(x4, [0, 0, 0, half], [b, h, s, head_dim])
    y1 = ttnn.sub(ttnn.mul(x1, cos_t), ttnn.mul(x2, sin_t))
    y2 = ttnn.add(ttnn.mul(x1, sin_t), ttnn.mul(x2, cos_t))
    return ttnn.concat([y1, y2], dim=3)


def _ttnn_apply_rope_rotate_half(ttnn: Any, x4: Any, cos_t: Any, sin_t: Any, head_dim: int) -> Any:
    """Apply Qwen3/LLaMA rotate_half RoPE on ``[1, H, S, dh]``."""
    half = head_dim // 2
    b, h, s, _ = [int(d) for d in x4.shape]
    x1 = ttnn.slice(x4, [0, 0, 0, 0], [b, h, s, half])
    x2 = ttnn.slice(x4, [0, 0, 0, half], [b, h, s, head_dim])
    rot = ttnn.concat([ttnn.neg(x2), x1], dim=3)
    return ttnn.add(ttnn.mul(x4, cos_t), ttnn.mul(rot, sin_t))


def _ttnn_benchmark_traced(
    ttnn: Any,
    device: Any,
    dev_inputs: List[Any],
    host_upload_fn: Callable[[], List[Any]],
    forward_fn: Callable[[List[Any]], List[Any]],
    readback_fn: Callable[[List[Any]], List[np.ndarray]],
    ref_outputs: List[np.ndarray],
    iters: int,
    warmup: int = 3,
    allow_trace: bool = True,
) -> Dict[str, Any]:
    """Warm up, capture tt-nn trace (falling back to eager if an op is non-traceable), and time Dev & E2E."""
    # First eager warmup prepares any conv2d weights on device.
    outs_warm = forward_fn(dev_inputs)
    ttnn.synchronize_device(device)
    got_np = readback_fn(outs_warm)
    pcc, max_abs = _compute_outputs_pcc(got_np, ref_outputs)

    traced = False
    tid = None
    traced_outs: Optional[List[Any]] = None
    if allow_trace:
        try:
            # Second eager warmup ensures all cached program binaries exist before trace capture.
            _ = forward_fn(dev_inputs)
            ttnn.synchronize_device(device)
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            traced_outs = forward_fn(dev_inputs)
            ttnn.end_trace_capture(device, tid, cq_id=0)
            ttnn.synchronize_device(device)
            traced = True
        except Exception as exc:
            print(f"    [tt-nn] trace capture fallback to eager: {type(exc).__name__}: {exc}")
            traced = False

    # Warmup timed loops
    for _ in range(warmup):
        if traced:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        else:
            _ = forward_fn(dev_inputs)
    ttnn.synchronize_device(device)

    # Device-only latency (warm loop)
    t0 = time.perf_counter()
    for _ in range(iters):
        if traced:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        else:
            _ = forward_fn(dev_inputs)
    ttnn.synchronize_device(device)
    dev_ms = (time.perf_counter() - t0) * 1e3 / float(iters)

    # Full E2E wall-clock latency (host upload -> device execute -> host download)
    e2e_samples: List[float] = []
    for _ in range(iters):
        te0 = time.perf_counter()
        host_inps = host_upload_fn()
        for h_t, d_t in zip(host_inps, dev_inputs):
            ttnn.copy_host_to_device_tensor(h_t, d_t)
        if traced:
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            assert traced_outs is not None
            cur_outs = traced_outs
        else:
            cur_outs = forward_fn(dev_inputs)
        _ = readback_fn(cur_outs)
        e2e_samples.append((time.perf_counter() - te0) * 1e3)

    if traced and tid is not None:
        ttnn.release_trace(device, tid)

    e2e_mean = float(sum(e2e_samples) / len(e2e_samples))
    e2e_med = float(statistics.median(e2e_samples))
    return {
        "traced": traced,
        "dev_ms": round(dev_ms, 3),
        "e2e_mean_ms": round(e2e_mean, 3),
        "e2e_median_ms": round(e2e_med, 3),
        "pcc": round(pcc, 6),
        "max_abs_diff": float(f"{max_abs:.6e}"),
    }


def _ttnn_run_pi05_vision(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    # Pad 3-channel input conv to 16 channels for ttnn.conv2d RM alignment.
    w_patch = mod.patch_embed.weight.detach().cpu().numpy().astype(np.float32)
    b_patch = mod.patch_embed.bias.detach().cpu().numpy().astype(np.float32) if mod.patch_embed.bias is not None else None
    w_pad = np.zeros((w_patch.shape[0], 16, w_patch.shape[2], w_patch.shape[3]), dtype=np.float32)
    w_pad[:, :3, :, :] = w_patch
    conv_tmp = nn.Conv2d(16, w_patch.shape[0], kernel_size=mod.patch_embed.kernel_size, stride=mod.patch_embed.stride, bias=(b_patch is not None))
    with torch.no_grad():
        conv_tmp.weight.copy_(torch.from_numpy(w_pad))
        if b_patch is not None and conv_tmp.bias is not None:
            conv_tmp.bias.copy_(torch.from_numpy(b_patch))
    patch_conv = _ttnn_prep_conv_general(ttnn, conv_tmp, 224, 224, device, ccfg, weights_dtype)
    pos_embed = ttnn.from_torch(
        mod.pos_embed.detach().cpu().float().reshape(1, 1, 256, 1152),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
    )
    blks = []
    for b in mod.blocks:
        blks.append({
            "nh": b.num_heads, "hd": b.head_dim,
            "ln1": _ttnn_prep_ln(ttnn, b.ln1, device),
            "q": _ttnn_prep_linear(ttnn, b.q_proj, device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, b.k_proj, device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, b.v_proj, device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, b.out_proj, device, weights_dtype),
            "ln2": _ttnn_prep_ln(ttnn, b.ln2, device),
            "fc1": _ttnn_prep_linear(ttnn, b.fc1, device, weights_dtype),
            "fc2": _ttnn_prep_linear(ttnn, b.fc2, device, weights_dtype),
        })
    post_ln = _ttnn_prep_ln(ttnn, mod.post_layernorm, device)
    mm_proj = _ttnn_prep_linear(ttnn, mod.mm_projector, device, weights_dtype)

    x_nhwc = torch.zeros((1, 224, 224, 16), dtype=torch.float32)
    x_nhwc[:, :, :, :3] = inputs[0].permute(0, 2, 3, 1).contiguous()
    dev_in = ttnn.from_torch(x_nhwc, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x_nhwc, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)]

    def fwd(in_list: List[Any]) -> List[Any]:
        x = _ttnn_run_conv_general(ttnn, in_list[0], patch_conv, device, ccfg, input_is_4d_rm=True)
        x = ttnn.add(x, pos_embed)
        for blk in blks:
            nh, hd = blk["nh"], blk["hd"]
            h = _ttnn_run_ln(ttnn, x, blk["ln1"], ccfg)
            q = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["q"], ccfg), (1, 256, nh, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["k"], ccfg), (1, 256, nh, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["v"], ccfg), (1, 256, nh, hd)), (0, 2, 1, 3))
            a = _ttnn_sdpa(ttnn, q, k, v, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, 256, nh * hd))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["o"], ccfg))
            m = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_ln(ttnn, x, blk["ln2"], ccfg), blk["fc1"], ccfg, "gelu_tanh"), blk["fc2"], ccfg)
            x = ttnn.add(x, m)
        y = _ttnn_run_linear(ttnn, _ttnn_run_ln(ttnn, x, post_ln, ccfg), mm_proj, ccfg)
        return [y]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [ttnn.to_torch(outs[0]).float().reshape(1, 256, 2048).numpy()]

    return _ttnn_benchmark_traced(ttnn, device, [dev_in], host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_pi05_prefix(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    seq = int(inputs[0].shape[1])
    cos_t = ttnn.from_torch(mod.cos.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sin_t = ttnn.from_torch(mod.sin.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    eps = float(mod.eps)
    blks = []
    for b in mod.blocks:
        blks.append({
            "nq": b.num_heads, "nkv": b.num_kv_heads, "hd": b.head_dim,
            "ln1": _ttnn_to_vec(ttnn, b.input_ln_weight.detach().cpu().numpy() + 1.0, device),
            "ln2": _ttnn_to_vec(ttnn, b.post_ln_weight.detach().cpu().numpy() + 1.0, device),
            "q": _ttnn_prep_linear(ttnn, b.q_proj, device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, b.k_proj, device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, b.v_proj, device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, b.o_proj, device, weights_dtype),
            "gate": _ttnn_prep_linear(ttnn, b.gate_proj, device, weights_dtype),
            "up": _ttnn_prep_linear(ttnn, b.up_proj, device, weights_dtype),
            "down": _ttnn_prep_linear(ttnn, b.down_proj, device, weights_dtype),
        })
    final_ln = _ttnn_to_vec(ttnn, mod.final_norm_weight.detach().cpu().numpy() + 1.0, device)

    x4 = inputs[0].reshape(1, 1, seq, -1).contiguous()
    dev_in = ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)]

    def fwd(in_list: List[Any]) -> List[Any]:
        x = in_list[0]
        ks, vs = [], []
        for blk in blks:
            nq, nkv, hd = blk["nq"], blk["nkv"], blk["hd"]
            n1 = ttnn.rms_norm(x, epsilon=eps, weight=blk["ln1"], compute_kernel_config=ccfg)
            q = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["q"], ccfg), (1, seq, nq, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["k"], ccfg), (1, seq, nkv, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["v"], ccfg), (1, seq, nkv, hd)), (0, 2, 1, 3))
            q = _ttnn_apply_rope_half_split(ttnn, q, cos_t, sin_t, hd)
            k = _ttnn_apply_rope_half_split(ttnn, k, cos_t, sin_t, hd)
            ks.append(k)
            vs.append(v)
            a = _ttnn_sdpa(ttnn, q, k, v, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, seq, nq * hd))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["o"], ccfg))
            n2 = ttnn.rms_norm(x, epsilon=eps, weight=blk["ln2"], compute_kernel_config=ccfg)
            g = _ttnn_run_linear(ttnn, n2, blk["gate"], ccfg, "gelu_tanh")
            u = _ttnn_run_linear(ttnn, n2, blk["up"], ccfg)
            x = ttnn.add(x, _ttnn_run_linear(ttnn, ttnn.mul(g, u), blk["down"], ccfg))
        x = ttnn.rms_norm(x, epsilon=eps, weight=final_ln, compute_kernel_config=ccfg)
        return [x, ttnn.concat(ks, dim=0), ttnn.concat(vs, dim=0)]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [
            ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy(),
            ttnn.to_torch(outs[1]).float().reshape(ref_outs[1].shape).numpy(),
            ttnn.to_torch(outs[2]).float().reshape(ref_outs[2].shape).numpy(),
        ]

    return _ttnn_benchmark_traced(ttnn, device, [dev_in], host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_pi05_expert(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    seq = int(inputs[0].shape[1])
    eps = float(mod.eps)
    cos_t = ttnn.from_torch(mod.cos.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sin_t = ttnn.from_torch(mod.sin.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    act_in = _ttnn_prep_linear(ttnn, mod.action_in_proj, device, weights_dtype)
    t_in = _ttnn_prep_linear(ttnn, mod.time_mlp_in, device, weights_dtype)
    t_out = _ttnn_prep_linear(ttnn, mod.time_mlp_out, device, weights_dtype)
    blks = []
    for b in mod.blocks:
        blks.append({
            "nq": b.num_heads, "nkv": b.num_kv_heads, "hd": b.head_dim,
            "w": b.q_proj.in_features,
            "in_adarms": _ttnn_prep_linear(ttnn, b.input_ln_dense, device, weights_dtype),
            "post_adarms": _ttnn_prep_linear(ttnn, b.post_ln_dense, device, weights_dtype),
            "q": _ttnn_prep_linear(ttnn, b.q_proj, device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, b.k_proj, device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, b.v_proj, device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, b.o_proj, device, weights_dtype),
            "gate": _ttnn_prep_linear(ttnn, b.gate_proj, device, weights_dtype),
            "up": _ttnn_prep_linear(ttnn, b.up_proj, device, weights_dtype),
            "down": _ttnn_prep_linear(ttnn, b.down_proj, device, weights_dtype),
        })
    fin_adarms = _ttnn_prep_linear(ttnn, mod.final_norm_dense, device, weights_dtype)
    act_out = _ttnn_prep_linear(ttnn, mod.action_out_proj, device, weights_dtype)

    # Prefix KV stays device-resident across the 10 denoising steps (mirrors real serving!).
    pk_list = [
        ttnn.from_torch(inputs[2][i : i + 1].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for i in range(len(blks))
    ]
    pv_list = [
        ttnn.from_torch(inputs[3][i : i + 1].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for i in range(len(blks))
    ]
    a0_4 = inputs[0].reshape(1, 1, seq, -1).contiguous()
    te_4 = inputs[1].reshape(1, 1, 1, -1).contiguous()
    dev_in = [
        ttnn.from_torch(a0_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(te_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
    ]

    def host_up() -> List[Any]:
        return [
            ttnn.from_torch(a0_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(te_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        ]

    def _adarms(x: Any, dense: Dict[str, Any], cond: Any, wdim: int) -> Tuple[Any, Any]:
        normed = ttnn.rms_norm(x, epsilon=eps, compute_kernel_config=ccfg)
        ssg = _ttnn_run_linear(ttnn, cond, dense, ccfg)
        sc = ttnn.slice(ssg, [0, 0, 0, 0], [1, 1, 1, wdim])
        sh = ttnn.slice(ssg, [0, 0, 0, wdim], [1, 1, 1, 2 * wdim])
        ga = ttnn.slice(ssg, [0, 0, 0, 2 * wdim], [1, 1, 1, 3 * wdim])
        return ttnn.add(ttnn.mul(normed, ttnn.add(sc, 1.0)), sh), ga

    def fwd(in_list: List[Any]) -> List[Any]:
        cond = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, in_list[1], t_in, ccfg, "silu"), t_out, ccfg, "silu")
        x = _ttnn_run_linear(ttnn, in_list[0], act_in, ccfg)
        for i, blk in enumerate(blks):
            nq, nkv, hd, wd = blk["nq"], blk["nkv"], blk["hd"], blk["w"]
            n1, g1 = _adarms(x, blk["in_adarms"], cond, wd)
            q = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["q"], ccfg), (1, seq, nq, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["k"], ccfg), (1, seq, nkv, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, n1, blk["v"], ccfg), (1, seq, nkv, hd)), (0, 2, 1, 3))
            q = _ttnn_apply_rope_half_split(ttnn, q, cos_t, sin_t, hd)
            k = _ttnn_apply_rope_half_split(ttnn, k, cos_t, sin_t, hd)
            k_all = ttnn.concat([pk_list[i], k], dim=2)
            v_all = ttnn.concat([pv_list[i], v], dim=2)
            a = _ttnn_sdpa(ttnn, q, k_all, v_all, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, seq, nq * hd))
            x = ttnn.add(x, ttnn.mul(_ttnn_run_linear(ttnn, a, blk["o"], ccfg), g1))
            n2, g2 = _adarms(x, blk["post_adarms"], cond, wd)
            g = _ttnn_run_linear(ttnn, n2, blk["gate"], ccfg, "gelu_tanh")
            u = _ttnn_run_linear(ttnn, n2, blk["up"], ccfg)
            x = ttnn.add(x, ttnn.mul(_ttnn_run_linear(ttnn, ttnn.mul(g, u), blk["down"], ccfg), g2))
        xf, _ = _adarms(x, fin_adarms, cond, blks[0]["w"])
        return [_ttnn_run_linear(ttnn, xf, act_out, ccfg)]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy()]

    return _ttnn_benchmark_traced(ttnn, device, dev_in, host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_groot_vision(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    seq = int(inputs[0].shape[0])
    patch_lin = _ttnn_prep_linear(ttnn, mod.patch_embed, device, weights_dtype)
    pos_t = ttnn.from_torch(mod.pos_interp.detach().cpu().float().reshape(1, 1, seq, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cos_t = ttnn.from_torch(mod.cos.detach().cpu().float().reshape(1, 1, seq, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sin_t = ttnn.from_torch(mod.sin.detach().cpu().float().reshape(1, 1, seq, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    blks = []
    for b in mod.blocks:
        blks.append({
            "nh": b.num_heads, "hd": b.head_dim,
            "n1": _ttnn_prep_ln(ttnn, b.norm1, device),
            "qkv": _ttnn_prep_linear(ttnn, b.qkv, device, weights_dtype),
            "proj": _ttnn_prep_linear(ttnn, b.proj, device, weights_dtype),
            "n2": _ttnn_prep_ln(ttnn, b.norm2, device),
            "fc1": _ttnn_prep_linear(ttnn, b.fc1, device, weights_dtype),
            "fc2": _ttnn_prep_linear(ttnn, b.fc2, device, weights_dtype),
        })
    ds_mergers = [{
        "pre": m.pre_concat,
        "ln": _ttnn_prep_ln(ttnn, m.norm, device),
        "fc1": _ttnn_prep_linear(ttnn, m.linear_fc1, device, weights_dtype),
        "fc2": _ttnn_prep_linear(ttnn, m.linear_fc2, device, weights_dtype),
    } for m in mod.deepstack_mergers]
    fin_m = {
        "pre": mod.merger.pre_concat,
        "ln": _ttnn_prep_ln(ttnn, mod.merger.norm, device),
        "fc1": _ttnn_prep_linear(ttnn, mod.merger.linear_fc1, device, weights_dtype),
        "fc2": _ttnn_prep_linear(ttnn, mod.merger.linear_fc2, device, weights_dtype),
    }
    ds_layers = set(mod.deepstack_layers)

    x4 = inputs[0].reshape(1, 1, seq, -1).contiguous()
    dev_in = ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)]

    def _run_merger(x: Any, m: Dict[str, Any]) -> Any:
        d = int(x.shape[-1])
        if m["pre"]:
            h = ttnn.reshape(_ttnn_run_ln(ttnn, x, m["ln"], ccfg), (1, 1, seq // 4, d * 4))
        else:
            h = _ttnn_run_ln(ttnn, ttnn.reshape(x, (1, 1, seq // 4, d * 4)), m["ln"], ccfg)
        return _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, h, m["fc1"], ccfg, "gelu"), m["fc2"], ccfg)

    def fwd(in_list: List[Any]) -> List[Any]:
        x = ttnn.add(_ttnn_run_linear(ttnn, in_list[0], patch_lin, ccfg), pos_t)
        ds_outs = []
        ds_idx = 0
        for i, blk in enumerate(blks):
            nh, hd = blk["nh"], blk["hd"]
            d = nh * hd
            qkv = _ttnn_run_linear(ttnn, _ttnn_run_ln(ttnn, x, blk["n1"], ccfg), blk["qkv"], ccfg)
            q = ttnn.permute(ttnn.reshape(ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, seq, d]), (1, seq, nh, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(ttnn.slice(qkv, [0, 0, 0, d], [1, 1, seq, 2 * d]), (1, seq, nh, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(ttnn.slice(qkv, [0, 0, 0, 2 * d], [1, 1, seq, 3 * d]), (1, seq, nh, hd)), (0, 2, 1, 3))
            q = _ttnn_apply_rope_rotate_half(ttnn, q, cos_t, sin_t, hd)
            k = _ttnn_apply_rope_rotate_half(ttnn, k, cos_t, sin_t, hd)
            a = _ttnn_sdpa(ttnn, q, k, v, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, seq, d))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["proj"], ccfg))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_ln(ttnn, x, blk["n2"], ccfg), blk["fc1"], ccfg, "gelu_tanh"), blk["fc2"], ccfg))
            if i in ds_layers:
                ds_outs.append(_run_merger(x, ds_mergers[ds_idx]))
                ds_idx += 1
        return [_run_merger(x, fin_m), ttnn.concat(ds_outs, dim=0)]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [
            ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy(),
            ttnn.to_torch(outs[1]).float().reshape(ref_outs[1].shape).numpy(),
        ]

    return _ttnn_benchmark_traced(ttnn, device, [dev_in], host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_groot_llm(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    seq = int(inputs[0].shape[1])
    d_model = int(inputs[0].shape[2])
    n_img = int(mod.img_tokens)
    cos_t = ttnn.from_torch(mod.cos.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sin_t = ttnn.from_torch(mod.sin.detach().cpu().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    blks = []
    for lyr in mod.layers:
        blks.append({
            "nq": lyr.nq, "nkv": lyr.nkv, "hd": lyr.hd,
            "in_ln": _ttnn_to_vec(ttnn, lyr.input_ln.detach().cpu().numpy(), device),
            "q_norm": _ttnn_to_vec(ttnn, lyr.q_norm.detach().cpu().numpy(), device),
            "k_norm": _ttnn_to_vec(ttnn, lyr.k_norm.detach().cpu().numpy(), device),
            "post_ln": _ttnn_to_vec(ttnn, lyr.post_ln.detach().cpu().numpy(), device),
            "q": _ttnn_prep_linear(ttnn, lyr.q_proj, device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, lyr.k_proj, device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, lyr.v_proj, device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, lyr.o_proj, device, weights_dtype),
            "gate": _ttnn_prep_linear(ttnn, lyr.gate_proj, device, weights_dtype),
            "up": _ttnn_prep_linear(ttnn, lyr.up_proj, device, weights_dtype),
            "down": _ttnn_prep_linear(ttnn, lyr.down_proj, device, weights_dtype),
        })

    x4 = inputs[0].reshape(1, 1, seq, d_model).contiguous()
    ds_list = [inputs[1][i].reshape(1, 1, n_img, d_model).contiguous() for i in range(3)]
    dev_in = [ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)] + [
        ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in ds_list
    ]

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)] + [
            ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for t in ds_list
        ]

    def fwd(in_list: List[Any]) -> List[Any]:
        x = in_list[0]
        for i, blk in enumerate(blks):
            nq, nkv, hd = blk["nq"], blk["nkv"], blk["hd"]
            h = ttnn.rms_norm(x, epsilon=1e-6, weight=blk["in_ln"], compute_kernel_config=ccfg)
            q4 = ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["q"], ccfg), (1, seq, nq, hd))
            k4 = ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["k"], ccfg), (1, seq, nkv, hd))
            q = ttnn.permute(ttnn.rms_norm(q4, epsilon=1e-6, weight=blk["q_norm"], compute_kernel_config=ccfg), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.rms_norm(k4, epsilon=1e-6, weight=blk["k_norm"], compute_kernel_config=ccfg), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["v"], ccfg), (1, seq, nkv, hd)), (0, 2, 1, 3))
            q = _ttnn_apply_rope_rotate_half(ttnn, q, cos_t, sin_t, hd)
            k = _ttnn_apply_rope_rotate_half(ttnn, k, cos_t, sin_t, hd)
            a = _ttnn_sdpa(ttnn, q, k, v, True, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, seq, nq * hd))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["o"], ccfg))
            h2 = ttnn.rms_norm(x, epsilon=1e-6, weight=blk["post_ln"], compute_kernel_config=ccfg)
            g = _ttnn_run_linear(ttnn, h2, blk["gate"], ccfg, "silu")
            u = _ttnn_run_linear(ttnn, h2, blk["up"], ccfg)
            x = ttnn.add(x, _ttnn_run_linear(ttnn, ttnn.mul(g, u), blk["down"], ccfg))
            if i < 3:
                x_img = ttnn.add(ttnn.slice(x, [0, 0, 0, 0], [1, 1, n_img, d_model]), in_list[1 + i])
                x_txt = ttnn.slice(x, [0, 0, n_img, 0], [1, 1, seq, d_model])
                x = ttnn.concat([x_img, x_txt], dim=2)
        return [x]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy()]

    return _ttnn_benchmark_traced(ttnn, device, dev_in, host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_groot_vla_adapter(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    seq, d = int(inputs[0].shape[1]), int(inputs[0].shape[2])
    nh, hd = int(mod.nh), int(mod.hd)
    vlln = _ttnn_prep_ln(ttnn, mod.vlln, device)
    blks = []
    for i in range(len(mod.norm1)):
        blks.append({
            "n1": _ttnn_prep_ln(ttnn, mod.norm1[i], device),
            "q": _ttnn_prep_linear(ttnn, mod.to_q[i], device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, mod.to_k[i], device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, mod.to_v[i], device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, mod.to_out[i], device, weights_dtype),
            "n3": _ttnn_prep_ln(ttnn, mod.norm3[i], device),
            "ff1": _ttnn_prep_linear(ttnn, mod.ff1[i], device, weights_dtype),
            "ff2": _ttnn_prep_linear(ttnn, mod.ff2[i], device, weights_dtype),
        })
    x4 = inputs[0].reshape(1, 1, seq, d).contiguous()
    dev_in = ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)]

    def fwd(in_list: List[Any]) -> List[Any]:
        x = _ttnn_run_ln(ttnn, in_list[0], vlln, ccfg)
        for blk in blks:
            h = _ttnn_run_ln(ttnn, x, blk["n1"], ccfg)
            q = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["q"], ccfg), (1, seq, nh, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["k"], ccfg), (1, seq, nh, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["v"], ccfg), (1, seq, nh, hd)), (0, 2, 1, 3))
            a = _ttnn_sdpa(ttnn, q, k, v, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, seq, d))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["o"], ccfg))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_ln(ttnn, x, blk["n3"], ccfg), blk["ff1"], ccfg, "gelu_tanh"), blk["ff2"], ccfg))
        return [x]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy()]

    return _ttnn_benchmark_traced(ttnn, device, [dev_in], host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_groot_dit(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    w = int(mod.width)
    sq_act = int(inputs[0].shape[1])
    sq = sq_act + 1
    sk = int(inputs[2].shape[1])
    st_l1 = _ttnn_prep_linear(ttnn, mod.state_l1, device, weights_dtype)
    st_l2 = _ttnn_prep_linear(ttnn, mod.state_l2, device, weights_dtype)
    aw1 = _ttnn_prep_linear(ttnn, mod.act_w1, device, weights_dtype)
    aw2 = _ttnn_prep_linear(ttnn, mod.act_w2, device, weights_dtype)
    aw3 = _ttnn_prep_linear(ttnn, mod.act_w3, device, weights_dtype)
    t1 = _ttnn_prep_linear(ttnn, mod.timestep_l1, device, weights_dtype)
    t2 = _ttnn_prep_linear(ttnn, mod.timestep_l2, device, weights_dtype)
    pos_emb = ttnn.from_torch(mod.position_embedding.detach().cpu().float().reshape(1, 1, sq_act, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    blks = []
    for b in mod.blocks:
        blks.append({
            "is_cross": b.is_cross, "nh": b.n_heads, "hd": b.head_dim,
            "adaln": _ttnn_prep_linear(ttnn, b.adaln_linear, device, weights_dtype),
            "q": _ttnn_prep_linear(ttnn, b.to_q, device, weights_dtype),
            "k": _ttnn_prep_linear(ttnn, b.to_k, device, weights_dtype),
            "v": _ttnn_prep_linear(ttnn, b.to_v, device, weights_dtype),
            "o": _ttnn_prep_linear(ttnn, b.to_out, device, weights_dtype),
            "ff1": _ttnn_prep_linear(ttnn, b.ff1, device, weights_dtype),
            "ff2": _ttnn_prep_linear(ttnn, b.ff2, device, weights_dtype),
        })
    proj1 = _ttnn_prep_linear(ttnn, mod.proj_out_1, device, weights_dtype)
    proj2 = _ttnn_prep_linear(ttnn, mod.proj_out_2, device, weights_dtype)
    dec1 = _ttnn_prep_linear(ttnn, mod.decoder_l1, device, weights_dtype)
    dec2 = _ttnn_prep_linear(ttnn, mod.decoder_l2, device, weights_dtype)

    # vl_embs & state stay device-resident across the 4 Euler steps; noisy_actions, t_proj, tau_enc update per step.
    vl_dev = ttnn.from_torch(inputs[2].reshape(1, 1, sk, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    st_dev = ttnn.from_torch(inputs[1].reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    na_4 = inputs[0].reshape(1, 1, sq_act, -1).contiguous()
    tp_4 = inputs[3].reshape(1, 1, 1, -1).contiguous()
    tau_4 = inputs[4].reshape(1, 1, sq_act, -1).contiguous()
    dev_in = [
        ttnn.from_torch(na_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(tp_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(tau_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
    ]

    def host_up() -> List[Any]:
        return [
            ttnn.from_torch(na_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(tp_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(tau_4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        ]

    def fwd(in_list: List[Any]) -> List[Any]:
        na, tp, tau = in_list[0], in_list[1], in_list[2]
        st = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, st_dev, st_l1, ccfg, "relu"), st_l2, ccfg)
        a_h = _ttnn_run_linear(ttnn, na, aw1, ccfg)
        a_h = _ttnn_run_linear(ttnn, ttnn.concat([a_h, tau], dim=3), aw2, ccfg, "silu")
        a_h = ttnn.add(_ttnn_run_linear(ttnn, a_h, aw3, ccfg), pos_emb)
        temb = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, tp, t1, ccfg, "silu"), t2, ccfg)
        x = ttnn.concat([st, a_h], dim=2)
        for blk in blks:
            nh, hd = blk["nh"], blk["hd"]
            ss = _ttnn_run_linear(ttnn, ttnn.silu(temb), blk["adaln"], ccfg)
            sc = ttnn.slice(ss, [0, 0, 0, 0], [1, 1, 1, w])
            sh = ttnn.slice(ss, [0, 0, 0, w], [1, 1, 1, 2 * w])
            h = ttnn.add(ttnn.mul(ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ccfg), ttnn.add(sc, 1.0)), sh)
            src = vl_dev if blk["is_cross"] else h
            sk_cur = sk if blk["is_cross"] else sq
            q = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, h, blk["q"], ccfg), (1, sq, nh, hd)), (0, 2, 1, 3))
            k = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, src, blk["k"], ccfg), (1, sk_cur, nh, hd)), (0, 2, 1, 3))
            v = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, src, blk["v"], ccfg), (1, sk_cur, nh, hd)), (0, 2, 1, 3))
            a = _ttnn_sdpa(ttnn, q, k, v, False, 1.0 / math.sqrt(hd), ccfg)
            a = ttnn.reshape(ttnn.permute(a, (0, 2, 1, 3)), (1, 1, sq, w))
            x = ttnn.add(x, _ttnn_run_linear(ttnn, a, blk["o"], ccfg))
            h2 = ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ccfg)
            x = ttnn.add(x, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, h2, blk["ff1"], ccfg, "gelu_tanh"), blk["ff2"], ccfg))
        ss_f = _ttnn_run_linear(ttnn, ttnn.silu(temb), proj1, ccfg)
        sh_f = ttnn.slice(ss_f, [0, 0, 0, 0], [1, 1, 1, w])
        sc_f = ttnn.slice(ss_f, [0, 0, 0, w], [1, 1, 1, 2 * w])
        xf = ttnn.add(ttnn.mul(ttnn.layer_norm(x, epsilon=1e-6, compute_kernel_config=ccfg), ttnn.add(sc_f, 1.0)), sh_f)
        y = _ttnn_run_linear(ttnn, xf, proj2, ccfg)
        act_tok = ttnn.slice(y, [0, 0, 1, 0], [1, 1, sq, int(y.shape[-1])])
        return [_ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, act_tok, dec1, ccfg, "relu"), dec2, ccfg)]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy()]

    return _ttnn_benchmark_traced(ttnn, device, dev_in, host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_meteor2_bev(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    bev_h, bev_w = mod.bev_hw
    lane_h, lane_w = mod.lane_hw
    b1_h, b1_w = bev_h // 2, bev_w // 2
    r0, r1 = mod.occ_rows
    c0, c1 = mod.occ_cols
    occ_h, occ_w = r1 - r0, c1 - c0

    def _p(conv: nn.Conv2d, h: int, w: int) -> Dict[str, Any]:
        return _ttnn_prep_conv_general(ttnn, conv, h, w, device, ccfg, weights_dtype)

    def _prb(rb: nn.Module, h: int, w: int) -> Dict[str, Any]:
        return {"c0": _p(rb.a, h, w), "c1": _p(rb.b, h, w), "relu": rb.relu_out}

    def _rrb(x: Any, rb: Dict[str, Any]) -> Any:
        y = _ttnn_run_conv_general(ttnn, x, rb["c0"], device, ccfg, "relu")
        y = _ttnn_run_conv_general(ttnn, y, rb["c1"], device, ccfg)
        y = ttnn.add(y, x)
        return ttnn.relu(y) if rb["relu"] else y

    b0_0, b0_1 = _p(mod.b0_0, bev_h, bev_w), _prb(mod.b0_1, bev_h, bev_w)
    b1_0 = _p(mod.b1_0, bev_h, bev_w)
    b1_1, b1_2, b1_3 = _prb(mod.b1_1, b1_h, b1_w), _prb(mod.b1_2, b1_h, b1_w), _prb(mod.b1_3, b1_h, b1_w)
    up_lat = _p(mod.up_lat, b1_h, b1_w)
    fuse_0, fuse_1 = _p(mod.fuse_0, bev_h, bev_w), _prb(mod.fuse_1, bev_h, bev_w)

    det_0, det_1, det_2 = _p(mod.det_0, bev_h, bev_w), _prb(mod.det_1, bev_h, bev_w), _prb(mod.det_2, bev_h, bev_w)
    hm_c, hm_x = _p(mod.hm, bev_h, bev_w), _p(mod.hm_x, bev_h, bev_w)
    reg_c, reg_x = _p(mod.reg, bev_h, bev_w), _p(mod.reg_x, bev_h, bev_w)
    stat_c, risk_c = _p(mod.stationary, bev_h, bev_w), _p(mod.risk, bev_h, bev_w)
    traj_0, traj_1 = _p(mod.traj_0, bev_h, bev_w), _p(mod.traj_1, bev_h, bev_w)

    lane_0, seg_x0 = _p(mod.lane_0, bev_h, bev_w), _prb(mod.seg_x0, bev_h, bev_w)
    gipm_0, gipm_1 = _p(mod.gipm_0, lane_h, lane_w), _p(mod.gipm_1, lane_h, lane_w)
    seg_up, seg_x1 = _p(mod.seg_up, lane_h, lane_w), _prb(mod.seg_x1, lane_h, lane_w)
    lane_2, seg_o = _p(mod.lane_2, lane_h, lane_w), _p(mod.seg_o, lane_h, lane_w)

    occ_stem = _p(mod.occ_stem, occ_h, occ_w)
    occ_m0 = _prb(mod.occ_mid, occ_h, occ_w)
    occ_m1 = _prb(mod.occ_mid2_0, occ_h, occ_w)
    occ_m2 = _prb(mod.occ_mid2_1, occ_h, occ_w)
    occ_head = _p(mod.occ_head, occ_h, occ_w)

    ego_s0 = _p(mod.ego_stem_0, b1_h, b1_w)
    e0_h, e0_w = ego_s0["h_out"], ego_s0["w_out"]
    ego_s1 = _p(mod.ego_stem_1, e0_h, e0_w)
    e1_h, e1_w = ego_s1["h_out"], ego_s1["w_out"]
    tl_l = _ttnn_prep_linear(ttnn, mod.tl, device, weights_dtype)
    em0, em2 = _ttnn_prep_linear(ttnn, mod.ego_mlp_0, device, weights_dtype), _ttnn_prep_linear(ttnn, mod.ego_mlp_2, device, weights_dtype)
    ah0, ah2 = _ttnn_prep_linear(ttnn, mod.ae_hist_0, device, weights_dtype), _ttnn_prep_linear(ttnn, mod.ae_hist_2, device, weights_dtype)
    kin_tok = _p(mod.ego_kin_bevtok, b1_h, b1_w)
    kb0, kb2 = _ttnn_prep_linear(ttnn, mod.ego_kin_bevproj_0, device, weights_dtype), _ttnn_prep_linear(ttnn, mod.ego_kin_bevproj_2, device, weights_dtype)
    ek0, ek2, ek4 = (
        _ttnn_prep_linear(ttnn, mod.ego_kin_0, device, weights_dtype),
        _ttnn_prep_linear(ttnn, mod.ego_kin_2, device, weights_dtype),
        _ttnn_prep_linear(ttnn, mod.ego_kin_4, device, weights_dtype),
    )

    kin_ph = ttnn.from_torch(mod.kin_ph.detach().cpu().float().reshape(1, 1, 16, 200), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    kin_pw = ttnn.from_torch(mod.kin_pw.detach().cpu().float().reshape(1, 1, 125, 10), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    path_a = ttnn.from_torch(mod.path_a.detach().cpu().float().reshape(1, 1, 12, 12), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    path_b = ttnn.from_torch(mod.path_b.detach().cpu().float().reshape(1, 1, 12, 12), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    def_v0 = ttnn.from_torch(mod.default_v0.detach().cpu().float().reshape(1, 1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    def_acc = ttnn.from_torch((mod.default_acc * (1.0 / 3.0)).detach().cpu().float().reshape(1, 1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    def_hist = ttnn.from_torch(mod.default_ego_hist.detach().cpu().float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    def_rt = ttnn.from_torch(mod.default_route.expand(1, 3, -1).detach().cpu().float().reshape(1, 1, 3, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    lift_4d = inputs[0].permute(0, 2, 3, 1).contiguous()
    paint_4d = inputs[1].permute(0, 2, 3, 1).contiguous()
    dev_in = [
        ttnn.from_torch(lift_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.from_torch(paint_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
    ]

    def host_up() -> List[Any]:
        return [
            ttnn.from_torch(lift_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            ttnn.from_torch(paint_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        ]

    def fwd(in_list: List[Any]) -> List[Any]:
        b0 = _rrb(_ttnn_run_conv_general(ttnn, in_list[0], b0_0, device, ccfg, "relu", input_is_4d_rm=True), b0_1)
        b1 = _rrb(_rrb(_rrb(_ttnn_run_conv_general(ttnn, b0, b1_0, device, ccfg, "relu"), b1_1), b1_2), b1_3)
        up = _ttnn_run_upsample_nearest(ttnn, _ttnn_run_conv_general(ttnn, b1, up_lat, device, ccfg), b1_h, b1_w, b0_0["c_out"], bev_h, bev_w)
        fuse = _rrb(_ttnn_run_conv_general(ttnn, ttnn.add(b0, up), fuse_0, device, ccfg, "relu"), fuse_1)

        d = _rrb(_rrb(_ttnn_run_conv_general(ttnn, fuse, det_0, device, ccfg, "relu"), det_1), det_2)
        hm = ttnn.add(_ttnn_run_conv_general(ttnn, fuse, hm_c, device, ccfg), _ttnn_run_conv_general(ttnn, d, hm_x, device, ccfg))
        reg = ttnn.add(_ttnn_run_conv_general(ttnn, fuse, reg_c, device, ccfg), _ttnn_run_conv_general(ttnn, d, reg_x, device, ccfg))
        stat = _ttnn_run_conv_general(ttnn, fuse, stat_c, device, ccfg)
        risk = _ttnn_run_conv_general(ttnn, fuse, risk_c, device, ccfg)
        traj = _ttnn_run_conv_general(ttnn, _ttnn_run_conv_general(ttnn, fuse, traj_0, device, ccfg, "relu"), traj_1, device, ccfg)

        l0 = _rrb(_ttnn_run_conv_general(ttnn, fuse, lane_0, device, ccfg, "relu"), seg_x0)
        pu = ttnn.upsample(in_list[1], scale_factor=2, mode="nearest")
        g = _ttnn_run_conv_general(ttnn, _ttnn_run_conv_general(ttnn, pu, gipm_0, device, ccfg, "relu", input_is_4d_rm=True), gipm_1, device, ccfg)
        a13 = ttnn.add(_ttnn_run_upsample_nearest(ttnn, l0, bev_h, bev_w, 48, lane_h, lane_w), g)
        s = _rrb(_ttnn_run_conv_general(ttnn, a13, seg_up, device, ccfg, "relu"), seg_x1)
        lane_logit = ttnn.add(_ttnn_run_conv_general(ttnn, a13, lane_2, device, ccfg), _ttnn_run_conv_general(ttnn, s, seg_o, device, ccfg))

        # Ego / TL branch
        e = _ttnn_run_conv_general(ttnn, _ttnn_run_conv_general(ttnn, b1, ego_s0, device, ccfg, "relu"), ego_s1, device, ccfg, "relu")
        e_rm = ttnn.to_layout(e, ttnn.ROW_MAJOR_LAYOUT)
        ep = ttnn.avg_pool2d(
            e_rm, batch_size=1, input_h=e1_h, input_w=e1_w, channels=b1_0["c_out"],
            kernel_size=[10, 8], stride=[10, 8], padding=[0, 0],
            memory_config=ttnn.DRAM_MEMORY_CONFIG, output_layout=ttnn.TILE_LAYOUT,
        )
        ep_t = ttnn.permute(ttnn.reshape(ep, (1, 1, 20, 128)), (0, 1, 3, 2))
        flat = ttnn.reshape(ep_t, (1, 1, 1, 2560))
        tl = _ttnn_run_linear(ttnn, flat, tl_l, ccfg)
        cat6 = ttnn.concat([flat, def_v0], dim=3)
        h_ego = ttnn.relu(ttnn.add(_ttnn_run_linear(ttnn, cat6, em0, ccfg), _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, def_hist, ah0, ccfg, "relu"), ah2, ccfg)))
        ego = _ttnn_run_linear(ttnn, h_ego, em2, ccfg)

        tok = _ttnn_run_conv_general(ttnn, b1, kin_tok, device, ccfg)  # [1,1,200*125,16]
        tok_c = ttnn.reshape(ttnn.permute(ttnn.reshape(tok, (1, b1_h, b1_w, 16)), (0, 3, 1, 2)), (1, 16, b1_h, b1_w))
        tok_p = ttnn.matmul(ttnn.matmul(kin_ph, tok_c, compute_kernel_config=ccfg), kin_pw, compute_kernel_config=ccfg)
        bp = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, ttnn.reshape(tok_p, (1, 1, 1, 2560)), kb0, ccfg, "relu"), kb2, ccfg, "relu")
        cat7 = ttnn.concat([cat6, h_ego, def_hist, def_acc, bp], dim=3)
        cat7_3 = ttnn.repeat(cat7, ttnn.Shape([1, 1, 3, 1]))
        traj12 = ttnn.reshape(ttnn.slice(ego, [0, 0, 0, 0], [1, 1, 1, 36]), (1, 1, 3, 12))
        score = ttnn.reshape(ttnn.slice(ego, [0, 0, 0, 36], [1, 1, 1, 39]), (1, 1, 3, 1))
        kin_in = ttnn.concat([cat7_3, ttnn.mul(traj12, 0.1), score, def_rt], dim=3)
        k_out = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, kin_in, ek0, ccfg, "relu"), ek2, ccfg, "relu"), ek4, ccfg)
        tail = ttnn.add(ttnn.matmul(traj12, path_a, compute_kernel_config=ccfg), ttnn.matmul(ttnn.slice(k_out, [0, 0, 0, 0], [1, 1, 3, 12]), path_b, compute_kernel_config=ccfg))
        ego_path_6s = ttnn.concat([ttnn.reshape(traj12, (1, 3, 6, 2)), ttnn.reshape(tail, (1, 3, 6, 2))], dim=2)

        # Occupancy crop + head
        fuse_4d = ttnn.reshape(ttnn.to_layout(fuse, ttnn.ROW_MAJOR_LAYOUT), (1, bev_h, bev_w, fuse_0["c_out"]))
        crop_4d = ttnn.slice(fuse_4d, [0, r0, c0, 0], [1, r1, c1, fuse_0["c_out"]])
        o = _rrb(_rrb(_rrb(_ttnn_run_conv_general(ttnn, crop_4d, occ_stem, device, ccfg, "relu", input_is_4d_rm=True), occ_m0), occ_m1), occ_m2)
        occ = _ttnn_run_conv_general(ttnn, o, occ_head, device, ccfg)
        return [lane_logit, hm, reg, stat, risk, traj, ego, ego_path_6s, tl, occ]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        res: List[np.ndarray] = []
        hw_map = {0: (lane_h, lane_w, 9), 1: (bev_h, bev_w, 2), 2: (bev_h, bev_w, 6), 3: (bev_h, bev_w, 1), 4: (bev_h, bev_w, 1), 5: (bev_h, bev_w, 39), 9: (occ_h, occ_w, 160)}
        for idx, t in enumerate(outs):
            arr = ttnn.to_torch(t).float().numpy()
            if idx in hw_map:
                hh, ww, cc = hw_map[idx]
                arr = arr.reshape(1, hh, ww, cc).transpose(0, 3, 1, 2).reshape(ref_outs[idx].shape)
            else:
                arr = arr.reshape(ref_outs[idx].shape)
            res.append(arr)
        return res

    return _ttnn_benchmark_traced(ttnn, device, dev_in, host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_bevformer_backbone(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    w_c1 = mod.conv1.weight.detach().cpu().numpy().astype(np.float32)
    b_c1 = mod.conv1.bias.detach().cpu().numpy().astype(np.float32) if mod.conv1.bias is not None else None
    w_c1_pad = np.zeros((w_c1.shape[0], 16, w_c1.shape[2], w_c1.shape[3]), dtype=np.float32)
    w_c1_pad[:, :3, :, :] = w_c1
    c1_tmp = nn.Conv2d(16, w_c1.shape[0], kernel_size=mod.conv1.kernel_size, stride=mod.conv1.stride, padding=mod.conv1.padding, bias=(b_c1 is not None))
    with torch.no_grad():
        c1_tmp.weight.copy_(torch.from_numpy(w_c1_pad))
        if b_c1 is not None and c1_tmp.bias is not None:
            c1_tmp.bias.copy_(torch.from_numpy(b_c1))
    c1 = _ttnn_prep_conv_general(ttnn, c1_tmp, 736, 1280, device, ccfg, weights_dtype)
    h, w = c1["h_out"] // 2, c1["w_out"] // 2  # after maxpool k=3 s=2 p=1: 368x640 -> 184x320

    blocks_cfg = []
    for blk in mod.blocks:
        bc1 = _ttnn_prep_conv_general(ttnn, blk.conv1, h, w, device, ccfg, weights_dtype)
        h2, w2 = bc1["h_out"], bc1["w_out"]
        use_dcn = hasattr(blk.conv2, "conv_offset")
        if use_dcn:
            dcn = blk.conv2
            off_c = _ttnn_prep_conv_general(ttnn, dcn.conv_offset, h2, w2, device, ccfg, weights_dtype)
            tap_ws = [
                _ttnn_to_weight(ttnn, dcn.weight[:, :, i, j].detach().cpu().numpy(), device, weights_dtype)
                for i in range(3) for j in range(3)
            ]
            dcn_b = _ttnn_to_vec(ttnn, dcn.bias.detach().cpu().numpy(), device)
            by = np.arange(h2, dtype=np.float32)[:, None] - 1.0
            bx = np.arange(w2, dtype=np.float32)[None, :] - 1.0
            base_grids = []
            for i in range(3):
                for j in range(3):
                    gx = np.broadcast_to((2.0 * (bx + float(j)) + 1.0) / float(w2) - 1.0, (h2, w2))
                    gy = np.broadcast_to((2.0 * (by + float(i)) + 1.0) / float(h2) - 1.0, (h2, w2))
                    bg = np.stack([gx, gy], axis=-1).reshape(1, 1, h2 * w2, 2).astype(np.float32)
                    base_grids.append(ttnn.from_torch(torch.from_numpy(bg), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
            c2_cfg = {"dcn": True, "off": off_c, "taps": tap_ws, "bias": dcn_b, "base_grids": base_grids, "h": h2, "w": w2, "c": bc1["c_out"]}
        else:
            c2_cfg = {"dcn": False, "conv": _ttnn_prep_conv_general(ttnn, blk.conv2, h2, w2, device, ccfg, weights_dtype)}
        bc3 = _ttnn_prep_conv_general(ttnn, blk.conv3, h2, w2, device, ccfg, weights_dtype)
        ds = _ttnn_prep_conv_general(ttnn, blk.downsample, h, w, device, ccfg, weights_dtype) if blk.downsample is not None else None
        blocks_cfg.append({"c1": bc1, "c2": c2_cfg, "c3": bc3, "ds": ds})
        h, w = h2, w2

    lat = _ttnn_prep_conv_general(ttnn, mod.lateral_conv, h, w, device, ccfg, weights_dtype)
    fpn = _ttnn_prep_conv_general(ttnn, mod.fpn_conv, h, w, device, ccfg, weights_dtype)

    x_4d = torch.zeros((1, 736, 1280, 16), dtype=torch.float32)
    x_4d[:, :, :, :3] = inputs[0].permute(0, 2, 3, 1).contiguous()
    dev_in = ttnn.from_torch(x_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def host_up() -> List[Any]:
        return [ttnn.from_torch(x_4d, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)]

    def fwd(in_list: List[Any]) -> List[Any]:
        y = _ttnn_run_conv_general(ttnn, in_list[0], c1, device, ccfg, "relu", input_is_4d_rm=True)
        y = _ttnn_run_max_pool2d(ttnn, y, c1["h_out"], c1["w_out"], 64, (3, 3), (2, 2), (1, 1), 184, 320)
        for blk in blocks_cfg:
            t = _ttnn_run_conv_general(ttnn, y, blk["c1"], device, ccfg, "relu")
            if blk["c2"]["dcn"]:
                d = blk["c2"]
                hh, ww, cc = d["h"], d["w"], d["c"]
                om = _ttnn_run_conv_general(ttnn, t, d["off"], device, ccfg)  # [1,1,hh*ww,27]
                om_rm = ttnn.to_layout(om, ttnn.ROW_MAJOR_LAYOUT)
                mask_rm = ttnn.sigmoid(ttnn.to_layout(ttnn.slice(om_rm, [0, 0, 0, 18], [1, 1, hh * ww, 27]), ttnn.TILE_LAYOUT))
                mask_rm = ttnn.to_layout(mask_rm, ttnn.ROW_MAJOR_LAYOUT)
                t_4d = ttnn.reshape(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), (1, hh, ww, cc))
                acc = None
                for k in range(9):
                    oy_rm = ttnn.slice(om_rm, [0, 0, 0, 2 * k], [1, 1, hh * ww, 2 * k + 1])
                    ox_rm = ttnn.slice(om_rm, [0, 0, 0, 2 * k + 1], [1, 1, hh * ww, 2 * k + 2])
                    oy = ttnn.mul(ttnn.to_layout(oy_rm, ttnn.TILE_LAYOUT), 2.0 / float(hh))
                    ox = ttnn.mul(ttnn.to_layout(ox_rm, ttnn.TILE_LAYOUT), 2.0 / float(ww))
                    g_tile = ttnn.add(d["base_grids"][k], ttnn.concat([ox, oy], dim=3))
                    g_rm = ttnn.reshape(ttnn.to_layout(g_tile, ttnn.ROW_MAJOR_LAYOUT), (1, hh, ww, 2))
                    samp = ttnn.reshape(ttnn.to_layout(ttnn.grid_sample(t_4d, g_rm), ttnn.TILE_LAYOUT), (1, 1, hh * ww, cc))
                    mk = ttnn.to_layout(ttnn.slice(mask_rm, [0, 0, 0, k], [1, 1, hh * ww, k + 1]), ttnn.TILE_LAYOUT)
                    contrib = ttnn.linear(ttnn.mul(samp, mk), d["taps"][k], compute_kernel_config=ccfg)
                    acc = contrib if acc is None else ttnn.add(acc, contrib)
                t = ttnn.relu(ttnn.add(acc, d["bias"]))
            else:
                t = _ttnn_run_conv_general(ttnn, t, blk["c2"]["conv"], device, ccfg, "relu")
            t = _ttnn_run_conv_general(ttnn, t, blk["c3"], device, ccfg)
            idt = _ttnn_run_conv_general(ttnn, y, blk["ds"], device, ccfg) if blk["ds"] is not None else y
            y = ttnn.relu(ttnn.add(t, idt))
        y = _ttnn_run_conv_general(ttnn, _ttnn_run_conv_general(ttnn, y, lat, device, ccfg), fpn, device, ccfg)
        return [y]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        arr = ttnn.to_torch(outs[0]).float().numpy()
        return [arr.reshape(1, 23, 40, 256).transpose(0, 3, 1, 2)]

    return _ttnn_benchmark_traced(ttnn, device, [dev_in], host_up, fwd, readback, ref_outs, iters)


def _ttnn_run_bevformer_transformer(
    ttnn: Any, device: Any, mod: nn.Module, inputs: Tuple[torch.Tensor, ...],
    ref_outs: List[np.ndarray], precision: str, iters: int,
) -> Dict[str, Any]:
    weights_dtype, ccfg = _ttnn_compute_config(ttnn, device, precision)
    e = int(mod.e)
    q_bev = int(mod.q_bev)
    bev_h, bev_w = int(mod.bev_h), int(mod.bev_w)
    num_cams = int(mod.num_cams)
    feat_len = int(mod.feat_len)
    nq = int(mod.query_embedding.shape[0])

    bev_emb = ttnn.from_torch(mod.bev_embedding.detach().cpu().float().reshape(1, 1, q_bev, e), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    pos_np = torch.cat(
        (mod.col_embed.detach().cpu().unsqueeze(0).expand(bev_h, bev_w, e // 2),
         mod.row_embed.detach().cpu().unsqueeze(1).expand(bev_h, bev_w, e // 2)), dim=-1
    ).reshape(1, 1, q_bev, e).float()
    pos_t = ttnn.from_torch(pos_np, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cam_lvl_np = (mod.cams_embeds.detach().cpu().view(num_cams, 1, e) + mod.level_embeds.detach().cpu().view(1, 1, e)).unsqueeze(0).float()
    cam_lvl_t = ttnn.from_torch(cam_lvl_np, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cb0, cb1 = _ttnn_prep_linear(ttnn, mod.can_bus_0, device, weights_dtype), _ttnn_prep_linear(ttnn, mod.can_bus_1, device, weights_dtype)
    cb_ln = _ttnn_prep_ln(ttnn, mod.can_bus_ln, device)

    enc_cfgs = []
    for lyr in mod.enc_layers:
        enc_cfgs.append({
            "h": lyr.h, "d": lyr.d, "fh": lyr.feat_hw[0], "fw": lyr.feat_hw[1],
            "tsa_v": _ttnn_prep_linear(ttnn, lyr.tsa_v, device, weights_dtype),
            "tsa_off": _ttnn_prep_linear(ttnn, lyr.tsa_off, device, weights_dtype),
            "tsa_aw": _ttnn_prep_linear(ttnn, lyr.tsa_aw, device, weights_dtype),
            "tsa_out": _ttnn_prep_linear(ttnn, lyr.tsa_out, device, weights_dtype),
            "n0": _ttnn_prep_ln(ttnn, lyr.norm0, device),
            "sca_v": _ttnn_prep_linear(ttnn, lyr.sca_v, device, weights_dtype),
            "sca_off": _ttnn_prep_linear(ttnn, lyr.sca_off, device, weights_dtype),
            "sca_aw": _ttnn_prep_linear(ttnn, lyr.sca_aw, device, weights_dtype),
            "sca_out": _ttnn_prep_linear(ttnn, lyr.sca_out, device, weights_dtype),
            "n1": _ttnn_prep_ln(ttnn, lyr.norm1, device),
            "ff1": _ttnn_prep_linear(ttnn, lyr.ffn1, device, weights_dtype),
            "ff2": _ttnn_prep_linear(ttnn, lyr.ffn2, device, weights_dtype),
            "n2": _ttnn_prep_ln(ttnn, lyr.norm2, device),
        })

    dpos_np = mod.query_embedding[:, :e].detach().cpu().float().reshape(1, 1, nq, e)
    dx_np = mod.query_embedding[:, e:].detach().cpu().float().reshape(1, 1, nq, e)
    dpos_t = ttnn.from_torch(dpos_np, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    dx0_t = ttnn.from_torch(dx_np, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ref0_np = torch.sigmoid(mod.reference_points(mod.query_embedding[:, :e])).detach().cpu().float().reshape(1, 1, nq, 3)
    ref0_t = ttnn.from_torch(ref0_np, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    dec_cfgs = []
    for lyr in mod.dec_layers:
        dec_cfgs.append({
            "h": lyr.h, "d": lyr.d,
            "wq": _ttnn_prep_linear(ttnn, lyr.wq, device, weights_dtype),
            "wk": _ttnn_prep_linear(ttnn, lyr.wk, device, weights_dtype),
            "wv": _ttnn_prep_linear(ttnn, lyr.wv, device, weights_dtype),
            "wo": _ttnn_prep_linear(ttnn, lyr.out_proj, device, weights_dtype),
            "n0": _ttnn_prep_ln(ttnn, lyr.norm0, device),
            "cv": _ttnn_prep_linear(ttnn, lyr.cross_v, device, weights_dtype),
            "coff": _ttnn_prep_linear(ttnn, lyr.cross_off, device, weights_dtype),
            "caw": _ttnn_prep_linear(ttnn, lyr.cross_aw, device, weights_dtype),
            "cout": _ttnn_prep_linear(ttnn, lyr.cross_out, device, weights_dtype),
            "n1": _ttnn_prep_ln(ttnn, lyr.norm1, device),
            "ff1": _ttnn_prep_linear(ttnn, lyr.ffn1, device, weights_dtype),
            "ff2": _ttnn_prep_linear(ttnn, lyr.ffn2, device, weights_dtype),
            "n2": _ttnn_prep_ln(ttnn, lyr.norm2, device),
            "cls0": _ttnn_prep_linear(ttnn, lyr.cls0, device, weights_dtype),
            "cln0": _ttnn_prep_ln(ttnn, lyr.cls_ln0, device),
            "cls1": _ttnn_prep_linear(ttnn, lyr.cls1, device, weights_dtype),
            "cln1": _ttnn_prep_ln(ttnn, lyr.cls_ln1, device),
            "cls2": _ttnn_prep_linear(ttnn, lyr.cls2, device, weights_dtype),
            "reg0": _ttnn_prep_linear(ttnn, lyr.reg0, device, weights_dtype),
            "reg1": _ttnn_prep_linear(ttnn, lyr.reg1, device, weights_dtype),
            "reg2": _ttnn_prep_linear(ttnn, lyr.reg2, device, weights_dtype),
        })

    # Host inputs
    feat_t0 = inputs[0].reshape(num_cams, e, feat_len).permute(0, 2, 1).unsqueeze(0).contiguous()
    prev_t0 = inputs[1].reshape(1, 1, q_bev, e).contiguous()
    cb_t0 = inputs[2].reshape(1, 1, 1, 18).contiguous()
    href_t0 = inputs[3].reshape(2, q_bev, 1, 2).contiguous()
    rcam_t0 = inputs[4].reshape(num_cams, q_bev, 4, 2).contiguous()
    mask_t0 = inputs[5].reshape(1, num_cams, q_bev, 1).contiguous()
    dev_in = [
        ttnn.from_torch(feat_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(prev_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(cb_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(href_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(rcam_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(mask_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
    ]

    def host_up() -> List[Any]:
        return [
            ttnn.from_torch(feat_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(prev_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(cb_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(href_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(rcam_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(mask_t0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        ]

    def _msda_ttnn(val_4d: Any, h_lvl: int, w_lvl: int, ref_4d: Any, off_4d: Any, aw_4d: Any, n_b: int, ql: int, nh: int, hd: int, n_pts: int, pg: int) -> Any:
        # val_4d: [n_b, h_lvl*w_lvl, nh, hd], ref_4d: [n_b, ql, pg, 2], off_4d: [n_b, ql, nh*n_pts, 2], aw_4d: [n_b, ql, nh, n_pts]
        w_sm = ttnn.softmax(aw_4d, dim=-1, compute_kernel_config=ccfg)
        v_map = ttnn.reshape(ttnn.to_layout(ttnn.permute(val_4d, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT), (n_b * nh, h_lvl, w_lvl, hd))
        # Repeat ref along head and point dims to match [n_b*nh, ql, n_pts, 2]
        off_r = ttnn.permute(ttnn.reshape(off_4d, (n_b, ql, nh, n_pts * 2)), (0, 2, 1, 3))
        off_xy = ttnn.reshape(off_r, (n_b * nh, ql, n_pts, 2))
        ox = ttnn.mul(ttnn.slice(off_xy, [0, 0, 0, 0], [n_b * nh, ql, n_pts, 1]), 1.0 / float(w_lvl))
        oy = ttnn.mul(ttnn.slice(off_xy, [0, 0, 0, 1], [n_b * nh, ql, n_pts, 2]), 1.0 / float(h_lvl))
        off_n = ttnn.concat([ox, oy], dim=3)
        ref_r = ttnn.repeat_interleave(ref_4d, nh, dim=0)  # [n_b*nh, ql, pg, 2]
        if n_pts > pg:
            ref_r = ttnn.repeat(ref_r, ttnn.Shape([1, 1, n_pts // pg, 1]))
        grid = ttnn.to_layout(ttnn.sub(ttnn.mul(ttnn.add(ref_r, off_n), 2.0), 1.0), ttnn.ROW_MAJOR_LAYOUT)
        samp = ttnn.to_layout(ttnn.grid_sample(v_map, grid), ttnn.TILE_LAYOUT)  # [n_b*nh, ql, n_pts, hd]
        w_b = ttnn.reshape(ttnn.permute(w_sm, (0, 2, 1, 3)), (n_b * nh, ql, n_pts, 1))
        out = ttnn.sum(ttnn.mul(samp, w_b), dim=2)  # [n_b*nh, ql, hd]
        return ttnn.reshape(ttnn.permute(ttnn.reshape(out, (n_b, nh, ql, hd)), (0, 2, 1, 3)), (1, n_b, ql, nh * hd))

    def fwd(in_list: List[Any]) -> List[Any]:
        feat, prev_bev, cb_in, href, rcam, mask_n = in_list
        val_cam = ttnn.add(feat, cam_lvl_t)  # [1, 6, 920, 256]
        cb = _ttnn_run_ln(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, cb_in, cb0, ccfg, "relu"), cb1, ccfg, "relu"), cb_ln, ccfg)
        q = ttnn.add(bev_emb, cb)
        for enc in enc_cfgs:
            nh, hd = enc["h"], enc["d"]
            q_pos = ttnn.add(q, pos_t)
            v2 = ttnn.concat([prev_bev, q], dim=1)  # [1, 2, q_bev, e]
            qcat = ttnn.concat([prev_bev, q_pos], dim=3)  # [1, 1, q_bev, 2e]
            v_tsa = ttnn.reshape(_ttnn_run_linear(ttnn, v2, enc["tsa_v"], ccfg), (2, q_bev, nh, hd))
            off_raw = ttnn.reshape(_ttnn_run_linear(ttnn, qcat, enc["tsa_off"], ccfg), (q_bev, nh, 2, 8))
            off_tsa = ttnn.reshape(ttnn.permute(off_raw, (2, 0, 1, 3)), (2, q_bev, nh * 4, 2))
            aw_raw = ttnn.reshape(_ttnn_run_linear(ttnn, qcat, enc["tsa_aw"], ccfg), (q_bev, nh, 2, 4))
            aw_tsa = ttnn.permute(aw_raw, (2, 0, 1, 3))
            out_tsa = _msda_ttnn(v_tsa, bev_h, bev_w, href, off_tsa, aw_tsa, 2, q_bev, nh, hd, 4, 1)
            out_tsa_m = ttnn.mul(ttnn.sum(out_tsa, dim=1, keepdim=True), 0.5)
            q = _ttnn_run_ln(ttnn, ttnn.add(_ttnn_run_linear(ttnn, out_tsa_m, enc["tsa_out"], ccfg), q), enc["n0"], ccfg)

            qr = ttnn.repeat(q, ttnn.Shape([1, num_cams, 1, 1]))
            v_sca = ttnn.reshape(_ttnn_run_linear(ttnn, val_cam, enc["sca_v"], ccfg), (num_cams, feat_len, nh, hd))
            off_sca = ttnn.reshape(_ttnn_run_linear(ttnn, qr, enc["sca_off"], ccfg), (num_cams, q_bev, nh * 8, 2))
            aw_sca = ttnn.reshape(_ttnn_run_linear(ttnn, qr, enc["sca_aw"], ccfg), (num_cams, q_bev, nh, 8))
            out_sca = _msda_ttnn(v_sca, enc["fh"], enc["fw"], rcam, off_sca, aw_sca, num_cams, q_bev, nh, hd, 8, 4)
            slots = ttnn.sum(ttnn.mul(out_sca, mask_n), dim=1, keepdim=True)
            q = _ttnn_run_ln(ttnn, ttnn.add(_ttnn_run_linear(ttnn, slots, enc["sca_out"], ccfg), q), enc["n1"], ccfg)
            q = _ttnn_run_ln(ttnn, ttnn.add(q, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, q, enc["ff1"], ccfg, "relu"), enc["ff2"], ccfg)), enc["n2"], ccfg)

        dx = dx0_t
        ref = ref0_t
        cls_all, reg_all = [], []
        for dec in dec_cfgs:
            nh, hd = dec["h"], dec["d"]
            qk = ttnn.add(dx, dpos_t)
            qq = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, qk, dec["wq"], ccfg), (1, nq, nh, hd)), (0, 2, 1, 3))
            kk = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, qk, dec["wk"], ccfg), (1, nq, nh, hd)), (0, 2, 1, 3))
            vv = ttnn.permute(ttnn.reshape(_ttnn_run_linear(ttnn, dx, dec["wv"], ccfg), (1, nq, nh, hd)), (0, 2, 1, 3))
            att = _ttnn_sdpa(ttnn, qq, kk, vv, False, 1.0 / math.sqrt(hd), ccfg)
            dx = _ttnn_run_ln(ttnn, ttnn.add(dx, _ttnn_run_linear(ttnn, ttnn.reshape(ttnn.permute(att, (0, 2, 1, 3)), (1, 1, nq, e)), dec["wo"], ccfg)), dec["n0"], ccfg)

            qv = ttnn.add(dx, dpos_t)
            vc = ttnn.reshape(_ttnn_run_linear(ttnn, q, dec["cv"], ccfg), (1, q_bev, nh, hd))
            oc = ttnn.reshape(_ttnn_run_linear(ttnn, qv, dec["coff"], ccfg), (1, nq, nh * 4, 2))
            ac = ttnn.reshape(_ttnn_run_linear(ttnn, qv, dec["caw"], ccfg), (1, nq, nh, 4))
            ref_xy = ttnn.reshape(ttnn.slice(ref, [0, 0, 0, 0], [1, 1, nq, 2]), (1, nq, 1, 2))
            co = _msda_ttnn(vc, bev_h, bev_w, ref_xy, oc, ac, 1, nq, nh, hd, 4, 1)
            dx = _ttnn_run_ln(ttnn, ttnn.add(dx, _ttnn_run_linear(ttnn, co, dec["cout"], ccfg)), dec["n1"], ccfg)
            dx = _ttnn_run_ln(ttnn, ttnn.add(dx, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, dx, dec["ff1"], ccfg, "relu"), dec["ff2"], ccfg)), dec["n2"], ccfg)

            cl = _ttnn_run_linear(ttnn, ttnn.relu(_ttnn_run_ln(ttnn, _ttnn_run_linear(ttnn, ttnn.relu(_ttnn_run_ln(ttnn, _ttnn_run_linear(ttnn, dx, dec["cls0"], ccfg), dec["cln0"], ccfg)), dec["cls1"], ccfg), dec["cln1"], ccfg)), dec["cls2"], ccfg)
            rg = _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, _ttnn_run_linear(ttnn, dx, dec["reg0"], ccfg, "relu"), dec["reg1"], ccfg, "relu"), dec["reg2"], ccfg)
            cls_all.append(cl)
            reg_all.append(rg)
            ref_cl = ttnn.clamp(ref, 1e-5, 1.0 - 1e-5)
            inv_ref = ttnn.log(ttnn.div(ref_cl, ttnn.sub(1.0, ref_cl)))
            r_xy = ttnn.add(ttnn.slice(rg, [0, 0, 0, 0], [1, 1, nq, 2]), ttnn.slice(inv_ref, [0, 0, 0, 0], [1, 1, nq, 2]))
            r_z = ttnn.add(ttnn.slice(rg, [0, 0, 0, 4], [1, 1, nq, 5]), ttnn.slice(inv_ref, [0, 0, 0, 2], [1, 1, nq, 3]))
            ref = ttnn.sigmoid(ttnn.concat([r_xy, r_z], dim=3))
        return [q, ttnn.concat(cls_all, dim=0), ttnn.concat(reg_all, dim=0)]

    def readback(outs: List[Any]) -> List[np.ndarray]:
        return [
            ttnn.to_torch(outs[0]).float().reshape(ref_outs[0].shape).numpy(),
            ttnn.to_torch(outs[1]).float().reshape(ref_outs[1].shape).numpy(),
            ttnn.to_torch(outs[2]).float().reshape(ref_outs[2].shape).numpy(),
        ]

    return _ttnn_benchmark_traced(ttnn, device, dev_in, host_up, fwd, readback, ref_outs, iters)


_TTNN_STAGE_RUNNERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "meteor2_bev": _ttnn_run_meteor2_bev,
    "bevformer_backbone": _ttnn_run_bevformer_backbone,
    "bevformer_transformer": _ttnn_run_bevformer_transformer,
    "pi05_vision": _ttnn_run_pi05_vision,
    "pi05_prefix": _ttnn_run_pi05_prefix,
    "pi05_expert": _ttnn_run_pi05_expert,
    "groot_n17_vision": _ttnn_run_groot_vision,
    "groot_n17_llm": _ttnn_run_groot_llm,
    "groot_n17_vla_adapter": _ttnn_run_groot_vla_adapter,
    "groot_n17_dit": _ttnn_run_groot_dit,
}


def run_ttnn_stage(
    stage: RealStageSpec,
    precision: str,
    iters: int,
    seed: int,
) -> Dict[str, Any]:
    """Run one real production stage on Blackhole p150b under tt-nn Traced."""
    if stage.stage_name == "yolox_s_640":
        res = run_ttnn_real_suite(["real_yolox_s_640"], precision=precision, iters=iters, seed=seed)[0]
        return {
            "stage_name": stage.stage_name,
            "repeat_count": stage.repeat_count,
            "params": int(res["params"]),
            "traced": True,
            "dev_ms": round(float(res["dev_us"]) / 1000.0, 3),
            "e2e_mean_ms": round(float(res["e2e_us"]) / 1000.0, 3),
            "e2e_median_ms": round(float(res.get("e2e_median_us", res["e2e_us"])) / 1000.0, 3),
            "pcc": float(res["pcc"]),
            "max_abs_diff": float(res.get("max_abs_diff", 0.0)),
        }
    if stage.stage_name == "meteor2_cam":
        res = run_ttnn_real_suite(["real_meteor2_cam"], precision=precision, iters=iters, seed=seed)[0]
        return {
            "stage_name": stage.stage_name,
            "repeat_count": stage.repeat_count,
            "params": int(res["params"]),
            "traced": True,
            "dev_ms": round(float(res["dev_us"]) / 1000.0, 3),
            "e2e_mean_ms": round(float(res["e2e_us"]) / 1000.0, 3),
            "e2e_median_ms": round(float(res.get("e2e_median_us", res["e2e_us"])) / 1000.0, 3),
            "pcc": float(res["pcc"]),
            "max_abs_diff": float(res.get("max_abs_diff", 0.0)),
        }

    ttnn = _import_ttnn()
    mod, inputs = init_real_stage_deterministic(stage, seed=seed)
    n_params = count_params(mod)
    print(f"\n=== [tt-nn Traced] {stage.stage_name} ({n_params / 1e6:.2f}M params, repeat={stage.repeat_count}x, {precision}) ===", flush=True)
    with torch.no_grad():
        ref_outs, _ = _flatten_outputs_fp32(mod(*inputs))

    device = ttnn.open_device(
        device_id=0,
        l1_small_size=131072,
        trace_region_size=64 * 1024 * 1024,
        dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH),
    )
    try:
        runner = _TTNN_STAGE_RUNNERS[stage.stage_name]
        stats = runner(ttnn, device, mod, inputs, ref_outs, precision, iters)
    finally:
        ttnn.close_device(device)
        del mod, inputs, ref_outs
        gc.collect()

    out = {
        "stage_name": stage.stage_name,
        "repeat_count": stage.repeat_count,
        "params": int(n_params),
        **stats,
    }
    print(
        f"  -> dev={out['dev_ms']:.3f} ms | e2e_med={out['e2e_median_ms']:.3f} ms | "
        f"x{stage.repeat_count} => dev={out['dev_ms'] * stage.repeat_count:.3f} ms, "
        f"e2e={out['e2e_median_ms'] * stage.repeat_count:.3f} ms | PCC={out['pcc']:.6f} | traced={out['traced']}",
        flush=True,
    )
    return out


# =============================================================================
# Stack 2: tt-auturbo Bare-Metal Compiler & Silicon Runner for All 12 Stages
# =============================================================================


def _pack_tensors_for_graph(
    tensors: Sequence[np.ndarray],
    graph_names: Sequence[str],
    graph_tensors: Dict[str, Any],
) -> np.ndarray:
    """Convert each tensor to match the exact layout of its ATGraph TensorDesc and concatenate as FP32."""
    parts: List[np.ndarray] = []
    for arr, tname in zip(tensors, graph_names):
        td = graph_tensors.get(tname)
        t32 = np.ascontiguousarray(arr, dtype=np.float32)
        if (
            td is not None
            and t32.ndim == 4
            and t32.shape[0] == 1
            and list(td.shape) == [1, t32.shape[2] * t32.shape[3], t32.shape[1]]
        ):
            t32 = np.ascontiguousarray(t32.transpose(0, 2, 3, 1), dtype=np.float32)
        parts.append(t32.ravel())
    return np.concatenate(parts).astype(np.float32)


def run_auturbo_stage(
    stage: RealStageSpec,
    mode: str,
    precision: str,
    out_root: Path,
    iters: int,
    seed: int,
    skip_compile: bool = False,
) -> Dict[str, Any]:
    """Compile and optionally execute one real production stage on Blackhole p150b under tt-auturbo."""
    from auturbo import cmd_compile_graph
    from frontend.export_torch import export_pytorch_model
    from ir.at_schedule import ATSchedule

    wfmt, fid = _precision_to_auturbo(precision)
    out_dir = out_root / f"{stage.stage_name}_{precision}"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_bin = out_dir / "inputs.f32"
    gold_bin = out_dir / "golden.f32"
    host_bin = out_dir / "auturbo_run"
    ttimg_path = out_dir / f"{stage.stage_name}.ttimg"
    brisc_bin = out_dir / "brisc_auturbo.bin"
    sched_path = out_dir / f"{stage.stage_name}.atschedule.json"

    can_skip = (
        skip_compile
        and host_bin.is_file()
        and ttimg_path.is_file()
        and sched_path.is_file()
        and in_bin.is_file()
        and gold_bin.is_file()
    )

    if can_skip:
        with torch.device("meta"):
            meta_mod = stage.builder()
            n_params = count_params(meta_mod)
            del meta_mod
        print(f"\n=== [tt-auturbo] {stage.stage_name} ({n_params / 1e6:.2f}M params, repeat={stage.repeat_count}x, {wfmt}/F{fid}) ===", flush=True)
    else:
        mod, inputs = init_real_stage_deterministic(stage, seed=seed)
        n_params = count_params(mod)
        print(f"\n=== [tt-auturbo] {stage.stage_name} ({n_params / 1e6:.2f}M params, repeat={stage.repeat_count}x, {wfmt}/F{fid}) ===", flush=True)
        with torch.no_grad():
            ref_outs, _ = _flatten_outputs_fp32(mod(*inputs))
        in_np_list = [t.detach().cpu().numpy().astype(np.float32) for t in inputs]

    summary: Dict[str, Any] = {
        "stage_name": stage.stage_name,
        "repeat_count": stage.repeat_count,
        "params": int(n_params),
        "precision": precision,
        "weight_format": wfmt,
        "fidelity": fid,
    }

    if not can_skip:
        t_exp0 = time.perf_counter()
        graph, params = export_pytorch_model(
            mod,
            inputs if len(inputs) > 1 else inputs[0],
            model_name=stage.stage_name,
            verify_fp32=(n_params < 500_000_000),
            allow_non_unit_batch=True,
        )
        summary["export_sec"] = round(time.perf_counter() - t_exp0, 2)
        _pack_tensors_for_graph(in_np_list, graph.inputs, graph.tensors).tofile(in_bin)
        _pack_tensors_for_graph(ref_outs, graph.outputs, graph.tensors).tofile(gold_bin)
        del mod, inputs
        gc.collect()

        t_cmp0 = time.perf_counter()
        arts = cmd_compile_graph(
            graph,
            params,
            target_id="blackhole_p150",
            out_dir=out_dir,
            weight_format=wfmt,
            fidelity=fid,
        )
        summary["compile_sec"] = round(time.perf_counter() - t_cmp0, 2)
        sched = arts["schedule"]
        brisc_bin = arts["brisc_bin"]
        ttimg_path = arts["ttimg"]
        host_bin = arts["host_bin"]
        del params
        gc.collect()
    else:
        sched = ATSchedule.load(sched_path)

    stack_used, stack_limit = parse_stackcheck_file(out_dir / "brisc_auturbo.stackcheck")
    summary["verified"] = True
    summary["num_fused_layers"] = int(sched.summary["num_fused_layers"])
    summary["active_tiles"] = int(sched.summary["active_tiles"])
    summary["brisc_bytes"] = int(brisc_bin.stat().st_size) if brisc_bin.is_file() else 0
    if stack_used is not None:
        summary["brisc_stack_bytes"] = stack_used
        summary["brisc_stack_limit_bytes"] = stack_limit
    summary["ttimg_mb"] = round(ttimg_path.stat().st_size / (1024.0 * 1024.0), 3)

    if mode == "compile":
        return summary

    pcc_floor = 0.90 if wfmt == "BFP4" else 0.990
    check_cmd = [
        str(host_bin),
        "--weights", str(ttimg_path),
        "--device",
        "--check",
        "--profile",
        "--input", str(in_bin),
        "--golden", str(gold_bin),
        "--pcc-min", f"{pcc_floor:.4f}",
    ]
    res_chk = subprocess.run(check_cmd, capture_output=True, text=True)
    if res_chk.returncode != 0:
        raise RuntimeError(
            f"auturbo silicon check failed for {stage.stage_name} ({precision}) (exit {res_chk.returncode}):\n"
            f"STDOUT:\n{res_chk.stdout}\nSTDERR:\n{res_chk.stderr}"
        )
    parsed_chk = parse_auturbo_stdout(res_chk.stdout)
    summary["bit_diffs"] = int(parsed_chk.get("bit_diffs", -1))
    summary["pcc"] = float(parsed_chk.get("pcc", 0.0))
    summary["max_abs_diff"] = float(parsed_chk.get("max_abs_diff", 0.0))
    if "op_breakdown" in parsed_chk:
        summary["op_breakdown"] = parsed_chk["op_breakdown"]
    if summary["bit_diffs"] != 0:
        raise RuntimeError(f"Non-zero bit_diffs={summary['bit_diffs']} on silicon for {stage.stage_name}!")

    bench_cmd = [
        str(host_bin),
        "--weights", str(ttimg_path),
        "--device",
        "--bench", str(iters),
        "--input", str(in_bin),
    ]
    run_env = dict(os.environ)
    run_env.setdefault("GOMP_SPINCOUNT", "10000")
    res_bench = subprocess.run(bench_cmd, capture_output=True, text=True, env=run_env)
    if res_bench.returncode != 0:
        raise RuntimeError(
            f"auturbo silicon bench failed for {stage.stage_name} ({precision}) (exit {res_bench.returncode}):\n"
            f"STDOUT:\n{res_bench.stdout}\nSTDERR:\n{res_bench.stderr}"
        )
    parsed_bench = parse_auturbo_stdout(res_bench.stdout)
    summary["dev_ms"] = round(float(parsed_bench.get("dev_us", 0.0)) / 1000.0, 3)
    summary["e2e_mean_ms"] = round(float(parsed_bench.get("e2e_us", 0.0)) / 1000.0, 3)
    summary["e2e_median_ms"] = round(
        float(parsed_bench.get("e2e_median_us", parsed_bench.get("e2e_us", 0.0))) / 1000.0, 3
    )

    print(
        f"  -> dev={summary['dev_ms']:.3f} ms | e2e_med={summary['e2e_median_ms']:.3f} ms | "
        f"x{stage.repeat_count} => dev={summary['dev_ms'] * stage.repeat_count:.3f} ms, "
        f"e2e={summary['e2e_median_ms'] * stage.repeat_count:.3f} ms | "
        f"PCC={summary['pcc']:.6f} | bit_diffs={summary['bit_diffs']}",
        flush=True,
    )
    return summary


# =============================================================================
# Model Aggregation & Markdown Report Generation
# =============================================================================


def aggregate_model_result(mspec: RealModelSpec, stage_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-stage silicon measurements into full-model E2E latency."""
    total_dev_ms = sum(float(s.get("dev_ms", 0.0)) * int(s["repeat_count"]) for s in stage_results)
    total_e2e_mean_ms = sum(float(s.get("e2e_mean_ms", 0.0)) * int(s["repeat_count"]) for s in stage_results)
    total_e2e_med_ms = sum(float(s.get("e2e_median_ms", 0.0)) * int(s["repeat_count"]) for s in stage_results)
    min_pcc = min((float(s["pcc"]) for s in stage_results if "pcc" in s), default=0.0)
    total_bit_diffs = sum(int(s.get("bit_diffs", 0)) for s in stage_results)
    return {
        "model_name": mspec.name,
        "display_name": mspec.display_name,
        "domain": mspec.domain,
        "input_summary": mspec.input_summary,
        "published_tflops": mspec.published_tflops,
        "published_baseline_label": mspec.published_baseline_label,
        "total_params": int(sum(int(s["params"]) for s in stage_results)),
        "total_dev_ms": round(total_dev_ms, 3),
        "total_e2e_mean_ms": round(total_e2e_mean_ms, 3),
        "total_e2e_median_ms": round(total_e2e_med_ms, 3),
        "e2e_hz": round(1000.0 / total_e2e_med_ms, 2) if total_e2e_med_ms > 0.0 else 0.0,
        "min_stage_pcc": round(min_pcc, 6),
        "total_bit_diffs": total_bit_diffs,
        "stages": stage_results,
    }


def format_comparison_markdown(payloads: Sequence[Dict[str, Any]]) -> str:
    """Merge ``ttnn`` and ``auturbo`` JSON payloads into a head-to-head Markdown table."""
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for p in payloads:
        stack = str(p["stack"])
        prec = str(p["precision"])
        for m in p["models"]:
            by_key[(f"{stack}:{prec}", m["model_name"])] = m

    lines = [
        "# Full-Scale On-Chip E2E Benchmark: `tt-auturbo` vs `tt-nn` Traced (Blackhole p150b)",
        "",
        "| Full-Scale Real Model | Active Params | `tt-nn` Traced BFP8 (Dev / **E2E**) | `tt-auturbo` BFP8 (Dev / **E2E**) | `tt-auturbo` BFP4 (Dev / **E2E**) | **E2E Speedup (BFP8 / BFP4)** | Min Stage PCC (BFP8) | Bit Diffs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname in REAL5_ORDER:
        t_b8 = by_key.get(("ttnn:bfp8_hifi2", mname))
        a_b8 = by_key.get(("auturbo:bfp8_hifi2", mname))
        a_b4 = by_key.get(("auturbo:bfp4_lofi", mname))
        ref = a_b8 or t_b8 or a_b4
        if ref is None:
            continue
        params_m = ref["total_params"] / 1e6
        p_str = f"{params_m / 1000.0:.2f}B" if params_m >= 1000.0 else f"{params_m:.2f}M"
        t_str = f"{t_b8['total_dev_ms']:.2f} / **{t_b8['total_e2e_median_ms']:.2f} ms**" if t_b8 else "—"
        a8_str = f"{a_b8['total_dev_ms']:.2f} / **{a_b8['total_e2e_median_ms']:.2f} ms**" if a_b8 else "—"
        a4_str = f"{a_b4['total_dev_ms']:.2f} / **{a_b4['total_e2e_median_ms']:.2f} ms**" if a_b4 else "—"
        sp8 = f"{t_b8['total_e2e_median_ms'] / a_b8['total_e2e_median_ms']:.2f}x" if (t_b8 and a_b8 and a_b8["total_e2e_median_ms"] > 0) else "—"
        sp4 = f"{t_b8['total_e2e_median_ms'] / a_b4['total_e2e_median_ms']:.2f}x" if (t_b8 and a_b4 and a_b4["total_e2e_median_ms"] > 0) else "—"
        pcc_str = f"{a_b8['min_stage_pcc']:.5f}" if a_b8 else (f"{t_b8['min_stage_pcc']:.5f}" if t_b8 else "—")
        bd_str = str(a_b8["total_bit_diffs"]) if a_b8 else "—"
        lines.append(
            f"| **{ref['display_name']}** | {p_str} | {t_str} | {a8_str} | {a4_str} | **{sp8} / {sp4}** | {pcc_str} | {bd_str} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Full-scale real5 on-chip E2E benchmark suite.")
    parser.add_argument("--stack", choices=("auturbo", "ttnn"), default="auturbo")
    parser.add_argument("--mode", choices=("compile", "device"), default="device")
    parser.add_argument("--precision", choices=("bfp8_hifi2", "bfp4_lofi"), default="bfp8_hifi2")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of REAL5_ORDER (default: all 5)")
    parser.add_argument("--stages", nargs="*", default=None, help="Optional subset of stage names")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=Path("/dev/shm/auturbo_real5"))
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse already-measured stages from --json-out")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--merge", nargs="*", type=Path, default=None, help="Merge JSON files into Markdown table")
    args = parser.parse_args(argv)

    if args.merge:
        payloads = [json.loads(p.read_text(encoding="utf-8")) for p in args.merge if p.is_file()]
        print(format_comparison_markdown(payloads))
        return 0

    selected_models = list(args.models) if args.models else list(REAL5_ORDER)
    stage_filter = set(args.stages) if args.stages else None

    cached_stages: Dict[str, Dict[str, Any]] = {}
    cached_models_by_name: Dict[str, Dict[str, Any]] = {}
    if args.resume and args.json_out is not None and args.json_out.is_file():
        prev = json.loads(args.json_out.read_text(encoding="utf-8"))
        for pm in prev.get("models", []):
            cached_models_by_name[pm["model_name"]] = pm
            for ps in pm.get("stages", []):
                cached_stages[ps["stage_name"]] = ps

    def _save_checkpoint(cur_models: List[Dict[str, Any]]) -> None:
        if args.json_out is None:
            return
        by_name = dict(cached_models_by_name)
        for m in cur_models:
            by_name[m["model_name"]] = m
        ordered = [by_name[k] for k in REAL5_ORDER if k in by_name]
        for k, v in by_name.items():
            if k not in REAL5_ORDER:
                ordered.append(v)
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "stack": args.stack,
                    "mode": args.mode,
                    "precision": args.precision,
                    "iters": args.iters,
                    "seed": args.seed,
                    "models": ordered,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    model_results: List[Dict[str, Any]] = []
    for mname in selected_models:
        mspec = REAL_MODELS[mname]
        st_results: List[Dict[str, Any]] = []
        for st in mspec.stages:
            if stage_filter is not None and st.stage_name not in stage_filter:
                continue
            if st.stage_name in cached_stages:
                st_res = cached_stages[st.stage_name]
                print(f"[resume] reusing cached stage {st.stage_name}: dev={st_res.get('dev_ms')} ms, e2e_med={st_res.get('e2e_median_ms')} ms", flush=True)
            elif args.stack == "ttnn":
                st_res = run_ttnn_stage(st, precision=args.precision, iters=args.iters, seed=args.seed)
            else:
                st_res = run_auturbo_stage(
                    st,
                    mode=args.mode,
                    precision=args.precision,
                    out_root=args.out,
                    iters=args.iters,
                    seed=args.seed,
                    skip_compile=args.skip_compile,
                )
            st_results.append(st_res)
            cached_stages[st.stage_name] = st_res
            _save_checkpoint(model_results + [aggregate_model_result(mspec, st_results)])
        if st_results:
            agg = aggregate_model_result(mspec, st_results)
            model_results.append(agg)
            _save_checkpoint(model_results)
            if args.mode == "device" or args.stack == "ttnn":
                print(
                    f"\n>>> [{args.stack}/{args.precision}] FULL {mspec.display_name}: "
                    f"Dev={agg['total_dev_ms']:.3f} ms | E2E_med={agg['total_e2e_median_ms']:.3f} ms "
                    f"({agg['e2e_hz']:.2f} Hz) | min_PCC={agg['min_stage_pcc']:.6f} | bit_diffs={agg['total_bit_diffs']}",
                    flush=True,
                )

    if args.json_out is not None:
        _save_checkpoint(model_results)
        print(f"\nWrote benchmark JSON to {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
