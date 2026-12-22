#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Head-to-head tt-nn Traced baseline on Blackhole p150b for submodule and E2E suites.

Runs the exact same deterministic PyTorch weights and batch=1 inputs defined in
``benchmarks/models.py`` (``--suite submodules``, default) or
``benchmarks/e2e_models.py`` (``--suite e2e``) using ``ttnn`` (ETH 12x10 dispatch,
BFP8 weights, HiFi2, FP32 accumulation, ``ttnn.begin_trace_capture`` /
``ttnn.execute_trace``) and reports device-only latency, E2E host->device->host
latency, and PCC vs PyTorch FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

try:
    import ttnn
except ModuleNotFoundError:  # pragma: no cover - requires tt-metal environment (tt-env.sh)
    ttnn = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.models import BENCHMARK_ORDER, BENCHMARKS, compute_pcc, count_params


def _fold_conv_bn_fp32(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d into Conv2d in FP64->FP32 for fair deployment comparison."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float64)
        if conv.bias is not None
        else np.zeros(conv.out_channels, dtype=np.float64)
    )
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w_f = (w * scale[:, None, None, None]).astype(np.float32)
    b_f = ((b - mean) * scale + beta).astype(np.float32)
    return w_f, b_f


def _to_tt_weight(w_out_in: np.ndarray, device: Any, dtype: Any) -> Any:
    arr = np.ascontiguousarray(w_out_in.T, dtype=np.float32)
    return ttnn.from_torch(torch.from_numpy(arr), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _to_tt_vec(arr: np.ndarray, device: Any) -> Any:
    t = torch.from_numpy(np.ascontiguousarray(arr.reshape(1, -1), dtype=np.float32))
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _make_rope_cos_sin(seq: int, head_dim: int, theta: float, device: Any) -> Tuple[Any, Any]:
    pos = np.arange(seq, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    ang = pos * inv_freq[None, :]
    c = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1).astype(np.float32)
    s = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1).astype(np.float32)
    cos_t = ttnn.from_torch(
        torch.from_numpy(c).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    sin_t = ttnn.from_torch(
        torch.from_numpy(s).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    return cos_t, sin_t


def _apply_rope_ttnn(x4: Any, cos_t: Any, sin_t: Any, head_dim: int) -> Any:
    half = head_dim // 2
    x1 = ttnn.slice(x4, [0, 0, 0, 0], [1, x4.shape[1], x4.shape[2], half])
    x2 = ttnn.slice(x4, [0, 0, 0, half], [1, x4.shape[1], x4.shape[2], head_dim])
    rot = ttnn.concat([ttnn.neg(x2), x1], dim=3)
    return ttnn.add(ttnn.mul(x4, cos_t), ttnn.mul(rot, sin_t))


def _prep_conv2d_layer(
    w_oihw: np.ndarray,
    b_o: np.ndarray | None,
    h_in: int,
    w_in: int,
    stride: int,
    pad: int,
    device: Any,
    ccfg: Any,
) -> Dict[str, Any]:
    """Prepare a Conv2d layer for fast traced ttnn execution (1x1 -> linear, 3x3 -> ttnn.conv2d)."""
    c_out, c_in, kh, kw = w_oihw.shape
    h_out = (h_in + 2 * pad - kh) // stride + 1
    w_out = (w_in + 2 * pad - kw) // stride + 1
    if kh == 1 and kw == 1 and stride == 1 and pad == 0:
        w2 = w_oihw.reshape(c_out, c_in)
        return {
            "kind": "1x1",
            "w": _to_tt_weight(w2, device, ttnn.bfloat8_b),
            "b": _to_tt_vec(b_o, device) if b_o is not None else None,
            "h_in": h_in,
            "w_in": w_in,
            "h_out": h_out,
            "w_out": w_out,
            "c_in": c_in,
            "c_out": c_out,
        }

    w_t = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_oihw)), dtype=ttnn.bfloat16)
    b_t = (
        ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(b_o.reshape(1, 1, 1, c_out))), dtype=ttnn.bfloat16)
        if b_o is not None
        else None
    )
    conv_cfg = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat8_b)
    return {
        "kind": "conv2d",
        "w": w_t,
        "b": b_t,
        "h_in": h_in,
        "w_in": w_in,
        "h_out": h_out,
        "w_out": w_out,
        "c_in": c_in,
        "c_out": c_out,
        "kh": kh,
        "kw": kw,
        "stride": stride,
        "pad": pad,
        "conv_cfg": conv_cfg,
        "ccfg": ccfg,
        "prepared": False,
    }


def _run_conv_layer(x_nhwc_flat: Any, lyr: Dict[str, Any], device: Any, ccfg: Any, act: str = "none") -> Any:
    """Execute a prepared Conv2d layer on flat [1, 1, H*W, C] TILE_LAYOUT tensor."""
    if lyr["kind"] == "1x1":
        y = ttnn.linear(x_nhwc_flat, lyr["w"], bias=lyr["b"], compute_kernel_config=ccfg)
    else:
        x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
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
            stride=(lyr["stride"], lyr["stride"]),
            padding=(lyr["pad"], lyr["pad"]),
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

    if act == "silu":
        return ttnn.silu(y)
    if act == "relu":
        return ttnn.relu(y)
    return y


def _run_max_pool2d(
    x_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    h_out: int,
    w_out: int,
) -> Any:
    """Execute native ``ttnn.max_pool2d`` on flat [1, 1, H*W, C] TILE_LAYOUT tensor."""
    x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
    y = ttnn.max_pool2d(
        input_tensor=x_rm,
        batch_size=1,
        input_h=h_in,
        input_w=w_in,
        channels=c_in,
        kernel_size=[kernel_size[0], kernel_size[1]],
        stride=[stride[0], stride[1]],
        padding=[padding[0], padding[1]],
        dilation=[1, 1],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_layout=ttnn.TILE_LAYOUT,
    )
    if tuple(y.shape) != (1, 1, h_out * w_out, c_in):
        y = ttnn.reshape(y, (1, 1, h_out * w_out, c_in))
    return y


def _run_avg_pool2d(
    x_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    h_out: int,
    w_out: int,
    ccfg: Any,
) -> Any:
    """Execute native ``ttnn.avg_pool2d`` on flat [1, 1, H*W, C] TILE_LAYOUT tensor."""
    x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
    y = ttnn.avg_pool2d(
        input_tensor=x_rm,
        batch_size=1,
        input_h=h_in,
        input_w=w_in,
        channels=c_in,
        kernel_size=[kernel_size[0], kernel_size[1]],
        stride=[stride[0], stride[1]],
        padding=[padding[0], padding[1]],
        count_include_pad=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ccfg,
        output_layout=ttnn.TILE_LAYOUT,
    )
    if tuple(y.shape) != (1, 1, h_out * w_out, c_in):
        y = ttnn.reshape(y, (1, 1, h_out * w_out, c_in))
    return y


def _run_upsample(
    x_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    scale_h: int,
    scale_w: int,
    mode: str,
    upsample_ccfg: Any,
) -> Any:
    """Execute native ``ttnn.upsample`` (nearest or bilinear) on flat [1, 1, H*W, C]."""
    x_rm = ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT)
    x_4d = ttnn.reshape(x_rm, (1, h_in, w_in, c_in))
    if mode == "bilinear":
        y_4d = ttnn.upsample(
            x_4d,
            scale_factor=(scale_h, scale_w),
            mode="bilinear",
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=upsample_ccfg,
        )
    else:
        y_4d = ttnn.upsample(
            x_4d,
            scale_factor=(scale_h, scale_w),
            mode="nearest",
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    h_out = h_in * scale_h
    w_out = w_in * scale_w
    y_flat = ttnn.reshape(y_4d, (1, 1, h_out * w_out, c_in))
    return ttnn.to_layout(y_flat, ttnn.TILE_LAYOUT)


def _run_grid_sample(
    x_nhwc_flat: Any,
    grid_nhwc_flat: Any,
    h_in: int,
    w_in: int,
    c_in: int,
    h_out: int,
    w_out: int,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> Any:
    """Execute native ``ttnn.grid_sample`` on flat [1, 1, H*W, C] feature & [1, 1, Ho*Wo, 2] grid."""
    grid_eff = grid_nhwc_flat
    if padding_mode == "border":
        # ttnn.grid_sample implements padding_mode='zeros'; clamping normalized coords
        # to edge pixel centers reproduces PyTorch padding_mode='border' identically.
        if align_corners:
            grid_eff = ttnn.clamp(grid_eff, -1.0, 1.0)
        elif h_in == w_in:
            lim = float(w_in - 1) / float(w_in)
            grid_eff = ttnn.clamp(grid_eff, -lim, lim)
        else:
            gx = ttnn.slice(grid_eff, [0, 0, 0, 0], [1, 1, h_out * w_out, 1])
            gy = ttnn.slice(grid_eff, [0, 0, 0, 1], [1, 1, h_out * w_out, 2])
            lim_x = float(w_in - 1) / float(w_in)
            lim_y = float(h_in - 1) / float(h_in)
            grid_eff = ttnn.concat(
                [ttnn.clamp(gx, -lim_x, lim_x), ttnn.clamp(gy, -lim_y, lim_y)],
                dim=-1,
            )

    x_4d = ttnn.reshape(ttnn.to_layout(x_nhwc_flat, ttnn.ROW_MAJOR_LAYOUT), (1, h_in, w_in, c_in))
    g_rm = ttnn.to_layout(grid_eff, ttnn.ROW_MAJOR_LAYOUT)
    g_4d = ttnn.typecast(ttnn.reshape(g_rm, (1, h_out, w_out, 2)), ttnn.float32)
    y_4d = ttnn.grid_sample(
        x_4d,
        g_4d,
        mode=mode,
        padding_mode="zeros",
        align_corners=align_corners,
    )
    y_flat = ttnn.reshape(y_4d, (1, 1, h_out * w_out, c_in))
    return ttnn.to_layout(y_flat, ttnn.TILE_LAYOUT)


def _bench_traced(
    device: Any,
    fn_body: Callable[[Any], Any],
    x_torch: torch.Tensor,
    golden_np: np.ndarray,
    iters: int,
    out_transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Tuple[float, float, float]:
    """Warm up, verify PCC vs golden, capture a ttnn trace, and time device + E2E latency."""
    x_dev = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Warmup eager (compiles kernels and prepares conv weights on device)
    y_warm = fn_body(x_dev)
    ttnn.synchronize_device(device)
    y_np = ttnn.to_torch(y_warm).float().numpy()
    if out_transform is not None:
        y_np = out_transform(y_np)
    pcc = compute_pcc(y_np, golden_np)
    ttnn.deallocate(y_warm)

    # Second warmup after conv weight preparation before trace capture
    y_warm2 = fn_body(x_dev)
    ttnn.synchronize_device(device)
    ttnn.deallocate(y_warm2)

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y_tr = fn_body(x_dev)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.synchronize_device(device)

    for _ in range(5):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    dev_us = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        x_h = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(x_h, x_dev)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        _ = ttnn.to_torch(y_tr)
    e2e_us = (time.perf_counter() - t0) * 1e6 / iters

    ttnn.release_trace(device, tid)
    ttnn.deallocate(x_dev)
    ttnn.deallocate(y_tr)
    return dev_us, e2e_us, pcc


def _build_yolox_ttnn(model: Any, device: Any, ccfg: Any) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _prep_conv2d_layer(wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg)

    def p_csp(mod: Any, h: int, w: int) -> Dict[str, Any]:
        return {
            "cv1": p_cb(mod.cv1, h, w),
            "cv2": p_cb(mod.cv2, h, w),
            "bt1": p_cb(mod.bt1, h, w),
            "bt2": p_cb(mod.bt2, h, w),
            "cv3": p_cb(mod.cv3, h, w),
        }

    d2 = p_cb(model.down2, 16, 16)
    c3 = p_csp(model.csp3, 8, 8)
    d3 = p_cb(model.down3, 8, 8)
    c4 = p_csp(model.csp4, 4, 4)
    d4 = p_cb(model.down4, 4, 4)
    c5 = p_csp(model.csp5, 4, 4)
    hs = p_cb(model.head_stem, 4, 4)
    hc = p_cb(model.head_cls, 4, 4)
    ho = _prep_conv2d_layer(
        model.head_out.weight.detach().cpu().numpy(),
        model.head_out.bias.detach().cpu().numpy(),
        4, 4, 1, 0, device, ccfg,
    )

    def run_csp(x: Any, c: Dict[str, Any]) -> Any:
        a = _run_conv_layer(x, c["cv1"], device, ccfg, "silu")
        a = ttnn.add(a, _run_conv_layer(_run_conv_layer(a, c["bt1"], device, ccfg, "silu"), c["bt2"], device, ccfg, "silu"))
        b = _run_conv_layer(x, c["cv2"], device, ccfg, "silu")
        return _run_conv_layer(ttnn.concat([a, b], dim=-1), c["cv3"], device, ccfg, "silu")

    def forward(x: Any) -> Any:
        h = run_csp(_run_conv_layer(x, d2, device, ccfg, "silu"), c3)
        h = run_csp(_run_conv_layer(h, d3, device, ccfg, "silu"), c4)
        h = run_csp(_run_conv_layer(h, d4, device, ccfg, "silu"), c5)
        h = _run_conv_layer(_run_conv_layer(h, hs, device, ccfg, "silu"), hc, device, ccfg, "silu")
        return _run_conv_layer(h, ho, device, ccfg, "none")

    return forward, lambda arr: arr.reshape(1, 4, 4, 96).transpose(0, 3, 1, 2)


def _build_meteor2_ttnn(model: Any, device: Any, ccfg: Any) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _prep_conv2d_layer(wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg)

    def p_rb(blk: Any, h: int, w: int) -> Dict[str, Any]:
        s = blk.conv1.conv.stride[0]
        ho, wo = (h + 2 - 3) // s + 1, (w + 2 - 3) // s + 1
        w2, b2 = _fold_conv_bn_fp32(blk.conv2, blk.bn2)
        d = {"c1": p_cb(blk.conv1, h, w), "c2": _prep_conv2d_layer(w2, b2, ho, wo, 1, 1, device, ccfg), "down": None}
        if blk.down is not None:
            wd, bd = _fold_conv_bn_fp32(blk.down[0], blk.down[1])
            d["down"] = _prep_conv2d_layer(wd, bd, h, w, blk.down[0].stride[0], 0, device, ccfg)
        return d

    l20 = p_rb(model.layer2_0, 16, 16)
    l21 = p_rb(model.layer2_1, 8, 8)
    l30 = p_rb(model.layer3_0, 8, 8)
    l31 = p_rb(model.layer3_1, 4, 4)
    l40 = p_rb(model.layer4_0, 4, 4)
    l41 = p_rb(model.layer4_1, 4, 4)
    fl = p_cb(model.fpn_lat, 4, 4)
    ff = p_cb(model.fpn_fuse, 4, 4)
    bd1 = p_cb(model.bev_dec1, 4, 4)
    bd2 = p_cb(model.bev_dec2, 4, 4)
    bd3 = p_cb(model.bev_dec3, 4, 4)
    hl = _prep_conv2d_layer(model.head_lane.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    hd = _prep_conv2d_layer(model.head_depth.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    hb = _prep_conv2d_layer(model.head_det3d.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    he = _prep_conv2d_layer(model.head_e2e.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)

    def run_rb(x: Any, rb: Dict[str, Any]) -> Any:
        skip = _run_conv_layer(x, rb["down"], device, ccfg, "none") if rb["down"] is not None else x
        h = _run_conv_layer(_run_conv_layer(x, rb["c1"], device, ccfg, "relu"), rb["c2"], device, ccfg, "none")
        return ttnn.relu(ttnn.add(h, skip))

    def forward(x: Any) -> Any:
        h = run_rb(run_rb(x, l20), l21)
        h = run_rb(run_rb(h, l30), l31)
        h = run_rb(run_rb(h, l40), l41)
        f = _run_conv_layer(_run_conv_layer(h, fl, device, ccfg, "relu"), ff, device, ccfg, "relu")
        b = _run_conv_layer(
            _run_conv_layer(_run_conv_layer(f, bd1, device, ccfg, "relu"), bd2, device, ccfg, "relu"),
            bd3, device, ccfg, "relu",
        )
        return ttnn.concat(
            [
                _run_conv_layer(b, hl, device, ccfg, "none"),
                _run_conv_layer(b, hd, device, ccfg, "none"),
                _run_conv_layer(b, hb, device, ccfg, "none"),
                _run_conv_layer(b, he, device, ccfg, "none"),
            ],
            dim=-1,
        )

    return forward, lambda arr: arr.reshape(1, 4, 4, 128).transpose(0, 3, 1, 2)


def _build_bevformer_ttnn(model: Any, device: Any, ccfg: Any) -> Callable[[Any], Any]:
    seq = 128
    dim = 256
    hq = 8
    dh = 32
    scale = 1.0 / math.sqrt(float(dh))
    layers = []
    for lyr in model.layers:
        layers.append({
            "n1w": _to_tt_vec(lyr.norm1.weight.detach().cpu().numpy(), device),
            "n1b": _to_tt_vec(lyr.norm1.bias.detach().cpu().numpy(), device),
            "wq": _to_tt_weight(lyr.wq.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wk": _to_tt_weight(lyr.wk.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wv": _to_tt_weight(lyr.wv.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wo": _to_tt_weight(lyr.wo.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "n2w": _to_tt_vec(lyr.norm2.weight.detach().cpu().numpy(), device),
            "n2b": _to_tt_vec(lyr.norm2.bias.detach().cpu().numpy(), device),
            "fc1": _to_tt_weight(lyr.fc1.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "fc2": _to_tt_weight(lyr.fc2.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
        })
    fnw = _to_tt_vec(model.final_norm.weight.detach().cpu().numpy(), device)
    fnb = _to_tt_vec(model.final_norm.bias.detach().cpu().numpy(), device)
    w_cls = _to_tt_weight(model.cls_head.weight.detach().cpu().numpy(), device, ttnn.bfloat16)
    w_reg = _to_tt_weight(model.reg_head.weight.detach().cpu().numpy(), device, ttnn.bfloat16)

    def forward(x: Any) -> Any:
        h = x
        for b in layers:
            n1 = ttnn.layer_norm(h, weight=b["n1w"], bias=b["n1b"], epsilon=1e-5, compute_kernel_config=ccfg)
            q = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wq"], compute_kernel_config=ccfg), (1, seq, hq, dh)), 1, 2)
            k = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wk"], compute_kernel_config=ccfg), (1, seq, hq, dh)), 1, 2)
            v = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wv"], compute_kernel_config=ccfg), (1, seq, hq, dh)), 1, 2)
            attn = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale, compute_kernel_config=ccfg)
            attn = ttnn.reshape(ttnn.transpose(attn, 1, 2), (1, seq, dim))
            h = ttnn.add(h, ttnn.linear(attn, b["wo"], compute_kernel_config=ccfg))
            n2 = ttnn.layer_norm(h, weight=b["n2w"], bias=b["n2b"], epsilon=1e-5, compute_kernel_config=ccfg)
            h = ttnn.add(h, ttnn.linear(ttnn.relu(ttnn.linear(n2, b["fc1"], compute_kernel_config=ccfg)), b["fc2"], compute_kernel_config=ccfg))
        n = ttnn.layer_norm(h, weight=fnw, bias=fnb, epsilon=1e-5, compute_kernel_config=ccfg)
        return ttnn.concat(
            [ttnn.linear(n, w_cls, compute_kernel_config=ccfg), ttnn.linear(n, w_reg, compute_kernel_config=ccfg)],
            dim=-1,
        )

    return forward


def _build_vla_ttnn(model: Any, seq: int, device: Any, ccfg: Any) -> Callable[[Any], Any]:
    blk0 = model.layers[0]
    hq, hkv, dh = blk0.num_q_heads, blk0.num_kv_heads, blk0.head_dim
    q_dim = hq * dh
    glu_act = blk0.glu_act
    causal = blk0.causal
    scale = 1.0 / math.sqrt(float(dh))
    cos_t, sin_t = _make_rope_cos_sin(seq, dh, blk0.rope_theta, device)
    causal_mask_dev = (
        ttnn.from_torch(
            torch.triu(torch.full((1, 1, seq, seq), -1e9, dtype=torch.bfloat16), diagonal=1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        if causal
        else None
    )

    w_in = _to_tt_weight(model.in_proj.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b) if model.in_proj is not None else None
    fnw = _to_tt_vec(model.final_norm.weight.detach().cpu().numpy(), device)
    w_out = _to_tt_weight(model.out_proj.weight.detach().cpu().numpy(), device, ttnn.bfloat16)

    layers = []
    for lyr in model.layers:
        layers.append({
            "n1": _to_tt_vec(lyr.norm1.weight.detach().cpu().numpy(), device),
            "wq": _to_tt_weight(lyr.wq.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wk": _to_tt_weight(lyr.wk.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wv": _to_tt_weight(lyr.wv.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wo": _to_tt_weight(lyr.wo.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "n2": _to_tt_vec(lyr.norm2.weight.detach().cpu().numpy(), device),
            "wg": _to_tt_weight(lyr.w_gate.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wu": _to_tt_weight(lyr.w_up.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wd": _to_tt_weight(lyr.w_down.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
        })

    def forward(x: Any) -> Any:
        h = ttnn.linear(x, w_in, compute_kernel_config=ccfg) if w_in is not None else x
        for b in layers:
            n1 = ttnn.rms_norm(h, weight=b["n1"], epsilon=1e-6, compute_kernel_config=ccfg)
            q = _apply_rope_ttnn(
                ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wq"], compute_kernel_config=ccfg), (1, seq, hq, dh)), 1, 2),
                cos_t, sin_t, dh,
            )
            k = _apply_rope_ttnn(
                ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wk"], compute_kernel_config=ccfg), (1, seq, hkv, dh)), 1, 2),
                cos_t, sin_t, dh,
            )
            v = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wv"], compute_kernel_config=ccfg), (1, seq, hkv, dh)), 1, 2)
            rep = hq // hkv
            if rep > 1:
                k = ttnn.repeat_interleave(k, rep, dim=1)
                v = ttnn.repeat_interleave(v, rep, dim=1)
            scores = ttnn.mul(ttnn.matmul(q, ttnn.transpose(k, 2, 3), compute_kernel_config=ccfg), scale)
            if causal_mask_dev is not None:
                scores = ttnn.add(scores, causal_mask_dev)
            probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ccfg)
            attn = ttnn.reshape(ttnn.transpose(ttnn.matmul(probs, v, compute_kernel_config=ccfg), 1, 2), (1, seq, q_dim))
            h = ttnn.add(h, ttnn.linear(attn, b["wo"], compute_kernel_config=ccfg))

            n2 = ttnn.rms_norm(h, weight=b["n2"], epsilon=1e-6, compute_kernel_config=ccfg)
            g_lin = ttnn.linear(n2, b["wg"], compute_kernel_config=ccfg)
            g = ttnn.gelu(g_lin) if glu_act == "gelu" else ttnn.silu(g_lin)
            u = ttnn.linear(n2, b["wu"], compute_kernel_config=ccfg)
            h = ttnn.add(h, ttnn.linear(ttnn.mul(g, u), b["wd"], compute_kernel_config=ccfg))
        return ttnn.linear(ttnn.rms_norm(h, weight=fnw, epsilon=1e-6, compute_kernel_config=ccfg), w_out, compute_kernel_config=ccfg)

    return forward


# =============================================================================
# E2E tt-nn Traced Builders (--suite e2e, apples-to-apples BFP8 HiFi2)
# =============================================================================


def _build_yolox_e2e_ttnn(
    model: Any,
    device: Any,
    ccfg: Any,
    upsample_ccfg: Any,
) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    """Build tt-nn Traced YOLOX-S E2E (32x32 Stem + MaxPool2d SPPF + PAFPN Resize + Decoupled Heads)."""
    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _prep_conv2d_layer(wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg)

    def p_csp(mod: Any, h: int, w: int) -> Dict[str, Any]:
        return {
            "cv1": p_cb(mod.cv1, h, w),
            "cv2": p_cb(mod.cv2, h, w),
            "bt1": p_cb(mod.bt1, h, w),
            "bt2": p_cb(mod.bt2, h, w),
            "cv3": p_cb(mod.cv3, h, w),
        }

    stem_c = p_cb(model.stem_conv, 32, 32)
    d2 = p_cb(model.down2, 16, 16)
    c3 = p_csp(model.csp3, 8, 8)
    d3 = p_cb(model.down3, 8, 8)
    c4 = p_csp(model.csp4, 4, 4)
    d4 = p_cb(model.down4, 4, 4)
    c5 = p_csp(model.csp5, 4, 4)

    sppf1 = p_cb(model.sppf_cv1, 4, 4)
    sppf2 = p_cb(model.sppf_cv2, 4, 4)

    fpn5 = p_cb(model.fpn_lat5, 4, 4)
    pan3_l = p_csp(model.pan_p3, 8, 8)
    bu_d = p_cb(model.bu_down, 8, 8)
    pan4_l = p_csp(model.pan_p4, 4, 4)

    hs = p_cb(model.head_stem, 4, 4)
    cls_c = p_cb(model.cls_conv, 4, 4)
    reg_c = p_cb(model.reg_conv, 4, 4)
    cls_o = _prep_conv2d_layer(
        model.cls_out.weight.detach().cpu().numpy(),
        model.cls_out.bias.detach().cpu().numpy(),
        4, 4, 1, 0, device, ccfg,
    )
    reg_o = _prep_conv2d_layer(
        model.reg_out.weight.detach().cpu().numpy(),
        model.reg_out.bias.detach().cpu().numpy(),
        4, 4, 1, 0, device, ccfg,
    )
    obj_o = _prep_conv2d_layer(
        model.obj_out.weight.detach().cpu().numpy(),
        model.obj_out.bias.detach().cpu().numpy(),
        4, 4, 1, 0, device, ccfg,
    )

    def run_csp(x: Any, c: Dict[str, Any]) -> Any:
        a = _run_conv_layer(x, c["cv1"], device, ccfg, "silu")
        a = ttnn.add(a, _run_conv_layer(_run_conv_layer(a, c["bt1"], device, ccfg, "silu"), c["bt2"], device, ccfg, "silu"))
        b = _run_conv_layer(x, c["cv2"], device, ccfg, "silu")
        return _run_conv_layer(ttnn.concat([a, b], dim=-1), c["cv3"], device, ccfg, "silu")

    def forward(x: Any) -> Any:
        s = _run_max_pool2d(
            _run_conv_layer(x, stem_c, device, ccfg, "silu"),
            32, 32, 64, (2, 2), (2, 2), (0, 0), 16, 16,
        )
        p3 = run_csp(_run_conv_layer(s, d2, device, ccfg, "silu"), c3)
        p4 = run_csp(_run_conv_layer(p3, d3, device, ccfg, "silu"), c4)
        c5_f = run_csp(_run_conv_layer(p4, d4, device, ccfg, "silu"), c5)

        y0 = _run_conv_layer(c5_f, sppf1, device, ccfg, "silu")
        y1 = _run_max_pool2d(y0, 4, 4, 256, (5, 5), (1, 1), (2, 2), 4, 4)
        y2 = _run_max_pool2d(y1, 4, 4, 256, (5, 5), (1, 1), (2, 2), 4, 4)
        y3 = _run_max_pool2d(y2, 4, 4, 256, (5, 5), (1, 1), (2, 2), 4, 4)
        sppf = _run_conv_layer(ttnn.concat([y0, y1, y2, y3], dim=-1), sppf2, device, ccfg, "silu")

        lat5 = _run_conv_layer(sppf, fpn5, device, ccfg, "silu")
        up5 = _run_upsample(lat5, 4, 4, 128, 2, 2, "nearest", upsample_ccfg)
        pan3 = run_csp(ttnn.concat([up5, p3], dim=-1), pan3_l)
        bu = _run_conv_layer(pan3, bu_d, device, ccfg, "silu")
        pan4 = run_csp(ttnn.concat([bu, lat5], dim=-1), pan4_l)

        h_s = _run_conv_layer(pan4, hs, device, ccfg, "silu")
        cls_f = _run_conv_layer(h_s, cls_c, device, ccfg, "silu")
        reg_f = _run_conv_layer(h_s, reg_c, device, ccfg, "silu")
        return ttnn.concat(
            [
                _run_conv_layer(cls_f, cls_o, device, ccfg, "none"),
                _run_conv_layer(reg_f, reg_o, device, ccfg, "none"),
                _run_conv_layer(reg_f, obj_o, device, ccfg, "none"),
            ],
            dim=-1,
        )

    return forward, lambda arr: arr.reshape(1, 4, 4, 96).transpose(0, 3, 1, 2)


def _build_meteor2_e2e_ttnn(
    model: Any,
    device: Any,
    ccfg: Any,
    upsample_ccfg: Any,
) -> Tuple[Callable[[Any], Any], Callable[[np.ndarray], np.ndarray]]:
    """Build tt-nn Traced METEOR 2 E2E (MaxPool2d + Bilinear Resize + GridSample BEV Lift + 4 Heads)."""
    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _prep_conv2d_layer(wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg)

    def p_rb(blk: Any, h: int, w: int) -> Dict[str, Any]:
        s = blk.conv1.conv.stride[0]
        ho, wo = (h + 2 - 3) // s + 1, (w + 2 - 3) // s + 1
        w2, b2 = _fold_conv_bn_fp32(blk.conv2, blk.bn2)
        d = {"c1": p_cb(blk.conv1, h, w), "c2": _prep_conv2d_layer(w2, b2, ho, wo, 1, 1, device, ccfg), "down": None}
        if blk.down is not None:
            wd, bd = _fold_conv_bn_fp32(blk.down[0], blk.down[1])
            d["down"] = _prep_conv2d_layer(wd, bd, h, w, blk.down[0].stride[0], 0, device, ccfg)
        return d

    l20 = p_rb(model.layer2_0, 8, 8)
    l30 = p_rb(model.layer3_0, 8, 8)
    l31 = p_rb(model.layer3_1, 4, 4)
    l40 = p_rb(model.layer4_0, 4, 4)
    l41 = p_rb(model.layer4_1, 4, 4)

    fl4 = p_cb(model.fpn_lat4, 4, 4)
    fl2 = p_cb(model.fpn_lat2, 8, 8)
    ff = p_cb(model.fpn_fuse, 8, 8)

    grid_proj = _prep_conv2d_layer(
        model.bev_grid_proj.weight.detach().cpu().numpy(), None, 8, 8, 1, 0, device, ccfg
    )
    bd1 = p_cb(model.bev_dec1, 4, 4)
    bd2 = p_cb(model.bev_dec2, 4, 4)
    bd3 = p_cb(model.bev_dec3, 4, 4)
    hl = _prep_conv2d_layer(model.head_lane.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    hd = _prep_conv2d_layer(model.head_depth.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    hb = _prep_conv2d_layer(model.head_det3d.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)
    he = _prep_conv2d_layer(model.head_e2e.weight.detach().cpu().numpy(), None, 4, 4, 1, 0, device, ccfg)

    def run_rb(x: Any, rb: Dict[str, Any]) -> Any:
        skip = _run_conv_layer(x, rb["down"], device, ccfg, "none") if rb["down"] is not None else x
        h = _run_conv_layer(_run_conv_layer(x, rb["c1"], device, ccfg, "relu"), rb["c2"], device, ccfg, "none")
        return ttnn.relu(ttnn.add(h, skip))

    def forward(x: Any) -> Any:
        c2 = run_rb(_run_max_pool2d(x, 16, 16, 64, (2, 2), (2, 2), (0, 0), 8, 8), l20)
        c3 = run_rb(run_rb(c2, l30), l31)
        c4 = run_rb(run_rb(c3, l40), l41)

        p4 = _run_conv_layer(c4, fl4, device, ccfg, "relu")
        p4_up = _run_upsample(p4, 4, 4, 160, 2, 2, "bilinear", upsample_ccfg)
        fpn = _run_conv_layer(ttnn.add(p4_up, _run_conv_layer(c2, fl2, device, ccfg, "relu")), ff, device, ccfg, "relu")

        bev_grid = ttnn.clamp(_run_conv_layer(fpn, grid_proj, device, ccfg, "none"), -0.95, 0.95)
        bev_lifted = _run_grid_sample(
            fpn,
            bev_grid,
            8, 8, 160, 8, 8,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        bev_p = _run_max_pool2d(bev_lifted, 8, 8, 160, (2, 2), (2, 2), (0, 0), 4, 4)
        b = _run_conv_layer(
            _run_conv_layer(_run_conv_layer(bev_p, bd1, device, ccfg, "relu"), bd2, device, ccfg, "relu"),
            bd3, device, ccfg, "relu",
        )
        return ttnn.concat(
            [
                _run_conv_layer(b, hl, device, ccfg, "none"),
                _run_conv_layer(b, hd, device, ccfg, "none"),
                _run_conv_layer(b, hb, device, ccfg, "none"),
                _run_conv_layer(b, he, device, ccfg, "none"),
            ],
            dim=-1,
        )

    return forward, lambda arr: arr.reshape(1, 4, 4, 128).transpose(0, 3, 1, 2)


def _build_bevformer_e2e_ttnn(model: Any, device: Any, ccfg: Any) -> Callable[[Any], Any]:
    """Build tt-nn Traced BEVFormer-Small E2E (Conv Stem + AvgPool2d + 6L Self & CrossAttn)."""
    def p_cb(mod: Any, h: int, w: int) -> Dict[str, Any]:
        wf, bf = _fold_conv_bn_fp32(mod.conv, mod.bn)
        return _prep_conv2d_layer(wf, bf, h, w, mod.conv.stride[0], mod.conv.padding[0], device, ccfg)

    stem_c = p_cb(model.stem_conv, 16, 16)
    bev_p = p_cb(model.bev_proj, 8, 16)
    kv_d = p_cb(model.kv_down, 16, 16)

    sq = 128
    skv = 64
    blk0 = model.layers[0]
    hq = blk0.num_heads
    dh = blk0.head_dim
    dim = hq * dh
    scale = 1.0 / math.sqrt(float(dh))

    layers = []
    for lyr in model.layers:
        layers.append({
            "n1w": _to_tt_vec(lyr.norm1.weight.detach().cpu().numpy(), device),
            "n1b": _to_tt_vec(lyr.norm1.bias.detach().cpu().numpy(), device),
            "wq": _to_tt_weight(lyr.wq.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wk": _to_tt_weight(lyr.wk.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wv": _to_tt_weight(lyr.wv.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wo": _to_tt_weight(lyr.wo.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "ncqw": _to_tt_vec(lyr.norm_cq.weight.detach().cpu().numpy(), device),
            "ncqb": _to_tt_vec(lyr.norm_cq.bias.detach().cpu().numpy(), device),
            "nckvw": _to_tt_vec(lyr.norm_ckv.weight.detach().cpu().numpy(), device),
            "nckvb": _to_tt_vec(lyr.norm_ckv.bias.detach().cpu().numpy(), device),
            "wqc": _to_tt_weight(lyr.wq_c.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wkc": _to_tt_weight(lyr.wk_c.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "wvc": _to_tt_weight(lyr.wv_c.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "woc": _to_tt_weight(lyr.wo_c.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "n2w": _to_tt_vec(lyr.norm2.weight.detach().cpu().numpy(), device),
            "n2b": _to_tt_vec(lyr.norm2.bias.detach().cpu().numpy(), device),
            "fc1": _to_tt_weight(lyr.fc1.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
            "fc2": _to_tt_weight(lyr.fc2.weight.detach().cpu().numpy(), device, ttnn.bfloat8_b),
        })

    fnw = _to_tt_vec(model.final_norm.weight.detach().cpu().numpy(), device)
    fnb = _to_tt_vec(model.final_norm.bias.detach().cpu().numpy(), device)
    w_cls = _to_tt_weight(model.cls_head.weight.detach().cpu().numpy(), device, ttnn.bfloat16)
    w_reg = _to_tt_weight(model.reg_head.weight.detach().cpu().numpy(), device, ttnn.bfloat16)

    def forward(x: Any) -> Any:
        stem = _run_conv_layer(x, stem_c, device, ccfg, "relu")
        bev_pooled = _run_avg_pool2d(stem, 16, 16, 64, (2, 1), (2, 1), (0, 0), 8, 16, ccfg)
        bev_q = ttnn.reshape(_run_conv_layer(bev_pooled, bev_p, device, ccfg, "relu"), (1, sq, dim))
        img_kv = ttnn.reshape(_run_conv_layer(stem, kv_d, device, ccfg, "relu"), (1, skv, dim))

        h = bev_q
        for b in layers:
            # 1. Temporal Self-Attention (seq=128)
            n1 = ttnn.layer_norm(h, weight=b["n1w"], bias=b["n1b"], epsilon=1e-5, compute_kernel_config=ccfg)
            q = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wq"], compute_kernel_config=ccfg), (1, sq, hq, dh)), 1, 2)
            k = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wk"], compute_kernel_config=ccfg), (1, sq, hq, dh)), 1, 2)
            v = ttnn.transpose(ttnn.reshape(ttnn.linear(n1, b["wv"], compute_kernel_config=ccfg), (1, sq, hq, dh)), 1, 2)
            sa = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale, compute_kernel_config=ccfg)
            sa = ttnn.reshape(ttnn.transpose(sa, 1, 2), (1, sq, dim))
            h = ttnn.add(h, ttnn.linear(sa, b["wo"], compute_kernel_config=ccfg))

            # 2. Spatial Cross-Attention (seq_q=128, seq_kv=64)
            nq = ttnn.layer_norm(h, weight=b["ncqw"], bias=b["ncqb"], epsilon=1e-5, compute_kernel_config=ccfg)
            nkv = ttnn.layer_norm(img_kv, weight=b["nckvw"], bias=b["nckvb"], epsilon=1e-5, compute_kernel_config=ccfg)
            qc = ttnn.transpose(ttnn.reshape(ttnn.linear(nq, b["wqc"], compute_kernel_config=ccfg), (1, sq, hq, dh)), 1, 2)
            kc = ttnn.transpose(ttnn.reshape(ttnn.linear(nkv, b["wkc"], compute_kernel_config=ccfg), (1, skv, hq, dh)), 1, 2)
            vc = ttnn.transpose(ttnn.reshape(ttnn.linear(nkv, b["wvc"], compute_kernel_config=ccfg), (1, skv, hq, dh)), 1, 2)
            scores = ttnn.mul(ttnn.matmul(qc, ttnn.transpose(kc, 2, 3), compute_kernel_config=ccfg), scale)
            probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ccfg)
            ca = ttnn.reshape(ttnn.transpose(ttnn.matmul(probs, vc, compute_kernel_config=ccfg), 1, 2), (1, sq, dim))
            h = ttnn.add(h, ttnn.linear(ca, b["woc"], compute_kernel_config=ccfg))

            # 3. FFN
            n2 = ttnn.layer_norm(h, weight=b["n2w"], bias=b["n2b"], epsilon=1e-5, compute_kernel_config=ccfg)
            h = ttnn.add(h, ttnn.linear(ttnn.relu(ttnn.linear(n2, b["fc1"], compute_kernel_config=ccfg)), b["fc2"], compute_kernel_config=ccfg))

        n = ttnn.layer_norm(h, weight=fnw, bias=fnb, epsilon=1e-5, compute_kernel_config=ccfg)
        return ttnn.concat(
            [ttnn.linear(n, w_cls, compute_kernel_config=ccfg), ttnn.linear(n, w_reg, compute_kernel_config=ccfg)],
            dim=-1,
        )

    return forward


def _build_vla_euler_multistep_ttnn(
    step_model: Any,
    cond_table: np.ndarray,
    seq: int,
    device: Any,
    ccfg: Any,
) -> Callable[[Any], Any]:
    """Build a resident multi-step Euler ODE loop on tt-nn Traced sharing expert weights across steps."""
    expert_fn = _build_vla_ttnn(step_model.expert, seq=seq, device=device, ccfg=ccfg)
    dt = float(step_model.dt)
    cond_devs = [
        ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(cond_table[s], dtype=np.float32)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        for s in range(int(cond_table.shape[0]))
    ]

    def forward(x: Any) -> Any:
        h = x
        for cond_dev in cond_devs:
            vel = expert_fn(ttnn.add(h, cond_dev))
            h = ttnn.add(h, ttnn.mul(vel, dt))
        return h

    return forward


def run_ttnn_model(name: str, device: Any, ccfg: Any, iters_override: int | None = None) -> Dict[str, Any]:
    """Run one canonical benchmark model on Blackhole p150b via tt-nn Traced."""
    bspec = BENCHMARKS[name]
    iters = iters_override if iters_override is not None else bspec.default_iters
    model, x = bspec.factory()
    n_params = count_params(model)
    with torch.no_grad():
        golden = model(x).detach().cpu().numpy().astype(np.float32)

    out_transform = None
    if name == "yolox":
        fn, out_transform = _build_yolox_ttnn(model, device, ccfg)
        x_in = x.permute(0, 2, 3, 1).reshape(1, 1, 256, 64).contiguous()
    elif name == "meteor2":
        fn, out_transform = _build_meteor2_ttnn(model, device, ccfg)
        x_in = x.permute(0, 2, 3, 1).reshape(1, 1, 256, 64).contiguous()
    elif name == "bevformer":
        fn = _build_bevformer_ttnn(model, device, ccfg)
        x_in = x.contiguous()
    else:
        fn = _build_vla_ttnn(model, seq=int(x.shape[1]), device=device, ccfg=ccfg)
        x_in = x.contiguous()

    del model
    gc.collect()

    dev_us, e2e_us, pcc = _bench_traced(device, fn, x_in, golden, iters=iters, out_transform=out_transform)
    print(
        f"[tt-nn Traced] {bspec.display_name:26s} ({n_params / 1e6:6.2f}M) | "
        f"dev={dev_us:8.2f} us | e2e={e2e_us:8.2f} us ({1e6 / e2e_us:7.1f} Hz) | PCC={pcc:.6f}"
    )
    return {
        "name": name,
        "display_name": bspec.display_name,
        "params": n_params,
        "ttnn_dev_us": round(dev_us, 2),
        "ttnn_e2e_us": round(e2e_us, 2),
        "ttnn_hz": round(1e6 / e2e_us, 1),
        "ttnn_pcc": round(pcc, 6),
    }


def run_ttnn_e2e_model(
    name: str,
    device: Any,
    ccfg: Any,
    upsample_ccfg: Any,
    iters_override: int | None = None,
) -> Dict[str, Any]:
    """Run one full E2E benchmark workload from ``benchmarks.e2e_models`` via tt-nn Traced."""
    from benchmarks import e2e_models

    bspec = e2e_models.E2E_BENCHMARKS[name]
    iters = iters_override if iters_override is not None else bspec.default_iters

    out_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None
    if name in ("pi05_e2e_10step", "groot_n17_e2e_4step"):
        mod_factory = (
            e2e_models.build_pi05_e2e_10step_module
            if name == "pi05_e2e_10step"
            else e2e_models.build_groot_n17_e2e_4step_module
        )
        step_model, x_init, cond_table = mod_factory()
        n_params = count_params(step_model)
        with torch.no_grad():
            g_cur = x_init.clone()
            for s in range(int(cond_table.shape[0])):
                g_cur = step_model(g_cur, torch.from_numpy(cond_table[s]))
            golden = g_cur.detach().cpu().numpy().astype(np.float32)

        fn = _build_vla_euler_multistep_ttnn(
            step_model, cond_table=cond_table, seq=int(x_init.shape[1]), device=device, ccfg=ccfg
        )
        x_in = x_init.contiguous()
        del step_model
        gc.collect()
    else:
        model, x = bspec.factory()
        n_params = count_params(model)
        with torch.no_grad():
            golden = model(x).detach().cpu().numpy().astype(np.float32)

        if name == "yolox_e2e":
            fn, out_transform = _build_yolox_e2e_ttnn(model, device, ccfg, upsample_ccfg)
            _, c_in, h_in, w_in = x.shape
            x_in = x.permute(0, 2, 3, 1).reshape(1, 1, h_in * w_in, c_in).contiguous()
        elif name == "meteor2_e2e":
            fn, out_transform = _build_meteor2_e2e_ttnn(model, device, ccfg, upsample_ccfg)
            _, c_in, h_in, w_in = x.shape
            x_in = x.permute(0, 2, 3, 1).reshape(1, 1, h_in * w_in, c_in).contiguous()
        elif name == "bevformer_e2e":
            fn = _build_bevformer_e2e_ttnn(model, device, ccfg)
            _, c_in, h_in, w_in = x.shape
            x_in = x.permute(0, 2, 3, 1).reshape(1, 1, h_in * w_in, c_in).contiguous()
        else:
            raise ValueError(f"Unsupported E2E tt-nn benchmark {name!r}")

        del model
        gc.collect()

    dev_us, e2e_us, pcc = _bench_traced(device, fn, x_in, golden, iters=iters, out_transform=out_transform)
    print(
        f"[tt-nn Traced E2E] {bspec.display_name:34s} ({n_params / 1e6:6.2f}M, {bspec.trip_count:2d}x) | "
        f"dev={dev_us:9.2f} us | e2e={e2e_us:9.2f} us ({1e6 / e2e_us:7.1f} Hz) | PCC={pcc:.6f}"
    )
    return {
        "name": name,
        "suite": "e2e",
        "display_name": bspec.display_name,
        "trip_count": int(bspec.trip_count),
        "params": n_params,
        "ttnn_dev_us": round(dev_us, 2),
        "ttnn_e2e_us": round(e2e_us, 2),
        "ttnn_hz": round(1e6 / e2e_us, 1),
        "ttnn_pcc": round(pcc, 6),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``benchmarks/bench_ttnn.py``."""
    parser = argparse.ArgumentParser(description="Head-to-head tt-nn Traced baseline on Blackhole p150b")
    parser.add_argument(
        "--suite",
        choices=["submodules", "e2e"],
        default="submodules",
        help="Benchmark suite to run (default: submodules)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model names in the selected suite (defaults to all models in suite)",
    )
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for running tt-nn Traced baselines on Blackhole p150b."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.suite == "e2e":
        from benchmarks.e2e_models import E2E_BENCHMARKS, E2E_ORDER

        valid_models = list(E2E_ORDER)
        selected_models = list(E2E_ORDER) if args.models is None else list(args.models)
        unknown = [m for m in selected_models if m not in E2E_BENCHMARKS]
    else:
        valid_models = list(BENCHMARK_ORDER)
        selected_models = list(BENCHMARK_ORDER) if args.models is None else list(args.models)
        unknown = [m for m in selected_models if m not in BENCHMARKS]

    if unknown:
        parser.error(f"Unknown model(s) for --suite {args.suite}: {unknown}; valid: {valid_models}")

    if ttnn is None:
        raise RuntimeError(
            "ttnn is not installed in this Python environment. "
            "Activate tt-metal via 'source /home/ubuntu/experiments/tt-models/bin/tt-env.sh'."
        )

    trace_bytes = (128 if args.suite == "e2e" else 64) * 1024 * 1024
    l1_small_bytes = 131072 if args.suite == "e2e" else 65536
    device = ttnn.open_device(
        device_id=0,
        dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH),
        l1_small_size=l1_small_bytes,
        trace_region_size=trace_bytes,
    )
    try:
        ccfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        upsample_ccfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
        )
        grid = device.compute_with_storage_grid_size()
        print(f"[tt-nn] Blackhole p150b ETH {grid.x}x{grid.y} = {grid.x * grid.y} cores, BFP8 HiFi2 (suite={args.suite})")

        results: List[Dict[str, Any]] = []
        for m in selected_models:
            if args.suite == "e2e":
                results.append(run_ttnn_e2e_model(m, device, ccfg, upsample_ccfg, iters_override=args.iters))
            else:
                results.append(run_ttnn_model(m, device, ccfg, iters_override=args.iters))
            gc.collect()
    finally:
        ttnn.close_device(device)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
