#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Head-to-Head Baseline: Real tt-nn (tt-metal) on Blackhole p150b for the EXACT same
6-Layer DiffusionActionTransformer weights & inputs.

Must be executed inside `source /home/ubuntu/experiments/tt-models/bin/tt-env.sh`
and wrapped in `/home/ubuntu/experiments/tt-models/bin/devrun` (with `--reset`
before switching between bare-metal tt-auturbo and tt-metal).

Measures:
  1. Standard eager tt-nn (ETH 12x10 dispatch, BFP8/BF16 TILE_LAYOUT, HiFi2)
  2. Traced tt-nn (ttnn.begin_trace_capture / ttnn.execute_trace, warm device replay)
  3. End-to-end host->device->host latency and numerical PCC vs PyTorch FP32 golden
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import ttnn


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    d = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / d) if d > 0.0 else 1.0


def _to_tt_weight(arr_out_in: np.ndarray, device, dtype):
    # ttnn.linear expects weight [K, N] when transpose_b=False, or [N, K] with transpose_b=True.
    t = torch.from_numpy(np.ascontiguousarray(arr_out_in.T))
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _to_tt_vec(arr: np.ndarray, device):
    t = torch.from_numpy(np.ascontiguousarray(arr.reshape(1, -1)))
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _make_rope_cos_sin(seq: int, head_dim: int, theta: float, device):
    half = head_dim // 2
    pos = np.arange(seq, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    ang = pos * inv_freq[None, :]
    c = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1).astype(np.float32)
    s = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1).astype(np.float32)
    # Broadcast across heads: [1, 1, seq, head_dim]
    cos_t = ttnn.from_torch(torch.from_numpy(c).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sin_t = ttnn.from_torch(torch.from_numpy(s).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    return cos_t, sin_t


def _apply_rope_ttnn(x_4d, cos_t, sin_t, head_dim: int):
    # x_4d: [1, H, S, head_dim] -> split-half rotate: [x1*c - x2*s, x2*c + x1*s]
    half = head_dim // 2
    x1 = ttnn.slice(x_4d, [0, 0, 0, 0], [1, x_4d.shape[1], x_4d.shape[2], half])
    x2 = ttnn.slice(x_4d, [0, 0, 0, half], [1, x_4d.shape[1], x_4d.shape[2], head_dim])
    neg_x2 = ttnn.neg(x2)
    rot = ttnn.concat([neg_x2, x1], dim=3)
    return ttnn.add(ttnn.mul(x_4d, cos_t), ttnn.mul(rot, sin_t))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("/home/ubuntu/experiments/tt-auturbo/build/diffusion_transformer"))
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--q-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dtype", choices=["bfp8", "bf16"], default="bfp8")
    args = parser.parse_args()

    raw = np.load(args.dir / "raw_weights.npz")
    x_np = np.fromfile(args.dir / "input.f32", dtype="<f4").reshape(1, args.seq, args.action_dim)
    golden = np.fromfile(args.dir / "golden.f32", dtype="<f4").reshape(1, args.seq, args.action_dim)

    w_dtype = ttnn.bfloat8_b if args.dtype == "bfp8" else ttnn.bfloat16
    head_dim = args.dim // args.q_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    device = ttnn.open_device(
        device_id=0,
        dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH),
        trace_region_size=16 * 1024 * 1024,
    )
    try:
        grid = device.compute_with_storage_grid_size()
        print(f"[tt-nn] Opened Blackhole p150b ETH dispatch: grid={grid.x}x{grid.y}={grid.x * grid.y} cores, w_dtype={args.dtype}")

        ccfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Upload weights once
        w_in = _to_tt_weight(raw["in_proj.weight"], device, w_dtype)
        w_fn = _to_tt_vec(raw["final_norm.weight"], device)
        w_out = _to_tt_weight(raw["out_head.weight"], device, ttnn.bfloat16)
        cos_t, sin_t = _make_rope_cos_sin(args.seq, head_dim, 10000.0, device)

        blocks = []
        for i in range(args.layers):
            p = f"blocks.{i}"
            blocks.append({
                "n1": _to_tt_vec(raw[f"{p}.norm1.weight"], device),
                "wq": _to_tt_weight(raw[f"{p}.wq.weight"], device, w_dtype),
                "wk": _to_tt_weight(raw[f"{p}.wk.weight"], device, w_dtype),
                "wv": _to_tt_weight(raw[f"{p}.wv.weight"], device, w_dtype),
                "wo": _to_tt_weight(raw[f"{p}.wo.weight"], device, w_dtype),
                "n2": _to_tt_vec(raw[f"{p}.norm2.weight"], device),
                "wg": _to_tt_weight(raw[f"{p}.w_gate.weight"], device, w_dtype),
                "wu": _to_tt_weight(raw[f"{p}.w_up.weight"], device, w_dtype),
                "wd": _to_tt_weight(raw[f"{p}.w_down.weight"], device, w_dtype),
            })

        def forward_ttnn(x_dev):
            h = ttnn.linear(x_dev, w_in, compute_kernel_config=ccfg)
            for b in blocks:
                n1 = ttnn.rms_norm(h, weight=b["n1"], epsilon=1e-5, compute_kernel_config=ccfg)
                q = ttnn.linear(n1, b["wq"], compute_kernel_config=ccfg)
                k = ttnn.linear(n1, b["wk"], compute_kernel_config=ccfg)
                v = ttnn.linear(n1, b["wv"], compute_kernel_config=ccfg)

                q4 = ttnn.transpose(ttnn.reshape(q, (1, args.seq, args.q_heads, head_dim)), 1, 2)
                k4 = ttnn.transpose(ttnn.reshape(k, (1, args.seq, args.kv_heads, head_dim)), 1, 2)
                v4 = ttnn.transpose(ttnn.reshape(v, (1, args.seq, args.kv_heads, head_dim)), 1, 2)

                q4 = _apply_rope_ttnn(q4, cos_t, sin_t, head_dim)
                k4 = _apply_rope_ttnn(k4, cos_t, sin_t, head_dim)

                # Repeat KV heads for GQA (8 Q / 2 KV = 4x)
                rep = args.q_heads // args.kv_heads
                if rep > 1:
                    k4 = ttnn.repeat_interleave(k4, rep, dim=1)
                    v4 = ttnn.repeat_interleave(v4, rep, dim=1)

                scores = ttnn.matmul(q4, ttnn.transpose(k4, 2, 3), compute_kernel_config=ccfg)
                scores = ttnn.mul(scores, scale)
                probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=ccfg)
                attn = ttnn.matmul(probs, v4, compute_kernel_config=ccfg)
                attn = ttnn.reshape(ttnn.transpose(attn, 1, 2), (1, args.seq, args.dim))

                h = ttnn.add(ttnn.linear(attn, b["wo"], compute_kernel_config=ccfg), h)

                n2 = ttnn.rms_norm(h, weight=b["n2"], epsilon=1e-5, compute_kernel_config=ccfg)
                g = ttnn.silu(ttnn.linear(n2, b["wg"], compute_kernel_config=ccfg))
                u = ttnn.linear(n2, b["wu"], compute_kernel_config=ccfg)
                mid = ttnn.mul(g, u)
                h = ttnn.add(ttnn.linear(mid, b["wd"], compute_kernel_config=ccfg), h)

            fn = ttnn.rms_norm(h, weight=w_fn, epsilon=1e-5, compute_kernel_config=ccfg)
            return ttnn.linear(fn, w_out, compute_kernel_config=ccfg)

        x_torch = torch.from_numpy(x_np)
        x_dev = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        # Warmup (JIT compile kernels)
        for _ in range(5):
            y_dev = forward_ttnn(x_dev)
            ttnn.synchronize_device(device)
        y_np = ttnn.to_torch(y_dev).float().numpy()
        pcc = _pcc(y_np, golden)
        max_diff = float(np.max(np.abs(y_np - golden)))
        print(f"[tt-nn Accuracy vs PyTorch FP32 Golden] PCC={pcc:.6f} max_abs_diff={max_diff:.6e}")

        # 1) Eager device-only benchmark
        t0 = time.perf_counter()
        for _ in range(args.iters):
            y_dev = forward_ttnn(x_dev)
            ttnn.synchronize_device(device)
        eager_dev_us = (time.perf_counter() - t0) * 1e6 / args.iters

        # 2) Eager E2E (host->device->host) benchmark
        t0 = time.perf_counter()
        for _ in range(args.iters):
            xi = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
            yo = forward_ttnn(xi)
            _ = ttnn.to_torch(yo)
        eager_e2e_us = (time.perf_counter() - t0) * 1e6 / args.iters

        # 3) Traced tt-nn (capture once, replay warm)
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        y_traced = forward_ttnn(x_dev)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        for _ in range(5):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)

        t0 = time.perf_counter()
        for _ in range(args.iters):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        traced_dev_us = (time.perf_counter() - t0) * 1e6 / args.iters

        t0 = time.perf_counter()
        for _ in range(args.iters):
            x_host = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(x_host, x_dev)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            _ = ttnn.to_torch(y_traced)
        traced_e2e_us = (time.perf_counter() - t0) * 1e6 / args.iters
        ttnn.release_trace(device, trace_id)

        print(
            f"[tt-nn Bench {args.iters} iters]\n"
            f"  eager_dev:  {eager_dev_us:9.2f} us/step ({1e6 / eager_dev_us:7.1f} Hz) | 10-step = {eager_dev_us * 10 / 1000:.2f} ms\n"
            f"  eager_e2e:  {eager_e2e_us:9.2f} us/step ({1e6 / eager_e2e_us:7.1f} Hz) | 10-step = {eager_e2e_us * 10 / 1000:.2f} ms\n"
            f"  traced_dev: {traced_dev_us:9.2f} us/step ({1e6 / traced_dev_us:7.1f} Hz) | 10-step = {traced_dev_us * 10 / 1000:.2f} ms\n"
            f"  traced_e2e: {traced_e2e_us:9.2f} us/step ({1e6 / traced_e2e_us:7.1f} Hz) | 10-step = {traced_e2e_us * 10 / 1000:.2f} ms"
        )
    finally:
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
