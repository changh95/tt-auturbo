#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Head-to-Head tt-nn Traced (BFP8, HiFi2, ETH 12x10 dispatch) benchmarks on Blackhole p150b
for Phases 1-4 workloads:
  1. Phase 1+2: 4-Layer seq=128 Long-Sequence Vision/VLA Transformer (2.69M params)
  2. Phase 3:   Unseen Custom Multi-Head Robotics Controller (27 ops)
  3. Phase 4:   126.1M-param (>134 MiB > L1) 10-Block SwiGLU Large VLA Backbone
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import ttnn


def _w(shape_out_in, device, dtype):
    arr = (np.random.randn(*shape_out_in).astype(np.float32) * 0.02).T
    return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(arr)), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _v(dim, device):
    arr = np.ones((1, dim), dtype=np.float32)
    return ttnn.from_torch(torch.from_numpy(arr), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _bench_traced(device, fn_body, x_torch, iters=50):
    x_dev = ttnn.from_torch(x_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    # Warmup eager
    y = fn_body(x_dev)
    ttnn.synchronize_device(device)
    ttnn.deallocate(y)

    # Capture trace
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y_tr = fn_body(x_dev)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.synchronize_device(device)

    # Warmup trace
    for _ in range(5):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)

    # Device-only traced mean
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    dev_us = (time.perf_counter() - t0) * 1e6 / iters

    # E2E traced mean (host -> device -> trace -> host)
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
    return dev_us, e2e_us


def main() -> int:
    np.random.seed(2026)
    torch.manual_seed(2026)
    device = ttnn.open_device(
        device_id=0,
        dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH),
        trace_region_size=32 * 1024 * 1024,
    )
    try:
        ccfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        grid = device.compute_with_storage_grid_size()
        print(f"[tt-nn] Blackhole p150b ETH {grid.x}x{grid.y} = {grid.x*grid.y} cores, BFP8 HiFi2")

        # 1. Phase 1+2: 4-Layer seq=128 ViT (D=256, H=4/4, dh=64, FFN=512)
        seq, dim, hq, dh, ffn = 128, 256, 4, 64, 512
        pos = np.arange(seq, dtype=np.float32)[:, None]
        inv_f = 1.0 / (10000.0 ** (np.arange(0, dh, 2, dtype=np.float32) / dh))
        ang = pos * inv_f[None, :]
        cos_t = ttnn.from_torch(torch.from_numpy(np.concatenate([np.cos(ang), np.cos(ang)], -1)).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        sin_t = ttnn.from_torch(torch.from_numpy(np.concatenate([np.sin(ang), np.sin(ang)], -1)).unsqueeze(0).unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        blks = []
        for _ in range(4):
            blks.append({
                "n1": _v(dim, device), "n2": _v(dim, device),
                "wq": _w((dim, dim), device, ttnn.bfloat8_b),
                "wk": _w((dim, dim), device, ttnn.bfloat8_b),
                "wv": _w((dim, dim), device, ttnn.bfloat8_b),
                "wo": _w((dim, dim), device, ttnn.bfloat8_b),
                "wg": _w((ffn, dim), device, ttnn.bfloat8_b),
                "wu": _w((ffn, dim), device, ttnn.bfloat8_b),
                "wd": _w((dim, ffn), device, ttnn.bfloat8_b),
            })
        fn_w = _v(dim, device)
        hd_w = _w((dim, dim), device, ttnn.bfloat16)

        def _rope(x4):
            half = dh // 2
            x1 = ttnn.slice(x4, [0, 0, 0, 0], [1, hq, seq, half])
            x2 = ttnn.slice(x4, [0, 0, 0, half], [1, hq, seq, dh])
            rot = ttnn.concat([ttnn.neg(x2), x1], dim=3)
            return ttnn.add(ttnn.mul(x4, cos_t), ttnn.mul(rot, sin_t))

        def run_vit(x):
            h = x
            for b in blks:
                n = ttnn.rms_norm(h, weight=b["n1"], epsilon=1e-5)
                q = ttnn.reshape(ttnn.linear(n, b["wq"], compute_kernel_config=ccfg), (1, seq, hq, dh))
                k = ttnn.reshape(ttnn.linear(n, b["wk"], compute_kernel_config=ccfg), (1, seq, hq, dh))
                v = ttnn.reshape(ttnn.linear(n, b["wv"], compute_kernel_config=ccfg), (1, seq, hq, dh))
                q = _rope(ttnn.transpose(q, 1, 2))
                k = _rope(ttnn.transpose(k, 1, 2))
                v = ttnn.transpose(v, 1, 2)
                attn = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=1.0 / math.sqrt(dh), compute_kernel_config=ccfg)
                attn = ttnn.reshape(ttnn.transpose(attn, 1, 2), (1, seq, dim))
                h = ttnn.add(h, ttnn.linear(attn, b["wo"], compute_kernel_config=ccfg))
                n2 = ttnn.rms_norm(h, weight=b["n2"], epsilon=1e-5)
                g = ttnn.silu(ttnn.linear(n2, b["wg"], compute_kernel_config=ccfg))
                u = ttnn.linear(n2, b["wu"], compute_kernel_config=ccfg)
                h = ttnn.add(h, ttnn.linear(ttnn.mul(g, u), b["wd"], compute_kernel_config=ccfg))
            return ttnn.linear(ttnn.rms_norm(h, weight=fn_w, epsilon=1e-5), hd_w, compute_kernel_config=ccfg)

        dev_us, e2e_us = _bench_traced(device, run_vit, torch.randn(1, seq, dim, dtype=torch.bfloat16), iters=50)
        print(f"[tt-nn Traced] 4-Layer seq=128 ViT (2.69M, BFP8 HiFi2): device={dev_us:.2f} us | e2e={e2e_us:.2f} us ({1e6/e2e_us:.1f} Hz)")

        # 2. Phase 3: Unseen Custom Multi-Head Robotics Net (seq=16, in=128, dim=256)
        w_stem = _w((256, 128), device, ttnn.bfloat8_b)
        n1_c, n2_c, no_c = _v(256, device), _v(256, device), _v(256, device)
        g1_c, u1_c = _w((256, 256), device, ttnn.bfloat8_b), _w((256, 256), device, ttnn.bfloat8_b)
        g2_c, u2_c = _w((256, 256), device, ttnn.bfloat8_b), _w((256, 256), device, ttnn.bfloat8_b)
        hp_c, hr_c = _w((32, 256), device, ttnn.bfloat8_b), _w((32, 256), device, ttnn.bfloat8_b)
        hg_c, hv_c = _w((16, 256), device, ttnn.bfloat8_b), _w((16, 256), device, ttnn.bfloat8_b)

        def run_custom(x):
            h = ttnn.add(ttnn.mul(ttnn.linear(x, w_stem, compute_kernel_config=ccfg), 0.5), 0.1)
            h = ttnn.clamp(ttnn.leaky_relu(h, negative_slope=0.1), min=-2.0, max=2.0)
            n1 = ttnn.rms_norm(h, weight=n1_c, epsilon=1e-5)
            h = ttnn.add(h, ttnn.mul(ttnn.sigmoid(ttnn.linear(n1, g1_c, compute_kernel_config=ccfg)),
                                     ttnn.add(ttnn.mul(ttnn.linear(n1, u1_c, compute_kernel_config=ccfg), 0.75), 0.25)))
            n2 = ttnn.rms_norm(h, weight=n2_c, epsilon=1e-5)
            h = ttnn.add(h, ttnn.mul(ttnn.hardswish(ttnn.linear(n2, g2_c, compute_kernel_config=ccfg)),
                                     ttnn.linear(n2, u2_c, compute_kernel_config=ccfg)))
            no = ttnn.rms_norm(h, weight=no_c, epsilon=1e-5)
            return ttnn.concat([
                ttnn.linear(no, hp_c, compute_kernel_config=ccfg),
                ttnn.linear(no, hr_c, compute_kernel_config=ccfg),
                ttnn.linear(no, hg_c, compute_kernel_config=ccfg),
                ttnn.linear(no, hv_c, compute_kernel_config=ccfg),
            ], dim=-1)

        dev_us, e2e_us = _bench_traced(device, run_custom, torch.randn(1, 16, 128, dtype=torch.bfloat16), iters=100)
        print(f"[tt-nn Traced] Phase 3 Unseen Custom Net (27 ops, BFP8 HiFi2): device={dev_us:.2f} us | e2e={e2e_us:.2f} us ({1e6/e2e_us:.1f} Hz)")

        # 3. Phase 4: Genuine 126.1M-param (>134 MiB > L1) 10-Block SwiGLU Large VLA Backbone
        vla_blks = []
        for _ in range(10):
            vla_blks.append({
                "n": _v(2048, device),
                "wg": _w((2048, 2048), device, ttnn.bfloat8_b),
                "wu": _w((2048, 2048), device, ttnn.bfloat8_b),
                "wd": _w((2048, 2048), device, ttnn.bfloat8_b),
            })
        vla_fn = _v(2048, device)
        vla_hd = _w((128, 2048), device, ttnn.bfloat16)

        def run_vla(x):
            h = x
            for b in vla_blks:
                n = ttnn.rms_norm(h, weight=b["n"], epsilon=1e-5)
                g = ttnn.silu(ttnn.linear(n, b["wg"], compute_kernel_config=ccfg))
                u = ttnn.linear(n, b["wu"], compute_kernel_config=ccfg)
                h = ttnn.add(h, ttnn.linear(ttnn.mul(g, u), b["wd"], compute_kernel_config=ccfg))
            return ttnn.linear(ttnn.rms_norm(h, weight=vla_fn, epsilon=1e-5), vla_hd, compute_kernel_config=ccfg)

        dev_us, e2e_us = _bench_traced(device, run_vla, torch.randn(1, 16, 2048, dtype=torch.bfloat16), iters=50)
        print(f"[tt-nn Traced] Phase 4 Giant 126M-Param VLA (>L1, BFP8 HiFi2): device={dev_us:.2f} us | e2e={e2e_us:.2f} us ({1e6/e2e_us:.1f} Hz)")
    finally:
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
