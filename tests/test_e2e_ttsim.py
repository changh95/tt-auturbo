# SPDX-License-Identifier: Apache-2.0
"""End-to-end compilation + Gate 0 static ELF + Gate 1 host proxy + Gate 2 ttsim-race tests.

Validates all four orthogonal execution families (2D CNN with Conv2d+BN folding,
Transformer with RoPE+GQA+FPU FlashAttention+SwiGLU, custom multi-op SFPU DAG,
and 5-core NCRISC GDDR6 DRAM ping-pong streaming) with zero bit diffs under
adversarial ttsim-race NoC response reordering.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auturbo import cmd_compile_graph
from frontend.export_torch import export_pytorch_model, tt_auturbo_rope


def _run_sim_check(
    arts: dict,
    inp_np: np.ndarray,
    golden_np: np.ndarray,
    out_dir: Path,
    pcc_min: float = 0.99,
) -> None:
    spec = arts["spec"]
    sim_path = spec.toolchain["ttsim_default_path"]
    if not Path(sim_path).is_file():
        pytest.skip(f"ttsim-race library not found at {sim_path}")

    in_bin = out_dir / "input.f32"
    gold_bin = out_dir / "golden.f32"
    np.ascontiguousarray(inp_np, dtype="<f4").tofile(in_bin)
    np.ascontiguousarray(golden_np, dtype="<f4").tofile(gold_bin)

    env = dict(os.environ)
    env["TTSIM_NOC_RACE"] = "1"
    env["TTSIM_NOC_RACE_LIFO"] = "1"
    env["TTSIM_NOC_RACE_STEP"] = "1"
    cmd = [
        str(arts["host_bin"]),
        "--weights", str(arts["ttimg"]),
        "--sim", sim_path,
        "--check",
        "--input", str(in_bin),
        "--golden", str(gold_bin),
        "--pcc-min", f"{pcc_min:.6f}",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"ttsim-race check failed:\n{res.stdout}\n{res.stderr}"
    assert "bit_diffs=0" in res.stdout


class _E2ECnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(16, 16, 1, bias=False)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 16, 3, stride=2, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.b2(self.c2(F.silu(self.b1(self.c1(x))))))


class _E2ETransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n1 = nn.RMSNorm(64)
        self.wq = nn.Linear(64, 64, bias=False)
        self.wk = nn.Linear(64, 32, bias=False)
        self.wv = nn.Linear(64, 32, bias=False)
        self.wo = nn.Linear(64, 64, bias=False)
        self.n2 = nn.RMSNorm(64)
        self.wg = nn.Linear(64, 128, bias=False)
        self.wu = nn.Linear(64, 128, bias=False)
        self.wd = nn.Linear(128, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.n1(x)
        q = tt_auturbo_rope(self.wq(n), 4, 16, 10000.0)
        k = tt_auturbo_rope(self.wk(n), 2, 16, 10000.0)
        v = self.wv(n)
        q4 = q.view(1, seq, 4, 16).transpose(1, 2)
        k4 = k.view(1, seq, 2, 16).transpose(1, 2)
        v4 = v.view(1, seq, 2, 16).transpose(1, 2)
        a = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=True)
        h = x + self.wo(a.transpose(1, 2).reshape(1, seq, 64))
        n2 = self.n2(h)
        return h + self.wd(F.silu(self.wg(n2)) * self.wu(n2))


class _E2ECustomSfpuAndDram(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w_in = nn.Linear(64, 128, bias=False)
        self.w_g = nn.Linear(128, 128, bias=False)
        self.w_u = nn.Linear(128, 128, bias=False)
        self.w_out = nn.Linear(128, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.clamp(F.leaky_relu(self.w_in(x) * 0.5 + 0.1, negative_slope=0.1), -2.0, 2.0)
        h = h + torch.sigmoid(self.w_g(h)) * (self.w_u(h) * 0.75 + 0.25)
        return self.w_out(h)


def test_e2e_cnn_ttsim_race(tmp_path: Path) -> None:
    """2D Conv+BN+SiLU model compiles, passes Gate 0/1/2, and hits 0 bit diffs in ttsim-race."""
    torch.manual_seed(100)
    model = _E2ECnn().eval()
    x = torch.randn(1, 16, 8, 8) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)
    in_nhwc = np.ascontiguousarray(x.numpy().transpose(0, 2, 3, 1).reshape(1, 64, 16))
    gold_nhwc = np.ascontiguousarray(gold.transpose(0, 2, 3, 1).reshape(1, 16, 16))

    graph, params = export_pytorch_model(model, x, model_name="e2e_cnn")
    arts = cmd_compile_graph(graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=4)
    _run_sim_check(arts, in_nhwc, gold_nhwc, tmp_path, pcc_min=0.995)


def test_e2e_transformer_ttsim_race(tmp_path: Path) -> None:
    """GQA + RoPE + SwiGLU Transformer passes Gate 0/1/2 with 0 bit diffs in ttsim-race."""
    torch.manual_seed(101)
    model = _E2ETransformer().eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="e2e_tx")
    arts = cmd_compile_graph(graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=4)
    _run_sim_check(arts, x.numpy(), gold, tmp_path, pcc_min=0.995)


def test_e2e_custom_sfpu_dram_pingpong_ttsim_race(tmp_path: Path) -> None:
    """Custom SFPU DAG + 5-core NCRISC DRAM ping-pong passes Gate 0/1/2 with 0 bit diffs."""
    torch.manual_seed(102)
    model = _E2ECustomSfpuAndDram().eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="e2e_sfpu_dram")
    arts = cmd_compile_graph(
        graph,
        params,
        "blackhole_p150",
        tmp_path,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
        max_pin_bytes_per_tile=0,
    )
    _run_sim_check(arts, x.numpy(), gold, tmp_path, pcc_min=0.995)


def test_e2e_wide_k_over_4096_bfp8_chunked_ttsim_race(tmp_path: Path) -> None:
    """BFP8 strip with K=4608 (>4096 hardware datum limit) + bias_in_k passes ttsim-race with 0 bit diffs."""
    torch.manual_seed(103)
    model = nn.Sequential(
        nn.Linear(4608, 64, bias=True),
        nn.SiLU(),
        nn.Linear(64, 32, bias=True),
    ).eval()
    x = torch.randn(1, 16, 4608) * 0.1
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="e2e_wide_k4608")
    arts = cmd_compile_graph(
        graph,
        params,
        "blackhole_p150",
        tmp_path,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
    )
    _run_sim_check(arts, x.numpy(), gold, tmp_path, pcc_min=0.995)
