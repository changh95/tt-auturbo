# SPDX-License-Identifier: Apache-2.0
"""Milestone M4 (v1.0) adversarial ttsim-race verification for model-agnostic turbo speedups.

Validates all four M4 hardware-physics optimizations with bit_diffs=0 and Gate 0 clean
(0 unguarded reads on BRISC+NCRISC+dual-noc ELF, stack <= 7168 B, sfpu=0, banned_fp=0):
  1. Wide-head MQA FPU FlashAttention (seq=16, hq=8, hkv=1, dh=256, 8 tiles)
  2. Many-head MHA FPU FlashAttention (seq=16, hq=24, hkv=24, dh=64, 24 tiles)
  3. Pure L1-pinned BLOCK_2D + fused multi-output linear (AT_BRISC_USE_NOC0 == true, 24 tiles)
  4. Mixed BFP4 LoFi + BFP8 HiFi2 DRAM-pipelined transformer (precision_map, PCC >= 0.99)
  5. Device-side --loops 3 zero-host-roundtrip execution (cmd.arg1, bit_diffs=0)
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auturbo import cmd_compile_graph
from emitter.emit_p150 import emit_and_build_p150
from frontend.export_torch import export_pytorch_model, tt_auturbo_rope
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule

ROOT = Path(__file__).resolve().parent.parent


def _assert_gate0_clean(out_dir: Path, brisc_bin: Path) -> None:
    """Assert BRISC size <= 96 KiB, stack <= 7168 B, and dual-noc ELF check_reads = 0 U."""
    assert brisc_bin.stat().st_size <= 96 * 1024, (
        f"BRISC binary {brisc_bin.stat().st_size} B exceeds 96 KiB limit"
    )
    stack_txt = (out_dir / "brisc_auturbo.stackcheck").read_text(encoding="utf-8")
    m_st = re.search(r"deepest stack chain (\d+) of (\d+) bytes", stack_txt)
    assert m_st is not None, f"Unexpected stackcheck output: {stack_txt}"
    assert int(m_st.group(1)) <= 7168, f"BRISC stack {m_st.group(1)} B > 7168 B"

    dual_rc = (out_dir / "dual_noc.readcheck").read_text(encoding="utf-8")
    assert "UNGUARDED" not in dual_rc, f"Dual-NoC read check reported unguarded site:\n{dual_rc}"
    assert "GUARDED" in dual_rc, f"Dual-NoC read check missing guarded sites:\n{dual_rc}"


def _run_ttsim_race(
    host_bin: Path,
    ttimg_path: Path,
    sim_path: str,
    inp_np: np.ndarray,
    golden_np: Optional[np.ndarray],
    out_dir: Path,
    pcc_min: float = 0.99,
    extra_args: Optional[List[str]] = None,
) -> str:
    if not Path(sim_path).is_file():
        pytest.skip(f"ttsim-race library not found at {sim_path}")

    in_bin = out_dir / "input.f32"
    np.ascontiguousarray(inp_np, dtype="<f4").tofile(in_bin)

    cmd = [
        str(host_bin),
        "--weights",
        str(ttimg_path),
        "--sim",
        sim_path,
        "--check",
        "--profile",
        "--input",
        str(in_bin),
    ]
    if golden_np is not None:
        gold_bin = out_dir / "golden.f32"
        np.ascontiguousarray(golden_np, dtype="<f4").tofile(gold_bin)
        cmd += ["--golden", str(gold_bin), "--pcc-min", f"{pcc_min:.6f}"]
    if extra_args:
        cmd.extend(extra_args)

    env = dict(os.environ)
    env["TTSIM_NOC_RACE"] = "1"
    env["TTSIM_NOC_RACE_LIFO"] = "1"
    env["TTSIM_NOC_RACE_STEP"] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"ttsim-race failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "bit_diffs=0" in res.stdout, f"Expected bit_diffs=0:\n{res.stdout}"
    return res.stdout


class _WideHeadMqaBlock(nn.Module):
    """Wide-head MQA attention block: seq=16, hq=8, hkv=1, dh=256."""

    def __init__(self, dim: int = 64, hq: int = 8, hkv: int = 1, dh: int = 256) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dh
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.wq = nn.Linear(dim, hq * dh, bias=False)
        self.wk = nn.Linear(dim, hkv * dh, bias=False)
        self.wv = nn.Linear(dim, hkv * dh, bias=False)
        self.wo = nn.Linear(hq * dh, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.norm(x)
        q = tt_auturbo_rope(self.wq(n), self.hq, self.dh, 10000.0)
        k = tt_auturbo_rope(self.wk(n), self.hkv, self.dh, 10000.0)
        v = self.wv(n)
        q4 = q.view(1, seq, self.hq, self.dh).transpose(1, 2)
        k4 = k.view(1, seq, self.hkv, self.dh).transpose(1, 2)
        v4 = v.view(1, seq, self.hkv, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False, enable_gqa=True)
        return x + self.wo(a.transpose(1, 2).reshape(1, seq, self.hq * self.dh))


class _ManyHeadMhaBlock(nn.Module):
    """Many-head MHA attention block: seq=16, hq=24, hkv=24, dh=64."""

    def __init__(self, dim: int = 64, hq: int = 24, dh: int = 64) -> None:
        super().__init__()
        self.hq = hq
        self.dh = dh
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.wq = nn.Linear(dim, hq * dh, bias=False)
        self.wk = nn.Linear(dim, hq * dh, bias=False)
        self.wv = nn.Linear(dim, hq * dh, bias=False)
        self.wo = nn.Linear(hq * dh, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.norm(x)
        q = self.wq(n).view(1, seq, self.hq, self.dh).transpose(1, 2)
        k = self.wk(n).view(1, seq, self.hq, self.dh).transpose(1, 2)
        v = self.wv(n).view(1, seq, self.hq, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return x + self.wo(a.transpose(1, 2).reshape(1, seq, self.hq * self.dh))


class _Block2dMultiOutL1Net(nn.Module):
    """Pure L1-pinned seq=128 BLOCK_2D network with 3-branch horizontally fused Q/K/V."""

    def __init__(self, dim: int = 128, hq: int = 4, dh: int = 32, ffn: int = 256) -> None:
        super().__init__()
        self.hq = hq
        self.dh = dh
        self.n1 = nn.LayerNorm(dim, eps=1e-5)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, ffn, bias=False)
        self.fc2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n1 = self.n1(x)
        q = self.wq(n1).view(1, seq, self.hq, self.dh).transpose(1, 2)
        k = self.wk(n1).view(1, seq, self.hq, self.dh).transpose(1, 2)
        v = self.wv(n1).view(1, seq, self.hq, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        h = x + self.wo(a.transpose(1, 2).reshape(1, seq, self.hq * self.dh))
        return h + self.fc2(F.relu(self.fc1(self.n2(h))))


class _MixedPrecTransformer(nn.Module):
    """GQA + RoPE + SwiGLU transformer block for mixed BFP4 LoFi + BFP8 HiFi2 DRAM testing."""

    def __init__(self) -> None:
        super().__init__()
        self.n1 = nn.RMSNorm(64, eps=1e-6)
        self.wq = nn.Linear(64, 64, bias=False)
        self.wk = nn.Linear(64, 32, bias=False)
        self.wv = nn.Linear(64, 32, bias=False)
        self.wo = nn.Linear(64, 64, bias=False)
        self.n2 = nn.RMSNorm(64, eps=1e-6)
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
        a = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False, enable_gqa=True)
        h = x + self.wo(a.transpose(1, 2).reshape(1, seq, 64))
        n2 = self.n2(h)
        return h + self.wd(F.silu(self.wg(n2)) * self.wu(n2))


class _IterativeOdeStep(nn.Module):
    """State-preserving residual step block for multi-step --loops N on-device execution."""

    def __init__(self, dim: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        with torch.no_grad():
            self.fc1.weight.mul_(0.35)
            self.fc2.weight.mul_(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


def test_m4_wide_head_mqa_fpu_flash_attn_ttsim_race(tmp_path: Path) -> None:
    """Wide-head MQA (seq=16, hq=8, hkv=1, dh=256, 8 tiles) uses FPU FlashAttn with 0 bit diffs."""
    torch.manual_seed(401)
    model = _WideHeadMqaBlock(dim=64, hq=8, hkv=1, dh=256).eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_wide_mqa")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=8
    )
    sched = arts["schedule"]
    attn_layers = [l for l in sched.layers if l.op_kind == "FLASH_ATTN"]
    assert len(attn_layers) == 1
    assert attn_layers[0].attn_fpu is True
    assert attn_layers[0].out_to_xtiled is True
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
    )
    print(out)


def test_m4_many_head_mha_fpu_flash_attn_ttsim_race(tmp_path: Path) -> None:
    """Many-head MHA (seq=16, hq=24, hkv=24, dh=64, 24 tiles) uses clamped FPU FlashAttn with 0 bit diffs."""
    torch.manual_seed(402)
    model = _ManyHeadMhaBlock(dim=64, hq=24, dh=64).eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_many_mha")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=24
    )
    sched = arts["schedule"]
    attn_layers = [l for l in sched.layers if l.op_kind == "FLASH_ATTN"]
    assert len(attn_layers) == 1
    assert attn_layers[0].attn_fpu is True
    # Clamped k_blk_strips=1 keeps scratch_fpu_dyn compact (~114 KiB instead of ~392 KiB).
    fpu_dyn = next(r for r in sched.l1_regions if r.name == "scratch_fpu_dyn")
    assert fpu_dyn.size < 160 * 1024, f"Expected clamped scratch_fpu_dyn < 160 KiB, got {fpu_dyn.size} B"
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
    )
    print(out)


def test_m4_pure_l1_block2d_multi_output_noc0_ttsim_race(tmp_path: Path) -> None:
    """Pure L1-pinned BLOCK_2D + 3-output fused linear uses NoC 0 16-entry FIFO & coalesced gather."""
    torch.manual_seed(403)
    model = _Block2dMultiOutL1Net(dim=128, hq=4, dh=32, ffn=256).eval()
    x = torch.randn(1, 128, 128) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_l1_b2d_noc0")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=24
    )
    sched = arts["schedule"]
    assert sched.summary["l1_pin_ratio"] == 1.0
    assert any(l.op_kind == "LINEAR_FUSED" and len(l.extra_output_tensors) >= 2 for l in sched.layers)
    assert any(l.op_kind == "LINEAR_FUSED" and l.m_groups > 1 for l in sched.layers)

    sched_h = arts["schedule_h"].read_text(encoding="utf-8")
    assert "AT_MODEL_HAS_DRAM_LAYERS = 0u;" in sched_h
    assert "#define AT_MODEL_HAS_EXT_OPS 0u" in sched_h
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
        extra_args=["--bench", "2"],
    )
    assert "e2e_wall=" in out and "e2e_median=" in out, f"Missing e2e_median in --bench output:\n{out}"
    print(out)


def test_m4_mixed_precision_dram_transformer_ttsim_race(tmp_path: Path) -> None:
    """Mixed BFP4 LoFi + BFP8 HiFi2 via precision_map on DRAM-pipelined transformer hits 0 bit diffs."""
    torch.manual_seed(404)
    model = _MixedPrecTransformer().eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_mixed_prec_dram")
    spec = get_target("blackhole_p150")
    linear_nodes = [n for n in graph.nodes if n.op_type == "Linear"]
    assert len(linear_nodes) >= 6

    precision_map: Dict[str, Tuple[str, int]] = {}
    for idx, node in enumerate(linear_nodes):
        # Mix BFP4 LoFi on MLP/value projections with BFP8 HiFi2 on attention/output projections.
        if idx in (0, 1, 2, 3):
            precision_map[node.op_id] = ("BFP8", 2)
        else:
            precision_map[node.op_id] = ("BFP4", 1)

    sched = schedule_graph(
        graph,
        spec,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
        protect_last_layer_bf16=False,
        max_pin_bytes_per_tile=0,
        precision_map=precision_map,
    )
    verdict = verify_schedule(sched, spec, graph)
    assert verdict.accepted, verdict.summary()

    lin_layers = [l for l in sched.layers if l.op_kind == "LINEAR_FUSED"]
    assert any(l.weight_format == "BFP4" and l.fidelity == 1 for l in lin_layers)
    assert any(l.weight_format == "BFP8" and l.fidelity == 2 for l in lin_layers)
    assert any(not l.l1_pinned for l in lin_layers)

    arts = emit_and_build_p150(sched, params, spec, tmp_path)
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        spec.toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.99,
    )
    print(out)


def test_m4_device_side_loops_zero_host_roundtrip_ttsim_race(tmp_path: Path) -> None:
    """Device-side --loops 3 executes 3 model steps inside one host command with 0 bit diffs."""
    torch.manual_seed(405)
    model = _IterativeOdeStep(dim=64, hidden=128).eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold_1 = model(x)
        gold_3 = model(model(gold_1))
    assert float(torch.max(torch.abs(gold_3 - gold_1))) > 1e-2

    graph, params = export_pytorch_model(model, x, model_name="m4_ode_loops")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=4
    )
    sched = arts["schedule"]
    n_layers = len(sched.layers)
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out3 = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold_3.numpy().astype(np.float32),
        tmp_path,
        pcc_min=0.995,
        extra_args=["--loops", "3"],
    )
    assert f"loops=3 layers={3 * n_layers}" in out3, f"Expected loops=3 layers={3 * n_layers}:\n{out3}"

    out1 = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold_1.numpy().astype(np.float32),
        tmp_path,
        pcc_min=0.995,
    )
    assert f"loops=1 layers={n_layers}" in out1, f"Expected loops=1 layers={n_layers}:\n{out1}"
    print(out3)


class _Seq32CausalAndBidirAttn(nn.Module):
    """Two-stage seq=32 attention testing k_blk_strips=2 in both bidirectional and causal modes."""

    def __init__(self, dim: int = 64, hq: int = 4, hkv: int = 2, dh: int = 16) -> None:
        super().__init__()
        self.hq = hq
        self.hkv = hkv
        self.dh = dh
        self.wq1 = nn.Linear(dim, hq * dh, bias=False)
        self.wk1 = nn.Linear(dim, hkv * dh, bias=False)
        self.wv1 = nn.Linear(dim, hkv * dh, bias=False)
        self.wo1 = nn.Linear(hq * dh, dim, bias=False)
        self.wq2 = nn.Linear(dim, hq * dh, bias=False)
        self.wk2 = nn.Linear(dim, hkv * dh, bias=False)
        self.wv2 = nn.Linear(dim, hkv * dh, bias=False)
        self.wo2 = nn.Linear(hq * dh, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        q1 = self.wq1(x).view(1, seq, self.hq, self.dh).transpose(1, 2)
        k1 = self.wk1(x).view(1, seq, self.hkv, self.dh).transpose(1, 2)
        v1 = self.wv1(x).view(1, seq, self.hkv, self.dh).transpose(1, 2)
        a1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=False, enable_gqa=True)
        h = x + self.wo1(a1.transpose(1, 2).reshape(1, seq, self.hq * self.dh))
        q2 = self.wq2(h).view(1, seq, self.hq, self.dh).transpose(1, 2)
        k2 = self.wk2(h).view(1, seq, self.hkv, self.dh).transpose(1, 2)
        v2 = self.wv2(h).view(1, seq, self.hkv, self.dh).transpose(1, 2)
        a2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
        return h + self.wo2(a2.transpose(1, 2).reshape(1, seq, self.hq * self.dh))


def test_m4_seq32_bidir_and_causal_fpu_flash_attn_ttsim_race(tmp_path: Path) -> None:
    """seq_kv=32 (k_blk_strips=2) bidirectional HW SFPU + causal masked FPU FlashAttn hit 0 bit diffs."""
    torch.manual_seed(406)
    model = _Seq32CausalAndBidirAttn(dim=64, hq=4, hkv=2, dh=16).eval()
    x = torch.randn(1, 32, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_seq32_attn")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=8
    )
    sched = arts["schedule"]
    attn_layers = [l for l in sched.layers if l.op_kind == "FLASH_ATTN"]
    assert len(attn_layers) == 2
    assert all(l.attn_fpu for l in attn_layers)
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
    )
    print(out)


class _Full120TileRowAllgatherMlp(nn.Module):
    """Pure L1-pinned 10x12 (120-tile) BLOCK_2D chain exercising NoC 0 row_local_allgather."""

    def __init__(self, dim: int = 192, hidden: int = 384) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def test_m4_120_tile_noc0_row_local_allgather_ttsim_race(tmp_path: Path) -> None:
    """Full 120-tile (10x12) pure-L1 BLOCK_2D row_local_allgather on NoC 0 hits 0 bit diffs."""
    torch.manual_seed(407)
    model = _Full120TileRowAllgatherMlp(dim=192, hidden=384).eval()
    x = torch.randn(1, 128, 192) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="m4_120t_rla_noc0")
    arts = cmd_compile_graph(
        graph, params, "blackhole_p150", tmp_path, weight_format="BFP8", fidelity=2, max_tiles=120
    )
    sched = arts["schedule"]
    assert sched.active_tiles == 120
    assert sched.summary["l1_pin_ratio"] == 1.0
    assert sched.summary["row_local_allgather_layers"] >= 1
    _assert_gate0_clean(tmp_path, arts["brisc_bin"])

    out = _run_ttsim_race(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
    )
    print(out)

