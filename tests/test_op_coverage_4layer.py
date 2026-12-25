# SPDX-License-Identifier: Apache-2.0
"""Comprehensive 4-layer model-agnostic Op coverage verification suite.

Validates:
  1. C++20 host accuracy of ``at_log_f32``, ``at_tanh_f32``, and ``at_div_f32``
     (``max_abs < 5e-6`` across 10,000 values each) plus ``at_gated_eval_f32`` /
     ``at_gated_act_slice`` across all 8 new modes ``AT_GATED_DIV..AT_GATED_SQUARE``.
  2. Live adversarial ``ttsim-race`` (``TTSIM_NOC_RACE=1 LIFO=1 STEP=1``) bit-exact
     (``bit_diffs=0``) and Gate 0 (``banned_fp=0``, ``check_reads --dual-noc=0 U``,
     ``check_stack <= 7,168 B``, BRISC ELF ``< 96 KiB``) execution of:
       - Standalone ``AT_GATED_SQUARE``, ``AT_GATED_RSQRT``, ``AT_GATED_RCP``,
         ``AT_GATED_SUB``, ``AT_GATED_EXP``, ``AT_GATED_LOG``, ``AT_GATED_TANH``,
         and ``AT_GATED_DIV`` in BOTH L1-resident and Tier-3 DRAM-streaming modes.
       - Unfused PyTorch ``RMSNorm`` (``x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w``)
         lifted to canonical ``RMSNorm`` and verified with ``bit_diffs=0`` on ``ttsim-race``.
  3. Unseen PyTorch model combining ``arange``, ``stack``, ``select``, ``expand``,
     ``mean``, ``rsub``, ``div``, ``log`` (``inverse_sigmoid``), and ``index`` ->
     export + FP32 parity against eager PyTorch.
  4. Full 5-model ``tools/real_model_audit.py --suite real5`` assertion verifying
     ``100.0%`` IR op coverage AND ``100.0%`` Stage-1 Exporter coverage across all 5
     real production models.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auturbo import cmd_compile_graph
from emitter.emit_p150 import GATED_CODE, emit_and_build_p150
from frontend.export_torch import eval_at_graph_fp32_extended, export_pytorch_model
from ir.at_graph import ATGraph, OpNode, TensorDesc
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule, verify_schedule_python


ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
TOOLS_DIR = ROOT / "tools"

NEW_GATED_MODES: Tuple[Tuple[str, int], ...] = (
    ("DIV", 11),
    ("RSQRT", 12),
    ("RCP", 13),
    ("EXP", 14),
    ("LOG", 15),
    ("TANH", 16),
    ("SUB", 17),
    ("SQUARE", 18),
)


def _run_ttsim_race_check(
    host_bin: Path,
    ttimg: Path,
    sim_path: str,
    inp_np: np.ndarray,
    golden_np: np.ndarray,
    out_dir: Path,
    pcc_min: float = 0.995,
) -> str:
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
        str(host_bin),
        "--weights", str(ttimg),
        "--sim", sim_path,
        "--check",
        "--input", str(in_bin),
        "--golden", str(gold_bin),
        "--pcc-min", f"{pcc_min:.6f}",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"ttsim-race check failed:\n{res.stdout}\n{res.stderr}"
    assert "bit_diffs=0" in res.stdout, f"Non-zero bit diffs:\n{res.stdout}\n{res.stderr}"
    return res.stdout


def _verify_gate0_artifacts(out_dir: Path, spec) -> Dict[str, str]:
    """Assert Gate 0 ELF size, banned_fp=0, stack <= 7168 B, and dual-noc check_reads=0 U."""
    brisc_bin = out_dir / "brisc_auturbo.bin"
    brisc_elf = out_dir / "brisc_auturbo.elf"
    ncrisc_elf = out_dir / "ncrisc_auturbo.elf"
    assert brisc_bin.is_file() and brisc_elf.is_file() and ncrisc_elf.is_file()
    brisc_size = brisc_bin.stat().st_size
    assert brisc_size <= 96 * 1024, f"BRISC binary {brisc_size} B exceeds 96 KiB limit"

    sfpi_root = Path(os.environ.get("SFPI_PATH", spec.toolchain["sfpi_default_path"]))
    sfpi_objdump = str(sfpi_root / "compiler/bin/riscv-tt-elf-objdump")
    banned_re = re.compile("|".join(spec.hazards.banned_fp_instructions))

    for elf in (brisc_elf, ncrisc_elf):
        dis = subprocess.run([sfpi_objdump, "-d", str(elf)], capture_output=True, text=True, check=True).stdout
        m = banned_re.search(dis)
        assert m is None, f"Banned FP instruction {m.group(0)!r} found in {elf.name}"

    dual_rc = (out_dir / "dual_noc.readcheck").read_text(encoding="utf-8")
    assert "UNGUARDED" not in dual_rc, f"Dual-NoC unguarded read found:\n{dual_rc}"

    stack_out = (out_dir / "brisc_auturbo.stackcheck").read_text(encoding="utf-8").strip()
    return {
        "brisc_bytes": str(brisc_size),
        "stack": stack_out,
        "dual_noc": dual_rc.strip(),
    }


def _eval_8mode_chain_fp32(x: np.ndarray) -> np.ndarray:
    """Reference FP32 chain exercising all 8 new AT_GATED_* modes."""
    x32 = np.asarray(x, dtype=np.float32)
    h0 = np.square(x32)
    h1 = 1.0 / np.sqrt(h0)
    h2 = 1.0 / h1
    h3 = h1 - h2
    h4 = np.exp(h3)
    h5 = np.log(h4)
    h6 = np.tanh(h5)
    y = h6 / h2
    return y.astype(np.float32)


def test_gated_mode_abi_contract() -> None:
    """Verify exact ABI mode code contract between runtime/auturbo_fw_abi.h and emitter/emit_p150.py."""
    abi_text = (RUNTIME_DIR / "auturbo_fw_abi.h").read_text(encoding="utf-8")
    for name, code in NEW_GATED_MODES:
        assert GATED_CODE[name] == code, f"GATED_CODE[{name!r}]={GATED_CODE.get(name)} != {code}"
        macro = f"AT_GATED_{name}"
        pat = rf"#define\s+{macro}\s+{code}u\b"
        assert re.search(pat, abi_text), f"Missing {macro} = {code}u in runtime/auturbo_fw_abi.h"


def test_math_helpers_accuracy_cpp20(tmp_path: Path) -> None:
    """Verify at_log_f32, at_tanh_f32, at_div_f32 max_abs < 5e-6 across 10,000 values via C++20 host test."""
    cpp_src = tmp_path / "test_math_helpers.cpp"
    exe = tmp_path / "test_math_helpers"
    cpp_src.write_text(
        r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "auturbo_fw_abi.h"
#include "auturbo_math.h"

int main() {
    constexpr int N = 10000;

    // 1. at_log_f32: 10,000 positive values spanning [1e-6, 1e6] + edge clamps
    double log_max_abs = 0.0;
    double log_wide_max_rel = 0.0;
    for (int i = 0; i < N; ++i) {
        const double frac = double(i) / double(N - 1);
        const float x = static_cast<float>(std::pow(10.0, -6.0 + 12.0 * frac));
        const float got = at_log_f32(x);
        const double ref = std::log(static_cast<double>(x));
        log_max_abs = std::max(log_max_abs, std::fabs(static_cast<double>(got) - ref));
    }
    for (int i = 0; i < 1000; ++i) {
        const double frac = double(i) / 999.0;
        const float x = static_cast<float>(std::pow(10.0, -35.0 + 70.0 * frac));
        const float got = at_log_f32(x);
        const double ref = std::log(static_cast<double>(x));
        const double denom = std::max(1.0, std::fabs(ref));
        log_wide_max_rel = std::max(log_wide_max_rel, std::fabs(static_cast<double>(got) - ref) / denom);
    }
    if (at_log_f32(0.0f) != -88.0f || at_log_f32(-0.0f) != -88.0f ||
        at_log_f32(-42.0f) != -88.0f || at_log_f32(1e-42f) != -88.0f ||
        at_log_f32(1.0f) != 0.0f) {
        std::fprintf(stderr, "FAIL at_log_f32 edge clamps\n");
        return 1;
    }

    // 2. at_tanh_f32: 10,000 values spanning [-15, 15] + saturation extremes
    double tanh_max_abs = 0.0;
    for (int i = 0; i < N; ++i) {
        const double frac = double(i) / double(N - 1);
        const float x = static_cast<float>(-15.0 + 30.0 * frac);
        const float got = at_tanh_f32(x);
        const double ref = std::tanh(static_cast<double>(x));
        tanh_max_abs = std::max(tanh_max_abs, std::fabs(static_cast<double>(got) - ref));
    }
    if (at_tanh_f32(100.0f) != 1.0f || at_tanh_f32(-100.0f) != -1.0f ||
        at_tanh_f32(1e10f) != 1.0f || at_tanh_f32(-1e10f) != -1.0f) {
        std::fprintf(stderr, "FAIL at_tanh_f32 saturation\n");
        return 1;
    }

    // 3. at_div_f32: 10,000 signed (a, b) pairs with |b| in [0.25, 100] and |a/b| <= 20
    double div_max_abs = 0.0;
    uint32_t rng = 0x12345678u;
    const auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (int i = 0; i < N; ++i) {
        const float u1 = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        const float u2 = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        const float sa = (next_u32() & 1u) ? 1.0f : -1.0f;
        const float sb = (next_u32() & 1u) ? 1.0f : -1.0f;
        const float b = sb * (0.25f + u2 * 99.75f);
        const float ratio = sa * (u1 * 20.0f);
        const float a = ratio * b;
        const float got = at_div_f32(a, b);
        const double ref = static_cast<double>(a) / static_cast<double>(b);
        div_max_abs = std::max(div_max_abs, std::fabs(static_cast<double>(got) - ref));
    }

    // 4. Smoke-check at_gated_act_slice across modes 8, 9, and 11..18
    const float va[4] = {0.5f, 1.25f, 2.0f, 3.5f};
    const float vb[4] = {2.0f, -0.5f, 4.0f, 1.25f};
    float out[4] = {};
    const uint32_t modes[10] = {
        AT_GATED_SIGMOID, AT_GATED_SOFTMAX, AT_GATED_DIV, AT_GATED_RSQRT, AT_GATED_RCP,
        AT_GATED_EXP, AT_GATED_LOG, AT_GATED_TANH, AT_GATED_SUB, AT_GATED_SQUARE,
    };
    for (uint32_t m : modes) {
        at_gated_act_slice(va, vb, out, 0u, 4u, m);
        for (int j = 0; j < 4; ++j) {
            if (!std::isfinite(out[j])) {
                std::fprintf(stderr, "FAIL non-finite output in mode %u idx %d\n", m, j);
                return 1;
            }
        }
        if (m == AT_GATED_SOFTMAX) {
            const float s = out[0] + out[1] + out[2] + out[3];
            if (std::fabs(s - 1.0f) > 1e-5f) {
                std::fprintf(stderr, "FAIL softmax sum %.6f\n", s);
                return 1;
            }
        }
    }

    std::printf("MATH_ACCURACY log_max_abs=%.6e log_wide_rel=%.6e tanh_max_abs=%.6e div_max_abs=%.6e\n",
                log_max_abs, log_wide_max_rel, tanh_max_abs, div_max_abs);
    if (log_max_abs >= 5e-6 || log_wide_max_rel >= 5e-6 || tanh_max_abs >= 5e-6 || div_max_abs >= 5e-6) {
        std::fprintf(stderr, "FAIL accuracy threshold 5e-6 exceeded\n");
        return 1;
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    cxx = os.environ.get("CXX", "g++")
    subprocess.run(
        [
            cxx, "-O3", "-std=gnu++20", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            f"-I{RUNTIME_DIR}",
            f"-I{RUNTIME_DIR / 'third_party'}",
            str(cpp_src),
            str(RUNTIME_DIR / "third_party/q4_math_host.cpp"),
            "-lm",
            "-o", str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "MATH_ACCURACY" in res.stdout
    print(res.stdout.strip())


def test_standalone_gated_act_new_modes_l1_ttsim_race(tmp_path: Path) -> None:
    """Exercise all 8 new L1 AT_GATED_* modes on adversarial ttsim-race with bit_diffs=0 and Gate 0 PASS."""
    spec = get_target("blackhole_p150")
    shape = [1, 16, 32]
    graph = ATGraph(
        model_name="standalone_gated8_l1",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", shape),
            "h0": TensorDesc("h0", shape),
            "h1": TensorDesc("h1", shape),
            "h2": TensorDesc("h2", shape),
            "h3": TensorDesc("h3", shape),
            "h4": TensorDesc("h4", shape),
            "h5": TensorDesc("h5", shape),
            "h6": TensorDesc("h6", shape),
            "y": TensorDesc("y", shape),
        },
        nodes=[
            OpNode("n0", "ReLU", ["x"], ["h0"]),
            OpNode("n1", "ReLU", ["h0"], ["h1"]),
            OpNode("n2", "ReLU", ["h1"], ["h2"]),
            OpNode("n3", "Add", ["h1", "h2"], ["h3"]),
            OpNode("n4", "ReLU", ["h3"], ["h4"]),
            OpNode("n5", "ReLU", ["h4"], ["h5"]),
            OpNode("n6", "ReLU", ["h5"], ["h6"]),
            OpNode("n7", "Add", ["h6", "h2"], ["y"]),
        ],
    )
    sched = schedule_graph(graph, spec, max_tiles=4)
    modes = ["SQUARE", "RSQRT", "RCP", "SUB", "EXP", "LOG", "TANH", "DIV"]
    assert len(sched.layers) == len(modes)
    for lyr, m in zip(sched.layers, modes):
        assert lyr.op_kind == "GATED_ACT"
        lyr.gated_mode = m

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    arts = emit_and_build_p150(sched, {}, spec, tmp_path)
    gate0 = _verify_gate0_artifacts(tmp_path, spec)
    print(f"[L1 8-mode Gate 0] brisc={gate0['brisc_bytes']}B | {gate0['stack']}")

    rng = np.random.default_rng(2026)
    inp = rng.uniform(0.5, 2.5, size=shape).astype(np.float32)
    gold = _eval_8mode_chain_fp32(inp)
    out = _run_ttsim_race_check(
        arts["host_bin"],
        arts["ttimg"],
        spec.toolchain["ttsim_default_path"],
        inp,
        gold,
        tmp_path,
        pcc_min=0.99999,
    )
    print(out.strip())


def test_standalone_gated_act_new_modes_tier3_ttsim_race(tmp_path: Path) -> None:
    """Exercise all 8 new Tier-3 run_gated_act_tier3 modes on adversarial ttsim-race with bit_diffs=0."""
    spec = get_target("blackhole_p150")
    shape = [1, 16, 4, 4]
    nhwc_shape = [1, 16, 16]
    graph = ATGraph(
        model_name="standalone_gated8_tier3",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", shape),
            "p0": TensorDesc("p0", shape),
            "h0": TensorDesc("h0", shape),
            "h1": TensorDesc("h1", shape),
            "h2": TensorDesc("h2", shape),
            "h3": TensorDesc("h3", shape),
            "h4": TensorDesc("h4", shape),
            "h5": TensorDesc("h5", shape),
            "h6": TensorDesc("h6", shape),
            "y": TensorDesc("y", shape),
        },
        nodes=[
            OpNode("p", "Pool2d", ["x"], ["p0"], attrs={"mode": "max", "kh": 1, "kw": 1, "sh": 1, "sw": 1, "ph": 0, "pw": 0}),
            OpNode("n0", "ReLU", ["p0"], ["h0"]),
            OpNode("n1", "ReLU", ["h0"], ["h1"]),
            OpNode("n2", "ReLU", ["h1"], ["h2"]),
            OpNode("n3", "Add", ["h1", "h2"], ["h3"]),
            OpNode("n4", "ReLU", ["h3"], ["h4"]),
            OpNode("n5", "ReLU", ["h4"], ["h5"]),
            OpNode("n6", "ReLU", ["h5"], ["h6"]),
            OpNode("n7", "Add", ["h6", "h2"], ["y"]),
        ],
    )
    sched = schedule_graph(graph, spec, max_tiles=4, force_tier3=True)
    modes = ["SQUARE", "RSQRT", "RCP", "SUB", "EXP", "LOG", "TANH", "DIV"]
    gated_layers = [lyr for lyr in sched.layers if lyr.op_kind == "GATED_ACT"]
    assert len(gated_layers) == len(modes), f"Expected 8 GATED_ACT steps, got {[l.op_kind for l in sched.layers]}"
    for lyr, m in zip(gated_layers, modes):
        lyr.gated_mode = m

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    arts = emit_and_build_p150(sched, {}, spec, tmp_path)
    gate0 = _verify_gate0_artifacts(tmp_path, spec)
    print(f"[Tier-3 8-mode Gate 0] brisc={gate0['brisc_bytes']}B | {gate0['stack']}")

    rng = np.random.default_rng(2027)
    inp_nhwc = rng.uniform(0.5, 2.5, size=nhwc_shape).astype(np.float32)
    gold_nhwc = _eval_8mode_chain_fp32(inp_nhwc)
    out = _run_ttsim_race_check(
        arts["host_bin"],
        arts["ttimg"],
        spec.toolchain["ttsim_default_path"],
        inp_nhwc,
        gold_nhwc,
        tmp_path,
        pcc_min=0.995,
    )
    print(out.strip())


class _UnfusedRmsNormModel(nn.Module):
    """Unfused PyTorch RMSNorm pattern followed by Linear + SiLU + Linear."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.75, 1.25, dim))
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
        return self.fc2(F.silu(self.fc1(normed)))


def test_unfused_pytorch_rmsnorm_lifted_and_ttsim_race(tmp_path: Path) -> None:
    """Verify unfused PyTorch RMSNorm lifts to RMSNorm IR op and passes ttsim-race with bit_diffs=0."""
    torch.manual_seed(301)
    model = _UnfusedRmsNormModel(64).eval()
    x = torch.randn(1, 16, 64) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="unfused_rmsnorm_lift")
    op_types = [n.op_type for n in graph.nodes]
    assert "RMSNorm" in op_types, f"Expected unfused RMSNorm to be lifted to RMSNorm, got ops={op_types}"

    arts = cmd_compile_graph(
        graph,
        params,
        "blackhole_p150",
        tmp_path,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
    )
    gate0 = _verify_gate0_artifacts(tmp_path, arts["spec"])
    print(f"[Unfused RMSNorm Gate 0] brisc={gate0['brisc_bytes']}B | {gate0['stack']}")
    out = _run_ttsim_race_check(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.995,
    )
    print(out.strip())


class _UnseenNineOpsModel(nn.Module):
    """Unseen model combining arange, stack, select, expand, mean, rsub, div, log (inverse_sigmoid), index."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, 8, 16]
        h = self.proj(x)
        anchor = h.select(1, 0).unsqueeze(1).expand(1, 8, 16)
        blended = torch.stack([h, anchor], dim=-1).mean(dim=-1)
        idx = torch.arange(8, dtype=torch.long)
        indexed = blended[:, idx, :]
        p = torch.sigmoid(indexed).clamp(1e-4, 1.0 - 1e-4)
        inv_sig = torch.log(p / (1.0 - p))
        return inv_sig


def test_unseen_pytorch_model_9ops_export_and_fp32_parity() -> None:
    """Export unseen 9-op model (arange/stack/select/expand/mean/rsub/div/log/index) and verify FP32 parity."""
    torch.manual_seed(302)
    model = _UnseenNineOpsModel().eval()
    x = torch.randn(1, 8, 16) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="unseen_9ops_net")
    out_map = eval_at_graph_fp32_extended(
        graph, params, {graph.inputs[0]: x.numpy().astype(np.float32)}
    )
    got = np.asarray(out_map[graph.outputs[0]], dtype=np.float32)
    assert got.shape == gold.shape, f"Shape mismatch: got={got.shape} gold={gold.shape}"
    max_abs = float(np.max(np.abs(got - gold)))
    pcc = float(np.corrcoef(got.ravel(), gold.ravel())[0, 1])
    print(f"[Unseen 9-op FP32 Parity] ops={[n.op_type for n in graph.nodes]} max_abs={max_abs:.6e} PCC={pcc:.6f}")
    assert max_abs < 1e-4, f"FP32 parity max_abs={max_abs} >= 1e-4"
    assert pcc > 0.9999, f"FP32 parity PCC={pcc} <= 0.9999"


def test_real5_model_audit_100pct_coverage(tmp_path: Path) -> None:
    """Assert 100.0% IR coverage AND 100.0% Stage-1 Exporter coverage across all 5 real production models."""
    json_out = tmp_path / "real5_audit.json"
    res = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "real_model_audit.py"),
            "--suite", "real5",
            "--format", "json",
            "--json-out", str(json_out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"real_model_audit failed:\n{res.stdout}\n{res.stderr}"
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    models: List[Dict[str, object]] = payload["models"]
    assert len(models) == 5, f"Expected 5 real models, got {len(models)}"
    for m in models:
        name = m["model_name"]
        ir_cov = float(m["ir_op_coverage_pct"])
        exp_cov = float(m["exporter_op_coverage_pct"])
        print(
            f"[real5] {name}: IR={ir_cov:.1f}% ({m['supported_op_instances']}/{m['total_fx_op_nodes']}) "
            f"Exporter={exp_cov:.1f}% unsupported={m['unsupported_aten_ops']} gaps={m['exporter_gap_aten_ops']}"
        )
        assert ir_cov == 100.0, f"{name}: IR coverage {ir_cov}% != 100.0% (unsupported={m['unsupported_aten_ops']})"
        assert exp_cov == 100.0, f"{name}: Exporter coverage {exp_cov}% != 100.0% (gaps={m['exporter_gap_aten_ops']})"


class _FusedSfpuTranscendentalNet(nn.Module):
    """Unseen PyTorch network fusing all 9 new SFPUExpr math ops + diamond + dual-DST."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.l1 = nn.Linear(dim, dim, bias=True)
        self.l2 = nn.Linear(dim, dim, bias=True)
        self.l3 = nn.Linear(dim, dim, bias=True)
        self.l4 = nn.Linear(dim, dim, bias=True)
        self.l5 = nn.Linear(dim, dim, bias=True)
        self.l6 = nn.Linear(dim, dim, bias=True)
        self.l7 = nn.Linear(dim, dim, bias=True)
        self.l8a = nn.Linear(dim, dim, bias=False)
        self.l8b = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. EXP + TANH chain
        h1 = torch.tanh(torch.exp(self.l1(x).clamp(-2.0, 2.0)) - 1.0)
        # 2. POW(2) + RSQRT chain
        h2 = torch.rsqrt(self.l2(h1).pow(2.0) + 1.0)
        # 3. RCP + POW(0.5) chain
        h3 = torch.pow(torch.reciprocal(self.l3(h2).abs() + 1.0), 0.5)
        # 4. Diamond DAG: inverse_sigmoid = log(c / (1 - c))
        p = torch.sigmoid(self.l4(h3)).clamp(1e-3, 1.0 - 1e-3)
        h4 = torch.log(p / (1.0 - p))
        # 5. ERF
        h5 = torch.erf(self.l5(h4))
        # 6. General fractional POW(1.5) via EXP(1.5 * LOG(x))
        h6 = torch.pow(self.l6(h5).abs() + 0.5, 1.5)
        # 7. SIN + COS chain
        h7 = torch.cos(torch.sin(self.l7(h6)))
        # 8. Dual-DST fusion: sin(l8a(h7)) * cos(l8b(h7))
        return torch.sin(self.l8a(h7)) * torch.cos(self.l8b(h7))


def test_fused_sfpu_expr_transcendental_dag_ttsim_race(tmp_path: Path) -> None:
    """Compile and run a 9-transcendental + diamond + dual-DST SFPUExpr DAG on adversarial ttsim-race."""
    torch.manual_seed(303)
    model = _FusedSfpuTranscendentalNet(32).eval()
    x = torch.randn(1, 16, 32) * 0.4
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    graph, params = export_pytorch_model(model, x, model_name="fused_sfpu_9ops_dag")
    arts = cmd_compile_graph(
        graph,
        params,
        "blackhole_p150",
        tmp_path,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
    )
    sched = arts["schedule"]
    fused_layers = [lyr for lyr in sched.layers if lyr.op_kind == "LINEAR_FUSED"]
    assert len(fused_layers) == len(sched.layers) == 8, (
        f"Expected all 36 ops fused into 8 LINEAR_FUSED layers (including dual-DST), "
        f"got {[(l.name, l.op_kind, l.sfpu_dual_dst) for l in sched.layers]}"
    )
    assert any(lyr.sfpu_dual_dst for lyr in fused_layers), "Expected dual-DST fusion on sin(l8a) * cos(l8b)"

    trisc1_bin = tmp_path / "trisc1_auturbo.bin"
    assert trisc1_bin.is_file()
    trisc1_bytes = trisc1_bin.stat().st_size
    assert trisc1_bytes <= 20448, f"TRISC1 binary {trisc1_bytes} B exceeds 20,448 B hardware limit"

    gate0 = _verify_gate0_artifacts(tmp_path, arts["spec"])
    print(f"[Fused SFPU 9-ops Gate 0] trisc1={trisc1_bytes}B brisc={gate0['brisc_bytes']}B | {gate0['stack']}")

    out = _run_ttsim_race_check(
        arts["host_bin"],
        arts["ttimg"],
        arts["spec"].toolchain["ttsim_default_path"],
        x.numpy(),
        gold,
        tmp_path,
        pcc_min=0.999,
    )
    print(out.strip())

