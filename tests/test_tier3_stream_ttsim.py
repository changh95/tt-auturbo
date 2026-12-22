# SPDX-License-Identifier: Apache-2.0
"""Tier-3 GDDR6 row-striped activation streaming verifier parity & live ttsim-race tests.

Validates:
  1. Stage 4 v0.5 ``Tier3RowStripeSpec`` Rust (``at-verify-rs``) / Python exact parity
     and planted-bug mutation rejection (weight DRAM overlap, sub-2 KiB SYS-1419 stride,
     intra-stripe row overflow, and unaligned DRAM base).
  2. End-to-end Tier-3 streaming compilation and adversarial ``ttsim-race`` execution
     (``bit_diffs == 0``) on a generic PyTorch CNN containing ``Focus + Conv2d(k=3, s=2)
     + MaxPool2d(5) + Resize(nearest) + Concat + Residual Add``.
"""

from __future__ import annotations

import copy
import inspect
import os
import subprocess
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from emitter.emit_p150 import emit_and_build_p150
from frontend.export_torch import export_pytorch_model
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.at_schedule import ATSchedule
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import (
    Tier3RowStripeSpec,
    check_tier3_row_stripe_for_spec,
    check_tier3_row_stripe_safe,
    tier3_num_stripes,
    tier3_per_ch_stripes,
    verify_schedule,
    verify_schedule_python,
)
from verifier.rust_verify import rust_verifier_bin


def _build_base_fixture() -> Tuple[ATGraph, ATSchedule]:
    spec = get_target("blackhole_p150")
    graph = ATGraph(
        model_name="tier3_row_stripe_fixture",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 16, 64]),
            "h0": TensorDesc("h0", [1, 16, 128]),
            "y": TensorDesc("y", [1, 16, 64]),
        },
        nodes=[
            OpNode("op0", "Linear", ["x"], ["h0"], params={"weight": "w0"}),
            OpNode("op1", "Linear", ["h0"], ["y"], params={"weight": "w1"}),
        ],
    )
    sched = schedule_graph(graph, spec, max_tiles=4)
    return graph, sched


def _valid_row_stripe_entry() -> dict:
    return {
        "tensor_name": "act_tier3_stream",
        "h_rows": 128,
        "row_bytes": 2048,
        "rows_per_stripe": 1,
        "row_stride": 2048,
        "dram_base": 0x0040_0000,
        "weight_dram_end": 0x0020_0000,
        "dram_min_req": 2048,
        "dram_align": 64,
        "active_tiles": 4,
    }


def _mut_weight_dram_overlap(s: ATSchedule) -> None:
    rs = _valid_row_stripe_entry()
    rs["dram_base"] = 0x001F_FFC0
    s.summary["tier3_row_stripes"] = [rs]


def _mut_sub_2k_stride(s: ATSchedule) -> None:
    rs = _valid_row_stripe_entry()
    rs["row_bytes"] = 512
    rs["row_stride"] = 1024
    s.summary["tier3_row_stripes"] = [rs]


def _mut_row_overflow(s: ATSchedule) -> None:
    rs = _valid_row_stripe_entry()
    rs["rows_per_stripe"] = 3
    rs["row_bytes"] = 1024
    rs["row_stride"] = 2048
    s.summary["tier3_row_stripes"] = [rs]


def _mut_unaligned_base(s: ATSchedule) -> None:
    rs = _valid_row_stripe_entry()
    rs["dram_base"] = 0x0040_0020
    s.summary["tier3_row_stripes"] = [rs]


ROW_STRIPE_MUTATIONS: List[Tuple[str, Callable[[ATSchedule], None], str]] = [
    ("WEIGHT_DRAM_OVERLAP", _mut_weight_dram_overlap, "TIER3_ROW_STRIPE_WEIGHT_OVERLAP"),
    ("SUB_2KIB_STRIDE", _mut_sub_2k_stride, "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN"),
    ("ROW_OVERFLOW", _mut_row_overflow, "TIER3_ROW_STRIPE_ROW_OVERFLOW"),
    ("UNALIGNED_BASE", _mut_unaligned_base, "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN"),
]


def test_tier3_row_stripe_valid_accepted_with_rust_python_parity() -> None:
    """Valid Tier3RowStripeSpec passes both at-verify-rs and Python fallback and obeys injectivity + partition."""
    assert rust_verifier_bin(auto_build=False) is not None, "Build at-verify-rs before running tests"
    spec = get_target("blackhole_p150")
    graph, sched = _build_base_fixture()

    entry_single = _valid_row_stripe_entry()
    entry_packed = {
        "tensor_name": "act_tier3_packed_8rows",
        "h_rows": 30,
        "row_bytes": 256,
        "rows_per_stripe": 8,
        "row_stride": 2048,
        "dram_base": 0x0050_0000,
        "weight_dram_end": 0x0020_0000,
        "dram_min_req": 2048,
        "dram_align": 64,
        "active_tiles": 4,
    }
    sched.summary["tier3_row_stripes"] = [entry_single, entry_packed]

    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    for raw in (entry_single, entry_packed):
        s_obj = Tier3RowStripeSpec(
            h_rows=raw["h_rows"],
            row_bytes=raw["row_bytes"],
            rows_per_stripe=raw["rows_per_stripe"],
            row_stride=raw["row_stride"],
            dram_base=raw["dram_base"],
            weight_dram_end=raw["weight_dram_end"],
            dram_min_req=raw["dram_min_req"],
            dram_align=raw["dram_align"],
            active_tiles=raw["active_tiles"],
        )
        assert check_tier3_row_stripe_safe(s_obj)
        assert check_tier3_row_stripe_for_spec(spec, s_obj)
        n_stripes = tier3_num_stripes(s_obj)
        assert tier3_per_ch_stripes(s_obj) == ((n_stripes - 1) // 8) + 1

        # Exact tile partition: disjoint and complete over [0, n_stripes).
        covered: List[int] = []
        for t in range(s_obj.active_tiles):
            s0 = (t * n_stripes) // s_obj.active_tiles
            s1 = ((t + 1) * n_stripes) // s_obj.active_tiles
            covered.extend(range(s0, s1))
        assert covered == list(range(n_stripes))


@pytest.mark.parametrize(
    "name,mut_fn,expected_rule",
    ROW_STRIPE_MUTATIONS,
    ids=[m[0] for m in ROW_STRIPE_MUTATIONS],
)
def test_tier3_row_stripe_planted_bug_parity(
    name: str,
    mut_fn: Callable[[ATSchedule], None],
    expected_rule: str,
) -> None:
    """Every Tier3RowStripeSpec planted bug is rejected identically by Rust at-verify-rs and Python."""
    assert rust_verifier_bin(auto_build=False) is not None, "Build at-verify-rs before running tests"
    spec = get_target("blackhole_p150")
    graph, base = _build_base_fixture()
    mutated = copy.deepcopy(base)
    mut_fn(mutated)

    v_rs = verify_schedule(mutated, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(mutated, spec, graph)
    assert not v_rs.accepted, f"Rust verifier falsely accepted {name}"
    assert not v_py.accepted, f"Python verifier falsely accepted {name}"
    rs_rules = {v.rule for v in v_rs.violations}
    py_rules = {v.rule for v in v_py.violations}
    assert rs_rules == py_rules, f"Rule parity mismatch for {name}: rs={rs_rules} py={py_rules}"
    assert expected_rule in rs_rules, f"Missing expected rule {expected_rule} in {rs_rules}"


class _Tier3StreamingCnn(nn.Module):
    """Generic CNN exercising Focus + Conv2d(k=3, s=2) + MaxPool2d(5) + Resize(nearest) + Concat + Residual Add."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(16, 16, 3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.up_proj = nn.Conv2d(32, 16, 1, stride=1, padding=0, bias=False)
        self.up_bn = nn.BatchNorm2d(16)
        self.skip_conv = nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False)
        self.skip_bn = nn.BatchNorm2d(16)
        self.head = nn.Conv2d(16, 16, 1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2x2 Space-to-Depth Focus: [1, 4, 16, 16] -> [1, 16, 8, 8]
        f0 = x[:, :, 0::2, 0::2]
        f1 = x[:, :, 1::2, 0::2]
        f2 = x[:, :, 0::2, 1::2]
        f3 = x[:, :, 1::2, 1::2]
        focused = torch.cat([f0, f1, f2, f3], dim=1)

        # Conv2d(k=3, s=2) + BN + SiLU: [1, 16, 8, 8] -> [1, 16, 4, 4]
        down = F.silu(self.stem_bn(self.stem(focused)))
        # MaxPool2d(5, s=1, p=2): [1, 16, 4, 4] -> [1, 16, 4, 4]
        pooled = self.pool(down)
        # Concat + Resize(nearest 2x): [1, 32, 4, 4] -> [1, 32, 8, 8]
        merged = torch.cat([down, pooled], dim=1)
        up = F.interpolate(merged, scale_factor=2.0, mode="nearest")
        up_feat = F.silu(self.up_bn(self.up_proj(up)))

        # Residual Add with parallel Conv2d branch: [1, 16, 8, 8]
        skip_feat = F.silu(self.skip_bn(self.skip_conv(focused)))
        res = up_feat + skip_feat
        return self.head(res)


def test_tier3_streaming_cnn_focus_conv_pool_resize_concat_res_ttsim_race(tmp_path: Path) -> None:
    """Export, schedule in Tier-3 streaming mode, formally verify, Gate-0 build, and run ttsim-race with 0 bit diffs."""
    if "force_tier3" not in inspect.signature(schedule_graph).parameters:
        pytest.skip("Tier-3 scheduler force_tier3 path not yet available")

    spec = get_target("blackhole_p150")
    sim_path = spec.toolchain["ttsim_default_path"]
    if not Path(sim_path).is_file():
        pytest.skip(f"ttsim-race library not found at {sim_path}")

    torch.manual_seed(2026)
    model = _Tier3StreamingCnn().eval()
    x = torch.randn(1, 4, 16, 16) * 0.5
    with torch.no_grad():
        gold = model(x).numpy().astype(np.float32)

    in_nhwc = np.ascontiguousarray(x.numpy().transpose(0, 2, 3, 1).reshape(1, 256, 4))
    gold_nhwc = np.ascontiguousarray(gold.transpose(0, 2, 3, 1).reshape(1, 64, 16))

    graph, params = export_pytorch_model(model, x, model_name="tier3_stream_cnn")
    sched = schedule_graph(
        graph,
        spec,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=4,
        force_tier3=True,
    )

    op_kinds = {lyr.op_kind for lyr in sched.layers}
    assert "FOCUS_S2D" in op_kinds, f"Expected FOCUS_S2D in Tier-3 schedule, got {op_kinds}"
    assert "CONV2D_STREAM" in op_kinds, f"Expected CONV2D_STREAM in Tier-3 schedule, got {op_kinds}"
    assert "POOL2D" in op_kinds, f"Expected POOL2D in Tier-3 schedule, got {op_kinds}"
    assert "RESIZE" in op_kinds, f"Expected RESIZE in Tier-3 schedule, got {op_kinds}"
    assert "CONCAT_C" in op_kinds, f"Expected CONCAT_C in Tier-3 schedule, got {op_kinds}"

    # Verify the raw Tier-3 schedule directly with both Rust at-verify-rs and Python fallback.
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted and "at-verify-rs" in v_rs.engine, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    # Also verify formal Tier3RowStripeSpec entries derived from every scheduled DRAM output port.
    row_stripes: List[dict] = []
    wt_end = int(sched.summary.get("dram_act_start_offset", 0))
    for lyr in sched.layers:
        if lyr.out_in_dram:
            h_rows = lyr.im2col_h_out if lyr.im2col_h_out > 0 else lyr.m_logical
            w_cols = lyr.im2col_w_out if lyr.im2col_w_out > 0 else 1
            row_stripes.append(
                {
                    "tensor_name": lyr.output_tensor,
                    "h_rows": h_rows,
                    "row_bytes": w_cols * lyr.n_logical * 2,
                    "rows_per_stripe": lyr.out_dram_rows_per_stripe,
                    "row_stride": lyr.out_dram_row_stride,
                    "dram_base": lyr.out_dram_base,
                    "weight_dram_end": wt_end,
                    "dram_min_req": spec.memory.dram_min_req_bytes,
                    "dram_align": spec.memory.dram_align_bytes,
                    "active_tiles": sched.active_tiles,
                }
            )
    assert row_stripes, "Expected Tier-3 DRAM-resident output tensors in force_tier3 schedule"
    sched_checked = copy.deepcopy(sched)
    sched_checked.summary["tier3_row_stripes"] = row_stripes
    v_rs_stripe = verify_schedule(sched_checked, spec, graph, prefer_rust=True)
    v_py_stripe = verify_schedule_python(sched_checked, spec, graph)
    assert v_rs_stripe.accepted and "at-verify-rs" in v_rs_stripe.engine, v_rs_stripe.summary()
    assert v_py_stripe.accepted, v_py_stripe.summary()

    arts = emit_and_build_p150(sched, params, spec, tmp_path)

    in_bin = tmp_path / "input.f32"
    gold_bin = tmp_path / "golden.f32"
    np.ascontiguousarray(in_nhwc, dtype="<f4").tofile(in_bin)
    np.ascontiguousarray(gold_nhwc, dtype="<f4").tofile(gold_bin)

    env = dict(os.environ)
    env["TTSIM_NOC_RACE"] = "1"
    env["TTSIM_NOC_RACE_LIFO"] = "1"
    env["TTSIM_NOC_RACE_STEP"] = "1"
    cmd = [
        str(arts["host_bin"]),
        "--weights",
        str(arts["ttimg"]),
        "--sim",
        sim_path,
        "--check",
        "--input",
        str(in_bin),
        "--golden",
        str(gold_bin),
        "--pcc-min",
        "0.990000",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"ttsim-race check failed:\n{res.stdout}\n{res.stderr}"
    assert "bit_diffs=0" in res.stdout, f"Expected bit_diffs=0 in ttsim-race output:\n{res.stdout}"
