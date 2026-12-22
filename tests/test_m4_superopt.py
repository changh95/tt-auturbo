# SPDX-License-Identifier: Apache-2.0
"""Milestone M4 (v1.0) tests: Model-Agnostic Superoptimizer, HIL Calibration, and E2E Suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

from benchmarks.bench_e2e import (
    _parse_auturbo_stdout,
    format_summary_table,
    main as bench_e2e_main,
)
from benchmarks.e2e_models import (
    E2E_BENCHMARKS,
    E2E_ORDER,
    build_bevformer_e2e,
    build_groot_n17_e2e_4step,
    build_meteor2_e2e,
    build_pi05_e2e_10step,
    build_yolox_e2e,
    count_params,
)
from benchmarks.models import VlaBackboneModel, _init_deterministic
from compiler.multistage import compile_graph_v2
from frontend.export_torch import export_pytorch_model
from ir.regions import StaticLoopOp
from optimizer.scheduler import schedule_graph
import optimizer.superopt as superopt_mod
from optimizer.superopt import (
    HilCalibration,
    SuperoptCandidate,
    SuperoptResult,
    attach_schedule_predictions,
    fit_hil_calibration,
    parse_silicon_profile,
    superoptimize_graph,
)
from targets.target_spec import get_target
from verifier.at_verify import VerificationVerdict, Violation, verify_schedule


class _CompactResidualMlp(nn.Module):
    """Generic 4-layer Pre-Norm Residual MLP for fast superoptimizer tests."""

    def __init__(self, d_in: int = 128, d_hid: int = 256, d_out: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hid, bias=False)
        self.ln1 = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc1 = nn.Linear(d_hid, d_hid, bias=False)
        self.ln2 = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2 = nn.Linear(d_hid, d_hid, bias=False)
        self.ln3 = nn.LayerNorm(d_hid, eps=1e-5)
        self.out_proj = nn.Linear(d_hid, d_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.in_proj(x))
        h = h + torch.nn.functional.silu(self.fc1(self.ln1(h)))
        h = h + torch.nn.functional.gelu(self.fc2(self.ln2(h)), approximate="tanh")
        return self.out_proj(self.ln3(h))


def _make_compact_mlp_graph():
    torch.manual_seed(2026)
    m = _CompactResidualMlp().eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, 0.0, 0.08)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
    x = torch.randn(1, 16, 128, dtype=torch.float32) * 0.5
    graph, params = export_pytorch_model(m, x, model_name="compact_res_mlp")
    return graph, params, x.numpy().astype(np.float32)


# =============================================================================
# 1. Offline 4-Tier Model-Agnostic Superoptimizer Tests
# =============================================================================


def test_superoptimize_finds_faster_verified_schedule_meeting_pcc() -> None:
    """superoptimize_graph finds a faster BFP4/LoFi (or mixed) verified schedule meeting target_pcc."""
    spec = get_target("blackhole_p150")
    graph, params, x_np = _make_compact_mlp_graph()

    res: SuperoptResult = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.990,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=6,
        calib_input=x_np,
    )

    assert isinstance(res.best_candidate, SuperoptCandidate)
    assert res.best_candidate.verified is True
    assert res.best_candidate.measured_pcc is not None
    assert res.best_candidate.measured_pcc >= 0.990
    assert res.speedup_vs_default > 1.0
    assert res.best_candidate.fidelity == 1 or res.best_candidate.weight_format == "BFP4"
    assert res.elapsed_s >= 0.0
    assert len(res.all_candidates) >= 2

    # Confirm the winning schedule passes Stage 4 at-verify-rs directly.
    best_g = res.best_graph if res.best_graph is not None else graph
    verdict = verify_schedule(res.best_schedule, spec, best_g, prefer_rust=True)
    assert verdict.accepted is True, verdict.summary()
    assert "at-verify-rs" in verdict.engine

    # Baseline without BFP4/LoFi stays at BFP8/HiFi2.
    res_strict = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.999,
        allow_bfp4=False,
        allow_lofi=False,
        beam_width=4,
        calib_input=x_np,
    )
    assert res_strict.best_candidate.verified is True
    assert res_strict.best_candidate.weight_format in ("BFP8", "BF16")
    assert res_strict.best_candidate.fidelity == 2
    assert (res_strict.best_candidate.measured_pcc or 0.0) >= 0.999
    assert res.best_candidate.predicted_us < res_strict.best_candidate.predicted_us


def test_superoptimize_strict_pcc_promotes_away_from_inaccurate_bfp4() -> None:
    """When target_pcc is very strict (0.9995), superoptimizer promotes to higher-precision verified plan."""
    spec = get_target("blackhole_p150")
    graph, params, x_np = _make_compact_mlp_graph()

    res = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.9995,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=6,
        calib_input=x_np,
    )
    assert res.best_candidate.verified is True
    assert res.best_candidate.measured_pcc is not None
    assert res.best_candidate.measured_pcc >= 0.9995
    verdict = verify_schedule(res.best_schedule, spec, res.best_graph or graph, prefer_rust=True)
    assert verdict.accepted is True


def test_superoptimize_mandatorily_discards_stage4_rejected_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any candidate rejected by Stage 4 verify_schedule is strictly discarded and counted."""
    spec = get_target("blackhole_p150")
    graph, params, x_np = _make_compact_mlp_graph()

    real_verify = verify_schedule

    def _reject_bfp4(schedule, tgt_spec, g=None, prefer_rust=True):
        if any(lyr.weight_format == "BFP4" for lyr in schedule.layers):
            return VerificationVerdict(
                accepted=False,
                target_id=tgt_spec.target_id,
                model_name=schedule.model_name,
                violations=[Violation(level=2, rule="SYNTHETIC_REJECT", message="Planted rejection")],
                engine="at-verify-rs",
            )
        return real_verify(schedule, tgt_spec, g, prefer_rust=prefer_rust)

    monkeypatch.setattr(superopt_mod, "verify_schedule", _reject_bfp4)

    res = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.990,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=4,
        calib_input=x_np,
    )
    assert res.rejected_count > 0
    assert res.best_candidate.verified is True
    assert res.best_candidate.weight_format != "BFP4"
    assert all(lyr.weight_format != "BFP4" for lyr in res.best_schedule.layers)


def test_superoptimize_applies_hil_calibration() -> None:
    """HilCalibration scales analytical per-layer predictions during superoptimizer ranking."""
    spec = get_target("blackhole_p150")
    graph, params, x_np = _make_compact_mlp_graph()

    cal = HilCalibration(
        scale_linear=1.25,
        scale_attn=0.90,
        scale_misc=1.10,
        overhead_cycles_per_layer=500.0,
        r2_score=0.995,
        mae_pct=2.1,
    )
    res_raw = superoptimize_graph(
        graph, params, spec, target_pcc=0.990, allow_bfp4=False, allow_lofi=False, calib_input=x_np
    )
    res_cal = superoptimize_graph(
        graph, params, spec, target_pcc=0.990, calibration=cal, allow_bfp4=False, allow_lofi=False, calib_input=x_np
    )
    assert res_cal.best_candidate.verified is True
    expected_cyc = cal.predict_schedule_cycles(res_cal.best_schedule)
    assert res_cal.best_candidate.predicted_cycles == pytest.approx(expected_cyc, rel=1e-3)
    assert res_cal.best_candidate.predicted_us > res_raw.best_candidate.predicted_us


def test_superoptimize_transformer_with_attn_and_rope() -> None:
    """superoptimize_graph generalizes model-agnostically to RoPE + GQA Attention + SwiGLU graphs."""
    spec = get_target("blackhole_p150")
    model = _init_deterministic(
        VlaBackboneModel(
            num_layers=2,
            dim=128,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=32,
            ffn_dim=256,
            in_dim=32,
            out_dim=32,
            glu_act="silu",
        ),
        seed=2026,
    )
    torch.manual_seed(202699)
    x = torch.randn(1, 16, 32, dtype=torch.float32) * 0.5
    graph, params = export_pytorch_model(model, x, model_name="mini_gqa_transformer")

    res = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.990,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=4,
        calib_input=x.numpy().astype(np.float32),
    )
    assert res.best_candidate.verified is True
    assert res.best_candidate.measured_pcc is not None
    assert res.best_candidate.measured_pcc >= 0.990
    assert res.speedup_vs_default > 1.0
    verdict = verify_schedule(res.best_schedule, spec, res.best_graph or graph, prefer_rust=True)
    assert verdict.accepted is True, verdict.summary()
    assert "at-verify-rs" in verdict.engine


# =============================================================================
# 2. Silicon Profile Parser & HIL Calibration Fitting Tests
# =============================================================================


def test_parse_silicon_profile_step_and_kind_modes() -> None:
    """parse_silicon_profile parses both per-step and aggregate per-kind auturbo_run --profile output."""
    step_stdout = """
[Boot & Ping] OK | tiles_verified=120 trisc_mask=0x7 csr_7c0=0x40008
[Run] mode=p150-silicon layers=6 total_cycles=145000 est_us@1.35GHz=107.41 us
  step  0 [LINEAR_FUSED]:    32100 cycles ( 23.78 us @ 1.35 GHz)
  step  1 [POOL2D      ]:     4850 cycles (  3.59 us @ 1.35 GHz)
  step  2 [FLASH_ATTN  ]:    51200 cycles ( 37.93 us @ 1.35 GHz)
  step  3 [RESIZE      ]:     6100 cycles (  4.52 us @ 1.35 GHz)
  step  4 [GRID_SAMPLE ]:     8450 cycles (  6.26 us @ 1.35 GHz)
  step  5 [LINEAR_FUSED]:    42300 cycles ( 31.33 us @ 1.35 GHz)
  kind LINEAR_FUSED ( 2 steps):     74400 cycles (  55.11 us @ 1.35 GHz)
"""
    # Prefers per-step rows when both step and kind summaries appear (no double-counting).
    rows = parse_silicon_profile(step_stdout)
    assert len(rows) == 6
    assert all(r["granularity"] == "step" for r in rows)
    assert rows[0]["step_idx"] == 0
    assert rows[0]["op_kind"] == "LINEAR_FUSED"
    assert rows[0]["actual_cycles"] == 32100.0
    assert rows[2]["op_kind"] == "FLASH_ATTN"
    assert rows[4]["op_kind"] == "GRID_SAMPLE"

    # Large-model stdout (>32 steps) emits only per-kind aggregate summaries.
    kind_stdout = """
[Run] mode=p150-silicon layers=61 total_cycles=820000 est_us@1.35GHz=607.41 us
  kind LINEAR_FUSED (46 steps):    590000 cycles ( 437.04 us @ 1.35 GHz)
  kind FLASH_ATTN   (12 steps):    185000 cycles ( 137.04 us @ 1.35 GHz)
  kind POOL2D       ( 3 steps):     45000 cycles (  33.33 us @ 1.35 GHz)
"""
    krows = parse_silicon_profile(kind_stdout)
    assert len(krows) == 3
    assert all(r["granularity"] == "kind" for r in krows)
    assert krows[0]["op_kind"] == "LINEAR_FUSED"
    assert krows[0]["num_steps"] == 46
    assert krows[0]["actual_cycles"] == 590000.0
    assert krows[1]["op_kind"] == "FLASH_ATTN"
    assert krows[1]["num_steps"] == 12


def test_fit_hil_calibration_recovers_factors_and_json_roundtrip(tmp_path: Path) -> None:
    """parse_silicon_profile + fit_hil_calibration recover ground-truth scales with mae_pct < 5%."""
    rng = np.random.default_rng(2026)
    true_lin = 1.18
    true_attn = 0.86
    true_misc = 1.34
    true_ov = 450.0

    # Construct realistic auturbo_run --profile output paired with analytical predictions.
    spec_steps = [
        ("LINEAR_FUSED", 12000.0),
        ("LINEAR_FUSED", 28000.0),
        ("LINEAR_FUSED", 55000.0),
        ("LINEAR_FUSED", 92000.0),
        ("FLASH_ATTN", 18000.0),
        ("FLASH_ATTN", 41000.0),
        ("FLASH_ATTN", 76000.0),
        ("NORM", 6500.0),
        ("POOL2D", 9200.0),
        ("RESIZE", 14000.0),
        ("GRID_SAMPLE", 21500.0),
        ("ROPE", 8000.0),
    ]
    lines: List[str] = ["[Run] mode=p150-silicon layers=12 total_cycles=400000 est_us@1.35GHz=296.30 us"]
    pred_by_step: Dict[int, float] = {}
    for idx, (kind, pred_cyc) in enumerate(spec_steps):
        scale = true_lin if kind == "LINEAR_FUSED" else (true_attn if kind == "FLASH_ATTN" else true_misc)
        jitter = float(rng.uniform(0.985, 1.015))
        act_cyc = int(round((scale * pred_cyc + true_ov) * jitter))
        pred_by_step[idx] = pred_cyc
        lines.append(f"  step {idx:2d} [{kind:<12s}]: {act_cyc:8d} cycles ({act_cyc / 1350.0:6.2f} us @ 1.35 GHz)")

    parsed = parse_silicon_profile("\n".join(lines))
    for row in parsed:
        row["predicted_cycles"] = pred_by_step[int(row["step_idx"])]

    cal = fit_hil_calibration(parsed)
    assert cal.mae_pct < 5.0
    assert cal.r2_score > 0.99
    assert cal.scale_linear == pytest.approx(true_lin, rel=0.05)
    assert cal.scale_attn == pytest.approx(true_attn, rel=0.05)
    assert cal.scale_misc == pytest.approx(true_misc, rel=0.05)
    assert cal.overhead_cycles_per_layer == pytest.approx(true_ov, abs=200.0)

    # JSON serialization roundtrip.
    cal_path = tmp_path / "hil_calib.json"
    cal.save(cal_path)
    loaded = HilCalibration.load(cal_path)
    assert loaded == cal

    # Unobserved op families retain safe unit prior (1.0), never collapsing to 0.
    lin_only = [r for r in parsed if r["op_kind"] == "LINEAR_FUSED"]
    cal_partial = fit_hil_calibration(lin_only)
    assert cal_partial.scale_linear == pytest.approx(true_lin, rel=0.08)
    assert cal_partial.scale_attn == pytest.approx(1.0, abs=1e-4)
    assert cal_partial.scale_misc == pytest.approx(1.0, abs=1e-4)

    # Also verify attach_schedule_predictions integrates directly with an ATSchedule.
    spec = get_target("blackhole_p150")
    graph, _params, _x = _make_compact_mlp_graph()
    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    synth_lines = [
        f"  step {lyr.step_idx:2d} [{lyr.op_kind:<12s}]: {int(round(lyr.predicted_cycles * 1.1)):8d} cycles "
        f"({lyr.predicted_cycles * 1.1 / 1350.0:6.2f} us @ 1.35 GHz)"
        for lyr in sched.layers
    ]
    enriched = attach_schedule_predictions(parse_silicon_profile("\n".join(synth_lines)), sched)
    assert all(r["predicted_cycles"] > 0.0 for r in enriched)
    cal_sched = fit_hil_calibration(enriched)
    assert cal_sched.mae_pct < 1.0


# =============================================================================
# 3. Genuine E2E Benchmark Models (Single-Stage Multi-Primitive & ATGraphV2)
# =============================================================================


def test_e2e_registry_contract_and_order() -> None:
    """E2E_BENCHMARKS and E2E_ORDER expose all 5 canonical M4 E2E models deterministically."""
    assert E2E_ORDER == [
        "yolox_e2e",
        "bevformer_e2e",
        "meteor2_e2e",
        "pi05_e2e_10step",
        "groot_n17_e2e_4step",
    ]
    assert set(E2E_BENCHMARKS.keys()) == set(E2E_ORDER)
    assert E2E_BENCHMARKS["pi05_e2e_10step"].trip_count == 10
    assert E2E_BENCHMARKS["groot_n17_e2e_4step"].trip_count == 4


def test_yolox_e2e_export_stage4_and_superopt() -> None:
    """yolox_e2e (32x32 + MaxPool2d SPPF + PAFPN Resize) exports, pins 100% L1, and passes at-verify-rs."""
    spec = get_target("blackhole_p150")
    model, x = build_yolox_e2e()
    assert tuple(x.shape) == (1, 64, 32, 32)
    assert count_params(model) > 4_000_000

    graph, params = export_pytorch_model(model, x, model_name="yolox_e2e")
    assert graph.metadata["fp32_fold_pcc"] >= 0.999999
    op_types = {n.op_type for n in graph.nodes}
    assert {"Pool2d", "Resize", "Concat", "Im2Col", "Linear"}.issubset(op_types)
    assert sum(1 for n in graph.nodes if n.op_type == "Pool2d") >= 4  # Stem + 3x SPPF

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    assert sched.summary["l1_pinned_layers"] == sched.summary["num_linear_layers"]
    verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
    assert verdict.accepted is True, verdict.summary()
    assert "at-verify-rs" in verdict.engine

    # Superoptimizer produces a faster verified schedule on yolox_e2e.
    sopt = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.985,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=3,
        tile_candidates=[120],
    )
    assert sopt.best_candidate.verified is True
    assert sopt.speedup_vs_default > 1.0


def test_meteor2_e2e_export_stage4_with_gridsample_resize_pool() -> None:
    """meteor2_e2e (MaxPool2d + Resize + GridSample BEV lift + 4 heads) exports and passes at-verify-rs."""
    spec = get_target("blackhole_p150")
    model, x = build_meteor2_e2e()
    assert tuple(x.shape) == (1, 64, 16, 16)
    assert count_params(model) > 10_000_000

    graph, params = export_pytorch_model(model, x, model_name="meteor2_e2e")
    assert graph.metadata["fp32_fold_pcc"] >= 0.999999
    op_types = {n.op_type for n in graph.nodes}
    assert {"Pool2d", "Resize", "GridSample", "Concat", "Im2Col", "Linear"}.issubset(op_types)

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    assert sched.summary["l1_pinned_layers"] == sched.summary["num_linear_layers"]
    verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
    assert verdict.accepted is True, verdict.summary()
    assert "at-verify-rs" in verdict.engine
    assert any(lyr.op_kind == "GRID_SAMPLE" for lyr in sched.layers)
    assert any(lyr.op_kind == "RESIZE" for lyr in sched.layers)
    assert any(lyr.op_kind == "POOL2D" for lyr in sched.layers)

    sopt = superoptimize_graph(
        graph,
        params,
        spec,
        target_pcc=0.985,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=3,
        tile_candidates=[120],
    )
    assert sopt.best_candidate.verified is True
    assert sopt.speedup_vs_default > 1.0


def test_bevformer_e2e_export_stage4_with_cross_attn() -> None:
    """bevformer_e2e (Conv stem + 6L Self-Attn + CrossAttn(128, 64) + 3D head) exports and passes at-verify-rs."""
    spec = get_target("blackhole_p150")
    model, x = build_bevformer_e2e()
    assert tuple(x.shape) == (1, 64, 16, 16)

    graph, _params = export_pytorch_model(model, x, model_name="bevformer_e2e")
    assert graph.metadata["fp32_fold_pcc"] >= 0.999999
    cross_nodes = [n for n in graph.nodes if n.op_type == "CrossAttn"]
    self_nodes = [n for n in graph.nodes if n.op_type == "ScaledDotProductAttn"]
    assert len(cross_nodes) == 6
    assert len(self_nodes) == 6
    assert all(n.attrs["seq_q"] == 128 and n.attrs["seq_kv"] == 64 for n in cross_nodes)
    assert any(n.op_type == "Pool2d" for n in graph.nodes)

    sched = schedule_graph(graph, spec, weight_format="BFP8", fidelity=2)
    verdict = verify_schedule(sched, spec, graph, prefer_rust=True)
    assert verdict.accepted is True, verdict.summary()
    assert "at-verify-rs" in verdict.engine


def test_pi05_and_groot_multistep_atgraph_v2_static_loop_verify(tmp_path: Path) -> None:
    """pi05_e2e_10step (311.5M, 10-step) and groot_n17_e2e_4step (453.1M, 4-step) pass O(1) at-verify-rs."""
    spec = get_target("blackhole_p150")

    cases = [
        ("pi05_e2e_10step", build_pi05_e2e_10step, 10, 311_000_000, "pi05_adarms_step_table"),
        ("groot_n17_e2e_4step", build_groot_n17_e2e_4step, 4, 453_000_000, "groot_n17_cond_step_table"),
    ]
    for name, builder, expected_trips, min_params, table_key in cases:
        gv2, x0 = builder(lazy_weights=True)
        assert x0.shape == (1, 16, 32)
        assert gv2.validate() == []
        assert gv2.metadata["total_params"] >= min_params
        assert "action_trajectory" in gv2.state_slots
        assert gv2.state_slots["action_trajectory"].ping_pong is True
        assert gv2.param_store is not None
        assert gv2.param_store.contains(table_key)
        assert gv2.param_store.ref(table_key).shape == (expected_trips, 1, 16, 32)

        loop_ops = [r for r in gv2.regions if isinstance(r, StaticLoopOp)]
        assert len(loop_ops) == 1
        lp = loop_ops[0]
        assert lp.trip_count == expected_trips
        assert lp.carried_slots == ["action_trajectory"]
        assert lp.ping_pong_slots == ["action_trajectory"]
        assert lp.step_stride_bytes == 16 * 32 * 4

        res = compile_graph_v2(
            gv2,
            target_id="blackhole_p150",
            out_dir=tmp_path / name,
            weight_format="BFP8",
            fidelity=2,
            emit_binaries=False,
            run_loop_opt=True,
        )
        assert res.all_verified is True
        assert len(res.loop_manifests) == 1
        lm = res.loop_manifests[0]
        assert lm["trip_count"] == expected_trips
        assert lm["verified"] is True
        assert len(lm["verifier_loop_specs"]) == 2
        body_art = res.stage_artifacts[lp.body.region_id]
        assert "at-verify-rs" in body_art["verifier_engine"]
        assert res.total_predicted_us == pytest.approx(
            body_art["predicted_latency_us"] * expected_trips, abs=1e-2
        )

    # Also verify superoptimize_graph works model-agnostically on ATGraphV2 directly.
    gv2_pi05, _ = build_pi05_e2e_10step(lazy_weights=True)
    sopt_v2 = superoptimize_graph(
        gv2_pi05,
        {},
        spec,
        target_pcc=0.980,
        allow_bfp4=True,
        allow_lofi=True,
        beam_width=2,
        tile_candidates=[120],
    )
    assert sopt_v2.best_candidate.verified is True
    assert sopt_v2.speedup_vs_default > 1.0
    assert sopt_v2.stage_results is not None


# =============================================================================
# 4. End-to-End Benchmark Driver CLI Smoke Test
# =============================================================================


def test_bench_e2e_cli_compile_mode_and_table_formatting(tmp_path: Path) -> None:
    """bench_e2e.py compiles yolox_e2e through Stage 4 + Gate 0 and writes JSON + summary table."""
    json_out = tmp_path / "e2e_compile.json"
    rc = bench_e2e_main([
        "--models", "yolox_e2e",
        "--mode", "compile",
        "--precision", "bfp8_hifi2",
        "--out", str(tmp_path / "build"),
        "--json-out", str(json_out),
    ])
    assert rc == 0
    assert json_out.is_file()
    rows: List[Dict[str, Any]] = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "yolox_e2e"
    assert row["verified"] is True
    assert row["l1_pinned_layers"] == row["num_linear_layers"]
    assert (tmp_path / "build" / "yolox_e2e_bfp8_hifi2" / "auturbo_run").is_file()
    assert (tmp_path / "build" / "yolox_e2e_bfp8_hifi2" / "yolox_e2e.ttimg").is_file()

    table = format_summary_table(rows, mode="compile")
    assert "yolox_e2e" in table
    assert "BFP8/F2" in table

    parsed = _parse_auturbo_stdout(
        "[Gate 2/3: Bit-Exact Check vs Proxy] bit_diffs=0 max_abs=0.000000e+00\n"
        "[End-to-End Device vs PyTorch FP32 Golden] PCC=0.999961 max_abs_diff=8.346573e-04\n"
        "[Bench 20 iters] device_cycles: mean=480000.0 (355.56 us @ 1.35GHz) min=479900 max=480100 | "
        "e2e_wall=361.20 us/infer (2768.5 Hz)\n"
    )
    assert parsed["bit_diffs"] == 0
    assert parsed["pcc"] == pytest.approx(0.999961)
    assert parsed["dev_us"] == pytest.approx(355.56)
    assert parsed["e2e_us"] == pytest.approx(361.20)
    assert parsed["e2e_hz"] == pytest.approx(2768.5)
