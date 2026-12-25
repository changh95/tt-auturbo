# SPDX-License-Identifier: Apache-2.0
"""Acceptance tests for the real 5-model production suite and Model-Agnostic Gap Audit."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn as nn

from benchmarks.real_models import (
    REAL5_ORDER,
    REAL_MODELS,
    RealMeteor2BackboneFPN,
    RealMeteor2BevTrunk,
    RealYoloxS640,
    load_bevformer_metadata,
    load_groot_n17_metadata,
    load_meteor2_metadata,
    load_pi05_metadata,
)
from ir.at_graph import SUPPORTED_OPS
from targets.target_spec import get_target
from tools.real_model_audit import (
    audit_module,
    audit_real_model,
    count_unique_params,
    format_markdown_report,
)


def test_real_yolox_s_640_forward_params_and_gflops() -> None:
    """RealYoloxS640 runs on [1,3,640,640] -> [1,8400,85] with exact params & GFLOPs."""
    torch.manual_seed(2026)
    model = RealYoloxS640().eval()
    x = torch.randn(1, 3, 640, 640, dtype=torch.float32) * 0.1

    with torch.no_grad():
        out = model(x)

    assert tuple(out.shape) == (1, 8400, 85)
    assert torch.isfinite(out).all()

    params = count_unique_params(model)
    assert 8_800_000 <= params <= 9_200_000, f"Expected YOLOX-S params in [8.8M, 9.2M], got {params:,}"

    with torch.device("meta"):
        meta_model = RealYoloxS640().eval()
    rep = audit_module(
        meta_model,
        torch.empty(1, 3, 640, 640, device="meta"),
        stage_name="real_yolox_s_640",
    )
    gflops = rep.total_flops / 1e9
    assert 25.0 <= gflops <= 28.5, f"Expected YOLOX-S GFLOPs in [25.0, 28.5], got {gflops:.3f}"
    assert rep.param_count == params
    assert rep.unsupported_op_instances == 0
    assert rep.peak_activation_fp32_bytes == 2 * rep.peak_activation_bf16_bytes
    assert rep.tensors_over_512kib_fp32 > 0
    assert "aten.slice.Tensor" in rep.supported_aten_ops
    assert "aten.max_pool2d.default" in rep.supported_aten_ops
    assert "aten.upsample_nearest2d.vec" in rep.supported_aten_ops


def test_real_meteor2_backbone_fpn_and_bev_trunk_forward() -> None:
    """RealMeteor2BackboneFPN and RealMeteor2BevTrunk match exact METEOR 2 v1.0 shapes."""
    torch.manual_seed(2026)
    cam_model = RealMeteor2BackboneFPN().eval()
    img = torch.randn(1, 3, 648, 1152, dtype=torch.float32) * 0.1

    with torch.no_grad():
        ctx, depth, paint, seg2d = cam_model(img)

    assert tuple(ctx.shape) == (1, 64, 162, 288)
    assert tuple(depth.shape) == (1, 64, 162, 288)
    assert tuple(paint.shape) == (1, 32, 162, 288)
    assert tuple(seg2d.shape) == (1, 21, 162, 288)
    for t in (ctx, depth, paint, seg2d):
        assert torch.isfinite(t).all()
    depth_sum = depth.sum(dim=1)
    assert torch.allclose(depth_sum, torch.ones_like(depth_sum), atol=1e-5)

    bev_model = RealMeteor2BevTrunk().eval()
    lift = torch.randn(1, 64, 400, 250, dtype=torch.float32) * 0.1
    paint_bev = torch.randn(1, 32, 400, 250, dtype=torch.float32) * 0.1

    with torch.no_grad():
        lane_logit, hm, reg, stationary, risk, traj, ego, ego_path_6s, tl, occ_logit = bev_model(
            lift, paint_bev
        )

    assert tuple(lane_logit.shape) == (1, 9, 800, 500)
    assert tuple(hm.shape) == (1, 2, 400, 250)
    assert tuple(reg.shape) == (1, 6, 400, 250)
    assert tuple(stationary.shape) == (1, 1, 400, 250)
    assert tuple(risk.shape) == (1, 1, 400, 250)
    assert tuple(traj.shape) == (1, 39, 400, 250)
    assert tuple(ego.shape) == (1, 42)
    assert tuple(ego_path_6s.shape) == (1, 3, 12, 2)
    assert tuple(tl.shape) == (1, 4)
    assert tuple(occ_logit.shape) == (1, 10, 16, 200, 200)
    for t in (lane_logit, hm, reg, stationary, risk, traj, ego, ego_path_6s, tl, occ_logit):
        assert torch.isfinite(t).all()

    total_params = count_unique_params(cam_model) + count_unique_params(bev_model)
    assert 18_500_000 <= total_params <= 20_500_000, f"Unexpected METEOR 2 params: {total_params:,}"

    full_rep = audit_real_model(REAL_MODELS["real_meteor2_8cam"], device="meta")
    assert 1.0 <= full_rep.total_tflops <= 1.6, f"Expected METEOR 2 TFLOPs in [1.0, 1.6], got {full_rep.total_tflops:.3f}"
    assert full_rep.active_param_count == total_params


def test_real_model_audit_cli_json_and_markdown(tmp_path: Path) -> None:
    """CLI tools/real_model_audit.py emits valid structured JSON and Markdown for real models."""
    repo_root = Path(__file__).resolve().parent.parent
    json_path = tmp_path / "gap_audit.json"
    cmd = [
        sys.executable,
        str(repo_root / "tools" / "real_model_audit.py"),
        "--models",
        "real_yolox_s_640",
        "real_meteor2_cam",
        "--device",
        "meta",
        "--json-out",
        str(json_path),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=True)
    assert "| `real_yolox_s_640` |" in proc.stdout
    assert "| `real_meteor2_cam` |" in proc.stdout
    assert json_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["target_id"] == "blackhole_p150"
    assert set(payload["supported_ir_ops"]) == set(SUPPORTED_OPS)
    assert len(payload["models"]) == 2

    by_name = {m["model_name"]: m for m in payload["models"]}
    yolox = by_name["real_yolox_s_640"]
    m2_cam = by_name["real_meteor2_cam"]

    assert 8_800_000 <= yolox["active_param_count"] <= 9_200_000
    assert 25.0 <= yolox["total_gflops"] <= 28.5
    assert yolox["peak_activation_fp32_bytes"] == 2 * yolox["peak_activation_bf16_bytes"]
    assert yolox["peak_activation_fp32_bytes"] == 32 * 320 * 320 * 4
    assert yolox["tensors_over_512kib_fp32"] > 0
    assert yolox["physics_sol"]["dram_sustained_gbps"] == 440.0
    assert abs(yolox["physics_sol"]["hifi2_tflops_peak"] - 331.776) < 0.01
    assert abs(yolox["physics_sol"]["lofi_tflops_peak"] - 663.552) < 0.01
    assert yolox["physics_sol"]["sol_hifi2_ms"] > 0.0
    assert yolox["physics_sol"]["sol_lofi_ms"] > 0.0

    assert m2_cam["active_param_count"] > 12_000_000
    assert m2_cam["total_gflops"] > 100.0
    assert m2_cam["peak_activation_fp32_bytes"] == 64 * 324 * 576 * 4
    assert m2_cam["tensors_over_512kib_fp32"] > 50
    assert "aten.softmax.int" in m2_cam["supported_aten_ops"]
    assert m2_cam["exporter_gap_aten_ops"] == {}
    assert m2_cam["exporter_op_coverage_pct"] == 100.0


def test_model_agnostic_audit_on_unseen_custom_module() -> None:
    """audit_module accurately classifies supported vs unsupported ATen ops on any nn.Module."""

    class _UnseenCustomNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(8, 16, kernel_size=3, padding=1)
            self.fc = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.conv(x))
            h = torch.cos(h) / 2.0
            h = torch.exp(h)
            h = torch.lgamma(h + 1.5)
            h = torch.atan2(h, h + 0.5)
            pooled = h.mean(dim=(2, 3))
            return self.fc(pooled)

    net = _UnseenCustomNet().eval()
    x = torch.randn(1, 8, 64, 64)
    rep = audit_module(net, x, stage_name="unseen_custom")

    assert rep.param_count == count_unique_params(net)
    assert rep.flops_per_call > 0
    assert "aten.conv2d.default" in rep.supported_aten_ops
    assert "aten.linear.default" in rep.supported_aten_ops
    assert "aten.relu.default" in rep.supported_aten_ops
    assert "aten.cos.default" in rep.supported_aten_ops
    assert "aten.exp.default" in rep.supported_aten_ops
    assert "aten.div.Tensor" in rep.supported_aten_ops
    assert "aten.mean.dim" in rep.supported_aten_ops
    assert "aten.lgamma.default" in rep.unsupported_aten_ops
    assert "aten.atan2.default" in rep.unsupported_aten_ops
    assert rep.unsupported_op_instances == 2


def test_real5_registry_metadata_and_meta_billion_param_audit(tmp_path: Path) -> None:
    """All 5 real production models are registered and multi-billion VLAs trace on meta < 1 GiB."""
    assert list(REAL5_ORDER) == [
        "real_yolox_s_640",
        "real_meteor2_8cam",
        "real_bevformer_small",
        "real_pi05_3b",
        "real_groot_n17_3b",
    ]
    for name in REAL5_ORDER:
        assert name in REAL_MODELS

    assert load_meteor2_metadata()["n_cam"] == 8
    assert load_bevformer_metadata()["num_cams"] == 6
    assert load_pi05_metadata()["num_steps"] == 10
    assert load_groot_n17_metadata()["dit_layers"] == 32

    spec = get_target("blackhole_p150")
    pi05_rep = audit_real_model(REAL_MODELS["real_pi05_3b"], target_spec=spec, device="meta")
    assert pi05_rep.active_param_count > 2_800_000_000
    assert pi05_rep.total_checkpoint_params == 3_616_757_520
    assert pi05_rep.physics_sol.bottleneck_hifi2 == "dram_bw"
    assert pi05_rep.physics_sol.l1_pin_feasible_bfp8 is False
    assert pi05_rep.unsupported_aten_ops == {}
    assert pi05_rep.ir_op_coverage_pct == 100.0
    assert pi05_rep.exporter_op_coverage_pct == 100.0
    assert "RMSNorm" in pi05_rep.atgraph_op_counts
    assert "CrossAttn" in pi05_rep.atgraph_op_counts
    assert "ScaledDotProductAttn" in pi05_rep.atgraph_op_counts

    md = format_markdown_report([pi05_rep], spec)
    assert "`real_pi05_3b`" in md
    assert "dram_bw" in md

    # Verify fresh-process host RAM stays well below 1 GiB when tracing a 3.6B model on meta.
    repo_root = Path(__file__).resolve().parent.parent
    pi05_json = tmp_path / "pi05_audit.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "real_model_audit.py"),
            "--models",
            "real_pi05_3b",
            "--device",
            "meta",
            "--format",
            "json",
            "--json-out",
            str(pi05_json),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    pi05_payload = json.loads(pi05_json.read_text(encoding="utf-8"))
    assert pi05_payload["models"][0]["peak_host_rss_mb"] < 1024.0
