# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the programmable 32-lane Blackhole SFPU DAG compiler."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import numpy as np

from emitter.sfpu_codegen import (
    abs_,
    add_const,
    clamp,
    compile_model_sfpu_library,
    eval_sfpu_expr_np,
    expr_from_dict,
    expr_to_dict,
    gelu_tanh,
    hard_swish,
    leaky_relu,
    mul,
    neg,
    relu,
    scale,
    sigmoid,
    silu,
    var,
)
from ir.at_schedule import ATSchedule, FusedLayerPlan

ROOT = Path(__file__).resolve().parent.parent


def test_sfpu_expr_serialization_and_eval() -> None:
    """SfpuExpr AST serializes losslessly and evaluates accurately in NumPy FP32."""
    dag = clamp(leaky_relu(add_const(scale(var("x"), 0.5), 0.1), 0.1), -2.0, 2.0)
    rebuilt = expr_from_dict(expr_to_dict(dag))
    assert rebuilt == dag

    x = np.linspace(-6.0, 6.0, 65, dtype=np.float32)
    got = eval_sfpu_expr_np(rebuilt, {"x": x})
    ref = np.clip(np.where(0.5 * x + 0.1 >= 0, 0.5 * x + 0.1, 0.1 * (0.5 * x + 0.1)), -2.0, 2.0)
    assert np.allclose(got, ref, atol=1e-6)

    dual = mul(sigmoid(var("x")), add_const(scale(var("y"), 0.75), 0.25))
    y = np.linspace(-2.0, 2.0, 65, dtype=np.float32)
    got_d = eval_sfpu_expr_np(dual, {"x": x, "y": y})
    ref_d = (1.0 / (1.0 + np.exp(-x))) * (0.75 * y + 0.25)
    assert np.allclose(got_d, ref_d, atol=1e-6)


def test_sfpu_codegen_zero_interlock_hazards(tmp_path: Path) -> None:
    """Generated .sfpu library for unary + dual-DST custom DAGs must pass tools/sfpu.py with 0 hazards."""
    unary_dag = expr_to_dict(clamp(hard_swish(abs_(neg(leaky_relu(var("x"), 0.1)))), -3.0, 3.0))
    dual_dag = expr_to_dict(mul(sigmoid(var("g")), add_const(scale(var("u"), 0.5), 0.25)))
    gelu_dag = expr_to_dict(mul(gelu_tanh(var("g")), silu(relu(var("u")))))

    def _dummy_layer(idx: int, act: str, dag: dict, dual: bool) -> FusedLayerPlan:
        return FusedLayerPlan(
            step_idx=idx,
            name=f"l{idx}",
            source_op_ids=[],
            kernel_template="L1_PINNED_STRIP_GEMM",
            input_tensor="x",
            output_tensor="y",
            residual_tensor=None,
            m_logical=16,
            m_padded=16,
            k_logical=64,
            k_padded=64,
            n_logical=64,
            n_padded=64,
            weight_param="w",
            bias_param=None,
            weight_format="BFP8",
            fidelity=2,
            pre_norm="NONE",
            norm_eps=1e-5,
            activation=act,
            l1_pinned=True,
            input_l1_addr=0x30000,
            output_l1_addr=0x34000,
            residual_l1_addr=0,
            save_residual_l1_addr=0,
            bias_l1_addr=0,
            bias_l1_bytes=0,
            shards=[],
            predicted_cycles=1.0,
            sfpu_dag=dag,
            sfpu_dual_dst=dual,
        )

    sched = ATSchedule(
        model_name="sfpu_test",
        target_id="blackhole_p150",
        batch_size=1,
        active_tiles=1,
        input_tensor="x",
        output_tensor="y",
        input_logical_shape=[1, 16, 64],
        output_logical_shape=[1, 16, 64],
        l1_regions=[],
        layers=[
            _dummy_layer(0, "CUSTOM_UNARY_DAG", unary_dag, False),
            _dummy_layer(1, "CUSTOM_UNARY_DAG", unary_dag, False),  # verifies deduplication
            _dummy_layer(2, "CUSTOM_DUAL_DAG", dual_dag, True),
            _dummy_layer(3, "CUSTOM_DUAL_DAG", gelu_dag, True),
        ],
        noc_transfers=[],
        trisc_dispatches=[],
        overlay_loads=[],
        barriers=[],
    )

    sfpu_src, host_h, dispatch_h, code_map = compile_model_sfpu_library(sched)
    assert code_map[0] == code_map[1]
    assert code_map[2] != code_map[3]
    assert "AT_DISPATCH_CUSTOM_SFPU_UNARY" in dispatch_h
    assert "at_sfpu_custom_host_dual" in host_h

    sfpu_path = tmp_path / "test_gen.sfpu"
    inc_path = tmp_path / "test_gen.inc"
    sfpu_path.write_text(sfpu_src, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "sfpu.py"), str(sfpu_path), "-o", str(inc_path)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert inc_path.is_file() and inc_path.stat().st_size > 0
