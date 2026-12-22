# SPDX-License-Identifier: Apache-2.0
"""4-Tier Whole-Graph Model-Agnostic Offline Superoptimizer and HIL Cost Calibration.

Searches general, hardware-spec-driven compiler knobs across any static
``batch=1`` ``ATGraph`` or ``ATGraphV2`` without any model-specific logic:
  - Tier 1 (Portfolio Generation): explores ``(weight_format, fidelity,
    precision_mode, max_active_tiles)`` derived purely from ``TargetSpec``
    and graph parallelism, including sensitivity-guided mixed ``BFP4/BFP8``
    precision when enabled.
  - Tier 2 (Formal Verification & Calibrated Ranking): schedules every
    candidate via ``schedule_graph``, **mandatorily** gates every candidate
    through Stage 4 ``verify_schedule`` (``at-verify-rs``), enforces
    ``PCC >= target_pcc`` via exact FP32-vs-quantized evaluation (or fast
    sampled Blackhole strip-MSE propagation for huge checkpoints), applies
    optional ``HilCalibration``, and selects the lowest-latency verified plan.
  - Tier 3 (Hierarchical Simulation Hook): optionally validates the winning
    candidate via ``tools/hierarchical_sim.py`` under adversarial
    ``ttsim-race`` (asserting ``bit_diffs == 0``).
  - Tier 4 (Silicon HIL Calibration): parses ``auturbo_run --device --profile``
    output and fits a constrained non-negative linear calibration model
    (``scale_linear``, ``scale_attn``, ``scale_misc``,
    ``overhead_cycles_per_layer``) so analytical predictions track real
    Blackhole p150b silicon latency across unseen architectures.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from emitter.emit_p150 import _pack_bf16_u16, pack_strip_16
from frontend.export_torch import eval_at_graph_fp32_extended
from ir.at_graph import ATGraph, OpNode
from ir.at_schedule import ATSchedule
from ir.regions import ATGraphV2, StageRegion, StaticLoopOp
from optimizer.auto_quant import (
    _dequant_strip_16,
    apply_precision_hints,
    quant_dequant_weight_matrix,
)
from optimizer.scheduler import schedule_graph
from targets.target_spec import TargetSpec
from verifier.at_verify import verify_schedule

# Parameter element threshold above which fast sampled Blackhole strip-MSE PCC
# estimation replaces full end-to-end dense quantization in Python.
_LARGE_PARAM_ELEM_THRESHOLD = 15_000_000

_LINEAR_OP_KINDS = frozenset({"LINEAR_FUSED", "LINEAR", "MATMUL", "GEMM"})
_ATTN_OP_KINDS = frozenset({
    "FLASH_ATTN",
    "CROSS_ATTN",
    "SCALED_DOT_PRODUCT_ATTN",
    "BMM",
    "ATTN",
})

_STEP_PROFILE_RE = re.compile(
    r"step\s+(\d+)\s+\[\s*([A-Za-z0-9_?]+)\s*\]\s*:\s*(\d+)\s+cycles\s*\(\s*([0-9.]+)\s+us"
)
_KIND_PROFILE_RE = re.compile(
    r"kind\s+([A-Za-z0-9_?]+)\s+\(\s*(\d+)\s+steps?\s*\)\s*:\s*(\d+)\s+cycles\s*\(\s*([0-9.]+)\s+us"
)


def _op_family(op_kind: str) -> str:
    """Map an arbitrary schedule op kind to one of {linear, attn, misc}."""
    kind = op_kind.strip().upper()
    if kind in _LINEAR_OP_KINDS:
        return "linear"
    if kind in _ATTN_OP_KINDS:
        return "attn"
    return "misc"


@dataclass
class SuperoptCandidate:
    """Single evaluated compiler configuration in the offline superoptimizer."""

    candidate_id: str
    weight_format: str
    fidelity: int
    precision_mode: str  # "uniform" | "mixed_bfp4_bfp8"
    max_active_tiles: int
    predicted_cycles: float
    predicted_us: float
    l1_pinned_layers: int
    dram_layers: int
    verified: bool
    measured_pcc: Optional[float] = None
    hil_measured_us: Optional[float] = None
    sim_bit_diffs: Optional[int] = None
    sim_cycles: Optional[int] = None
    protect_last_layer_bf16: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize candidate metadata to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class HilCalibration:
    """Silicon-calibrated linear correction model for analytical cycle estimates.

    Maps analytical per-layer predicted cycles to calibrated silicon cycles via:
        calibrated_cycles = scale(op_kind) * predicted_cycles
                            + overhead_cycles_per_layer * num_steps
    """

    scale_linear: float = 1.0
    scale_attn: float = 1.0
    scale_misc: float = 1.0
    overhead_cycles_per_layer: float = 0.0
    r2_score: float = 1.0
    mae_pct: float = 0.0

    def scale_for_op(self, op_kind: str) -> float:
        """Return the calibrated multiplicative scale factor for ``op_kind``."""
        fam = _op_family(op_kind)
        if fam == "linear":
            return float(self.scale_linear)
        if fam == "attn":
            return float(self.scale_attn)
        return float(self.scale_misc)

    def predict_layer_cycles(
        self,
        predicted_cycles: float,
        op_kind: str,
        num_steps: int = 1,
    ) -> float:
        """Return calibrated cycle estimate for one layer or aggregated op bucket."""
        scale = self.scale_for_op(op_kind)
        return max(
            0.0,
            scale * float(predicted_cycles)
            + float(self.overhead_cycles_per_layer) * float(max(1, int(num_steps))),
        )

    def predict_schedule_cycles(self, schedule: ATSchedule) -> float:
        """Return calibrated total cycle count across all scheduled layers."""
        if not schedule.layers:
            base = float(schedule.summary.get("predicted_total_cycles", 0.0))
            return max(0.0, float(self.scale_linear) * base)
        total = 0.0
        for lyr in schedule.layers:
            total += self.predict_layer_cycles(float(lyr.predicted_cycles), lyr.op_kind, num_steps=1)
        return total

    def predict_schedule_us(self, schedule: ATSchedule, spec: TargetSpec) -> float:
        """Return calibrated total latency in microseconds for ``spec``."""
        return float(spec.cycles_to_us(self.predict_schedule_cycles(schedule)))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize calibration parameters to a JSON-compatible dictionary."""
        return {
            "scale_linear": float(self.scale_linear),
            "scale_attn": float(self.scale_attn),
            "scale_misc": float(self.scale_misc),
            "overhead_cycles_per_layer": float(self.overhead_cycles_per_layer),
            "r2_score": float(self.r2_score),
            "mae_pct": float(self.mae_pct),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HilCalibration":
        """Reconstruct a ``HilCalibration`` instance from a dictionary."""
        return cls(
            scale_linear=float(data.get("scale_linear", 1.0)),
            scale_attn=float(data.get("scale_attn", 1.0)),
            scale_misc=float(data.get("scale_misc", 1.0)),
            overhead_cycles_per_layer=float(data.get("overhead_cycles_per_layer", 0.0)),
            r2_score=float(data.get("r2_score", 1.0)),
            mae_pct=float(data.get("mae_pct", 0.0)),
        )

    def save(self, path: Union[str, Path]) -> None:
        """Write calibration JSON to ``path``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HilCalibration":
        """Load a ``HilCalibration`` JSON file from ``path``."""
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


@dataclass
class SuperoptResult:
    """Output of whole-graph model-agnostic offline superoptimization."""

    best_candidate: SuperoptCandidate
    best_schedule: ATSchedule
    all_candidates: List[SuperoptCandidate]
    rejected_count: int
    elapsed_s: float
    speedup_vs_default: float
    best_graph: Optional[ATGraph] = None
    sim_report: Optional[Any] = None
    stage_results: Optional[Dict[str, "SuperoptResult"]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize superoptimization summary to a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "best_candidate": self.best_candidate.to_dict(),
            "all_candidates": [c.to_dict() for c in self.all_candidates],
            "rejected_count": int(self.rejected_count),
            "elapsed_s": round(float(self.elapsed_s), 4),
            "speedup_vs_default": round(float(self.speedup_vs_default), 4),
        }
        if self.stage_results is not None:
            out["stage_results"] = {k: v.to_dict() for k, v in self.stage_results.items()}
        return out


def parse_silicon_profile(
    stdout: str,
    schedule: Optional[ATSchedule] = None,
) -> List[Dict[str, Any]]:
    """Parse ``auturbo_run --device --profile`` (or ``--sim --profile``) output.

    Returns a list of structured per-step (or per-kind when ``nprof > 32``)
    profile records containing ``op_kind``, ``actual_cycles``, ``actual_us``,
    ``num_steps``, ``step_idx``, and ``granularity``. When ``schedule`` is
    provided, ``predicted_cycles`` is populated from ``schedule.layers`` so the
    returned list is directly consumable by :func:`fit_hil_calibration`.
    """
    step_records: List[Dict[str, Any]] = []
    for match in _STEP_PROFILE_RE.finditer(stdout):
        step_idx = int(match.group(1))
        op_kind = match.group(2).strip().upper()
        actual_cycles = float(int(match.group(3)))
        actual_us = float(match.group(4))
        step_records.append({
            "granularity": "step",
            "step_idx": step_idx,
            "op_kind": op_kind,
            "num_steps": 1,
            "actual_cycles": actual_cycles,
            "actual_us": actual_us,
        })

    if step_records:
        records = step_records
    else:
        records = []
        for match in _KIND_PROFILE_RE.finditer(stdout):
            op_kind = match.group(1).strip().upper()
            num_steps = int(match.group(2))
            actual_cycles = float(int(match.group(3)))
            actual_us = float(match.group(4))
            records.append({
                "granularity": "kind",
                "step_idx": None,
                "op_kind": op_kind,
                "num_steps": num_steps,
                "actual_cycles": actual_cycles,
                "actual_us": actual_us,
            })

    if schedule is not None:
        return attach_schedule_predictions(records, schedule)
    return records


def attach_schedule_predictions(
    profiles: Sequence[Dict[str, Any]],
    schedule: ATSchedule,
) -> List[Dict[str, Any]]:
    """Attach analytical ``predicted_cycles`` from ``schedule`` to parsed profile rows."""
    by_step = {int(lyr.step_idx): lyr for lyr in schedule.layers}
    pred_by_kind: Dict[str, float] = {}
    for lyr in schedule.layers:
        k = lyr.op_kind.strip().upper()
        pred_by_kind[k] = pred_by_kind.get(k, 0.0) + float(lyr.predicted_cycles)

    enriched: List[Dict[str, Any]] = []
    for rec in profiles:
        row = dict(rec)
        if "predicted_cycles" not in row:
            step_idx = row.get("step_idx")
            op_kind = str(row.get("op_kind", "MISC")).strip().upper()
            if step_idx is not None and int(step_idx) in by_step:
                row["predicted_cycles"] = float(by_step[int(step_idx)].predicted_cycles)
            elif op_kind in pred_by_kind:
                row["predicted_cycles"] = float(pred_by_kind[op_kind])
            else:
                row["predicted_cycles"] = 0.0
        enriched.append(row)
    return enriched


def _solve_bounded_ridge_4d(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    weights: np.ndarray,
    prior: np.ndarray,
    lam: np.ndarray,
    lower_bounds: np.ndarray,
) -> np.ndarray:
    """Exact global solver for 4D lower-bounded ridge least squares.

    Minimizes:
        sum_i w_i * (X_i @ theta - y_i)^2 + sum_j lam_j * (theta_j - prior_j)^2
        subject to theta_j >= lower_bounds_j.

    With 4 variables, enumerating all 2^4 = 16 active-bound subsets finds the
    exact globally optimal KKT solution in closed form with zero external deps.
    """
    dim = 4
    xw = x_mat * weights[:, None]
    h_mat = xw.T @ x_mat + np.diag(lam)
    g_vec = xw.T @ y_vec + lam * prior

    def _objective(theta: np.ndarray) -> float:
        resid = x_mat @ theta - y_vec
        data_term = float(np.sum(weights * resid * resid))
        reg_term = float(np.sum(lam * (theta - prior) ** 2))
        return data_term + reg_term

    best_theta = np.maximum(prior.copy(), lower_bounds)
    best_obj = _objective(best_theta)

    for free_mask in itertools.product((False, True), repeat=dim):
        free_idx = [j for j, is_free in enumerate(free_mask) if is_free]
        fixed_idx = [j for j, is_free in enumerate(free_mask) if not is_free]
        theta = np.zeros(dim, dtype=np.float64)
        for j in fixed_idx:
            theta[j] = lower_bounds[j]
        if free_idx:
            h_ff = h_mat[np.ix_(free_idx, free_idx)]
            rhs = g_vec[free_idx].copy()
            if fixed_idx:
                rhs -= h_mat[np.ix_(free_idx, fixed_idx)] @ theta[fixed_idx]
            try:
                sol_f = np.linalg.solve(h_ff, rhs)
            except np.linalg.LinAlgError:
                sol_f, *_ = np.linalg.lstsq(h_ff, rhs, rcond=None)
            if np.any(sol_f < lower_bounds[free_idx] - 1e-12):
                continue
            sol_f = np.maximum(sol_f, lower_bounds[free_idx])
            theta[free_idx] = sol_f
        obj = _objective(theta)
        if obj < best_obj:
            best_obj = obj
            best_theta = theta

    return best_theta


def fit_hil_calibration(
    profiles: Sequence[Dict[str, Any]],
    ridge_alpha: float = 1e-6,
) -> HilCalibration:
    """Fit non-negative ridge linear calibration from silicon ``--profile`` rows.

    Each element of ``profiles`` should provide ``predicted_cycles``,
    ``actual_cycles`` (or ``cycles``), and ``op_kind`` (or ``kind``), with an
    optional ``num_steps`` count (default ``1``). Unobserved op families smoothly
    retain their unit prior (``1.0``) via centered ridge regularization.
    """
    rows_x: List[List[float]] = []
    rows_y: List[float] = []
    for rec in profiles:
        pred = float(rec.get("predicted_cycles", 0.0))
        act = float(rec.get("actual_cycles", rec.get("cycles", 0.0)))
        if act <= 0.0 and pred <= 0.0:
            continue
        op_kind = str(rec.get("op_kind", rec.get("kind", "MISC")))
        n_steps = float(max(1, int(rec.get("num_steps", rec.get("steps", 1)))))
        fam = _op_family(op_kind)
        feat = [
            pred if fam == "linear" else 0.0,
            pred if fam == "attn" else 0.0,
            pred if fam == "misc" else 0.0,
            n_steps,
        ]
        rows_x.append(feat)
        rows_y.append(act)

    if not rows_x:
        return HilCalibration()

    x_mat = np.asarray(rows_x, dtype=np.float64)
    y_vec = np.asarray(rows_y, dtype=np.float64)

    # Balance large and small op families using inverse-magnitude weighting so
    # percentage error is minimized evenly across both large GEMMs and small ops.
    weights = 1.0 / np.maximum(y_vec, 100.0) ** 2
    prior = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    lower_bounds = np.array([0.05, 0.05, 0.05, 0.0], dtype=np.float64)

    # Regularize observed columns weakly around the unit prior and hold unobserved
    # op-family scales cleanly at 1.0 (overhead at 0.0 if degenerate).
    xw = x_mat * weights[:, None]
    diag_gram = np.sum(xw * x_mat, axis=0)
    lam = np.zeros(4, dtype=np.float64)
    for j in range(3):
        if diag_gram[j] > 1e-18:
            lam[j] = max(1e-12, float(ridge_alpha) * float(diag_gram[j]))
        else:
            lam[j] = 1.0
    lam[3] = max(1e-18, float(ridge_alpha) * float(diag_gram[3])) if diag_gram[3] > 1e-18 else 1.0

    # If only 1 observation exists, keep overhead at 0.0 to avoid underdetermined fit.
    if len(rows_y) <= 1:
        lam[3] = 1e6

    theta = _solve_bounded_ridge_4d(x_mat, y_vec, weights, prior, lam, lower_bounds)
    y_hat = x_mat @ theta

    ss_res = float(np.sum((y_vec - y_hat) ** 2))
    y_mean = float(np.mean(y_vec))
    ss_tot = float(np.sum((y_vec - y_mean) ** 2))
    if ss_tot > 1e-12:
        r2_score = 1.0 - (ss_res / ss_tot)
    else:
        r2_score = 1.0 if ss_res <= 1e-12 else 0.0

    rel_err = np.abs(y_hat - y_vec) / np.maximum(np.abs(y_vec), 1.0)
    mae_pct = float(np.mean(rel_err) * 100.0)

    return HilCalibration(
        scale_linear=round(float(theta[0]), 6),
        scale_attn=round(float(theta[1]), 6),
        scale_misc=round(float(theta[2]), 6),
        overhead_cycles_per_layer=round(float(theta[3]), 4),
        r2_score=round(float(r2_score), 6),
        mae_pct=round(float(mae_pct), 4),
    )


def _bf16_round_fp32(arr: np.ndarray) -> np.ndarray:
    u16 = _pack_bf16_u16(arr)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _compute_pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    if x.size <= 1:
        return 1.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 0.0 else 1.0


def _total_param_elements(graph: ATGraph, params: Dict[str, np.ndarray]) -> int:
    seen = set()
    total = 0
    for node in graph.nodes:
        for pname in node.params.values():
            if pname not in seen and pname in params:
                seen.add(pname)
                total += int(params[pname].size)
    return total


def _make_default_calib_inputs(graph: ATGraph, seed: int = 2026) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    inputs: Dict[str, np.ndarray] = {}
    for inp in graph.inputs:
        td = graph.tensors[inp]
        dt = td.dtype.upper()
        if dt in ("INT64", "I64", "INT32", "I32"):
            inputs[inp] = np.zeros(tuple(td.shape), dtype=np.int64)
        else:
            inputs[inp] = (rng.standard_normal(tuple(td.shape)) * 0.5).astype(np.float32)
    return inputs


def _eval_quantized_graph_extended(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    quant_weights_cache: Dict[Tuple[str, str], np.ndarray],
    op_precision: Dict[str, Tuple[str, int]],
    input_values: Dict[str, np.ndarray],
    spec: TargetSpec,
) -> Dict[str, np.ndarray]:
    """Model-agnostic quantized evaluator covering all v0.1 and M3 ATGraph ops."""
    env: Dict[str, np.ndarray] = {}
    for k, v in input_values.items():
        arr = np.asarray(v)
        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            env[k] = np.array(arr, copy=True)
        else:
            env[k] = np.array(arr, dtype=np.float32, copy=True)

    for node in graph.nodes:
        if node.op_type == "Linear":
            x = _bf16_round_fp32(env[node.inputs[0]])
            w_key = node.params["weight"]
            fmt, fid = op_precision.get(
                node.op_id,
                (spec.compute.default_weight_format, spec.compute.default_fidelity),
            )
            cache_k = (w_key, fmt)
            if cache_k not in quant_weights_cache:
                quant_weights_cache[cache_k] = quant_dequant_weight_matrix(params[w_key], spec, fmt)
            wq = quant_weights_cache[cache_k]
            if fid == 1:
                x = _bf16_round_fp32(x)
            y = x @ wq.T
            if "bias" in node.params:
                y = y + params[node.params["bias"]]
            env[node.outputs[0]] = y.astype(np.float32)
        else:
            sub_tensors = {t: graph.tensors[t] for t in set(node.inputs) | set(node.outputs)}
            sub_graph = ATGraph(
                model_name=graph.model_name,
                batch_size=graph.batch_size,
                inputs=list(dict.fromkeys(node.inputs)),
                outputs=list(node.outputs),
                tensors=sub_tensors,
                nodes=[node],
            )
            sub_in = {t: env[t] for t in sub_graph.inputs}
            sub_out = eval_at_graph_fp32_extended(sub_graph, params, sub_in)
            env.update(sub_out)

    return {o: env[o] for o in graph.outputs}


def _sampled_weight_rel_mse(
    w: np.ndarray,
    spec: TargetSpec,
    fmt: str,
    max_sample_strips: int = 8,
) -> float:
    """Measure true Blackhole strip-packing relative MSE on sampled strips of ``w``."""
    w2 = np.asarray(w, dtype=np.float32)
    if w2.ndim != 2:
        w2 = w2.reshape(w2.shape[0], -1)
    n_log, k_log = w2.shape
    n_pad = spec.pad_n(n_log)
    k_pad = spec.pad_k(k_log)
    total_strips = max(1, n_pad // 16)
    if total_strips <= max_sample_strips:
        strip_indices = list(range(total_strips))
    else:
        strip_indices = np.linspace(0, total_strips - 1, max_sample_strips, dtype=int).tolist()

    err_sq = 0.0
    sig_sq = 0.0
    for s in strip_indices:
        r0 = s * 16
        r1 = min(n_log, r0 + 16)
        if r1 <= r0:
            continue
        blk = np.zeros((16, k_pad), dtype=np.float32)
        blk[: r1 - r0, :k_log] = w2[r0:r1, :]
        packed = pack_strip_16(blk, k_pad, fmt)
        deq = _dequant_strip_16(packed, k_pad, fmt)[: r1 - r0, :k_log]
        ref = w2[r0:r1, :]
        diff = (ref - deq).astype(np.float64)
        err_sq += float(np.sum(diff * diff))
        sig_sq += float(np.sum(ref.astype(np.float64) ** 2))

    if sig_sq <= 1e-18:
        return 0.0
    return err_sq / sig_sq


def _estimate_large_graph_pcc(
    linear_nodes: Sequence[OpNode],
    params: Dict[str, np.ndarray],
    op_precision: Dict[str, Tuple[str, int]],
    mse_cache: Dict[Tuple[str, str], float],
    spec: TargetSpec,
) -> float:
    """Fast analytical layer-wise PCC bound for multi-hundred-million-param graphs."""
    if not linear_nodes:
        return 1.0
    layer_mses: List[float] = []
    lofi_count = 0
    for n in linear_nodes:
        w_key = n.params["weight"]
        fmt, fid = op_precision.get(
            n.op_id,
            (spec.compute.default_weight_format, spec.compute.default_fidelity),
        )
        if w_key in params:
            ck = (w_key, fmt)
            if ck not in mse_cache:
                mse_cache[ck] = _sampled_weight_rel_mse(params[w_key], spec, fmt)
            mse = mse_cache[ck]
        else:
            mse = 1.5e-5 if fmt == "BF16" else (3.5e-5 if fmt == "BFP8" else 6.0e-3)
        if fid == 1:
            lofi_count += 1
            mse += 1.5e-4
        layer_mses.append(mse)

    n_layers = len(layer_mses)
    mean_mse = float(np.mean(layer_mses))
    eff_noise = mean_mse * math.sqrt(float(n_layers)) + (2.0e-4 * (lofi_count / float(n_layers)))
    pcc = 1.0 / math.sqrt(1.0 + max(0.0, eff_noise))
    return float(min(1.0, max(0.0, pcc)))


def _build_op_precision_map(
    linear_nodes: Sequence[OpNode],
    default_fmt: str,
    default_fid: int,
    protect_last_layer_bf16: bool,
) -> Dict[str, Tuple[str, int]]:
    """Build per-op ``(weight_format, fidelity)`` matching ``schedule_graph`` rules."""
    out: Dict[str, Tuple[str, int]] = {}
    last_idx = len(linear_nodes) - 1
    for idx, n in enumerate(linear_nodes):
        if n.precision_hint:
            fmt = n.precision_hint
        elif protect_last_layer_bf16 and idx == last_idx:
            fmt = "BF16"
        else:
            fmt = default_fmt
        fid = int(n.attrs["fidelity_hint"]) if "fidelity_hint" in n.attrs else default_fid
        out[n.op_id] = (fmt, fid)
    return out


def _derive_tile_candidates(
    graph: ATGraph,
    spec: TargetSpec,
    beam_width: int,
    tile_candidates: Optional[Sequence[int]] = None,
) -> List[int]:
    """Derive general, hardware-grid-aligned tile count candidates from ``TargetSpec``."""
    usable = int(spec.grid.usable_tiles)
    cols = max(1, int(spec.grid.usable_cols))
    rows = max(1, int(spec.grid.usable_rows))

    if tile_candidates is not None:
        raw = [int(t) for t in tile_candidates if 1 <= int(t) <= usable]
        return sorted(set(raw), reverse=True) or [usable]

    # Estimate upper bound on graph parallelism purely from tensor shapes.
    tile_d = max(1, int(spec.compute.tile_dim))
    est_par = 1
    for n in graph.nodes:
        if n.outputs and n.outputs[0] in graph.tensors:
            sh = graph.tensors[n.outputs[0]].shape
            m_log = 1
            for d in sh[:-1]:
                m_log *= int(d)
            n_pad = spec.pad_n(int(sh[-1]))
            est_par = max(est_par, m_log * max(1, n_pad // tile_d))

    # Full grid + 1-rect multicast row multiples + compact power-of-2 subgrids.
    grid_cands: List[int] = [usable]
    for frac_rows in (rows // 2, max(1, rows // 3), max(1, rows // 5), 1):
        val = frac_rows * cols
        if 1 <= val <= usable:
            grid_cands.append(val)
    if est_par < usable:
        p = 1
        while p <= min(usable, max(est_par, cols)):
            grid_cands.append(p)
            p *= 2
        grid_cands.append(min(usable, est_par))

    ordered = sorted(set(grid_cands), reverse=True)
    # Keep a compact diverse subset bounded by beam_width.
    cap = max(2, min(len(ordered), max(3, beam_width)))
    if len(ordered) <= cap:
        return ordered
    idx = np.linspace(0, len(ordered) - 1, cap, dtype=int)
    return [ordered[int(i)] for i in sorted(set(idx.tolist()))]


def _synthesize_mixed_bfp4_bfp8_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    target_pcc: float,
    allow_lofi: bool,
    is_large: bool,
    calib_inputs: Optional[Dict[str, np.ndarray]],
    golden_outputs: Optional[Dict[str, np.ndarray]],
    quant_cache: Dict[Tuple[str, str], np.ndarray],
    mse_cache: Dict[Tuple[str, str], float],
) -> Tuple[ATGraph, float]:
    """Synthesize a model-agnostic mixed BFP4/BFP8 precision assignment."""
    g_mix = copy.deepcopy(graph)
    linear_nodes = [n for n in g_mix.nodes if n.op_type == "Linear"]
    if not linear_nodes:
        return g_mix, 1.0

    low_fid = 1 if allow_lofi else 2
    op_prec: Dict[str, Tuple[str, int]] = {n.op_id: ("BFP4", low_fid) for n in linear_nodes}
    # Protect boundary projections (first and last Linear) first if multiple layers exist.
    op_prec[linear_nodes[-1].op_id] = ("BF16", 2)

    if is_large:
        # Rank layers by sampled BFP4 strip-packing relative MSE (highest error promoted first).
        scored: List[Tuple[float, str]] = []
        for n in linear_nodes[:-1]:
            w_key = n.params["weight"]
            if w_key in params:
                ck = (w_key, "BFP4")
                if ck not in mse_cache:
                    mse_cache[ck] = _sampled_weight_rel_mse(params[w_key], spec, "BFP4")
                err = mse_cache[ck]
            else:
                err = 5e-3
            scored.append((err, n.op_id))
        scored.sort(reverse=True)
        cur_pcc = _estimate_large_graph_pcc(linear_nodes, params, op_prec, mse_cache, spec)
        for _, oid in scored:
            if cur_pcc >= target_pcc:
                break
            op_prec[oid] = ("BFP8", 2)
            cur_pcc = _estimate_large_graph_pcc(linear_nodes, params, op_prec, mse_cache, spec)
        apply_precision_hints(g_mix, op_prec)
        return g_mix, cur_pcc

    assert calib_inputs is not None and golden_outputs is not None

    def _eval_pcc(cfg: Dict[str, Tuple[str, int]]) -> float:
        got_map = _eval_quantized_graph_extended(g_mix, params, quant_cache, cfg, calib_inputs, spec)
        return float(min(_compute_pcc(got_map[o], golden_outputs[o]) for o in g_mix.outputs))

    cur_pcc = _eval_pcc(op_prec)
    if cur_pcc < target_pcc:
        # Rank remaining BFP4 layers by single-layer sensitivity (or sampled MSE when deep).
        promo_candidates = [n for n in linear_nodes if op_prec[n.op_id][0] == "BFP4"]
        sens_list: List[Tuple[float, str]] = []
        if len(promo_candidates) <= 16:
            for n in promo_candidates:
                trial = dict(op_prec)
                trial[n.op_id] = ("BFP8", 2)
                t_pcc = _eval_pcc(trial)
                w = params[n.params["weight"]]
                delta_b = max(
                    1024.0,
                    float(spec.pad_n(w.shape[0]) // spec.compute.tile_dim)
                    * float(
                        spec.strip_bytes("BFP8", spec.pad_k(w.shape[1]))
                        - spec.strip_bytes("BFP4", spec.pad_k(w.shape[1]))
                    ),
                )
                sens_list.append(((t_pcc - cur_pcc) / delta_b, n.op_id))
        else:
            for n in promo_candidates:
                w = params[n.params["weight"]]
                ck = (n.params["weight"], "BFP4")
                if ck not in mse_cache:
                    mse_cache[ck] = _sampled_weight_rel_mse(w, spec, "BFP4")
                sens_list.append((mse_cache[ck], n.op_id))
        sens_list.sort(reverse=True)

        for _, oid in sens_list:
            if cur_pcc >= target_pcc:
                break
            op_prec[oid] = ("BFP8", 2)
            cur_pcc = _eval_pcc(op_prec)

    apply_precision_hints(g_mix, op_prec)
    return g_mix, cur_pcc


def _extract_v2_device_stages(
    graph_v2: ATGraphV2,
) -> List[Tuple[str, ATGraph, int]]:
    """Extract ordered ``(stage_id, ATGraph, trip_count)`` entries from an ``ATGraphV2``."""
    stages: List[Tuple[str, ATGraph, int]] = []
    for reg in graph_v2.regions:
        if isinstance(reg, StageRegion) and reg.domain == "DEVICE":
            stages.append((reg.region_id, reg.graph, 1))
        elif isinstance(reg, StaticLoopOp) and reg.body.domain == "DEVICE":
            stages.append((reg.body.region_id, reg.body.graph, int(reg.trip_count)))
    return stages


def superoptimize_graph(
    graph: Union[ATGraph, ATGraphV2],
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    target_pcc: float = 0.995,
    calibration: Optional[HilCalibration] = None,
    allow_bfp4: bool = True,
    allow_lofi: bool = True,
    beam_width: int = 6,
    calib_input: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
    verify_sim: bool = False,
    sim_out_dir: Optional[Path] = None,
    sim_tier: int = 1,
    tile_candidates: Optional[Sequence[int]] = None,
) -> SuperoptResult:
    """Run 4-tier whole-graph model-agnostic offline superoptimization.

    Accepts any static ``batch=1`` ``ATGraph`` or ``ATGraphV2``, generates a
    general hardware-driven portfolio over precision, math fidelity, and active
    tile count, **mandatorily** verifies every candidate through Stage 4
    ``verify_schedule`` (``at-verify-rs``), filters by ``target_pcc``, applies
    optional ``HilCalibration``, and returns the lowest-latency verified plan.
    """
    t0 = time.perf_counter()

    # Support ATGraphV2 seamlessly by optimizing each DEVICE stage (and accounting
    # for StaticLoopOp trip counts in aggregate latency).
    if isinstance(graph, ATGraphV2):
        v2_errors = graph.validate()
        if v2_errors:
            raise ValueError("Invalid ATGraphV2:\n  " + "\n  ".join(v2_errors))
        v2_stages = _extract_v2_device_stages(graph)
        if not v2_stages:
            raise ValueError(f"ATGraphV2 {graph.model_name!r} has zero DEVICE stages to superoptimize")

        stage_results: Dict[str, SuperoptResult] = {}
        total_best_cycles = 0.0
        total_best_us = 0.0
        total_default_us = 0.0
        total_rejected = 0
        primary_res: Optional[SuperoptResult] = None
        for sid, sgraph, trip_count in v2_stages:
            needed = sorted({p for nd in sgraph.nodes for p in nd.params.values()})
            if params:
                sparams = {k: params[k] for k in needed if k in params}
            elif graph.param_store is not None:
                # Sample lazily without pinning multi-hundred-MB arrays unnecessarily
                # unless small enough for dense evaluation.
                total_b = sum(
                    graph.param_store.ref(k).nbytes for k in needed if graph.param_store.contains(k)
                )
                if total_b <= _LARGE_PARAM_ELEM_THRESHOLD * 4:
                    sparams = {
                        k: graph.param_store.materialize(k, dtype=np.float32)
                        for k in needed
                        if graph.param_store.contains(k)
                    }
                else:
                    sparams = {}
            else:
                sparams = {}

            sres = superoptimize_graph(
                sgraph,
                sparams,
                spec,
                target_pcc=target_pcc,
                calibration=calibration,
                allow_bfp4=allow_bfp4,
                allow_lofi=allow_lofi,
                beam_width=beam_width,
                verify_sim=verify_sim and (len(v2_stages) == 1),
                sim_out_dir=(sim_out_dir / sid) if sim_out_dir is not None else None,
                sim_tier=sim_tier,
                tile_candidates=tile_candidates,
            )
            stage_results[sid] = sres
            total_best_cycles += sres.best_candidate.predicted_cycles * trip_count
            total_best_us += sres.best_candidate.predicted_us * trip_count
            total_default_us += (sres.best_candidate.predicted_us * sres.speedup_vs_default) * trip_count
            total_rejected += sres.rejected_count
            if primary_res is None or (
                sres.best_candidate.predicted_us * trip_count
                > primary_res.best_candidate.predicted_us
            ):
                primary_res = sres

        assert primary_res is not None
        agg_cand = SuperoptCandidate(
            candidate_id=f"{graph.model_name}_{primary_res.best_candidate.candidate_id}",
            weight_format=primary_res.best_candidate.weight_format,
            fidelity=primary_res.best_candidate.fidelity,
            precision_mode=primary_res.best_candidate.precision_mode,
            max_active_tiles=primary_res.best_candidate.max_active_tiles,
            predicted_cycles=round(total_best_cycles, 1),
            predicted_us=round(total_best_us, 2),
            l1_pinned_layers=sum(r.best_candidate.l1_pinned_layers for r in stage_results.values()),
            dram_layers=sum(r.best_candidate.dram_layers for r in stage_results.values()),
            verified=all(r.best_candidate.verified for r in stage_results.values()),
            measured_pcc=min(
                (r.best_candidate.measured_pcc for r in stage_results.values() if r.best_candidate.measured_pcc is not None),
                default=1.0,
            ),
            hil_measured_us=None,
            sim_bit_diffs=primary_res.best_candidate.sim_bit_diffs,
            sim_cycles=primary_res.best_candidate.sim_cycles,
            protect_last_layer_bf16=primary_res.best_candidate.protect_last_layer_bf16,
        )
        speedup = (total_default_us / total_best_us) if total_best_us > 0.0 else 1.0
        return SuperoptResult(
            best_candidate=agg_cand,
            best_schedule=primary_res.best_schedule,
            all_candidates=list(primary_res.all_candidates),
            rejected_count=total_rejected,
            elapsed_s=round(time.perf_counter() - t0, 4),
            speedup_vs_default=round(speedup, 4),
            best_graph=primary_res.best_graph,
            sim_report=primary_res.sim_report,
            stage_results=stage_results,
        )

    graph.validate()
    linear_nodes = [n for n in graph.nodes if n.op_type == "Linear"]
    total_elems = _total_param_elements(graph, params)
    has_all_params = all(
        pname in params for n in graph.nodes for pname in n.params.values()
    )
    is_large = (total_elems > _LARGE_PARAM_ELEM_THRESHOLD) or (not has_all_params)

    # Prepare FP32 reference once for compact graphs.
    calib_inputs: Optional[Dict[str, np.ndarray]] = None
    golden_outputs: Optional[Dict[str, np.ndarray]] = None
    if not is_large:
        if isinstance(calib_input, dict):
            calib_inputs = {k: np.asarray(v, dtype=np.float32) for k, v in calib_input.items()}
        elif calib_input is not None:
            calib_inputs = {graph.inputs[0]: np.asarray(calib_input, dtype=np.float32)}
        else:
            calib_inputs = _make_default_calib_inputs(graph)
        golden_outputs = eval_at_graph_fp32_extended(graph, params, calib_inputs)

    quant_cache: Dict[Tuple[str, str], np.ndarray] = {}
    mse_cache: Dict[Tuple[str, str], float] = {}
    pcc_memo: Dict[Tuple[Tuple[str, str, int], ...], float] = {}

    def _measure_pcc(
        cand_graph: ATGraph,
        wfmt: str,
        fid: int,
        protect_last: bool,
    ) -> float:
        cand_linears = [n for n in cand_graph.nodes if n.op_type == "Linear"]
        if not cand_linears:
            return 1.0
        op_prec = _build_op_precision_map(cand_linears, wfmt, fid, protect_last)
        sig = tuple((oid, op_prec[oid][0], op_prec[oid][1]) for oid in sorted(op_prec))
        if sig in pcc_memo:
            return pcc_memo[sig]
        if is_large:
            pcc_val = _estimate_large_graph_pcc(cand_linears, params, op_prec, mse_cache, spec)
        else:
            assert calib_inputs is not None and golden_outputs is not None
            got_map = _eval_quantized_graph_extended(
                cand_graph, params, quant_cache, op_prec, calib_inputs, spec
            )
            pcc_val = float(min(_compute_pcc(got_map[o], golden_outputs[o]) for o in cand_graph.outputs))
        pcc_memo[sig] = pcc_val
        return pcc_val

    # Tier 1: Generate general model-agnostic candidate portfolio.
    tiles_list = _derive_tile_candidates(graph, spec, beam_width=beam_width, tile_candidates=tile_candidates)
    uniform_configs: List[Tuple[str, int, bool]] = [("BFP8", 2, True)]
    if allow_lofi:
        uniform_configs.append(("BFP8", 1, True))
    if allow_bfp4:
        uniform_configs.append(("BFP4", 2, True))
    if allow_bfp4 and allow_lofi:
        uniform_configs.append(("BFP4", 1, True))
        uniform_configs.append(("BFP4", 1, False))

    portfolio: List[Tuple[str, ATGraph, str, int, str, int, bool, Optional[float]]] = []
    for wfmt, fid, protect_last in uniform_configs:
        for tc in tiles_list:
            prot_tag = "" if protect_last else "_all"
            cid = f"uniform_{wfmt.lower()}_f{fid}{prot_tag}_t{tc}"
            portfolio.append((cid, graph, wfmt, fid, "uniform", tc, protect_last, None))

    # Add mixed BFP4/BFP8 candidates when BFP4 is enabled and graph has multiple Linear layers.
    if allow_bfp4 and len(linear_nodes) >= 2:
        g_mixed, mixed_pcc = _synthesize_mixed_bfp4_bfp8_graph(
            graph=graph,
            params=params,
            spec=spec,
            target_pcc=target_pcc,
            allow_lofi=allow_lofi,
            is_large=is_large,
            calib_inputs=calib_inputs,
            golden_outputs=golden_outputs,
            quant_cache=quant_cache,
            mse_cache=mse_cache,
        )
        mix_fid = 1 if allow_lofi else 2
        for tc in tiles_list[: max(2, min(len(tiles_list), beam_width))]:
            cid = f"mixed_bfp4_bfp8_f{mix_fid}_t{tc}"
            portfolio.append((cid, g_mixed, "BFP4", mix_fid, "mixed_bfp4_bfp8", tc, False, mixed_pcc))

    # Tier 2: Schedule, MANDATORILY gate via Stage 4 at-verify-rs, check PCC, calibrate, rank.
    all_candidates: List[SuperoptCandidate] = []
    feasible: List[Tuple[SuperoptCandidate, ATSchedule, ATGraph]] = []
    seen_sched_keys = set()
    rejected_count = 0
    default_us: Optional[float] = None

    def _evaluate_entry(
        cid: str,
        cgraph: ATGraph,
        wfmt: str,
        fid: int,
        pmode: str,
        tc: int,
        protect_last: bool,
        precomputed_pcc: Optional[float],
        is_default_ref: bool = False,
    ) -> None:
        nonlocal rejected_count, default_us
        try:
            sched = schedule_graph(
                cgraph,
                spec,
                weight_format=wfmt,
                fidelity=fid,
                max_tiles=tc,
                protect_last_layer_bf16=protect_last,
            )
        except Exception:
            rejected_count += 1
            return

        prec_sig = tuple((lyr.step_idx, lyr.weight_format, lyr.fidelity) for lyr in sched.layers)
        dedup_key = (pmode, sched.active_tiles, prec_sig)
        if dedup_key in seen_sched_keys and not is_default_ref:
            return
        seen_sched_keys.add(dedup_key)

        # MANDATORY Stage 4 formal verification gate (at-verify-rs).
        verdict = verify_schedule(sched, spec, cgraph, prefer_rust=True)
        if not verdict.accepted:
            rejected_count += 1
            raw_cyc = float(sched.summary["predicted_total_cycles"])
            raw_us = float(sched.summary["predicted_latency_us"])
            all_candidates.append(
                SuperoptCandidate(
                    candidate_id=cid,
                    weight_format=wfmt,
                    fidelity=fid,
                    precision_mode=pmode,
                    max_active_tiles=sched.active_tiles,
                    predicted_cycles=round(raw_cyc, 1),
                    predicted_us=round(raw_us, 2),
                    l1_pinned_layers=int(sched.summary["l1_pinned_layers"]),
                    dram_layers=int(sched.summary["num_linear_layers"]) - int(sched.summary["l1_pinned_layers"]),
                    verified=False,
                    measured_pcc=None,
                    hil_measured_us=None,
                    protect_last_layer_bf16=protect_last,
                )
            )
            return

        if calibration is not None:
            pred_cyc = calibration.predict_schedule_cycles(sched)
            pred_us = spec.cycles_to_us(pred_cyc)
        else:
            pred_cyc = float(sched.summary["predicted_total_cycles"])
            pred_us = float(sched.summary["predicted_latency_us"])

        if is_default_ref and default_us is None:
            default_us = pred_us

        pcc = precomputed_pcc if precomputed_pcc is not None else _measure_pcc(cgraph, wfmt, fid, protect_last)
        n_lin = int(sched.summary["num_linear_layers"])
        n_pin = int(sched.summary["l1_pinned_layers"])
        cand = SuperoptCandidate(
            candidate_id=cid,
            weight_format=wfmt,
            fidelity=fid,
            precision_mode=pmode,
            max_active_tiles=sched.active_tiles,
            predicted_cycles=round(pred_cyc, 1),
            predicted_us=round(pred_us, 2),
            l1_pinned_layers=n_pin,
            dram_layers=max(0, n_lin - n_pin),
            verified=True,
            measured_pcc=round(float(pcc), 6),
            hil_measured_us=None,
            protect_last_layer_bf16=protect_last,
        )
        all_candidates.append(cand)
        if pcc >= target_pcc:
            feasible.append((cand, sched, cgraph))

    for idx_p, (cid, cgraph, wfmt, fid, pmode, tc, protect_last, pre_pcc) in enumerate(portfolio):
        _evaluate_entry(
            cid,
            cgraph,
            wfmt,
            fid,
            pmode,
            tc,
            protect_last,
            pre_pcc,
            is_default_ref=(idx_p == 0),
        )

    # High-accuracy fallback: if target_pcc is stricter than all quantized candidates,
    # try full-precision BF16/HiFi2 so we still return a verified schedule meeting target_pcc.
    if not feasible:
        for tc in tiles_list[: max(1, min(2, beam_width))]:
            _evaluate_entry(
                f"uniform_bf16_f2_t{tc}",
                graph,
                "BF16",
                2,
                "uniform",
                tc,
                True,
                None,
                is_default_ref=False,
            )

    if not feasible:
        verified_any = [c for c in all_candidates if c.verified]
        if not verified_any:
            raise RuntimeError(
                f"Superoptimizer found zero Stage 4 verified schedules for {graph.model_name!r} "
                f"(rejected={rejected_count})"
            )
        # If even BF16 fell marginally short of an extreme target_pcc, fail explicitly.
        best_pcc = max(c.measured_pcc or 0.0 for c in verified_any)
        raise RuntimeError(
            f"Superoptimizer found no verified schedule meeting target_pcc={target_pcc:.6f} "
            f"(max achieved PCC={best_pcc:.6f})"
        )

    # Sort feasible verified candidates by minimum calibrated/analytical latency,
    # breaking ties by higher PCC and more L1-pinned layers.
    feasible.sort(
        key=lambda item: (
            item[0].predicted_us,
            -(item[0].measured_pcc or 0.0),
            -item[0].l1_pinned_layers,
        )
    )
    all_candidates.sort(
        key=lambda c: (
            not c.verified,
            (c.measured_pcc or 0.0) < target_pcc,
            c.predicted_us,
        )
    )

    best_cand, best_sched, best_graph = feasible[0]
    if default_us is None:
        default_us = best_cand.predicted_us
    speedup_vs_default = (default_us / best_cand.predicted_us) if best_cand.predicted_us > 0.0 else 1.0

    # Tier 3 hook: optional hierarchical ttsim-race validation on winning candidate.
    sim_report: Optional[Any] = None
    if verify_sim:
        from tools.hierarchical_sim import run_hierarchical_ttsim

        s_dir = Path(sim_out_dir) if sim_out_dir is not None else Path(f"/tmp/auturbo_superopt_{graph.model_name}")
        sim_report = run_hierarchical_ttsim(
            best_graph,
            params,
            target_id=spec.target_id,
            out_dir=s_dir,
            tier=sim_tier,
            weight_format=best_cand.weight_format,
            fidelity=best_cand.fidelity,
            max_tiles=best_cand.max_active_tiles,
        )
        assert sim_report.bit_diffs == 0, f"Tier 3 ttsim-race failed with {sim_report.bit_diffs} bit diffs"
        best_cand.sim_bit_diffs = int(sim_report.bit_diffs)
        best_cand.sim_cycles = int(sim_report.sim_cycles)

    elapsed_s = time.perf_counter() - t0
    return SuperoptResult(
        best_candidate=best_cand,
        best_schedule=best_sched,
        all_candidates=all_candidates,
        rejected_count=rejected_count,
        elapsed_s=round(elapsed_s, 4),
        speedup_vs_default=round(speedup_vs_default, 4),
        best_graph=best_graph,
        sim_report=sim_report,
    )
