# SPDX-License-Identifier: Apache-2.0
"""Stage 3/M4: Model-Agnostic Cross-Frame Temporal Delta Patch Caching and
Diffusion / ODE Step & Taylor Feature Caching Planners.

Provides two compiler-level FLOP/DRAM reduction passes operating purely on
generic tensors, ``ATGraph``, and ``StaticLoopOp`` IR without any hardcoded
model names, layer names, or shapes:
  1. ``TemporalDeltaPlanner``: detects unchanged tokens/patches across
     consecutive frames (``max_abs_diff < eps``), computes exact sparse active
     token indices and ``1 / (1 - hit_rate)`` compute speedup, reconstructs
     full outputs from cached static + freshly computed dynamic tokens, and
     synthesizes a static ``batch=1`` ``ATGraph`` Gather-Compute-Scatter plan
     for a fixed top-``K_dyn`` dynamic patch budget.
  2. ``DiffusionCachePlanner``: plans ``N``-step ODE / flow-matching schedules
     (from a generic step count or ``StaticLoopOp``) into full heavy backbone
     steps vs zero-order / first-order Taylor feature extrapolation steps,
     computes exact FLOP and DRAM savings, and simulates empirical trajectory
     PCC against the exact uncached ODE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union
import numpy as np

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.regions import StaticLoopOp

_DTYPE_BYTES = {
    "FP32": 4,
    "BF16": 2,
    "FP16": 2,
    "BFP8": 1,
    "INT8": 1,
}


def _safe_pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size <= 1:
        return 1.0 if np.allclose(x, y) else 0.0
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom == 0.0:
        return 1.0 if np.allclose(x, y) else 0.0
    return float(np.clip(np.sum(xm * ym) / denom, -1.0, 1.0))


def _normalize_token_tensor(arr: np.ndarray, label: str) -> Tuple[np.ndarray, bool]:
    """Normalize ``[N_tokens, D]`` or ``[1, N_tokens, D]`` to 2D FP32 ``[N_tokens, D]``."""
    t = np.asarray(arr, dtype=np.float32)
    if t.ndim == 2:
        if t.shape[0] <= 0 or t.shape[1] <= 0:
            raise ValueError(f"{label} must be non-empty, got shape {t.shape}")
        return t, False
    if t.ndim == 3 and t.shape[0] == 1:
        if t.shape[1] <= 0 or t.shape[2] <= 0:
            raise ValueError(f"{label} must be non-empty, got shape {t.shape}")
        return t[0], True
    raise ValueError(
        f"{label} must have shape [N_tokens, D] or [1, N_tokens, D], got {t.shape}"
    )


@dataclass
class TemporalDeltaResult:
    """Sparse token-delta detection summary between two consecutive frames."""

    num_tokens: int
    feature_dim: int
    eps: float
    active_indices: np.ndarray  # sorted 1D int64 dynamic token indices
    cached_indices: np.ndarray  # sorted 1D int64 unchanged static token indices
    token_max_diffs: np.ndarray  # [N_tokens] FP32 max_abs_diff per token
    num_active: int
    num_cached: int
    cache_hit_rate: float
    compute_speedup: float


@dataclass
class StaticGatherScatterPlan:
    """Static ``batch=1`` Gather-Compute-Scatter ``ATGraph`` and budget estimate."""

    num_tokens: int
    k_dyn: int
    feature_dim: int
    out_dim: int
    graph: ATGraph
    dense_flops: int
    sparse_flops: int
    flop_reduction_fraction: float
    gather_scatter_bytes: int
    compute_speedup: float
    budget_hit_rate: float
    static_batch_size: int = 1


class TemporalDeltaPlanner:
    """Model-agnostic cross-frame temporal delta patch caching planner."""

    def __init__(self, eps: float = 1e-2, k_dyn_budget: Optional[int] = None) -> None:
        if eps < 0.0:
            raise ValueError(f"eps must be >= 0.0, got {eps}")
        if k_dyn_budget is not None and k_dyn_budget < 1:
            raise ValueError(f"k_dyn_budget must be >= 1, got {k_dyn_budget}")
        self.eps = float(eps)
        self.k_dyn_budget = int(k_dyn_budget) if k_dyn_budget is not None else None

    def detect_delta(
        self,
        prev_tokens: np.ndarray,
        curr_tokens: np.ndarray,
        eps: Optional[float] = None,
    ) -> TemporalDeltaResult:
        """Identify static vs dynamic tokens where ``max_abs_diff < eps``."""
        threshold = self.eps if eps is None else float(eps)
        if threshold < 0.0:
            raise ValueError(f"eps must be >= 0.0, got {threshold}")

        prev_2d, _ = _normalize_token_tensor(prev_tokens, "prev_tokens")
        curr_2d, _ = _normalize_token_tensor(curr_tokens, "curr_tokens")
        if prev_2d.shape != curr_2d.shape:
            raise ValueError(
                f"prev_tokens shape {prev_2d.shape} != curr_tokens shape {curr_2d.shape}"
            )

        num_tokens, feat_dim = curr_2d.shape
        diffs = np.max(np.abs(curr_2d - prev_2d), axis=-1).astype(np.float32)
        is_cached = diffs < threshold
        cached_indices = np.flatnonzero(is_cached).astype(np.int64)
        active_indices = np.flatnonzero(~is_cached).astype(np.int64)

        num_cached = int(cached_indices.size)
        num_active = int(active_indices.size)
        hit_rate = float(num_cached) / float(num_tokens)
        speedup = float("inf") if num_active == 0 else float(1.0 / (1.0 - hit_rate))

        return TemporalDeltaResult(
            num_tokens=num_tokens,
            feature_dim=feat_dim,
            eps=threshold,
            active_indices=active_indices,
            cached_indices=cached_indices,
            token_max_diffs=diffs,
            num_active=num_active,
            num_cached=num_cached,
            cache_hit_rate=hit_rate,
            compute_speedup=speedup,
        )

    def select_top_k_dynamic(
        self,
        prev_tokens: np.ndarray,
        curr_tokens: np.ndarray,
        k_dyn: Optional[int] = None,
    ) -> TemporalDeltaResult:
        """Select a fixed static-shape budget of top-``k_dyn`` highest-delta tokens."""
        prev_2d, _ = _normalize_token_tensor(prev_tokens, "prev_tokens")
        curr_2d, _ = _normalize_token_tensor(curr_tokens, "curr_tokens")
        if prev_2d.shape != curr_2d.shape:
            raise ValueError(
                f"prev_tokens shape {prev_2d.shape} != curr_tokens shape {curr_2d.shape}"
            )

        num_tokens, feat_dim = curr_2d.shape
        budget = self.k_dyn_budget if k_dyn is None else int(k_dyn)
        if budget is None:
            raise ValueError("k_dyn must be provided either on planner or select_top_k_dynamic")
        if budget < 1 or budget > num_tokens:
            raise ValueError(f"k_dyn={budget} must lie in [1, {num_tokens}]")

        diffs = np.max(np.abs(curr_2d - prev_2d), axis=-1).astype(np.float32)
        # Stable descending sort by delta magnitude, then ascending index order for coalesced access.
        ranked = np.argsort(-diffs, kind="mergesort")
        active_indices = np.sort(ranked[:budget]).astype(np.int64)
        cached_indices = np.sort(ranked[budget:]).astype(np.int64)

        num_active = int(active_indices.size)
        num_cached = int(cached_indices.size)
        hit_rate = float(num_cached) / float(num_tokens)
        speedup = float(num_tokens) / float(num_active)
        eff_eps = float(diffs[ranked[budget - 1]]) if budget < num_tokens else 0.0

        return TemporalDeltaResult(
            num_tokens=num_tokens,
            feature_dim=feat_dim,
            eps=eff_eps,
            active_indices=active_indices,
            cached_indices=cached_indices,
            token_max_diffs=diffs,
            num_active=num_active,
            num_cached=num_cached,
            cache_hit_rate=hit_rate,
            compute_speedup=speedup,
        )

    @staticmethod
    def reconstruct_from_partial(
        cached_outputs: np.ndarray,
        dynamic_outputs: np.ndarray,
        active_indices: np.ndarray,
    ) -> np.ndarray:
        """Scatter freshly computed dynamic tokens into a copy of cached frame outputs."""
        cached_2d, had_batch = _normalize_token_tensor(cached_outputs, "cached_outputs")
        idx = np.asarray(active_indices, dtype=np.int64).ravel()
        out = cached_2d.copy()
        if idx.size > 0:
            dyn_arr = np.asarray(dynamic_outputs, dtype=np.float32)
            if dyn_arr.ndim == 3 and dyn_arr.shape[0] == 1:
                dyn_arr = dyn_arr[0]
            if dyn_arr.ndim != 2 or dyn_arr.shape[0] != idx.size or dyn_arr.shape[1] != out.shape[1]:
                raise ValueError(
                    f"dynamic_outputs shape {dyn_arr.shape} incompatible with "
                    f"len(active_indices)={idx.size} and out_dim={out.shape[1]}"
                )
            out[idx] = dyn_arr
        return out[None, :, :] if had_batch else out

    def reconstruct(
        self,
        prev_inputs: np.ndarray,
        curr_inputs: np.ndarray,
        prev_outputs: np.ndarray,
        compute_fn: Callable[[np.ndarray], np.ndarray],
        eps: Optional[float] = None,
        k_dyn: Optional[int] = None,
    ) -> Tuple[np.ndarray, TemporalDeltaResult]:
        """Run ``compute_fn`` exclusively on dynamic tokens and merge with cached outputs."""
        curr_2d, had_batch = _normalize_token_tensor(curr_inputs, "curr_inputs")
        prev_out_2d, out_had_batch = _normalize_token_tensor(prev_outputs, "prev_outputs")
        if prev_out_2d.shape[0] != curr_2d.shape[0]:
            raise ValueError(
                f"prev_outputs token count {prev_out_2d.shape[0]} != curr_inputs {curr_2d.shape[0]}"
            )

        if k_dyn is not None:
            delta = self.select_top_k_dynamic(prev_inputs, curr_inputs, k_dyn=k_dyn)
        else:
            delta = self.detect_delta(prev_inputs, curr_inputs, eps=eps)

        out = prev_out_2d.copy()
        if delta.num_active > 0:
            dyn_in = curr_2d[delta.active_indices]
            dyn_out = np.asarray(compute_fn(dyn_in), dtype=np.float32)
            if dyn_out.ndim == 3 and dyn_out.shape[0] == 1:
                dyn_out = dyn_out[0]
            out[delta.active_indices] = dyn_out

        final = out[None, :, :] if (had_batch or out_had_batch) else out
        return np.ascontiguousarray(final, dtype=np.float32), delta

    def plan_static_gather_scatter_graph(
        self,
        num_tokens: int,
        feature_dim: int,
        k_dyn: int,
        out_dim: Optional[int] = None,
        model_name: str = "temporal_delta_gather_scatter",
        dtype: str = "BF16",
        num_layers: int = 1,
    ) -> StaticGatherScatterPlan:
        """Build a static ``batch=1`` ``ATGraph`` Gather-Compute-Scatter budget plan.

        Preserves strictly static Blackhole tensor shapes by gathering a fixed
        top-``k_dyn`` dynamic token subset, executing the linear compute stage on
        ``[1, k_dyn, feature_dim]``, and scattering results back into the
        persistent cached output buffer ``[1, num_tokens, out_dim]``.
        """
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")
        if k_dyn < 1 or k_dyn > num_tokens:
            raise ValueError(f"k_dyn={k_dyn} must lie in [1, {num_tokens}]")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
        out_d = feature_dim if out_dim is None else int(out_dim)
        if out_d < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_d}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        dtype_key = dtype.strip().upper()
        elem_bytes = _DTYPE_BYTES.get(dtype_key, 2)

        tensors = {
            "tokens_in": TensorDesc("tokens_in", [1, num_tokens, feature_dim], dtype_key),
            "active_indices": TensorDesc("active_indices", [1, k_dyn], "INT32"),
            "cached_out": TensorDesc("cached_out", [1, num_tokens, out_d], dtype_key),
            "dyn_tokens": TensorDesc("dyn_tokens", [1, k_dyn, feature_dim], dtype_key),
            "dyn_out": TensorDesc("dyn_out", [1, k_dyn, out_d], dtype_key),
            "merged_out": TensorDesc("merged_out", [1, num_tokens, out_d], dtype_key),
        }
        nodes = [
            OpNode(
                op_id="op_000_gather_dynamic",
                op_type="Gather",
                inputs=["tokens_in", "active_indices"],
                outputs=["dyn_tokens"],
                attrs={"axis": 1, "k_dyn": int(k_dyn), "num_tokens": int(num_tokens)},
            ),
            OpNode(
                op_id="op_001_compute_dynamic",
                op_type="Linear",
                inputs=["dyn_tokens"],
                outputs=["dyn_out"],
                attrs={"in_features": int(feature_dim), "out_features": int(out_d)},
                params={"weight": "w_dynamic_proj"},
            ),
            OpNode(
                op_id="op_002_scatter_merge",
                op_type="ScatterReduce",
                inputs=["cached_out", "active_indices", "dyn_out"],
                outputs=["merged_out"],
                attrs={"axis": 1, "reduce": "replace", "k_dyn": int(k_dyn)},
            ),
        ]
        graph = ATGraph(
            model_name=model_name,
            batch_size=1,
            inputs=["tokens_in", "active_indices", "cached_out"],
            outputs=["merged_out"],
            tensors=tensors,
            nodes=nodes,
            metadata={
                "pass": "temporal_delta_static_budget",
                "num_tokens": int(num_tokens),
                "k_dyn": int(k_dyn),
                "budget_hit_rate": 1.0 - float(k_dyn) / float(num_tokens),
            },
        )
        graph.validate()

        dense_flops = 2 * num_layers * num_tokens * feature_dim * out_d
        sparse_flops = 2 * num_layers * k_dyn * feature_dim * out_d
        gather_scatter_bytes = k_dyn * (feature_dim + out_d) * elem_bytes + k_dyn * 4
        hit_rate = 1.0 - float(k_dyn) / float(num_tokens)
        speedup = float(num_tokens) / float(k_dyn)

        return StaticGatherScatterPlan(
            num_tokens=num_tokens,
            k_dyn=k_dyn,
            feature_dim=feature_dim,
            out_dim=out_d,
            graph=graph,
            dense_flops=dense_flops,
            sparse_flops=sparse_flops,
            flop_reduction_fraction=1.0 - float(sparse_flops) / float(dense_flops),
            gather_scatter_bytes=gather_scatter_bytes,
            compute_speedup=speedup,
            budget_hit_rate=hit_rate,
            static_batch_size=1,
        )


@dataclass
class DiffusionCachePlan:
    """Step-level schedule separating full backbone evaluations from Taylor-cached steps."""

    num_steps: int
    cache_interval: int
    taylor_order: int
    full_steps: List[int]
    cached_steps: List[int]
    step_modes: List[str]  # "FULL", "TAYLOR_0", or "TAYLOR_1"
    full_step_count: int
    cached_step_count: int
    flop_reduction_fraction: float
    dram_reduction_fraction: float
    expected_speedup: float
    loop_id: Optional[str] = None
    dense_flops: Optional[int] = None
    cached_flops: Optional[int] = None
    dense_dram_bytes: Optional[int] = None
    cached_dram_bytes: Optional[int] = None


@dataclass
class TaylorTrajectoryReport:
    """Empirical comparison between exact uncached ODE and Taylor-cached ODE trajectories."""

    plan: DiffusionCachePlan
    reference_final: np.ndarray
    cached_final: np.ndarray
    reference_trajectory: List[np.ndarray]
    cached_trajectory: List[np.ndarray]
    final_pcc: float
    trajectory_pcc: float
    min_step_pcc: float
    mean_step_pcc: float
    max_abs_diff: float
    rel_l2_error: float
    full_eval_calls: int
    expected_speedup: float


class DiffusionCachePlanner:
    """Model-agnostic ODE / flow-matching step and Taylor feature caching planner."""

    def __init__(self, cache_interval: int = 2, taylor_order: int = 1) -> None:
        if cache_interval < 1:
            raise ValueError(f"cache_interval must be >= 1, got {cache_interval}")
        if taylor_order not in (0, 1):
            raise ValueError(f"taylor_order must be 0 or 1, got {taylor_order}")
        self.cache_interval = int(cache_interval)
        self.taylor_order = int(taylor_order)

    def plan(
        self,
        loop_or_steps: Union[int, StaticLoopOp],
        cache_interval: Optional[int] = None,
        taylor_order: Optional[int] = None,
        step_flops: Optional[int] = None,
        step_dram_bytes: Optional[int] = None,
        feature_numel: int = 0,
    ) -> DiffusionCachePlan:
        """Plan full vs Taylor-cached steps for a ``StaticLoopOp`` or integer step count."""
        if isinstance(loop_or_steps, StaticLoopOp):
            num_steps = int(loop_or_steps.trip_count)
            loop_id: Optional[str] = loop_or_steps.loop_id
        else:
            num_steps = int(loop_or_steps)
            loop_id = None

        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        interval = self.cache_interval if cache_interval is None else int(cache_interval)
        order = self.taylor_order if taylor_order is None else int(taylor_order)
        if interval < 1:
            raise ValueError(f"cache_interval must be >= 1, got {interval}")
        if order not in (0, 1):
            raise ValueError(f"taylor_order must be 0 or 1, got {order}")

        full_steps: List[int] = []
        cached_steps: List[int] = []
        step_modes: List[str] = []
        full_seen = 0
        taylor1_count = 0

        for step in range(num_steps):
            if step % interval == 0:
                full_steps.append(step)
                step_modes.append("FULL")
                full_seen += 1
            else:
                cached_steps.append(step)
                if order == 1 and full_seen >= 2:
                    step_modes.append("TAYLOR_1")
                    taylor1_count += 1
                else:
                    step_modes.append("TAYLOR_0")

        full_count = len(full_steps)
        cached_count = len(cached_steps)

        dense_flops: Optional[int] = None
        cached_flops: Optional[int] = None
        if step_flops is not None and step_flops > 0:
            dense_flops = num_steps * int(step_flops)
            taylor_overhead = taylor1_count * (3 * max(0, int(feature_numel)))
            cached_flops = full_count * int(step_flops) + taylor_overhead
            flop_red = 1.0 - float(cached_flops) / float(dense_flops)
            expected_speedup = float(dense_flops) / float(cached_flops)
        else:
            flop_red = float(cached_count) / float(num_steps)
            expected_speedup = float(num_steps) / float(full_count)

        dram_red = float(cached_count) / float(num_steps)
        dense_dram: Optional[int] = None
        cached_dram: Optional[int] = None
        if step_dram_bytes is not None and step_dram_bytes > 0:
            dense_dram = num_steps * int(step_dram_bytes)
            cached_dram = full_count * int(step_dram_bytes)

        return DiffusionCachePlan(
            num_steps=num_steps,
            cache_interval=interval,
            taylor_order=order,
            full_steps=full_steps,
            cached_steps=cached_steps,
            step_modes=step_modes,
            full_step_count=full_count,
            cached_step_count=cached_count,
            flop_reduction_fraction=flop_red,
            dram_reduction_fraction=dram_red,
            expected_speedup=expected_speedup,
            loop_id=loop_id,
            dense_flops=dense_flops,
            cached_flops=cached_flops,
            dense_dram_bytes=dense_dram,
            cached_dram_bytes=cached_dram,
        )

    def simulate_taylor_trajectory(
        self,
        step_fn: Callable[[np.ndarray, int], np.ndarray],
        x0: np.ndarray,
        num_steps: int,
        dt: Optional[float] = None,
        cache_interval: Optional[int] = None,
        taylor_order: Optional[int] = None,
    ) -> TaylorTrajectoryReport:
        """Simulate exact uncached ODE vs Taylor-cached ODE and measure trajectory PCC.

        Integrates ``x_{t+1} = x_t + dt * f(x_t, t)`` for ``t = 0 .. num_steps - 1``
        (with ``dt = 1.0 / num_steps`` by default). On cached steps:
          - ``taylor_order == 0``: ``f_hat(t) = f(t_last)``
          - ``taylor_order == 1``: ``f_hat(t) = f(t_last) + ((t - t_last) / (t_last - t_prev)) * (f(t_last) - f(t_prev))``
            (which equals ``f(t) + (f(t) - f(t - dt))`` for unit step spacing and is
            exact for linear velocity fields at any ``cache_interval``).
        """
        plan = self.plan(num_steps, cache_interval=cache_interval, taylor_order=taylor_order)
        step_dt = np.float32(1.0 / float(num_steps) if dt is None else float(dt))
        x_init = np.asarray(x0, dtype=np.float32)

        # Reference exact uncached trajectory.
        x_ref = x_init.copy()
        ref_traj: List[np.ndarray] = []
        for step in range(num_steps):
            f_ref = np.asarray(step_fn(x_ref, step), dtype=np.float32)
            x_ref = (x_ref + step_dt * f_ref).astype(np.float32)
            ref_traj.append(x_ref.copy())

        # Cached Taylor trajectory.
        full_set = set(plan.full_steps)
        x_cached = x_init.copy()
        cached_traj: List[np.ndarray] = []
        history: List[Tuple[int, np.ndarray]] = []
        full_eval_calls = 0

        for step in range(num_steps):
            if step in full_set:
                f_cur = np.asarray(step_fn(x_cached, step), dtype=np.float32)
                history.append((step, f_cur))
                full_eval_calls += 1
            else:
                if plan.taylor_order == 1 and len(history) >= 2:
                    t_prev, f_prev = history[-2]
                    t_last, f_last = history[-1]
                    alpha = np.float32(float(step - t_last) / float(t_last - t_prev))
                    f_cur = (f_last + alpha * (f_last - f_prev)).astype(np.float32)
                else:
                    _t_last, f_last = history[-1]
                    f_cur = f_last
            x_cached = (x_cached + step_dt * f_cur).astype(np.float32)
            cached_traj.append(x_cached.copy())

        step_pccs = [_safe_pcc(r, c) for r, c in zip(ref_traj, cached_traj)]
        final_pcc = step_pccs[-1]
        traj_pcc = _safe_pcc(np.stack(ref_traj, axis=0), np.stack(cached_traj, axis=0))
        max_abs_diff = float(np.max(np.abs(x_ref - x_cached)))
        ref_norm = float(np.linalg.norm(x_ref.astype(np.float64)))
        diff_norm = float(np.linalg.norm((x_ref - x_cached).astype(np.float64)))
        rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))

        return TaylorTrajectoryReport(
            plan=plan,
            reference_final=x_ref,
            cached_final=x_cached,
            reference_trajectory=ref_traj,
            cached_trajectory=cached_traj,
            final_pcc=final_pcc,
            trajectory_pcc=traj_pcc,
            min_step_pcc=float(min(step_pccs)),
            mean_step_pcc=float(np.mean(step_pccs)),
            max_abs_diff=max_abs_diff,
            rel_l2_error=rel_l2,
            full_eval_calls=full_eval_calls,
            expected_speedup=float(num_steps) / float(full_eval_calls),
        )
