# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic multi-stage AT-Graph v2 compiler and E2E orchestrator.

Compiles arbitrary multi-stage ``ATGraphV2`` programs containing ``HOST_PRE``,
``DEVICE``, ``HOST_FALLBACK``, and ``HOST_POST`` stages, persistent cross-stage
/ cross-frame ``StateSlot`` buffers (``L1_HANDOFF`` or Tier-3 ``DRAM``), and
bounded ``StaticLoopOp`` regions into formally verified per-stage Blackhole
schedules, streamed per-stage weight images, a unified ``.v2manifest.json``,
and a C++20 multi-stage orchestration driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from emitter.emit_p150 import emit_and_build_p150
from frontend.export_torch import eval_at_graph_fp32_extended
from frontend.loop_opt import hoist_loop_invariants
from ir.at_graph import ATGraph
from ir.at_schedule import ATSchedule
from ir.param_store import ParamStore
from ir.regions import (
    ATGraphV2,
    RegionItem,
    SlotCapability,
    StageRegion,
    StaticLoopOp,
)
import optimizer.scheduler as _scheduler_mod
from optimizer.l1_planner import align_up
from optimizer.scheduler import schedule_graph
from targets.target_spec import TargetSpec, get_target
from verifier.at_verify import VerificationVerdict, verify_schedule


@dataclass
class MultiStageCompileResult:
    """Complete output of compiling a multi-stage ``ATGraphV2`` program."""

    model_name: str
    target_id: str
    out_dir: Path
    stage_artifacts: Dict[str, Dict[str, Any]]
    loop_manifests: List[Dict[str, Any]]
    state_slot_layout: Dict[str, Dict[str, Any]]
    manifest_path: Path
    total_predicted_us: float
    all_verified: bool
    total_dram_bytes: int
    e2e_runner_cpp: Optional[Path] = None
    host_hooks: List[Dict[str, Any]] = field(default_factory=list)
    optimized_graph_v2: Optional[ATGraphV2] = None


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_")
    return cleaned or "stage"


def _apply_compile_time_loop_opt(
    graph_v2: ATGraphV2,
    run_loop_opt: bool,
) -> Tuple[ATGraphV2, Dict[str, List[str]], Dict[str, str]]:
    """Run SSA LICM across ``StaticLoopOp`` regions when enabled and return updated IR."""
    hoisted_by_loop: Dict[str, List[str]] = {}
    pre_loop_by_loop: Dict[str, str] = {}
    if not run_loop_opt:
        return graph_v2, hoisted_by_loop, pre_loop_by_loop

    new_regions: List[RegionItem] = []
    changed = False
    for reg in graph_v2.regions:
        if isinstance(reg, StaticLoopOp):
            opt = hoist_loop_invariants(reg)
            if (
                opt.pre_loop_stage is not None
                and opt.hoisted_op_ids
                and len(opt.optimized_loop.body.graph.nodes) > 0
            ):
                new_regions.append(opt.pre_loop_stage)
                new_regions.append(opt.optimized_loop)
                hoisted_by_loop[reg.loop_id] = list(opt.hoisted_op_ids)
                pre_loop_by_loop[reg.loop_id] = opt.pre_loop_stage.region_id
                changed = True
                continue
        new_regions.append(reg)

    if not changed:
        return graph_v2, hoisted_by_loop, pre_loop_by_loop

    for idx, reg in enumerate(new_regions):
        if isinstance(reg, StageRegion):
            reg.execution_order = idx
        elif isinstance(reg, StaticLoopOp):
            reg.body.execution_order = idx

    opt_graph = ATGraphV2(
        model_name=graph_v2.model_name,
        inputs=list(graph_v2.inputs),
        outputs=list(graph_v2.outputs),
        state_slots=dict(graph_v2.state_slots),
        regions=new_regions,
        param_store=graph_v2.param_store,
        metadata={**dict(graph_v2.metadata), "licm_applied": True},
    )
    opt_errors = opt_graph.validate()
    if opt_errors:
        raise RuntimeError(
            "Internal LICM error produced invalid ATGraphV2:\n  " + "\n  ".join(opt_errors)
        )
    return opt_graph, hoisted_by_loop, pre_loop_by_loop


def _allocate_state_slots(
    graph_v2: ATGraphV2,
    spec: TargetSpec,
) -> Tuple[Dict[str, Dict[str, Any]], List[int], int]:
    """Allocate static non-overlapping L1_HANDOFF or Tier-3 DRAM regions for all StateSlots."""
    lay = spec.l1_layout_defaults
    l1_align = max(spec.memory.l1_align_bytes, 64)
    dram_align = spec.memory.dram_align_bytes
    dram_min_req = spec.memory.dram_min_req_bytes
    n_ch = max(1, spec.memory.dram_channels)

    l1_cursor = align_up(lay["handoff_base"], l1_align)
    l1_limit = lay["handoff_base"] + lay["handoff_bytes"]
    dram_ch_cursors = [0] * n_ch
    dram_slot_counter = 0
    total_slot_dram_bytes = 0

    layout: Dict[str, Dict[str, Any]] = {}
    for slot_idx, (slot_id, slot) in enumerate(graph_v2.state_slots.items()):
        requested = slot.storage
        eff_storage = requested
        l1_addr: Optional[int] = None
        dram_ch: Optional[int] = None
        dram_off: Optional[int] = None

        if eff_storage == "L1_HANDOFF":
            if slot.ping_pong:
                half_b = align_up(max(slot.logical_bytes, l1_align), l1_align)
                alloc_b = max(align_up(slot.capacity_bytes, l1_align), 2 * half_b)
            else:
                alloc_b = align_up(max(slot.capacity_bytes, slot.logical_bytes, l1_align), l1_align)
            cand = align_up(l1_cursor, l1_align)
            if cand + alloc_b <= l1_limit:
                l1_addr = cand
                l1_cursor = cand + alloc_b
            else:
                eff_storage = "DRAM"

        if eff_storage == "DRAM":
            # Enforce Blackhole SYS-1419 (>= dram_min_req_bytes per bank) and 64-byte alignment.
            if slot.ping_pong:
                half_b = align_up(max(slot.logical_bytes, dram_min_req), dram_align)
                alloc_b = 2 * half_b
            else:
                alloc_b = align_up(max(slot.capacity_bytes, slot.logical_bytes, dram_min_req), dram_align)
            dram_ch = dram_slot_counter % n_ch
            dram_slot_counter += 1
            dram_off = align_up(dram_ch_cursors[dram_ch], dram_align)
            dram_ch_cursors[dram_ch] = dram_off + alloc_b
            total_slot_dram_bytes += alloc_b

        layout[slot_id] = {
            "slot_id": slot_id,
            "slot_idx": slot_idx,
            "requested_storage": requested,
            "storage": eff_storage,
            "shape": list(slot.shape),
            "dtype": slot.dtype,
            "logical_bytes": int(slot.logical_bytes),
            "capacity_bytes": int(alloc_b),
            "allocated_bytes": int(alloc_b),
            "ping_pong": bool(slot.ping_pong),
            "ping_pong_stride_bytes": int(alloc_b // 2) if slot.ping_pong else 0,
            "persistent_across_frames": bool(slot.persistent_across_frames),
            "append_axis": slot.append_axis,
            "l1_addr": l1_addr,
            "dram_channel": dram_ch,
            "dram_offset": dram_off,
        }

    return layout, dram_ch_cursors, total_slot_dram_bytes


def _effective_stage_capabilities(stage: StageRegion) -> List[SlotCapability]:
    """Return deduplicated slot capabilities for a stage (preferring explicit StageContract)."""
    raw = (
        list(stage.contract.capabilities)
        if (stage.contract is not None and stage.contract.capabilities)
        else list(stage.state_bindings)
    )
    seen = set()
    unique: List[SlotCapability] = []
    for cap in raw:
        key = (cap.slot_id, cap.cap, int(cap.slice_offset_bytes), int(cap.slice_len_bytes))
        if key not in seen:
            seen.add(key)
            unique.append(cap)
    return unique


def _build_global_stage_contracts(
    regions: Sequence[RegionItem],
    state_slot_layout: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build cross-stage StageContract verifier dicts matching ``at-verify-rs`` StageContractJson."""
    entries: List[Dict[str, Any]] = []
    device_stage_idx = 0
    for reg in regions:
        stage = reg.body if isinstance(reg, StaticLoopOp) else reg
        if not isinstance(stage, StageRegion) or stage.domain != "DEVICE":
            continue
        for cap in _effective_stage_capabilities(stage):
            if cap.slot_id not in state_slot_layout:
                continue
            s_info = state_slot_layout[cap.slot_id]
            slot_cap_bytes = int(s_info["allocated_bytes"])
            if cap.cap == "NONE":
                s_off = 0
                s_len = 0
            elif cap.cap == "PING_PONG":
                half_b = int(s_info["ping_pong_stride_bytes"]) or (slot_cap_bytes // 2)
                s_off = int(cap.slice_offset_bytes)
                s_len = int(cap.slice_len_bytes) if cap.slice_len_bytes > 0 else half_b
            else:
                s_off = int(cap.slice_offset_bytes)
                s_len = int(cap.slice_len_bytes) if cap.slice_len_bytes > 0 else int(s_info["logical_bytes"])
            entries.append({
                "stage_idx": device_stage_idx,
                "slot_id": int(s_info["slot_idx"]),
                "cap": f"CAP_{cap.cap}",
                "slice_offset": s_off,
                "slice_len": s_len,
                "slot_capacity": slot_cap_bytes,
            })
        device_stage_idx += 1
    return entries


def _build_static_loop_verifier_specs(
    loop: StaticLoopOp,
    sched: ATSchedule,
    state_slot_layout: Dict[str, Dict[str, Any]],
    step_tables_meta: Dict[str, Dict[str, Any]],
    spec: TargetSpec,
    barrier_seq_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build O(1) ``StaticLoopJson`` entries for ``at-verify-rs`` and advance barrier sequence."""
    l1_align = spec.memory.l1_align_bytes
    barrier_delta = max(1, len(sched.barriers))
    specs: List[Dict[str, Any]] = []

    pp_set = set(loop.ping_pong_slots)
    for sid in loop.ping_pong_slots:
        s_info = state_slot_layout[sid]
        step_b = align_up(max(int(s_info["logical_bytes"]), l1_align), l1_align)
        cap_b = max(int(s_info["allocated_bytes"]), 2 * step_b)
        specs.append({
            "loop_id": f"{loop.loop_id}_{sid}",
            "trip_count": int(loop.trip_count),
            "base_offset": 0,
            "step_stride": 0,
            "step_bytes": step_b,
            "slot_capacity": cap_b,
            "barrier_seq_start": int(barrier_seq_start),
            "barrier_seq_delta": int(barrier_delta),
            "ping_pong": True,
            "l1_align_bytes": int(l1_align),
        })

    for sid in loop.carried_slots:
        if sid in pp_set:
            continue
        s_info = state_slot_layout[sid]
        step_b = align_up(max(int(s_info["logical_bytes"]), l1_align), l1_align)
        cap_b = max(int(s_info["allocated_bytes"]), step_b)
        specs.append({
            "loop_id": f"{loop.loop_id}_{sid}",
            "trip_count": int(loop.trip_count),
            "base_offset": 0,
            "step_stride": 0,
            "step_bytes": step_b,
            "slot_capacity": cap_b,
            "barrier_seq_start": int(barrier_seq_start),
            "barrier_seq_delta": int(barrier_delta),
            "ping_pong": False,
            "l1_align_bytes": int(l1_align),
        })

    for t_name, t_meta in step_tables_meta.items():
        step_b = align_up(max(int(t_meta["step_stride_bytes"]), l1_align), l1_align)
        cap_b = step_b * int(loop.trip_count)
        specs.append({
            "loop_id": f"{loop.loop_id}_table_{t_name}",
            "trip_count": int(loop.trip_count),
            "base_offset": 0,
            "step_stride": step_b,
            "step_bytes": step_b,
            "slot_capacity": cap_b,
            "barrier_seq_start": int(barrier_seq_start),
            "barrier_seq_delta": int(barrier_delta),
            "ping_pong": False,
            "l1_align_bytes": int(l1_align),
        })

    if not specs:
        out_td = loop.body.graph.tensors[loop.body.graph.outputs[0]]
        step_b = align_up(max(out_td.numel() * 4, l1_align), l1_align)
        specs.append({
            "loop_id": loop.loop_id,
            "trip_count": int(loop.trip_count),
            "base_offset": 0,
            "step_stride": 0,
            "step_bytes": step_b,
            "slot_capacity": step_b,
            "barrier_seq_start": int(barrier_seq_start),
            "barrier_seq_delta": int(barrier_delta),
            "ping_pong": False,
            "l1_align_bytes": int(l1_align),
        })

    next_barrier_seq = barrier_seq_start + int(loop.trip_count) * barrier_delta
    return specs, next_barrier_seq


def _schedule_stage_graph(
    graph: ATGraph,
    spec: TargetSpec,
    weight_format: str,
    fidelity: int,
) -> ATSchedule:
    """Schedule a single- or multi-I/O stage ``ATGraph`` via Stage 3 ``schedule_graph``."""
    if len(graph.inputs) <= 1 and len(graph.outputs) <= 1:
        return schedule_graph(
            graph,
            spec,
            weight_format=weight_format,
            fidelity=fidelity,
        )

    # Extend SSA lifetime table with secondary stage inputs/outputs so schedule_graph
    # allocates disjoint L1 scratch addresses for every multi-input/multi-output stage.
    orig_alloc = _scheduler_mod.allocate_ssa_scratch
    extra_inputs = list(graph.inputs[1:])
    extra_outputs = set(graph.outputs[1:])

    def _multi_io_allocate_ssa_scratch(*args: Any, **kwargs: Any) -> Any:
        if "tensor_lifetimes" in kwargs:
            lifetimes = list(kwargs["tensor_lifetimes"])
            num_steps = int(kwargs.get("num_steps", 1))
            use_kwargs = True
        else:
            lifetimes = list(args[1])
            num_steps = int(args[5])
            use_kwargs = False

        last_step = max(0, num_steps - 1)
        existing = {tname for tname, _, _, _ in lifetimes}
        updated: List[Tuple[str, int, int, int]] = []
        for tname, nbytes, b_s, e_s in lifetimes:
            if tname in extra_outputs:
                updated.append((tname, nbytes, b_s, last_step))
            else:
                updated.append((tname, nbytes, b_s, e_s))
        for inp in extra_inputs:
            if inp not in existing and inp in graph.tensors:
                td = graph.tensors[inp]
                updated.append((inp, max(td.numel() * 4, spec.memory.l1_align_bytes), 0, last_step))

        if use_kwargs:
            new_kwargs = dict(kwargs)
            new_kwargs["tensor_lifetimes"] = updated
            return orig_alloc(*args, **new_kwargs)
        new_args = list(args)
        new_args[1] = updated
        return orig_alloc(*new_args, **kwargs)

    _scheduler_mod.allocate_ssa_scratch = _multi_io_allocate_ssa_scratch
    try:
        return schedule_graph(
            graph,
            spec,
            weight_format=weight_format,
            fidelity=fidelity,
        )
    finally:
        _scheduler_mod.allocate_ssa_scratch = orig_alloc


def _stage_needed_param_names(graph: ATGraph) -> List[str]:
    names = sorted({pname for node in graph.nodes for pname in node.params.values()})
    return names


def _materialize_stage_params(
    store: Optional[ParamStore],
    param_names: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], int]:
    """Stream ONLY the parameters required by one stage from ``ParamStore``."""
    if not param_names:
        return {}, 0
    if store is None:
        raise ValueError(
            f"Stage requires parameters {list(param_names)!r} but ATGraphV2.param_store is None"
        )
    stage_params: Dict[str, np.ndarray] = {}
    total_bytes = 0
    for pname in param_names:
        arr = store.materialize(pname, dtype=np.float32)
        stage_params[pname] = arr
        total_bytes += int(arr.nbytes)
    return stage_params, total_bytes


def _stage_dram_weight_bytes(sched: ATSchedule) -> int:
    total = 0
    for lyr in sched.layers:
        if not lyr.l1_pinned:
            for sh in lyr.shards:
                if sh.strip_count > 0:
                    total += int(sh.dram_bytes)
    return total


def _generate_multistage_e2e_runner_cpp(
    model_name: str,
    target_id: str,
    manifest: Dict[str, Any],
) -> str:
    """Generate a self-contained C++20 multi-stage orchestration driver source."""
    slot_rows: List[str] = []
    for slot_id, info in manifest["state_slot_layout"].items():
        is_dram = 1 if info["storage"] == "DRAM" else 0
        addr_or_off = int(info["dram_offset"] if is_dram else (info["l1_addr"] or 0))
        dram_ch = int(info["dram_channel"] if info["dram_channel"] is not None else 0)
        slot_rows.append(
            f'    {{"{slot_id}", {int(info["slot_idx"])}u, {is_dram}u, '
            f'{dram_ch}u, 0x{addr_or_off:08x}ull, {int(info["allocated_bytes"])}ull, '
            f'{1 if info["ping_pong"] else 0}u, {int(info["ping_pong_stride_bytes"])}ull}}'
        )

    exec_rows: List[str] = []
    for item in manifest["execution_order"]:
        kind = item["kind"]
        region_id = item["region_id"]
        domain = item["domain"]
        trip = int(item.get("trip_count", 1))
        pred_us = float(item.get("predicted_latency_us", 0.0))
        ttimg = str(item.get("ttimg") or "")
        host_bin = str(item.get("host_bin") or "")
        exec_rows.append(
            f'    {{"{region_id}", "{kind}", "{domain}", {trip}u, {pred_us:.4f}, "{ttimg}", "{host_bin}"}}'
        )

    slot_body = ",\n".join(slot_rows) if slot_rows else '    {"_none", 0u, 0u, 0u, 0x0ull, 0ull, 0u, 0ull}'
    exec_body = ",\n".join(exec_rows) if exec_rows else '    {"_empty", "NONE", "DEVICE", 0u, 0.0, "", ""}'

    return f'''// SPDX-License-Identifier: Apache-2.0
// Auto-generated by tt-auturbo M3 multi-stage compiler (compiler/multistage.py).
// Model: {model_name} | Target: {target_id}
// Chains HOST_PRE, DEVICE, StaticLoopOp, and HOST_POST stages with resident
// persistent weights (zero host-side weight reload per inference).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace auturbo_v2 {{

struct StateSlotDesc {{
    const char *slot_id;
    uint32_t slot_idx;
    uint32_t is_dram;
    uint32_t dram_channel;
    uint64_t base_addr_or_offset;
    uint64_t allocated_bytes;
    uint32_t ping_pong;
    uint64_t ping_pong_stride;
}};

struct ExecutionItemDesc {{
    const char *region_id;
    const char *kind;
    const char *domain;
    uint32_t trip_count;
    double predicted_latency_us;
    const char *ttimg_path;
    const char *stage_bin_path;
}};

static constexpr const char *kModelName = "{model_name}";
static constexpr const char *kTargetId = "{target_id}";
static constexpr uint32_t kNumStateSlots = {len(manifest["state_slot_layout"])}u;
static constexpr uint32_t kNumExecItems = {len(manifest["execution_order"])}u;
static constexpr double kTotalPredictedUs = {float(manifest["total_predicted_us"]):.4f};
static constexpr uint64_t kTotalDramBytes = {int(manifest["total_dram_bytes"])}ull;

static const StateSlotDesc kStateSlots[] = {{
{slot_body}
}};

static const ExecutionItemDesc kExecPlan[] = {{
{exec_body}
}};

struct ResidentStageImage {{
    std::string region_id;
    std::vector<uint8_t> weight_bytes;
}};

static bool preload_stage_weights(std::vector<ResidentStageImage> &images) {{
    images.clear();
    for (uint32_t i = 0u; i < kNumExecItems; ++i) {{
        const auto &item = kExecPlan[i];
        if (std::strcmp(item.domain, "DEVICE") != 0 || item.ttimg_path[0] == '\\0') {{
            continue;
        }}
        std::ifstream f(item.ttimg_path, std::ios::binary | std::ios::ate);
        if (!f) {{
            std::fprintf(stderr, "[E2E] Warning: missing stage image %s\\n", item.ttimg_path);
            return false;
        }}
        const auto sz = static_cast<size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        ResidentStageImage img;
        img.region_id = item.region_id;
        img.weight_bytes.resize(sz);
        if (sz > 0u) {{
            f.read(reinterpret_cast<char *>(img.weight_bytes.data()), static_cast<std::streamsize>(sz));
        }}
        images.push_back(std::move(img));
    }}
    return true;
}}

}}  // namespace auturbo_v2

int main(int argc, char **argv) {{
    bool dry_run = false;
    uint32_t iters = 1u;
    for (int i = 1; i < argc; ++i) {{
        const std::string arg = argv[i];
        if (arg == "--dry-run") {{
            dry_run = true;
        }} else if (arg == "--iters" && i + 1 < argc) {{
            iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        }}
    }}

    std::printf(
        "[tt-auturbo v2 E2E] model=%s target=%s stages=%u slots=%u est_us=%.2f dram=%llu B\\n",
        auturbo_v2::kModelName,
        auturbo_v2::kTargetId,
        auturbo_v2::kNumExecItems,
        auturbo_v2::kNumStateSlots,
        auturbo_v2::kTotalPredictedUs,
        static_cast<unsigned long long>(auturbo_v2::kTotalDramBytes));

    for (uint32_t s = 0u; s < auturbo_v2::kNumStateSlots; ++s) {{
        const auto &sl = auturbo_v2::kStateSlots[s];
        std::printf(
            "  [StateSlot %u] id=%s storage=%s ch=%u addr=0x%08llx bytes=%llu ping_pong=%u\\n",
            sl.slot_idx,
            sl.slot_id,
            sl.is_dram ? "DRAM" : "L1_HANDOFF",
            sl.dram_channel,
            static_cast<unsigned long long>(sl.base_addr_or_offset),
            static_cast<unsigned long long>(sl.allocated_bytes),
            sl.ping_pong);
    }}

    std::vector<auturbo_v2::ResidentStageImage> resident_images;
    if (!dry_run) {{
        (void)auturbo_v2::preload_stage_weights(resident_images);
    }}

    for (uint32_t it = 0u; it < iters; ++it) {{
        for (uint32_t i = 0u; i < auturbo_v2::kNumExecItems; ++i) {{
            const auto &item = auturbo_v2::kExecPlan[i];
            for (uint32_t step = 0u; step < item.trip_count; ++step) {{
                const uint32_t pp_bank = step & 1u;
                if (it == 0u) {{
                    std::printf(
                        "  [Exec %u.%u] region=%s kind=%s domain=%s pp_bank=%u est_us=%.2f\\n",
                        i,
                        step,
                        item.region_id,
                        item.kind,
                        item.domain,
                        pp_bank,
                        item.predicted_latency_us);
                }}
            }}
        }}
    }}
    return 0;
}}
'''


def compile_graph_v2(
    graph_v2: ATGraphV2,
    target_id: str = "blackhole_p150",
    out_dir: Path = Path("build/v2"),
    weight_format: str = "BFP8",
    fidelity: int = 2,
    emit_binaries: bool = True,
    run_loop_opt: bool = True,
) -> MultiStageCompileResult:
    """Compile a multi-stage ``ATGraphV2`` into verified stage schedules, binaries, and manifest."""
    errors = graph_v2.validate()
    if errors:
        raise ValueError("Invalid ATGraphV2:\n  " + "\n  ".join(errors))

    spec = get_target(target_id)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stages_root = out_dir / "stages"
    stages_root.mkdir(parents=True, exist_ok=True)

    opt_graph, hoisted_by_loop, pre_loop_by_loop = _apply_compile_time_loop_opt(
        graph_v2, run_loop_opt=run_loop_opt
    )
    opt_graph.save(out_dir / f"{opt_graph.model_name}.atgraph_v2.json")

    state_slot_layout, dram_ch_cursors, total_dram_bytes = _allocate_state_slots(opt_graph, spec)
    global_stage_contracts = _build_global_stage_contracts(opt_graph.regions, state_slot_layout)

    stage_artifacts: Dict[str, Dict[str, Any]] = {}
    loop_manifests: List[Dict[str, Any]] = []
    host_hooks: List[Dict[str, Any]] = []
    execution_order: List[Dict[str, Any]] = []

    all_verified = True
    total_predicted_us = 0.0
    global_barrier_seq = 1
    dram_min_req = spec.memory.dram_min_req_bytes
    dram_align = spec.memory.dram_align_bytes
    n_ch = max(1, spec.memory.dram_channels)
    table_ch_cursor = 0

    for exec_idx, reg in enumerate(opt_graph.regions):
        is_loop = isinstance(reg, StaticLoopOp)
        stage: StageRegion = reg.body if is_loop else reg

        if stage.domain != "DEVICE":
            hook_desc = {
                "execution_index": exec_idx,
                "kind": "HOST_HOOK",
                "region_id": stage.region_id,
                "name": stage.name,
                "domain": stage.domain,
                "inputs": [io.to_dict() for io in stage.inputs],
                "outputs": [io.to_dict() for io in stage.outputs],
                "ops": [
                    {
                        "op_id": n.op_id,
                        "op_type": n.op_type,
                        "inputs": list(n.inputs),
                        "outputs": list(n.outputs),
                        "attrs": dict(n.attrs),
                    }
                    for n in stage.graph.nodes
                ],
                "predicted_latency_us": 0.0,
                "trip_count": 1,
            }
            host_hooks.append(hook_desc)
            execution_order.append(hook_desc)
            continue

        stage.graph.validate()
        stage_dir = stages_root / _sanitize_id(stage.region_id)
        stage_dir.mkdir(parents=True, exist_ok=True)
        graph_path = stage_dir / f"{stage.graph.model_name}.atgraph.json"
        stage.graph.save(graph_path)

        sched = _schedule_stage_graph(
            stage.graph,
            spec,
            weight_format=weight_format,
            fidelity=fidelity,
        )

        if global_stage_contracts:
            sched.summary["stage_contracts"] = list(global_stage_contracts)

        step_tables_meta: Dict[str, Dict[str, Any]] = {}
        loop_verifier_specs: List[Dict[str, Any]] = []
        if is_loop:
            assert isinstance(reg, StaticLoopOp)
            for t_name, param_name in reg.step_input_tensors.items():
                if opt_graph.param_store is not None and opt_graph.param_store.contains(param_name):
                    ref = opt_graph.param_store.ref(param_name)
                    row_bytes = int(reg.step_stride_bytes) if reg.step_stride_bytes > 0 else max(
                        1, ref.nbytes // max(1, reg.trip_count)
                    )
                    total_tb = int(ref.nbytes)
                    t_shape = list(ref.shape)
                    t_dtype = ref.dtype
                else:
                    td = stage.graph.tensors[t_name]
                    row_bytes = int(reg.step_stride_bytes) if reg.step_stride_bytes > 0 else (td.numel() * 4)
                    total_tb = row_bytes * int(reg.trip_count)
                    t_shape = [int(reg.trip_count), *td.shape]
                    t_dtype = td.dtype.lower()

                alloc_tb = align_up(max(total_tb, dram_min_req), dram_align)
                ch = table_ch_cursor % n_ch
                table_ch_cursor += 1
                d_off = align_up(dram_ch_cursors[ch], dram_align)
                dram_ch_cursors[ch] = d_off + alloc_tb
                total_dram_bytes += alloc_tb
                step_tables_meta[t_name] = {
                    "param_name": param_name,
                    "shape": t_shape,
                    "dtype": t_dtype,
                    "step_stride_bytes": row_bytes,
                    "total_bytes": total_tb,
                    "allocated_dram_bytes": alloc_tb,
                    "dram_channel": ch,
                    "dram_offset": d_off,
                }

            loop_verifier_specs, global_barrier_seq = _build_static_loop_verifier_specs(
                reg,
                sched,
                state_slot_layout,
                step_tables_meta,
                spec,
                barrier_seq_start=global_barrier_seq,
            )
            sched.summary["static_loops"] = list(loop_verifier_specs)
        else:
            global_barrier_seq += max(1, len(sched.barriers))

        sched_path = stage_dir / f"{stage.graph.model_name}.atschedule.json"
        sched.save(sched_path)

        verdict: VerificationVerdict = verify_schedule(sched, spec, stage.graph, prefer_rust=True)
        if not verdict.accepted:
            all_verified = False

        # Stream ONLY this stage's required parameters from ParamStore and release immediately after emit.
        needed_params = _stage_needed_param_names(stage.graph)
        streamed_bytes = 0
        emitted: Dict[str, Path] = {}
        stage_params: Dict[str, np.ndarray] = {}
        try:
            if opt_graph.param_store is not None and needed_params:
                stage_params, streamed_bytes = _materialize_stage_params(
                    opt_graph.param_store, needed_params
                )
            elif needed_params and emit_binaries:
                raise ValueError(
                    f"Device stage {stage.region_id!r} requires params {needed_params!r} "
                    f"for emit_binaries=True but param_store is None"
                )
            if emit_binaries and verdict.accepted:
                emitted = emit_and_build_p150(sched, stage_params, spec, stage_dir)
        finally:
            stage_params.clear()
            del stage_params

        stage_dram_w = _stage_dram_weight_bytes(sched)
        total_dram_bytes += stage_dram_w

        pred_cycles = float(sched.summary["predicted_total_cycles"])
        pred_us = float(sched.summary["predicted_latency_us"])
        trip_count = int(reg.trip_count) if is_loop else 1
        total_predicted_us += pred_us * trip_count

        region_by_name = {r.name: r.addr for r in sched.l1_regions}
        in_addrs = {t: region_by_name[f"ssa_{t}"] for t in stage.graph.inputs if f"ssa_{t}" in region_by_name}
        out_addrs = {t: region_by_name[f"ssa_{t}"] for t in stage.graph.outputs if f"ssa_{t}" in region_by_name}

        art: Dict[str, Any] = {
            "region_id": stage.region_id,
            "name": stage.name,
            "domain": stage.domain,
            "execution_order": exec_idx,
            "schedule": sched,
            "verdict": verdict,
            "verified": verdict.accepted,
            "verifier_engine": verdict.engine,
            "graph_path": graph_path,
            "schedule_path": sched_path,
            "ttimg": emitted.get("ttimg"),
            "host_bin": emitted.get("host_bin"),
            "schedule_h": emitted.get("schedule_h"),
            "brisc_bin": emitted.get("brisc_bin"),
            "predicted_cycles": pred_cycles,
            "predicted_latency_us": pred_us,
            "dram_weight_bytes": stage_dram_w,
            "streamed_param_names": needed_params,
            "streamed_param_bytes": streamed_bytes,
            "input_l1_addrs": in_addrs,
            "output_l1_addrs": out_addrs,
            "state_bindings": [b.to_dict() for b in _effective_stage_capabilities(stage)],
            "is_loop_body": is_loop,
            "trip_count": trip_count,
            "loop_id": reg.loop_id if is_loop else None,
        }
        stage_artifacts[stage.region_id] = art

        exec_entry: Dict[str, Any] = {
            "execution_index": exec_idx,
            "kind": "STATIC_LOOP" if is_loop else "DEVICE_STAGE",
            "region_id": stage.region_id,
            "name": reg.name if is_loop else stage.name,
            "domain": stage.domain,
            "trip_count": trip_count,
            "inputs": [io.to_dict() for io in stage.inputs],
            "outputs": [io.to_dict() for io in stage.outputs],
            "state_bindings": art["state_bindings"],
            "input_l1_addrs": in_addrs,
            "output_l1_addrs": out_addrs,
            "predicted_cycles": pred_cycles,
            "predicted_latency_us": pred_us,
            "total_predicted_us": round(pred_us * trip_count, 4),
            "verified": verdict.accepted,
            "verifier_engine": verdict.engine,
            "graph_path": str(graph_path),
            "schedule_path": str(sched_path),
            "ttimg": str(emitted["ttimg"]) if "ttimg" in emitted else None,
            "host_bin": str(emitted["host_bin"]) if "host_bin" in emitted else None,
        }
        if is_loop:
            assert isinstance(reg, StaticLoopOp)
            exec_entry["loop_id"] = reg.loop_id
            loop_entry: Dict[str, Any] = {
                "loop_id": reg.loop_id,
                "name": reg.name,
                "body_region_id": stage.region_id,
                "trip_count": int(reg.trip_count),
                "carried_slots": list(reg.carried_slots),
                "ping_pong_slots": list(reg.ping_pong_slots),
                "step_tables": step_tables_meta,
                "unroll_hint": reg.unroll_hint,
                "licm_hoisted_ops": hoisted_by_loop.get(reg.loop_id, []),
                "pre_loop_region_id": pre_loop_by_loop.get(reg.loop_id),
                "verifier_loop_specs": loop_verifier_specs,
                "ir_verifier_dict": reg.to_verifier_dict(),
                "body_predicted_us": pred_us,
                "total_predicted_us": round(pred_us * trip_count, 4),
                "verified": verdict.accepted,
            }
            loop_manifests.append(loop_entry)
        execution_order.append(exec_entry)

    total_predicted_us = round(total_predicted_us, 4)
    manifest: Dict[str, Any] = {
        "manifest_version": "2.0",
        "model_name": opt_graph.model_name,
        "target_id": spec.target_id,
        "weight_format": weight_format,
        "fidelity": int(fidelity),
        "all_verified": all_verified,
        "total_predicted_us": total_predicted_us,
        "total_dram_bytes": int(total_dram_bytes),
        "inputs": [io.to_dict() for io in opt_graph.inputs],
        "outputs": [io.to_dict() for io in opt_graph.outputs],
        "state_slot_layout": state_slot_layout,
        "execution_order": execution_order,
        "loop_manifests": loop_manifests,
        "host_hooks": host_hooks,
    }

    manifest_path = out_dir / f"{opt_graph.model_name}.v2manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    runner_cpp: Optional[Path] = None
    if emit_binaries:
        runner_cpp = out_dir / f"{opt_graph.model_name}_e2e_runner.cpp"
        runner_cpp.write_text(
            _generate_multistage_e2e_runner_cpp(opt_graph.model_name, spec.target_id, manifest),
            encoding="utf-8",
        )

    return MultiStageCompileResult(
        model_name=opt_graph.model_name,
        target_id=spec.target_id,
        out_dir=out_dir,
        stage_artifacts=stage_artifacts,
        loop_manifests=loop_manifests,
        state_slot_layout=state_slot_layout,
        manifest_path=manifest_path,
        total_predicted_us=total_predicted_us,
        all_verified=all_verified,
        total_dram_bytes=int(total_dram_bytes),
        e2e_runner_cpp=runner_cpp,
        host_hooks=host_hooks,
        optimized_graph_v2=opt_graph,
    )


def _update_stage_slots(
    stage: StageRegion,
    stage_outputs: Dict[str, np.ndarray],
    slots: Dict[str, np.ndarray],
    graph_v2: ATGraphV2,
) -> None:
    """Apply WO / APPEND_SLICE / PING_PONG state slot updates after a stage executes."""
    caps = _effective_stage_capabilities(stage)
    for cap in caps:
        if cap.cap not in ("WO", "APPEND_SLICE", "PING_PONG"):
            continue
        sid = cap.slot_id
        if sid in stage_outputs:
            slots[sid] = np.array(stage_outputs[sid], copy=True)
        elif len(stage.graph.outputs) == 1:
            sole_out = stage_outputs[stage.graph.outputs[0]]
            slot_spec = graph_v2.state_slots.get(sid)
            if slot_spec is not None and sole_out.shape == tuple(slot_spec.shape):
                slots[sid] = np.array(sole_out, copy=True)


def run_multistage_numpy_reference(
    graph_v2: ATGraphV2,
    input_values: Dict[str, np.ndarray],
    initial_slots: Optional[Dict[str, np.ndarray]] = None,
    host_hooks: Optional[Dict[str, Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]]] = None,
    params_override: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Execute a multi-stage ``ATGraphV2`` end-to-end in NumPy FP32 for numerical validation.

    Executes ``StageRegion``s, ``StaticLoopOp``s (with step-table indexing and
    carried/ping-pong ``StateSlot`` updates), and optional host hooks for
    ``HOST_PRE`` / ``HOST_POST`` / ``HOST_FALLBACK`` regions.

    Returns:
        ``(outputs_dict, final_state_slots)`` mapping declared output names and
        ``StateSlot`` IDs to their resulting NumPy arrays.
    """
    errors = graph_v2.validate()
    if errors:
        raise ValueError("Invalid ATGraphV2:\n  " + "\n  ".join(errors))

    env: Dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in input_values.items()}
    slots: Dict[str, np.ndarray] = {}
    for sid, sspec in graph_v2.state_slots.items():
        if initial_slots is not None and sid in initial_slots:
            slots[sid] = np.array(initial_slots[sid], dtype=np.float32, copy=True)
        else:
            slots[sid] = np.zeros(tuple(sspec.shape), dtype=np.float32)

    hooks = host_hooks or {}

    def _resolve_params(graph: ATGraph) -> Dict[str, np.ndarray]:
        needed = _stage_needed_param_names(graph)
        if not needed:
            return {}
        if params_override is not None:
            return {k: params_override[k] for k in needed}
        p_map, _ = _materialize_stage_params(graph_v2.param_store, needed)
        return p_map

    for reg in graph_v2.regions:
        if isinstance(reg, StageRegion):
            if reg.region_id in hooks:
                hook_in = {
                    io.name: (env[io.name] if io.name in env else slots[io.name])
                    for io in reg.inputs
                }
                hook_out = hooks[reg.region_id](hook_in)
                for k, v in hook_out.items():
                    env[k] = np.array(v, copy=True)
                _update_stage_slots(reg, hook_out, slots, graph_v2)
                continue

            stage_params = _resolve_params(reg.graph)
            try:
                stage_in: Dict[str, np.ndarray] = {}
                for inp in reg.graph.inputs:
                    if inp in env:
                        stage_in[inp] = env[inp]
                    elif inp in slots:
                        stage_in[inp] = slots[inp]
                    else:
                        raise KeyError(f"Stage {reg.region_id!r} missing runtime input {inp!r}")
                stage_out = eval_at_graph_fp32_extended(reg.graph, stage_params, stage_in)
            finally:
                stage_params.clear()

            for k, v in stage_out.items():
                env[k] = np.array(v, copy=True)
            _update_stage_slots(reg, stage_out, slots, graph_v2)

        elif isinstance(reg, StaticLoopOp):
            body = reg.body
            body_params = _resolve_params(body.graph)
            step_tables: Dict[str, np.ndarray] = {}
            for t_name, p_name in reg.step_input_tensors.items():
                if params_override is not None and p_name in params_override:
                    step_tables[t_name] = np.asarray(params_override[p_name], dtype=np.float32)
                elif graph_v2.param_store is not None and graph_v2.param_store.contains(p_name):
                    step_tables[t_name] = graph_v2.param_store.materialize(p_name, dtype=np.float32)
                else:
                    raise KeyError(f"StaticLoopOp {reg.loop_id!r} missing step table param {p_name!r}")

            try:
                for step_idx in range(reg.trip_count):
                    step_in: Dict[str, np.ndarray] = {}
                    for inp in body.graph.inputs:
                        if inp in step_tables:
                            row = step_tables[inp][step_idx]
                            td = body.graph.tensors.get(inp)
                            if td is not None and row.shape != tuple(td.shape):
                                row = row.reshape(tuple(td.shape))
                            step_in[inp] = np.array(row, dtype=np.float32, copy=True)
                        elif inp in slots:
                            step_in[inp] = slots[inp]
                        elif inp in env:
                            step_in[inp] = env[inp]
                        else:
                            raise KeyError(
                                f"StaticLoopOp {reg.loop_id!r} step {step_idx} missing input {inp!r}"
                            )
                    step_out = eval_at_graph_fp32_extended(body.graph, body_params, step_in)
                    for k, v in step_out.items():
                        env[k] = np.array(v, copy=True)

                    # Update carried and ping-pong state slots for next iteration.
                    updated_slots = set()
                    for sid in list(reg.carried_slots) + list(reg.ping_pong_slots):
                        if sid in updated_slots:
                            continue
                        if sid in step_out:
                            slots[sid] = np.array(step_out[sid], copy=True)
                            updated_slots.add(sid)
                    if not updated_slots and len(reg.carried_slots) == 1 and len(body.graph.outputs) == 1:
                        sid = reg.carried_slots[0]
                        slots[sid] = np.array(step_out[body.graph.outputs[0]], copy=True)
                    else:
                        _update_stage_slots(body, step_out, slots, graph_v2)
            finally:
                body_params.clear()
                step_tables.clear()

    outputs: Dict[str, np.ndarray] = {}
    for io in graph_v2.outputs:
        if io.name in env:
            outputs[io.name] = env[io.name]
        elif io.name in slots:
            outputs[io.name] = slots[io.name]
        else:
            raise KeyError(f"ATGraphV2 output {io.name!r} was not produced during reference execution")
    return outputs, slots
