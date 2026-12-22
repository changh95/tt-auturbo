# SPDX-License-Identifier: Apache-2.0
"""Compile-time static loop optimizations for AT-Graph v2 ``StaticLoopOp`` regions.

Provides two exact compile-time passes:
  1. ``hoist_loop_invariants``: SSA dataflow Loop-Invariant Code Motion (LICM)
     that hoists projections and pure computations independent of loop-carried
     state and step indices into a preceding ``StageRegion`` (e.g., cross-attention
     K/V projections in multi-step VLA denoising loops).
  2. ``fold_loop_step_conditioning``: partial evaluation of step-index-only
     conditioning functions (e.g., sinusoidal timestep embeddings / AdaRMS MLP)
     across ``0..trip_count-1`` into a contiguous ``ParamStore`` lookup table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

import numpy as np

from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.param_store import ParamStore
from ir.regions import (
    IOSpec,
    SlotCapability,
    StageContract,
    StageRegion,
    StaticLoopOp,
    normalize_tensor_dtype,
)

SIDE_EFFECT_OPS = frozenset({
    "StateWrite",
    "StateAppend",
    "KVAppend",
    "ScatterUpdate",
})

_MUTABLE_CAPS = frozenset({"WO", "APPEND_SLICE", "PING_PONG"})


@dataclass
class LoopOptResult:
    """Output of compile-time static loop optimization."""

    pre_loop_stage: Optional[StageRegion]
    optimized_loop: StaticLoopOp
    hoisted_op_ids: List[str] = field(default_factory=list)
    folded_tables: List[str] = field(default_factory=list)


def _clone_node(n: OpNode) -> OpNode:
    return OpNode(
        op_id=n.op_id,
        op_type=n.op_type,
        inputs=list(n.inputs),
        outputs=list(n.outputs),
        attrs=dict(n.attrs),
        params=dict(n.params),
        precision_hint=n.precision_hint,
    )


def _clone_tensor_desc(td: TensorDesc) -> TensorDesc:
    return TensorDesc(name=td.name, shape=list(td.shape), dtype=td.dtype)


def _clone_io_spec(io: IOSpec) -> IOSpec:
    return IOSpec(
        name=io.name,
        shape=list(io.shape),
        dtype=io.dtype,
        layout=io.layout,
        storage=io.storage,
    )


def _clone_cap(cap: SlotCapability) -> SlotCapability:
    return SlotCapability(
        slot_id=cap.slot_id,
        cap=cap.cap,
        slice_offset_bytes=cap.slice_offset_bytes,
        slice_len_bytes=cap.slice_len_bytes,
    )


def _clone_contract(contract: Optional[StageContract]) -> Optional[StageContract]:
    if contract is None:
        return None
    return StageContract(
        stage_id=contract.stage_id,
        capabilities=[_clone_cap(c) for c in contract.capabilities],
        l1_scratch_budget_bytes=contract.l1_scratch_budget_bytes,
        max_dram_bytes=contract.max_dram_bytes,
    )


def _clone_stage(stage: StageRegion) -> StageRegion:
    g = stage.graph
    cloned_graph = ATGraph(
        model_name=g.model_name,
        batch_size=g.batch_size,
        inputs=list(g.inputs),
        outputs=list(g.outputs),
        tensors={k: _clone_tensor_desc(v) for k, v in g.tensors.items()},
        nodes=[_clone_node(n) for n in g.nodes],
        folded_transforms=list(g.folded_transforms),
        metadata=dict(g.metadata),
    )
    return StageRegion(
        region_id=stage.region_id,
        name=stage.name,
        graph=cloned_graph,
        inputs=[_clone_io_spec(io) for io in stage.inputs],
        outputs=[_clone_io_spec(io) for io in stage.outputs],
        state_bindings=[_clone_cap(b) for b in stage.state_bindings],
        contract=_clone_contract(stage.contract),
        domain=stage.domain,
        execution_order=stage.execution_order,
    )


def _clone_loop(loop: StaticLoopOp) -> StaticLoopOp:
    return StaticLoopOp(
        loop_id=loop.loop_id,
        name=loop.name,
        trip_count=loop.trip_count,
        body=_clone_stage(loop.body),
        carried_slots=list(loop.carried_slots),
        step_input_tensors=dict(loop.step_input_tensors),
        step_stride_bytes=loop.step_stride_bytes,
        ping_pong_slots=list(loop.ping_pong_slots),
        unroll_hint=loop.unroll_hint,
    )


def _io_spec_for_tensor(
    name: str,
    existing_map: Dict[str, IOSpec],
    tensors: Dict[str, TensorDesc],
    default_storage: str,
) -> IOSpec:
    if name in existing_map:
        return _clone_io_spec(existing_map[name])
    td = tensors[name]
    return IOSpec(
        name=name,
        shape=list(td.shape),
        dtype=normalize_tensor_dtype(td.dtype),
        layout="ROW_MAJOR",
        storage=default_storage,
    )


def hoist_loop_invariants(
    loop: StaticLoopOp,
    invariant_tensors: Optional[Set[str]] = None,
) -> LoopOptResult:
    """Hoist loop-invariant SSA ops out of ``loop.body`` into a preceding ``StageRegion``.

    An op is hoisted iff (a) every input is loop-invariant (neither a carried
    state tensor, a step-varying input, nor an output of a loop-variant op) and
    (b) it has no side effects and does not write a loop-carried state slot.
    """
    body = loop.body
    graph = body.graph
    existing_tables = list(loop.step_input_tensors.values())

    mutable_slots: Set[str] = (
        set(loop.carried_slots)
        | set(loop.ping_pong_slots)
        | {b.slot_id for b in body.state_bindings if b.cap in _MUTABLE_CAPS}
    )
    forced_variant: Set[str] = mutable_slots | set(loop.step_input_tensors.keys())

    if invariant_tensors is not None:
        inv_values: Set[str] = {t for t in invariant_tensors if t not in forced_variant}
    else:
        inv_values = {t for t in graph.inputs if t not in forced_variant}

    hoisted_candidates: List[OpNode] = []
    remaining_nodes: List[OpNode] = []

    for node in graph.nodes:
        has_side_effect = (
            node.op_type in SIDE_EFFECT_OPS
            or bool(node.attrs.get("side_effect", False))
            or bool(node.attrs.get("step_dependent", False))
            or any(out in mutable_slots for out in node.outputs)
        )
        all_inputs_inv = all(inp in inv_values for inp in node.inputs)
        if (not has_side_effect) and all_inputs_inv:
            hoisted_candidates.append(_clone_node(node))
            inv_values.update(node.outputs)
        else:
            remaining_nodes.append(_clone_node(node))

    if not hoisted_candidates:
        return LoopOptResult(
            pre_loop_stage=None,
            optimized_loop=_clone_loop(loop),
            hoisted_op_ids=[],
            folded_tables=existing_tables,
        )

    remaining_consumed: Set[str] = {inp for n in remaining_nodes for inp in n.inputs}
    body_outputs_set: Set[str] = set(graph.outputs)

    # Identify hoisted tensors crossing into the remaining loop body or loop outputs.
    hoisted_exported: List[str] = []
    hoisted_exported_set: Set[str] = set()
    for n in hoisted_candidates:
        for out in n.outputs:
            if (out in remaining_consumed or out in body_outputs_set) and out not in hoisted_exported_set:
                hoisted_exported.append(out)
                hoisted_exported_set.add(out)

    # Keep only hoisted ops reachable backward from hoisted_exported.
    prod_of: Dict[str, OpNode] = {out: n for n in hoisted_candidates for out in n.outputs}
    live_hoist_ids: Set[str] = set()
    stack = list(hoisted_exported)
    while stack:
        t = stack.pop()
        prod = prod_of.get(t)
        if prod is not None and prod.op_id not in live_hoist_ids:
            live_hoist_ids.add(prod.op_id)
            stack.extend(prod.inputs)

    live_hoisted: List[OpNode] = [n for n in hoisted_candidates if n.op_id in live_hoist_ids]
    if not live_hoisted:
        return LoopOptResult(
            pre_loop_stage=None,
            optimized_loop=_clone_loop(loop),
            hoisted_op_ids=[],
            folded_tables=existing_tables,
        )

    existing_in_specs: Dict[str, IOSpec] = {io.name: io for io in body.inputs}

    # Build pre_loop_stage carrying hoisted ops in original SSA topological order.
    pre_consumed: Set[str] = {inp for n in live_hoisted for inp in n.inputs}
    pre_inputs: List[str] = [inp for inp in graph.inputs if inp in pre_consumed]
    pre_tensor_names: Set[str] = set(pre_inputs) | set(hoisted_exported)
    for n in live_hoisted:
        pre_tensor_names.update(n.inputs)
        pre_tensor_names.update(n.outputs)
    pre_tensors: Dict[str, TensorDesc] = {
        k: _clone_tensor_desc(graph.tensors[k]) for k in pre_tensor_names if k in graph.tensors
    }
    pre_graph = ATGraph(
        model_name=f"{graph.model_name}_pre_loop",
        batch_size=graph.batch_size,
        inputs=pre_inputs,
        outputs=list(hoisted_exported),
        tensors=pre_tensors,
        nodes=live_hoisted,
        folded_transforms=list(graph.folded_transforms) + [f"licm_hoisted:{len(live_hoisted)}_ops"],
        metadata=dict(graph.metadata),
    )
    pre_in_specs = [
        _io_spec_for_tensor(name, existing_in_specs, graph.tensors, default_storage="L1_SCRATCH")
        for name in pre_inputs
    ]
    pre_out_specs = [
        _io_spec_for_tensor(name, {}, graph.tensors, default_storage="L1_HANDOFF")
        for name in hoisted_exported
    ]
    pre_bindings = [
        _clone_cap(b)
        for b in body.state_bindings
        if b.cap == "RO" and b.slot_id in pre_consumed
    ]
    pre_region_id = f"{loop.loop_id}_pre_loop"
    pre_loop_stage = StageRegion(
        region_id=pre_region_id,
        name=f"{loop.name}_pre_loop",
        graph=pre_graph,
        inputs=pre_in_specs,
        outputs=pre_out_specs,
        state_bindings=pre_bindings,
        contract=StageContract(stage_id=pre_region_id, capabilities=[_clone_cap(b) for b in pre_bindings]),
        domain=body.domain,
        execution_order=body.execution_order,
    )

    # Rebuild optimized loop body consuming hoisted_exported as loop-invariant inputs.
    kept_orig_inputs: List[str] = [
        inp for inp in graph.inputs if inp in remaining_consumed or inp in body_outputs_set
    ]
    new_body_inputs: List[str] = list(kept_orig_inputs)
    for h_out in hoisted_exported:
        if h_out not in new_body_inputs:
            new_body_inputs.append(h_out)

    new_body_tensor_names: Set[str] = set(new_body_inputs) | set(graph.outputs)
    for n in remaining_nodes:
        new_body_tensor_names.update(n.inputs)
        new_body_tensor_names.update(n.outputs)
    new_body_tensors: Dict[str, TensorDesc] = {
        k: _clone_tensor_desc(graph.tensors[k]) for k in new_body_tensor_names if k in graph.tensors
    }
    new_body_graph = ATGraph(
        model_name=graph.model_name,
        batch_size=graph.batch_size,
        inputs=new_body_inputs,
        outputs=list(graph.outputs),
        tensors=new_body_tensors,
        nodes=remaining_nodes,
        folded_transforms=list(graph.folded_transforms) + [f"licm_removed:{len(live_hoisted)}_ops"],
        metadata=dict(graph.metadata),
    )

    new_body_in_specs: List[IOSpec] = []
    for name in new_body_inputs:
        if name in hoisted_exported_set:
            new_body_in_specs.append(
                _io_spec_for_tensor(name, {}, graph.tensors, default_storage="L1_HANDOFF")
            )
        else:
            new_body_in_specs.append(
                _io_spec_for_tensor(name, existing_in_specs, graph.tensors, default_storage="L1_SCRATCH")
            )

    new_body = StageRegion(
        region_id=body.region_id,
        name=body.name,
        graph=new_body_graph,
        inputs=new_body_in_specs,
        outputs=[_clone_io_spec(io) for io in body.outputs],
        state_bindings=[_clone_cap(b) for b in body.state_bindings],
        contract=_clone_contract(body.contract),
        domain=body.domain,
        execution_order=body.execution_order + 1,
    )
    optimized_loop = StaticLoopOp(
        loop_id=loop.loop_id,
        name=loop.name,
        trip_count=loop.trip_count,
        body=new_body,
        carried_slots=list(loop.carried_slots),
        step_input_tensors=dict(loop.step_input_tensors),
        step_stride_bytes=loop.step_stride_bytes,
        ping_pong_slots=list(loop.ping_pong_slots),
        unroll_hint=loop.unroll_hint,
    )
    return LoopOptResult(
        pre_loop_stage=pre_loop_stage,
        optimized_loop=optimized_loop,
        hoisted_op_ids=[n.op_id for n in live_hoisted],
        folded_tables=existing_tables,
    )


def fold_loop_step_conditioning(
    loop: StaticLoopOp,
    store: ParamStore,
    step_fn: Callable[[int], np.ndarray],
    table_name: str,
    input_tensor_name: str,
    dtype: np.dtype = np.float32,
) -> StaticLoopOp:
    """Precompute a ``[trip_count, ...]`` step-conditioning table at compile time.

    Evaluates ``step_fn(step_idx)`` for ``step_idx in range(loop.trip_count)``,
    registers the stacked contiguous table into ``store`` under ``table_name``,
    and returns an updated ``StaticLoopOp`` with ``step_input_tensors`` and exact
    ``step_stride_bytes`` bound for zero-compute runtime lookup.
    """
    if loop.trip_count <= 0:
        raise ValueError(
            f"Cannot fold step conditioning for loop {loop.loop_id!r} with trip_count={loop.trip_count}"
        )

    rows: List[np.ndarray] = []
    expected_shape: Optional[tuple] = None
    np_dtype = np.dtype(dtype)
    for step_idx in range(loop.trip_count):
        val = np.asarray(step_fn(step_idx), dtype=np_dtype)
        if expected_shape is None:
            expected_shape = val.shape
        elif val.shape != expected_shape:
            raise ValueError(
                f"step_fn({step_idx}) returned shape {val.shape} != expected {expected_shape}"
            )
        rows.append(val)

    table = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np_dtype)
    store.register_array(table_name, table)
    stride_bytes = int(table[0].nbytes)

    opt_loop = _clone_loop(loop)
    opt_loop.step_input_tensors[input_tensor_name] = table_name
    opt_loop.step_stride_bytes = stride_bytes

    strides_meta = dict(opt_loop.body.graph.metadata.get("step_table_strides", {}))
    strides_meta[input_tensor_name] = stride_bytes
    opt_loop.body.graph.metadata["step_table_strides"] = strides_meta

    if input_tensor_name in opt_loop.body.graph.inputs:
        existing_names = {io.name for io in opt_loop.body.inputs}
        if input_tensor_name not in existing_names:
            td = opt_loop.body.graph.tensors.get(input_tensor_name)
            shape = list(td.shape) if td is not None else list(expected_shape or ())
            dt_str = normalize_tensor_dtype(td.dtype) if td is not None else normalize_tensor_dtype(np_dtype.name)
            opt_loop.body.inputs.append(
                IOSpec(
                    name=input_tensor_name,
                    shape=shape,
                    dtype=dt_str,
                    layout="ROW_MAJOR",
                    storage="L1_HANDOFF",
                )
            )
    return opt_loop
