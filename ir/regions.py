# SPDX-License-Identifier: Apache-2.0
"""Stage 2 (v0.2): Multi-stage hierarchical AT-Graph v2 IR.

Extends v0.1 single-stage ``ATGraph`` with explicit multi-I/O descriptors
(``IOSpec``), persistent cross-stage / cross-frame memory slots
(``StateSlot``), separation-logic stage contracts (``SlotCapability``,
``StageContract``), stage regions (``StageRegion``), and compile-time bounded
loops (``StaticLoopOp``) while remaining 100% backward-compatible with v0.1
``ATGraph`` via ``ATGraphV2.from_v1()``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from ir.at_graph import ATGraph
from ir.param_store import ParamStore, shape_numel

VALID_IO_STORAGES = frozenset({"L1_SCRATCH", "L1_HANDOFF", "DRAM", "HOST"})
VALID_SLOT_STORAGES = frozenset({"L1_HANDOFF", "DRAM"})
VALID_CAPABILITIES = frozenset({"NONE", "RO", "WO", "APPEND_SLICE", "PING_PONG"})
VALID_DOMAINS = frozenset({"HOST_PRE", "DEVICE", "HOST_POST", "HOST_FALLBACK"})
VALID_UNROLL_HINTS = frozenset({"NONE", "FULL", "DOUBLE_BUFFER"})

CAP_TO_CODE: Dict[str, int] = {
    "NONE": 0,
    "RO": 1,
    "WO": 2,
    "APPEND_SLICE": 3,
    "PING_PONG": 4,
}

_TENSOR_DTYPE_BYTES: Dict[str, int] = {
    "fp32": 4,
    "f32": 4,
    "float32": 4,
    "fp64": 8,
    "f64": 8,
    "float64": 8,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "f16": 2,
    "float16": 2,
    "int8": 1,
    "i8": 1,
    "uint8": 1,
    "u8": 1,
    "int16": 2,
    "i16": 2,
    "int32": 4,
    "i32": 4,
    "int64": 8,
    "i64": 8,
    "bool": 1,
}

_TENSOR_DTYPE_CANON: Dict[str, str] = {
    "fp32": "fp32",
    "f32": "fp32",
    "float32": "fp32",
    "fp64": "fp64",
    "f64": "fp64",
    "float64": "fp64",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "float16": "fp16",
    "int8": "int8",
    "i8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "int16": "int16",
    "i16": "int16",
    "int32": "int32",
    "i32": "int32",
    "int64": "int64",
    "i64": "int64",
    "bool": "bool",
}


def normalize_tensor_dtype(dtype: str) -> str:
    """Normalize a tensor dtype string into lowercase canonical form."""
    key = dtype.strip().lower()
    return _TENSOR_DTYPE_CANON.get(key, key)


def tensor_dtype_itemsize(dtype: str) -> int:
    """Return element byte width for a tensor dtype string."""
    key = dtype.strip().lower()
    if key not in _TENSOR_DTYPE_BYTES:
        raise ValueError(f"Unsupported tensor dtype {dtype!r}")
    return _TENSOR_DTYPE_BYTES[key]


@dataclass
class IOSpec:
    """Static shape, dtype, layout, and residency metadata for a stage/graph I/O."""

    name: str
    shape: List[int]
    dtype: str = "fp32"
    layout: str = "ROW_MAJOR"
    storage: str = "L1_SCRATCH"

    def __post_init__(self) -> None:
        self.shape = [int(d) for d in self.shape]
        self.dtype = normalize_tensor_dtype(self.dtype)

    def numel(self) -> int:
        """Return total element count across all dimensions."""
        return shape_numel(self.shape)

    @property
    def nbytes(self) -> int:
        """Return byte size of this tensor."""
        return self.numel() * tensor_dtype_itemsize(self.dtype)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "storage": self.storage,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IOSpec":
        """Reconstruct an ``IOSpec`` from a serialized dictionary."""
        return cls(
            name=str(d["name"]),
            shape=[int(x) for x in d["shape"]],
            dtype=str(d.get("dtype", "fp32")),
            layout=str(d.get("layout", "ROW_MAJOR")),
            storage=str(d.get("storage", "L1_SCRATCH")),
        )


@dataclass
class StateSlot:
    """Persistent cross-stage or cross-frame memory slot (KV cache, BEV ring, ODE state).

    When ``capacity_bytes`` is left as ``0``, it is automatically computed from
    ``shape`` and ``dtype`` (doubled when ``ping_pong=True`` to account for
    double-buffered ping/pong storage).
    """

    slot_id: str
    shape: List[int]
    dtype: str = "bf16"
    storage: str = "L1_HANDOFF"
    capacity_bytes: int = 0
    append_axis: Optional[int] = None
    ping_pong: bool = False
    persistent_across_frames: bool = False

    def __post_init__(self) -> None:
        self.shape = [int(d) for d in self.shape]
        self.dtype = normalize_tensor_dtype(self.dtype)
        self.capacity_bytes = int(self.capacity_bytes)
        if self.capacity_bytes == 0:
            base_bytes = shape_numel(self.shape) * tensor_dtype_itemsize(self.dtype)
            self.capacity_bytes = base_bytes * (2 if self.ping_pong else 1)

    @property
    def logical_bytes(self) -> int:
        """Byte footprint of one logical state instance."""
        return shape_numel(self.shape) * tensor_dtype_itemsize(self.dtype)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "slot_id": self.slot_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "storage": self.storage,
            "capacity_bytes": self.capacity_bytes,
            "append_axis": self.append_axis,
            "ping_pong": self.ping_pong,
            "persistent_across_frames": self.persistent_across_frames,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StateSlot":
        """Reconstruct a ``StateSlot`` from a serialized dictionary."""
        return cls(
            slot_id=str(d["slot_id"]),
            shape=[int(x) for x in d["shape"]],
            dtype=str(d.get("dtype", "bf16")),
            storage=str(d.get("storage", "L1_HANDOFF")),
            capacity_bytes=int(d.get("capacity_bytes", 0)),
            append_axis=int(d["append_axis"]) if d.get("append_axis") is not None else None,
            ping_pong=bool(d.get("ping_pong", False)),
            persistent_across_frames=bool(d.get("persistent_across_frames", False)),
        )


@dataclass
class SlotCapability:
    """Separation-logic access capability for one ``StateSlot`` within a stage."""

    slot_id: str
    cap: str
    slice_offset_bytes: int = 0
    slice_len_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "slot_id": self.slot_id,
            "cap": self.cap,
            "slice_offset_bytes": int(self.slice_offset_bytes),
            "slice_len_bytes": int(self.slice_len_bytes),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SlotCapability":
        """Reconstruct a ``SlotCapability`` from a serialized dictionary."""
        return cls(
            slot_id=str(d["slot_id"]),
            cap=str(d["cap"]),
            slice_offset_bytes=int(d.get("slice_offset_bytes", 0)),
            slice_len_bytes=int(d.get("slice_len_bytes", 0)),
        )

    def to_verifier_dict(self) -> Dict[str, Any]:
        """Emit Stage 4 verifier JSON representation for separation-logic framing."""
        return {
            "slot_id": self.slot_id,
            "cap": self.cap,
            "cap_name": f"CAP_{self.cap}",
            "cap_code": CAP_TO_CODE.get(self.cap, 255),
            "slice_offset_bytes": int(self.slice_offset_bytes),
            "slice_len_bytes": int(self.slice_len_bytes),
        }


@dataclass
class StageContract:
    """Stage-level memory framing contract checked by Stage 4 ``at-verify-rs``."""

    stage_id: str
    capabilities: List[SlotCapability] = field(default_factory=list)
    l1_scratch_budget_bytes: int = 0
    max_dram_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "stage_id": self.stage_id,
            "capabilities": [c.to_dict() for c in self.capabilities],
            "l1_scratch_budget_bytes": int(self.l1_scratch_budget_bytes),
            "max_dram_bytes": int(self.max_dram_bytes),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StageContract":
        """Reconstruct a ``StageContract`` from a serialized dictionary."""
        return cls(
            stage_id=str(d["stage_id"]),
            capabilities=[SlotCapability.from_dict(c) for c in d.get("capabilities", [])],
            l1_scratch_budget_bytes=int(d.get("l1_scratch_budget_bytes", 0)),
            max_dram_bytes=int(d.get("max_dram_bytes", 0)),
        )

    def to_verifier_dict(self) -> Dict[str, Any]:
        """Emit Stage 4 verifier JSON matching ``at-verify-rs`` stage-framing conventions."""
        return {
            "stage_id": self.stage_id,
            "l1_scratch_budget_bytes": int(self.l1_scratch_budget_bytes),
            "max_dram_bytes": int(self.max_dram_bytes),
            "capabilities": [c.to_verifier_dict() for c in self.capabilities],
        }


@dataclass
class StageRegion:
    """Single-stage SSA subgraph region with explicit I/O, state bindings, and domain."""

    region_id: str
    name: str
    graph: ATGraph
    inputs: List[IOSpec]
    outputs: List[IOSpec]
    state_bindings: List[SlotCapability] = field(default_factory=list)
    contract: Optional[StageContract] = None
    domain: str = "DEVICE"
    execution_order: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "region_kind": "StageRegion",
            "region_id": self.region_id,
            "name": self.name,
            "graph": self.graph.to_dict(),
            "inputs": [io.to_dict() for io in self.inputs],
            "outputs": [io.to_dict() for io in self.outputs],
            "state_bindings": [b.to_dict() for b in self.state_bindings],
            "contract": self.contract.to_dict() if self.contract is not None else None,
            "domain": self.domain,
            "execution_order": int(self.execution_order),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StageRegion":
        """Reconstruct a ``StageRegion`` from a serialized dictionary."""
        return cls(
            region_id=str(d["region_id"]),
            name=str(d["name"]),
            graph=ATGraph.from_dict(d["graph"]),
            inputs=[IOSpec.from_dict(io) for io in d.get("inputs", [])],
            outputs=[IOSpec.from_dict(io) for io in d.get("outputs", [])],
            state_bindings=[SlotCapability.from_dict(b) for b in d.get("state_bindings", [])],
            contract=StageContract.from_dict(d["contract"]) if d.get("contract") is not None else None,
            domain=str(d.get("domain", "DEVICE")),
            execution_order=int(d.get("execution_order", 0)),
        )


@dataclass
class StaticLoopOp:
    """Compile-time bounded loop region (e.g. diffusion / flow-matching denoising steps)."""

    loop_id: str
    name: str
    trip_count: int
    body: StageRegion
    carried_slots: List[str] = field(default_factory=list)
    step_input_tensors: Dict[str, str] = field(default_factory=dict)
    step_stride_bytes: int = 0
    ping_pong_slots: List[str] = field(default_factory=list)
    unroll_hint: str = "NONE"

    def to_verifier_dict(self) -> Dict[str, Any]:
        """Emit Stage 4 verifier JSON for O(1) inductive static loop verification."""
        body_contract = (
            self.body.contract
            if self.body.contract is not None
            else StageContract(
                stage_id=self.body.region_id,
                capabilities=list(self.body.state_bindings),
            )
        )
        return {
            "loop_id": self.loop_id,
            "name": self.name,
            "trip_count": int(self.trip_count),
            "carried_slots": list(self.carried_slots),
            "ping_pong_slots": list(self.ping_pong_slots),
            "step_input_tensors": dict(self.step_input_tensors),
            "step_stride_bytes": int(self.step_stride_bytes),
            "unroll_hint": self.unroll_hint,
            "body_region_id": self.body.region_id,
            "body_contract": body_contract.to_verifier_dict(),
            "inductive_invariants": {
                "static_trip_count": self.trip_count > 0,
                "constant_body_footprint": True,
                "ping_pong_double_buffered": len(self.ping_pong_slots) > 0,
                "carried_slot_count": len(self.carried_slots),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "region_kind": "StaticLoopOp",
            "loop_id": self.loop_id,
            "name": self.name,
            "trip_count": int(self.trip_count),
            "body": self.body.to_dict(),
            "carried_slots": list(self.carried_slots),
            "step_input_tensors": dict(self.step_input_tensors),
            "step_stride_bytes": int(self.step_stride_bytes),
            "ping_pong_slots": list(self.ping_pong_slots),
            "unroll_hint": self.unroll_hint,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StaticLoopOp":
        """Reconstruct a ``StaticLoopOp`` from a serialized dictionary."""
        return cls(
            loop_id=str(d["loop_id"]),
            name=str(d["name"]),
            trip_count=int(d["trip_count"]),
            body=StageRegion.from_dict(d["body"]),
            carried_slots=list(d.get("carried_slots", [])),
            step_input_tensors=dict(d.get("step_input_tensors", {})),
            step_stride_bytes=int(d.get("step_stride_bytes", 0)),
            ping_pong_slots=list(d.get("ping_pong_slots", [])),
            unroll_hint=str(d.get("unroll_hint", "NONE")),
        )


RegionItem = Union[StageRegion, StaticLoopOp]


def _validate_inner_ssa(graph: ATGraph, prefix: str) -> List[str]:
    """Validate batch=1, tensor metadata completeness, and SSA ordering of an ATGraph."""
    errors: List[str] = []
    if graph.batch_size != 1:
        errors.append(f"{prefix}: ATGraph requires batch_size == 1, got {graph.batch_size}")
    defined: Set[str] = set(graph.inputs)
    for inp in graph.inputs:
        if inp not in graph.tensors:
            errors.append(f"{prefix}: Missing TensorDesc for graph input {inp!r}")
    for node in graph.nodes:
        for inp in node.inputs:
            if inp not in defined:
                errors.append(
                    f"{prefix}: Node {node.op_id!r} consumes undefined tensor {inp!r} (SSA violation)"
                )
        for out in node.outputs:
            if out in defined:
                errors.append(
                    f"{prefix}: Duplicate SSA definition of tensor {out!r} in node {node.op_id!r}"
                )
            if out not in graph.tensors:
                errors.append(
                    f"{prefix}: Missing TensorDesc for output {out!r} in node {node.op_id!r}"
                )
            defined.add(out)
    for out in graph.outputs:
        if out not in defined:
            errors.append(f"{prefix}: Graph output {out!r} is not produced by any node")
    return errors


@dataclass
class ATGraphV2:
    """Multi-stage hierarchical static batch=1 IR with persistent state and static loops."""

    model_name: str
    inputs: List[IOSpec]
    outputs: List[IOSpec]
    state_slots: Dict[str, StateSlot] = field(default_factory=dict)
    regions: List[RegionItem] = field(default_factory=list)
    param_store: Optional[ParamStore] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_v1(
        cls,
        graph: ATGraph,
        param_store: Optional[ParamStore] = None,
    ) -> "ATGraphV2":
        """Losslessly wrap a v0.1 ``ATGraph`` into a single-stage ``ATGraphV2``."""
        in_specs: List[IOSpec] = []
        for inp in graph.inputs:
            td = graph.tensors[inp]
            in_specs.append(
                IOSpec(
                    name=inp,
                    shape=list(td.shape),
                    dtype=normalize_tensor_dtype(td.dtype),
                    layout="ROW_MAJOR",
                    storage="L1_SCRATCH",
                )
            )
        out_specs: List[IOSpec] = []
        for out in graph.outputs:
            td = graph.tensors[out]
            out_specs.append(
                IOSpec(
                    name=out,
                    shape=list(td.shape),
                    dtype=normalize_tensor_dtype(td.dtype),
                    layout="ROW_MAJOR",
                    storage="L1_SCRATCH",
                )
            )
        stage = StageRegion(
            region_id="stage_0",
            name=graph.model_name,
            graph=graph,
            inputs=in_specs,
            outputs=out_specs,
            state_bindings=[],
            contract=StageContract(stage_id="stage_0", capabilities=[]),
            domain="DEVICE",
            execution_order=0,
        )
        meta = dict(graph.metadata)
        meta["wrapped_from_v1"] = True
        return cls(
            model_name=graph.model_name,
            inputs=list(in_specs),
            outputs=list(out_specs),
            state_slots={},
            regions=[stage],
            param_store=param_store,
            metadata=meta,
        )

    def _validate_capabilities(
        self,
        caps: List[SlotCapability],
        context: str,
        errors: List[str],
    ) -> None:
        for c in caps:
            if c.slot_id not in self.state_slots:
                errors.append(f"{context}: Capability references unknown state slot {c.slot_id!r}")
            if c.cap not in VALID_CAPABILITIES:
                errors.append(
                    f"{context}: Invalid capability {c.cap!r} for slot {c.slot_id!r}; "
                    f"expected one of {sorted(VALID_CAPABILITIES)}"
                )
            if c.slice_offset_bytes < 0 or c.slice_len_bytes < 0:
                errors.append(
                    f"{context}: Negative slice range ({c.slice_offset_bytes}, {c.slice_len_bytes}) "
                    f"for slot {c.slot_id!r}"
                )
            elif c.slot_id in self.state_slots and c.slice_len_bytes > 0:
                slot = self.state_slots[c.slot_id]
                if c.slice_offset_bytes + c.slice_len_bytes > slot.capacity_bytes:
                    errors.append(
                        f"{context}: Slice [{c.slice_offset_bytes}, +{c.slice_len_bytes}) exceeds "
                        f"slot {c.slot_id!r} capacity {slot.capacity_bytes}"
                    )

    def _validate_stage(
        self,
        stage: StageRegion,
        available: Set[str],
        extra_allowed_inputs: Set[str],
        errors: List[str],
    ) -> None:
        ctx = f"StageRegion({stage.region_id!r})"
        if stage.domain not in VALID_DOMAINS:
            errors.append(
                f"{ctx}: Invalid domain {stage.domain!r}; expected one of {sorted(VALID_DOMAINS)}"
            )
        if not stage.graph.nodes:
            errors.append(f"{ctx}: Stage graph must be non-empty")

        for io in stage.inputs:
            if io.storage not in VALID_IO_STORAGES:
                errors.append(f"{ctx}: Input {io.name!r} has invalid storage {io.storage!r}")
            if io.name not in available and io.name not in extra_allowed_inputs:
                errors.append(
                    f"{ctx}: Input tensor {io.name!r} is not produced by graph inputs or any prior region"
                )

        for io in stage.outputs:
            if io.storage not in VALID_IO_STORAGES:
                errors.append(f"{ctx}: Output {io.name!r} has invalid storage {io.storage!r}")

        self._validate_capabilities(stage.state_bindings, ctx, errors)
        if stage.contract is not None:
            if stage.contract.l1_scratch_budget_bytes < 0:
                errors.append(f"{ctx}: Negative l1_scratch_budget_bytes")
            if stage.contract.max_dram_bytes < 0:
                errors.append(f"{ctx}: Negative max_dram_bytes")
            self._validate_capabilities(stage.contract.capabilities, f"{ctx}.contract", errors)

        errors.extend(_validate_inner_ssa(stage.graph, ctx))

        declared_inputs = (
            {io.name for io in stage.inputs}
            | {b.slot_id for b in stage.state_bindings}
            | extra_allowed_inputs
        )
        for g_in in stage.graph.inputs:
            if g_in not in declared_inputs:
                errors.append(
                    f"{ctx}: Inner graph input {g_in!r} is not declared in stage inputs or bindings"
                )
        graph_defined = set(stage.graph.inputs) | set(stage.graph.outputs)
        for node in stage.graph.nodes:
            graph_defined.update(node.outputs)
        for io in stage.outputs:
            if io.name not in graph_defined:
                errors.append(f"{ctx}: Stage output {io.name!r} is not produced by inner graph")

        for io in stage.outputs:
            if io.name in available and io.name not in self.state_slots:
                errors.append(f"{ctx}: Duplicate inter-region SSA definition of tensor {io.name!r}")
            available.add(io.name)

    def validate(self) -> List[str]:
        """Validate region SSA dependencies, state slots, capabilities, loops, and non-emptiness.

        Returns an empty list when the graph is valid, or a list of human-readable
        error messages describing every detected violation.
        """
        errors: List[str] = []
        if not self.regions:
            errors.append("ATGraphV2 must contain at least one region")

        for io in self.inputs:
            if io.storage not in VALID_IO_STORAGES:
                errors.append(f"Graph input {io.name!r} has invalid storage {io.storage!r}")
        for io in self.outputs:
            if io.storage not in VALID_IO_STORAGES:
                errors.append(f"Graph output {io.name!r} has invalid storage {io.storage!r}")

        for key, slot in self.state_slots.items():
            if key != slot.slot_id:
                errors.append(f"StateSlot key {key!r} does not match slot_id {slot.slot_id!r}")
            if slot.storage not in VALID_SLOT_STORAGES:
                errors.append(
                    f"StateSlot {slot.slot_id!r} has invalid storage {slot.storage!r}; "
                    f"expected one of {sorted(VALID_SLOT_STORAGES)}"
                )
            if slot.capacity_bytes <= 0:
                errors.append(f"StateSlot {slot.slot_id!r} must have positive capacity_bytes")
            if slot.append_axis is not None:
                rank = len(slot.shape)
                if slot.append_axis < -rank or slot.append_axis >= rank:
                    errors.append(
                        f"StateSlot {slot.slot_id!r} append_axis {slot.append_axis} out of range for rank {rank}"
                    )

        seen_ids: Set[str] = set()
        available: Set[str] = {io.name for io in self.inputs}

        for reg in self.regions:
            if isinstance(reg, StageRegion):
                if reg.region_id in seen_ids:
                    errors.append(f"Duplicate region_id {reg.region_id!r}")
                seen_ids.add(reg.region_id)
                extra_allowed = {b.slot_id for b in reg.state_bindings if b.slot_id in self.state_slots}
                self._validate_stage(reg, available, extra_allowed, errors)
            elif isinstance(reg, StaticLoopOp):
                ctx = f"StaticLoopOp({reg.loop_id!r})"
                if reg.loop_id in seen_ids:
                    errors.append(f"Duplicate loop_id {reg.loop_id!r}")
                seen_ids.add(reg.loop_id)
                if reg.trip_count <= 0:
                    errors.append(f"{ctx}: trip_count must be > 0, got {reg.trip_count}")
                if reg.step_stride_bytes < 0:
                    errors.append(f"{ctx}: step_stride_bytes must be >= 0, got {reg.step_stride_bytes}")
                if reg.unroll_hint not in VALID_UNROLL_HINTS:
                    errors.append(
                        f"{ctx}: Invalid unroll_hint {reg.unroll_hint!r}; "
                        f"expected one of {sorted(VALID_UNROLL_HINTS)}"
                    )
                for sid in reg.carried_slots:
                    if sid not in self.state_slots:
                        errors.append(f"{ctx}: carried_slot {sid!r} does not exist in state_slots")
                for sid in reg.ping_pong_slots:
                    if sid not in self.state_slots:
                        errors.append(f"{ctx}: ping_pong_slot {sid!r} does not exist in state_slots")
                if self.param_store is not None:
                    for tname, pname in reg.step_input_tensors.items():
                        if not self.param_store.contains(pname):
                            errors.append(
                                f"{ctx}: step_input_tensors[{tname!r}] references missing param {pname!r}"
                            )
                extra_allowed = (
                    set(reg.carried_slots)
                    | set(reg.ping_pong_slots)
                    | set(reg.step_input_tensors.keys())
                    | {b.slot_id for b in reg.body.state_bindings if b.slot_id in self.state_slots}
                )
                self._validate_stage(reg.body, available, extra_allowed, errors)
            else:
                errors.append(f"Unknown region object of type {type(reg).__name__!r}")

        for out in self.outputs:
            if out.name not in available and out.name not in self.state_slots:
                errors.append(f"Graph output {out.name!r} is not produced by any region")

        return errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this ``ATGraphV2`` and optional ``ParamStore`` manifest to JSON dict."""
        return {
            "ir_version": "2.0",
            "model_name": self.model_name,
            "inputs": [io.to_dict() for io in self.inputs],
            "outputs": [io.to_dict() for io in self.outputs],
            "state_slots": {k: v.to_dict() for k, v in self.state_slots.items()},
            "regions": [r.to_dict() for r in self.regions],
            "param_store_manifest": (
                self.param_store.to_manifest() if self.param_store is not None else None
            ),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ATGraphV2":
        """Reconstruct an ``ATGraphV2`` from a serialized dictionary."""
        regions: List[RegionItem] = []
        for r in d.get("regions", []):
            kind = r.get("region_kind")
            if kind == "StageRegion":
                regions.append(StageRegion.from_dict(r))
            elif kind == "StaticLoopOp":
                regions.append(StaticLoopOp.from_dict(r))
            else:
                raise ValueError(f"Unknown region_kind {kind!r} in ATGraphV2")

        manifest = d.get("param_store_manifest")
        store = ParamStore.from_manifest(manifest) if manifest is not None else None
        return cls(
            model_name=str(d["model_name"]),
            inputs=[IOSpec.from_dict(io) for io in d.get("inputs", [])],
            outputs=[IOSpec.from_dict(io) for io in d.get("outputs", [])],
            state_slots={k: StateSlot.from_dict(v) for k, v in d.get("state_slots", {}).items()},
            regions=regions,
            param_store=store,
            metadata=dict(d.get("metadata", {})),
        )

    def save(self, path: Path) -> None:
        """Write the ``ATGraphV2`` (including ParamStore manifest) as formatted JSON."""
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ATGraphV2":
        """Load an ``ATGraphV2`` from a JSON file."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def summary(self) -> Dict[str, Any]:
        """Return aggregate stage, loop, static op, state-slot, and parameter byte statistics."""
        total_stages = 0
        loop_count = 0
        total_static_ops = 0
        total_unrolled_ops = 0
        for reg in self.regions:
            if isinstance(reg, StageRegion):
                total_stages += 1
                n_ops = len(reg.graph.nodes)
                total_static_ops += n_ops
                total_unrolled_ops += n_ops
            elif isinstance(reg, StaticLoopOp):
                total_stages += 1
                loop_count += 1
                n_ops = len(reg.body.graph.nodes)
                total_static_ops += n_ops
                total_unrolled_ops += n_ops * max(0, reg.trip_count)
        state_slot_bytes = sum(s.capacity_bytes for s in self.state_slots.values())
        param_store_bytes = self.param_store.total_bytes() if self.param_store is not None else 0
        return {
            "model_name": self.model_name,
            "total_stages": total_stages,
            "loop_count": loop_count,
            "total_static_ops": total_static_ops,
            "total_unrolled_ops": total_unrolled_ops,
            "state_slot_bytes": state_slot_bytes,
            "param_store_bytes": param_store_bytes,
        }
