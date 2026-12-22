# SPDX-License-Identifier: Apache-2.0
"""Host/Device boundary partitioner and PCIe gap analyzer for AT-Graph v2.

Topologically partitions an arbitrary static-shape op DAG into maximal
``HOST_PRE`` prefix, ``DEVICE`` core stage(s), and ``HOST_POST`` suffix
regions while flagging any mid-graph unsupported ops (``HOST_FALLBACK``) that
would introduce host roundtrips, with exact PCIe H2D/D2H byte accounting.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

from ir.at_graph import ATGraph, OpNode, SUPPORTED_OPS as AT_SUPPORTED_OPS, TensorDesc
from ir.param_store import shape_numel
from ir.regions import (
    ATGraphV2,
    IOSpec,
    StageContract,
    StageRegion,
    normalize_tensor_dtype,
    tensor_dtype_itemsize,
)

V1_DEVICE_OPS: FrozenSet[str] = frozenset({
    "Linear",
    "MatMul",
    "BatchMatMul",
    "BatchedMatMul",
    "Conv2d",
    "BatchNorm2d",
    "Im2Col",
    "LayerNorm",
    "RMSNorm",
    "AdaRMSNorm",
    "ScaledDotProductAttn",
    "RoPE",
    "Add",
    "Sub",
    "Mul",
    "GELU",
    "SiLU",
    "ReLU",
    "LeakyReLU",
    "HardSwish",
    "Sigmoid",
    "Abs",
    "Neg",
    "Clamp",
    "Scale",
    "AddConst",
    "GeGLU",
    "SwiGLU",
    "Softmax",
    "ReduceSum",
    "ReduceMax",
    "Reshape",
    "Transpose",
    "Concat",
    "Slice",
    "Pad",
    "ScatterMax",
})

PLANNED_V4_DEVICE_OPS: FrozenSet[str] = frozenset({
    "DepthwiseConv2d",
    "GroupNorm",
    "Pool2d",
    "MaxPool2d",
    "AvgPool2d",
    "Resize",
    "Upsample",
    "GridSample",
    "Gather",
    "Embedding",
    "ScatterReduce",
    "ScatterMean",
    "DCNv2",
    "MSDeformAttn",
    "QKNorm",
    "MRoPE",
    "CrossAttn",
    "TopK",
})

SUPPORTED_DEVICE_OPS: FrozenSet[str] = frozenset(AT_SUPPORTED_OPS) | V1_DEVICE_OPS | PLANNED_V4_DEVICE_OPS


@dataclass
class OpGap:
    """Single unsupported operator record with suggested execution domain and byte cost."""

    op_id: str
    op_type: str
    reason: str
    suggested_domain: str
    tensor_bytes: int


@dataclass
class GapReport:
    """Summary of host/device partitioning coverage, unsupported op gaps, and PCIe traffic."""

    total_ops: int
    device_ops: int
    host_pre_ops: int
    host_post_ops: int
    unsupported_mid_ops: int
    pcie_h2d_bytes: int
    pcie_d2h_bytes: int
    gaps: List[OpGap] = field(default_factory=list)
    fully_on_device: bool = False

    def summary(self) -> str:
        """Format a concise multi-line human-readable partition and gap report."""
        status = "FULLY_ON_DEVICE" if self.fully_on_device else "PARTITIONED"
        lines = [
            f"[Host/Device Partition] {status} | total={self.total_ops} "
            f"device={self.device_ops} host_pre={self.host_pre_ops} "
            f"host_post={self.host_post_ops} mid_gaps={self.unsupported_mid_ops} | "
            f"PCIe H2D={self.pcie_h2d_bytes} B, D2H={self.pcie_d2h_bytes} B"
        ]
        for g in self.gaps:
            lines.append(
                f"  [{g.suggested_domain}] {g.op_id} ({g.op_type}): {g.reason} "
                f"[tensor_bytes={g.tensor_bytes}]"
            )
        return "\n".join(lines)


@dataclass
class PartitionResult:
    """Combined output of ``partition_host_device`` containing the IR and gap report."""

    graph_v2: ATGraphV2
    gap_report: GapReport


def _coerce_node(raw: Union[Dict[str, Any], OpNode]) -> OpNode:
    if isinstance(raw, OpNode):
        return OpNode(
            op_id=raw.op_id,
            op_type=raw.op_type,
            inputs=list(raw.inputs),
            outputs=list(raw.outputs),
            attrs=dict(raw.attrs),
            params=dict(raw.params),
            precision_hint=raw.precision_hint,
        )
    return OpNode(
        op_id=str(raw["op_id"]),
        op_type=str(raw["op_type"]),
        inputs=list(raw.get("inputs", [])),
        outputs=list(raw.get("outputs", [])),
        attrs=dict(raw.get("attrs", {})),
        params=dict(raw.get("params", {})),
        precision_hint=raw.get("precision_hint"),
    )


def _coerce_tensor(name: str, raw: Union[Dict[str, Any], TensorDesc]) -> TensorDesc:
    if isinstance(raw, TensorDesc):
        return TensorDesc(name=raw.name, shape=list(raw.shape), dtype=raw.dtype)
    return TensorDesc(
        name=str(raw.get("name", name)),
        shape=[int(d) for d in raw["shape"]],
        dtype=str(raw.get("dtype", "FP32")),
    )


def _tensor_nbytes(td: TensorDesc) -> int:
    return shape_numel(td.shape) * tensor_dtype_itemsize(td.dtype)


def _toposort_nodes(nodes: List[OpNode]) -> Tuple[List[int], Dict[int, Set[int]], Dict[int, Set[int]]]:
    """Return topological order of node indices plus predecessor/successor maps."""
    n_count = len(nodes)
    producer_of: Dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.outputs:
            if out in producer_of:
                raise ValueError(f"Duplicate SSA definition of tensor {out!r} in node {node.op_id!r}")
            producer_of[out] = idx

    preds: Dict[int, Set[int]] = {i: set() for i in range(n_count)}
    succs: Dict[int, Set[int]] = {i: set() for i in range(n_count)}
    for idx, node in enumerate(nodes):
        for inp in node.inputs:
            p = producer_of.get(inp)
            if p is not None:
                preds[idx].add(p)
                succs[p].add(idx)

    in_deg = {i: len(preds[i]) for i in range(n_count)}
    heap = [i for i in range(n_count) if in_deg[i] == 0]
    heapq.heapify(heap)
    order: List[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in sorted(succs[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, v)

    if len(order) != n_count:
        raise ValueError("Cycle detected in operator DAG during host/device partitioning")
    return order, preds, succs


def partition_host_device(
    nodes: Sequence[Union[Dict[str, Any], OpNode]],
    tensors: Dict[str, Union[Dict[str, Any], TensorDesc]],
    inputs: List[str],
    outputs: List[str],
    model_name: str = "model",
    supported_ops: Optional[AbstractSet[str]] = None,
) -> PartitionResult:
    """Partition an op DAG into maximal ``HOST_PRE``, ``DEVICE``, and ``HOST_POST`` stages.

    Unsupported ops strictly between device ops are placed into ``HOST_FALLBACK``
    stages using minimum-transition alternating topological strata and reported
    in ``GapReport.gaps`` with exact PCIe transfer byte costs.
    """
    allowed_ops: AbstractSet[str] = SUPPORTED_DEVICE_OPS if supported_ops is None else supported_ops
    coerced_nodes = [_coerce_node(n) for n in nodes]
    coerced_tensors: Dict[str, TensorDesc] = {
        name: _coerce_tensor(name, meta) for name, meta in tensors.items()
    }

    graph_in_specs = [
        IOSpec(
            name=name,
            shape=list(coerced_tensors[name].shape),
            dtype=normalize_tensor_dtype(coerced_tensors[name].dtype),
            layout="ROW_MAJOR",
            storage="HOST",
        )
        for name in inputs
    ]
    graph_out_specs = [
        IOSpec(
            name=name,
            shape=list(coerced_tensors[name].shape),
            dtype=normalize_tensor_dtype(coerced_tensors[name].dtype),
            layout="ROW_MAJOR",
            storage="HOST",
        )
        for name in outputs
    ]

    if not coerced_nodes:
        empty_v2 = ATGraphV2(
            model_name=model_name,
            inputs=graph_in_specs,
            outputs=graph_out_specs,
            state_slots={},
            regions=[],
        )
        empty_report = GapReport(
            total_ops=0,
            device_ops=0,
            host_pre_ops=0,
            host_post_ops=0,
            unsupported_mid_ops=0,
            pcie_h2d_bytes=0,
            pcie_d2h_bytes=0,
            gaps=[],
            fully_on_device=True,
        )
        return PartitionResult(graph_v2=empty_v2, gap_report=empty_report)

    topo_order, preds, succs = _toposort_nodes(coerced_nodes)
    is_dev: Dict[int, bool] = {
        idx: (coerced_nodes[idx].op_type in allowed_ops) for idx in topo_order
    }

    # Forward reachability from supported device ops.
    has_dev_ancestor: Dict[int, bool] = {}
    for u in topo_order:
        has_dev_ancestor[u] = any(is_dev[p] or has_dev_ancestor[p] for p in preds[u])

    # Backward reachability to supported device ops.
    has_dev_descendant: Dict[int, bool] = {}
    for u in reversed(topo_order):
        has_dev_descendant[u] = any(is_dev[s] or has_dev_descendant[s] for s in succs[u])

    node_domain: Dict[int, str] = {}
    for u in topo_order:
        if is_dev[u]:
            node_domain[u] = "DEVICE"
        elif not has_dev_ancestor[u]:
            node_domain[u] = "HOST_PRE"
        elif not has_dev_descendant[u]:
            node_domain[u] = "HOST_POST"
        else:
            node_domain[u] = "HOST_FALLBACK"

    # Assign alternating topological strata:
    #   0: HOST_PRE
    #   odd >= 1: DEVICE
    #   even >= 2: HOST_FALLBACK
    #   max_mid + 1: HOST_POST
    stratum: Dict[int, int] = {}
    max_mid_stratum = 0
    for u in topo_order:
        dom = node_domain[u]
        if dom == "HOST_PRE":
            stratum[u] = 0
        elif dom in ("DEVICE", "HOST_FALLBACK"):
            mid_preds = [p for p in preds[u] if node_domain[p] in ("DEVICE", "HOST_FALLBACK")]
            max_p = max((stratum[p] for p in mid_preds), default=0)
            if dom == "DEVICE":
                st = max_p if (max_p >= 1 and max_p % 2 == 1) else max_p + 1
            else:
                st = max_p if (max_p >= 2 and max_p % 2 == 0) else max(2, max_p + 1)
            stratum[u] = st
            if st > max_mid_stratum:
                max_mid_stratum = st

    post_stratum = max_mid_stratum + 1
    for u in topo_order:
        if node_domain[u] == "HOST_POST":
            stratum[u] = post_stratum

    # Group nodes by stratum while preserving topological order.
    strata_nodes: Dict[int, List[int]] = defaultdict(list)
    for u in topo_order:
        strata_nodes[stratum[u]].append(u)

    sorted_strata = sorted(strata_nodes.keys())
    graph_outputs_set: Set[str] = set(outputs)

    # Track producer and consumer domains for exact PCIe byte accounting.
    producer_domain: Dict[str, str] = {name: "HOST" for name in inputs}
    consumer_domains: Dict[str, Set[str]] = defaultdict(set)
    for out_name in outputs:
        consumer_domains[out_name].add("HOST")
    for u in topo_order:
        dom = node_domain[u]
        for out_name in coerced_nodes[u].outputs:
            producer_domain[out_name] = dom
        for inp_name in coerced_nodes[u].inputs:
            consumer_domains[inp_name].add(dom)

    # Precompute which tensors are consumed by nodes in strictly later strata.
    tensor_consumer_strata: Dict[str, Set[int]] = defaultdict(set)
    for u in topo_order:
        st = stratum[u]
        for inp_name in coerced_nodes[u].inputs:
            tensor_consumer_strata[inp_name].add(st)

    regions: List[StageRegion] = []
    dev_idx = 0
    fb_idx = 0

    for exec_order, st in enumerate(sorted_strata):
        idxs = strata_nodes[st]
        dom = node_domain[idxs[0]]
        st_nodes = [coerced_nodes[i] for i in idxs]

        if dom == "HOST_PRE":
            region_id = "host_pre"
            region_name = f"{model_name}_host_pre"
        elif dom == "HOST_POST":
            region_id = "host_post"
            region_name = f"{model_name}_host_post"
        elif dom == "DEVICE":
            region_id = f"device_{dev_idx}"
            region_name = f"{model_name}_device_{dev_idx}"
            dev_idx += 1
        else:
            region_id = f"host_fallback_{fb_idx}"
            region_name = f"{model_name}_host_fallback_{fb_idx}"
            fb_idx += 1

        produced_here: Set[str] = {o for n in st_nodes for o in n.outputs}
        stage_inputs: List[str] = []
        seen_in: Set[str] = set()
        for n in st_nodes:
            for inp in n.inputs:
                if inp not in produced_here and inp not in seen_in:
                    stage_inputs.append(inp)
                    seen_in.add(inp)

        stage_outputs: List[str] = []
        seen_out: Set[str] = set()
        for n in st_nodes:
            for out in n.outputs:
                consumed_later = any(cs > st for cs in tensor_consumer_strata.get(out, ()))
                if (out in graph_outputs_set or consumed_later) and out not in seen_out:
                    stage_outputs.append(out)
                    seen_out.add(out)

        # Ensure every stage has at least one declared output (fallback to last node outputs).
        if not stage_outputs:
            for out in st_nodes[-1].outputs:
                if out not in seen_out:
                    stage_outputs.append(out)
                    seen_out.add(out)

        stage_tensor_names: Set[str] = set(stage_inputs) | set(stage_outputs)
        for n in st_nodes:
            stage_tensor_names.update(n.inputs)
            stage_tensor_names.update(n.outputs)
        stage_tensors: Dict[str, TensorDesc] = {
            t: TensorDesc(t, list(coerced_tensors[t].shape), coerced_tensors[t].dtype)
            for t in stage_tensor_names
        }

        stage_graph = ATGraph(
            model_name=region_name,
            batch_size=1,
            inputs=stage_inputs,
            outputs=stage_outputs,
            tensors=stage_tensors,
            nodes=st_nodes,
        )

        in_specs: List[IOSpec] = []
        for t in stage_inputs:
            td = coerced_tensors[t]
            if dom == "DEVICE":
                storage = "L1_HANDOFF" if producer_domain.get(t) == "DEVICE" else "L1_SCRATCH"
            else:
                storage = "HOST"
            in_specs.append(
                IOSpec(
                    name=t,
                    shape=list(td.shape),
                    dtype=normalize_tensor_dtype(td.dtype),
                    layout="ROW_MAJOR",
                    storage=storage,
                )
            )

        out_specs: List[IOSpec] = []
        for t in stage_outputs:
            td = coerced_tensors[t]
            if dom == "DEVICE":
                goes_to_device = any(cs > st and node_domain[strata_nodes[cs][0]] == "DEVICE" for cs in tensor_consumer_strata.get(t, ()))
                storage = "L1_HANDOFF" if goes_to_device else "L1_SCRATCH"
            else:
                storage = "HOST"
            out_specs.append(
                IOSpec(
                    name=t,
                    shape=list(td.shape),
                    dtype=normalize_tensor_dtype(td.dtype),
                    layout="ROW_MAJOR",
                    storage=storage,
                )
            )

        regions.append(
            StageRegion(
                region_id=region_id,
                name=region_name,
                graph=stage_graph,
                inputs=in_specs,
                outputs=out_specs,
                state_bindings=[],
                contract=StageContract(stage_id=region_id, capabilities=[]),
                domain=dom,
                execution_order=exec_order,
            )
        )

    # Exact PCIe H2D and D2H transfer byte accounting across all DEVICE boundaries.
    pcie_h2d_bytes = 0
    pcie_d2h_bytes = 0
    for reg in regions:
        if reg.domain != "DEVICE":
            continue
        for io in reg.inputs:
            if producer_domain.get(io.name, "HOST") != "DEVICE":
                pcie_h2d_bytes += _tensor_nbytes(coerced_tensors[io.name])
        for io in reg.outputs:
            if any(cd != "DEVICE" for cd in consumer_domains.get(io.name, set())):
                pcie_d2h_bytes += _tensor_nbytes(coerced_tensors[io.name])

    # Build OpGap list for all non-DEVICE ops in topological order.
    gaps: List[OpGap] = []
    device_ops = 0
    host_pre_ops = 0
    host_post_ops = 0
    unsupported_mid_ops = 0

    for u in topo_order:
        dom = node_domain[u]
        node = coerced_nodes[u]
        if dom == "DEVICE":
            device_ops += 1
            continue
        if dom == "HOST_PRE":
            host_pre_ops += 1
            cross_out = [o for o in node.outputs if "DEVICE" in consumer_domains.get(o, set())]
            t_list = cross_out if cross_out else node.outputs
            t_bytes = sum(_tensor_nbytes(coerced_tensors[t]) for t in t_list)
            reason = f"Unsupported op {node.op_type!r} placed in HOST_PRE preprocessing stage"
        elif dom == "HOST_POST":
            host_post_ops += 1
            cross_in = [i for i in node.inputs if producer_domain.get(i) == "DEVICE"]
            t_list = cross_in if cross_in else node.inputs
            t_bytes = sum(_tensor_nbytes(coerced_tensors[t]) for t in t_list)
            reason = f"Unsupported op {node.op_type!r} placed in HOST_POST postprocessing stage"
        else:
            unsupported_mid_ops += 1
            d2h_in = [i for i in node.inputs if producer_domain.get(i) == "DEVICE"]
            h2d_out = [o for o in node.outputs if "DEVICE" in consumer_domains.get(o, set())]
            t_bytes = sum(_tensor_nbytes(coerced_tensors[t]) for t in d2h_in) + sum(
                _tensor_nbytes(coerced_tensors[t]) for t in h2d_out
            )
            if t_bytes == 0:
                t_bytes = sum(_tensor_nbytes(coerced_tensors[t]) for t in node.inputs) + sum(
                    _tensor_nbytes(coerced_tensors[t]) for t in node.outputs
                )
            reason = (
                f"Unsupported mid-graph op {node.op_type!r} forces D2H/H2D host roundtrip "
                f"between device stages"
            )
        gaps.append(
            OpGap(
                op_id=node.op_id,
                op_type=node.op_type,
                reason=reason,
                suggested_domain=dom,
                tensor_bytes=t_bytes,
            )
        )

    total_ops = len(coerced_nodes)
    fully_on_device = (len(gaps) == 0) and (device_ops == total_ops)

    # Update top-level graph I/O storage to match first consumer / last producer domain.
    if fully_on_device:
        for io in graph_in_specs:
            io.storage = "L1_SCRATCH"
        for io in graph_out_specs:
            io.storage = "L1_SCRATCH"

    graph_v2 = ATGraphV2(
        model_name=model_name,
        inputs=graph_in_specs,
        outputs=graph_out_specs,
        state_slots={},
        regions=regions,
        metadata={
            "partitioned": True,
            "fully_on_device": fully_on_device,
            "pcie_h2d_bytes": pcie_h2d_bytes,
            "pcie_d2h_bytes": pcie_d2h_bytes,
        },
    )
    report = GapReport(
        total_ops=total_ops,
        device_ops=device_ops,
        host_pre_ops=host_pre_ops,
        host_post_ops=host_post_ops,
        unsupported_mid_ops=unsupported_mid_ops,
        pcie_h2d_bytes=pcie_h2d_bytes,
        pcie_d2h_bytes=pcie_d2h_bytes,
        gaps=gaps,
        fully_on_device=fully_on_device,
    )
    return PartitionResult(graph_v2=graph_v2, gap_report=report)


def partition_at_graph(
    graph: ATGraph,
    supported_ops: Optional[AbstractSet[str]] = None,
) -> PartitionResult:
    """Convenience wrapper partitioning an existing ``ATGraph`` into host and device stages."""
    result = partition_host_device(
        nodes=graph.nodes,
        tensors=graph.tensors,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        model_name=graph.model_name,
        supported_ops=supported_ops,
    )
    result.graph_v2.metadata.update(dict(graph.metadata))
    return result
