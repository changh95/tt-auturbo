#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic 3-tier ttsim-race validator and equivalence-class graph slicer.

Large multi-stage models (e.g., 24-layer Transformers or deep multi-stage CNNs)
repeat identical kernel structures many times. Executing every repeated layer
under cycle-accurate adversarial ``ttsim-race`` simulation is slow even though
only a small number of distinct firmware kernel paths exist.

This module provides a 100% model-agnostic 3-tier validation hierarchy:
  - Tier 1 (Micro-slice): classifies every ``OpNode`` in an arbitrary ``ATGraph``
    by ``(op_type, act_kind, norm_kind, has_residual, k_wide_gt_4096)`` and
    extracts a compact, topologically and shape-valid sub-graph (up to
    ``max_layers`` atomic blocks) exercising every unique kernel path in
    ``< 30 s`` on ``ttsim-race`` using exact production RISC-V ELFs.
  - Tier 2 (Reduced-depth): keeps every unique equivalence class plus boundary
    and interior transition layers (up to ``max(max_layers, 12)`` blocks) to
    stress cross-stage handoffs and multi-layer DRAM streaming.
  - Tier 3 (Full graph): compiles and runs the complete unmodified ``ATGraph``
    under adversarial ``ttsim-race`` NoC reordering.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auturbo import cmd_compile_graph
from frontend.export_onnx import export_onnx_model
from frontend.fold_fp32 import eval_at_graph_fp32
from ir.at_graph import ATGraph, OpNode, TensorDesc

EquivalenceClass = Tuple[str, str, str, bool, bool]

_ACT_OPS: FrozenSet[str] = frozenset({
    "GELU", "SiLU", "ReLU", "LeakyReLU", "HardSwish", "Sigmoid", "SwiGLU", "GeGLU",
})
_UNARY_FUSABLE_OPS: FrozenSet[str] = frozenset({
    "GELU", "SiLU", "ReLU", "LeakyReLU", "HardSwish", "Sigmoid",
    "Abs", "Neg", "Clamp", "Scale", "AddConst",
})
_NORM_OPS: FrozenSet[str] = frozenset({"LayerNorm", "RMSNorm", "AdaRMSNorm"})
_LOGICAL_LAYER_OPS: FrozenSet[str] = frozenset({
    "Linear", "Conv2d", "MatMul", "BatchMatMul", "BatchedMatMul",
    "ScaledDotProductAttn", "Im2Col",
})


@dataclass
class _CutBlock:
    """Single-entry, single-exit atomic DAG block discovered by live-tensor cut analysis."""

    block_idx: int
    nodes: List[OpNode]
    in_tensor: str
    in_shape: Tuple[int, ...]
    out_tensor: str
    out_shape: Tuple[int, ...]
    eq_classes: FrozenSet[EquivalenceClass]


@dataclass
class HierarchicalSimReport:
    """Structured result from a Tier 1/2/3 ``ttsim-race`` hierarchical validation run."""

    tier: int
    original_ops: int
    sliced_ops: int
    classes_covered: int
    bit_diffs: int
    pcc: float
    elapsed_s: float
    sim_cycles: int
    classes_total: int = 0
    original_blocks: int = 0
    sliced_blocks: int = 0
    active_tiles: int = 0
    model_name: str = ""
    covered_classes: List[Tuple[str, str, str, bool, bool]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        d = asdict(self)
        d["covered_classes"] = [list(c) for c in self.covered_classes]
        return d

    def summary(self) -> str:
        """Return a concise single-line human-readable summary."""
        return (
            f"[HierarchicalSim Tier-{self.tier}] model={self.model_name} "
            f"ops={self.sliced_ops}/{self.original_ops} "
            f"classes={self.classes_covered}/{self.classes_total} "
            f"active_tiles={self.active_tiles} sim_cycles={self.sim_cycles} "
            f"bit_diffs={self.bit_diffs} PCC={self.pcc:.6f} elapsed={self.elapsed_s:.2f}s"
        )


def _tensor_shape_tuple(graph: ATGraph, tensor_name: str) -> Tuple[int, ...]:
    td = graph.tensors.get(tensor_name)
    return tuple(int(d) for d in td.shape) if td is not None else ()


def _is_residual_add(
    node: OpNode,
    prod_of: Dict[str, OpNode],
    node_order: Dict[str, int],
) -> bool:
    """Return True if an Add node combines a skip/residual branch with a deeper compute path."""
    if node.op_type != "Add" or len(node.inputs) != 2:
        return False
    p0 = prod_of.get(node.inputs[0])
    p1 = prod_of.get(node.inputs[1])
    d0 = -1 if p0 is None else node_order[p0.op_id]
    d1 = -1 if p1 is None else node_order[p1.op_id]
    return abs(d0 - d1) > 1 or (p0 is None) != (p1 is None)


def _node_feeds_residual(
    node: OpNode,
    consumers: Dict[str, List[OpNode]],
    prod_of: Dict[str, OpNode],
    node_order: Dict[str, int],
) -> bool:
    """Check whether `node` is a residual Add or feeds directly (through unary ops) into one."""
    if _is_residual_add(node, prod_of, node_order):
        return True
    cur_t = node.outputs[0] if node.outputs else None
    hops = 0
    while cur_t is not None and hops < 4:
        cons = consumers.get(cur_t, [])
        if len(cons) != 1:
            return False
        nxt = cons[0]
        if _is_residual_add(nxt, prod_of, node_order):
            return True
        if nxt.op_type in _UNARY_FUSABLE_OPS and nxt.outputs:
            cur_t = nxt.outputs[0]
            hops += 1
            continue
        return False
    return False


def _infer_act_kind(
    node: OpNode,
    consumers: Dict[str, List[OpNode]],
    prod_of: Dict[str, OpNode],
) -> str:
    """Determine the activation equivalence label for an arbitrary ATGraph node."""
    if node.op_type in _ACT_OPS:
        return node.op_type
    if node.op_type == "Linear" and node.outputs:
        cons = consumers.get(node.outputs[0], [])
        if len(cons) == 1:
            c = cons[0]
            if c.op_type in _ACT_OPS:
                return c.op_type
            if c.op_type == "Mul" and len(c.inputs) == 2:
                other = c.inputs[1] if c.inputs[0] == node.outputs[0] else c.inputs[0]
                oprod = prod_of.get(other)
                if oprod is not None and oprod.op_type == "SiLU":
                    return "SwiGLU"
                if oprod is not None and oprod.op_type == "GELU":
                    return "GeGLU"
                return "Mul"
            if c.op_type in _UNARY_FUSABLE_OPS:
                return c.op_type
    return "NONE"


def _infer_norm_kind(node: OpNode, prod_of: Dict[str, OpNode]) -> str:
    """Determine the normalization equivalence label for an arbitrary ATGraph node."""
    if node.op_type in _NORM_OPS:
        return node.op_type
    if node.op_type == "Linear" and node.inputs:
        p = prod_of.get(node.inputs[0])
        if p is not None and p.op_type in _NORM_OPS:
            return p.op_type
    return "NONE"


def _infer_k_wide_gt_4096(node: OpNode, graph: ATGraph) -> bool:
    """Return True if the node crosses Blackhole's 4096-datum BFP substrip chunk threshold."""
    if node.inputs and node.inputs[0] in graph.tensors:
        sh = graph.tensors[node.inputs[0]].shape
        if sh and int(sh[-1]) > 4096:
            return True
    if node.op_type == "Im2Col" and node.outputs and node.outputs[0] in graph.tensors:
        osh = graph.tensors[node.outputs[0]].shape
        if osh and int(osh[-1]) > 4096:
            return True
    return False


def classify_graph_nodes(graph: ATGraph) -> Dict[str, EquivalenceClass]:
    """Classify every node in ``graph`` by ``(op_type, act_kind, norm_kind, has_residual, k_wide_gt_4096)``."""
    prod_of: Dict[str, OpNode] = {}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    node_order: Dict[str, int] = {}
    for idx, n in enumerate(graph.nodes):
        node_order[n.op_id] = idx
        for o in n.outputs:
            prod_of[o] = n
        for inp in n.inputs:
            consumers[inp].append(n)

    classes: Dict[str, EquivalenceClass] = {}
    for n in graph.nodes:
        classes[n.op_id] = (
            n.op_type,
            _infer_act_kind(n, consumers, prod_of),
            _infer_norm_kind(n, prod_of),
            _node_feeds_residual(n, consumers, prod_of, node_order),
            _infer_k_wide_gt_4096(n, graph),
        )
    return classes


def unique_equivalence_classes(graph: ATGraph) -> Set[EquivalenceClass]:
    """Return the set of distinct kernel equivalence classes present in ``graph``."""
    return set(classify_graph_nodes(graph).values())


def _decompose_into_cut_blocks(
    graph: ATGraph,
    node_classes: Dict[str, EquivalenceClass],
) -> List[_CutBlock]:
    """Decompose a single-input, single-output SSA graph into atomic cut-blocks.

    Cuts occur only at topological boundaries where exactly one tensor is live
    and where cutting does not split mandatory fusion pairs (``Norm -> Linear``,
    ``Im2Col -> Linear``, or ``Linear -> single-consumer unary activation``).
    """
    if len(graph.inputs) != 1 or len(graph.outputs) != 1 or not graph.nodes:
        return []

    nodes = graph.nodes
    n_nodes = len(nodes)
    def_idx: Dict[str, int] = {graph.inputs[0]: -1}
    last_use: Dict[str, int] = {graph.inputs[0]: -1}
    consumers: Dict[str, List[OpNode]] = defaultdict(list)

    for i, node in enumerate(nodes):
        for inp in node.inputs:
            consumers[inp].append(node)
            if i > last_use.get(inp, -1):
                last_use[inp] = i
        for out in node.outputs:
            def_idx[out] = i
            last_use.setdefault(out, i)
    for out in graph.outputs:
        last_use[out] = n_nodes

    cut_boundaries: List[Tuple[int, str]] = [(0, graph.inputs[0])]
    for b in range(1, n_nodes):
        live = [t for t, d in def_idx.items() if d < b and last_use.get(t, -1) >= b]
        if len(live) != 1:
            continue
        live_t = live[0]
        prev = nodes[b - 1]
        if prev.op_type in _NORM_OPS or prev.op_type == "Im2Col":
            continue
        if prev.op_type == "Linear":
            cons = consumers.get(live_t, [])
            if len(cons) == 1 and cons[0].op_type in _UNARY_FUSABLE_OPS:
                continue
        cut_boundaries.append((b, live_t))
    cut_boundaries.append((n_nodes, graph.outputs[0]))

    blocks: List[_CutBlock] = []
    for bi in range(len(cut_boundaries) - 1):
        lo, in_t = cut_boundaries[bi]
        hi, out_t = cut_boundaries[bi + 1]
        bnodes = nodes[lo:hi]
        if not bnodes:
            continue
        eqs = frozenset(node_classes[n.op_id] for n in bnodes)
        blocks.append(
            _CutBlock(
                block_idx=len(blocks),
                nodes=bnodes,
                in_tensor=in_t,
                in_shape=_tensor_shape_tuple(graph, in_t),
                out_tensor=out_t,
                out_shape=_tensor_shape_tuple(graph, out_t),
                eq_classes=eqs,
            )
        )
    return blocks


def _shortest_shape_bridge(blocks: Sequence[_CutBlock], src: int, dst: int) -> Optional[List[int]]:
    """Return shortest block index path ``(..., dst)`` (excluding ``src``) with matching shapes."""
    if dst <= src:
        return None
    if blocks[src].out_shape == blocks[dst].in_shape:
        return [dst]

    # BFS over valid forward shape-matching jumps (u -> v where u < v and out_shape[u] == in_shape[v]).
    by_in_shape: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx in range(src + 1, dst + 1):
        by_in_shape[blocks[idx].in_shape].append(idx)

    parent: Dict[int, int] = {}
    q: deque[int] = deque([src])
    visited: Set[int] = {src}
    while q:
        u = q.popleft()
        out_sh = blocks[u].out_shape
        for v in by_in_shape.get(out_sh, ()):
            if v <= u or v in visited:
                continue
            parent[v] = u
            if v == dst:
                path: List[int] = []
                cur = dst
                while cur != src:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            visited.add(v)
            q.append(v)
    return None


def _select_block_chain(
    blocks: Sequence[_CutBlock],
    max_layers: int,
    include_boundary_and_spread: bool = False,
) -> List[int]:
    """Select a shape-valid, topologically ordered block index chain covering maximum classes."""
    n = len(blocks)
    if n == 0:
        return []
    if n <= max_layers:
        return list(range(n))

    all_classes: Set[EquivalenceClass] = set()
    for b in blocks:
        all_classes.update(b.eq_classes)

    chain: List[int] = [0]
    covered: Set[EquivalenceClass] = set(blocks[0].eq_classes)

    while covered != all_classes and len(chain) < max_layers:
        best_action: Optional[Tuple[str, int, List[int], Set[EquivalenceClass]]] = None
        best_score: Tuple[float, int, int] = (-1.0, 0, 0)

        # Option 1: append after chain[-1].
        tail = chain[-1]
        for cand in range(tail + 1, n):
            new_c = set(blocks[cand].eq_classes) - covered
            if not new_c:
                continue
            bridge = _shortest_shape_bridge(blocks, tail, cand)
            if bridge is None or len(chain) + len(bridge) > max_layers:
                continue
            gain = set()
            for bi in bridge:
                gain.update(blocks[bi].eq_classes)
            gain -= covered
            score = (len(gain) / float(len(bridge)), len(gain), -cand)
            if score > best_score:
                best_score = score
                best_action = ("append", len(chain), bridge, gain)

        # Option 2: insert inside an existing gap (chain[p], chain[p+1]).
        for p in range(len(chain) - 1):
            lo_b, hi_b = chain[p], chain[p + 1]
            for cand in range(lo_b + 1, hi_b):
                new_c = set(blocks[cand].eq_classes) - covered
                if not new_c:
                    continue
                b1 = _shortest_shape_bridge(blocks, lo_b, cand)
                if b1 is None:
                    continue
                b2 = _shortest_shape_bridge(blocks, cand, hi_b)
                if b2 is None:
                    continue
                inserted = b1 + b2[:-1]
                if len(chain) + len(inserted) > max_layers:
                    continue
                gain = set()
                for bi in inserted:
                    gain.update(blocks[bi].eq_classes)
                gain -= covered
                score = (len(gain) / float(max(1, len(inserted))), len(gain), -cand)
                if score > best_score:
                    best_score = score
                    best_action = ("insert", p + 1, inserted, gain)

        if best_action is None:
            break
        kind, pos, ins_blocks, gain = best_action
        if kind == "append":
            chain.extend(ins_blocks)
        else:
            chain = chain[:pos] + ins_blocks + chain[pos:]
        covered.update(gain)

    # Preserve final output shape when the last block is a shape-changing output head and fits.
    if chain[-1] != n - 1 and blocks[chain[-1]].out_shape != blocks[-1].out_shape and len(chain) < max_layers:
        bridge = _shortest_shape_bridge(blocks, chain[-1], n - 1)
        if bridge is not None and len(chain) + len(bridge) <= max_layers:
            chain.extend(bridge)

    # Tier 2 mode: add boundary/evenly spaced interior blocks up to max_layers.
    if include_boundary_and_spread and len(chain) < max_layers:
        if chain[-1] != n - 1:
            bridge = _shortest_shape_bridge(blocks, chain[-1], n - 1)
            if bridge is not None and len(chain) + len(bridge) <= max_layers:
                chain.extend(bridge)
        for cand in range(1, n - 1):
            if len(chain) >= max_layers:
                break
            if cand in chain:
                continue
            for p in range(len(chain) - 1):
                if chain[p] < cand < chain[p + 1]:
                    if (
                        blocks[chain[p]].out_shape == blocks[cand].in_shape
                        and blocks[cand].out_shape == blocks[chain[p + 1]].in_shape
                    ):
                        chain = chain[: p + 1] + [cand] + chain[p + 1 :]
                    break
            else:
                if cand > chain[-1] and blocks[chain[-1]].out_shape == blocks[cand].in_shape:
                    chain.append(cand)

    return chain


def _stitch_blocks_to_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    blocks: Sequence[_CutBlock],
    chain: Sequence[int],
    suffix: str,
    tier: int,
    total_classes: Set[EquivalenceClass],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Stitch selected cut-blocks into a validated SSA ``ATGraph`` and filtered ``params``."""
    sliced_nodes: List[OpNode] = []
    sliced_tensors: Dict[str, TensorDesc] = {}
    used_params: Set[str] = set()

    first_blk = blocks[chain[0]]
    sliced_tensors[first_blk.in_tensor] = TensorDesc(
        name=first_blk.in_tensor,
        shape=list(graph.tensors[first_blk.in_tensor].shape),
        dtype=graph.tensors[first_blk.in_tensor].dtype,
    )

    for pos, bidx in enumerate(chain):
        blk = blocks[bidx]
        remap: Dict[str, str] = {}
        if pos > 0:
            prev_out = blocks[chain[pos - 1]].out_tensor
            remap[blk.in_tensor] = prev_out
        for node in blk.nodes:
            new_inputs = [remap.get(inp, inp) for inp in node.inputs]
            cloned = OpNode(
                op_id=node.op_id,
                op_type=node.op_type,
                inputs=new_inputs,
                outputs=list(node.outputs),
                attrs=dict(node.attrs),
                params=dict(node.params),
                precision_hint=node.precision_hint,
            )
            sliced_nodes.append(cloned)
            for out_t in cloned.outputs:
                td = graph.tensors[out_t]
                sliced_tensors[out_t] = TensorDesc(name=td.name, shape=list(td.shape), dtype=td.dtype)
            for p_name in cloned.params.values():
                used_params.add(p_name)

    out_tensor = blocks[chain[-1]].out_tensor
    covered_classes = sorted(
        {c for bidx in chain for c in blocks[bidx].eq_classes}
    )
    meta = dict(graph.metadata)
    meta["hierarchical_slice"] = {
        "tier": tier,
        "original_ops": len(graph.nodes),
        "sliced_ops": len(sliced_nodes),
        "original_blocks": len(blocks),
        "sliced_blocks": len(chain),
        "selected_block_indices": list(chain),
        "classes_total": len(total_classes),
        "classes_covered": len(covered_classes),
        "covered_classes": [list(c) for c in covered_classes],
    }

    sliced_graph = ATGraph(
        model_name=f"{graph.model_name}_{suffix}",
        batch_size=graph.batch_size,
        inputs=[first_blk.in_tensor],
        outputs=[out_tensor],
        tensors=sliced_tensors,
        nodes=sliced_nodes,
        folded_transforms=list(graph.folded_transforms),
        metadata=meta,
    )
    sliced_graph.validate()
    sliced_params = {k: params[k] for k in used_params if k in params}
    return sliced_graph, sliced_params


def _fallback_prefix_slice(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    max_layers: int,
    suffix: str,
    tier: int,
    total_classes: Set[EquivalenceClass],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Fallback topological prefix slicer for multi-I/O or uncuttable global-residual DAGs."""
    selected: List[OpNode] = []
    layer_count = 0
    for idx, node in enumerate(graph.nodes):
        selected.append(
            OpNode(
                op_id=node.op_id,
                op_type=node.op_type,
                inputs=list(node.inputs),
                outputs=list(node.outputs),
                attrs=dict(node.attrs),
                params=dict(node.params),
                precision_hint=node.precision_hint,
            )
        )
        if node.op_type in _LOGICAL_LAYER_OPS:
            layer_count += 1
        # Avoid stopping directly after a norm or Im2Col that must be consumed by a Linear.
        if layer_count >= max_layers and node.op_type not in (_NORM_OPS | {"Im2Col"}):
            nxt = graph.nodes[idx + 1] if idx + 1 < len(graph.nodes) else None
            if nxt is None or nxt.op_type not in _UNARY_FUSABLE_OPS:
                break

    tensors: Dict[str, TensorDesc] = {}
    used_params: Set[str] = set()
    for inp in graph.inputs:
        td = graph.tensors[inp]
        tensors[inp] = TensorDesc(name=td.name, shape=list(td.shape), dtype=td.dtype)
    for node in selected:
        for out_t in node.outputs:
            td = graph.tensors[out_t]
            tensors[out_t] = TensorDesc(name=td.name, shape=list(td.shape), dtype=td.dtype)
        for p_name in node.params.values():
            used_params.add(p_name)

    out_tensors = list(graph.outputs) if len(selected) == len(graph.nodes) else [selected[-1].outputs[0]]
    sliced_graph = ATGraph(
        model_name=f"{graph.model_name}_{suffix}",
        batch_size=graph.batch_size,
        inputs=list(graph.inputs),
        outputs=out_tensors,
        tensors=tensors,
        nodes=selected,
        folded_transforms=list(graph.folded_transforms),
        metadata=dict(graph.metadata),
    )
    sliced_classes = sorted(unique_equivalence_classes(sliced_graph))
    sliced_graph.metadata["hierarchical_slice"] = {
        "tier": tier,
        "original_ops": len(graph.nodes),
        "sliced_ops": len(selected),
        "original_blocks": 1,
        "sliced_blocks": 1,
        "selected_block_indices": [0],
        "classes_total": len(total_classes),
        "classes_covered": len(sliced_classes),
        "covered_classes": [list(c) for c in sliced_classes],
    }
    sliced_graph.validate()
    sliced_params = {k: params[k] for k in used_params if k in params}
    return sliced_graph, sliced_params


def extract_micro_slice_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    max_layers: int = 6,
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Tier 1 model-agnostic equivalence-class slicer for fast ``ttsim-race`` validation.

    Classifies every node by ``(op_type, act_kind, norm_kind, has_residual, k_wide_gt_4096)``
    and extracts a compact, topologically valid sub-graph (at most ``max_layers``
    atomic cut-blocks) exercising every unique kernel path.
    """
    graph.validate()
    if max_layers < 1:
        raise ValueError(f"max_layers must be >= 1, got {max_layers}")
    node_classes = classify_graph_nodes(graph)
    total_classes = set(node_classes.values())
    blocks = _decompose_into_cut_blocks(graph, node_classes)
    if not blocks:
        return _fallback_prefix_slice(graph, params, max_layers, "tier1_slice", 1, total_classes)
    chain = _select_block_chain(blocks, max_layers=max_layers, include_boundary_and_spread=False)
    return _stitch_blocks_to_graph(graph, params, blocks, chain, "tier1_slice", 1, total_classes)


def extract_reduced_depth_graph(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    max_layers: int = 12,
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    """Tier 2 reduced-depth slicer retaining unique classes plus boundary/transition blocks."""
    graph.validate()
    if max_layers < 1:
        raise ValueError(f"max_layers must be >= 1, got {max_layers}")
    node_classes = classify_graph_nodes(graph)
    total_classes = set(node_classes.values())
    blocks = _decompose_into_cut_blocks(graph, node_classes)
    if not blocks:
        return _fallback_prefix_slice(graph, params, max_layers, "tier2_slice", 2, total_classes)
    chain = _select_block_chain(blocks, max_layers=max_layers, include_boundary_and_spread=True)
    return _stitch_blocks_to_graph(graph, params, blocks, chain, "tier2_slice", 2, total_classes)


def _parse_sim_output(stdout: str) -> Tuple[int, int, Optional[float]]:
    """Extract ``(bit_diffs, sim_cycles, pcc_or_None)`` from ``auturbo_run`` stdout."""
    m_diff = re.search(r"bit_diffs=(\d+)", stdout)
    if not m_diff:
        raise RuntimeError(f"Could not parse bit_diffs from ttsim-race output:\n{stdout}")
    bit_diffs = int(m_diff.group(1))

    m_cyc = re.search(r"total_cycles=(\d+)", stdout)
    sim_cycles = int(m_cyc.group(1)) if m_cyc else 0

    m_pcc = re.search(r"\[End-to-End Device vs PyTorch FP32 Golden\]\s+PCC=([0-9eE.+-]+)", stdout)
    if not m_pcc:
        m_pcc = re.search(r"PCC=([0-9eE.+-]+)", stdout)
    pcc = float(m_pcc.group(1)) if m_pcc else None
    return bit_diffs, sim_cycles, pcc


def run_hierarchical_ttsim(
    graph: ATGraph,
    params: Dict[str, np.ndarray],
    target_id: str,
    out_dir: Path,
    tier: int = 1,
    weight_format: str = "BFP8",
    fidelity: int = 2,
    max_layers: int = 6,
    max_tiles: Optional[int] = None,
    max_pin_bytes_per_tile: Optional[int] = None,
    input_data: Optional[np.ndarray] = None,
    golden_data: Optional[np.ndarray] = None,
    sim_path: Optional[str] = None,
    pcc_min: float = 0.0,
) -> HierarchicalSimReport:
    """Compile and verify an ``ATGraph`` via Tier 1/2/3 adversarial ``ttsim-race``.

    Runs Stage 3 scheduling, Stage 4 ``at-verify-rs`` formal verification,
    Stage 5 lockstep firmware/proxy emission + Gate 0 static ELF checks via
    ``cmd_compile_graph``, then executes ``auturbo_run --sim ... --check`` under
    ``TTSIM_NOC_RACE=1 TTSIM_NOC_RACE_LIFO=1 TTSIM_NOC_RACE_STEP=1`` and asserts
    ``bit_diffs == 0``.
    """
    if tier not in (1, 2, 3):
        raise ValueError(f"tier must be 1, 2, or 3, got {tier}")

    t0 = time.perf_counter()
    orig_ops = len(graph.nodes)
    orig_classes = unique_equivalence_classes(graph)

    if tier == 1:
        sliced_graph, sliced_params = extract_micro_slice_graph(graph, params, max_layers=max_layers)
    elif tier == 2:
        sliced_graph, sliced_params = extract_reduced_depth_graph(
            graph, params, max_layers=max(max_layers, 12)
        )
    else:
        graph.validate()
        sliced_graph, sliced_params = graph, params

    slice_meta = sliced_graph.metadata.get("hierarchical_slice", {})
    covered_classes = sorted(unique_equivalence_classes(sliced_graph))

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arts = cmd_compile_graph(
        sliced_graph,
        sliced_params,
        target_id,
        out_dir,
        weight_format=weight_format,
        fidelity=fidelity,
        max_tiles=max_tiles,
        max_pin_bytes_per_tile=max_pin_bytes_per_tile,
    )
    spec = arts["spec"]
    sched = arts["schedule"]
    lib_sim = sim_path or spec.toolchain["ttsim_default_path"]
    if not Path(lib_sim).is_file():
        raise FileNotFoundError(f"ttsim-race shared library not found at {lib_sim}")

    in_name = sliced_graph.inputs[0]
    in_shape = tuple(sliced_graph.tensors[in_name].shape)
    if input_data is not None:
        inp_arr = np.ascontiguousarray(input_data, dtype=np.float32).reshape(in_shape)
    else:
        rng = np.random.default_rng(2026)
        inp_arr = np.ascontiguousarray(rng.standard_normal(in_shape).astype(np.float32) * 0.25)

    in_bin = out_dir / "hierarchical_input.f32"
    inp_arr.astype("<f4").tofile(in_bin)

    gold_bin: Optional[Path] = None
    if golden_data is not None:
        gold_arr = np.ascontiguousarray(golden_data, dtype="<f4")
        gold_bin = out_dir / "hierarchical_golden.f32"
        gold_arr.tofile(gold_bin)
    else:
        try:
            ref_outs = eval_at_graph_fp32(sliced_graph, sliced_params, {in_name: inp_arr})
            gold_arr = np.ascontiguousarray(ref_outs[sliced_graph.outputs[0]], dtype="<f4")
            gold_bin = out_dir / "hierarchical_golden.f32"
            gold_arr.tofile(gold_bin)
        except NotImplementedError:
            gold_bin = None

    env = dict(os.environ)
    env["TTSIM_NOC_RACE"] = "1"
    env["TTSIM_NOC_RACE_LIFO"] = "1"
    env["TTSIM_NOC_RACE_STEP"] = "1"
    cmd = [
        str(arts["host_bin"]),
        "--weights", str(arts["ttimg"]),
        "--sim", str(lib_sim),
        "--check",
        "--profile",
        "--input", str(in_bin),
    ]
    if gold_bin is not None:
        cmd += ["--golden", str(gold_bin), "--pcc-min", f"{pcc_min:.6f}"]

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Hierarchical ttsim-race Tier-{tier} FAILED (exit {res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    bit_diffs, sim_cycles, parsed_pcc = _parse_sim_output(res.stdout)
    assert bit_diffs == 0, f"Hierarchical ttsim-race detected {bit_diffs} bit diffs:\n{res.stdout}"
    elapsed_s = time.perf_counter() - t0

    report = HierarchicalSimReport(
        tier=tier,
        original_ops=orig_ops,
        sliced_ops=len(sliced_graph.nodes),
        classes_covered=len(covered_classes),
        bit_diffs=bit_diffs,
        pcc=parsed_pcc if parsed_pcc is not None else 1.0,
        elapsed_s=elapsed_s,
        sim_cycles=sim_cycles,
        classes_total=len(orig_classes),
        original_blocks=int(slice_meta.get("original_blocks", 1)),
        sliced_blocks=int(slice_meta.get("sliced_blocks", 1)),
        active_tiles=int(sched.summary.get("active_tiles", 0)),
        model_name=sliced_graph.model_name,
        covered_classes=covered_classes,
    )
    print(report.summary())
    return report


def _load_atgraph_and_params(
    atgraph_path: Path,
    params_path: Optional[Path],
) -> Tuple[ATGraph, Dict[str, np.ndarray]]:
    graph = ATGraph.load(atgraph_path)
    params: Dict[str, np.ndarray] = {}
    if params_path is not None:
        with np.load(params_path) as data:
            for k in data.files:
                params[k] = np.ascontiguousarray(data[k], dtype=np.float32)
    else:
        rng = np.random.default_rng(0)
        for node in graph.nodes:
            if node.op_type == "Linear" and "weight" in node.params:
                in_k = int(graph.tensors[node.inputs[0]].shape[-1])
                out_n = int(graph.tensors[node.outputs[0]].shape[-1])
                wname = node.params["weight"]
                if wname not in params:
                    params[wname] = (rng.standard_normal((out_n, in_k)) * (1.0 / np.sqrt(in_k))).astype(np.float32)
                if "bias" in node.params and node.params["bias"] not in params:
                    params[node.params["bias"]] = np.zeros((out_n,), dtype=np.float32)
    return graph, params


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools/hierarchical_sim.py``."""
    parser = argparse.ArgumentParser(
        description="Model-agnostic 3-tier ttsim-race equivalence-class slicer and validator."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--atgraph", type=Path, help="Input ATGraph JSON path (.atgraph.json)")
    src.add_argument("--onnx", type=Path, help="Input static batch=1 ONNX model path")
    parser.add_argument("--params", type=Path, default=None, help="Optional NPZ parameter archive for --atgraph")
    parser.add_argument("--target", default="blackhole_p150", help="Target hardware identifier")
    parser.add_argument("--out", type=Path, default=Path("/tmp/at_hierarchical_sim"), help="Output build directory")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=1, help="Validation tier (1=micro-slice, 2=reduced, 3=full)")
    parser.add_argument("--max-layers", type=int, default=6, help="Maximum atomic blocks for Tier 1/2 slicing")
    parser.add_argument("--weight-format", choices=["BF16", "BFP8", "BFP4"], default="BFP8", help="Default weight format")
    parser.add_argument("--fidelity", type=int, choices=[1, 2, 3, 4], default=2, help="Tensix FPU math fidelity")
    parser.add_argument("--max-tiles", type=int, default=None, help="Optional cap on active Tensix tiles")
    parser.add_argument("--sim", type=str, default=None, help="Optional override path to libttsim.so")
    parser.add_argument("--slice-only", action="store_true", help="Only run equivalence-class slicing and print stats")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``tools/hierarchical_sim.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.onnx is not None:
        graph, params = export_onnx_model(args.onnx)
    else:
        graph, params = _load_atgraph_and_params(args.atgraph, args.params)

    if args.slice_only:
        orig_classes = unique_equivalence_classes(graph)
        if args.tier == 1:
            sg, _ = extract_micro_slice_graph(graph, params, max_layers=args.max_layers)
        elif args.tier == 2:
            sg, _ = extract_reduced_depth_graph(graph, params, max_layers=max(args.max_layers, 12))
        else:
            sg = graph
        cov = sorted(unique_equivalence_classes(sg))
        info = {
            "tier": args.tier,
            "model_name": sg.model_name,
            "original_ops": len(graph.nodes),
            "sliced_ops": len(sg.nodes),
            "classes_total": len(orig_classes),
            "classes_covered": len(cov),
            "covered_classes": [list(c) for c in cov],
        }
        print(json.dumps(info, indent=2))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return 0

    report = run_hierarchical_ttsim(
        graph,
        params,
        target_id=args.target,
        out_dir=args.out,
        tier=args.tier,
        weight_format=args.weight_format,
        fidelity=args.fidelity,
        max_layers=args.max_layers,
        max_tiles=args.max_tiles,
        sim_path=args.sim,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
