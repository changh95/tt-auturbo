# SPDX-License-Identifier: Apache-2.0
"""Stage 2: AT-Graph — Hardware-agnostic static batch=1 Primitive Tensor IR.

Represents a normalized neural network graph as a topologically ordered SSA list
of static-shape primitive ops. Folded FP32 parameters are stored externally in a
parameter dictionary or companion ``.npz`` archive.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

V1_SUPPORTED_OPS = frozenset({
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

M3_PRIMITIVE_OPS = frozenset({
    "DepthwiseConv2d",
    "Pool2d",
    "Resize",
    "GridSample",
    "Gather",
    "ScatterReduce",
    "QKNorm",
    "MRoPE",
    "CrossAttn",
    "DCNv2",
    "MSDeformAttn",
    "Embedding",
})

CANONICAL_MATH_OPS = frozenset({
    "Rcp",
    "Rsqrt",
    "Exp",
    "Log",
    "Pow",
    "Tanh",
    "Sin",
    "Cos",
    "Erf",
    "Div",
    "Broadcast",
    "ReduceMean",
})

SUPPORTED_OPS = V1_SUPPORTED_OPS | M3_PRIMITIVE_OPS | CANONICAL_MATH_OPS


@dataclass
class TensorDesc:
    """Static shape and dtype metadata for a single SSA value in an ``ATGraph``."""

    name: str
    shape: List[int]
    dtype: str = "FP32"

    def numel(self) -> int:
        """Return total element count across all dimensions."""
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class OpNode:
    """Single primitive operator node in topological SSA order."""

    op_id: str
    op_type: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, str] = field(default_factory=dict)
    precision_hint: Optional[str] = None


@dataclass
class ATGraph:
    """Hardware-agnostic static batch=1 SSA tensor computation graph."""

    model_name: str
    batch_size: int
    inputs: List[str]
    outputs: List[str]
    tensors: Dict[str, TensorDesc]
    nodes: List[OpNode]
    folded_transforms: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Verify batch=1, op support, tensor metadata completeness, and SSA ordering."""
        if self.batch_size != 1:
            raise ValueError(f"ATGraph requires batch_size == 1, got {self.batch_size}")
        defined = set(self.inputs)
        for inp in self.inputs:
            if inp not in self.tensors:
                raise ValueError(f"Missing TensorDesc for graph input {inp!r}")
        for node in self.nodes:
            if node.op_type not in SUPPORTED_OPS:
                raise ValueError(f"Unsupported primitive op {node.op_type!r} in node {node.op_id}")
            for inp in node.inputs:
                if inp not in defined:
                    raise ValueError(
                        f"Node {node.op_id} consumes undefined tensor {inp!r} (violates SSA order)"
                    )
            for out in node.outputs:
                if out in defined:
                    raise ValueError(f"Duplicate SSA definition of tensor {out!r} in node {node.op_id}")
                if out not in self.tensors:
                    raise ValueError(f"Missing TensorDesc for output {out!r} in node {node.op_id}")
                defined.add(out)
        for out in self.outputs:
            if out not in defined:
                raise ValueError(f"Graph output {out!r} is not produced by any node")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the graph to a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "batch_size": self.batch_size,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "tensors": {k: asdict(v) for k, v in self.tensors.items()},
            "nodes": [asdict(n) for n in self.nodes],
            "folded_transforms": list(self.folded_transforms),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ATGraph":
        """Reconstruct an ``ATGraph`` from a serialized dictionary."""
        return cls(
            model_name=d["model_name"],
            batch_size=int(d["batch_size"]),
            inputs=list(d["inputs"]),
            outputs=list(d["outputs"]),
            tensors={k: TensorDesc(**v) for k, v in d["tensors"].items()},
            nodes=[OpNode(**n) for n in d["nodes"]],
            folded_transforms=list(d.get("folded_transforms", [])),
            metadata=dict(d.get("metadata", {})),
        )

    def save(self, path: Path) -> None:
        """Validate and write the graph as formatted JSON."""
        self.validate()
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ATGraph":
        """Load and validate an ``ATGraph`` from a JSON file."""
        g = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        g.validate()
        return g
