# SPDX-License-Identifier: Apache-2.0
"""Lazy zero-copy parameter store for multi-billion-parameter AT-Graph v2 models.

Indexes parameters from in-memory NumPy arrays, PyTorch modules, or sharded
``.safetensors`` checkpoints using header-only parsing so host RSS stays well
under 1 GiB even for multi-billion-parameter checkpoints. Symbolic transform
chains (transpose, slice, reshape, cast, scale, pad, concat) are recorded on
``ParamRef`` descriptors and evaluated on demand one tensor at a time during
materialization.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

VALID_DTYPES = frozenset({"fp32", "bf16", "fp16", "int8", "uint8", "fp64"})
VALID_SOURCE_KINDS = frozenset({"memory", "safetensors", "lazy_fn"})
VALID_TRANSFORM_KINDS = frozenset({
    "transpose",
    "slice",
    "reshape",
    "cast",
    "scale",
    "pad",
    "concat",
})

_DTYPE_ALIASES: Dict[str, str] = {
    "fp32": "fp32",
    "f32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "int8": "int8",
    "i8": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "fp64": "fp64",
    "f64": "fp64",
    "float64": "fp64",
    "double": "fp64",
}

_DTYPE_ITEMSIZE: Dict[str, int] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "int8": 1,
    "uint8": 1,
    "fp64": 8,
}

_SAFETENSORS_DTYPE_TO_NUMPY: Dict[str, str] = {
    "fp32": "<f4",
    "fp16": "<f2",
    "bf16": "<u2",
    "int8": "<i1",
    "uint8": "<u1",
    "fp64": "<f8",
}

_DTYPE_TO_NUMPY: Dict[str, np.dtype] = {
    "fp32": np.dtype(np.float32),
    "fp16": np.dtype(np.float16),
    "bf16": np.dtype(np.float32),
    "int8": np.dtype(np.int8),
    "uint8": np.dtype(np.uint8),
    "fp64": np.dtype(np.float64),
}


def normalize_dtype(dtype: Union[str, np.dtype, type]) -> str:
    """Normalize a dtype string or NumPy dtype into canonical ParamStore naming."""
    if isinstance(dtype, str):
        key = dtype.strip().lower()
    else:
        key = np.dtype(dtype).name.lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported parameter dtype {dtype!r}")
    return _DTYPE_ALIASES[key]


def dtype_itemsize(dtype: str) -> int:
    """Return byte width of one element for a canonical parameter dtype."""
    return _DTYPE_ITEMSIZE[normalize_dtype(dtype)]


def shape_numel(shape: Sequence[int]) -> int:
    """Return total element count for a static tensor shape."""
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def bf16_uint16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian BF16 uint16 values to IEEE-754 FP32 in pure NumPy."""
    u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def fp32_to_bf16_uint16(arr: np.ndarray) -> np.ndarray:
    """Round FP32 values to IEEE-754 BF16 uint16 using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    return np.where(is_nan, np.uint32(0x7FC0), rounded).astype(np.uint16)


def round_fp32_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Quantize an array to BF16 precision and return its FP32 representation."""
    return bf16_uint16_to_fp32(fp32_to_bf16_uint16(arr))


def _resolve_target_numpy_dtype(dtype: Optional[Union[np.dtype, type, str]]) -> Optional[np.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, str):
        canon = normalize_dtype(dtype)
        return _DTYPE_TO_NUMPY[canon]
    return np.dtype(dtype)


def _infer_transform_meta(
    shape: Tuple[int, ...],
    dtype: str,
    op: "TransformOp",
    store: Optional["ParamStore"] = None,
) -> Tuple[Tuple[int, ...], str]:
    """Infer resulting (shape, dtype) after applying a single TransformOp."""
    kind = op.kind
    p = op.params
    if kind == "transpose":
        axes = p.get("axes", p.get("perm"))
        if axes is not None:
            new_shape = tuple(shape[int(ax)] for ax in axes)
        elif "dim0" in p and "dim1" in p:
            d0 = int(p["dim0"]) % len(shape)
            d1 = int(p["dim1"]) % len(shape)
            dims = list(shape)
            dims[d0], dims[d1] = dims[d1], dims[d0]
            new_shape = tuple(dims)
        else:
            new_shape = tuple(reversed(shape))
        return new_shape, dtype

    if kind == "slice":
        dims = list(shape)
        if "slices" in p:
            specs = p["slices"]
            new_dims: List[int] = []
            for idx, dim_size in enumerate(dims):
                if idx >= len(specs) or specs[idx] is None:
                    new_dims.append(dim_size)
                elif isinstance(specs[idx], int):
                    continue
                else:
                    spec = specs[idx]
                    start = spec[0] if len(spec) > 0 else None
                    stop = spec[1] if len(spec) > 1 else None
                    step = spec[2] if len(spec) > 2 else None
                    new_dims.append(len(range(*slice(start, stop, step).indices(dim_size))))
            return tuple(new_dims), dtype
        axis = int(p.get("axis", p.get("dim", 0))) % len(dims)
        start = p.get("start")
        stop = p.get("stop", p.get("end"))
        step = p.get("step")
        dims[axis] = len(range(*slice(start, stop, step).indices(dims[axis])))
        return tuple(dims), dtype

    if kind == "reshape":
        target = [int(d) for d in p["shape"]]
        if -1 in target:
            if target.count(-1) > 1:
                raise ValueError(f"Reshape transform may have at most one -1 dimension: {target}")
            known = 1
            for d in target:
                if d != -1:
                    known *= d
            total = shape_numel(shape)
            if known == 0 or total % known != 0:
                raise ValueError(f"Cannot reshape {shape} into {target}")
            target[target.index(-1)] = total // known
        return tuple(target), dtype

    if kind == "cast":
        return shape, normalize_dtype(p["dtype"])

    if kind == "scale":
        return shape, dtype

    if kind == "pad":
        pad_width = p["pad_width"]
        dims = list(shape)
        if pad_width and isinstance(pad_width[0], int):
            if len(pad_width) != 2:
                raise ValueError(f"Flat pad_width must have 2 elements, got {pad_width}")
            dims[-1] += int(pad_width[0]) + int(pad_width[1])
        else:
            for idx, pair in enumerate(pad_width):
                dims[idx] += int(pair[0]) + int(pair[1])
        return tuple(dims), dtype

    if kind == "concat":
        axis = int(p.get("axis", 0)) % len(shape)
        others: List[str] = []
        if "others" in p:
            others.extend(p["others"])
        elif "other" in p:
            others.append(p["other"])
        if store is not None and others:
            dims = list(shape)
            for other_name in others:
                dims[axis] += store.ref(other_name).shape[axis]
            return tuple(dims), dtype
        return shape, dtype

    raise ValueError(f"Unsupported transform kind {kind!r}")


@dataclass
class TransformOp:
    """Symbolic lazy parameter transformation applied during materialization."""

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in VALID_TRANSFORM_KINDS:
            raise ValueError(
                f"Unsupported TransformOp kind {self.kind!r}; expected one of {sorted(VALID_TRANSFORM_KINDS)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this transform operation to a JSON-compatible dictionary."""
        return {"kind": self.kind, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TransformOp":
        """Reconstruct a ``TransformOp`` from a serialized dictionary."""
        return cls(kind=str(d["kind"]), params=dict(d.get("params", {})))


@dataclass
class ParamRef:
    """Metadata descriptor for one parameter stored lazily in a ``ParamStore``."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    source_kind: str
    file_path: Optional[str] = None
    byte_offset: int = 0
    byte_length: int = 0
    transforms: List[TransformOp] = field(default_factory=list)
    raw_shape: Optional[Tuple[int, ...]] = None
    raw_dtype: Optional[str] = None
    base_names: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.shape = tuple(int(d) for d in self.shape)
        self.dtype = normalize_dtype(self.dtype)
        if self.source_kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Unsupported source_kind {self.source_kind!r}; expected one of {sorted(VALID_SOURCE_KINDS)}"
            )
        if self.raw_shape is None:
            self.raw_shape = self.shape
        else:
            self.raw_shape = tuple(int(d) for d in self.raw_shape)
        if self.raw_dtype is None:
            self.raw_dtype = self.dtype
        else:
            self.raw_dtype = normalize_dtype(self.raw_dtype)
        self.base_names = tuple(self.base_names)
        self.byte_offset = int(self.byte_offset)
        self.byte_length = int(self.byte_length)

    @property
    def nbytes(self) -> int:
        """Logical byte footprint of this parameter in its current shape and dtype."""
        return shape_numel(self.shape) * dtype_itemsize(self.dtype)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize descriptor metadata to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "source_kind": self.source_kind,
            "file_path": self.file_path,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "transforms": [op.to_dict() for op in self.transforms],
            "raw_shape": list(self.raw_shape) if self.raw_shape is not None else list(self.shape),
            "raw_dtype": self.raw_dtype if self.raw_dtype is not None else self.dtype,
            "base_names": list(self.base_names),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParamRef":
        """Reconstruct a ``ParamRef`` from a serialized dictionary."""
        return cls(
            name=str(d["name"]),
            shape=tuple(int(x) for x in d["shape"]),
            dtype=str(d["dtype"]),
            source_kind=str(d["source_kind"]),
            file_path=d.get("file_path"),
            byte_offset=int(d.get("byte_offset", 0)),
            byte_length=int(d.get("byte_length", 0)),
            transforms=[TransformOp.from_dict(op) for op in d.get("transforms", [])],
            raw_shape=(
                tuple(int(x) for x in d["raw_shape"])
                if d.get("raw_shape") is not None
                else None
            ),
            raw_dtype=str(d["raw_dtype"]) if d.get("raw_dtype") is not None else None,
            base_names=tuple(d.get("base_names", ())),
        )


class ParamStore:
    """Lazy zero-copy parameter store supporting memory, PyTorch, and safetensors sources."""

    def __init__(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._refs: Dict[str, ParamRef] = {}
        self._arrays: Dict[str, np.ndarray] = {}
        self._lazy_fns: Dict[str, Callable[[], np.ndarray]] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @classmethod
    def from_dict(cls, arrays: Dict[str, np.ndarray]) -> "ParamStore":
        """Build a ``ParamStore`` backed by references to existing NumPy arrays."""
        store = cls()
        for name, arr in arrays.items():
            store.register_array(name, arr)
        return store

    @classmethod
    def from_torch_module(cls, module: Any) -> "ParamStore":
        """Build a ``ParamStore`` indexing a PyTorch module's ``state_dict`` lazily.

        No parameter tensor is copied or converted to FP32 until ``materialize()``
        is called on that individual parameter.
        """
        import torch

        torch_dtype_map = {
            torch.float32: "fp32",
            torch.bfloat16: "bf16",
            torch.float16: "fp16",
            torch.int8: "int8",
            torch.uint8: "uint8",
            torch.float64: "fp64",
        }
        store = cls()
        state = module.state_dict(keep_vars=False)
        for name, tensor in state.items():
            if tensor.dtype not in torch_dtype_map:
                raise ValueError(f"Unsupported torch dtype {tensor.dtype} for parameter {name!r}")
            canon_dtype = torch_dtype_map[tensor.dtype]
            shape = tuple(int(d) for d in tensor.shape)

            def _make_loader(t: Any, dt: str) -> Callable[[], np.ndarray]:
                def _load() -> np.ndarray:
                    cpu_t = t.detach().cpu()
                    if dt == "bf16":
                        return cpu_t.to(torch.float32).numpy().copy()
                    return cpu_t.numpy().copy()

                return _load

            store.register_lazy(
                name=name,
                shape=shape,
                dtype=canon_dtype,
                loader=_make_loader(tensor, canon_dtype),
                byte_length=shape_numel(shape) * dtype_itemsize(canon_dtype),
            )
        return store

    @classmethod
    def from_safetensors(
        cls,
        paths: Union[str, Path, Sequence[Union[str, Path]]],
    ) -> "ParamStore":
        """Index one or more ``.safetensors`` files by reading only their JSON headers.

        Accepts a single file path, a sequence of shard paths, or a
        ``.safetensors.index.json`` shard index file. Tensor payload bytes are
        never read into RAM until ``materialize(name)`` is invoked.
        """
        if isinstance(paths, (str, Path)):
            single = Path(paths)
            if single.name.endswith(".index.json"):
                index_data = json.loads(single.read_text(encoding="utf-8"))
                weight_map = index_data.get("weight_map", {})
                shard_names = sorted(set(weight_map.values()))
                file_paths = [single.parent / shard for shard in shard_names]
            else:
                file_paths = [single]
        else:
            file_paths = [Path(p) for p in paths]

        if not file_paths:
            raise ValueError("from_safetensors requires at least one file path")

        store = cls()
        for fpath in file_paths:
            resolved = str(fpath.resolve())
            file_size = os.path.getsize(resolved)
            if file_size < 8:
                raise ValueError(f"Invalid safetensors file (too small): {resolved}")
            with open(resolved, "rb") as fh:
                header_len_bytes = fh.read(8)
                (header_len,) = struct.unpack("<Q", header_len_bytes)
                if 8 + header_len > file_size:
                    raise ValueError(
                        f"Safetensors header length {header_len} exceeds file size {file_size}: {resolved}"
                    )
                header_raw = fh.read(header_len)

            header = json.loads(header_raw.decode("utf-8"))
            data_base = 8 + header_len
            for tensor_name, entry in header.items():
                if tensor_name == "__metadata__":
                    if isinstance(entry, dict):
                        store.metadata.setdefault("safetensors_metadata", {}).update(entry)
                    continue
                dtype_str = normalize_dtype(entry["dtype"])
                shape = tuple(int(d) for d in entry["shape"])
                begin, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
                abs_offset = data_base + begin
                byte_len = end - begin
                if begin < 0 or end < begin or data_base + end > file_size:
                    raise ValueError(
                        f"Invalid data_offsets [{begin}, {end}) for tensor {tensor_name!r} in {resolved}"
                    )
                expected_bytes = shape_numel(shape) * dtype_itemsize(dtype_str)
                if byte_len != expected_bytes:
                    raise ValueError(
                        f"Tensor {tensor_name!r} byte_length {byte_len} != expected {expected_bytes}"
                    )
                if tensor_name in store._refs:
                    raise ValueError(f"Duplicate parameter {tensor_name!r} across safetensors shards")
                store._refs[tensor_name] = ParamRef(
                    name=tensor_name,
                    shape=shape,
                    dtype=dtype_str,
                    source_kind="safetensors",
                    file_path=resolved,
                    byte_offset=abs_offset,
                    byte_length=byte_len,
                    transforms=[],
                    raw_shape=shape,
                    raw_dtype=dtype_str,
                )
        return store

    def register_array(self, name: str, arr: np.ndarray) -> ParamRef:
        """Register an in-memory NumPy array without copying its backing buffer."""
        np_arr = np.asarray(arr)
        canon_dtype = normalize_dtype(np_arr.dtype)
        shape = tuple(int(d) for d in np_arr.shape)
        ref = ParamRef(
            name=name,
            shape=shape,
            dtype=canon_dtype,
            source_kind="memory",
            file_path=None,
            byte_offset=0,
            byte_length=int(np_arr.nbytes),
            transforms=[],
            raw_shape=shape,
            raw_dtype=canon_dtype,
        )
        self._refs[name] = ref
        self._arrays[name] = np_arr
        self._lazy_fns.pop(name, None)
        return ref

    def register_lazy(
        self,
        name: str,
        shape: Sequence[int],
        dtype: str,
        loader: Callable[[], np.ndarray],
        byte_length: int = 0,
    ) -> ParamRef:
        """Register a lazily evaluated parameter backed by a zero-arg callable."""
        canon_dtype = normalize_dtype(dtype)
        shape_t = tuple(int(d) for d in shape)
        blen = int(byte_length) if byte_length > 0 else shape_numel(shape_t) * dtype_itemsize(canon_dtype)
        ref = ParamRef(
            name=name,
            shape=shape_t,
            dtype=canon_dtype,
            source_kind="lazy_fn",
            file_path=None,
            byte_offset=0,
            byte_length=blen,
            transforms=[],
            raw_shape=shape_t,
            raw_dtype=canon_dtype,
        )
        self._refs[name] = ref
        self._lazy_fns[name] = loader
        self._arrays.pop(name, None)
        return ref

    def register_derived(
        self,
        name: str,
        base_names: Sequence[str],
        transforms: Sequence[TransformOp],
        shape: Sequence[int],
        dtype: str = "fp32",
    ) -> ParamRef:
        """Register a derived parameter computed lazily from one or more base parameters."""
        bases = tuple(base_names)
        if not bases:
            raise ValueError(f"Derived parameter {name!r} requires at least one base parameter")
        for b in bases:
            if b not in self._refs:
                raise KeyError(f"Derived parameter {name!r} references unknown base {b!r}")
        canon_dtype = normalize_dtype(dtype)
        shape_t = tuple(int(d) for d in shape)
        ops = list(transforms)
        ref = ParamRef(
            name=name,
            shape=shape_t,
            dtype=canon_dtype,
            source_kind="lazy_fn",
            file_path=None,
            byte_offset=0,
            byte_length=shape_numel(shape_t) * dtype_itemsize(canon_dtype),
            transforms=ops,
            raw_shape=self._refs[bases[0]].shape if len(bases) == 1 else shape_t,
            raw_dtype=self._refs[bases[0]].dtype if len(bases) == 1 else canon_dtype,
            base_names=bases,
        )
        self._refs[name] = ref
        self._arrays.pop(name, None)
        self._lazy_fns.pop(name, None)
        return ref

    def add_transform(self, name: str, op: TransformOp) -> ParamRef:
        """Append a lazy ``TransformOp`` to an existing parameter descriptor."""
        ref = self.ref(name)
        new_shape, new_dtype = _infer_transform_meta(ref.shape, ref.dtype, op, store=self)
        ref.transforms.append(op)
        ref.shape = new_shape
        ref.dtype = new_dtype
        return ref

    def contains(self, name: str) -> bool:
        """Return True if ``name`` is registered in this store."""
        return name in self._refs

    def __contains__(self, name: str) -> bool:
        return name in self._refs

    def __len__(self) -> int:
        return len(self._refs)

    def keys(self) -> List[str]:
        """Return registered parameter names in insertion order."""
        return list(self._refs.keys())

    def ref(self, name: str) -> ParamRef:
        """Return the ``ParamRef`` descriptor for ``name``."""
        if name not in self._refs:
            raise KeyError(f"Parameter {name!r} not found in ParamStore")
        return self._refs[name]

    def total_bytes(self) -> int:
        """Return total logical byte size across all registered parameter descriptors."""
        return sum(r.nbytes for r in self._refs.values())

    def _load_raw_safetensors(self, ref: ParamRef) -> np.ndarray:
        if ref.file_path is None:
            raise RuntimeError(f"Safetensors parameter {ref.name!r} has no file_path")
        raw_shape = ref.raw_shape if ref.raw_shape is not None else ref.shape
        raw_dtype = ref.raw_dtype if ref.raw_dtype is not None else ref.dtype
        numel = shape_numel(raw_shape)
        np_fmt = _SAFETENSORS_DTYPE_TO_NUMPY[raw_dtype]

        if numel == 0:
            out_dt = np.float32 if raw_dtype == "bf16" else np.dtype(np_fmt)
            return np.empty(raw_shape, dtype=out_dt)

        with open(ref.file_path, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                view: Optional[np.ndarray] = None
                try:
                    view = np.frombuffer(mm, dtype=np_fmt, count=numel, offset=ref.byte_offset)
                    if raw_dtype == "bf16":
                        arr = bf16_uint16_to_fp32(view).reshape(raw_shape)
                    else:
                        arr = np.array(view.reshape(raw_shape), copy=True)
                finally:
                    # Release PEP-3118 buffer export before closing mmap.
                    del view
        return arr

    def _apply_transform(self, arr: np.ndarray, op: TransformOp) -> np.ndarray:
        kind = op.kind
        p = op.params

        if kind == "transpose":
            axes = p.get("axes", p.get("perm"))
            if axes is not None:
                return np.transpose(arr, tuple(int(a) for a in axes))
            if "dim0" in p and "dim1" in p:
                return np.swapaxes(arr, int(p["dim0"]), int(p["dim1"]))
            return arr.T

        if kind == "slice":
            if "slices" in p:
                index: List[Any] = []
                for spec in p["slices"]:
                    if spec is None:
                        index.append(slice(None))
                    elif isinstance(spec, int):
                        index.append(spec)
                    else:
                        start = spec[0] if len(spec) > 0 else None
                        stop = spec[1] if len(spec) > 1 else None
                        step = spec[2] if len(spec) > 2 else None
                        index.append(slice(start, stop, step))
                return arr[tuple(index)]
            axis = int(p.get("axis", p.get("dim", 0))) % arr.ndim
            start = p.get("start")
            stop = p.get("stop", p.get("end"))
            step = p.get("step")
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(start, stop, step)
            return arr[tuple(sl)]

        if kind == "reshape":
            return arr.reshape(tuple(int(d) for d in p["shape"]))

        if kind == "cast":
            canon = normalize_dtype(p["dtype"])
            if canon == "bf16":
                return round_fp32_to_bf16(arr)
            return arr.astype(_DTYPE_TO_NUMPY[canon])

        if kind == "scale":
            factor = p.get("factor", p.get("scale"))
            if factor is None:
                raise ValueError("Scale transform requires 'factor' or 'scale' param")
            if isinstance(factor, (list, tuple, np.ndarray)):
                fac_arr = np.asarray(factor, dtype=np.float64)
                if "axis" in p and fac_arr.ndim == 1:
                    axis = int(p["axis"]) % arr.ndim
                    bcast = [1] * arr.ndim
                    bcast[axis] = fac_arr.shape[0]
                    fac_arr = fac_arr.reshape(bcast)
                return (arr.astype(np.float64) * fac_arr).astype(np.float32)
            return (arr.astype(np.float64) * float(factor)).astype(np.float32)

        if kind == "pad":
            pad_width = p["pad_width"]
            if pad_width and isinstance(pad_width[0], int):
                pw = [(0, 0)] * (arr.ndim - 1) + [(int(pad_width[0]), int(pad_width[1]))]
            else:
                pw = [(int(pair[0]), int(pair[1])) for pair in pad_width]
            mode = str(p.get("mode", "constant"))
            if mode == "constant":
                val = p.get("constant_values", p.get("value", 0.0))
                return np.pad(arr, pw, mode=mode, constant_values=val)
            return np.pad(arr, pw, mode=mode)

        if kind == "concat":
            axis = int(p.get("axis", 0))
            others: List[str] = []
            if "others" in p:
                others.extend(p["others"])
            elif "other" in p:
                others.append(p["other"])
            if not others:
                return arr
            pieces = [arr] + [self.materialize(o, dtype=arr.dtype) for o in others]
            return np.concatenate(pieces, axis=axis)

        raise ValueError(f"Unsupported transform kind {kind!r}")

    def materialize(
        self,
        name: str,
        dtype: Optional[Union[np.dtype, type, str]] = np.float32,
    ) -> np.ndarray:
        """Stream and materialize a single tensor without caching it in RAM."""
        ref = self.ref(name)
        transforms = list(ref.transforms)

        if ref.base_names:
            if len(ref.base_names) == 1:
                arr = self.materialize(ref.base_names[0], dtype=None)
            else:
                if not transforms or transforms[0].kind != "concat":
                    raise ValueError(
                        f"Multi-base derived parameter {name!r} must start with a 'concat' transform"
                    )
                concat_op = transforms.pop(0)
                axis = int(concat_op.params.get("axis", 0))
                parts = [self.materialize(b, dtype=None) for b in ref.base_names]
                arr = np.concatenate(parts, axis=axis)
        elif ref.source_kind == "safetensors":
            arr = self._load_raw_safetensors(ref)
        elif ref.source_kind == "memory":
            if name not in self._arrays:
                raise RuntimeError(
                    f"Memory-backed parameter {name!r} is not attached (manifest-only ParamStore)"
                )
            arr = self._arrays[name]
        elif ref.source_kind == "lazy_fn":
            if name not in self._lazy_fns:
                raise RuntimeError(
                    f"Lazy parameter {name!r} has no loader attached (manifest-only ParamStore)"
                )
            arr = self._lazy_fns[name]()
        else:
            raise ValueError(f"Unsupported source_kind {ref.source_kind!r}")

        for op in transforms:
            arr = self._apply_transform(arr, op)

        target_dt = _resolve_target_numpy_dtype(dtype)
        if target_dt is not None:
            if isinstance(dtype, str) and normalize_dtype(dtype) == "bf16":
                arr = round_fp32_to_bf16(arr)
            elif arr.dtype != target_dt:
                arr = arr.astype(target_dt)
            elif (
                ref.source_kind == "memory"
                and name in self._arrays
                and np.shares_memory(arr, self._arrays[name])
            ):
                arr = np.array(arr, dtype=target_dt, copy=True)

        return np.ascontiguousarray(arr)

    def materialize_iter(
        self,
        names: Optional[Sequence[str]] = None,
        dtype: Optional[Union[np.dtype, type, str]] = np.float32,
    ) -> Iterator[Tuple[str, np.ndarray]]:
        """Yield ``(name, array)`` pairs one tensor at a time for streaming emission."""
        target_names = list(self._refs.keys()) if names is None else list(names)
        for name in target_names:
            yield name, self.materialize(name, dtype=dtype)

    def to_manifest(self) -> Dict[str, Any]:
        """Serialize store metadata and parameter descriptors without raw weight bytes."""
        return {
            "version": "2.0",
            "metadata": dict(self.metadata),
            "params": {name: ref.to_dict() for name, ref in self._refs.items()},
        }

    @classmethod
    def from_manifest(cls, manifest: Dict[str, Any]) -> "ParamStore":
        """Reconstruct a ``ParamStore`` from a serialized JSON manifest dictionary."""
        store = cls(metadata=manifest.get("metadata", {}))
        for name, ref_dict in manifest.get("params", {}).items():
            ref = ParamRef.from_dict(ref_dict)
            store._refs[name] = ref
        return store
