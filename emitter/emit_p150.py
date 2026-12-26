# SPDX-License-Identifier: Apache-2.0
"""Stage 5: AT-Emit for Blackhole p150 (Descriptor-Driven Persistent Megakernel).

From ONE AT-Verify-approved ATSchedule and folded FP32 parameters, emits ALL
four synchronized lockstep artifacts:
  1. Model-specialized bare-metal Persistent Megakernel header (`model_schedule_gen.h`)
     + programmable 32-lane SFPU library (`kernels_auturbo_gen.sfpu`) + SFPI RISC-V
     compilation of BRISC & resident 3-TRISC ELFs + Gate 0 static ELF/SFPU checks.
  2. Auto-generated Flat-L1 Bit-Exact Host Device Proxy covering all 5 orthogonal
     opcodes (`LINEAR_FUSED`, `NORM`, `ROPE`, `FLASH_ATTN`, `GATED_ACT`) bit-for-bit.
  3. Binary weight & aux-table image (`<model>.ttimg`, v2) packed in Blackhole
     16x16 strip layout (BF16/BFP8/BFP4) + FP32 biases + precomputed RoPE tables.
  4. Zero-tt-metal standalone host executable (`auturbo_run`) supporting `--sim`,
     `--device`, `--proxy-only`, `--check`, `--profile`, `--bench`, and Host DMA.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from emitter.sfpu_codegen import compile_model_sfpu_library
from ir.at_schedule import ATSchedule
from targets.target_spec import TargetSpec


ROOT = Path(__file__).resolve().parent.parent

FMT_CODE = {"BF16": 5, "BFP8": 6, "BFP4": 7}
ACT_CODE = {"NONE": 0, "GELU": 1, "SILU": 2, "RELU": 3, "SWIGLU_GU": 4, "GEGLU_GU": 5}
NORM_CODE = {"NONE": 0, "LAYERNORM": 1, "RMSNORM": 2}
KOP_CODE = {
    "LINEAR_FUSED": 0, "NORM": 1, "ROPE": 2, "FLASH_ATTN": 3,
    "GATED_ACT": 4, "IM2COL": 5, "CONCAT_C": 6, "BMM": 7,
    "POOL2D": 8, "RESIZE": 9, "GRID_SAMPLE": 10, "GATHER": 11,
    "ADARMS_NORM": 12, "DRAM_SPILL": 13, "DRAM_LOAD": 14,
    "CONV2D_STREAM": 15, "FOCUS_S2D": 16,
    "SLICE": 17, "TRANSPOSE": 18,
}
ROPE_STYLE_CODE = {"THETA": 0, "HALF_SPLIT": 1, "ROTATE_HALF": 2}
GATED_CODE = {
    "NONE": 0, "SWIGLU": 1, "GEGLU": 2, "MUL": 3, "ADD": 4, "RELU": 5, "SILU": 6, "GELU": 7,
    "SIGMOID": 8, "SOFTMAX": 9, "CONCAT_M": 10,
    "DIV": 11, "RSQRT": 12, "RCP": 13, "EXP": 14, "LOG": 15, "TANH": 16, "SUB": 17, "SQUARE": 18,
    "SCALE": 19, "ADD_CONST": 20, "CLAMP": 21, "NEG": 22,
    "MAX": 0, "AVG": 1, "AVG_NOPAD": 2,
    "NEAREST": 0, "BILINEAR": 1, "BILINEAR_AC": 2,
    "ZEROS": 0, "BORDER": 1, "ZEROS_AC": 2, "BORDER_AC": 3,
    "ZEROS_NCHW": 4, "BORDER_NCHW": 5, "ZEROS_AC_NCHW": 6, "BORDER_AC_NCHW": 7,
    "IDX_FP32": 0, "IDX_U32": 1, "CONST_IDX": 2,
    "BCAST": 0, "PER_ROW": 1,
    "CH0": 0, "CH1": 1, "CH2": 2, "CH3": 3, "CH4": 4, "CH5": 5, "CH6": 6, "CH7": 7,
}


def _gated_mode_code(mode: str | int) -> int:
    if isinstance(mode, int):
        return mode
    key = str(mode).upper()
    if key in GATED_CODE:
        return GATED_CODE[key]
    return int(key)


def _rope_style_code(style: str | int) -> int:
    if isinstance(style, int):
        return style
    key = str(style).upper()
    if key in ROPE_STYLE_CODE:
        return ROPE_STYLE_CODE[key]
    return int(key)


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _pack_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 matching at_pack_bf16 bit-for-bit."""
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    return np.where(is_nan, np.uint32(0x7FC0), rounded).astype(np.uint16)


def _bh_pack_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-half-away-from-zero FP32 -> BF16 uint16 matching at_bh_pack_bf16 bit-for-bit."""
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    clamped = np.where(is_nan, (u & np.uint32(0x80000000)) | np.uint32(0x7F800000), u)
    val = (clamped + np.uint32(0x8000)) >> np.uint32(16)
    val = np.where((val & np.uint32(0x7FFF)) < np.uint32(0x80), np.uint32(0), val)
    return val.astype(np.uint16)


def _round_shift_u32(mant: np.ndarray, d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mant, dtype=np.uint32)
    z = d == 0
    out[z] = mant[z]
    mid = (d > 0) & (d <= 16)
    if np.any(mid):
        dm = d[mid]
        mm = mant[mid]
        q = mm >> dm
        rem = mm & ((np.uint32(1) << dm) - np.uint32(1))
        half = np.uint32(1) << (dm - np.uint32(1))
        inc = ((rem > half) | ((rem == half) & ((q & np.uint32(1)) != 0))).astype(np.uint32)
        out[mid] = q + inc
    return out


def pack_strip_16(w_rows: np.ndarray, k_padded: int, fmt: str) -> bytes:
    """Pack a [16, k_padded] FP32 weight strip into Blackhole hardware strip layout."""
    assert w_rows.shape == (16, k_padded)
    kt = k_padded // 16

    if fmt == "BF16":
        bf16 = _pack_bf16_u16(w_rows)
        reshaped = bf16.reshape(16, kt, 16).transpose(1, 2, 0)
        return np.ascontiguousarray(reshaped, dtype="<u2").tobytes()

    # Blackhole BFP Unpacker enforces first_datum + count <= 65536 (256 faces = 4,096 cols).
    # Chunk strips >256 k_tiles into sequential <=256-tile sub-strips of identical total size.
    if kt > 256:
        parts = []
        for kb in range(0, kt, 256):
            kc = min(256, kt - kb)
            parts.append(pack_strip_16(w_rows[:, kb * 16 : (kb + kc) * 16], kc * 16, fmt))
        return b"".join(parts)

    bf16 = _pack_bf16_u16(w_rows)
    four = (fmt == "BFP4")
    faces = bf16.reshape(16, kt, 16).transpose(1, 0, 2).astype(np.uint32)
    exps_all = (faces >> np.uint32(7)) & np.uint32(255)
    emax = exps_all.max(axis=2)
    signs = faces >> np.uint32(15)
    valid = (exps_all != 0) & (exps_all != 255)
    mant = np.uint32(0x80) | (faces & np.uint32(0x7F))
    shift = (emax[:, :, None] - exps_all) + np.uint32(5 if four else 1)
    m = np.where(valid, _round_shift_u32(mant, shift), np.uint32(0))
    m = np.minimum(m, np.uint32(7 if four else 127))
    packed = np.where(m != 0, (signs << np.uint32(3 if four else 7)) | m, np.uint32(0)).astype(np.uint8)

    exps_bytes = np.ascontiguousarray(emax.astype(np.uint8)).tobytes()
    if four:
        even = packed[:, :, 0::2]
        odd = packed[:, :, 1::2]
        nib = (even | (odd << np.uint8(4))).astype(np.uint8)
        datums_bytes = np.ascontiguousarray(nib).tobytes()
    else:
        datums_bytes = np.ascontiguousarray(packed).tobytes()
    return exps_bytes + datums_bytes


def _precompute_rope_table(seq: int, head_dim: int, theta: float) -> bytes:
    """Precompute FP32 [seq, head_dim] where row r = [cos(r*f_0..half-1), sin(r*f_0..half-1)]."""
    pos = np.arange(seq, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    ang = pos * inv_freq[None, :]
    table = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
    return np.ascontiguousarray(table, dtype="<f4").tobytes()


def _get_field_any(obj: Any, names: Tuple[str, ...], default: Any = 0) -> Any:
    if obj is None:
        return default
    is_dict = isinstance(obj, dict)
    for name in names:
        if is_dict:
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return default


def _tier3_tensor_map(schedule: ATSchedule) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    sources = [
        getattr(schedule, "dram_tensors", None),
        schedule.summary.get("dram_tensors") if isinstance(schedule.summary, dict) else None,
        schedule.summary.get("tier3_tensors") if isinstance(schedule.summary, dict) else None,
        schedule.summary.get("tier3_row_stripes") if isinstance(schedule.summary, dict) else None,
    ]
    for src in sources:
        if isinstance(src, dict):
            for k, v in src.items():
                if k not in out:
                    out[str(k)] = v
        elif isinstance(src, list):
            for item in src:
                tname = _get_field_any(item, ("tensor_name", "name"), "")
                if tname and str(tname) not in out:
                    out[str(tname)] = item
    return out


def _slot_dram_info(
    lyr: Any,
    slot: str,
    tmap: Dict[str, Any],
) -> Tuple[bool, int, int, int]:
    """Return ``(in_dram, dram_base, row_stride, rows_per_stripe)`` for a layer slot."""
    if slot == "res":
        flag_names = ("res_in_dram", "residual_in_dram")
        place_names = ("res_placement", "residual_placement")
        base_names = ("res_dram_base", "residual_dram_base")
        stride_names = ("res_row_stride", "res_dram_row_stride", "res_dram_stride", "residual_row_stride", "residual_dram_stride")
        rps_names = ("res_rows_per_stripe", "res_dram_rows_per_stripe", "res_dram_rps", "residual_rows_per_stripe")
        tname = getattr(lyr, "residual_tensor", None)
    else:
        flag_names = (f"{slot}_in_dram",)
        place_names = (f"{slot}_placement",)
        base_names = (f"{slot}_dram_base",)
        stride_names = (f"{slot}_row_stride", f"{slot}_dram_row_stride", f"{slot}_dram_stride", f"{slot}_dram_stripe_bytes")
        rps_names = (f"{slot}_rows_per_stripe", f"{slot}_dram_rows_per_stripe", f"{slot}_dram_rps")
        if slot == "in":
            tname = getattr(lyr, "input_tensor", None)
        elif slot == "out":
            tname = getattr(lyr, "output_tensor", None)
        elif slot == "src1":
            tname = getattr(lyr, "src1_tensor", None)
        elif slot == "src2":
            tname = getattr(lyr, "src2_tensor", None)
        else:
            tname = None

    in_dram = bool(_get_field_any(lyr, flag_names, False))
    if not in_dram:
        pl = str(_get_field_any(lyr, place_names, ""))
        in_dram = (pl == "DRAM_RESIDENT")

    base = int(_get_field_any(lyr, base_names, 0))
    stride = int(_get_field_any(lyr, stride_names, 0))
    rps = int(_get_field_any(lyr, rps_names, 0))

    meta = tmap.get(str(tname)) if tname else None
    if meta is not None:
        if not in_dram:
            in_dram = bool(_get_field_any(meta, ("in_dram",), True))
        if base == 0:
            base = int(_get_field_any(meta, ("dram_base", "base", "dram_offset"), 0))
        if stride == 0:
            stride = int(_get_field_any(meta, ("row_stride", "dram_row_stride", "stripe_bytes", "stride"), 0))
        if rps == 0:
            rps = int(_get_field_any(meta, ("rows_per_stripe", "rps"), 0))

    if not in_dram:
        return (False, 0, 0, 1)
    rps = max(1, rps)
    assert stride >= 2048 and (stride % 64) == 0, (
        f"step {lyr.step_idx} slot {slot}: Tier-3 row_stride={stride} violates SYS-1419 (>=2048 & 64B aligned)"
    )
    assert (base % 64) == 0, (
        f"step {lyr.step_idx} slot {slot}: Tier-3 dram_base=0x{base:x} must be 64B aligned"
    )
    return (True, base, stride, rps)


def _schedule_has_tier3_act(schedule: ATSchedule) -> bool:
    if (
        bool(getattr(schedule, "input_in_dram", False))
        or bool(getattr(schedule, "output_in_dram", False))
        or bool(getattr(schedule, "tier3_inputs", None))
        or bool(getattr(schedule, "tier3_outputs", None))
        or bool(getattr(schedule, "const_param_slots", None))
    ):
        return True
    if isinstance(schedule.summary, dict) and (
        schedule.summary.get("has_tier3_act")
        or schedule.summary.get("tier3_mode")
        or schedule.summary.get("dram_resident_tensors", 0) > 0
        or schedule.summary.get("tier3_row_stripes")
    ):
        return True
    tmap = _tier3_tensor_map(schedule)
    if tmap:
        return True
    for lyr in schedule.layers:
        if lyr.op_kind in ("CONV2D_STREAM", "FOCUS_S2D", "SLICE", "TRANSPOSE"):
            return True
        if bool(getattr(lyr, "aux_in_dram", False)):
            return True
        for slot in ("in", "out", "src1", "src2", "res"):
            if _slot_dram_info(lyr, slot, tmap)[0]:
                return True
    return False


def _shape_to_hwc(shape: List[int]) -> Tuple[int, int, int]:
    dims = [int(d) for d in shape]
    if len(dims) == 4:
        return (dims[1], dims[2], dims[3]) if dims[0] == 1 else (dims[0] * dims[1], dims[2], dims[3])
    if len(dims) == 3:
        return (dims[1], 1, dims[2]) if dims[0] == 1 else (dims[0] * dims[1], 1, dims[2])
    if len(dims) == 2:
        return (dims[0], 1, dims[1])
    if len(dims) == 1:
        return (1, 1, dims[0])
    return (1, 1, 1)


def _resolve_t3_io_entries(
    raw_entries: List[Dict[str, Any]],
    fallback_single: Tuple[bool, int, int, int, int, int, int],
) -> List[Dict[str, int]]:
    """Resolve multi-input/output Tier-3 DRAM I/O descriptors with single-I/O fallback."""
    if raw_entries:
        out: List[Dict[str, int]] = []
        for entry in raw_entries:
            base = int(_get_field_any(entry, ("dram_base", "base", "dram_offset"), 0))
            stride = int(_get_field_any(entry, ("row_stride", "dram_row_stride", "stripe_bytes", "stride"), 0))
            rps = max(1, int(_get_field_any(entry, ("rows_per_stripe", "dram_rows_per_stripe", "rps"), 1)))
            h = int(_get_field_any(entry, ("h", "h_rows", "height"), 0))
            w = int(_get_field_any(entry, ("w", "width"), 0))
            c = int(_get_field_any(entry, ("c", "channels", "cols"), 0))
            shape = entry.get("shape")
            if (h == 0 or w == 0 or c == 0) and shape:
                sh_h, sh_w, sh_c = _shape_to_hwc(list(shape))
                if h == 0:
                    h = sh_h
                if w == 0:
                    w = sh_w
                if c == 0:
                    c = sh_c
            if w == 0:
                w = 1
            elems = int(_get_field_any(entry, ("elems", "numel"), h * w * c))
            if c == 0 and h * w > 0:
                c = elems // (h * w)
            assert h * w * c == elems, f"Tier-3 I/O shape ({h},{w},{c}) != elems {elems}"
            assert stride >= 2048 and (stride % 64) == 0, f"Tier-3 I/O stride={stride} violates SYS-1419"
            assert (base % 64) == 0, f"Tier-3 I/O base=0x{base:x} must be 64B aligned"
            num_stripes = (h + rps - 1) // rps
            out.append({
                "dram_base": base,
                "row_stride": stride,
                "rows_per_stripe": rps,
                "h": h,
                "w": w,
                "c": c,
                "num_stripes": num_stripes,
                "elems": elems,
            })
        return out
    in_dram, base, stride, rps, h, w, c = fallback_single
    if not in_dram:
        return []
    num_stripes = (h + rps - 1) // rps
    return [{
        "dram_base": base,
        "row_stride": stride,
        "rows_per_stripe": rps,
        "h": h,
        "w": w,
        "c": c,
        "num_stripes": num_stripes,
        "elems": h * w * c,
    }]


def _build_layer_aux_dram_bytes(lyr: Any, params: Dict[str, np.ndarray] | None) -> bytes:
    """Build exact unpadded aux_dram payload for a Tier-3 layer (RoPE cos/sin, Norm gamma/beta, Gather table)."""
    if lyr.op_kind == "ROPE":
        style_u = str(getattr(lyr, "rope_style", "THETA")).upper()
        aux_p1 = getattr(lyr, "aux_param", None)
        aux_p2 = getattr(lyr, "aux_param2", None)
        if style_u == "THETA" or not aux_p1 or params is None or aux_p1 not in params:
            return _precompute_rope_table(lyr.m_logical, lyr.head_dim, lyr.rope_theta)
        cos_a = np.asarray(params[aux_p1], dtype=np.float32).reshape(lyr.m_logical, -1)
        sin_a = np.asarray(params[aux_p2], dtype=np.float32).reshape(lyr.m_logical, -1)
        assert cos_a.shape == sin_a.shape, f"step {lyr.step_idx}: RoPE cos {cos_a.shape} != sin {sin_a.shape}"
        interleaved = np.ascontiguousarray(np.concatenate([cos_a, sin_a], axis=-1), dtype="<f4")
        return interleaved.tobytes()

    if params is None:
        return b""

    if lyr.op_kind in ("NORM", "ADARMS_NORM", "LINEAR_FUSED"):
        parts: List[np.ndarray] = []
        p1 = getattr(lyr, "aux_param", None)
        if not p1 and lyr.op_kind in ("NORM", "ADARMS_NORM") and getattr(lyr, "weight_param", None):
            p1 = lyr.weight_param
        p2 = getattr(lyr, "aux_param2", None)
        if not p2 and lyr.op_kind == "NORM" and getattr(lyr, "bias_param", None):
            p2 = lyr.bias_param
        if p1 and p1 in params:
            parts.append(np.ascontiguousarray(params[p1], dtype="<f4").reshape(-1))
        if p2 and p2 in params:
            parts.append(np.ascontiguousarray(params[p2], dtype="<f4").reshape(-1))
        return np.concatenate(parts, axis=0).tobytes() if parts else b""

    if lyr.op_kind == "GATHER":
        p1 = getattr(lyr, "aux_param", None) or getattr(lyr, "weight_param", None)
        if p1 and p1 in params:
            if str(getattr(lyr, "gated_mode", "")).upper() == "CONST_IDX":
                return np.ascontiguousarray(np.asarray(params[p1], dtype=np.int32).reshape(-1), dtype="<i4").tobytes()
            vocab = lyr.im2col_h_in if lyr.im2col_h_in > 0 else lyr.k_logical
            if int(getattr(lyr, "aux_dram_bytes", 0)) == vocab * lyr.n_logical * 2:
                return np.ascontiguousarray(_bh_pack_bf16_u16(params[p1]), dtype="<u2").tobytes()
            return np.ascontiguousarray(params[p1], dtype="<f4").tobytes()
    return b""


def _resolve_io_dram_info(
    schedule: ATSchedule,
    is_output: bool,
    elems: int,
    tmap: Dict[str, Any],
) -> Tuple[bool, int, int, int, int, int, int]:
    """Return ``(in_dram, dram_base, row_stride, rps, h, w, c)`` for model input or output."""
    prefix = "output" if is_output else "input"
    tname = schedule.output_tensor if is_output else schedule.input_tensor
    shape = list(schedule.output_logical_shape if is_output else schedule.input_logical_shape)

    in_dram = bool(_get_field_any(schedule, (f"{prefix}_in_dram",), False))
    base = int(_get_field_any(schedule, (f"{prefix}_dram_base",), 0))
    stride = int(_get_field_any(schedule, (f"{prefix}_dram_row_stride", f"{prefix}_row_stride", f"{prefix}_dram_stride"), 0))
    rps = int(_get_field_any(schedule, (f"{prefix}_dram_rows_per_stripe", f"{prefix}_rows_per_stripe", f"{prefix}_dram_rps"), 0))
    h = int(_get_field_any(schedule, (f"{prefix}_h", f"{prefix}_dram_h"), 0))
    w = int(_get_field_any(schedule, (f"{prefix}_w", f"{prefix}_dram_w"), 0))
    c = int(_get_field_any(schedule, (f"{prefix}_c", f"{prefix}_dram_c"), 0))

    meta = tmap.get(str(tname))
    if meta is not None:
        in_dram = True
        if base == 0:
            base = int(_get_field_any(meta, ("dram_base", "base", "dram_offset"), 0))
        if stride == 0:
            stride = int(_get_field_any(meta, ("row_stride", "dram_row_stride", "stripe_bytes", "stride"), 0))
        if rps == 0:
            rps = int(_get_field_any(meta, ("rows_per_stripe", "rps"), 0))
        if h == 0:
            h = int(_get_field_any(meta, ("h", "h_rows", "height"), 0))
        if w == 0:
            w = int(_get_field_any(meta, ("w", "width"), 0))
        if c == 0:
            c = int(_get_field_any(meta, ("c", "channels"), 0))

    if not is_output:
        for lyr in schedule.layers:
            if lyr.input_tensor == tname:
                l_dr, l_b, l_s, l_r = _slot_dram_info(lyr, "in", tmap)
                if l_dr:
                    in_dram = True
                    if base == 0:
                        base = l_b
                    if stride == 0:
                        stride = l_s
                    if rps == 0:
                        rps = l_r
                if (h == 0 or w == 0 or c == 0) and lyr.im2col_h_in > 0 and lyr.im2col_w_in > 0:
                    hw = lyr.im2col_h_in * lyr.im2col_w_in
                    if hw > 0 and (elems % hw) == 0:
                        h, w, c = lyr.im2col_h_in, lyr.im2col_w_in, elems // hw
                break
    else:
        for lyr in reversed(schedule.layers):
            if lyr.output_tensor == tname:
                l_dr, l_b, l_s, l_r = _slot_dram_info(lyr, "out", tmap)
                if l_dr:
                    in_dram = True
                    if base == 0:
                        base = l_b
                    if stride == 0:
                        stride = l_s
                    if rps == 0:
                        rps = l_r
                if h == 0 or w == 0 or c == 0:
                    oh = lyr.im2col_h_out if lyr.im2col_h_out > 0 else lyr.im2col_h_in
                    ow = lyr.im2col_w_out if lyr.im2col_w_out > 0 else lyr.im2col_w_in
                    if oh > 0 and ow > 0 and (elems % (oh * ow)) == 0:
                        h, w, c = oh, ow, elems // (oh * ow)
                break

    if not in_dram:
        return (False, 0, 0, 1, 0, 0, 0)

    if h == 0 or w == 0 or c == 0:
        if len(shape) == 4:
            h, w, c = int(shape[1]), int(shape[2]), int(shape[3])
        elif len(shape) == 3:
            h, w, c = int(shape[1]), 1, int(shape[2])
        elif len(shape) == 2:
            h, w, c = int(shape[0]), 1, int(shape[1])
        else:
            h, w, c = 1, 1, elems
    rps = max(1, rps)
    assert h * w * c == elems, (
        f"{prefix} Tier-3 DRAM shape ({h}, {w}, {c}) product {h * w * c} != elems {elems}"
    )
    assert stride >= 2048 and (stride % 64) == 0, (
        f"{prefix} Tier-3 DRAM row_stride={stride} violates SYS-1419"
    )
    return (True, base, stride, rps, h, w, c)


def pack_weights_ttimg(
    schedule: ATSchedule,
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    out_path: Path,
) -> str:
    """Stream folded weights, biases, RoPE/aux tables, and Tier-3 DRAM init blobs into `.ttimg` v2."""
    sha = hashlib.sha256()
    emitted_aux_addrs: set[int] = set()
    emitted_aux_dram_bases: set[int] = set()
    dram_init_records: List[Tuple[int, int, int, int, int, int, bytes]] = []

    with open(out_path, "wb") as f:
        f.write(b"\x00" * 52)

        def _emit(chunk: bytes) -> None:
            if chunk:
                sha.update(chunk)
                f.write(chunk)

        for lyr in schedule.layers:
            b_bytes = b""
            aux_bytes = b""
            strips: List[bytes] = []

            if lyr.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM"):
                if lyr.extra_weight_params:
                    w_raw = np.concatenate(
                        [np.asarray(params[p], dtype=np.float32) for p in [lyr.weight_param, *lyr.extra_weight_params]],
                        axis=0,
                    )
                else:
                    w_raw = np.asarray(params[lyr.weight_param], dtype=np.float32)
                    if w_raw.ndim == 4:
                        if w_raw.shape[1] == 1 and lyr.k_logical == w_raw.shape[2] * w_raw.shape[3] * w_raw.shape[0]:
                            c_dw, _, kh_dw, kw_dw = w_raw.shape
                            w_exp = np.zeros((c_dw, kh_dw * kw_dw * c_dw), dtype=np.float32)
                            for ky in range(kh_dw):
                                for kx in range(kw_dw):
                                    base_col = (ky * kw_dw + kx) * c_dw
                                    for ci in range(c_dw):
                                        w_exp[ci, base_col + ci] = w_raw[ci, 0, ky, kx]
                            w_raw = w_exp
                        else:
                            w_raw = np.ascontiguousarray(
                                w_raw.transpose(0, 2, 3, 1).reshape(w_raw.shape[0], -1), dtype=np.float32
                            )
                w_pad = np.zeros((lyr.n_padded, lyr.k_padded), dtype=np.float32)
                w_pad[: lyr.n_logical, : lyr.k_logical] = w_raw
                if lyr.bias_in_k and lyr.bias_param is not None:
                    assert lyr.k_logical < lyr.k_padded, (
                        f"step {lyr.step_idx}: bias_in_k requires k_logical ({lyr.k_logical}) < k_padded ({lyr.k_padded})"
                    )
                    if lyr.extra_bias_params:
                        b_raw = np.concatenate(
                            [np.asarray(params[bp], dtype=np.float32) for bp in [lyr.bias_param, *lyr.extra_bias_params] if bp is not None],
                            axis=0,
                        )
                    else:
                        b_raw = np.asarray(params[lyr.bias_param], dtype=np.float32)
                    w_pad[: lyr.n_logical, lyr.k_logical] = b_raw
                elif lyr.bias_param is not None and lyr.bias_l1_bytes > 0:
                    b_raw = np.asarray(params[lyr.bias_param], dtype=np.float32)
                    b_pad = np.zeros((lyr.n_padded,), dtype=np.float32)
                    b_pad[: lyr.n_logical] = b_raw
                    b_bytes = np.ascontiguousarray(b_pad, dtype="<f4").tobytes()
                n_strips = lyr.n_padded // spec.compute.tile_dim
                if lyr.weight_param2 is not None:
                    w2_raw = np.asarray(params[lyr.weight_param2], dtype=np.float32)
                    w2_pad = np.zeros((lyr.n_padded, lyr.k_padded), dtype=np.float32)
                    w2_pad[: lyr.n_logical, : lyr.k_logical] = w2_raw
                    strips = [
                        pack_strip_16(w_pad[s * 16 : (s + 1) * 16, :], lyr.k_padded, lyr.weight_format)
                        + pack_strip_16(w2_pad[s * 16 : (s + 1) * 16, :], lyr.k_padded, lyr.weight_format)
                        for s in range(n_strips)
                    ]
                    del w2_pad
                else:
                    strips = [
                        pack_strip_16(w_pad[s * 16 : (s + 1) * 16, :], lyr.k_padded, lyr.weight_format)
                        for s in range(n_strips)
                    ]
                del w_pad
            elif lyr.op_kind == "ROPE" and lyr.aux_l1_addr != 0:
                if lyr.aux_l1_addr not in emitted_aux_addrs:
                    aux_bytes = _build_layer_aux_dram_bytes(lyr, params)
                    emitted_aux_addrs.add(lyr.aux_l1_addr)
            elif lyr.op_kind in ("GATHER", "ADARMS_NORM") and lyr.weight_param and lyr.aux_l1_addr != 0:
                if lyr.aux_l1_addr not in emitted_aux_addrs:
                    aux_arr = np.ascontiguousarray(params[lyr.weight_param], dtype="<f4")
                    aux_bytes = aux_arr.tobytes()
                    emitted_aux_addrs.add(lyr.aux_l1_addr)

            if bool(getattr(lyr, "aux_in_dram", False)) and int(getattr(lyr, "aux_dram_base", 0)) not in emitted_aux_dram_bases:
                raw_aux = _build_layer_aux_dram_bytes(lyr, params)
                if raw_aux:
                    aux_base = int(lyr.aux_dram_base)
                    assert (aux_base % 64) == 0, f"step {lyr.step_idx}: aux_dram_base=0x{aux_base:x} must be 64B aligned"
                    pad_sz = _align_up(max(2048, len(raw_aux)), 64)
                    dram_init_records.append((2, aux_base, pad_sz, 0, 0, 0, raw_aux))
                    emitted_aux_dram_bases.add(aux_base)

            if lyr.op_kind == "CONV2D_STREAM":
                pin_addr = next((s.pin_l1_addr for s in lyr.shards if s.strip_count > 0), 0) if lyr.l1_pinned else 0
                raw_len = sum(len(s) for s in strips)
                pad4 = (4 - (raw_len & 3)) & 3
                _emit(struct.pack(
                    "<IIIIII",
                    lyr.step_idx,
                    lyr.bias_l1_addr,
                    len(b_bytes),
                    lyr.aux_l1_addr,
                    len(aux_bytes),
                    1,
                ))
                _emit(b_bytes)
                _emit(aux_bytes)
                _emit(struct.pack(
                    "<IIIII",
                    0xFFFFFFFF,
                    0,
                    len(strips),
                    pin_addr,
                    raw_len + pad4,
                ))
                for s_bytes in strips:
                    _emit(s_bytes)
                if pad4:
                    _emit(b"\x00" * pad4)
                continue

            dedup_col_2d = (lyr.op_kind == "LINEAR_FUSED" and lyr.m_groups > 1 and lyr.n_groups > 0 and len(lyr.shards) >= lyr.n_groups)
            emit_shards = lyr.shards[: lyr.n_groups] if dedup_col_2d else lyr.shards
            _emit(struct.pack(
                "<IIIIII",
                lyr.step_idx,
                lyr.bias_l1_addr,
                len(b_bytes),
                lyr.aux_l1_addr,
                len(aux_bytes),
                len(emit_shards),
            ))
            _emit(b_bytes)
            _emit(aux_bytes)

            for sh in emit_shards:
                slice_strips = strips[sh.strip_start : sh.strip_start + sh.strip_count] if sh.strip_count > 0 else []
                raw_len = sum(len(s) for s in slice_strips)
                pad4 = (4 - (raw_len & 3)) & 3
                emit_tid = (sh.tile_idx | 0x80000000) if dedup_col_2d else sh.tile_idx
                _emit(struct.pack(
                    "<IIIII",
                    emit_tid,
                    sh.strip_start,
                    sh.strip_count,
                    sh.pin_l1_addr,
                    raw_len + pad4,
                ))
                for s_bytes in slice_strips:
                    _emit(s_bytes)
                if pad4:
                    _emit(b"\x00" * pad4)

        for slot in getattr(schedule, "const_param_slots", []) or []:
            pname = None
            for k in ("param_name", "param_key", "param", "tensor_name", "name"):
                cand = slot.get(k)
                if cand and cand in params:
                    pname = cand
                    break
            if pname is None:
                raise KeyError(f"const_param_slot missing param in params dict: {slot}")
            arr = np.asarray(params[pname], dtype=np.float32)
            base = int(_get_field_any(slot, ("dram_base", "base", "dram_offset"), 0))
            stride = int(_get_field_any(slot, ("row_stride", "dram_row_stride", "stripe_bytes", "stride"), 0))
            rps = max(1, int(_get_field_any(slot, ("rows_per_stripe", "dram_rows_per_stripe", "rps"), 1)))
            h_rows = int(_get_field_any(slot, ("h_rows", "h", "rows", "m"), 0))
            row_elems = int(_get_field_any(slot, ("row_elems", "cols"), 0))
            shape = slot.get("shape")
            if h_rows == 0 or row_elems == 0:
                sh_use = list(shape) if shape else list(arr.shape)
                sh_h, sh_w, sh_c = _shape_to_hwc(sh_use)
                if h_rows == 0:
                    h_rows = sh_h
                if row_elems == 0:
                    row_elems = sh_w * sh_c
            assert h_rows * row_elems == arr.size, (
                f"const_param_slot {pname}: h_rows({h_rows}) * row_elems({row_elems}) != size({arr.size})"
            )
            assert stride >= 2048 and (stride % 64) == 0, f"const_param_slot {pname}: stride={stride} violates SYS-1419"
            assert (base % 64) == 0, f"const_param_slot {pname}: base=0x{base:x} must be 64B aligned"
            bf16_bytes = np.ascontiguousarray(_bh_pack_bf16_u16(arr).reshape(-1), dtype="<u2").tobytes()
            dram_init_records.append((1, base, stride, rps, h_rows, row_elems, bf16_bytes))

        if dram_init_records:
            _emit(struct.pack("<8sI", b"T3DRAM01", len(dram_init_records)))
            for kind, base, stride, rps, h_rows, row_elems, raw_b in dram_init_records:
                _emit(struct.pack("<IIIIIII", kind, base, stride, rps, h_rows, row_elems, len(raw_b)))
                _emit(raw_b)

        digest = sha.digest()
        f.seek(0)
        f.write(struct.pack(
            "<8sIII32s",
            b"TTATIMG2",
            2,
            len(schedule.layers),
            schedule.active_tiles,
            digest,
        ))
    return digest.hex()


def generate_schedule_header(
    schedule: ATSchedule,
    spec: TargetSpec,
    custom_act_codes: Dict[int, int] | None = None,
    params: Dict[str, np.ndarray] | None = None,
) -> str:
    """Generate `model_schedule_gen.h` shared by Persistent Megakernel firmware and host runner."""
    scratch_map = {r.name: r for r in schedule.l1_regions}
    x_tiled_addr = scratch_map["scratch_x_tiled"].addr
    x_tiled_bytes = scratch_map["scratch_x_tiled"].size
    strip_out_addr = scratch_map["scratch_strip_out"].addr
    strip_out_bytes = scratch_map["scratch_strip_out"].size
    compact_bf16_reg = scratch_map.get("scratch_compact_bf16")
    compact_bf16_addr = compact_bf16_reg.addr if compact_bf16_reg is not None else 0
    compact_bf16_bytes = compact_bf16_reg.size if compact_bf16_reg is not None else 0
    fpu_dyn_reg = scratch_map.get("scratch_fpu_dyn")
    fpu_dyn_addr = fpu_dyn_reg.addr if fpu_dyn_reg is not None else 0
    fpu_dyn_bytes = fpu_dyn_reg.size if fpu_dyn_reg is not None else 0
    ping_a_reg = scratch_map.get("dram_ping_a")
    ping_b_reg = scratch_map.get("dram_ping_b")
    dram_ping_a = ping_a_reg.addr if ping_a_reg is not None else 0
    dram_ping_b = ping_b_reg.addr if ping_b_reg is not None else 0
    dram_ping_bytes = ping_a_reg.size if ping_a_reg is not None else 0
    dram_layers_list = [l for l in schedule.layers if l.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") and not l.l1_pinned]
    has_linear_dram = any(l.op_kind == "LINEAR_FUSED" and not l.l1_pinned for l in schedule.layers)
    has_dram_ext_ops = any(l.op_kind in ("DRAM_SPILL", "DRAM_LOAD") for l in schedule.layers)

    tmap = _tier3_tensor_map(schedule)
    has_tier3_act = _schedule_has_tier3_act(schedule)
    op_mask = 0
    l1_op_mask = 0
    has_ext_ops = False
    for l in schedule.layers:
        kcode = KOP_CODE[l.op_kind]
        op_mask |= 1 << kcode
        l_is_tier3 = (
            has_tier3_act
            and (
                l.op_kind in ("CONV2D_STREAM", "FOCUS_S2D", "SLICE", "TRANSPOSE")
                or bool(getattr(l, "aux_in_dram", False))
                or any(_slot_dram_info(l, s, tmap)[0] for s in ("in", "out", "src1", "src2", "res"))
            )
        )
        if not l_is_tier3:
            l1_op_mask |= 1 << kcode
            if 8 <= kcode <= 14:
                has_ext_ops = True

    raw_t3_inputs = list(getattr(schedule, "tier3_inputs", []) or [])
    raw_t3_outputs = list(getattr(schedule, "tier3_outputs", []) or [])

    in_elems = 1
    for d in schedule.input_logical_shape:
        in_elems *= d
    out_elems = 1
    for d in schedule.output_logical_shape:
        out_elems *= d

    single_in = _resolve_io_dram_info(schedule, False, in_elems, tmap)
    single_out = _resolve_io_dram_info(schedule, True, out_elems, tmap)
    t3_inputs = _resolve_t3_io_entries(raw_t3_inputs, single_in)
    t3_outputs = _resolve_t3_io_entries(raw_t3_outputs, single_out)

    if t3_inputs:
        in_in_dram = True
        in_dram_base = t3_inputs[0]["dram_base"]
        in_dram_stride = t3_inputs[0]["row_stride"]
        in_dram_rps = t3_inputs[0]["rows_per_stripe"]
        in_h, in_w, in_c = t3_inputs[0]["h"], t3_inputs[0]["w"], t3_inputs[0]["c"]
        in_num_stripes = t3_inputs[0]["num_stripes"]
        in_elems = sum(io["elems"] for io in t3_inputs)
    else:
        in_in_dram, in_dram_base, in_dram_stride, in_dram_rps, in_h, in_w, in_c = single_in
        in_num_stripes = (in_h + in_dram_rps - 1) // in_dram_rps if in_in_dram else 0

    if t3_outputs:
        out_in_dram = True
        out_dram_base = t3_outputs[0]["dram_base"]
        out_dram_stride = t3_outputs[0]["row_stride"]
        out_dram_rps = t3_outputs[0]["rows_per_stripe"]
        out_h, out_w, out_c = t3_outputs[0]["h"], t3_outputs[0]["w"], t3_outputs[0]["c"]
        out_num_stripes = t3_outputs[0]["num_stripes"]
        out_elems = sum(io["elems"] for io in t3_outputs)
    else:
        out_in_dram, out_dram_base, out_dram_stride, out_dram_rps, out_h, out_w, out_c = single_out
        out_num_stripes = (out_h + out_dram_rps - 1) // out_dram_rps if out_in_dram else 0

    in_region = scratch_map.get(f"ssa_{schedule.input_tensor}")
    out_region = scratch_map.get(f"ssa_{schedule.output_tensor}")
    if not in_in_dram and in_region is None:
        raise KeyError(f"Missing L1 region ssa_{schedule.input_tensor} for L1-resident input")
    if not out_in_dram and out_region is None:
        raise KeyError(f"Missing L1 region ssa_{schedule.output_tensor} for L1-resident output")
    in_l1_addr = in_region.addr if in_region is not None else 0
    out_l1_addr = out_region.addr if out_region is not None else 0

    tier3_in_addr = 0
    tier3_in_bytes = 0
    tier3_out_addr = 0
    tier3_out_bytes = 0
    tier3_res_addr = 0
    tier3_res_bytes = 0
    tier3_split_buf = 0
    tier3_buf_bytes = 0
    if has_tier3_act:
        t3_in_reg = scratch_map.get("scratch_tier3_in") or scratch_map.get("tier3_in")
        t3_out_reg = scratch_map.get("scratch_tier3_out") or scratch_map.get("tier3_out")
        t3_res_reg = scratch_map.get("scratch_tier3_res") or scratch_map.get("tier3_res")
        if t3_in_reg is not None:
            tier3_in_addr, tier3_in_bytes = t3_in_reg.addr, t3_in_reg.size
            tier3_buf_bytes = t3_in_reg.size
            if t3_out_reg is not None:
                tier3_out_addr, tier3_out_bytes = t3_out_reg.addr, t3_out_reg.size
            if t3_res_reg is not None:
                tier3_res_addr, tier3_res_bytes = t3_res_reg.addr, t3_res_reg.size
        else:
            t3_buf = (
                scratch_map.get("scratch_tier3")
                or scratch_map.get("tier3_buf")
                or scratch_map.get("scratch_tier3_buf")
                or scratch_map.get("scratch_fpu_dyn")
            )
            if t3_buf is not None:
                # Dynamic per-layer partitioning inside unified Tier-3 staging buffer avoids
                # global max(out_stride)+max(res_stride) over-reservation across heterogeneous layers.
                tier3_split_buf = 1
                tier3_in_addr = t3_buf.addr
                tier3_in_bytes = t3_buf.size
                tier3_buf_bytes = t3_buf.size
                tier3_out_addr = t3_buf.addr
                tier3_out_bytes = t3_buf.size
                tier3_res_addr = t3_buf.addr
                tier3_res_bytes = t3_buf.size
        assert tier3_in_addr != 0 and tier3_in_bytes > 0, (
            "has_tier3_act=True requires a non-zero Tier-3 L1 staging region "
            "(scratch_tier3_in / scratch_tier3 / scratch_fpu_dyn)"
        )

    dram_tile_channels = list(getattr(schedule, "dram_tile_channels", []) or [])
    dram_tile_slots = list(getattr(schedule, "dram_tile_slots", []) or [])
    has_topo_dram = (
        len(dram_tile_channels) == schedule.active_tiles
        and len(dram_tile_slots) == schedule.active_tiles
    )
    if has_topo_dram:
        assert all(0 <= int(ch) < spec.memory.dram_channels for ch in dram_tile_channels), (
            f"dram_tile_channels out of range [0, {spec.memory.dram_channels}): {dram_tile_channels}"
        )
        assert all(0 <= int(sl) < 256 for sl in dram_tile_slots), (
            f"dram_tile_slots out of uint8 range: {dram_tile_slots}"
        )
        emit_dram_ch = [int(ch) for ch in dram_tile_channels]
        emit_dram_slot = [int(sl) for sl in dram_tile_slots]
    else:
        emit_dram_ch = [t & 7 for t in range(schedule.active_tiles)]
        emit_dram_slot = [t >> 3 for t in range(schedule.active_tiles)]

    ch_init = ", ".join(f"{v}u" for v in emit_dram_ch)
    slot_init = ", ".join(f"{v}u" for v in emit_dram_slot)

    def _expected_dram_ch(lyr, tile_idx: int) -> int:
        if has_topo_dram:
            return emit_dram_ch[tile_idx]
        return (lyr.step_idx + tile_idx) & 7

    def _dram_slot(tile_idx: int) -> int:
        if has_topo_dram:
            return emit_dram_slot[tile_idx]
        return tile_idx >> 3

    produced_tensors = {lyr.output_tensor for lyr in schedule.layers}
    for lyr in schedule.layers:
        produced_tensors.update(lyr.extra_output_tensors)
    extra_in_regs = [
        r for r in schedule.l1_regions
        if r.name.startswith("ssa_")
        and r.name != f"ssa_{schedule.input_tensor}"
        and r.name[4:] not in produced_tensors
        and r.size > 0
    ]
    extra_in_addrs_init = ", ".join(f"0x{r.addr:08x}u" for r in extra_in_regs) if extra_in_regs else "0u"
    extra_in_bytes_init = ", ".join(f"{r.size}u" for r in extra_in_regs) if extra_in_regs else "0u"

    layers_in_dram = has_tier3_act and (len(schedule.layers) > 64)
    layers_dram_base = 0
    if layers_in_dram:
        s_meta = schedule.summary or {}
        max_dram_end = max(
            int(s_meta.get("weight_dram_end", 0)),
            int(s_meta.get("readonly_dram_end_offset", 0)),
            int(s_meta.get("dram_act_start_offset", 0))
            + int(s_meta.get("dram_act_per_channel_bytes", schedule.dram_act_total_bytes)),
        )
        for ta in s_meta.get("tier3_activations", []):
            max_dram_end = max(max_dram_end, int(ta.get("dram_offset", 0)) + int(ta.get("dram_bytes", 0)))
        for lyr in schedule.layers:
            if not lyr.l1_pinned:
                for sh in lyr.shards:
                    if sh.dram_bytes > 0:
                        max_dram_end = max(max_dram_end, int(sh.dram_offset) + int(sh.dram_bytes))
            if lyr.aux_in_dram and lyr.aux_dram_bytes > 0:
                aux_pad = ((max(2048, int(lyr.aux_dram_bytes)) + 63) // 64) * 64
                max_dram_end = max(max_dram_end, int(lyr.aux_dram_base) + aux_pad)
        layers_dram_base = ((max_dram_end + 65535) // 65536) * 65536

    lines: List[str] = [
        "// Auto-generated by tt-auturbo Stage 5 (AT-Emit) from AT-Verify-approved ATSchedule.",
        f"// Model: {schedule.model_name} | Target: {schedule.target_id} | Active tiles: {schedule.active_tiles}",
        "#pragma once",
        "#include <stdint.h>",
        '#include "auturbo_fw_abi.h"',
        "",
        "struct alignas(64) AtLayerDesc {" if layers_in_dram else "struct AtLayerDesc {",
        "    uint32_t m_logical;",
        "    uint32_t m_padded;",
        "    uint32_t strip_bytes;",
        "    float norm_eps;",
        "    uint32_t input_l1_addr;",
        "    uint32_t output_l1_addr;",
        "    uint32_t residual_l1_addr;",
        "    uint32_t bias_l1_addr;",
        "    uint32_t src1_l1_addr;",
        "    uint32_t src2_l1_addr;",
        "    uint32_t aux_l1_addr;",
        "    float attn_scale;",
        "    uint32_t im2col_h_in;",
        "    uint32_t im2col_w_in;",
        "    uint32_t im2col_h_out;",
        "    uint32_t im2col_w_out;",
        "    uint32_t pin_l1_addr;",
        "    uint32_t out_l1_addrs[4];",
        "    uint32_t dram_base_offset;",
        "    uint32_t dram_bytes;",
    ]
    if has_tier3_act:
        lines.extend([
            "    uint32_t in_dram_base;",
            "    uint32_t out_dram_base;",
            "    uint32_t src1_dram_base;",
            "    uint32_t res_dram_base;",
            "    uint32_t src2_dram_base;",
            "    uint32_t aux_dram_base;",
            "    uint32_t aux_dram_bytes;",
            "    float scalar_const;",
            "    float scalar_const2;",
            "    uint32_t slice_start;",
            "    uint32_t slice_len;",
            "    uint32_t slice_src_rows;",
            "    uint32_t slice_src_cols;",
            "    uint32_t src1_rows;",
            "    uint32_t src1_cols;",
            "    uint32_t batch_views;",
            "    uint32_t transpose_in_shape[4];",
            "    uint32_t extra_out_dram_base[3];",
        ])
    lines.extend([
        "    uint32_t k_logical;",
        "    uint32_t k_padded;",
        "    uint32_t n_logical;",
        "    uint32_t n_padded;",
        "    uint32_t im2col_c_in;",
        "    uint32_t concat_c0;",
        "    uint32_t concat_c1;",
        "    uint32_t out_n_logical[4];",
        "    uint16_t num_q_heads;",
        "    uint16_t num_kv_heads;",
        "    uint16_t head_dim;",
        "    uint16_t out_strip_end[4];",
        "    uint16_t step_idx;",
    ])
    if has_tier3_act:
        lines.extend([
            "    uint16_t in_row_stride_64b;",
            "    uint16_t out_row_stride_64b;",
            "    uint16_t src1_row_stride_64b;",
            "    uint16_t res_row_stride_64b;",
            "    uint16_t in_rows_per_stripe;",
            "    uint16_t out_rows_per_stripe;",
            "    uint16_t src1_rows_per_stripe;",
            "    uint16_t res_rows_per_stripe;",
            "    uint16_t src2_row_stride_64b;",
            "    uint16_t src2_rows_per_stripe;",
            "    uint16_t extra_out_row_stride_64b[3];",
            "    uint16_t extra_out_rows_per_stripe[3];",
        ])
    lines.extend([
        "    uint8_t op_kind;",
        "    uint8_t weight_format;",
        "    uint8_t fidelity;",
        "    uint8_t pre_norm;",
        "    uint8_t activation;",
        "    uint8_t causal;",
        "    uint8_t gated_mode;",
        "    uint8_t im2col_kh;",
        "    uint8_t im2col_kw;",
        "    uint8_t im2col_sh;",
        "    uint8_t im2col_sw;",
        "    uint8_t im2col_ph;",
        "    uint8_t im2col_pw;",
        "    uint8_t norm_to_xtiled;",
        "    uint8_t out_to_xtiled;",
        "    uint8_t out_count;",
        "    uint8_t attn_fpu;",
        "    uint8_t bmm_transpose_b;",
        "    uint8_t m_groups;",
        "    uint8_t n_groups;",
        "    uint8_t in_hs;",
        "    uint8_t src1_hs;",
        "    uint8_t res_hs;",
        "    uint8_t out_hs;",
        "    uint8_t shared_pack;",
        "    uint8_t next_m_groups;",
        "    uint8_t bias_in_k;",
        "    uint8_t next_bias_in_k;",
        "    uint8_t native_bf16_out;",
        "    uint8_t row_local_allgather;",
        "    uint8_t post_res_act;",
    ])
    if has_tier3_act:
        lines.extend([
            "    uint8_t in_in_dram;",
            "    uint8_t out_in_dram;",
            "    uint8_t src1_in_dram;",
            "    uint8_t res_in_dram;",
            "    uint8_t im2col_dh;",
            "    uint8_t im2col_dw;",
            "    uint8_t dram_weight_replicated;",
            "    uint8_t src2_in_dram;",
            "    uint8_t aux_in_dram;",
            "    uint8_t rope_style;",
            "    uint8_t slice_dim;",
            "    uint8_t transpose_perm[4];",
            "    inline uint32_t in_row_stride() const { return uint32_t(in_row_stride_64b) << 6; }",
            "    inline uint32_t out_row_stride() const { return uint32_t(out_row_stride_64b) << 6; }",
            "    inline uint32_t src1_row_stride() const { return uint32_t(src1_row_stride_64b) << 6; }",
            "    inline uint32_t res_row_stride() const { return uint32_t(res_row_stride_64b) << 6; }",
            "    inline uint32_t src2_row_stride() const { return uint32_t(src2_row_stride_64b) << 6; }",
            "    inline uint32_t branch_out_dram_base(uint32_t b) const { return (b == 0u) ? out_dram_base : extra_out_dram_base[b - 1u]; }",
            "    inline uint32_t branch_out_row_stride(uint32_t b) const { return uint32_t((b == 0u) ? out_row_stride_64b : extra_out_row_stride_64b[b - 1u]) << 6; }",
            "    inline uint32_t branch_out_rps(uint32_t b) const { return (b == 0u) ? uint32_t(out_rows_per_stripe) : uint32_t(extra_out_rows_per_stripe[b - 1u]); }",
        ])
    lines.extend([
        "};",
        "",
        "struct AtTier3IoDesc {",
        "    uint32_t dram_base;",
        "    uint32_t row_stride;",
        "    uint32_t rows_per_stripe;",
        "    uint32_t h;",
        "    uint32_t w;",
        "    uint32_t c;",
        "    uint32_t num_stripes;",
        "    uint32_t elems;",
        "};",
        "",
        "struct AtTileShard {",
        "    uint16_t strip_start;",
        "    uint16_t strip_count;",
        "    uint32_t pin_l1_addr;",
        "};",
        "",
        "struct AtDramShard {",
        "    uint32_t dram_offset;",
        "    uint32_t dram_bytes_and_ch;",
        "};",
        "",
        f"static constexpr uint32_t AT_MODEL_NUM_LAYERS = {len(schedule.layers)}u;",
        f"static constexpr uint32_t AT_MODEL_HAS_DRAM_LAYERS = {len(dram_layers_list)}u;",
        f"#define AT_MODEL_HAS_LINEAR_DRAM {1 if has_linear_dram else 0}u",
        f"#define AT_MODEL_OP_MASK 0x{op_mask:08x}u",
        f"#define AT_MODEL_L1_OP_MASK 0x{l1_op_mask:08x}u",
        f"#define AT_MODEL_HAS_EXT_OPS {1 if has_ext_ops else 0}u",
        f"#define AT_MODEL_HAS_DRAM_EXT_OPS {1 if has_dram_ext_ops else 0}u",
        f"#define AT_MODEL_HAS_TIER3_ACT {1 if has_tier3_act else 0}u",
        f"#define AT_MODEL_ALL_DRAM_ACTS {1 if (has_tier3_act and len(schedule.layers) > 0 and all(bool(l.in_in_dram) and bool(l.out_in_dram) for l in schedule.layers)) else 0}u",
        f"#define AT_MODEL_HAS_2D_LINEAR {1 if any(l.op_kind == 'LINEAR_FUSED' and int(l.m_groups) > 1 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_SPLIT_K_LINEAR {1 if any(l.op_kind == 'LINEAR_FUSED' and int(l.k_padded) > 4096 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_FA_GRP_SPLIT {1 if any(l.op_kind == 'FLASH_ATTN' and (not bool(l.causal)) and int(l.m_logical) <= 64 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_FA_SPLIT2 {1 if any(l.op_kind == 'FLASH_ATTN' and (not bool(l.causal)) and max(int(l.src1_rows), int(l.k_logical), int(l.m_logical)) >= 256 and ((int(l.m_logical) + 63) // 64) * min(max(1, int(l.num_q_heads or 1)), max(1, schedule.active_tiles // max(1, (int(l.m_logical) + 63) // 64))) * 2 <= schedule.active_tiles for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_FA_HEAD_LOCAL {1 if any(l.op_kind == 'FLASH_ATTN' and int(l.num_kv_heads or l.num_q_heads or 0) >= 4 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_FA_CAUSAL {1 if any(l.op_kind == 'FLASH_ATTN' and bool(l.causal) for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_ALL_FA_MCAST {1 if (schedule.active_tiles > 1 and any(l.op_kind == 'FLASH_ATTN' for l in schedule.layers) and all(bool(l.in_in_dram) and bool(l.src1_in_dram) and bool(l.src2_in_dram) and bool(l.out_in_dram) and 0 < int(l.head_dim or 0) <= 256 and max(int(l.src1_rows), int(l.k_logical), int(l.m_logical)) >= 16 and (int(l.num_kv_heads or l.num_q_heads or 1) * int(l.head_dim or 0) * 2) % 16 == 0 and (int(l.head_dim or 0) * 2) % 16 == 0 and bool(l.attn_fpu) for l in schedule.layers if l.op_kind == 'FLASH_ATTN')) else 0}u",
        f"#define AT_MODEL_HAS_GU_LINEAR {1 if any(l.op_kind == 'LINEAR_FUSED' and l.weight_param2 is not None for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_MULTI_OUT_LINEAR {1 if any(l.op_kind == 'LINEAR_FUSED' and len(l.extra_output_tensors) > 0 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_CONCAT_M {1 if any(l.op_kind == 'GATED_ACT' and l.gated_mode == 'CONCAT_M' for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_HAS_ND_BCAST {1 if any(l.op_kind == 'GATED_ACT' and int(l.slice_start) == 1 for l in schedule.layers) else 0}u",
        f"#define AT_MODEL_TIER3_SPLIT_BUF {tier3_split_buf}u",
        f"#define AT_MODEL_INPUT_IN_DRAM {1 if in_in_dram else 0}u",
        f"#define AT_MODEL_OUTPUT_IN_DRAM {1 if out_in_dram else 0}u",
        f"static constexpr uint32_t AT_MODEL_TIER3_IN_ADDR = 0x{tier3_in_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_IN_BYTES = {tier3_in_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_OUT_ADDR = 0x{tier3_out_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_OUT_BYTES = {tier3_out_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_RES_ADDR = 0x{tier3_res_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_RES_BYTES = {tier3_res_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_TIER3_BUF_ADDR = 0x{tier3_in_addr:08x}u;",
        f"#define AT_MODEL_TIER3_BUF_BYTES {tier3_buf_bytes}u",
        f"static constexpr uint32_t AT_MODEL_INPUT_DRAM_BASE = 0x{in_dram_base:08x}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_DRAM_STRIDE = {in_dram_stride}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_DRAM_RPS = {in_dram_rps}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_H = {in_h}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_W = {in_w}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_C = {in_c}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_NUM_STRIPES = {in_num_stripes}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_DRAM_BASE = 0x{out_dram_base:08x}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_DRAM_STRIDE = {out_dram_stride}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_DRAM_RPS = {out_dram_rps}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_H = {out_h}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_W = {out_w}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_C = {out_c}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_NUM_STRIPES = {out_num_stripes}u;",
        f"#define AT_MODEL_NUM_T3_INPUTS {len(t3_inputs)}u",
        f"#define AT_MODEL_NUM_T3_OUTPUTS {len(t3_outputs)}u",
        "[[maybe_unused]] static constexpr AtTier3IoDesc AT_MODEL_T3_INPUTS["
        + f"{max(1, len(t3_inputs))}"
        + "] = {"
        + (
            ", ".join(
                f"{{{io['dram_base']:#010x}u, {io['row_stride']}u, {io['rows_per_stripe']}u, "
                f"{io['h']}u, {io['w']}u, {io['c']}u, {io['num_stripes']}u, {io['elems']}u}}"
                for io in t3_inputs
            )
            if t3_inputs
            else "{0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u}"
        )
        + "};",
        "[[maybe_unused]] static constexpr AtTier3IoDesc AT_MODEL_T3_OUTPUTS["
        + f"{max(1, len(t3_outputs))}"
        + "] = {"
        + (
            ", ".join(
                f"{{{io['dram_base']:#010x}u, {io['row_stride']}u, {io['rows_per_stripe']}u, "
                f"{io['h']}u, {io['w']}u, {io['c']}u, {io['num_stripes']}u, {io['elems']}u}}"
                for io in t3_outputs
            )
            if t3_outputs
            else "{0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u}"
        )
        + "};",
        f"static constexpr uint32_t AT_MODEL_DRAM_PING_A = 0x{dram_ping_a:08x}u;",
        f"static constexpr uint32_t AT_MODEL_DRAM_PING_B = 0x{dram_ping_b:08x}u;",
        f"static constexpr uint32_t AT_MODEL_DRAM_PING_BYTES = {dram_ping_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_ACTIVE_TILES = {schedule.active_tiles}u;",
        f"static constexpr uint32_t AT_MODEL_GRID_ROWS = {spec.grid.usable_rows}u;",
        f"static constexpr uint32_t AT_MODEL_GRID_COLS = {spec.grid.usable_cols}u;",
        f"#define AT_MODEL_HAS_TOPO_DRAM_MAP {1 if has_topo_dram else 0}u",
        f"[[maybe_unused]] static constexpr uint8_t AT_MODEL_DRAM_CH[AT_MODEL_ACTIVE_TILES] = {{{ch_init}}};",
        f"[[maybe_unused]] static constexpr uint8_t AT_MODEL_DRAM_SLOT[AT_MODEL_ACTIVE_TILES] = {{{slot_init}}};",
        f"static constexpr uint32_t AT_MODEL_INPUT_L1_ADDR = 0x{in_l1_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_BYTES = {in_elems * 4}u;",
        f"static constexpr uint32_t AT_MODEL_INPUT_ELEMS = {in_elems}u;",
        f"static constexpr uint32_t AT_MODEL_EXTRA_INPUT_COUNT = {len(extra_in_regs)}u;",
        f"[[maybe_unused]] static constexpr uint32_t AT_MODEL_EXTRA_INPUT_ADDRS[{max(1, len(extra_in_regs))}] = {{{extra_in_addrs_init}}};",
        f"[[maybe_unused]] static constexpr uint32_t AT_MODEL_EXTRA_INPUT_BYTES[{max(1, len(extra_in_regs))}] = {{{extra_in_bytes_init}}};",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_L1_ADDR = 0x{out_l1_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_BYTES = {out_elems * 4}u;",
        f"static constexpr uint32_t AT_MODEL_OUTPUT_ELEMS = {out_elems}u;",
        f"static constexpr uint32_t AT_MODEL_X_TILED_ADDR = 0x{x_tiled_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_X_TILED_BYTES = {x_tiled_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_STRIP_OUT_ADDR = 0x{strip_out_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_STRIP_OUT_BYTES = {strip_out_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_COMPACT_BF16_ADDR = 0x{compact_bf16_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_COMPACT_BF16_BYTES = {compact_bf16_bytes}u;",
        f"static constexpr uint32_t AT_MODEL_FPU_DYN_ADDR = 0x{fpu_dyn_addr:08x}u;",
        f"static constexpr uint32_t AT_MODEL_FPU_DYN_BYTES = {fpu_dyn_bytes}u;",
        "",
        "static inline AtTileShard at_tile_shard(const AtLayerDesc &lyr, uint32_t tile) {",
    ])
    if has_tier3_act:
        lines.extend([
            "    if (lyr.op_kind == AT_KOP_CONV2D_STREAM) {",
            "        if (tile >= AT_MODEL_ACTIVE_TILES) return {0u, 0u, 0u};",
            "        const uint32_t n_strips = lyr.n_padded / 16u;",
            "        return {0u, uint16_t(n_strips), lyr.pin_l1_addr};",
            "    }",
        ])
    lines.extend([
        "    if (lyr.op_kind != 0u) return {0u, 0u, 0u};",
        "    const uint32_t n_strips = lyr.n_padded / 16u;",
        "    const uint32_t m_g = (lyr.m_groups > 1u) ? lyr.m_groups : 1u;",
        "    const uint32_t n_g = (m_g > 1u) ? lyr.n_groups : AT_MODEL_ACTIVE_TILES;",
        "    const uint32_t mg = tile / n_g;",
        "    if (mg >= m_g) return {0u, 0u, 0u};",
        "    const uint32_t ng = tile - mg * n_g;",
        "    const uint32_t base = n_strips / n_g;",
        "    const uint32_t rem = n_strips - base * n_g;",
        "    const uint32_t s_start = ng * base + ((ng < rem) ? ng : rem);",
        "    const uint32_t s_count = base + ((ng < rem) ? 1u : 0u);",
        "    return {uint16_t(s_start), uint16_t(s_count), (s_count > 0u) ? lyr.pin_l1_addr : 0u};",
        "}",
        "",
        "static inline AtDramShard at_dram_shard(const AtLayerDesc &lyr, uint32_t tile) {",
        "    if (lyr.dram_base_offset == 0xFFFFFFFFu || tile >= AT_MODEL_ACTIVE_TILES) return {0u, 0u};",
        "#if AT_MODEL_HAS_TOPO_DRAM_MAP",
        "    const uint32_t ch = AT_MODEL_DRAM_CH[tile];",
        "    const uint32_t slot = uint32_t(AT_MODEL_DRAM_SLOT[tile]);",
        "#else",
        "    const uint32_t ch = (lyr.step_idx + tile) & 7u;",
        "    const uint32_t slot = tile >> 3;",
        "#endif",
    ])
    if has_tier3_act:
        lines.extend([
            "    const uint32_t off = (lyr.dram_weight_replicated != 0u) ? lyr.dram_base_offset",
            "                                                            : (lyr.dram_base_offset + slot * lyr.dram_bytes);",
        ])
    else:
        lines.append("    const uint32_t off = lyr.dram_base_offset + slot * lyr.dram_bytes;")
    lines.extend([
        "    return {off, ((ch & 0xFu) << 28) | (lyr.dram_bytes & 0x0FFFFFFFu)};",
        "}",
        "",
        f"#define AT_MODEL_LAYERS_IN_DRAM {1 if layers_in_dram else 0}u",
        f"static constexpr uint32_t AT_MODEL_LAYERS_DRAM_BASE = 0x{layers_dram_base:08x}u;",
        "#if !defined(__riscv) || (AT_MODEL_LAYERS_IN_DRAM == 0u)",
        "static constexpr AtLayerDesc AT_MODEL_LAYERS[AT_MODEL_NUM_LAYERS] = {",
    ])

    for lyr in schedule.layers:
        sb = spec.strip_bytes(lyr.weight_format, lyr.k_padded) if lyr.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") else 0
        pin_addr = 0
        dram_base = 0xFFFFFFFF
        dram_bytes = 0
        dram_w_rep = 0
        if lyr.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM"):
            if lyr.l1_pinned:
                pin_addr = next((s.pin_l1_addr for s in lyr.shards if s.strip_count > 0), 0)
            else:
                non_empty = [s for s in lyr.shards if s.strip_count > 0]
                if non_empty:
                    max_sh_bytes = max(s.dram_bytes for s in non_empty)
                    dram_bytes = max_sh_bytes
                    unique_offs = {s.dram_offset for s in non_empty}
                    if lyr.op_kind == "CONV2D_STREAM" and (len(unique_offs) == 1 or len(non_empty) == 1):
                        dram_base = non_empty[0].dram_offset
                        dram_w_rep = 1
                    else:
                        by_slot: Dict[int, int] = {}
                        for s in non_empty:
                            sl = _dram_slot(s.tile_idx)
                            if sl not in by_slot:
                                by_slot[sl] = s.dram_offset
                        if len(by_slot) >= 2:
                            slots_sorted = sorted(by_slot.keys())
                            sl0, sl1 = slots_sorted[0], slots_sorted[1]
                            diff = by_slot[sl1] - by_slot[sl0]
                            d_slots = sl1 - sl0
                            assert diff >= 0 and diff % d_slots == 0, (
                                f"step {lyr.step_idx}: non-uniform DRAM slot stride "
                                f"(slot {sl0}->0x{by_slot[sl0]:x}, slot {sl1}->0x{by_slot[sl1]:x})"
                            )
                            dram_bytes = diff // d_slots
                            assert dram_bytes >= max_sh_bytes, (
                                f"step {lyr.step_idx}: inferred DRAM stride {dram_bytes} < max shard {max_sh_bytes}"
                            )
                        first_sh = non_empty[0]
                        dram_base = first_sh.dram_offset - _dram_slot(first_sh.tile_idx) * dram_bytes
                        assert dram_base >= 0, f"step {lyr.step_idx}: negative inferred dram_base {dram_base}"
                        for sh in non_empty:
                            exp_ch = _expected_dram_ch(lyr, sh.tile_idx)
                            exp_off = dram_base + _dram_slot(sh.tile_idx) * dram_bytes
                            assert sh.dram_channel == exp_ch, (
                                f"step {lyr.step_idx} tile {sh.tile_idx}: dram_channel mismatch "
                                f"(shard={sh.dram_channel} != expected={exp_ch})"
                            )
                            assert sh.dram_offset == exp_off, (
                                f"step {lyr.step_idx} tile {sh.tile_idx}: dram_offset mismatch "
                                f"(shard=0x{sh.dram_offset:x} != expected=0x{exp_off:x})"
                            )
        elif lyr.op_kind in ("DRAM_SPILL", "DRAM_LOAD"):
            if lyr.shards and lyr.shards[0].dram_bytes > 0:
                dram_base = lyr.shards[0].dram_offset
                dram_bytes = lyr.shards[0].dram_bytes
            else:
                dram_base = 0
                dram_bytes = lyr.m_logical * lyr.n_logical * 4
        out_count = 1 + len(lyr.extra_output_l1_addrs)
        n0 = lyr.n_logical - sum(lyr.extra_output_n_logical)
        out_addrs = ([lyr.output_l1_addr, *lyr.extra_output_l1_addrs] + [0, 0, 0, 0])[:4]
        out_ns = ([n0, *lyr.extra_output_n_logical] + [0, 0, 0, 0])[:4]
        if out_count > 1:
            acc_s = 0
            se = []
            for ni in [n0, *lyr.extra_output_n_logical]:
                acc_s += ni // spec.compute.tile_dim
                se.append(acc_s)
            strip_ends = (se + [0, 0, 0, 0])[:4]
        else:
            strip_ends = [lyr.n_padded // spec.compute.tile_dim, 0, 0, 0]
        act_code = (
            custom_act_codes[lyr.step_idx]
            if (custom_act_codes is not None and lyr.step_idx in custom_act_codes)
            else ACT_CODE[lyr.activation.upper()]
        )
        t3_u32 = ""
        t3_u16 = ""
        t3_u8 = ""
        if has_tier3_act:
            i_dr, i_base, i_st, i_rps = _slot_dram_info(lyr, "in", tmap)
            o_dr, o_base, o_st, o_rps = _slot_dram_info(lyr, "out", tmap)
            s1_dr, s1_base, s1_st, s1_rps = _slot_dram_info(lyr, "src1", tmap)
            s2_dr, s2_base, s2_st, s2_rps = _slot_dram_info(lyr, "src2", tmap)
            r_dr, r_base, r_st, r_rps = _slot_dram_info(lyr, "res", tmap)
            aux_dr = bool(getattr(lyr, "aux_in_dram", False))
            aux_base = int(getattr(lyr, "aux_dram_base", 0)) if aux_dr else 0
            aux_b = int(getattr(lyr, "aux_dram_bytes", 0)) if aux_dr else 0
            if aux_dr and params is not None:
                raw_aux_b = len(_build_layer_aux_dram_bytes(lyr, params))
                if raw_aux_b > 0:
                    aux_b = raw_aux_b
            sc_c0 = float(getattr(lyr, "scalar_const", 0.0))
            sc_c1 = float(getattr(lyr, "scalar_const2", 0.0))
            sl_dim = int(getattr(lyr, "slice_dim", 0))
            sl_start = int(getattr(lyr, "slice_start", 0))
            sl_len = int(getattr(lyr, "slice_len", 0))
            sl_rows = int(getattr(lyr, "slice_src_rows", 0))
            sl_cols = int(getattr(lyr, "slice_src_cols", 0))
            s1_rows = int(getattr(lyr, "src1_rows", 0))
            s1_cols = int(getattr(lyr, "src1_cols", 0))
            b_views = max(1, int(getattr(lyr, "batch_views", 1)))
            r_style = _rope_style_code(getattr(lyr, "rope_style", "THETA"))

            raw_tshape = [int(x) for x in (getattr(lyr, "transpose_in_shape", []) or [])]
            raw_tperm = [int(x) for x in (getattr(lyr, "transpose_perm", []) or [])]
            if raw_tshape and raw_tperm:
                nd = min(len(raw_tshape), len(raw_tperm), 4)
                pad_n = 4 - nd
                tshape4 = ([1] * pad_n) + raw_tshape[:nd]
                tperm4 = list(range(pad_n)) + [p + pad_n for p in raw_tperm[:nd]]
            else:
                tshape4 = [1, 1, 1, 1]
                tperm4 = [0, 1, 2, 3]

            dh_v = max(1, int(_get_field_any(lyr, ("conv_dh", "im2col_dh", "dilation_h"), 1)))
            dw_v = max(1, int(_get_field_any(lyr, ("conv_dw", "im2col_dw", "dilation_w"), 1)))
            ex_ob = ([int(x) for x in (getattr(lyr, "extra_out_dram_bases", []) or [])] + [0, 0, 0])[:3]
            ex_ost = ([int(x) for x in (getattr(lyr, "extra_out_dram_row_strides", []) or [])] + [0, 0, 0])[:3]
            ex_orps = ([int(x) for x in (getattr(lyr, "extra_out_dram_rows_per_stripe", []) or [])] + [1, 1, 1])[:3]
            for label, st_v in (("in", i_st), ("out", o_st), ("src1", s1_st), ("src2", s2_st), ("res", r_st), ("ex0", ex_ost[0]), ("ex1", ex_ost[1]), ("ex2", ex_ost[2])):
                assert (st_v >> 6) <= 0xFFFF, f"step {lyr.step_idx} {label}_row_stride {st_v} exceeds uint16_t*64"
            t3_u32 = (
                f"0x{i_base:08x}u, 0x{o_base:08x}u, 0x{s1_base:08x}u, 0x{r_base:08x}u, "
                f"0x{s2_base:08x}u, 0x{aux_base:08x}u, {aux_b}u, "
                f"{sc_c0:.8e}f, {sc_c1:.8e}f, "
                f"{sl_start}u, {sl_len}u, {sl_rows}u, {sl_cols}u, "
                f"{s1_rows}u, {s1_cols}u, {b_views}u, "
                f"{{{tshape4[0]}u, {tshape4[1]}u, {tshape4[2]}u, {tshape4[3]}u}}, "
                f"{{0x{ex_ob[0]:08x}u, 0x{ex_ob[1]:08x}u, 0x{ex_ob[2]:08x}u}}, "
            )
            t3_u16 = (
                f"{i_st >> 6}u, {o_st >> 6}u, {s1_st >> 6}u, {r_st >> 6}u, "
                f"{i_rps}u, {o_rps}u, {s1_rps}u, {r_rps}u, "
                f"{s2_st >> 6}u, {s2_rps}u, "
                f"{{{ex_ost[0] >> 6}u, {ex_ost[1] >> 6}u, {ex_ost[2] >> 6}u}}, "
                f"{{{ex_orps[0]}u, {ex_orps[1]}u, {ex_orps[2]}u}}, "
            )
            t3_u8 = (
                f", {1 if i_dr else 0}u, {1 if o_dr else 0}u, {1 if s1_dr else 0}u, {1 if r_dr else 0}u, "
                f"{dh_v}u, {dw_v}u, {dram_w_rep}u, "
                f"{1 if s2_dr else 0}u, {1 if aux_dr else 0}u, {r_style}u, {sl_dim}u, "
                f"{{{tperm4[0]}u, {tperm4[1]}u, {tperm4[2]}u, {tperm4[3]}u}}"
            )
        c0_emit = lyr.concat_c0
        c1_emit = lyr.concat_c1
        if lyr.op_kind == "GATED_ACT" and str(lyr.gated_mode).upper() == "CONCAT_M":
            # Infer src1 spatial (h_b, w_b) from its most recent producer step.
            s1_dr, s1_base, s1_st, _ = _slot_dram_info(lyr, "src1", tmap)
            m_a_val = max(1, lyr.im2col_h_in) * max(1, lyr.im2col_w_in)
            m_b_val = max(0, lyr.m_logical - m_a_val)
            hb_val, wb_val = m_b_val, 1
            for prev in reversed(schedule.layers[: lyr.step_idx]):
                po_dr, po_base, po_st, _ = _slot_dram_info(prev, "out", tmap)
                if s1_dr and po_dr and po_base == s1_base and po_st == s1_st:
                    ph_o = prev.im2col_h_out if prev.im2col_h_out > 0 else prev.im2col_h_in
                    pw_o = prev.im2col_w_out if prev.im2col_w_out > 0 else prev.im2col_w_in
                    if ph_o > 0 and pw_o > 0 and ph_o * pw_o == m_b_val:
                        hb_val, wb_val = ph_o, pw_o
                        break
                elif (not s1_dr) and (not po_dr) and prev.output_l1_addr == lyr.src1_l1_addr and prev.m_logical == m_b_val:
                    ph_o = prev.im2col_h_out if prev.im2col_h_out > 0 else prev.im2col_h_in
                    pw_o = prev.im2col_w_out if prev.im2col_w_out > 0 else prev.im2col_w_in
                    if ph_o > 0 and pw_o > 0 and ph_o * pw_o == m_b_val:
                        hb_val, wb_val = ph_o, pw_o
                        break
            c0_emit = max(0, int(hb_val))
            c1_emit = max(0, int(wb_val))
        lines.append(
            f"    {{{lyr.m_logical}u, {lyr.m_padded}u, {sb}u, {lyr.norm_eps:.8e}f, "
            f"0x{lyr.input_l1_addr:08x}u, 0x{lyr.output_l1_addr:08x}u, "
            f"0x{lyr.residual_l1_addr:08x}u, 0x{lyr.bias_l1_addr:08x}u, "
            f"0x{lyr.src1_l1_addr:08x}u, 0x{lyr.src2_l1_addr:08x}u, 0x{lyr.aux_l1_addr:08x}u, "
            f"{lyr.attn_scale:.8e}f, "
            f"{lyr.im2col_h_in}u, {lyr.im2col_w_in}u, {lyr.im2col_h_out}u, {lyr.im2col_w_out}u, "
            f"0x{pin_addr:08x}u, "
            f"{{0x{out_addrs[0]:08x}u, 0x{out_addrs[1]:08x}u, 0x{out_addrs[2]:08x}u, 0x{out_addrs[3]:08x}u}}, "
            f"0x{dram_base:08x}u, {dram_bytes}u, "
            f"{t3_u32}"
            f"{lyr.k_logical}u, {lyr.k_padded}u, {lyr.n_logical}u, {lyr.n_padded}u, "
            f"{lyr.im2col_c_in}u, {c0_emit}u, {c1_emit}u, "
            f"{{{out_ns[0]}u, {out_ns[1]}u, {out_ns[2]}u, {out_ns[3]}u}}, "
            f"{lyr.num_q_heads}u, {lyr.num_kv_heads}u, {lyr.head_dim}u, "
            f"{{{strip_ends[0]}u, {strip_ends[1]}u, {strip_ends[2]}u, {strip_ends[3]}u}}, "
            f"{lyr.step_idx}u, "
            f"{t3_u16}"
            f"{KOP_CODE[lyr.op_kind]}u, {FMT_CODE[lyr.weight_format]}u, {lyr.fidelity}u, "
            f"{NORM_CODE[lyr.pre_norm.upper()]}u, {act_code}u, "
            f"{1 if lyr.causal else 0}u, {_gated_mode_code(lyr.gated_mode)}u, "
            f"{lyr.im2col_kh}u, {lyr.im2col_kw}u, {lyr.im2col_sh}u, {lyr.im2col_sw}u, "
            f"{lyr.im2col_ph}u, {lyr.im2col_pw}u, "
            f"{1 if lyr.norm_to_xtiled else 0}u, {1 if lyr.out_to_xtiled else 0}u, {out_count}u, "
            f"{1 if lyr.attn_fpu else 0}u, {1 if lyr.bmm_transpose_b else 0}u, "
            f"{max(1, lyr.m_groups)}u, {max(1, lyr.n_groups) if lyr.m_groups > 1 else schedule.active_tiles}u, "
            f"{1 if lyr.in_placement == 'HEIGHT_SHARDED' else 0}u, "
            f"{1 if lyr.src1_placement == 'HEIGHT_SHARDED' else 0}u, "
            f"{1 if lyr.res_placement == 'HEIGHT_SHARDED' else 0}u, "
            f"{1 if lyr.out_placement == 'HEIGHT_SHARDED' else 0}u, "
            f"{1 if lyr.shared_pack else 0}u, {max(1, lyr.next_m_groups)}u, "
            f"{1 if lyr.bias_in_k else 0}u, {1 if lyr.next_bias_in_k else 0}u, "
            f"{1 if getattr(lyr, 'native_bf16_out', False) else 0}u, "
            f"{1 if getattr(lyr, 'row_local_allgather', False) else 0}u, "
            f"{1 if getattr(lyr, 'post_res_act', False) else 0}u{t3_u8}}},"
        )
    lines.append("};")
    lines.append("#endif")
    lines.append("")
    if layers_in_dram:
        lines.append('static_assert(sizeof(AtLayerDesc) <= 384u && (sizeof(AtLayerDesc) & 63u) == 0u, "AtLayerDesc 64B stride for DRAM streaming");')
    elif has_tier3_act:
        lines.append('static_assert(sizeof(AtLayerDesc) <= 384u, "AtLayerDesc exceeds 384 B");')
    else:
        lines.append('static_assert(sizeof(AtLayerDesc) <= 184u, "AtLayerDesc exceeds 184 B");')
    lines.append('static_assert(AT_MODEL_NUM_LAYERS > 0u, "model must have at least one step");')
    lines.append(f'static_assert(AT_MODEL_ACTIVE_TILES <= {spec.grid.usable_tiles}u, "active tiles exceed target");')
    lines.append('static_assert(AT_MODEL_X_TILED_ADDR >= AT_SCRATCH_ADDR, "x_tiled inside scratch");')
    lines.append('static_assert(AT_MODEL_STRIP_OUT_ADDR >= AT_SCRATCH_ADDR, "strip_out inside scratch");')
    lines.append("")
    return "\n".join(lines)


def generate_host_runner_cpp(schedule: ATSchedule) -> str:
    """Generate standalone zero-tt-metal host runner + flat-L1 bit-exact multi-op device proxy."""
    tpl = r'''// SPDX-License-Identifier: Apache-2.0
// Auto-generated standalone host runtime + flat-L1 bit-exact Blackhole device proxy for `__MODEL_NAME__`.
// Zero tt-metal, zero Python runtime dependency.

#include "auturbo_device.h"
#include "auturbo_math.h"
#include "model_schedule_gen.h"
#include "sfpu_host_proxy_gen.h"
#include "third_party/tt_matvec.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

static inline void at_bh_pack_bf16_row(uint16_t *dst16, const float *srcf, size_t n) {
    size_t i = 0;
#if defined(__AVX2__)
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_sgn_mask = _mm256_set1_epi32(int(0x80000000u));
    const __m256i v_inf = _mm256_set1_epi32(0x7F800000);
    const __m256i v_round = _mm256_set1_epi32(0x8000);
    const __m256i v_m15 = _mm256_set1_epi32(0x7FFF);
    const __m256i v_min_norm = _mm256_set1_epi32(0x80);
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcf + i));
        const __m256i abs_v = _mm256_and_si256(v, v_abs_mask);
        const __m256i nan_m = _mm256_cmpgt_epi32(abs_v, v_inf);
        const __m256i clamped = _mm256_or_si256(_mm256_and_si256(v, v_sgn_mask), v_inf);
        v = _mm256_blendv_epi8(v, clamped, nan_m);
        __m256i r = _mm256_srli_epi32(_mm256_add_epi32(v, v_round), 16);
        const __m256i sub_m = _mm256_cmpgt_epi32(v_min_norm, _mm256_and_si256(r, v_m15));
        r = _mm256_andnot_si256(sub_m, r);
        const __m256i p = _mm256_packus_epi32(r, r);
        const __m128i lo = _mm256_castsi256_si128(p);
        const __m128i hi = _mm256_extracti128_si256(p, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst16 + i), _mm_unpacklo_epi64(lo, hi));
    }
#endif
    for (; i < n; ++i) dst16[i] = at_bh_pack_bf16(srcf[i]);
}

static inline void at_bf16_to_f32_row(float *dstf, const uint16_t *src16, size_t n) {
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src16 + i));
        const __m256i f8 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dstf + i), f8);
    }
#endif
    for (; i < n; ++i) dstf[i] = at_bf16_to_f32(src16[i]);
}

constexpr uint8_t brisc_image[] = {
#include "brisc_auturbo.inc"
};
constexpr uint8_t trisc0_image[] = {
#include "trisc0_auturbo.inc"
};
constexpr uint8_t trisc1_image[] = {
#include "trisc1_auturbo.inc"
};
constexpr uint8_t trisc2_image[] = {
#include "trisc2_auturbo.inc"
};
constexpr uint8_t ncrisc_image[] = {
#include "ncrisc_auturbo.inc"
};

static_assert(sizeof(brisc_image) <= AT_FW_END, "brisc image exceeds AT_FW_END");
static_assert(sizeof(ncrisc_image) <= AT_NCRISC_BYTES - 32u, "ncrisc image exceeds cap");
static_assert(sizeof(trisc0_image) <= AT_TRISC0_BYTES - 32u, "trisc0 exceeds cap");
static_assert(sizeof(trisc1_image) <= AT_TRISC1_BYTES - 32u, "trisc1 exceeds cap");
static_assert(sizeof(trisc2_image) <= AT_TRISC2_BYTES - 32u, "trisc2 exceeds cap");

struct ShardBlob {
    uint32_t tile_idx = 0;
    uint32_t strip_start = 0;
    uint32_t strip_count = 0;
    uint32_t pin_l1_addr = 0;
    std::vector<uint8_t> bytes;
};

struct LayerWeights {
    uint32_t bias_l1_addr = 0;
    std::vector<float> bias;
    uint32_t aux_l1_addr = 0;
    std::vector<float> aux;
    std::vector<ShardBlob> shards;
};

struct DramInitBlob {
    uint32_t kind = 0; // 1 = row-striped BF16, 2 = replicated 8-ch raw (aux_dram)
    uint32_t dram_base = 0;
    uint32_t row_stride = 0;
    uint32_t rows_per_stripe = 0;
    uint32_t h_rows = 0;
    uint32_t row_elems = 0;
    std::vector<uint8_t> bytes;
};

struct TtimgData {
    std::vector<LayerWeights> layers;
    std::vector<DramInitBlob> dram_inits;
};

TtimgData load_ttimg(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open ttimg: " + path);
    char magic[8] = {};
    uint32_t version = 0, nlayers = 0, active = 0;
    uint8_t sha[32] = {};
    f.read(magic, 8);
    f.read(reinterpret_cast<char *>(&version), 4);
    f.read(reinterpret_cast<char *>(&nlayers), 4);
    f.read(reinterpret_cast<char *>(&active), 4);
    f.read(reinterpret_cast<char *>(sha), 32);
    if (std::memcmp(magic, "TTATIMG2", 8) != 0 || version != 2u ||
        nlayers != AT_MODEL_NUM_LAYERS || active != AT_MODEL_ACTIVE_TILES) {
        throw std::runtime_error("ttimg v2 header mismatch with compiled schedule");
    }
    TtimgData img;
    img.layers.resize(nlayers);
    for (uint32_t l = 0u; l < nlayers; ++l) {
        uint32_t step = 0, b_addr = 0, b_bytes = 0, a_addr = 0, a_bytes = 0, nshards = 0;
        f.read(reinterpret_cast<char *>(&step), 4);
        f.read(reinterpret_cast<char *>(&b_addr), 4);
        f.read(reinterpret_cast<char *>(&b_bytes), 4);
        f.read(reinterpret_cast<char *>(&a_addr), 4);
        f.read(reinterpret_cast<char *>(&a_bytes), 4);
        f.read(reinterpret_cast<char *>(&nshards), 4);
        img.layers[l].bias_l1_addr = b_addr;
        if (b_bytes > 0u) {
            img.layers[l].bias.resize(b_bytes / 4u);
            f.read(reinterpret_cast<char *>(img.layers[l].bias.data()), std::streamsize(b_bytes));
        }
        img.layers[l].aux_l1_addr = a_addr;
        if (a_bytes > 0u) {
            img.layers[l].aux.resize(a_bytes / 4u);
            f.read(reinterpret_cast<char *>(img.layers[l].aux.data()), std::streamsize(a_bytes));
        }
        img.layers[l].shards.resize(nshards);
        for (uint32_t s = 0u; s < nshards; ++s) {
            ShardBlob &sb = img.layers[l].shards[s];
            uint32_t nbytes = 0;
            f.read(reinterpret_cast<char *>(&sb.tile_idx), 4);
            f.read(reinterpret_cast<char *>(&sb.strip_start), 4);
            f.read(reinterpret_cast<char *>(&sb.strip_count), 4);
            f.read(reinterpret_cast<char *>(&sb.pin_l1_addr), 4);
            f.read(reinterpret_cast<char *>(&nbytes), 4);
            sb.bytes.resize(nbytes);
            if (nbytes > 0u) {
                f.read(reinterpret_cast<char *>(sb.bytes.data()), std::streamsize(nbytes));
            }
        }
    }
    if (f.peek() != std::char_traits<char>::eof()) {
        char t3_magic[8] = {};
        uint32_t n_inits = 0u;
        f.read(t3_magic, 8);
        f.read(reinterpret_cast<char *>(&n_inits), 4);
        if (std::memcmp(t3_magic, "T3DRAM01", 8) != 0) {
            throw std::runtime_error("unexpected trailing ttimg block magic");
        }
        img.dram_inits.resize(n_inits);
        for (uint32_t i = 0u; i < n_inits; ++i) {
            DramInitBlob &di = img.dram_inits[i];
            uint32_t nbytes = 0u;
            f.read(reinterpret_cast<char *>(&di.kind), 4);
            f.read(reinterpret_cast<char *>(&di.dram_base), 4);
            f.read(reinterpret_cast<char *>(&di.row_stride), 4);
            f.read(reinterpret_cast<char *>(&di.rows_per_stripe), 4);
            f.read(reinterpret_cast<char *>(&di.h_rows), 4);
            f.read(reinterpret_cast<char *>(&di.row_elems), 4);
            f.read(reinterpret_cast<char *>(&nbytes), 4);
            di.bytes.resize(nbytes);
            if (nbytes > 0u) {
                f.read(reinterpret_cast<char *>(di.bytes.data()), std::streamsize(nbytes));
            }
        }
    }
    return img;
}

void unpack_strip_face_srca(const uint8_t *strip, size_t kt, size_t k, uint32_t fmt, uint32_t a[16][16]) {
    if (fmt == AT_FMT_BF16) {
        const auto *tile = reinterpret_cast<const uint16_t *>(strip + k * 512u);
        for (size_t kk = 0; kk < 16; ++kk) {
            for (size_t r = 0; r < 16; ++r) {
                a[kk][r] = uint32_t(tile[kk * 16 + r]) << 3;
            }
        }
        return;
    }
    const size_t kb = k & ~size_t(255);
    const size_t kl = k - kb;
    const size_t kc = (kt - kb < 256u) ? (kt - kb) : 256u;
    const size_t blk_off = kb * ((fmt == AT_FMT_BFP8) ? 272u : 144u);
    const uint8_t *blk = strip + blk_off;
    const uint8_t *exps = blk + kl * 16u;
    if (fmt == AT_FMT_BFP8) {
        const uint8_t *dat = blk + kc * 16u + kl * 256u;
        for (size_t r = 0; r < 16; ++r) {
            const uint32_t se = exps[r];
            for (size_t kk = 0; kk < 16; ++kk) {
                const uint32_t p = dat[r * 16 + kk];
                const uint32_t sign = p >> 7;
                const uint32_t mag = (p << 1) & 255u;
                uint32_t bf16 = 0u;
                if (mag != 0u) {
                    const uint32_t lz = uint32_t(std::countl_zero(mag) - 24);
                    const uint32_t e = (se - lz) & 255u;
                    bf16 = (sign << 15) | (e << 7) | ((mag << lz) & 0x7Eu);
                } else {
                    bf16 = sign ? 0xFF80u : 0u;
                }
                a[kk][r] = bf16 << 3;
            }
        }
        return;
    }
    const uint8_t *dat = blk + kc * 16u + kl * 128u;
    for (size_t r = 0; r < 16; ++r) {
        const uint32_t se = exps[r];
        for (size_t kk = 0; kk < 16; ++kk) {
            const uint32_t byte = dat[r * 8 + (kk >> 1)];
            const uint32_t nib = (kk & 1) ? (byte >> 4) : (byte & 0xFu);
            const uint32_t sign = nib >> 3;
            const uint32_t mag = (nib & 7u) << 5;
            uint32_t bf16 = 0u;
            if (mag != 0u) {
                const uint32_t lz = uint32_t(std::countl_zero(mag) - 24);
                const uint32_t e = (se - lz) & 255u;
                bf16 = (sign << 15) | (e << 7) | ((mag << lz) & 0x7Eu);
            } else {
                bf16 = sign ? 0xFF80u : 0u;
            }
            a[kk][r] = bf16 << 3;
        }
    }
}

// Flat 1.5 MiB L1-mirrored Bit-Exact Host Device Proxy covering all orthogonal opcodes.
std::vector<float> run_bit_exact_proxy(const std::vector<float> &input,
                                       const TtimgData &ttimg,
                                       uint32_t loops = 1u) {
    const auto &weights = ttimg.layers;
    std::vector<uint8_t> l1(AT_L1_END, 0u);
    auto l1_f32 = [&](uint32_t addr) -> float * {
        return reinterpret_cast<float *>(l1.data() + addr);
    };

#if AT_MODEL_HAS_TIER3_ACT
    std::unordered_map<uint32_t, std::vector<uint16_t>> dram_act_store;
    std::unordered_map<uint32_t, std::vector<uint8_t>> dram_aux_store;
    for (const auto &di : ttimg.dram_inits) {
        if (di.kind == 1u) {
            std::vector<uint16_t> buf(di.bytes.size() / 2u, 0u);
            if (!di.bytes.empty()) {
                std::memcpy(buf.data(), di.bytes.data(), di.bytes.size());
            }
            dram_act_store[di.dram_base] = std::move(buf);
        } else if (di.kind == 2u) {
            dram_aux_store[di.dram_base] = di.bytes;
        }
    }
#endif
    if constexpr (AT_MODEL_INPUT_IN_DRAM == 1u) {
#if AT_MODEL_HAS_TIER3_ACT
        size_t in_off = 0;
        for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_INPUTS; ++io_i) {
            const AtTier3IoDesc &io = AT_MODEL_T3_INPUTS[io_i];
            std::vector<uint16_t> in_bf16(io.elems, 0u);
#pragma omp parallel for schedule(static) if (io.elems >= 1024u)
            for (size_t i = 0; i < io.elems; ++i) {
                in_bf16[i] = at_bh_pack_bf16(input[in_off + i]);
            }
            dram_act_store[io.dram_base] = std::move(in_bf16);
            in_off += io.elems;
        }
#endif
    } else {
        std::memcpy(l1.data() + AT_MODEL_INPUT_L1_ADDR, input.data(), AT_MODEL_INPUT_BYTES);
    }
    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const auto &lw = weights[l];
        if (!lw.bias.empty() && lw.bias_l1_addr != 0u) {
            std::memcpy(l1.data() + lw.bias_l1_addr, lw.bias.data(), lw.bias.size() * sizeof(float));
        }
        if (!lw.aux.empty() && lw.aux_l1_addr != 0u) {
            std::memcpy(l1.data() + lw.aux_l1_addr, lw.aux.data(), lw.aux.size() * sizeof(float));
        }
    }

    uint32_t virt_im2col_addr = 0u;
    std::vector<float> virt_im2col_buf;
    uint32_t virt_xto_addr = 0u;
    uint32_t virt_xto_slot = 0u;
    std::vector<float> virt_xto_buf[2];
    std::unordered_map<uint64_t, std::vector<uint8_t>> dram_spill_store;
    const uint32_t n_loops = (loops > 0u) ? loops : 1u;

    for (uint32_t loop_i = 0u; loop_i < n_loops; ++loop_i) {
        if (loop_i > 0u) {
            if constexpr (AT_MODEL_INPUT_IN_DRAM == 0u && AT_MODEL_OUTPUT_IN_DRAM == 0u &&
                          AT_MODEL_INPUT_BYTES == AT_MODEL_OUTPUT_BYTES &&
                          AT_MODEL_INPUT_L1_ADDR != AT_MODEL_OUTPUT_L1_ADDR) {
                std::memmove(l1.data() + AT_MODEL_INPUT_L1_ADDR,
                             l1.data() + AT_MODEL_OUTPUT_L1_ADDR,
                             AT_MODEL_INPUT_BYTES);
            }
        }
    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const AtLayerDesc &lyr = AT_MODEL_LAYERS[l];
        const auto &lw = weights[l];
        const uint32_t prev_xto_addr = virt_xto_addr;
        const uint32_t prev_xto_slot = virt_xto_slot;
        virt_xto_addr = 0u;

#if AT_MODEL_HAS_TIER3_ACT
        const bool is_tier3_step =
            (lyr.op_kind == AT_KOP_CONV2D_STREAM) ||
            (lyr.op_kind == AT_KOP_FOCUS_S2D) ||
            (lyr.op_kind == AT_KOP_SLICE) ||
            (lyr.op_kind == AT_KOP_TRANSPOSE) ||
            (lyr.in_in_dram != 0u) || (lyr.out_in_dram != 0u) ||
            (lyr.src1_in_dram != 0u) || (lyr.src2_in_dram != 0u) ||
            (lyr.res_in_dram != 0u) || (lyr.aux_in_dram != 0u);
        if (is_tier3_step) {
            if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
                const uint32_t m_log = lyr.m_logical;
                const uint32_t k_log = lyr.k_logical;
                const uint32_t k_pad = lyr.k_padded;
                const uint32_t n_log = lyr.n_logical;
                const uint32_t kt = k_pad / 16u;
                const uint32_t n_strips = lyr.n_padded / 16u;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const bool res_dram = (lyr.res_in_dram != 0u);
                const bool has_res = res_dram || (lyr.residual_l1_addr != 0u);
                const bool is_gu = (lyr.activation == AT_ACT_SWIGLU_GU || lyr.activation == AT_ACT_GEGLU_GU ||
                                    lyr.activation >= AT_ACT_CUSTOM_DUAL_BASE);
                const bool split_k = (kt > 256u) &&
                                     ((kt * 8u * 32u > AT_MODEL_X_TILED_BYTES) ||
                                      (in_dram && kt * 16u * 64u > AT_MODEL_X_TILED_BYTES));
                const bool hw_sfpu_act = (!split_k) && (lyr.bias_l1_addr == 0u) && (lyr.post_res_act == 0u) &&
                                         (lyr.activation != AT_ACT_NONE);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *res_bf16 = res_dram ? dram_act_store.at(lyr.res_dram_base).data() : nullptr;
                const float *res_f32 = (!res_dram && lyr.residual_l1_addr != 0u) ? l1_f32(lyr.residual_l1_addr) : nullptr;
                const float *norm_gamma = nullptr;
                const float *norm_beta = nullptr;
                if (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes > 0u) {
                    const auto &ab = dram_aux_store.at(lyr.aux_dram_base);
                    if (lyr.aux_dram_bytes >= k_log * 4u && ab.size() >= k_log * 4u) {
                        norm_gamma = reinterpret_cast<const float *>(ab.data());
                    }
                    if (lyr.aux_dram_bytes >= 2u * k_log * 4u && ab.size() >= 2u * k_log * 4u) {
                        norm_beta = reinterpret_cast<const float *>(ab.data()) + k_log;
                    }
                } else if (lyr.aux_l1_addr != 0u) {
                    norm_gamma = l1_f32(lyr.aux_l1_addr);
                }

                std::vector<uint16_t> x_bf16(size_t(m_log) * k_pad, 0u);
#pragma omp parallel for schedule(static) if (m_log >= 8u)
                for (uint32_t r = 0u; r < m_log; ++r) {
                    uint16_t *dst_b = x_bf16.data() + size_t(r) * k_pad;
                    if (in_dram) {
                        const uint16_t *src_b = in_bf16 + size_t(r) * k_log;
                        if (lyr.pre_norm != AT_NORM_NONE) {
                            at_norm_bf16_row(src_b, dst_b, k_log, lyr.pre_norm, lyr.norm_eps, norm_gamma, norm_beta);
                        } else {
                            std::memcpy(dst_b, src_b, size_t(k_log) * 2u);
                        }
                    } else {
                        const float *src_f = in_f32 + size_t(r) * k_log;
                        if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                            at_layernorm_pack_bf16(src_f, dst_b, k_log, lyr.norm_eps);
                        } else if (lyr.pre_norm == AT_NORM_RMSNORM) {
                            at_rmsnorm_pack_bf16(src_f, dst_b, k_log, lyr.norm_eps);
                        } else {
                            for (uint32_t k = 0u; k < k_log; ++k) dst_b[k] = at_pack_bf16(src_f[k]);
                        }
                    }
                    if (lyr.bias_in_k != 0u) dst_b[k_log] = 0x3F80u;
                }

                const size_t slot_stride = is_gu ? (2u * size_t(lyr.strip_bytes)) : size_t(lyr.strip_bytes);
                std::vector<const uint8_t *> strip_g(n_strips, nullptr);
                std::vector<const uint8_t *> strip_u(n_strips, nullptr);
                for (const auto &sh_b : lw.shards) {
                    if (sh_b.strip_count == 0u) continue;
                    for (uint32_t s = 0u; s < sh_b.strip_count; ++s) {
                        const uint32_t g_s = sh_b.strip_start + s;
                        if (g_s < n_strips && strip_g[g_s] == nullptr) {
                            strip_g[g_s] = sh_b.bytes.data() + size_t(s) * slot_stride;
                            if (is_gu) strip_u[g_s] = strip_g[g_s] + lyr.strip_bytes;
                        }
                    }
                }

                std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_log) * n_log) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const size_t n_rchunks = (size_t(m_log) + 15u) / 16u;
                const size_t n_tasks = size_t(n_strips) * n_rchunks;
#pragma omp parallel for schedule(static) if (n_tasks >= 2u)
                for (size_t task = 0; task < n_tasks; ++task) {
                    const uint32_t g_s = uint32_t(task / n_rchunks);
                    const uint32_t r0 = uint32_t((task - size_t(g_s) * n_rchunks) * 16u);
                    const uint32_t rb = (m_log - r0 < 16u) ? (m_log - r0) : 16u;
                    uint32_t a_face[16][16];
                    uint32_t b_row[16];
                    float acc_g[16][16] = {};
                    float acc_u[16][16] = {};
                    if (!split_k) {
                        uint32_t dst_g[16][16] = {};
                        uint32_t dst_u[16][16] = {};
                        for (uint32_t k = 0u; k < kt; ++k) {
                            unpack_strip_face_srca(strip_g[g_s], kt, k, lyr.weight_format, a_face);
                            for (uint32_t lr = 0u; lr < rb; ++lr) {
                                const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * k_pad + size_t(k) * 16u;
                                for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[i]) << 3;
                                for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                                    tt_mvmul_row_phase(a_face, b_row, ph, dst_g[lr]);
                                }
                            }
                        }
                        if (is_gu) {
                            for (uint32_t k = 0u; k < kt; ++k) {
                                unpack_strip_face_srca(strip_u[g_s], kt, k, lyr.weight_format, a_face);
                                for (uint32_t lr = 0u; lr < rb; ++lr) {
                                    const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * k_pad + size_t(k) * 16u;
                                    for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[i]) << 3;
                                    for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                                        tt_mvmul_row_phase(a_face, b_row, ph, dst_u[lr]);
                                    }
                                }
                            }
                        }
                        for (uint32_t lr = 0u; lr < rb; ++lr) {
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                acc_g[lr][i] = q4_float(dst_g[lr][i]);
                                acc_u[lr][i] = q4_float(dst_u[lr][i]);
                            }
                        }
                    } else {
                        for (uint32_t kb = 0u; kb < kt; kb += 256u) {
                            const uint32_t kc = (kt - kb < 256u) ? (kt - kb) : 256u;
                            uint32_t dst_g[16][16] = {};
                            for (uint32_t kl = 0u; kl < kc; ++kl) {
                                unpack_strip_face_srca(strip_g[g_s], kt, kb + kl, lyr.weight_format, a_face);
                                for (uint32_t lr = 0u; lr < rb; ++lr) {
                                    const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * k_pad + size_t(kb + kl) * 16u;
                                    for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[i]) << 3;
                                    for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                                        tt_mvmul_row_phase(a_face, b_row, ph, dst_g[lr]);
                                    }
                                }
                            }
                            for (uint32_t lr = 0u; lr < rb; ++lr) {
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    const float p = q4_float(dst_g[lr][i]);
                                    acc_g[lr][i] = (kb == 0u) ? p : q4_add(acc_g[lr][i], p);
                                }
                            }
                            if (is_gu) {
                                uint32_t dst_u[16][16] = {};
                                for (uint32_t kl = 0u; kl < kc; ++kl) {
                                    unpack_strip_face_srca(strip_u[g_s], kt, kb + kl, lyr.weight_format, a_face);
                                    for (uint32_t lr = 0u; lr < rb; ++lr) {
                                        const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * k_pad + size_t(kb + kl) * 16u;
                                        for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[i]) << 3;
                                        for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                                            tt_mvmul_row_phase(a_face, b_row, ph, dst_u[lr]);
                                        }
                                    }
                                }
                                for (uint32_t lr = 0u; lr < rb; ++lr) {
                                    for (uint32_t i = 0u; i < 16u; ++i) {
                                        const float p = q4_float(dst_u[lr][i]);
                                        acc_u[lr][i] = (kb == 0u) ? p : q4_add(acc_u[lr][i], p);
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t lr = 0u; lr < rb; ++lr) {
                        const uint32_t r = r0 + lr;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t c_idx = g_s * 16u + i;
                            if (c_idx >= n_log) continue;
                            float v = acc_g[lr][i];
                            if (!split_k && is_gu) {
                                const float vu = acc_u[lr][i];
                                if (lyr.activation == AT_ACT_SWIGLU_GU) v = at_sfpu_swiglu_host_exact(v, vu);
                                else if (lyr.activation == AT_ACT_GEGLU_GU) v = at_sfpu_geglu_host_exact(v, vu);
                                else v = at_sfpu_custom_host_dual(lyr.activation, v, vu);
                            } else if (hw_sfpu_act) {
                                if (lyr.activation == AT_ACT_GELU) v = at_sfpu_gelu_tanh_host_exact(v);
                                else if (lyr.activation == AT_ACT_SILU) v = at_sfpu_silu_host_exact(v);
                                else if (lyr.activation == AT_ACT_RELU) v = at_sfpu_relu_host_exact(v);
                                else if (lyr.activation >= AT_ACT_CUSTOM_UNARY_BASE) v = at_sfpu_custom_host_unary(lyr.activation, v);
                            } else if (split_k && is_gu) {
                                const uint32_t gm = (lyr.activation == AT_ACT_SWIGLU_GU) ? 1u : 2u;
                                v = at_gated_eval_f32(v, acc_u[lr][i], gm);
                            } else {
                                if (!lw.bias.empty()) v = q4_add(v, lw.bias[c_idx]);
                                if (lyr.post_res_act == 0u) v = at_apply_activation(v, lyr.activation);
                            }
                            const size_t off = size_t(r) * n_log + c_idx;
                            if (out_dram) {
                                uint16_t y16 = at_bh_pack_bf16(v);
                                if (has_res) {
                                    const float rv = res_dram ? at_bf16_to_f32(res_bf16[off]) : res_f32[off];
                                    float v2 = q4_add(at_bf16_to_f32(y16), rv);
                                    if (lyr.post_res_act != 0u) v2 = at_apply_activation(v2, lyr.activation);
                                    y16 = at_bh_pack_bf16(v2);
                                }
                                out_bf16[off] = y16;
                            } else {
                                if (has_res) {
                                    const float rv = res_dram ? at_bf16_to_f32(res_bf16[off]) : res_f32[off];
                                    v = q4_add(v, rv);
                                }
                                if (lyr.post_res_act != 0u) v = at_apply_activation(v, lyr.activation);
                                if (lyr.out_count > 1u) {
                                    uint32_t b = 0u, base_s = 0u;
                                    while (b + 1u < lyr.out_count && g_s >= lyr.out_strip_end[b]) {
                                        base_s = lyr.out_strip_end[b];
                                        ++b;
                                    }
                                    const uint32_t dst_col = (g_s - base_s) * 16u + i;
                                    if (dst_col < lyr.out_n_logical[b]) {
                                        l1_f32(lyr.out_l1_addrs[b])[size_t(r) * lyr.out_n_logical[b] + dst_col] = v;
                                    }
                                } else {
                                    out_f32[off] = v;
                                }
                            }
                        }
                    }
                }
                if (out_dram) {
                    if (lyr.out_count > 1u) {
                        uint32_t col_off = 0u;
                        for (uint32_t b = 0u; b < lyr.out_count; ++b) {
                            const uint32_t bn = lyr.out_n_logical[b];
                            std::vector<uint16_t> b_buf(size_t(m_log) * bn, 0u);
                            for (uint32_t r = 0u; r < m_log; ++r) {
                                std::memcpy(b_buf.data() + size_t(r) * bn,
                                            out_bf16.data() + size_t(r) * n_log + col_off,
                                            size_t(bn) * 2u);
                            }
                            dram_act_store[lyr.branch_out_dram_base(b)] = std::move(b_buf);
                            col_off += bn;
                        }
                    } else {
                        dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
                    }
                }
            } else if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
                const uint32_t seq_q = lyr.m_logical;
                const uint32_t seq_kv = (lyr.src1_rows > 0u)
                                            ? lyr.src1_rows
                                            : ((lyr.k_logical > 0u) ? lyr.k_logical
                                                                    : ((lyr.im2col_h_in > 0u) ? lyr.im2col_h_in : lyr.m_logical));
                const uint32_t hq = lyr.num_q_heads ? lyr.num_q_heads : 1u;
                const uint32_t hkv = lyr.num_kv_heads ? lyr.num_kv_heads : hq;
                const uint32_t dh = lyr.head_dim ? lyr.head_dim : (lyr.n_logical / hq);
                const uint32_t q_row_elems = hq * dh;
                const uint32_t kv_row_elems = hkv * dh;
                const bool causal = (lyr.causal != 0u);
                const float scale = lyr.attn_scale;
                const bool q_dram = (lyr.in_in_dram != 0u);
                const bool k_dram = (lyr.src1_in_dram != 0u);
                const bool v_dram = (lyr.src2_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *q16 = q_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *q32 = (!q_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *k16 = k_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *k32 = (!k_dram) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                const uint16_t *v16 = v_dram ? dram_act_store.at(lyr.src2_dram_base).data() : nullptr;
                const float *v32 = (!v_dram) ? l1_f32(lyr.src2_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(seq_q) * q_row_elems) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;

                const uint32_t dh_kt = ((dh + 63u) / 64u) * 4u;
                const uint32_t d_strips = (dh + 15u) >> 4;
                const uint32_t d_pad = d_strips << 4;
                const bool fpu_ok = (dh > 0u) && (dh <= 256u) && (seq_kv >= 16u) &&
                                    (AT_MODEL_X_TILED_BYTES >= dh_kt * 8u * 32u) &&
                                    (AT_MODEL_STRIP_OUT_BYTES >= 4u * 8u * 64u);
                const bool use_hw_sfpu = fpu_ok && (lyr.attn_fpu != 0u) && (AT_MODEL_STRIP_OUT_BYTES >= 6u * 8u * 64u);
                const uint32_t scale_bits = q4_bits(scale);

                // Mirror exact BRISC run_flash_attn_tier3_mcast geometry for bit-exact HW AXPBY & FlashDecoding!
                bool mcast_ok = false;
                uint32_t kv_splits = 1u;
                if (fpu_ok && q_dram && k_dram && v_dram && out_dram && AT_MODEL_ACTIVE_TILES > 1u &&
                    lyr.src1_dram_base != 0u && lyr.src2_dram_base != 0u) {
                    const uint32_t kv_row_bytes = kv_row_elems * 2u;
                    const uint32_t dh_bytes = dh * 2u;
                    const uint32_t out_rps_m = lyr.out_rows_per_stripe ? lyr.out_rows_per_stripe : 1u;
                    const uint32_t out_stride_m = lyr.out_row_stride();
                    const uint32_t q_stride_m = lyr.in_row_stride();
                    const uint32_t k_stride_m = lyr.src1_row_stride();
                    const uint32_t v_stride_m = lyr.src2_row_stride();
                    uint32_t max_in_s = q_stride_m;
                    if (k_stride_m > max_in_s) max_in_s = k_stride_m;
                    if (v_stride_m > max_in_s) max_in_s = v_stride_m;
                    const uint32_t t3_in_b_m = (AT_MODEL_TIER3_BUF_BYTES > out_stride_m) ? (AT_MODEL_TIER3_BUF_BYTES - out_stride_m) : 0u;
                    uint32_t w_buf_cap_m = (AT_MODEL_DRAM_PING_B == AT_MODEL_DRAM_PING_A + AT_MODEL_DRAM_PING_BYTES)
                                               ? (2u * AT_MODEL_DRAM_PING_BYTES)
                                               : AT_MODEL_DRAM_PING_BYTES;
                    if (AT_MODEL_X_TILED_BYTES > w_buf_cap_m) w_buf_cap_m = AT_MODEL_X_TILED_BYTES;
                    const uint32_t so_need_mult_m = use_hw_sfpu ? 6u : 4u;
                    const uint32_t kv_mc_sz = ((64u * kv_row_bytes + 63u) & ~63u);
                    const uint32_t head_blk_sz_m = ((64u * dh_bytes + 63u) & ~63u);
                    const uint32_t n_kv_blks_m = (seq_kv + 63u) >> 6;
                    const bool full_grid_m = (AT_MODEL_GRID_ROWS >= 2u) && (AT_MODEL_GRID_COLS >= 2u) &&
                                             (AT_MODEL_ACTIVE_TILES == AT_MODEL_GRID_ROWS * AT_MODEL_GRID_COLS);
                    if (((kv_row_bytes & 15u) == 0u) && ((dh_bytes & 15u) == 0u) &&
                        (t3_in_b_m >= max_in_s) && (w_buf_cap_m > 0u)) {
                        uint32_t kv_split_mode_m = 0u;
                        auto calc_mk_m = [&](uint32_t hg_c) -> uint32_t {
                            uint32_t mk = 0u;
                            for (uint32_t hg = 0u; hg < hg_c; ++hg) {
                                const uint32_t h0 = (hg * hq) / hg_c;
                                const uint32_t h1 = ((hg + 1u) * hq) / hg_c;
                                if (h1 <= h0) continue;
                                const uint32_t kh0 = (h0 * hkv) / hq;
                                const uint32_t kh1 = ((h1 - 1u) * hkv) / hq + 1u;
                                if (kh1 - kh0 > mk) mk = kh1 - kh0;
                            }
                            return mk ? mk : 1u;
                        };
                        auto try_grp_m = [&](uint32_t mode_id, uint32_t grp_sz, uint32_t max_s, uint32_t cand_bq) -> bool {
                            if (so_need_mult_m * cand_bq * 64u > AT_MODEL_STRIP_OUT_BYTES ||
                                (out_rps_m > 1u && (cand_bq % out_rps_m) != 0u)) return false;
                            const uint32_t n_qb_c = (seq_q + cand_bq - 1u) / cand_bq;
                            if (n_qb_c == 0u || n_qb_c > grp_sz) return false;
                            const uint32_t max_hg = grp_sz / n_qb_c;
                            if (max_hg == 0u) return false;
                            const uint32_t mhc_c = (hq + max_hg - 1u) / max_hg;
                            const uint32_t hg_c = (hq + mhc_c - 1u) / mhc_c;
                            if (hg_c == 0u || hg_c > max_hg) return false;
                            const uint32_t qhs_c = ((dh_kt * cand_bq * 32u + 63u) & ~63u);
                            const uint32_t qsz_c = mhc_c * qhs_c;
                            const uint32_t osz_c = ((mhc_c * cand_bq * d_pad * 4u + 63u) & ~63u);
                            const uint32_t psz_c = ((mhc_c * 4u * cand_bq * 16u * 2u + 63u) & ~63u);
                            const uint32_t msz_c = ((mhc_c * 4u * cand_bq * 4u + 63u) & ~63u);
                            const bool hl_ok_c = (hkv >= 4u && hkv <= 64u && hg_c <= 64u);
                            const uint32_t mk_c = hl_ok_c ? calc_mk_m(hg_c) : hkv;
                            const uint32_t kv_need_c =
                                (hl_ok_c && (2u * mk_c * head_blk_sz_m < 2u * kv_mc_sz))
                                    ? (2u * mk_c * head_blk_sz_m)
                                    : (2u * kv_mc_sz);
                            const uint32_t tot_c = kv_need_c + qsz_c + osz_c + psz_c + msz_c;
                            const uint32_t rx_dead_c = kv_need_c + qsz_c;
                            const uint32_t rx_cap_c = (rx_dead_c > 49152u) ? rx_dead_c : 49152u;
                            if (tot_c > w_buf_cap_m || osz_c + msz_c > rx_cap_c) return false;
                            kv_split_mode_m = mode_id;
                            kv_splits = (max_s < n_kv_blks_m) ? max_s : n_kv_blks_m;
                            mcast_ok = true;
                            return true;
                        };
                        if (use_hw_sfpu && (!causal) && full_grid_m && seq_q <= 64u && n_kv_blks_m >= 4u) {
                            const uint32_t half_r_m = AT_MODEL_GRID_ROWS >> 1;
                            const uint32_t b2_m = (n_kv_blks_m + AT_MODEL_GRID_ROWS - 1u) / AT_MODEL_GRID_ROWS;
                            const uint32_t b3_m = (half_r_m > 0u) ? ((n_kv_blks_m + half_r_m - 1u) / half_r_m) : n_kv_blks_m;
                            const uint32_t mhc2_m = (hq + AT_MODEL_GRID_COLS - 1u) / AT_MODEL_GRID_COLS;
                            const uint32_t mhc3_64_m = (hq + 2u * AT_MODEL_GRID_COLS - 1u) / (2u * AT_MODEL_GRID_COLS);
                            if (seq_q <= 32u) {
                                try_grp_m(2u, AT_MODEL_GRID_COLS, AT_MODEL_GRID_ROWS, 32u);
                            } else if (b2_m == 1u && b3_m > 1u && b2_m * mhc2_m < b3_m * mhc3_64_m) {
                                try_grp_m(2u, AT_MODEL_GRID_COLS, AT_MODEL_GRID_ROWS, 64u);
                            }
                            if (kv_split_mode_m == 0u && ((AT_MODEL_GRID_ROWS & 1u) == 0u) && AT_MODEL_GRID_ROWS >= 4u) {
                                if (seq_q > 32u && hq <= AT_MODEL_GRID_COLS) {
                                    try_grp_m(3u, 2u * AT_MODEL_GRID_COLS, half_r_m, 32u);
                                }
                                if (kv_split_mode_m == 0u && n_kv_blks_m >= 6u) {
                                    try_grp_m(3u, 2u * AT_MODEL_GRID_COLS, half_r_m, 64u);
                                }
                            }
                            if (kv_split_mode_m == 0u) {
                                try_grp_m(2u, AT_MODEL_GRID_COLS, AT_MODEL_GRID_ROWS, 64u);
                            }
                        }
                        if (kv_split_mode_m == 0u) {
                            uint32_t bq_step_m = (seq_q >= 128u) ? 64u : ((seq_q >= 64u) ? 32u : 16u);
                            if (so_need_mult_m * bq_step_m * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps_m > 1u && (bq_step_m % out_rps_m) != 0u)) bq_step_m = 32u;
                            if (so_need_mult_m * bq_step_m * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps_m > 1u && (bq_step_m % out_rps_m) != 0u)) bq_step_m = 16u;
                            if (so_need_mult_m * bq_step_m * 64u > AT_MODEL_STRIP_OUT_BYTES || (out_rps_m > 1u && (bq_step_m % out_rps_m) != 0u)) bq_step_m = 8u;
                            if ((so_need_mult_m * bq_step_m * 64u <= AT_MODEL_STRIP_OUT_BYTES) &&
                                (out_rps_m == 1u || (bq_step_m % out_rps_m) == 0u)) {
                                while (bq_step_m > 8u) {
                                    const uint32_t nb = bq_step_m >> 1;
                                    if (out_rps_m > 1u && (nb % out_rps_m) != 0u) break;
                                    const uint32_t n_qb_cur = (seq_q + bq_step_m - 1u) / bq_step_m;
                                    const uint32_t n_qb_next = (seq_q + nb - 1u) / nb;
                                    if (n_qb_next > AT_MODEL_ACTIVE_TILES) break;
                                    uint32_t hg_cur = (n_qb_cur > 0u) ? (AT_MODEL_ACTIVE_TILES / n_qb_cur) : 1u;
                                    if (hg_cur > hq) hg_cur = hq;
                                    uint32_t hg_next = (n_qb_next > 0u) ? (AT_MODEL_ACTIVE_TILES / n_qb_next) : 1u;
                                    if (hg_next > hq) hg_next = hq;
                                    const uint32_t mhc_cur = (hq + hg_cur - 1u) / hg_cur;
                                    const uint32_t mhc_next = (hq + hg_next - 1u) / hg_next;
                                    if ((n_qb_next * hq <= AT_MODEL_ACTIVE_TILES) ||
                                        (mhc_next * nb < mhc_cur * bq_step_m && mhc_next <= mhc_cur + 1u)) {
                                        bq_step_m = nb;
                                    } else {
                                        break;
                                    }
                                }
                                const uint32_t n_qb_m = (seq_q + bq_step_m - 1u) / bq_step_m;
                                uint32_t hg_m = (n_qb_m > 0u) ? (AT_MODEL_ACTIVE_TILES / n_qb_m) : 1u;
                                if (hg_m < 1u) hg_m = 1u;
                                if (hg_m > hq) hg_m = hq;
                                uint32_t q_sz_m = 0u, o_acc_sz_m = 0u, ml_sz_m = 0u, total_w_m = 0u;
                                while (true) {
                                    const uint32_t max_hc_m = (hq + hg_m - 1u) / hg_m;
                                    const uint32_t q_hs_m = ((dh_kt * bq_step_m * 32u + 63u) & ~63u);
                                    q_sz_m = max_hc_m * q_hs_m;
                                    o_acc_sz_m = ((max_hc_m * bq_step_m * d_pad * 4u + 63u) & ~63u);
                                    const uint32_t p_sz_m = ((max_hc_m * 4u * bq_step_m * 16u * 2u + 63u) & ~63u);
                                    ml_sz_m = ((max_hc_m * 4u * bq_step_m * 4u + 63u) & ~63u);
                                    total_w_m = kv_mc_sz + q_sz_m + o_acc_sz_m + p_sz_m + ml_sz_m;
                                    if (total_w_m <= w_buf_cap_m) { mcast_ok = true; break; }
                                    if (hg_m >= hq || hg_m >= AT_MODEL_ACTIVE_TILES) {
                                        if (bq_step_m > 8u) {
                                            const uint32_t nb = bq_step_m >> 1;
                                            if (out_rps_m == 1u || (nb % out_rps_m) == 0u) {
                                                bq_step_m = nb;
                                                const uint32_t nqn = (seq_q + bq_step_m - 1u) / bq_step_m;
                                                hg_m = (nqn > 0u) ? (AT_MODEL_ACTIVE_TILES / nqn) : 1u;
                                                if (hg_m < 1u) hg_m = 1u;
                                                if (hg_m > hq) hg_m = hq;
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                    ++hg_m;
                                }
                                if (mcast_ok) {
                                    const uint32_t n_qb_e = (seq_q + bq_step_m - 1u) / bq_step_m;
                                    const uint32_t n_base_m = n_qb_e * hg_m;
                                    const uint32_t rx_cap_2 = (4u * kv_mc_sz + q_sz_m > 49152u) ? (4u * kv_mc_sz + q_sz_m) : 49152u;
                                    if ((!causal) && (seq_kv >= 256u) && (n_base_m * 2u <= AT_MODEL_ACTIVE_TILES) &&
                                        (o_acc_sz_m + ml_sz_m <= rx_cap_2) && (total_w_m + 3u * kv_mc_sz <= w_buf_cap_m)) {
                                        kv_splits = 2u;
                                    }
                                }
                            }
                        }
                    }
                }

                if (fpu_ok) {
#pragma omp parallel for schedule(static) if (hq * seq_q >= 16u)
                    for (uint32_t task = 0u; task < hq * seq_q; ++task) {
                        const uint32_t qh = task / seq_q;
                        const uint32_t qi = task - qh * seq_q;
                        const uint32_t kvh = (qh * hkv) / hq;
                        std::vector<uint16_t> q_row(dh_kt * 16u, 0u);
                        for (uint32_t d = 0u; d < dh; ++d) {
                            const size_t qo = size_t(qi) * q_row_elems + qh * dh + d;
                            q_row[d] = q_dram ? q16[qo] : at_pack_bf16(q32[qo]);
                        }
                        const uint32_t lim = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
                        uint32_t a_face[16][16];
                        uint32_t b_row[16];
                        auto run_kv_range = [&](uint32_t kb_start, uint32_t kb_end, std::vector<float> &oa_out, float &m_out, float &l_out) {
                            oa_out.assign(d_pad, 0.0f);
                            m_out = -1.0e30f;
                            l_out = 0.0f;
                            for (uint32_t kb = kb_start; kb < kb_end; kb += 64u) {
                                const bool is_first = (kb == kb_start);
                                const uint32_t vk = (kb_end - kb < 64u) ? (kb_end - kb) : 64u;
                                const uint32_t k_valid_hw = (seq_kv - kb < 64u) ? (seq_kv - kb) : 64u;
                                const uint32_t k_strips = (vk + 15u) >> 4;
                                const uint32_t k_strips_hw = (k_valid_hw + 15u) >> 4;
                                const bool full_unmasked =
                                    use_hw_sfpu && (vk == 64u || (!causal && (vk & 15u) == 0u)) &&
                                    (!causal || (kb + 64u <= qi));
                                const bool hw_masked_softmax = mcast_ok && use_hw_sfpu && (!full_unmasked);
                                const uint32_t eff_k_strips = hw_masked_softmax ? k_strips_hw : k_strips;
                                const uint32_t eff_kv_pack = hw_masked_softmax ? k_valid_hw : vk;
                                std::vector<uint16_t> kw(size_t(eff_k_strips) * dh_kt * 256u, 0u);
                                for (uint32_t n = 0u; n < eff_kv_pack; ++n) {
                                    const uint32_t ks = n >> 4;
                                    const uint32_t n_loc = n & 15u;
                                    const size_t ko_base = size_t(kb + n) * kv_row_elems + kvh * dh;
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        kw[((ks * dh_kt + (d >> 4)) << 8) + ((d & 15u) << 4) + n_loc] =
                                            k_dram ? k16[ko_base + d] : at_pack_bf16(k32[ko_base + d]);
                                    }
                                }
                                float mb = -1.0e30f;
                                float lb = 0.0f;
                                uint16_t p_row[64] = {};
                                if (full_unmasked || hw_masked_softmax) {
                                    uint32_t s_bits[64] = {};
                                    for (uint32_t ks = 0u; ks < eff_k_strips; ++ks) {
                                        const uint8_t *strip = reinterpret_cast<const uint8_t *>(kw.data() + size_t(ks) * dh_kt * 256u);
                                        uint32_t dst[16] = {};
                                        for (uint32_t k = 0u; k < dh_kt; ++k) {
                                            unpack_strip_face_srca(strip, dh_kt, k, AT_FMT_BF16, a_face);
                                            for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(q_row[k * 16u + i]) << 3;
                                            for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                                        }
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            const uint32_t ci = ks * 16u + i;
                                            const uint32_t raw_bits = (hw_masked_softmax && ci >= vk) ? 0xE0AD78ECu : dst[i];
                                            s_bits[ci] = q4_sfpu_mul(raw_bits, scale_bits);
                                        }
                                    }
                                    uint32_t mb_b = at_sfpu_reduce_max_16_host_exact(&s_bits[0]);
                                    for (uint32_t ks = 1u; ks < eff_k_strips; ++ks) {
                                        const uint32_t mk = at_sfpu_reduce_max_16_host_exact(&s_bits[ks * 16u]);
                                        mb_b = at_sfpu_max_bits(mk, mb_b);
                                    }
                                    mb = q4_float(mb_b);
                                    uint32_t lb_b = 0u;
                                    for (uint32_t ks = 0u; ks < eff_k_strips; ++ks) {
                                        uint32_t pe[16];
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            const uint32_t diff = q4_sfpu_mad(s_bits[ks * 16u + i], 0x3F800000u, mb_b ^ 0x80000000u);
                                            pe[i] = at_sfpu_exp_neg_bits_host_exact(diff);
                                            p_row[ks * 16u + i] = mcast_ok ? at_bh_pack_bf16(q4_float(pe[i])) : at_pack_bf16(q4_float(pe[i]));
                                        }
                                        const uint32_t lk = at_sfpu_reduce_sum_16_host_exact(pe);
                                        lb_b = (ks == 0u) ? lk : q4_sfpu_mad(lk, 0x3F800000u, lb_b);
                                    }
                                    lb = q4_float(lb_b);
                                } else {
                                    float s_row[64] = {};
                                    for (uint32_t ks = 0u; ks < k_strips; ++ks) {
                                        const uint8_t *strip = reinterpret_cast<const uint8_t *>(kw.data() + size_t(ks) * dh_kt * 256u);
                                        uint32_t dst[16] = {};
                                        for (uint32_t k = 0u; k < dh_kt; ++k) {
                                            unpack_strip_face_srca(strip, dh_kt, k, AT_FMT_BF16, a_face);
                                            for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(q_row[k * 16u + i]) << 3;
                                            for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                                        }
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            const uint32_t ci = ks * 16u + i;
                                            if (ci < vk) {
                                                const float sc = q4_mul(q4_float(dst[i]), scale);
                                                s_row[ci] = sc;
                                                if (sc > mb) mb = sc;
                                            }
                                        }
                                    }
                                    for (uint32_t ci = 0u; ci < vk; ++ci) {
                                        const float pv = q4_exp(q4_sub(s_row[ci], mb));
                                        lb = q4_add(lb, pv);
                                        p_row[ci] = at_pack_bf16(pv);
                                    }
                                }
                                std::vector<uint16_t> vw(size_t(d_strips) * 4u * 256u, 0u);
                                for (uint32_t k = 0u; k < eff_kv_pack; ++k) {
                                    const uint32_t kt_v = k >> 4;
                                    const uint32_t k_loc = k & 15u;
                                    const size_t vo_base = size_t(kb + k) * kv_row_elems + kvh * dh;
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        vw[(((d >> 4) * 4u + kt_v) << 8) + (k_loc << 4) + (d & 15u)] =
                                            v_dram ? v16[vo_base + d] : at_pack_bf16(v32[vo_base + d]);
                                    }
                                }
                                float alpha = 0.0f, beta = 1.0f;
                                if (is_first) {
                                    m_out = mb;
                                    l_out = lb;
                                } else {
                                    const float m_old = m_out;
                                    const float m_new = (mb > m_old) ? mb : m_old;
                                    alpha = q4_exp(q4_sub(m_old, m_new));
                                    beta = q4_exp(q4_sub(mb, m_new));
                                    l_out = q4_fma(l_out, alpha, q4_mul(lb, beta));
                                    m_out = m_new;
                                }
                                for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                                    const uint8_t *strip = reinterpret_cast<const uint8_t *>(vw.data() + size_t(ds) * 4u * 256u);
                                    uint32_t dst[16] = {};
                                    for (uint32_t k = 0u; k < 4u; ++k) {
                                        unpack_strip_face_srca(strip, 4u, k, AT_FMT_BF16, a_face);
                                        for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(p_row[k * 16u + i]) << 3;
                                        for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                                    }
                                    for (uint32_t i = 0u; i < 16u; ++i) {
                                        const float ov = q4_float(dst[i]);
                                        const uint32_t d = ds * 16u + i;
                                        if (is_first) {
                                            oa_out[d] = ov;
                                        } else if (mcast_ok && use_hw_sfpu) {
                                            oa_out[d] = q4_float(q4_sfpu_mad(q4_bits(oa_out[d]), q4_bits(alpha),
                                                                             q4_sfpu_mul(q4_bits(ov), q4_bits(beta))));
                                        } else {
                                            oa_out[d] = q4_fma(oa_out[d], alpha, q4_mul(ov, beta));
                                        }
                                    }
                                }
                            }
                        };
                        std::vector<float> o_acc;
                        float m_acc = -1.0e30f, l_acc = 0.0f;
                        if (kv_splits > 1u) {
                            const uint32_t n_kv_blks_h = (lim + 63u) >> 6;
                            std::vector<std::vector<float>> sp_o(kv_splits);
                            std::vector<float> sp_m(kv_splits, -1.0e30f), sp_l(kv_splits, 0.0f);
                            for (uint32_t sp = 0u; sp < kv_splits; ++sp) {
                                const uint32_t b0 = (sp * n_kv_blks_h) / kv_splits;
                                const uint32_t b1 = ((sp + 1u) * n_kv_blks_h) / kv_splits;
                                const uint32_t k0 = b0 << 6;
                                const uint32_t k1 = ((b1 << 6) < lim) ? (b1 << 6) : lim;
                                run_kv_range(k0, k1, sp_o[sp], sp_m[sp], sp_l[sp]);
                            }
                            for (uint32_t step = 1u; step < kv_splits; step <<= 1) {
                                for (uint32_t sp = 0u; sp + step < kv_splits; sp += (step << 1)) {
                                    const float m0 = sp_m[sp], m1 = sp_m[sp + step];
                                    const float m_new = (m1 > m0) ? m1 : m0;
                                    const float a0 = q4_exp(q4_sub(m0, m_new));
                                    const float a1 = q4_exp(q4_sub(m1, m_new));
                                    sp_m[sp] = m_new;
                                    sp_l[sp] = q4_fma(sp_l[sp], a0, q4_mul(sp_l[sp + step], a1));
                                    for (uint32_t d = 0u; d < dh; ++d) {
                                        if (mcast_ok && use_hw_sfpu) {
                                            sp_o[sp][d] = q4_float(q4_sfpu_mad(q4_bits(sp_o[sp][d]), q4_bits(a0),
                                                                               q4_sfpu_mul(q4_bits(sp_o[sp + step][d]), q4_bits(a1))));
                                        } else {
                                            sp_o[sp][d] = q4_fma(sp_o[sp][d], a0, q4_mul(sp_o[sp + step][d], a1));
                                        }
                                    }
                                }
                            }
                            o_acc = std::move(sp_o[0]);
                            m_acc = sp_m[0];
                            l_acc = sp_l[0];
                        } else {
                            run_kv_range(0u, lim, o_acc, m_acc, l_acc);
                        }
                        const float inv_l = (l_acc > 0.0f) ? q4_recip(l_acc) : 0.0f;
                        const size_t o_base = size_t(qi) * q_row_elems + qh * dh;
                        for (uint32_t d = 0u; d < dh; ++d) {
                            const float y = (mcast_ok && use_hw_sfpu)
                                                ? q4_float(q4_sfpu_mul(q4_bits(o_acc[d]), q4_bits(inv_l)))
                                                : q4_mul(o_acc[d], inv_l);
                            if (out_dram) out_bf16[o_base + d] = at_bh_pack_bf16(y);
                            else out_f32[o_base + d] = y;
                        }
                    }
                } else {
#pragma omp parallel for schedule(static) if (hq * seq_q >= 16u)
                    for (uint32_t task = 0u; task < hq * seq_q; ++task) {
                        const uint32_t qh = task / seq_q;
                        const uint32_t qi = task - qh * seq_q;
                        const uint32_t kvh = (qh * hkv) / hq;
                        const uint32_t k_end = causal ? ((qi + 1u < seq_kv) ? (qi + 1u) : seq_kv) : seq_kv;
                        std::vector<float> q_loc(dh, 0.0f);
                        std::vector<float> o_acc(dh, 0.0f);
                        for (uint32_t d = 0u; d < dh; ++d) {
                            const size_t qo = size_t(qi) * q_row_elems + qh * dh + d;
                            q_loc[d] = q_dram ? at_bf16_to_f32(q16[qo]) : q32[qo];
                        }
                        float m = -1.0e30f;
                        float l = 0.0f;
                        for (uint32_t ki = 0u; ki < k_end; ++ki) {
                            float dot = 0.0f;
                            const size_t ko_base = size_t(ki) * kv_row_elems + kvh * dh;
                            for (uint32_t d = 0u; d < dh; ++d) {
                                const float kv = k_dram ? at_bf16_to_f32(k16[ko_base + d]) : k32[ko_base + d];
                                dot = q4_fma(q_loc[d], kv, dot);
                            }
                            const float score = q4_mul(dot, scale);
                            const float m_new = (score > m) ? score : m;
                            const float alpha = (ki == 0u) ? 0.0f : q4_exp(q4_sub(m, m_new));
                            const float pv = q4_exp(q4_sub(score, m_new));
                            l = q4_fma(l, alpha, pv);
                            for (uint32_t d = 0u; d < dh; ++d) {
                                const float vv = v_dram ? at_bf16_to_f32(v16[ko_base + d]) : v32[ko_base + d];
                                o_acc[d] = q4_fma(o_acc[d], alpha, q4_mul(pv, vv));
                            }
                            m = m_new;
                        }
                        const float inv_l = (l > 0.0f) ? q4_recip(l) : 0.0f;
                        const size_t o_base = size_t(qi) * q_row_elems + qh * dh;
                        for (uint32_t d = 0u; d < dh; ++d) {
                            const float y = q4_mul(o_acc[d], inv_l);
                            if (out_dram) out_bf16[o_base + d] = at_bh_pack_bf16(y);
                            else out_f32[o_base + d] = y;
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_NORM) {
                const uint32_t c_dim = lyr.k_logical;
                const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : 1u;
                const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);
                const bool is_qknorm = (lyr.head_dim > 0u) && (lyr.head_dim < c_dim);
                const uint32_t norm_dim = is_qknorm ? lyr.head_dim : c_dim;
                const uint32_t n_heads = is_qknorm ? (c_dim / norm_dim) : 1u;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const float *gamma = nullptr;
                const float *beta = nullptr;
                if (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes > 0u) {
                    const auto &ab = dram_aux_store.at(lyr.aux_dram_base);
                    if (lyr.aux_dram_bytes >= norm_dim * 4u && ab.size() >= norm_dim * 4u) {
                        gamma = reinterpret_cast<const float *>(ab.data());
                    }
                    if (lyr.aux_dram_bytes >= 2u * norm_dim * 4u && ab.size() >= 2u * norm_dim * 4u) {
                        beta = reinterpret_cast<const float *>(ab.data()) + norm_dim;
                    }
                } else if (lyr.aux_l1_addr != 0u) {
                    gamma = l1_f32(lyr.aux_l1_addr);
                }
                const size_t total_vecs = size_t(h_out) * w_out;
                std::vector<uint16_t> out_bf16(out_dram ? (total_vecs * c_dim) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (total_vecs >= 8u)
                for (size_t r = 0; r < total_vecs; ++r) {
                    std::vector<uint16_t> tmp_in(in_dram ? 0u : norm_dim);
                    std::vector<uint16_t> tmp_out(out_dram ? 0u : norm_dim);
                    for (uint32_t h = 0u; h < n_heads; ++h) {
                        const size_t off = r * c_dim + h * norm_dim;
                        const uint16_t *src_b = in_dram ? (in_bf16 + off) : tmp_in.data();
                        if (!in_dram) {
                            for (uint32_t i = 0u; i < norm_dim; ++i) tmp_in[i] = at_bh_pack_bf16(in_f32[off + i]);
                        }
                        if (out_dram) {
                            at_norm_bf16_row(src_b, out_bf16.data() + off, norm_dim, lyr.pre_norm, lyr.norm_eps, gamma, beta);
                        } else {
                            at_norm_bf16_row(src_b, tmp_out.data(), norm_dim, lyr.pre_norm, lyr.norm_eps, gamma, beta);
                            for (uint32_t i = 0u; i < norm_dim; ++i) out_f32[off + i] = at_bf16_to_f32(tmp_out[i]);
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_ADARMS_NORM) {
                const uint32_t c_dim = lyr.k_logical;
                const uint32_t m_rows = lyr.m_logical;
                const bool per_row = (lyr.gated_mode != 0u);
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool sc_dram = (lyr.src1_in_dram != 0u);
                const bool sh_dram = (lyr.src2_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *x16_all = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *x32_all = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *sc16_all = sc_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *sc32_all = (!sc_dram && lyr.src1_l1_addr != 0u) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                const uint16_t *sh16_all = sh_dram ? dram_act_store.at(lyr.src2_dram_base).data() : nullptr;
                const float *sh32_all = (!sh_dram && lyr.src2_l1_addr != 0u) ? l1_f32(lyr.src2_l1_addr) : nullptr;
                const float *gm = nullptr;
                if (lyr.aux_in_dram != 0u && lyr.aux_dram_bytes >= c_dim * 4u) {
                    gm = reinterpret_cast<const float *>(dram_aux_store.at(lyr.aux_dram_base).data());
                } else if (lyr.aux_l1_addr != 0u) {
                    gm = l1_f32(lyr.aux_l1_addr);
                }
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_rows) * c_dim) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const float inv_c = (c_dim > 0u) ? q4_recip(float(c_dim)) : 0.0f;
#pragma omp parallel for schedule(static) if (m_rows >= 8u)
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const size_t x_off = size_t(r) * c_dim;
                    const size_t c_off = per_row ? x_off : 0u;
                    float sq_sum = 0.0f;
                    if (in_dram && c_dim > 512u && (c_dim & 7u) == 0u) {
                        const uint32_t np = c_dim >> 1;
                        float part[4] = {};
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            const uint32_t j0 = (q * np) >> 2;
                            const uint32_t j1 = ((q + 1u) * np) >> 2;
                            float s0 = 0.0f, s1 = 0.0f;
                            for (uint32_t j = j0; j < j1; ++j) {
                                const float v0 = at_bf16_to_f32(x16_all[x_off + (j << 1)]);
                                const float v1 = at_bf16_to_f32(x16_all[x_off + (j << 1) + 1u]);
                                s0 = q4_fma(v0, v0, s0);
                                s1 = q4_fma(v1, v1, s1);
                            }
                            part[q] = q4_add(s0, s1);
                        }
                        sq_sum = q4_add(q4_add(part[0], part[1]), q4_add(part[2], part[3]));
                    } else {
                        for (uint32_t i = 0u; i < c_dim; ++i) {
                            const float v = in_dram ? at_bf16_to_f32(x16_all[x_off + i]) : x32_all[x_off + i];
                            sq_sum = q4_fma(v, v, sq_sum);
                        }
                    }
                    const float rstd = q4_rsqrt(q4_add(q4_mul(sq_sum, inv_c), lyr.norm_eps));
                    for (uint32_t i = 0u; i < c_dim; ++i) {
                        float nx = q4_mul(in_dram ? at_bf16_to_f32(x16_all[x_off + i]) : x32_all[x_off + i], rstd);
                        if (gm) nx = q4_mul(nx, gm[i]);
                        const float sc_v = sc16_all ? q4_add(1.0f, at_bf16_to_f32(sc16_all[c_off + i]))
                                                    : (sc32_all ? q4_add(1.0f, sc32_all[c_off + i]) : 1.0f);
                        const float sh_v = sh16_all ? at_bf16_to_f32(sh16_all[c_off + i])
                                                    : (sh32_all ? sh32_all[c_off + i] : 0.0f);
                        const float y = q4_fma(sc_v, nx, sh_v);
                        if (out_dram) out_bf16[x_off + i] = at_bh_pack_bf16(y);
                        else out_f32[x_off + i] = y;
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_ROPE) {
                const uint32_t seq = lyr.m_logical;
                const uint32_t n_heads = lyr.num_q_heads ? lyr.num_q_heads : 1u;
                const uint32_t dh = lyr.head_dim;
                const uint32_t row_elems = n_heads * dh;
                const uint32_t style = lyr.rope_style;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const bool aux_dram = (lyr.aux_in_dram != 0u);
                const uint32_t row_floats = (aux_dram && seq > 0u && lyr.aux_dram_bytes > 0u)
                                                ? ((lyr.aux_dram_bytes >> 2) / seq)
                                                : dh;
                const uint32_t tbl_dim = (row_floats >= 2u) ? (row_floats >> 1) : (dh >> 1);
                const float *tbl = aux_dram
                                       ? reinterpret_cast<const float *>(dram_aux_store.at(lyr.aux_dram_base).data())
                                       : l1_f32(lyr.aux_l1_addr);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(seq) * row_elems) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (seq >= 8u)
                for (uint32_t r = 0u; r < seq; ++r) {
                    const float *cos_row = tbl + size_t(r) * (2u * tbl_dim);
                    const float *sin_row = cos_row + tbl_dim;
                    std::vector<uint16_t> tmp_in(in_dram ? 0u : row_elems);
                    std::vector<uint16_t> tmp_out(out_dram ? 0u : row_elems);
                    const uint16_t *src_b = in_dram ? (in_bf16 + size_t(r) * row_elems) : tmp_in.data();
                    if (!in_dram) {
                        for (uint32_t i = 0u; i < row_elems; ++i) tmp_in[i] = at_bh_pack_bf16(in_f32[size_t(r) * row_elems + i]);
                    }
                    if (out_dram) {
                        at_apply_rope_table_row(src_b, out_bf16.data() + size_t(r) * row_elems,
                                                n_heads, dh, cos_row, sin_row, tbl_dim, style);
                    } else {
                        at_apply_rope_table_row(src_b, tmp_out.data(), n_heads, dh, cos_row, sin_row, tbl_dim, style);
                        for (uint32_t i = 0u; i < row_elems; ++i) {
                            out_f32[size_t(r) * row_elems + i] = at_bf16_to_f32(tmp_out[i]);
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
                if (lyr.out_count >= 2u && in_dram && out_dram && lyr.src1_in_dram != 0u) {
                    const uint32_t nk_heads = lyr.num_kv_heads ? lyr.num_kv_heads : 1u;
                    const uint32_t k_row_elems = nk_heads * dh;
                    const uint16_t *k_in_bf16 = dram_act_store.at(lyr.src1_dram_base).data();
                    std::vector<uint16_t> k_out_bf16(size_t(seq) * k_row_elems, 0u);
#pragma omp parallel for schedule(static) if (seq >= 8u)
                    for (uint32_t r = 0u; r < seq; ++r) {
                        const float *cos_row = tbl + size_t(r) * (2u * tbl_dim);
                        const float *sin_row = cos_row + tbl_dim;
                        at_apply_rope_table_row(k_in_bf16 + size_t(r) * k_row_elems,
                                                k_out_bf16.data() + size_t(r) * k_row_elems,
                                                nk_heads, dh, cos_row, sin_row, tbl_dim, style);
                    }
                    dram_act_store[lyr.branch_out_dram_base(1u)] = std::move(k_out_bf16);
                }
            } else if (lyr.op_kind == AT_KOP_SLICE) {
                const uint32_t s_dim = lyr.slice_dim;
                const uint32_t s_start = lyr.slice_start;
                const uint32_t src_cols = lyr.slice_src_cols ? lyr.slice_src_cols : lyr.k_logical;
                const uint32_t out_cols = lyr.n_logical;
                const uint32_t m_out = lyr.m_logical;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_out) * out_cols) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (m_out >= 16u)
                for (uint32_t r = 0u; r < m_out; ++r) {
                    const size_t r_src = (s_dim == 0u) ? (size_t(r) + s_start) : size_t(r);
                    const size_t c_off = (s_dim == 1u) ? size_t(s_start) : 0u;
                    const size_t s_base = r_src * src_cols + c_off;
                    const size_t d_base = size_t(r) * out_cols;
                    for (uint32_t i = 0u; i < out_cols; ++i) {
                        if (out_dram) out_bf16[d_base + i] = in_dram ? in_bf16[s_base + i] : at_bh_pack_bf16(in_f32[s_base + i]);
                        else out_f32[d_base + i] = in_dram ? at_bf16_to_f32(in_bf16[s_base + i]) : in_f32[s_base + i];
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_TRANSPOSE) {
                uint32_t in_sh[4], perm[4], out_sh[4];
                for (uint32_t a = 0u; a < 4u; ++a) {
                    in_sh[a] = lyr.transpose_in_shape[a] ? lyr.transpose_in_shape[a] : 1u;
                    perm[a] = lyr.transpose_perm[a] & 3u;
                }
                for (uint32_t a = 0u; a < 4u; ++a) out_sh[a] = in_sh[perm[a]];
                const size_t total = size_t(out_sh[0]) * out_sh[1] * out_sh[2] * out_sh[3];
                const size_t in_s2 = in_sh[3];
                const size_t in_s1 = size_t(in_sh[2]) * in_s2;
                const size_t in_s0 = size_t(in_sh[1]) * in_s1;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? total : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (total >= 1024u)
                for (size_t out_f = 0; out_f < total; ++out_f) {
                    size_t tmp = out_f;
                    const size_t o3 = tmp % out_sh[3]; tmp /= out_sh[3];
                    const size_t o2 = tmp % out_sh[2]; tmp /= out_sh[2];
                    const size_t o1 = tmp % out_sh[1]; tmp /= out_sh[1];
                    const size_t o0 = tmp;
                    size_t ic[4];
                    ic[perm[0]] = o0; ic[perm[1]] = o1; ic[perm[2]] = o2; ic[perm[3]] = o3;
                    const size_t in_f = ic[0] * in_s0 + ic[1] * in_s1 + ic[2] * in_s2 + ic[3];
                    if (out_dram) out_bf16[out_f] = in_dram ? in_bf16[in_f] : at_bh_pack_bf16(in_f32[in_f]);
                    else out_f32[out_f] = in_dram ? at_bf16_to_f32(in_bf16[in_f]) : in_f32[in_f];
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_BMM) {
                const uint32_t m_tot = lyr.m_logical;
                const bool row_batched = (lyr.batch_views > 1u);
                const uint32_t bv = row_batched ? lyr.batch_views : 1u;
                const uint32_t m_per_v = (row_batched && bv > 0u) ? (m_tot / bv) : m_tot;
                const uint32_t ha = row_batched ? 1u : (lyr.num_q_heads ? lyr.num_q_heads : 1u);
                const uint32_t hb = row_batched ? 1u : (lyr.num_kv_heads ? lyr.num_kv_heads : ha);
                const uint32_t kh = lyr.head_dim;
                const uint32_t nh = lyr.n_logical / ha;
                const bool tb = (lyr.bmm_transpose_b != 0u);
                const uint32_t b_rows_per_v = row_batched ? (tb ? nh : kh) : 0u;
                const bool has_scale = (lyr.attn_scale != 0.0f && lyr.attn_scale != 1.0f);
                const bool a_dram = (lyr.in_in_dram != 0u);
                const bool b_dram = (lyr.src1_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *a16 = a_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *a32 = (!a_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *b16 = b_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *b32 = (!b_dram) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_tot) * lyr.n_logical) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const size_t b_row_elems = tb ? size_t(hb * kh) : size_t(hb * nh);
#pragma omp parallel for schedule(static) if (m_tot * ha >= 8u)
                for (uint32_t task = 0u; task < m_tot * ha; ++task) {
                    const uint32_t r = task / ha;
                    const uint32_t h = task - r * ha;
                    const uint32_t bh = (h * hb) / ha;
                    const uint32_t b_row_base = (row_batched && m_per_v > 0u) ? ((r / m_per_v) * b_rows_per_v) : 0u;
                    const size_t a_off = size_t(r) * (ha * kh) + h * kh;
                    const size_t o_off = size_t(r) * lyr.n_logical + h * nh;
                    if (tb) {
                        for (uint32_t n = 0u; n < nh; ++n) {
                            const size_t b_off = size_t(b_row_base + n) * b_row_elems + bh * kh;
                            float dot = 0.0f;
                            for (uint32_t k = 0u; k < kh; ++k) {
                                const float va = a_dram ? at_bf16_to_f32(a16[a_off + k]) : a32[a_off + k];
                                const float vb = b_dram ? at_bf16_to_f32(b16[b_off + k]) : b32[b_off + k];
                                dot = q4_fma(va, vb, dot);
                            }
                            if (has_scale) dot = q4_mul(dot, lyr.attn_scale);
                            if (out_dram) out_bf16[o_off + n] = at_bh_pack_bf16(dot);
                            else out_f32[o_off + n] = dot;
                        }
                    } else {
                        std::vector<float> acc(nh, 0.0f);
                        for (uint32_t k = 0u; k < kh; ++k) {
                            const float va = a_dram ? at_bf16_to_f32(a16[a_off + k]) : a32[a_off + k];
                            const size_t b_off = size_t(b_row_base + k) * b_row_elems + bh * nh;
                            for (uint32_t n = 0u; n < nh; ++n) {
                                const float vb = b_dram ? at_bf16_to_f32(b16[b_off + n]) : b32[b_off + n];
                                acc[n] = q4_fma(va, vb, acc[n]);
                            }
                        }
                        for (uint32_t n = 0u; n < nh; ++n) {
                            float v = has_scale ? q4_mul(acc[n], lyr.attn_scale) : acc[n];
                            if (out_dram) out_bf16[o_off + n] = at_bh_pack_bf16(v);
                            else out_f32[o_off + n] = v;
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_GATHER) {
                const uint32_t m_rows = lyr.m_logical;
                const uint32_t c_dim = lyr.n_logical;
                const uint32_t vocab = lyr.im2col_h_in ? lyr.im2col_h_in : lyr.k_logical;
                const uint32_t idx_mode = lyr.gated_mode;
                const bool out_dram = (lyr.out_in_dram != 0u);
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_rows) * c_dim) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                if (idx_mode == 2u) {
                    const uint32_t src_dim = lyr.im2col_h_in ? lyr.im2col_h_in : 1u;
                    const uint32_t dst_dim = lyr.im2col_h_out ? lyr.im2col_h_out : 1u;
                    const uint32_t outer = lyr.batch_views ? lyr.batch_views : 1u;
                    const uint32_t inner = lyr.im2col_c_in ? lyr.im2col_c_in : 1u;
                    const bool last_axis = (inner == 1u) && (m_rows == outer) && (c_dim == dst_dim);
                    const uint32_t sub_rows = (!last_axis && c_dim > 0u && inner >= c_dim) ? (inner / c_dim) : 1u;
                    const int32_t *cidx = (lyr.aux_in_dram != 0u)
                                              ? reinterpret_cast<const int32_t *>(dram_aux_store.at(lyr.aux_dram_base).data())
                                              : reinterpret_cast<const int32_t *>(l1.data() + lyr.aux_l1_addr);
                    const bool tbl_dram = (lyr.in_in_dram != 0u);
                    const uint16_t *tbl16 = tbl_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                    const float *tbl32 = (!tbl_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (m_rows >= 16u)
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const size_t d_off = size_t(r) * c_dim;
                        if (last_axis) {
                            const size_t s_row = size_t(r) * src_dim;
                            for (uint32_t d = 0u; d < dst_dim; ++d) {
                                int32_t idx = cidx[d];
                                if (idx < 0) idx = 0;
                                if (uint32_t(idx) >= src_dim) idx = int32_t(src_dim - 1u);
                                if (out_dram) out_bf16[d_off + d] = tbl16 ? tbl16[s_row + idx] : at_bh_pack_bf16(tbl32[s_row + idx]);
                                else out_f32[d_off + d] = tbl16 ? at_bf16_to_f32(tbl16[s_row + idx]) : tbl32[s_row + idx];
                            }
                        } else {
                            const uint32_t sr = (sub_rows > 1u) ? (r % sub_rows) : 0u;
                            const uint32_t tmp = (sub_rows > 1u) ? (r / sub_rows) : r;
                            const uint32_t o = tmp / dst_dim;
                            const uint32_t d = tmp - o * dst_dim;
                            int32_t idx = cidx[d];
                            if (idx < 0) idx = 0;
                            if (uint32_t(idx) >= src_dim) idx = int32_t(src_dim - 1u);
                            const size_t s_off = size_t((o * src_dim + uint32_t(idx)) * sub_rows + sr) * c_dim;
                            for (uint32_t i = 0u; i < c_dim; ++i) {
                                if (out_dram) out_bf16[d_off + i] = tbl16 ? tbl16[s_off + i] : at_bh_pack_bf16(tbl32[s_off + i]);
                                else out_f32[d_off + i] = tbl16 ? at_bf16_to_f32(tbl16[s_off + i]) : tbl32[s_off + i];
                            }
                        }
                    }
                } else {
                    const bool tbl_in_aux_dram = (lyr.aux_in_dram != 0u);
                    const bool tbl_in_aux_l1 = (!tbl_in_aux_dram) && (lyr.aux_l1_addr != 0u);
                    const bool tbl_from_aux = tbl_in_aux_dram || tbl_in_aux_l1;
                    const bool tbl_in_dram = (!tbl_from_aux) && (lyr.in_in_dram != 0u);
                    const bool idx_in_dram = tbl_from_aux ? (lyr.in_in_dram != 0u) : (lyr.src1_in_dram != 0u);
                    const bool aux_tbl_bf16 = tbl_in_aux_dram && (lyr.aux_dram_bytes == vocab * c_dim * 2u);
                    const uint16_t *idx16 = idx_in_dram ? dram_act_store.at(tbl_from_aux ? lyr.in_dram_base : lyr.src1_dram_base).data() : nullptr;
                    const uint32_t *idx32 = (!idx_in_dram) ? reinterpret_cast<const uint32_t *>(l1.data() + (tbl_from_aux ? lyr.input_l1_addr : lyr.src1_l1_addr)) : nullptr;
                    const uint16_t *tbl16 = tbl_in_aux_dram
                                                ? (aux_tbl_bf16 ? reinterpret_cast<const uint16_t *>(dram_aux_store.at(lyr.aux_dram_base).data()) : nullptr)
                                                : (tbl_in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr);
                    const float *tbl32 = tbl_in_aux_dram
                                             ? ((!aux_tbl_bf16) ? reinterpret_cast<const float *>(dram_aux_store.at(lyr.aux_dram_base).data()) : nullptr)
                                             : (tbl_in_aux_l1 ? l1_f32(lyr.aux_l1_addr)
                                                              : ((!tbl_in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr));
#pragma omp parallel for schedule(static) if (m_rows >= 16u)
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        int32_t idx = 0;
                        if (idx_in_dram) {
                            const uint16_t raw = idx16[r];
                            idx = (idx_mode == 1u) ? int32_t(raw) : at_f32_floor_to_i32(at_bf16_to_f32(raw));
                        } else {
                            const uint32_t raw = idx32[r];
                            idx = (idx_mode == 1u) ? int32_t(raw) : at_f32_floor_to_i32(q4_float(raw));
                        }
                        if (idx < 0) idx = 0;
                        if (vocab > 0u && uint32_t(idx) >= vocab) idx = int32_t(vocab - 1u);
                        const size_t s_off = size_t(idx) * c_dim;
                        const size_t d_off = size_t(r) * c_dim;
                        for (uint32_t i = 0u; i < c_dim; ++i) {
                            if (out_dram) out_bf16[d_off + i] = tbl16 ? tbl16[s_off + i] : at_bh_pack_bf16(tbl32[s_off + i]);
                            else out_f32[d_off + i] = tbl16 ? at_bf16_to_f32(tbl16[s_off + i]) : tbl32[s_off + i];
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_CONV2D_STREAM) {
                const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
                const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out, c_out = lyr.n_logical;
                const uint32_t kh = lyr.im2col_kh, kw = lyr.im2col_kw;
                const uint32_t sh = lyr.im2col_sh, sw = lyr.im2col_sw;
                const uint32_t ph = lyr.im2col_ph, pw = lyr.im2col_pw;
                const uint32_t dh = lyr.im2col_dh ? lyr.im2col_dh : 1u;
                const uint32_t dw = lyr.im2col_dw ? lyr.im2col_dw : 1u;
                const uint32_t kt = lyr.k_padded / 16u;
                const uint32_t n_strips = lyr.n_padded / 16u;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const bool res_dram = (lyr.res_in_dram != 0u);
                const bool hw_sfpu_act = (lyr.bias_l1_addr == 0u) && (lyr.post_res_act == 0u) && (lyr.activation != AT_ACT_NONE);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *res_bf16 = res_dram ? dram_act_store.at(lyr.res_dram_base).data() : nullptr;
                const float *res_f32 = (!res_dram && lyr.residual_l1_addr != 0u) ? l1_f32(lyr.residual_l1_addr) : nullptr;
                std::vector<const uint8_t *> strip_ptrs(n_strips, nullptr);
                for (const auto &sh_b : lw.shards) {
                    if (sh_b.strip_count == 0u) continue;
                    for (uint32_t s = 0u; s < sh_b.strip_count; ++s) {
                        const uint32_t g_s = sh_b.strip_start + s;
                        if (g_s < n_strips && strip_ptrs[g_s] == nullptr) {
                            strip_ptrs[g_s] = sh_b.bytes.data() + size_t(s) * lyr.strip_bytes;
                        }
                    }
                }
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_out) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (h_out >= 2u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    std::vector<uint16_t> x_row(size_t(w_out) * lyr.k_padded, 0u);
                    for (uint32_t kr = 0u; kr < kh; ++kr) {
                        const int32_t hi = int32_t(ho * sh + kr * dh) - int32_t(ph);
                        if (hi < 0 || hi >= int32_t(h_in)) continue;
                        for (uint32_t kc = 0u; kc < kw; ++kc) {
                            const uint32_t k_tap = (kr * kw + kc) * c_in;
                            for (uint32_t wo = 0u; wo < w_out; ++wo) {
                                const int32_t wi = int32_t(wo * sw + kc * dw) - int32_t(pw);
                                if (wi < 0 || wi >= int32_t(w_in)) continue;
                                uint16_t *dst = x_row.data() + size_t(wo) * lyr.k_padded + k_tap;
                                const size_t src_off = (size_t(hi) * w_in + size_t(wi)) * c_in;
                                if (in_dram) {
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dst[ci] = in_bf16[src_off + ci];
                                } else {
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) dst[ci] = at_pack_bf16(in_f32[src_off + ci]);
                                }
                            }
                        }
                    }
                    if (lyr.bias_in_k != 0u) {
                        for (uint32_t wo = 0u; wo < w_out; ++wo) {
                            x_row[size_t(wo) * lyr.k_padded + lyr.k_logical] = 0x3F80u;
                        }
                    }
                    uint32_t a_face[16][16];
                    uint32_t b_row[16];
                    std::vector<uint32_t> dst_row(size_t(w_out) * 16u, 0u);
                    for (uint32_t g_s = 0u; g_s < n_strips; ++g_s) {
                        std::fill(dst_row.begin(), dst_row.end(), 0u);
                        for (uint32_t k = 0u; k < kt; ++k) {
                            unpack_strip_face_srca(strip_ptrs[g_s], kt, k, lyr.weight_format, a_face);
                            for (uint32_t wo = 0u; wo < w_out; ++wo) {
                                const uint16_t *xr = x_row.data() + size_t(wo) * lyr.k_padded + size_t(k) * 16u;
                                for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[i]) << 3;
                                for (uint32_t ph_i = 0u; ph_i < lyr.fidelity; ++ph_i) {
                                    tt_mvmul_row_phase(a_face, b_row, ph_i, &dst_row[size_t(wo) * 16u]);
                                }
                            }
                        }
                        for (uint32_t wo = 0u; wo < w_out; ++wo) {
                            const size_t pix_base = (size_t(ho) * w_out + wo) * c_out;
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                const uint32_t c_idx = g_s * 16u + i;
                                if (c_idx >= c_out) continue;
                                float v = q4_float(dst_row[size_t(wo) * 16u + i]);
                                if (hw_sfpu_act) {
                                    if (lyr.activation == AT_ACT_GELU) v = at_sfpu_gelu_tanh_host_exact(v);
                                    else if (lyr.activation == AT_ACT_SILU) v = at_sfpu_silu_host_exact(v);
                                    else if (lyr.activation == AT_ACT_RELU) v = at_sfpu_relu_host_exact(v);
                                    else if (lyr.activation >= AT_ACT_CUSTOM_UNARY_BASE) v = at_sfpu_custom_host_unary(lyr.activation, v);
                                    if (res_dram) v = q4_add(v, at_bf16_to_f32(res_bf16[pix_base + c_idx]));
                                    else if (res_f32) v = q4_add(v, res_f32[pix_base + c_idx]);
                                } else if (lyr.post_res_act != 0u) {
                                    if (!lw.bias.empty()) v = q4_add(v, lw.bias[c_idx]);
                                    if (res_dram) v = q4_add(v, at_bf16_to_f32(res_bf16[pix_base + c_idx]));
                                    else if (res_f32) v = q4_add(v, res_f32[pix_base + c_idx]);
                                    v = at_apply_activation(v, lyr.activation);
                                } else {
                                    if (!lw.bias.empty()) v = q4_add(v, lw.bias[c_idx]);
                                    v = at_apply_activation(v, lyr.activation);
                                    if (res_dram) v = q4_add(v, at_bf16_to_f32(res_bf16[pix_base + c_idx]));
                                    else if (res_f32) v = q4_add(v, res_f32[pix_base + c_idx]);
                                }
                                if (out_dram) out_bf16[pix_base + c_idx] = at_bh_pack_bf16(v);
                                else out_f32[pix_base + c_idx] = v;
                            }
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_FOCUS_S2D) {
                const uint32_t w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
                const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out, c_out = 4u * c_in;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_out) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    for (uint32_t wo = 0u; wo < w_out; ++wo) {
                        const size_t q_src[4] = {
                            (size_t(2u * ho) * w_in + (2u * wo)) * c_in,
                            (size_t(2u * ho + 1u) * w_in + (2u * wo)) * c_in,
                            (size_t(2u * ho) * w_in + (2u * wo + 1u)) * c_in,
                            (size_t(2u * ho + 1u) * w_in + (2u * wo + 1u)) * c_in,
                        };
                        const size_t dst_base = (size_t(ho) * w_out + wo) * c_out;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                if (out_dram) {
                                    out_bf16[dst_base + q * c_in + ci] =
                                        in_dram ? in_bf16[q_src[q] + ci] : at_bh_pack_bf16(in_f32[q_src[q] + ci]);
                                } else {
                                    out_f32[dst_base + q * c_in + ci] =
                                        in_dram ? at_bf16_to_f32(in_bf16[q_src[q] + ci]) : in_f32[q_src[q] + ci];
                                }
                            }
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_POOL2D) {
                const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
                const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out;
                const uint32_t kh = lyr.im2col_kh, kw = lyr.im2col_kw;
                const uint32_t sh = lyr.im2col_sh, sw = lyr.im2col_sw;
                const uint32_t ph = lyr.im2col_ph, pw = lyr.im2col_pw;
                const uint32_t mode = lyr.gated_mode;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_in) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const float init_val = (mode == 0u) ? -3.40282347e+38f : 0.0f;
                const float inv_area_fixed = (lyr.attn_scale > 0.0f) ? lyr.attn_scale : q4_recip(float(kh * kw));
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    std::vector<float> acc(c_in, 0.0f);
                    for (uint32_t wo = 0u; wo < w_out; ++wo) {
                        std::fill(acc.begin(), acc.end(), init_val);
                        uint32_t valid_cnt = 0u;
                        for (uint32_t ky = 0u; ky < kh; ++ky) {
                            const int32_t hi = int32_t(ho * sh + ky) - int32_t(ph);
                            if (hi < 0 || hi >= int32_t(h_in)) continue;
                            for (uint32_t kx = 0u; kx < kw; ++kx) {
                                const int32_t wi = int32_t(wo * sw + kx) - int32_t(pw);
                                if (wi < 0 || wi >= int32_t(w_in)) continue;
                                ++valid_cnt;
                                const size_t src_off = (size_t(hi) * w_in + size_t(wi)) * c_in;
                                if (mode == 0u) {
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        const float v = in_dram ? at_bf16_to_f32(in_bf16[src_off + ci]) : in_f32[src_off + ci];
                                        if (v > acc[ci]) acc[ci] = v;
                                    }
                                } else {
                                    for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                        const float v = in_dram ? at_bf16_to_f32(in_bf16[src_off + ci]) : in_f32[src_off + ci];
                                        acc[ci] = q4_add(acc[ci], v);
                                    }
                                }
                            }
                        }
                        const size_t dst_off = (size_t(ho) * w_out + wo) * c_in;
                        if (mode == 0u) {
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                const float v = (valid_cnt == 0u) ? 0.0f : acc[ci];
                                if (out_dram) out_bf16[dst_off + ci] = at_bh_pack_bf16(v);
                                else out_f32[dst_off + ci] = v;
                            }
                        } else {
                            const float inv = (mode == 2u)
                                                  ? ((valid_cnt > 0u) ? q4_recip(float(valid_cnt)) : 0.0f)
                                                  : inv_area_fixed;
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                const float v = q4_mul(acc[ci], inv);
                                if (out_dram) out_bf16[dst_off + ci] = at_bh_pack_bf16(v);
                                else out_f32[dst_off + ci] = v;
                            }
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_RESIZE) {
                const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
                const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out;
                const uint32_t mode = lyr.gated_mode;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_in) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const float sy = (mode == 2u)
                                     ? ((lyr.attn_scale > 0.0f) ? lyr.attn_scale : ((h_out > 1u) ? q4_mul(float(h_in - 1u), q4_recip(float(h_out - 1u))) : 0.0f))
                                     : ((lyr.attn_scale > 0.0f) ? lyr.attn_scale : q4_mul(float(h_in), q4_recip(float(h_out))));
                const float sx = (mode == 2u)
                                     ? ((lyr.norm_eps > 0.0f) ? lyr.norm_eps : ((w_out > 1u) ? q4_mul(float(w_in - 1u), q4_recip(float(w_out - 1u))) : 0.0f))
                                     : ((lyr.norm_eps > 0.0f) ? lyr.norm_eps : q4_mul(float(w_in), q4_recip(float(w_out))));
                const float max_y = float(h_in - 1u), max_x = float(w_in - 1u);
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    if (mode == 0u) {
                        uint32_t iy = (ho * h_in) / h_out;
                        if (iy >= h_in) iy = h_in - 1u;
                        for (uint32_t wo = 0u; wo < w_out; ++wo) {
                            uint32_t ix = (wo * w_in) / w_out;
                            if (ix >= w_in) ix = w_in - 1u;
                            const size_t s_off = (size_t(iy) * w_in + ix) * c_in;
                            const size_t d_off = (size_t(ho) * w_out + wo) * c_in;
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                if (out_dram) out_bf16[d_off + ci] = in_dram ? in_bf16[s_off + ci] : at_bh_pack_bf16(in_f32[s_off + ci]);
                                else out_f32[d_off + ci] = in_dram ? at_bf16_to_f32(in_bf16[s_off + ci]) : in_f32[s_off + ci];
                            }
                        }
                    } else {
                        float fy = (mode == 2u) ? q4_mul(float(ho), sy) : q4_sub(q4_mul(q4_add(float(ho), 0.5f), sy), 0.5f);
                        if (fy < 0.0f) fy = 0.0f;
                        if (fy > max_y) fy = max_y;
                        const int32_t y0 = at_f32_floor_to_i32(fy);
                        const int32_t y1 = (y0 + 1 < int32_t(h_in)) ? (y0 + 1) : (int32_t(h_in) - 1);
                        const float wy = q4_sub(fy, float(y0));
                        const float oy_w = q4_sub(1.0f, wy);
                        for (uint32_t wo = 0u; wo < w_out; ++wo) {
                            float fx = (mode == 2u) ? q4_mul(float(wo), sx) : q4_sub(q4_mul(q4_add(float(wo), 0.5f), sx), 0.5f);
                            if (fx < 0.0f) fx = 0.0f;
                            if (fx > max_x) fx = max_x;
                            const int32_t x0 = at_f32_floor_to_i32(fx);
                            const int32_t x1 = (x0 + 1 < int32_t(w_in)) ? (x0 + 1) : (int32_t(w_in) - 1);
                            const float wx = q4_sub(fx, float(x0));
                            const float ox_w = q4_sub(1.0f, wx);
                            const float w00 = q4_mul(oy_w, ox_w), w01 = q4_mul(oy_w, wx);
                            const float w10 = q4_mul(wy, ox_w), w11 = q4_mul(wy, wx);
                            const size_t o00 = (size_t(y0) * w_in + size_t(x0)) * c_in;
                            const size_t o01 = (size_t(y0) * w_in + size_t(x1)) * c_in;
                            const size_t o10 = (size_t(y1) * w_in + size_t(x0)) * c_in;
                            const size_t o11 = (size_t(y1) * w_in + size_t(x1)) * c_in;
                            const size_t d_off = (size_t(ho) * w_out + wo) * c_in;
                            for (uint32_t ci = 0u; ci < c_in; ++ci) {
                                const float p00 = in_dram ? at_bf16_to_f32(in_bf16[o00 + ci]) : in_f32[o00 + ci];
                                const float p01 = in_dram ? at_bf16_to_f32(in_bf16[o01 + ci]) : in_f32[o01 + ci];
                                const float p10 = in_dram ? at_bf16_to_f32(in_bf16[o10 + ci]) : in_f32[o10 + ci];
                                const float p11 = in_dram ? at_bf16_to_f32(in_bf16[o11 + ci]) : in_f32[o11 + ci];
                                const float v = q4_add(q4_fma(w00, p00, q4_mul(w01, p01)), q4_fma(w10, p10, q4_mul(w11, p11)));
                                if (out_dram) out_bf16[d_off + ci] = at_bh_pack_bf16(v);
                                else out_f32[d_off + ci] = v;
                            }
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_CONCAT_C) {
                const uint32_t c0 = lyr.concat_c0, c1 = lyr.concat_c1, c_out = c0 + c1;
                const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : (lyr.im2col_w_in ? lyr.im2col_w_in : 1u);
                const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);
                const bool a_dram = (lyr.in_in_dram != 0u), b_dram = (lyr.src1_in_dram != 0u), out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *a16 = a_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *a32 = (!a_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *b16 = b_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *b32 = (!b_dram) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_out) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    for (uint32_t wo = 0u; wo < w_out; ++wo) {
                        const size_t pix = size_t(ho) * w_out + wo;
                        for (uint32_t i = 0u; i < c0; ++i) {
                            if (out_dram) out_bf16[pix * c_out + i] = a_dram ? a16[pix * c0 + i] : at_bh_pack_bf16(a32[pix * c0 + i]);
                            else out_f32[pix * c_out + i] = a_dram ? at_bf16_to_f32(a16[pix * c0 + i]) : a32[pix * c0 + i];
                        }
                        for (uint32_t i = 0u; i < c1; ++i) {
                            if (out_dram) out_bf16[pix * c_out + c0 + i] = b_dram ? b16[pix * c1 + i] : at_bh_pack_bf16(b32[pix * c1 + i]);
                            else out_f32[pix * c_out + c0 + i] = b_dram ? at_bf16_to_f32(b16[pix * c1 + i]) : b32[pix * c1 + i];
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_GATED_ACT) {
                const uint32_t c_out = lyr.n_logical;
                const uint32_t w_out = lyr.im2col_w_out ? lyr.im2col_w_out : (lyr.im2col_w_in ? lyr.im2col_w_in : 1u);
                const uint32_t h_out = lyr.im2col_h_out ? lyr.im2col_h_out : (lyr.m_logical / w_out);
                const size_t row_elems = size_t(w_out) * c_out;
                const uint32_t mode = lyr.gated_mode;
                const bool is_concat_m = (mode == AT_GATED_CONCAT_M);
                const bool is_binary =
                    (mode >= 1u && mode <= 4u) || is_concat_m || (mode == AT_GATED_DIV) || (mode == AT_GATED_SUB);
                const bool a_dram = (lyr.in_in_dram != 0u);
                const bool b_dram = is_binary && (lyr.src1_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *a16 = a_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *a32 = (!a_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *b16 = b_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *b32 = (is_binary && !b_dram) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * row_elems) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                if (is_concat_m) {
                    const size_t w_a = size_t(lyr.im2col_w_in ? lyr.im2col_w_in : 1u);
                    const size_t m_a = (lyr.im2col_h_in > 0u)
                                           ? (size_t(lyr.im2col_h_in) * w_a)
                                           : ((lyr.src1_rows > 0u && lyr.m_logical >= lyr.src1_rows)
                                                  ? size_t(lyr.m_logical - lyr.src1_rows)
                                                  : 0u);
                    const size_t m_tot = size_t(h_out) * w_out;
#pragma omp parallel for schedule(static) if (m_tot >= 16u)
                    for (size_t idx = 0; idx < m_tot; ++idx) {
                        const bool from_a = (idx < m_a);
                        const bool src_dram = from_a ? a_dram : b_dram;
                        const size_t s_off = (from_a ? idx : (idx - m_a)) * c_out;
                        const size_t d_off = idx * c_out;
                        for (uint32_t ci = 0u; ci < c_out; ++ci) {
                            if (out_dram) {
                                out_bf16[d_off + ci] = src_dram
                                    ? (from_a ? a16[s_off + ci] : b16[s_off + ci])
                                    : at_bh_pack_bf16(from_a ? a32[s_off + ci] : b32[s_off + ci]);
                            } else {
                                out_f32[d_off + ci] = src_dram
                                    ? at_bf16_to_f32(from_a ? a16[s_off + ci] : b16[s_off + ci])
                                    : (from_a ? a32[s_off + ci] : b32[s_off + ci]);
                            }
                        }
                    }
                } else if (mode == AT_GATED_SOFTMAX) {
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                    for (uint32_t ho = 0u; ho < h_out; ++ho) {
                        for (uint32_t wo = 0u; wo < w_out; ++wo) {
                            const size_t base = (size_t(ho) * w_out + wo) * c_out;
                            float mx = -3.40282347e+38f;
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                if (v > mx) mx = v;
                            }
                            float sum = 0.0f;
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                sum = q4_add(sum, q4_exp(q4_sub(v, mx)));
                            }
                            const float inv_s = q4_recip(sum);
                            for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                const float v = a_dram ? at_bf16_to_f32(a16[base + ci]) : a32[base + ci];
                                const float y = q4_mul(q4_exp(q4_sub(v, mx)), inv_s);
                                if (out_dram) out_bf16[base + ci] = at_bh_pack_bf16(y);
                                else out_f32[base + ci] = y;
                            }
                        }
                    }
                } else {
                    const bool has_nd_bcast = is_binary && (lyr.slice_start == 1u);
                    const bool has_bcast = is_binary && (lyr.src1_rows > 0u) && (lyr.src1_cols > 0u) &&
                                           (has_nd_bcast || (lyr.src1_rows != lyr.m_logical) || (lyr.src1_cols != c_out));
                    const uint32_t b_rps_p = (b_dram && lyr.src1_rows_per_stripe > 0u) ? lyr.src1_rows_per_stripe : 1u;
                    const uint32_t b_stride_p = b_dram ? lyr.src1_row_stride() : 0u;
                    const uint32_t b_w = (has_bcast && !has_nd_bcast && h_out > 1u && w_out > 1u && lyr.src1_rows == lyr.m_logical &&
                                          (!b_dram || b_rps_p * w_out * lyr.src1_cols * 2u <= b_stride_p))
                                             ? w_out
                                             : 1u;
                    const size_t b_row_elems_bc = size_t(b_w) * lyr.src1_cols;
                    const bool bcast_2d_h = (!has_nd_bcast) && (b_w == 1u) && (h_out > 1u) && (w_out > 1u) &&
                                            (lyr.src1_rows == h_out) && (lyr.src1_rows != w_out) &&
                                            (lyr.src1_cols <= c_out);
                    const bool bcast_2d_wflat = (!has_nd_bcast) && (b_w == 1u) && (h_out > 1u) && (w_out > 1u) &&
                                                (lyr.src1_rows == 1u) && (lyr.src1_cols == w_out * c_out);
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                    for (uint32_t ho = 0u; ho < h_out; ++ho) {
                        const size_t base = size_t(ho) * row_elems;
                        if (has_bcast) {
                            for (uint32_t wo = 0u; wo < w_out; ++wo) {
                                const uint32_t r_out = ho * w_out + wo;
                                uint32_t r_b = 0u;
                                if (has_nd_bcast) {
                                    uint32_t tmp = r_out, rb = 0u, bmul = 1u;
                                    for (int k = 3; k >= 0; --k) {
                                        const uint32_t dk = lyr.transpose_in_shape[k];
                                        const uint32_t coord = (dk > 1u) ? (tmp % dk) : 0u;
                                        if (dk > 1u) tmp /= dk;
                                        if (lyr.transpose_perm[k] == 0u) {
                                            rb += coord * bmul;
                                            bmul *= dk;
                                        }
                                    }
                                    r_b = rb;
                                } else if (b_w > 1u || bcast_2d_h) r_b = ho;
                                else if (bcast_2d_wflat) r_b = 0u;
                                else r_b = r_out % lyr.src1_rows;
                                const size_t b_row_base = size_t(r_b) * b_row_elems_bc;
                                for (uint32_t ci = 0u; ci < c_out; ++ci) {
                                    uint32_t c_b = 0u;
                                    if (b_w > 1u) c_b = wo * lyr.src1_cols + (ci % lyr.src1_cols);
                                    else if (bcast_2d_wflat) c_b = wo * c_out + ci;
                                    else c_b = ci % lyr.src1_cols;
                                    const size_t idx = base + size_t(wo) * c_out + ci;
                                    const float va = a_dram ? at_bf16_to_f32(a16[idx]) : a32[idx];
                                    const float vb = b_dram ? at_bf16_to_f32(b16[b_row_base + c_b]) : b32[b_row_base + c_b];
                                    const float y = at_gated_eval_ext_f32(va, vb, mode, lyr.scalar_const, lyr.scalar_const2);
                                    if (out_dram) out_bf16[idx] = at_bh_pack_bf16(y);
                                    else out_f32[idx] = y;
                                }
                            }
                        } else {
                            for (size_t i = 0; i < row_elems; ++i) {
                                const float va = a_dram ? at_bf16_to_f32(a16[base + i]) : a32[base + i];
                                const float vb = is_binary ? (b_dram ? at_bf16_to_f32(b16[base + i]) : b32[base + i]) : 0.0f;
                                const float y = at_gated_eval_ext_f32(va, vb, mode, lyr.scalar_const, lyr.scalar_const2);
                                if (out_dram) out_bf16[base + i] = at_bh_pack_bf16(y);
                                else out_f32[base + i] = y;
                            }
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
            } else if (lyr.op_kind == AT_KOP_GRID_SAMPLE) {
                const uint32_t h_in = lyr.im2col_h_in, w_in = lyr.im2col_w_in, c_in = lyr.im2col_c_in;
                const uint32_t h_out = lyr.im2col_h_out, w_out = lyr.im2col_w_out;
                const uint32_t bviews = (lyr.batch_views > 1u) ? lyr.batch_views : 1u;
                const uint32_t mode = lyr.gated_mode;
                const bool border_pad = (mode & 1u) != 0u;
                const bool align_corners = (mode & 2u) != 0u;
                const bool nchw_layout = (mode & 4u) != 0u;
                const bool in_dram = (lyr.in_in_dram != 0u);
                const bool grid_dram = (lyr.src1_in_dram != 0u);
                const bool out_dram = (lyr.out_in_dram != 0u);
                const uint16_t *in_bf16 = in_dram ? dram_act_store.at(lyr.in_dram_base).data() : nullptr;
                const float *in_f32 = (!in_dram) ? l1_f32(lyr.input_l1_addr) : nullptr;
                const uint16_t *g_bf16 = grid_dram ? dram_act_store.at(lyr.src1_dram_base).data() : nullptr;
                const float *g_f32 = (!grid_dram) ? l1_f32(lyr.src1_l1_addr) : nullptr;
                if (nchw_layout) {
                    const uint32_t c_ch = c_in;
                    const uint32_t h_out_n = w_out;
                    const uint32_t w_out_n = lyr.n_logical;
                    const uint32_t m_rows = lyr.m_logical;
                    std::vector<uint16_t> out_bf16(out_dram ? (size_t(m_rows) * w_out_n) : 0u, 0u);
                    float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                    const float max_x = float(w_in - 1u), max_y = float(h_in - 1u);
#pragma omp parallel for schedule(static) if (m_rows >= 16u)
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t ho = r % h_out_n;
                        const uint32_t nc = r / h_out_n;
                        const uint32_t ni = nc / c_ch;
                        const size_t in_plane_row0 = size_t(nc) * h_in;
                        const size_t g_base_row = (size_t(ni) * h_out_n + ho) * w_out_n;
                        const size_t out_base = size_t(r) * w_out_n;
                        for (uint32_t wo = 0u; wo < w_out_n; ++wo) {
                            const size_t gp = (g_base_row + wo) * 2u;
                            const float gx = grid_dram ? at_bf16_to_f32(g_bf16[gp + 0u]) : g_f32[gp + 0u];
                            const float gy = grid_dram ? at_bf16_to_f32(g_bf16[gp + 1u]) : g_f32[gp + 1u];
                            float ix = align_corners ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), max_x)
                                                     : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), float(w_in)), 0.5f), 0.5f);
                            float iy = align_corners ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), max_y)
                                                     : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), float(h_in)), 0.5f), 0.5f);
                            if (border_pad) {
                                if (ix < 0.0f) ix = 0.0f;
                                if (ix > max_x) ix = max_x;
                                if (iy < 0.0f) iy = 0.0f;
                                if (iy > max_y) iy = max_y;
                            }
                            int32_t x0 = at_f32_floor_to_i32(ix), y0 = at_f32_floor_to_i32(iy);
                            int32_t x1 = x0 + 1, y1 = y0 + 1;
                            const float wx = q4_sub(ix, float(x0)), wy = q4_sub(iy, float(y0));
                            const float ox_w = q4_sub(1.0f, wx), oy_w = q4_sub(1.0f, wy);
                            const float w00 = q4_mul(oy_w, ox_w), w01 = q4_mul(oy_w, wx);
                            const float w10 = q4_mul(wy, ox_w), w11 = q4_mul(wy, wx);
                            if (border_pad) {
                                if (x0 < 0) x0 = 0;
                                if (x0 >= int32_t(w_in)) x0 = int32_t(w_in) - 1;
                                if (x1 < 0) x1 = 0;
                                if (x1 >= int32_t(w_in)) x1 = int32_t(w_in) - 1;
                                if (y0 < 0) y0 = 0;
                                if (y0 >= int32_t(h_in)) y0 = int32_t(h_in) - 1;
                                if (y1 < 0) y1 = 0;
                                if (y1 >= int32_t(h_in)) y1 = int32_t(h_in) - 1;
                            }
                            const bool y0_ok = (y0 >= 0 && y0 < int32_t(h_in));
                            const bool y1_ok = (y1 >= 0 && y1 < int32_t(h_in));
                            const bool x0_ok = (x0 >= 0 && x0 < int32_t(w_in));
                            const bool x1_ok = (x1 >= 0 && x1 < int32_t(w_in));
                            auto rd_in = [&](int32_t yy, int32_t xx, bool ok) -> float {
                                if (!ok) return 0.0f;
                                const size_t idx = (in_plane_row0 + size_t(yy)) * w_in + size_t(xx);
                                return in_dram ? at_bf16_to_f32(in_bf16[idx]) : in_f32[idx];
                            };
                            float acc = 0.0f;
                            if (y0_ok && x0_ok) acc = q4_fma(w00, rd_in(y0, x0, true), acc);
                            if (y0_ok && x1_ok) acc = q4_fma(w01, rd_in(y0, x1, true), acc);
                            if (y1_ok && x0_ok) acc = q4_fma(w10, rd_in(y1, x0, true), acc);
                            if (y1_ok && x1_ok) acc = q4_fma(w11, rd_in(y1, x1, true), acc);
                            if (out_dram) out_bf16[out_base + wo] = at_bh_pack_bf16(acc);
                            else out_f32[out_base + wo] = acc;
                        }
                    }
                    if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
                } else {
                const uint32_t h_in_view = (bviews > 1u) ? (h_in / bviews) : h_in;
                const uint32_t h_out_view = (bviews > 1u) ? (h_out / bviews) : h_out;
                std::vector<uint16_t> out_bf16(out_dram ? (size_t(h_out) * w_out * c_in) : 0u, 0u);
                float *out_f32 = (!out_dram) ? l1_f32(lyr.output_l1_addr) : nullptr;
                const float max_x = float(w_in - 1u), max_y = float(h_in_view - 1u);
#pragma omp parallel for schedule(static) if (h_out >= 4u)
                for (uint32_t ho = 0u; ho < h_out; ++ho) {
                    const uint32_t v_idx = (bviews > 1u) ? (ho / h_out_view) : 0u;
                    const uint32_t v_in_base = v_idx * h_in_view;
                    for (uint32_t wo = 0u; wo < w_out; ++wo) {
                        const size_t gp = (size_t(ho) * w_out + wo) * 2u;
                        const float gx = grid_dram ? at_bf16_to_f32(g_bf16[gp + 0u]) : g_f32[gp + 0u];
                        const float gy = grid_dram ? at_bf16_to_f32(g_bf16[gp + 1u]) : g_f32[gp + 1u];
                        float ix = align_corners ? q4_mul(q4_mul(q4_add(gx, 1.0f), 0.5f), max_x)
                                                 : q4_sub(q4_mul(q4_mul(q4_add(gx, 1.0f), float(w_in)), 0.5f), 0.5f);
                        float iy = align_corners ? q4_mul(q4_mul(q4_add(gy, 1.0f), 0.5f), max_y)
                                                 : q4_sub(q4_mul(q4_mul(q4_add(gy, 1.0f), float(h_in_view)), 0.5f), 0.5f);
                        if (border_pad) {
                            if (ix < 0.0f) ix = 0.0f;
                            if (ix > max_x) ix = max_x;
                            if (iy < 0.0f) iy = 0.0f;
                            if (iy > max_y) iy = max_y;
                        }
                        int32_t x0 = at_f32_floor_to_i32(ix), y0 = at_f32_floor_to_i32(iy);
                        int32_t x1 = x0 + 1, y1 = y0 + 1;
                        const float wx = q4_sub(ix, float(x0)), wy = q4_sub(iy, float(y0));
                        const float ox_w = q4_sub(1.0f, wx), oy_w = q4_sub(1.0f, wy);
                        const float w00 = q4_mul(oy_w, ox_w), w01 = q4_mul(oy_w, wx);
                        const float w10 = q4_mul(wy, ox_w), w11 = q4_mul(wy, wx);
                        if (border_pad) {
                            if (x0 < 0) x0 = 0;
                            if (x0 >= int32_t(w_in)) x0 = int32_t(w_in) - 1;
                            if (x1 < 0) x1 = 0;
                            if (x1 >= int32_t(w_in)) x1 = int32_t(w_in) - 1;
                            if (y0 < 0) y0 = 0;
                            if (y0 >= int32_t(h_in_view)) y0 = int32_t(h_in_view) - 1;
                            if (y1 < 0) y1 = 0;
                            if (y1 >= int32_t(h_in_view)) y1 = int32_t(h_in_view) - 1;
                        }
                        const bool y0_ok = (y0 >= 0 && y0 < int32_t(h_in_view));
                        const bool y1_ok = (y1 >= 0 && y1 < int32_t(h_in_view));
                        const bool x0_ok = (x0 >= 0 && x0 < int32_t(w_in));
                        const bool x1_ok = (x1 >= 0 && x1 < int32_t(w_in));
                        const size_t d_off = (size_t(ho) * w_out + wo) * c_in;
                        for (uint32_t ci = 0u; ci < c_in; ++ci) {
                            float acc = 0.0f;
                            if (y0_ok && x0_ok) { const size_t o = (size_t(v_in_base + uint32_t(y0)) * w_in + size_t(x0)) * c_in + ci; acc = q4_fma(w00, in_dram ? at_bf16_to_f32(in_bf16[o]) : in_f32[o], acc); }
                            if (y0_ok && x1_ok) { const size_t o = (size_t(v_in_base + uint32_t(y0)) * w_in + size_t(x1)) * c_in + ci; acc = q4_fma(w01, in_dram ? at_bf16_to_f32(in_bf16[o]) : in_f32[o], acc); }
                            if (y1_ok && x0_ok) { const size_t o = (size_t(v_in_base + uint32_t(y1)) * w_in + size_t(x0)) * c_in + ci; acc = q4_fma(w10, in_dram ? at_bf16_to_f32(in_bf16[o]) : in_f32[o], acc); }
                            if (y1_ok && x1_ok) { const size_t o = (size_t(v_in_base + uint32_t(y1)) * w_in + size_t(x1)) * c_in + ci; acc = q4_fma(w11, in_dram ? at_bf16_to_f32(in_bf16[o]) : in_f32[o], acc); }
                            if (out_dram) out_bf16[d_off + ci] = at_bh_pack_bf16(acc);
                            else out_f32[d_off + ci] = acc;
                        }
                    }
                }
                if (out_dram) dram_act_store[lyr.out_dram_base] = std::move(out_bf16);
                }
            }
            continue;
        }
#endif // AT_MODEL_HAS_TIER3_ACT

        if (lyr.op_kind == AT_KOP_LINEAR_FUSED) {
            const bool used_virt = (lyr.input_l1_addr == virt_im2col_addr && !virt_im2col_buf.empty());
            const bool used_xto = (!used_virt) && (lyr.input_l1_addr == prev_xto_addr) && !virt_xto_buf[prev_xto_slot].empty();
            const float *in_v = used_virt ? virt_im2col_buf.data()
                              : (used_xto ? virt_xto_buf[prev_xto_slot].data() : l1_f32(lyr.input_l1_addr));
            float *out_v = l1_f32(lyr.output_l1_addr);
            if (lyr.out_to_xtiled != 0u && lyr.out_count == 1u) {
                const uint32_t nxt_slot = prev_xto_slot ^ 1u;
                virt_xto_buf[nxt_slot].assign(size_t(lyr.m_logical) * lyr.n_logical, 0.0f);
                out_v = virt_xto_buf[nxt_slot].data();
                virt_xto_slot = nxt_slot;
                virt_xto_addr = lyr.output_l1_addr;
            }
            const float *res_v = lyr.residual_l1_addr ? l1_f32(lyr.residual_l1_addr) : nullptr;
            const uint32_t kt = lyr.k_padded / 16u;
            const uint32_t t_per_row = (lyr.m_logical > 0u) ? (AT_MODEL_ACTIVE_TILES / lyr.m_logical) : 0u;
            const bool use_2d_rmsn = (lyr.pre_norm == AT_NORM_RMSNORM) && (lyr.m_groups == 1u) &&
                                     (lyr.m_logical <= 64u) && (lyr.k_logical > 512u) &&
                                     ((lyr.k_logical & 15u) == 0u) && (t_per_row >= 2u) &&
                                     (kt >= t_per_row) && (((kt + t_per_row - 1u) / t_per_row) * 16u <= 512u);
            std::vector<uint16_t> x_bf16(size_t(lyr.m_logical) * lyr.k_padded, 0u);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 8u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                const float *src = in_v + size_t(r) * lyr.k_logical;
                uint16_t *dst_b = x_bf16.data() + size_t(r) * lyr.k_padded;
                if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                    at_layernorm_pack_bf16(src, dst_b, lyr.k_logical, lyr.norm_eps);
                } else if (lyr.pre_norm == AT_NORM_RMSNORM) {
                    if (use_2d_rmsn) {
                        at_rmsnorm_pack_bf16_chunked(src, dst_b, lyr.k_logical, kt, t_per_row, lyr.norm_eps);
                    } else {
                        at_rmsnorm_pack_bf16(src, dst_b, lyr.k_logical, lyr.norm_eps);
                    }
                } else {
                    for (uint32_t k = 0u; k < lyr.k_logical; ++k) {
                        dst_b[k] = at_pack_bf16(src[k]);
                    }
                }
                if (lyr.bias_in_k != 0u) {
                    dst_b[lyr.k_logical] = 0x3F80u;
                }
            }
            if (used_virt) {
                virt_im2col_addr = 0u;
                virt_im2col_buf.clear();
            }
            const bool is_gu = (lyr.activation == AT_ACT_SWIGLU_GU || lyr.activation == AT_ACT_GEGLU_GU ||
                                lyr.activation >= AT_ACT_CUSTOM_DUAL_BASE);
            const bool hw_sfpu_act = lw.bias.empty() && (lyr.activation != AT_ACT_NONE);
            const bool use_hw_bf16 = (lyr.native_bf16_out != 0u) && (lyr.out_to_xtiled != 0u) &&
                                     (lyr.out_count == 1u) && (lyr.bias_l1_addr == 0u) &&
                                     (lyr.residual_l1_addr == 0u) &&
                                     (lyr.next_m_groups == lyr.m_groups) &&
                                     (((lyr.m_logical + lyr.m_groups - 1u) / lyr.m_groups) <= 64u) &&
                                     (lyr.dram_base_offset == 0xFFFFFFFFu || lyr.m_groups == 1u);
            const uint32_t proxy_n_tiles = (lyr.m_groups > 1u) ? lyr.n_groups : AT_MODEL_ACTIVE_TILES;
            struct StripWork {
                const uint8_t *strip;
                const uint8_t *strip_u;
                uint32_t g_s;
            };
            std::vector<StripWork> strips_work;
            for (const auto &sh : lw.shards) {
                if ((sh.tile_idx & 0x7FFFFFFFu) >= proxy_n_tiles || sh.strip_count == 0u) continue;
                for (uint32_t s = 0u; s < sh.strip_count; ++s) {
                    const uint8_t *strip = sh.bytes.data() + size_t(s) * (is_gu ? (2u * lyr.strip_bytes) : lyr.strip_bytes);
                    const uint8_t *strip_u = is_gu ? (strip + lyr.strip_bytes) : nullptr;
                    strips_work.push_back({strip, strip_u, sh.strip_start + s});
                }
            }
            const size_t n_rchunks = (size_t(lyr.m_logical) + 63u) / 64u;
            const size_t n_tasks = strips_work.size() * n_rchunks;
#pragma omp parallel for schedule(static) if (n_tasks >= 2u)
            for (size_t task = 0; task < n_tasks; ++task) {
                const size_t si = task / n_rchunks;
                const uint32_t r0 = uint32_t((task - si * n_rchunks) * 64u);
                const uint32_t rb = (lyr.m_logical - r0 < 64u) ? (lyr.m_logical - r0) : 64u;
                const StripWork &sw = strips_work[si];
                uint32_t a_face[16][16];
                uint32_t b_row[16];
                uint32_t dst_blk[64][16] = {};
                uint32_t dst_u_blk[64][16] = {};
                for (uint32_t k = 0u; k < kt; ++k) {
                    unpack_strip_face_srca(sw.strip, kt, k, lyr.weight_format, a_face);
                    for (uint32_t lr = 0u; lr < rb; ++lr) {
                        const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * lyr.k_padded + size_t(k) * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            b_row[i] = uint32_t(xr[i]) << 3;
                        }
                        for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                            tt_mvmul_row_phase(a_face, b_row, ph, dst_blk[lr]);
                        }
                    }
                }
                if (is_gu) {
                    for (uint32_t k = 0u; k < kt; ++k) {
                        unpack_strip_face_srca(sw.strip_u, kt, k, lyr.weight_format, a_face);
                        for (uint32_t lr = 0u; lr < rb; ++lr) {
                            const uint16_t *xr = x_bf16.data() + size_t(r0 + lr) * lyr.k_padded + size_t(k) * 16u;
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                b_row[i] = uint32_t(xr[i]) << 3;
                            }
                            for (uint32_t ph = 0u; ph < lyr.fidelity; ++ph) {
                                tt_mvmul_row_phase(a_face, b_row, ph, dst_u_blk[lr]);
                            }
                        }
                    }
                }
                for (uint32_t lr = 0u; lr < rb; ++lr) {
                    const uint32_t r = r0 + lr;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t c_idx = sw.g_s * 16u + i;
                        if (c_idx >= lyr.n_logical) continue;
                        float v = q4_float(dst_blk[lr][i]);
                        if (is_gu) {
                            const float vu = q4_float(dst_u_blk[lr][i]);
                            if (lyr.activation == AT_ACT_SWIGLU_GU) v = at_sfpu_swiglu_host_exact(v, vu);
                            else if (lyr.activation == AT_ACT_GEGLU_GU) v = at_sfpu_geglu_host_exact(v, vu);
                            else v = at_sfpu_custom_host_dual(lyr.activation, v, vu);
                        } else if (hw_sfpu_act) {
                            if (lyr.activation == AT_ACT_GELU) v = at_sfpu_gelu_tanh_host_exact(v);
                            else if (lyr.activation == AT_ACT_SILU) v = at_sfpu_silu_host_exact(v);
                            else if (lyr.activation == AT_ACT_RELU) v = at_sfpu_relu_host_exact(v);
                            else if (lyr.activation >= AT_ACT_CUSTOM_UNARY_BASE) v = at_sfpu_custom_host_unary(lyr.activation, v);
                        } else {
                            if (!lw.bias.empty()) v = q4_add(v, lw.bias[c_idx]);
                            v = at_apply_activation(v, lyr.activation);
                        }
                        if (res_v) v = q4_add(v, res_v[size_t(r) * lyr.n_logical + c_idx]);
                        if (use_hw_bf16) v = at_bf16_to_f32(at_bh_pack_bf16(v));
                        if (lyr.out_count > 1u) {
                            uint32_t b = 0u, base_s = 0u;
                            while (b + 1u < lyr.out_count && sw.g_s >= lyr.out_strip_end[b]) {
                                base_s = lyr.out_strip_end[b];
                                ++b;
                            }
                            const uint32_t dst_col = (sw.g_s - base_s) * 16u + i;
                            l1_f32(lyr.out_l1_addrs[b])[size_t(r) * lyr.out_n_logical[b] + dst_col] = v;
                        } else {
                            out_v[size_t(r) * lyr.n_logical + c_idx] = v;
                        }
                    }
                }
            }
        } else if (lyr.op_kind == AT_KOP_NORM) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 8u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                if (lyr.pre_norm == AT_NORM_LAYERNORM) {
                    at_layernorm_folded(in_v + size_t(r) * lyr.k_logical, out_v + size_t(r) * lyr.k_logical, lyr.k_logical, lyr.norm_eps);
                } else {
                    at_rmsnorm_folded(in_v + size_t(r) * lyr.k_logical, out_v + size_t(r) * lyr.k_logical, lyr.k_logical, lyr.norm_eps);
                }
            }
        } else if (lyr.op_kind == AT_KOP_ROPE) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            const float *cs = l1_f32(lyr.aux_l1_addr);
            float *out_v = l1_f32(lyr.out_l1_addrs[0]);
#pragma omp parallel for schedule(static) if (lyr.num_q_heads >= 4u)
            for (uint32_t h = 0u; h < lyr.num_q_heads; ++h) {
                at_rope_head(in_v, out_v, lyr.out_n_logical[0], h * lyr.head_dim, cs,
                             lyr.m_logical, lyr.num_q_heads, lyr.head_dim, h);
            }
            if (lyr.out_count > 1u) {
                const float *in1_v = l1_f32(lyr.src1_l1_addr);
                float *out1_v = l1_f32(lyr.out_l1_addrs[1]);
#pragma omp parallel for schedule(static) if (lyr.num_kv_heads >= 4u)
                for (uint32_t h = 0u; h < lyr.num_kv_heads; ++h) {
                    at_rope_head(in1_v, out1_v, lyr.out_n_logical[1], h * lyr.head_dim, cs,
                                 lyr.m_logical, lyr.num_kv_heads, lyr.head_dim, h);
                }
            }
        } else if (lyr.op_kind == AT_KOP_FLASH_ATTN) {
            const float *Q = l1_f32(lyr.input_l1_addr);
            const float *K = l1_f32(lyr.src1_l1_addr);
            const float *V = l1_f32(lyr.src2_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
            if (lyr.out_to_xtiled != 0u) {
                const uint32_t nxt_slot = virt_xto_slot ^ 1u;
                virt_xto_buf[nxt_slot].assign(size_t(lyr.m_logical) * lyr.n_logical, 0.0f);
                out_v = virt_xto_buf[nxt_slot].data();
                virt_xto_slot = nxt_slot;
                virt_xto_addr = lyr.output_l1_addr;
            }
            const uint32_t seq_q = lyr.m_logical;
            const uint32_t seq_kv = (lyr.k_logical > 0u) ? lyr.k_logical : lyr.m_logical;
            if (lyr.attn_fpu != 0u) {
                // Bit-exact host proxy for tiled 3-TRISC Tensix FPU + 32-lane SFPU FlashAttention (self & cross).
                const uint32_t hq = lyr.num_q_heads;
                const uint32_t hkv = lyr.num_kv_heads;
                const uint32_t dh = lyr.head_dim;
                const uint32_t rep = hq / hkv;
                const uint32_t kt_d = ((dh + 63u) / 64u) * 4u;
                const uint32_t d_strips = (dh + 15u) / 16u;
                const uint32_t d_pad = d_strips * 16u;
                const uint32_t scale_bits = q4_bits(lyr.attn_scale);
                const bool causal = (lyr.causal != 0u);
                const uint32_t tph = at_flash_attn_opt_tph(AT_MODEL_ACTIVE_TILES, hq, seq_q, d_pad);
                const uint32_t n_tasks = hq * tph;

#pragma omp parallel for schedule(static) if (n_tasks >= 2u)
                for (uint32_t task = 0u; task < n_tasks; ++task) {
                    const uint32_t h = task / tph;
                    const uint32_t sub = task - h * tph;
                    const uint32_t kvh = h / rep;
                    const uint32_t sub_q0 = (sub * seq_q) / tph;
                    const uint32_t sub_q1 = ((sub + 1u) * seq_q) / tph;
                    uint32_t a_face[16][16];
                    uint32_t b_row[16];
                    for (uint32_t qi0 = sub_q0; qi0 < sub_q1; qi0 += 64u) {
                        const uint32_t qi1 = (qi0 + 64u < sub_q1) ? (qi0 + 64u) : sub_q1;
                        const uint32_t bq = qi1 - qi0;
                        const uint32_t nt = (bq + 7u) & ~7u;
                        std::vector<uint16_t> q_bf16(bq * kt_d * 16u, 0u);
                        for (uint32_t r = 0u; r < bq; ++r) {
                            const float *qr = Q + size_t(qi0 + r) * (hq * dh) + h * dh;
                            for (uint32_t d = 0u; d < dh; ++d) {
                                q_bf16[r * kt_d * 16u + d] = at_pack_bf16(qr[d]);
                            }
                        }
                        std::vector<float> o_acc(bq * d_pad, 0.0f);
                        std::vector<float> m_acc(bq, -1.0e30f);
                        std::vector<float> l_acc(bq, 0.0f);

                        for (uint32_t kb = 0u; kb < seq_kv; kb += 64u) {
                            if (causal && kb >= qi1) continue;
                            const uint32_t k_rem = seq_kv - kb;
                            const uint32_t n_k_valid = (k_rem < 64u) ? k_rem : 64u;
                            const uint32_t k_strips = (n_k_valid + 15u) / 16u;
                            const bool full_unmasked = ((n_k_valid & 15u) == 0u) && (!causal || (kb + n_k_valid <= qi0));

                            std::vector<uint8_t> k_blk(k_strips * kt_d * 512u, 0u);
                            for (uint32_t ks = 0u; ks < k_strips; ++ks) {
                                const uint32_t n0 = kb + ks * 16u;
                                const uint32_t vn = (n0 < seq_kv) ? ((seq_kv - n0 < 16u) ? (seq_kv - n0) : 16u) : 0u;
                                for (uint32_t kt_i = 0u; kt_i < kt_d; ++kt_i) {
                                    const uint32_t k0 = kt_i * 16u;
                                    const uint32_t vk = (k0 < dh) ? ((dh - k0 < 16u) ? (dh - k0) : 16u) : 0u;
                                    auto *df = reinterpret_cast<uint16_t *>(k_blk.data() + (ks * kt_d + kt_i) * 512u);
                                    if (vn > 0u && vk > 0u) {
                                        at_pack_bf16_srca_face_t(K + size_t(n0) * (hkv * dh) + kvh * dh + k0, hkv * dh, df, vn, vk);
                                    }
                                }
                            }
                            std::vector<uint8_t> v_blk(d_strips * 4u * 512u, 0u);
                            for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                                const uint32_t n0 = ds * 16u;
                                const uint32_t vn = (n0 < dh) ? ((dh - n0 < 16u) ? (dh - n0) : 16u) : 0u;
                                for (uint32_t kt_i = 0u; kt_i < 4u; ++kt_i) {
                                    const uint32_t k0 = kb + kt_i * 16u;
                                    const uint32_t vk = (k0 < seq_kv) ? ((seq_kv - k0 < 16u) ? (seq_kv - k0) : 16u) : 0u;
                                    auto *df = reinterpret_cast<uint16_t *>(v_blk.data() + (ds * 4u + kt_i) * 512u);
                                    if (vk > 0u && vn > 0u) {
                                        at_pack_bf16_srca_face_nt(V + size_t(k0) * (hkv * dh) + kvh * dh + n0, hkv * dh, df, vk, vn);
                                    }
                                }
                            }

                            std::vector<uint32_t> s_bits(k_strips * nt * 16u, 0u);
                            for (uint32_t ks = 0u; ks < k_strips; ++ks) {
                                const uint8_t *strip = k_blk.data() + ks * kt_d * 512u;
                                for (uint32_t r = 0u; r < bq; ++r) {
                                    uint32_t dst[16] = {};
                                    const uint16_t *xr = q_bf16.data() + r * kt_d * 16u;
                                    for (uint32_t k = 0u; k < kt_d; ++k) {
                                        unpack_strip_face_srca(strip, kt_d, k, AT_FMT_BF16, a_face);
                                        for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[k * 16u + i]) << 3;
                                        for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                                    }
                                    for (uint32_t i = 0u; i < 16u; ++i) {
                                        s_bits[(ks * nt + r) * 16u + i] = q4_sfpu_mul(dst[i], scale_bits);
                                    }
                                }
                            }

                            std::vector<float> m_blk(bq, -1.0e30f);
                            std::vector<float> l_blk(bq, 0.0f);
                            std::vector<uint16_t> p_xt(4u * nt * 16u, 0u);
                            if (full_unmasked) {
                                for (uint32_t r = 0u; r < bq; ++r) {
                                    uint32_t mb = at_sfpu_reduce_max_16_host_exact(&s_bits[r * 16u]);
                                    for (uint32_t ks = 1u; ks < k_strips; ++ks) {
                                        const uint32_t mk = at_sfpu_reduce_max_16_host_exact(&s_bits[(ks * nt + r) * 16u]);
                                        mb = at_sfpu_max_bits(mk, mb);
                                    }
                                    m_blk[r] = q4_float(mb);
                                    uint32_t lb = 0u;
                                    for (uint32_t ks = 0u; ks < k_strips; ++ks) {
                                        uint32_t pe[16];
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            const uint32_t diff = q4_sfpu_mad(s_bits[(ks * nt + r) * 16u + i], 0x3F800000u, mb ^ 0x80000000u);
                                            pe[i] = at_sfpu_exp_neg_bits_host_exact(diff);
                                            p_xt[(ks * nt + r) * 16u + i] = at_pack_bf16(q4_float(pe[i]));
                                        }
                                        const uint32_t lk = at_sfpu_reduce_sum_16_host_exact(pe);
                                        lb = (ks == 0u) ? lk : q4_sfpu_mad(lk, 0x3F800000u, lb);
                                    }
                                    l_blk[r] = q4_float(lb);
                                }
                            } else {
                                std::vector<float> s_f32(k_strips * nt * 16u, 0.0f);
                                for (size_t idx = 0; idx < s_bits.size(); ++idx) s_f32[idx] = q4_float(s_bits[idx]);
                                at_masked_block_softmax_bf16(s_f32.data(), k_strips, nt, bq, qi0, kb, seq_kv, causal,
                                                             m_blk.data(), l_blk.data(), p_xt.data());
                            }

                            std::vector<float> o_blk(d_strips * nt * 16u, 0.0f);
                            for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                                const uint8_t *strip = v_blk.data() + ds * 4u * 512u;
                                for (uint32_t r = 0u; r < bq; ++r) {
                                    uint32_t dst[16] = {};
                                    for (uint32_t k = 0u; k < 4u; ++k) {
                                        unpack_strip_face_srca(strip, 4u, k, AT_FMT_BF16, a_face);
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            b_row[i] = uint32_t(p_xt[(k * nt + r) * 16u + i]) << 3;
                                        }
                                        for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                                    }
                                    for (uint32_t i = 0u; i < 16u; ++i) {
                                        o_blk[(ds * nt + r) * 16u + i] = q4_float(dst[i]);
                                    }
                                }
                            }

                            for (uint32_t r = 0u; r < bq; ++r) {
                                if (kb == 0u) {
                                    m_acc[r] = m_blk[r];
                                    l_acc[r] = l_blk[r];
                                    for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            o_acc[r * d_pad + ds * 16u + i] = o_blk[(ds * nt + r) * 16u + i];
                                        }
                                    }
                                } else {
                                    const float m_old = m_acc[r];
                                    const float m_new = (m_blk[r] > m_old) ? m_blk[r] : m_old;
                                    const float alpha = q4_exp(q4_sub(m_old, m_new));
                                    const float beta = q4_exp(q4_sub(m_blk[r], m_new));
                                    l_acc[r] = q4_fma(l_acc[r], alpha, q4_mul(l_blk[r], beta));
                                    for (uint32_t ds = 0u; ds < d_strips; ++ds) {
                                        for (uint32_t i = 0u; i < 16u; ++i) {
                                            const uint32_t d = ds * 16u + i;
                                            o_acc[r * d_pad + d] = q4_fma(o_acc[r * d_pad + d], alpha,
                                                                          q4_mul(o_blk[(ds * nt + r) * 16u + i], beta));
                                        }
                                    }
                                    m_acc[r] = m_new;
                                }
                            }
                        }
                        for (uint32_t r = 0u; r < bq; ++r) {
                            const float inv_l = q4_recip(l_acc[r]);
                            float *orow = out_v + size_t(qi0 + r) * lyr.n_logical + h * dh;
                            for (uint32_t d = 0u; d < dh; ++d) {
                                orow[d] = q4_mul(o_acc[r * d_pad + d], inv_l);
                            }
                        }
                    }
                }
            } else {
#pragma omp parallel for schedule(static) if (lyr.num_q_heads >= 2u)
                for (uint32_t h = 0u; h < lyr.num_q_heads; ++h) {
                    at_flash_attn_head(Q, K, V, out_v, lyr.n_logical, h * lyr.head_dim, seq_q,
                                       lyr.num_q_heads, lyr.num_kv_heads, lyr.head_dim, h, lyr.attn_scale,
                                       lyr.causal != 0u, seq_kv);
                }
            }
        } else if (lyr.op_kind == AT_KOP_BMM) {
            // Bit-exact host proxy for general 3-TRISC Tensix FPU BatchedMatMul.
            const float *A = l1_f32(lyr.input_l1_addr);
            const float *B = l1_f32(lyr.src1_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
            const uint32_t m_tot = lyr.m_logical;
            const uint32_t ha = lyr.num_q_heads;
            const uint32_t hb = lyr.num_kv_heads;
            const uint32_t rep = ha / hb;
            const uint32_t kh = lyr.head_dim;
            const uint32_t nh = lyr.n_logical / ha;
            const uint32_t kt_k = ((kh + 63u) / 64u) * 4u;
            const bool tb = (lyr.bmm_transpose_b != 0u);
            const uint32_t scale_bits = (lyr.attn_scale != 1.0f) ? q4_bits(lyr.attn_scale) : 0u;
#pragma omp parallel for schedule(static) if (ha >= 2u)
            for (uint32_t h = 0u; h < ha; ++h) {
                uint32_t a_face[16][16];
                uint32_t b_row[16];
                const uint32_t bh = h / rep;
                std::vector<uint16_t> a_bf16(m_tot * kt_k * 16u, 0u);
                for (uint32_t r = 0u; r < m_tot; ++r) {
                    const float *ar = A + size_t(r) * (ha * kh) + h * kh;
                    for (uint32_t k = 0u; k < kh; ++k) a_bf16[r * kt_k * 16u + k] = at_pack_bf16(ar[k]);
                }
                for (uint32_t nb = 0u; nb < nh; nb += 64u) {
                    const uint32_t n_rem = nh - nb;
                    const uint32_t n_valid = (n_rem < 64u) ? n_rem : 64u;
                    const uint32_t n_strips = (n_valid + 15u) / 16u;
                    std::vector<uint8_t> b_blk(n_strips * kt_k * 512u, 0u);
                    for (uint32_t ns = 0u; ns < n_strips; ++ns) {
                        const uint32_t n0 = nb + ns * 16u;
                        const uint32_t vn = (n0 < nh) ? ((nh - n0 < 16u) ? (nh - n0) : 16u) : 0u;
                        for (uint32_t kt_i = 0u; kt_i < kt_k; ++kt_i) {
                            const uint32_t k0 = kt_i * 16u;
                            const uint32_t vk = (k0 < kh) ? ((kh - k0 < 16u) ? (kh - k0) : 16u) : 0u;
                            auto *df = reinterpret_cast<uint16_t *>(b_blk.data() + (ns * kt_k + kt_i) * 512u);
                            if (vn > 0u && vk > 0u) {
                                if (tb) {
                                    at_pack_bf16_srca_face_t(B + size_t(n0) * (hb * kh) + bh * kh + k0, hb * kh, df, vn, vk);
                                } else {
                                    at_pack_bf16_srca_face_nt(B + size_t(k0) * (hb * nh) + bh * nh + n0, hb * nh, df, vk, vn);
                                }
                            }
                        }
                    }
                    for (uint32_t ns = 0u; ns < n_strips; ++ns) {
                        const uint8_t *strip = b_blk.data() + ns * kt_k * 512u;
                        for (uint32_t r = 0u; r < m_tot; ++r) {
                            uint32_t dst[16] = {};
                            const uint16_t *xr = a_bf16.data() + r * kt_k * 16u;
                            for (uint32_t k = 0u; k < kt_k; ++k) {
                                unpack_strip_face_srca(strip, kt_k, k, AT_FMT_BF16, a_face);
                                for (uint32_t i = 0u; i < 16u; ++i) b_row[i] = uint32_t(xr[k * 16u + i]) << 3;
                                for (uint32_t ph = 0u; ph < 2u; ++ph) tt_mvmul_row_phase(a_face, b_row, ph, dst);
                            }
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                const uint32_t col = nb + ns * 16u + i;
                                if (col >= nh) continue;
                                uint32_t v = dst[i];
                                if (scale_bits != 0u) v = q4_sfpu_mul(v, scale_bits);
                                out_v[size_t(r) * lyr.n_logical + h * nh + col] = q4_float(v);
                            }
                        }
                    }
                }
            }
        } else if (lyr.op_kind == AT_KOP_GATED_ACT) {
            const float *a = l1_f32(lyr.input_l1_addr);
            const float *b = l1_f32(lyr.src1_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 8u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_gated_act_slice(a, b, out_v + size_t(r) * lyr.n_logical, r * lyr.n_logical, lyr.n_logical, lyr.gated_mode);
            }
        } else if (lyr.op_kind == AT_KOP_IM2COL) {
            const auto *in_u32 = reinterpret_cast<const uint32_t *>(l1.data() + lyr.input_l1_addr);
            uint32_t *out_u32 = nullptr;
            if (lyr.norm_to_xtiled != 0u) {
                virt_im2col_buf.assign(size_t(lyr.m_logical) * lyr.n_logical, 0.0f);
                virt_im2col_addr = lyr.output_l1_addr;
                out_u32 = reinterpret_cast<uint32_t *>(virt_im2col_buf.data());
            } else {
                out_u32 = reinterpret_cast<uint32_t *>(l1.data() + lyr.output_l1_addr);
            }
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_im2col_one_row(in_u32, out_u32 + size_t(r) * lyr.n_logical,
                                  lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_w_out, lyr.im2col_kh, lyr.im2col_kw,
                                  lyr.im2col_sh, lyr.im2col_sw, lyr.im2col_ph, lyr.im2col_pw, r);
            }
        } else if (lyr.op_kind == AT_KOP_CONCAT_C) {
            const auto *a_u32 = reinterpret_cast<const uint32_t *>(l1.data() + lyr.input_l1_addr);
            const auto *b_u32 = reinterpret_cast<const uint32_t *>(l1.data() + lyr.src1_l1_addr);
            auto *out_u32 = reinterpret_cast<uint32_t *>(l1.data() + lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_concat_c_one_row(a_u32, b_u32, out_u32 + size_t(r) * lyr.n_logical, lyr.concat_c0, lyr.concat_c1, r);
            }
        } else if (lyr.op_kind == AT_KOP_POOL2D) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_pool2d_one_row(in_v, out_v + size_t(r) * lyr.n_logical,
                                  lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_w_out, lyr.im2col_kh, lyr.im2col_kw,
                                  lyr.im2col_sh, lyr.im2col_sw, lyr.im2col_ph, lyr.im2col_pw,
                                  lyr.gated_mode, lyr.attn_scale, r);
            }
        } else if (lyr.op_kind == AT_KOP_RESIZE) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_resize_one_row(in_v, out_v + size_t(r) * lyr.n_logical,
                                  lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in,
                                  lyr.im2col_h_out, lyr.im2col_w_out,
                                  lyr.gated_mode, lyr.attn_scale, lyr.norm_eps, r);
            }
        } else if (lyr.op_kind == AT_KOP_GRID_SAMPLE) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            const float *grid_v = l1_f32(lyr.src1_l1_addr);
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_grid_sample_one_row(in_v, grid_v, out_v + size_t(r) * lyr.n_logical,
                                       lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in, lyr.gated_mode, r);
            }
        } else if (lyr.op_kind == AT_KOP_GATHER) {
            const auto *tbl = reinterpret_cast<const uint32_t *>(l1.data() + (lyr.aux_l1_addr ? lyr.aux_l1_addr : lyr.input_l1_addr));
            const auto *idx = reinterpret_cast<const uint32_t *>(l1.data() + (lyr.aux_l1_addr ? lyr.input_l1_addr : lyr.src1_l1_addr));
            auto *out_u32 = reinterpret_cast<uint32_t *>(l1.data() + lyr.output_l1_addr);
            const uint32_t vocab = lyr.im2col_h_in ? lyr.im2col_h_in : lyr.k_logical;
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                at_gather_one_row(tbl, idx, out_u32 + size_t(r) * lyr.n_logical, vocab, lyr.n_logical, lyr.gated_mode, r);
            }
        } else if (lyr.op_kind == AT_KOP_ADARMS_NORM) {
            const float *in_v = l1_f32(lyr.input_l1_addr);
            const float *sc_base = lyr.src1_l1_addr ? l1_f32(lyr.src1_l1_addr) : nullptr;
            const float *sh_base = lyr.src2_l1_addr ? l1_f32(lyr.src2_l1_addr) : nullptr;
            const float *gm = lyr.aux_l1_addr ? l1_f32(lyr.aux_l1_addr) : nullptr;
            float *out_v = l1_f32(lyr.output_l1_addr);
#pragma omp parallel for schedule(static) if (lyr.m_logical >= 16u)
            for (uint32_t r = 0u; r < lyr.m_logical; ++r) {
                const size_t cond_off = (lyr.gated_mode != 0u) ? (size_t(r) * lyr.k_logical) : 0u;
                const float *sc = sc_base ? (sc_base + cond_off) : nullptr;
                const float *sh = sh_base ? (sh_base + cond_off) : nullptr;
                at_adarms_norm_row(in_v + size_t(r) * lyr.k_logical, sc, sh, gm,
                                   out_v + size_t(r) * lyr.k_logical, lyr.k_logical, lyr.norm_eps);
            }
        } else if (lyr.op_kind == AT_KOP_DRAM_SPILL) {
            const size_t raw_bytes = size_t(lyr.m_logical) * lyr.n_logical * 4u;
            const uint64_t key = (uint64_t(lyr.gated_mode & 7u) << 32) | uint64_t(lyr.dram_base_offset);
            auto &slot = dram_spill_store[key];
            slot.resize(raw_bytes);
            std::memcpy(slot.data(), l1.data() + lyr.input_l1_addr, raw_bytes);
        } else if (lyr.op_kind == AT_KOP_DRAM_LOAD) {
            const size_t raw_bytes = size_t(lyr.m_logical) * lyr.n_logical * 4u;
            const uint64_t key = (uint64_t(lyr.gated_mode & 7u) << 32) | uint64_t(lyr.dram_base_offset);
            const auto it = dram_spill_store.find(key);
            if (it != dram_spill_store.end() && it->second.size() >= raw_bytes) {
                std::memcpy(l1.data() + lyr.output_l1_addr, it->second.data(), raw_bytes);
            }
        }
    }
    }

    std::vector<float> res(AT_MODEL_OUTPUT_ELEMS, 0.0f);
    if constexpr (AT_MODEL_OUTPUT_IN_DRAM == 1u) {
#if AT_MODEL_HAS_TIER3_ACT
        size_t out_off = 0;
        for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_OUTPUTS; ++io_i) {
            const AtTier3IoDesc &io = AT_MODEL_T3_OUTPUTS[io_i];
            const auto &out_bf16 = dram_act_store.at(io.dram_base);
#pragma omp parallel for schedule(static) if (io.elems >= 1024u)
            for (size_t i = 0; i < io.elems; ++i) {
                res[out_off + i] = at_bf16_to_f32(out_bf16[i]);
            }
            out_off += io.elems;
        }
#endif
    } else {
        std::memcpy(res.data(), l1.data() + AT_MODEL_OUTPUT_L1_ADDR, AT_MODEL_OUTPUT_BYTES);
    }
    return res;
}

std::vector<float> load_f32_bin(const std::string &path, size_t expected) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open f32 bin: " + path);
    std::vector<float> v(expected);
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(expected * sizeof(float)));
    if (size_t(f.gcount()) != expected * sizeof(float)) {
        throw std::runtime_error("unexpected f32 bin size: " + path);
    }
    return v;
}

double compute_pcc(const std::vector<float> &a, const std::vector<float> &b) {
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; mb += b[i]; }
    ma /= double(a.size());
    mb /= double(b.size());
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    return (da > 0.0 && db > 0.0) ? (num / std::sqrt(da * db)) : 1.0;
}

} // namespace

int main(int argc, char **argv) {
    // Prevent OpenMP worker threads from busy-spinning during silicon --bench timing.
    setenv("OMP_WAIT_POLICY", "PASSIVE", 0);

    std::string ttimg_path;
    std::string sim_path;
    std::string input_path;
    std::string golden_path;
    bool use_device = false;
    bool do_check = false;
    bool do_profile = false;
    bool proxy_only = false;
    uint32_t dev_id = 0;
    uint32_t bench_iters = 0;
    uint32_t loop_count = 1u;
    double pcc_min = 0.999;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) ttimg_path = argv[++i];
        else if (a == "--sim" && i + 1 < argc) sim_path = argv[++i];
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden_path = argv[++i];
        else if (a == "--device") use_device = true;
        else if (a == "--device-id" && i + 1 < argc) dev_id = uint32_t(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--bench" && i + 1 < argc) bench_iters = uint32_t(std::strtoul(argv[++i], nullptr, 0));
        else if (a == "--loops" && i + 1 < argc) loop_count = std::max(1u, uint32_t(std::strtoul(argv[++i], nullptr, 0)));
        else if (a == "--pcc-min" && i + 1 < argc) pcc_min = std::strtod(argv[++i], nullptr);
        else if (a == "--check") do_check = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--proxy-only") proxy_only = true;
    }

    if (ttimg_path.empty()) {
        std::fprintf(stderr, "Usage: %s --weights MODEL.ttimg [--sim libttsim.so | --device | --proxy-only] "
                             "[--input in.f32] [--golden ref.f32] [--check] [--profile] [--bench N] [--loops N]\n", argv[0]);
        return 2;
    }

    const auto ttimg = load_ttimg(ttimg_path);
    const auto &weights = ttimg.layers;
    std::vector<float> input(AT_MODEL_INPUT_ELEMS, 0.0f);
    if (!input_path.empty()) {
        input = load_f32_bin(input_path, AT_MODEL_INPUT_ELEMS);
    } else {
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = 0.25f * std::sin(float(i + 1) * 0.37f);
        }
    }

    const bool need_proxy = do_check || proxy_only || (!use_device && sim_path.empty());
    std::vector<float> proxy_out;
    if (need_proxy) {
        proxy_out = run_bit_exact_proxy(input, ttimg, loop_count);
        if (!golden_path.empty()) {
            const auto golden = load_f32_bin(golden_path, AT_MODEL_OUTPUT_ELEMS);
            double max_abs = 0.0;
            for (size_t i = 0; i < golden.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(double(proxy_out[i]) - double(golden[i])));
            }
            const double pcc = compute_pcc(proxy_out, golden);
            std::printf("[Gate 1: Proxy vs FP32 Golden] PCC=%.6f max_abs_diff=%.6e\n", pcc, max_abs);
            if (pcc < pcc_min) {
                std::fprintf(stderr, "FAIL: Proxy PCC %.6f < %.6f\n", pcc, pcc_min);
                return 1;
            }
        }
    }

    if (proxy_only || (!use_device && sim_path.empty())) {
        std::printf("[Proxy] output[0..3] = %.6f, %.6f, %.6f, %.6f\n",
                    proxy_out[0], proxy_out[1], proxy_out[2], proxy_out[3]);
        return 0;
    }

    auturbo::Device dev(dev_id, use_device ? std::string() : sim_path, AT_MODEL_ACTIVE_TILES);
    dev.boot(brisc_image, sizeof(brisc_image),
             trisc0_image, sizeof(trisc0_image),
             trisc1_image, sizeof(trisc1_image),
             trisc2_image, sizeof(trisc2_image),
             ncrisc_image, sizeof(ncrisc_image));

    const AuturboStatus ping_st = dev.ping();
    std::printf("[Boot & Ping] OK | tiles_verified=%u trisc_mask=0x%x csr_7c0=0x%x\n",
                ping_st.tiles_verified, ping_st.trisc_alive_mask, ping_st.csr_7c0_sample);

    // Upload persistent biases, precomputed RoPE tables (handoff L1), and per-tile L1-pinned weight shards once.
    for (uint32_t l = 0u; l < AT_MODEL_NUM_LAYERS; ++l) {
        const auto &lw = weights[l];
        if (!lw.bias.empty() && lw.bias_l1_addr != 0u) {
            for (uint32_t t = 0u; t < AT_MODEL_ACTIVE_TILES; ++t) {
                dev.write_l1(t, lw.bias_l1_addr, lw.bias.data(), lw.bias.size() * sizeof(float));
            }
        }
        if (!lw.aux.empty() && lw.aux_l1_addr != 0u) {
            for (uint32_t t = 0u; t < AT_MODEL_ACTIVE_TILES; ++t) {
                dev.write_l1(t, lw.aux_l1_addr, lw.aux.data(), lw.aux.size() * sizeof(float));
            }
        }
        for (const auto &sh : lw.shards) {
            if (sh.strip_count > 0u && !sh.bytes.empty()) {
                if (sh.tile_idx == 0xFFFFFFFFu) {
                    if (sh.pin_l1_addr != 0u) {
                        for (uint32_t t = 0u; t < AT_MODEL_ACTIVE_TILES; ++t) {
                            dev.write_l1(t, sh.pin_l1_addr, sh.bytes.data(), sh.bytes.size());
                        }
                    } else if (AT_MODEL_LAYERS[l].dram_base_offset != 0xFFFFFFFFu) {
                        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
#if AT_MODEL_HAS_TIER3_ACT
                            if (AT_MODEL_LAYERS[l].dram_weight_replicated != 0u) {
                                const uint32_t d_bytes = AT_MODEL_LAYERS[l].dram_bytes;
                                std::vector<uint8_t> padded(d_bytes, 0u);
                                std::memcpy(padded.data(), sh.bytes.data(), std::min(sh.bytes.size(), size_t(d_bytes)));
                                for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                                    dev.write_dram(ch, AT_MODEL_LAYERS[l].dram_base_offset, padded.data(), d_bytes);
                                }
                            } else
#endif
                            {
                                for (uint32_t t = 0u; t < AT_MODEL_ACTIVE_TILES; ++t) {
                                    const AtDramShard ds = at_dram_shard(AT_MODEL_LAYERS[l], t);
                                    const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
                                    const uint32_t d_bytes = ds.dram_bytes_and_ch & 0x0FFFFFFFu;
                                    std::vector<uint8_t> padded(d_bytes, 0u);
                                    std::memcpy(padded.data(), sh.bytes.data(), std::min(sh.bytes.size(), size_t(d_bytes)));
                                    dev.write_dram(d_ch, ds.dram_offset, padded.data(), d_bytes);
                                }
                            }
                        }
                    }
                } else if ((sh.tile_idx & 0x80000000u) != 0u) {
                    const uint32_t ng = sh.tile_idx & 0x7FFFFFFFu;
                    const uint32_t m_g = (AT_MODEL_LAYERS[l].m_groups > 1u) ? AT_MODEL_LAYERS[l].m_groups : 1u;
                    const uint32_t n_g = AT_MODEL_LAYERS[l].n_groups;
                    if (sh.pin_l1_addr != 0u) {
                        for (uint32_t mg = 0u; mg < m_g; ++mg) {
                            dev.write_l1(mg * n_g + ng, sh.pin_l1_addr, sh.bytes.data(), sh.bytes.size());
                        }
                    } else if (AT_MODEL_LAYERS[l].dram_base_offset != 0xFFFFFFFFu) {
                        if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
                            for (uint32_t mg = 0u; mg < m_g; ++mg) {
                                const uint32_t t = mg * n_g + ng;
                                const AtDramShard ds = at_dram_shard(AT_MODEL_LAYERS[l], t);
                                const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
                                const uint32_t d_bytes = ds.dram_bytes_and_ch & 0x0FFFFFFFu;
                                std::vector<uint8_t> padded(d_bytes, 0u);
                                std::memcpy(padded.data(), sh.bytes.data(), std::min(sh.bytes.size(), size_t(d_bytes)));
                                dev.write_dram(d_ch, ds.dram_offset, padded.data(), d_bytes);
                            }
                        }
                    }
                } else if (sh.pin_l1_addr != 0u) {
                    dev.write_l1(sh.tile_idx, sh.pin_l1_addr, sh.bytes.data(), sh.bytes.size());
                } else if (AT_MODEL_LAYERS[l].dram_base_offset != 0xFFFFFFFFu) {
                    if constexpr (AT_MODEL_HAS_DRAM_LAYERS > 0u) {
                        const AtDramShard ds = at_dram_shard(AT_MODEL_LAYERS[l], sh.tile_idx);
                        const uint32_t d_ch = ds.dram_bytes_and_ch >> 28;
                        const uint32_t d_bytes = ds.dram_bytes_and_ch & 0x0FFFFFFFu;
                        std::vector<uint8_t> padded(d_bytes, 0u);
                        std::memcpy(padded.data(), sh.bytes.data(), std::min(sh.bytes.size(), size_t(d_bytes)));
                        dev.write_dram(d_ch, ds.dram_offset, padded.data(), d_bytes);
                    }
                }
            }
        }
    }

    // Upload Tier-3 read-only DRAM init blobs (const_param_slots row-striped BF16 + aux_dram 8-ch replicated).
    for (const auto &di : ttimg.dram_inits) {
        if (di.kind == 1u) {
            const uint32_t rps = std::max(1u, di.rows_per_stripe);
            const uint32_t n_stripes = (di.h_rows + rps - 1u) / rps;
            const size_t row_bytes = size_t(di.row_elems) * 2u;
            std::vector<uint8_t> ch_buf[AT_DRAM_CHANNELS];
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                const uint32_t per_ch = (n_stripes > ch) ? ((n_stripes - 1u - ch) / AT_DRAM_CHANNELS + 1u) : 0u;
                ch_buf[ch].assign(size_t(per_ch) * di.row_stride, 0u);
            }
            for (uint32_t s = 0u; s < n_stripes; ++s) {
                const uint32_t ch = s & 7u;
                uint8_t *sp = ch_buf[ch].data() + size_t(s >> 3u) * di.row_stride;
                for (uint32_t lr = 0u; lr < rps; ++lr) {
                    const uint32_t h = s * rps + lr;
                    if (h >= di.h_rows) break;
                    std::memcpy(sp + size_t(lr) * row_bytes, di.bytes.data() + size_t(h) * row_bytes, row_bytes);
                }
            }
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                if (!ch_buf[ch].empty()) {
                    dev.write_dram(ch, di.dram_base, ch_buf[ch].data(), ch_buf[ch].size());
                }
            }
        } else if (di.kind == 2u) {
            std::vector<uint8_t> padded(di.row_stride, 0u);
            if (!di.bytes.empty()) {
                std::memcpy(padded.data(), di.bytes.data(), std::min(di.bytes.size(), padded.size()));
            }
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                dev.write_dram(ch, di.dram_base, padded.data(), padded.size());
            }
        }
    }

#if AT_MODEL_LAYERS_IN_DRAM
    {
        const size_t raw_b = sizeof(AT_MODEL_LAYERS);
        const size_t pad_b = ((raw_b + 2048u) + 63u) & ~size_t(63u);
        std::vector<uint8_t> lbuf(pad_b, 0u);
        std::memcpy(lbuf.data(), AT_MODEL_LAYERS, raw_b);
        for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
            dev.write_dram(ch, AT_MODEL_LAYERS_DRAM_BASE, lbuf.data(), pad_b);
        }
    }
#endif

    if constexpr (AT_MODEL_EXTRA_INPUT_COUNT > 0u) {
        for (uint32_t ei = 0u; ei < AT_MODEL_EXTRA_INPUT_COUNT; ++ei) {
            const std::vector<uint8_t> zeros(AT_MODEL_EXTRA_INPUT_BYTES[ei], 0u);
            for (uint32_t t = 0u; t < AT_MODEL_ACTIVE_TILES; ++t) {
                dev.write_l1(t, AT_MODEL_EXTRA_INPUT_ADDRS[ei], zeros.data(), zeros.size());
            }
        }
    }

    if constexpr (AT_MODEL_INPUT_IN_DRAM == 0u && AT_MODEL_OUTPUT_IN_DRAM == 0u) {
        if (loop_count != 1u) {
            // Pass loop_count in cmd.arg1 (AT_CMD_ADDR + 12) for DMA path, plus fallback control slot for BAR0 path.
            dev.write_l1(0, AT_CMD_ADDR + 12u, &loop_count, 4u);
            dev.write_l1(0, AT_CTRL_ADDR + 0x088u, &loop_count, 4u);
        }
    }

    std::vector<float> dev_out(AT_MODEL_OUTPUT_ELEMS, 0.0f);
#if AT_MODEL_INPUT_IN_DRAM
    std::vector<std::vector<uint8_t>> in_ch_bufs(size_t(AT_MODEL_NUM_T3_INPUTS) * AT_DRAM_CHANNELS);
    for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_INPUTS; ++io_i) {
        const AtTier3IoDesc &io = AT_MODEL_T3_INPUTS[io_i];
        for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
            const uint32_t per_ch_stripes = (io.num_stripes > ch)
                                                ? ((io.num_stripes - 1u - ch) / AT_DRAM_CHANNELS + 1u)
                                                : 0u;
            in_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch].assign(size_t(per_ch_stripes) * io.row_stride, 0u);
        }
    }
    std::vector<size_t> in_io_offs(AT_MODEL_NUM_T3_INPUTS, 0);
    size_t total_in_dram_bytes = 0;
    {
        size_t acc_off = 0;
        for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_INPUTS; ++io_i) {
            in_io_offs[io_i] = acc_off;
            acc_off += AT_MODEL_T3_INPUTS[io_i].elems;
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                total_in_dram_bytes += in_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch].size();
            }
        }
    }
    const auto upload_dram_input = [&]() {
        if (!dev.simulated() && total_in_dram_bytes >= (4u << 20)) {
#pragma omp parallel for schedule(static) num_threads(AT_DRAM_CHANNELS)
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_INPUTS; ++io_i) {
                    const AtTier3IoDesc &io = AT_MODEL_T3_INPUTS[io_i];
                    auto &cb = in_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch];
                    if (cb.empty()) continue;
                    const size_t row_elems = size_t(io.w) * io.c;
                    const size_t row_bytes = row_elems * 2u;
                    const size_t in_off = in_io_offs[io_i];
                    for (uint32_t s = ch; s < io.num_stripes; s += AT_DRAM_CHANNELS) {
                        uint8_t *sp = cb.data() + size_t(s >> 3u) * io.row_stride;
                        for (uint32_t lr = 0u; lr < io.rows_per_stripe; ++lr) {
                            const uint32_t h = s * io.rows_per_stripe + lr;
                            if (h >= io.h) break;
                            at_bh_pack_bf16_row(reinterpret_cast<uint16_t *>(sp + size_t(lr) * row_bytes),
                                                input.data() + in_off + size_t(h) * row_elems, row_elems);
                        }
                    }
                    dev.write_dram(ch, io.dram_base, cb.data(), cb.size());
                }
            }
        } else {
            for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_INPUTS; ++io_i) {
                const AtTier3IoDesc &io = AT_MODEL_T3_INPUTS[io_i];
                const size_t row_elems = size_t(io.w) * io.c;
                const size_t row_bytes = row_elems * 2u;
                const size_t in_off = in_io_offs[io_i];
                for (uint32_t s = 0u; s < io.num_stripes; ++s) {
                    const uint32_t ch = s & 7u;
                    uint8_t *sp = in_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch].data() + size_t(s >> 3u) * io.row_stride;
                    for (uint32_t lr = 0u; lr < io.rows_per_stripe; ++lr) {
                        const uint32_t h = s * io.rows_per_stripe + lr;
                        if (h >= io.h) break;
                        at_bh_pack_bf16_row(reinterpret_cast<uint16_t *>(sp + size_t(lr) * row_bytes),
                                            input.data() + in_off + size_t(h) * row_elems, row_elems);
                    }
                }
                for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                    auto &cb = in_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch];
                    if (!cb.empty()) dev.write_dram(ch, io.dram_base, cb.data(), cb.size());
                }
            }
        }
    };
#endif
#if AT_MODEL_OUTPUT_IN_DRAM
    std::vector<std::vector<uint8_t>> out_ch_bufs(size_t(AT_MODEL_NUM_T3_OUTPUTS) * AT_DRAM_CHANNELS);
    std::vector<size_t> out_io_offs(AT_MODEL_NUM_T3_OUTPUTS, 0);
    size_t total_out_dram_bytes = 0;
    {
        size_t acc_off = 0;
        for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_OUTPUTS; ++io_i) {
            out_io_offs[io_i] = acc_off;
            const AtTier3IoDesc &io = AT_MODEL_T3_OUTPUTS[io_i];
            acc_off += io.elems;
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                const uint32_t per_ch_stripes = (io.num_stripes > ch)
                                                    ? ((io.num_stripes - 1u - ch) / AT_DRAM_CHANNELS + 1u)
                                                    : 0u;
                const size_t sz_b = size_t(per_ch_stripes) * io.row_stride;
                out_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch].assign(sz_b, 0u);
                total_out_dram_bytes += sz_b;
            }
        }
    }
    const auto download_dram_output = [&]() {
        if (!dev.simulated() && total_out_dram_bytes >= (256u << 10)) {
#pragma omp parallel for schedule(static) num_threads(AT_DRAM_CHANNELS)
            for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_OUTPUTS; ++io_i) {
                    const AtTier3IoDesc &io = AT_MODEL_T3_OUTPUTS[io_i];
                    auto &cb = out_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch];
                    if (cb.empty()) continue;
                    dev.read_dram(ch, io.dram_base, cb.data(), cb.size());
                    const size_t row_elems = size_t(io.w) * io.c;
                    const size_t row_bytes = row_elems * 2u;
                    const size_t out_off = out_io_offs[io_i];
                    for (uint32_t s = ch; s < io.num_stripes; s += AT_DRAM_CHANNELS) {
                        const uint8_t *sp = cb.data() + size_t(s >> 3u) * io.row_stride;
                        for (uint32_t lr = 0u; lr < io.rows_per_stripe; ++lr) {
                            const uint32_t h = s * io.rows_per_stripe + lr;
                            if (h >= io.h) break;
                            at_bf16_to_f32_row(dev_out.data() + out_off + size_t(h) * row_elems,
                                               reinterpret_cast<const uint16_t *>(sp + size_t(lr) * row_bytes), row_elems);
                        }
                    }
                }
            }
        } else {
            for (uint32_t io_i = 0u; io_i < AT_MODEL_NUM_T3_OUTPUTS; ++io_i) {
                const AtTier3IoDesc &io = AT_MODEL_T3_OUTPUTS[io_i];
                const size_t row_elems = size_t(io.w) * io.c;
                const size_t row_bytes = row_elems * 2u;
                const size_t out_off = out_io_offs[io_i];
                for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
                    auto &cb = out_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch];
                    if (!cb.empty()) dev.read_dram(ch, io.dram_base, cb.data(), cb.size());
                }
                for (uint32_t s = 0u; s < io.num_stripes; ++s) {
                    const uint32_t ch = s & 7u;
                    const uint8_t *sp = out_ch_bufs[size_t(io_i) * AT_DRAM_CHANNELS + ch].data() + size_t(s >> 3u) * io.row_stride;
                    for (uint32_t lr = 0u; lr < io.rows_per_stripe; ++lr) {
                        const uint32_t h = s * io.rows_per_stripe + lr;
                        if (h >= io.h) break;
                        at_bf16_to_f32_row(dev_out.data() + out_off + size_t(h) * row_elems,
                                           reinterpret_cast<const uint16_t *>(sp + size_t(lr) * row_bytes), row_elems);
                    }
                }
            }
        }
    };
#endif

    const auto run_once = [&](double timeout_s) -> AuturboStatus {
#if !AT_MODEL_INPUT_IN_DRAM && !AT_MODEL_OUTPUT_IN_DRAM
        return dev.run_model_io(AT_MODEL_INPUT_L1_ADDR, input.data(), AT_MODEL_INPUT_BYTES,
                                AT_MODEL_OUTPUT_L1_ADDR, dev_out.data(), AT_MODEL_OUTPUT_BYTES, timeout_s);
#else
#if AT_MODEL_INPUT_IN_DRAM
        upload_dram_input();
#else
        dev.write_l1(0, AT_MODEL_INPUT_L1_ADDR, input.data(), AT_MODEL_INPUT_BYTES);
#endif
        const AuturboStatus r_st = dev.run_model_dram(loop_count, timeout_s);
#if AT_MODEL_OUTPUT_IN_DRAM
        download_dram_output();
#else
        dev.read_l1(0, AT_MODEL_OUTPUT_L1_ADDR, dev_out.data(), AT_MODEL_OUTPUT_BYTES);
#endif
        return r_st;
#endif
    };

    const AuturboStatus st = run_once(60.0);

    const uint64_t total_cyc64 = uint64_t(st.total_cycles) | (uint64_t(st.total_cycles_hi) << 32);
    const double us_at_135 = double(total_cyc64) / 1350.0;
    std::printf("[Run] mode=%s loops=%u layers=%u total_cycles=%llu est_us@1.35GHz=%.2f us\n",
                dev.simulated() ? "ttsim-race" : "p150-silicon",
                loop_count, st.layers_executed,
                static_cast<unsigned long long>(total_cyc64), us_at_135);

    if (do_profile) {
        const uint32_t nprof = (AT_MODEL_NUM_LAYERS < AT_MAX_PROFILE_LAYERS) ? AT_MODEL_NUM_LAYERS : AT_MAX_PROFILE_LAYERS;
        std::vector<uint32_t> lcyc(nprof, 0u);
        dev.read_l1(0, AT_LAYER_CYCLES_ADDR, lcyc.data(), nprof * 4u);
        static constexpr const char *kop_names[19] = {
            "LINEAR_FUSED", "NORM", "ROPE", "FLASH_ATTN", "GATED_ACT", "IM2COL", "CONCAT_C", "BMM",
            "POOL2D", "RESIZE", "GRID_SAMPLE", "GATHER", "ADARMS_NORM", "DRAM_SPILL", "DRAM_LOAD",
            "CONV2D_STREAM", "FOCUS_S2D", "SLICE", "TRANSPOSE"
        };
        const bool prof_detail = (std::getenv("AT_PROFILE_DETAIL") != nullptr);
        uint64_t by_kind[19] = {};
        uint32_t cnt_kind[19] = {};
        for (uint32_t l = 0u; l < nprof; ++l) {
            const uint32_t k = AT_MODEL_LAYERS[l].op_kind;
            if (k < 19u) { by_kind[k] += lcyc[l]; cnt_kind[k] += 1u; }
            if (nprof <= 32u || (prof_detail && l < 36u)) {
                const auto &ld = AT_MODEL_LAYERS[l];
                std::printf("  step %3u [%-13s M=%4u K=%5u N=%5u %2ux%-3u]: %8u cycles (%7.2f us @ 1.35 GHz)\n",
                            l, k < 19u ? kop_names[k] : "?", ld.m_logical, ld.k_logical, ld.n_logical,
                            ld.m_groups, ld.n_groups, lcyc[l], double(lcyc[l]) / 1350.0);
            }
        }
        if (nprof > 20u) {
            for (uint32_t k = 0u; k < 19u; ++k) {
                if (cnt_kind[k] > 0u) {
                    std::printf("  kind %-13s (%2u steps): %9llu cycles (%7.2f us @ 1.35 GHz)\n",
                                kop_names[k], cnt_kind[k],
                                static_cast<unsigned long long>(by_kind[k]), double(by_kind[k]) / 1350.0);
                }
            }
        }
    }

    if (do_check) {
        size_t bit_diffs = 0;
        double max_abs = 0.0;
        for (size_t i = 0; i < AT_MODEL_OUTPUT_ELEMS; ++i) {
            const uint32_t ga = std::bit_cast<uint32_t>(dev_out[i]);
            const uint32_t pa = std::bit_cast<uint32_t>(proxy_out[i]);
            if (ga != pa) {
                if (bit_diffs < 8) {
                    std::fprintf(stderr, "  DIFF[%zu]: dev=0x%08x (%.6f) vs proxy=0x%08x (%.6f)\n",
                                 i, ga, dev_out[i], pa, proxy_out[i]);
                }
                ++bit_diffs;
            }
            max_abs = std::max(max_abs, std::fabs(double(dev_out[i]) - double(proxy_out[i])));
        }
        std::printf("[Gate 2/3: Bit-Exact Check vs Proxy] bit_diffs=%zu max_abs=%.6e\n", bit_diffs, max_abs);
        if (bit_diffs > 0) {
            std::fprintf(stderr, "FAIL: %zu bit diffs between hardware/sim and device proxy\n", bit_diffs);
            return 1;
        }
    }

    if (!golden_path.empty()) {
        const auto golden = load_f32_bin(golden_path, AT_MODEL_OUTPUT_ELEMS);
        double max_abs = 0.0;
        for (size_t i = 0; i < golden.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(dev_out[i]) - double(golden[i])));
        }
        const double pcc = compute_pcc(dev_out, golden);
        std::printf("[End-to-End Device vs PyTorch FP32 Golden] PCC=%.6f max_abs_diff=%.6e\n", pcc, max_abs);
        if (pcc < pcc_min) {
            std::fprintf(stderr, "FAIL: End-to-end PCC %.6f < %.6f\n", pcc, pcc_min);
            return 1;
        }
    }

    if (bench_iters > 0u) {
        for (uint32_t w = 0u; w < 5u; ++w) {
            (void)run_once(30.0);
        }
        const auto wt0 = std::chrono::steady_clock::now();
        uint64_t sum_cyc = 0u;
        uint64_t min_cyc = ~uint64_t(0u);
        uint64_t max_cyc = 0u;
        std::vector<double> iter_us(bench_iters, 0.0);
        for (uint32_t it = 0u; it < bench_iters; ++it) {
            const auto it0 = std::chrono::steady_clock::now();
            const AuturboStatus bst = run_once(30.0);
            const auto it1 = std::chrono::steady_clock::now();
            iter_us[it] = std::chrono::duration<double, std::micro>(it1 - it0).count();
            const uint64_t bcyc = uint64_t(bst.total_cycles) | (uint64_t(bst.total_cycles_hi) << 32);
            sum_cyc += bcyc;
            if (bcyc < min_cyc) min_cyc = bcyc;
            if (bcyc > max_cyc) max_cyc = bcyc;
        }
        const auto wt1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
        const double wall_us = (total_ms * 1000.0) / double(bench_iters);
        std::sort(iter_us.begin(), iter_us.end());
        const double med_us = (bench_iters & 1u)
                                  ? iter_us[bench_iters / 2u]
                                  : (0.5 * (iter_us[bench_iters / 2u - 1u] + iter_us[bench_iters / 2u]));
        const double mean_cyc = double(sum_cyc) / double(bench_iters);
        std::printf("[Bench %u iters] device_cycles: mean=%.1f (%.2f us @ 1.35GHz) min=%llu max=%llu | "
                    "e2e_wall=%.2f us/infer (%.1f Hz) | e2e_median=%.2f us/infer (%.1f Hz)\n",
                    bench_iters, mean_cyc, mean_cyc / 1350.0,
                    static_cast<unsigned long long>(min_cyc), static_cast<unsigned long long>(max_cyc),
                    wall_us, 1e6 / wall_us, med_us, 1e6 / med_us);
    }

    dev.park();
    return 0;
}
'''
    return tpl.replace("__MODEL_NAME__", schedule.model_name)


def _run(cmd: List[str], cwd: Path, env: Dict[str, str] | None = None) -> str:
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def _bin_to_inc(bin_path: Path, inc_path: Path) -> None:
    data = bin_path.read_bytes()
    chunks = [", ".join(f"0x{b:02x}" for b in data[i : i + 16]) for i in range(0, len(data), 16)]
    inc_path.write_text(",\n".join(chunks) + "\n", encoding="utf-8")


def emit_and_build_p150(
    schedule: ATSchedule,
    params: Dict[str, np.ndarray],
    spec: TargetSpec,
    out_dir: Path,
) -> Dict[str, Path]:
    """Emit all 4 lockstep artifacts, compile RISC-V firmware, enforce Gate 0, build host binary."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rt_dir = ROOT / "runtime"
    tools_dir = ROOT / "tools"

    # Gate 0a: Programmable Blackhole 32-lane SFPU DAG codegen and interlock verification.
    sfpu_src_str, sfpu_host_h_str, sfpu_dispatch_h_str, custom_act_codes = compile_model_sfpu_library(schedule)
    sfpu_src = out_dir / "kernels_auturbo_gen.sfpu"
    sfpu_src.write_text(sfpu_src_str, encoding="utf-8")
    (out_dir / "sfpu_host_proxy_gen.h").write_text(sfpu_host_h_str, encoding="utf-8")
    (out_dir / "sfpu_custom_dispatch_gen.h").write_text(sfpu_dispatch_h_str, encoding="utf-8")

    sched_h = out_dir / "model_schedule_gen.h"
    sched_h.write_text(generate_schedule_header(schedule, spec, custom_act_codes, params=params), encoding="utf-8")

    ttimg_path = out_dir / f"{schedule.model_name}.ttimg"
    sha_hex = pack_weights_ttimg(schedule, params, spec, ttimg_path)

    main_cpp = out_dir / "auturbo_main.cpp"
    main_cpp.write_text(generate_host_runner_cpp(schedule), encoding="utf-8")

    sfpu_inc = out_dir / "kernels_auturbo_sfpu.inc"
    _run(
        ["python3", str(tools_dir / "sfpu.py"), str(sfpu_src), "-o", str(sfpu_inc)],
        cwd=out_dir,
    )

    # Gate 0b: Blackhole Design (A) read-race audit on BOTH BRISC (NoC0) and NCRISC (NoC0)
    readcheck_out = _run(
        [
            "python3",
            str(tools_dir / "check_reads.py"),
            str(rt_dir / "brisc_auturbo.cpp"),
            str(rt_dir / "read_sites_auturbo.md"),
        ],
        cwd=out_dir,
    )
    (out_dir / "brisc_auturbo.readcheck").write_text(readcheck_out, encoding="utf-8")
    nc_readcheck_out = _run(
        [
            "python3",
            str(tools_dir / "check_reads.py"),
            str(rt_dir / "ncrisc_auturbo.cpp"),
            str(rt_dir / "read_sites_ncrisc.md"),
        ],
        cwd=out_dir,
    )
    (out_dir / "ncrisc_auturbo.readcheck").write_text(nc_readcheck_out, encoding="utf-8")

    sfpi_root = Path(os.environ.get("SFPI_PATH", spec.toolchain["sfpi_default_path"]))
    sfpi_gxx = str(sfpi_root / "compiler/bin/riscv-tt-elf-g++")
    sfpi_objcopy = str(sfpi_root / "compiler/bin/riscv-tt-elf-objcopy")
    sfpi_objdump = str(sfpi_root / "compiler/bin/riscv-tt-elf-objdump")

    sfpi_opts = [
        "-O2", "-std=gnu++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
        "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics",
        "-ffreestanding", "-fno-builtin", "-ffp-contract=off", "-fno-math-errno",
        "-fno-tree-loop-distribute-patterns",
        f"-mcpu={spec.toolchain['mcpu']}",
        f"-march={spec.toolchain['march']}",
        f"-mabi={spec.toolchain['mabi']}",
        f"-I{out_dir}",
        f"-I{rt_dir}",
        f"-I{rt_dir / 'third_party'}",
    ]
    banned_re = re.compile("|".join(spec.hazards.banned_fp_instructions))

    brisc_elf = out_dir / "brisc_auturbo.elf"
    brisc_extra_opt = ["-Os"] if len({l.op_kind for l in schedule.layers}) >= 10 else []
    _run(
        [
            sfpi_gxx, *sfpi_opts, *brisc_extra_opt, "-Wstack-usage=5632", "-fcallgraph-info=su",
            "-nostdlib", f"-Wl,-T,{rt_dir / 'brisc.ld'}", "-Wl,--no-warn-rwx-segments",
            "-o", str(brisc_elf),
            str(rt_dir / "brisc_entry.S"), str(rt_dir / "brisc_auturbo.cpp"),
        ],
        cwd=out_dir,
    )

    tp_out = _run(["python3", str(tools_dir / "check_tp.py"), sfpi_objdump, str(brisc_elf)], cwd=out_dir)
    (out_dir / "brisc_auturbo.tpcheck").write_text(tp_out, encoding="utf-8")

    ci_file = out_dir / "brisc_auturbo.elf-brisc_auturbo.ci"
    stack_limit = str(spec.tile_processors["brisc_stack_limit_bytes"])
    stack_out = _run(
        ["python3", str(tools_dir / "check_stack.py"), str(ci_file), "brisc_main", stack_limit],
        cwd=out_dir,
    )
    (out_dir / "brisc_auturbo.stackcheck").write_text(stack_out, encoding="utf-8")

    dis = _run([sfpi_objdump, "-d", str(brisc_elf)], cwd=out_dir)
    if banned_re.search(dis):
        raise RuntimeError(f"Gate 0 FAIL: banned FP instruction found in {brisc_elf.name}")
    brisc_bin = out_dir / "brisc_auturbo.bin"
    _run([sfpi_objcopy, "-O", "binary", str(brisc_elf), str(brisc_bin)], cwd=out_dir)
    _bin_to_inc(brisc_bin, out_dir / "brisc_auturbo.inc")

    lay = spec.l1_layout_defaults
    ncrisc_elf = out_dir / "ncrisc_auturbo.elf"
    _run(
        [
            sfpi_gxx, *sfpi_opts, "-Os", "-Wstack-usage=4096", "-fcallgraph-info=su",
            "-nostdlib", f"-Wl,-T,{rt_dir / 'ncrisc.ld'}",
            f"-Wl,--defsym=ncrisc_base=0x{lay['ncrisc_fw_base']:x}",
            f"-Wl,--defsym=ncrisc_bytes=0x{lay['ncrisc_fw_bytes']:x}",
            "-Wl,--no-warn-rwx-segments",
            "-o", str(ncrisc_elf),
            str(rt_dir / "ncrisc_entry.S"), str(rt_dir / "ncrisc_auturbo.cpp"),
        ],
        cwd=out_dir,
    )
    nc_dis = _run([sfpi_objdump, "-d", str(ncrisc_elf)], cwd=out_dir)
    if banned_re.search(nc_dis):
        raise RuntimeError(f"Gate 0 FAIL: banned FP instruction found in {ncrisc_elf.name}")
    nc_ci = out_dir / "ncrisc_auturbo.elf-ncrisc_auturbo.ci"
    _run(["python3", str(tools_dir / "check_stack.py"), str(nc_ci), "ncrisc_main", stack_limit], cwd=out_dir)
    ncrisc_bin = out_dir / "ncrisc_auturbo.bin"
    _run([sfpi_objcopy, "-O", "binary", str(ncrisc_elf), str(ncrisc_bin)], cwd=out_dir)
    _bin_to_inc(ncrisc_bin, out_dir / "ncrisc_auturbo.inc")

    dual_readcheck_out = _run(
        [
            "python3",
            str(tools_dir / "check_reads.py"),
            "--dual-noc",
            "--objdump",
            sfpi_objdump,
            str(brisc_elf),
            str(ncrisc_elf),
        ],
        cwd=out_dir,
    )
    (out_dir / "dual_noc.readcheck").write_text(dual_readcheck_out, encoding="utf-8")

    has_tier3 = _schedule_has_tier3_act(schedule)
    tmap_tr = _tier3_tensor_map(schedule)
    trisc_op_mask = 0
    trisc_l1_op_mask = 0
    for l in schedule.layers:
        kcode = KOP_CODE[l.op_kind]
        trisc_op_mask |= 1 << kcode
        l_is_t3 = (
            has_tier3
            and (
                l.op_kind in ("CONV2D_STREAM", "FOCUS_S2D", "SLICE", "TRANSPOSE")
                or bool(getattr(l, "aux_in_dram", False))
                or any(_slot_dram_info(l, s, tmap_tr)[0] for s in ("in", "out", "src1", "src2", "res"))
            )
        )
        if not l_is_t3:
            trisc_l1_op_mask |= 1 << kcode
    trisc_specs = [
        (0, lay["trisc0_base"], lay["trisc0_bytes"]),
        (1, lay["trisc1_base"], lay["trisc1_bytes"]),
        (2, lay["trisc2_base"], lay["trisc2_bytes"]),
    ]
    trisc_bins: List[Path] = []
    for idx, base, nbytes in trisc_specs:
        elf = out_dir / f"trisc{idx}_auturbo.elf"
        _run(
            [
                sfpi_gxx, *sfpi_opts, "-Os", f"-DTT_TRISC_INDEX={idx}u",
                f"-DAT_MODEL_HAS_TIER3_ACT={1 if has_tier3 else 0}u",
                f"-DAT_TRISC_OP_MASK=0x{trisc_op_mask:x}u",
                f"-DAT_TRISC_L1_OP_MASK=0x{trisc_l1_op_mask:x}u",
                "-nostdlib", f"-Wl,-T,{rt_dir / 'trisc.ld'}",
                f"-Wl,--defsym=trisc_base=0x{base:x}",
                f"-Wl,--defsym=trisc_bytes=0x{nbytes:x}",
                "-Wl,--no-warn-rwx-segments",
                "-o", str(elf),
                str(rt_dir / "trisc_entry.S"), str(rt_dir / "trisc_auturbo.cpp"),
            ],
            cwd=out_dir,
        )
        t_dis = _run([sfpi_objdump, "-d", str(elf)], cwd=out_dir)
        if banned_re.search(t_dis):
            raise RuntimeError(f"Gate 0 FAIL: banned FP instruction found in {elf.name}")
        t_bin = out_dir / f"trisc{idx}_auturbo.bin"
        _run([sfpi_objcopy, "-O", "binary", str(elf), str(t_bin)], cwd=out_dir)
        _bin_to_inc(t_bin, out_dir / f"trisc{idx}_auturbo.inc")
        trisc_bins.append(t_bin)

    cxx = os.environ.get("CXX", "g++")
    host_bin = out_dir / "auturbo_run"
    _run(
        [
            cxx, "-O3", "-fopenmp", "-std=gnu++20", "-ffp-contract=off", "-march=x86-64-v3",
            "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-psabi",
            f"-I{out_dir}", f"-I{rt_dir}", f"-I{rt_dir / 'third_party'}",
            str(main_cpp),
            str(rt_dir / "auturbo_device.cpp"),
            str(rt_dir / "third_party/tt_matvec.cpp"),
            str(rt_dir / "third_party/q4_math_host.cpp"),
            "-lpthread", "-ldl", "-lm",
            "-o", str(host_bin),
        ],
        cwd=out_dir,
    )

    has_dram = any(l.op_kind in ("LINEAR_FUSED", "CONV2D_STREAM") and not l.l1_pinned for l in schedule.layers)
    has_dram_ext = any(l.op_kind in ("DRAM_SPILL", "DRAM_LOAD") for l in schedule.layers)
    noc_mode = "noc0-fifo16" if (not has_dram and not has_dram_ext and not has_tier3) else "dual-noc"
    print(
        f"[AT-Emit + Gate 0 PASS] target={spec.target_id} model={schedule.model_name} noc={noc_mode}\n"
        f"  firmware: brisc={brisc_bin.stat().st_size}B ncrisc={ncrisc_bin.stat().st_size}B "
        f"trisc0={trisc_bins[0].stat().st_size}B trisc1={trisc_bins[1].stat().st_size}B trisc2={trisc_bins[2].stat().st_size}B\n"
        f"  gates:    sfpu=0 hazards | check_reads=0 unguarded (BRISC+NCRISC+dual-noc ELF) | check_tp=OK | {stack_out.strip()} | banned_fp=0\n"
        f"  weights:  {ttimg_path.name} ({ttimg_path.stat().st_size} B, sha256={sha_hex[:16]}...)\n"
        f"  binary:   {host_bin}"
    )

    return {
        "schedule_h": sched_h,
        "ttimg": ttimg_path,
        "host_bin": host_bin,
        "brisc_bin": brisc_bin,
    }
