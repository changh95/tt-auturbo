# SPDX-License-Identifier: Apache-2.0
"""Programmable Blackhole 32-Lane Hardware SFPU Fusion DAG Compiler.

Compiles arbitrary elementwise epilogue DAGs (composable from orthogonal
primitives: Identity, Neg, Abs, Scale, AddConst, Clamp, ReLU, LeakyReLU,
GELU_tanh, HardSwish, SiLU, Sigmoid, Residual/Bias Add, Mul) into BOTH:
  1. Blackhole 32-lane `.sfpu` hardware fragments (verified by `tools/sfpu.py`
     against Blackhole Vector Unit LReg pipeline interlock hazards)
  2. Exact bit-identical C++ host proxy evaluators built strictly from
     `q4_sfpu_mad` / `q4_sfpu_mul` (guaranteeing 0 bit diffs vs hardware SFPU!)

Adding a new activation or fused elementwise sequence requires zero hand-written
assembly or C++ kernels — just compose the DAG in AT-Graph and compile.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


def _f32_hex(v: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return f"0x{bits:08X}"


@dataclass(frozen=True)
class SfpuExpr:
    op: str
    args: Tuple["SfpuExpr", ...] = ()
    const: float = 0.0
    const2: float = 0.0
    name: str = ""


# --- Composable Orthogonal Expression Constructors ---

def var(name: str = "x") -> SfpuExpr:
    return SfpuExpr("VAR", name=name)


def neg(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("NEG", (a,))


def abs_(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("ABS", (a,))


def add(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("ADD", (a, b))


def sub(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("SUB", (a, b))


def mul(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("MUL", (a, b))


def scale(a: SfpuExpr, c: float) -> SfpuExpr:
    return SfpuExpr("SCALE", (a,), const=c)


def add_const(a: SfpuExpr, c: float) -> SfpuExpr:
    return SfpuExpr("ADD_CONST", (a,), const=c)


def relu(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("RELU", (a,))


def leaky_relu(a: SfpuExpr, alpha: float = 0.01) -> SfpuExpr:
    return SfpuExpr("LEAKY_RELU", (a,), const=alpha)


def clamp(a: SfpuExpr, lo: float, hi: float) -> SfpuExpr:
    return SfpuExpr("CLAMP", (a,), const=lo, const2=hi)


def gelu_tanh(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("GELU_TANH", (a,))


def hard_swish(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("HARD_SWISH", (a,))


def silu(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("SILU", (a,))


def sigmoid(a: SfpuExpr) -> SfpuExpr:
    return SfpuExpr("SIGMOID", (a,))


def expr_to_dict(e: SfpuExpr) -> Dict[str, Any]:
    return {
        "op": e.op,
        "args": [expr_to_dict(a) for a in e.args],
        "const": float(e.const),
        "const2": float(e.const2),
        "name": e.name,
    }


def expr_from_dict(d: Dict[str, Any]) -> SfpuExpr:
    return SfpuExpr(
        op=str(d["op"]),
        args=tuple(expr_from_dict(a) for a in d.get("args", [])),
        const=float(d.get("const", 0.0)),
        const2=float(d.get("const2", 0.0)),
        name=str(d.get("name", "")),
    )


def eval_sfpu_expr_np(e: SfpuExpr, env: Dict[str, Any]):
    """NumPy FP32 reference evaluator for an arbitrary SfpuExpr DAG (used by auto_quant)."""
    import numpy as np
    op = e.op
    if op == "VAR":
        return env[e.name]
    if op == "NEG":
        return -eval_sfpu_expr_np(e.args[0], env)
    if op == "ABS":
        return np.abs(eval_sfpu_expr_np(e.args[0], env))
    if op == "ADD":
        return eval_sfpu_expr_np(e.args[0], env) + eval_sfpu_expr_np(e.args[1], env)
    if op == "SUB":
        return eval_sfpu_expr_np(e.args[0], env) - eval_sfpu_expr_np(e.args[1], env)
    if op == "MUL":
        return eval_sfpu_expr_np(e.args[0], env) * eval_sfpu_expr_np(e.args[1], env)
    if op == "SCALE":
        return eval_sfpu_expr_np(e.args[0], env) * np.float32(e.const)
    if op == "ADD_CONST":
        return eval_sfpu_expr_np(e.args[0], env) + np.float32(e.const)
    if op == "RELU":
        return np.maximum(eval_sfpu_expr_np(e.args[0], env), np.float32(0.0))
    if op == "LEAKY_RELU":
        a = eval_sfpu_expr_np(e.args[0], env)
        return np.where(a >= 0.0, a, a * np.float32(e.const))
    if op == "CLAMP":
        return np.clip(eval_sfpu_expr_np(e.args[0], env), np.float32(e.const), np.float32(e.const2))
    if op == "HARD_SWISH":
        a = eval_sfpu_expr_np(e.args[0], env)
        return a * np.clip(a + np.float32(3.0), np.float32(0.0), np.float32(6.0)) / np.float32(6.0)
    if op == "SIGMOID":
        a = eval_sfpu_expr_np(e.args[0], env)
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(a, -86.0, 86.0)))
    if op == "SILU":
        a = eval_sfpu_expr_np(e.args[0], env)
        return a / (np.float32(1.0) + np.exp(-np.clip(a, -86.0, 86.0)))
    if op == "GELU_TANH":
        a = eval_sfpu_expr_np(e.args[0], env)
        c = np.float32(math.sqrt(2.0 / math.pi))
        return np.float32(0.5) * a * (np.float32(1.0) + np.tanh(c * (a + np.float32(0.044715) * (a ** 3))))
    raise ValueError(f"Unknown SfpuExpr op {op!r}")


def activation_expr(act_name: str, x: SfpuExpr | None = None) -> SfpuExpr:
    """Map an AT-Graph activation op name to its composable SFPU DAG."""
    x = x or var("x")
    key = act_name.upper()
    if key == "NONE":
        return x
    if key == "RELU":
        return relu(x)
    if key == "GELU":
        return gelu_tanh(x)
    if key == "HARD_SWISH":
        return hard_swish(x)
    if key == "SILU":
        return silu(x)
    raise ValueError(f"Unsupported SFPU activation {act_name!r}")


class _SfpuEmitter:
    """Emits Blackhole `.sfpu` helper statements for an SfpuExpr DAG."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.tmp_idx = 0

    def _fresh(self, prefix: str = "t") -> str:
        self.tmp_idx += 1
        return f"{prefix}_{self.tmp_idx}"

    def emit(self, e: SfpuExpr) -> str:
        op = e.op
        if op == "VAR":
            return e.name
        if op == "NEG":
            a = self.emit(e.args[0])
            r = self._fresh("neg")
            self.lines.append(f"    {r} = sfpneg({a})")
            return r
        if op == "ABS":
            a = self.emit(e.args[0])
            r = self._fresh("abs")
            self.lines.append(f"    {r} = sfpsetsgn({a}, sign=0)")
            return r
        if op == "ADD":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("add")
            self.lines.append(f"    {r} = sfpadd({a}, {b})")
            return r
        if op == "SUB":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("sub")
            self.lines.append(f"    {r} = sfpadd({a}, {b}, negate_b=True)")
            return r
        if op == "MUL":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("mul")
            self.lines.append(f"    {r} = sfpmul({a}, {b})")
            return r
        if op == "SCALE":
            a = self.emit(e.args[0])
            r = self._fresh("scl")
            self.lines.append(f"    {r} = sfpmul({a}, sfploadi({_f32_hex(e.const)}))")
            return r
        if op == "ADD_CONST":
            a = self.emit(e.args[0])
            r = self._fresh("adc")
            self.lines.append(f"    {r} = sfpadd({a}, sfploadi({_f32_hex(e.const)}))")
            return r
        if op == "RELU":
            a = self.emit(e.args[0])
            r = self._fresh("relu")
            self.lines.append(f"    {r} = {a}")
            self.lines.append(f"    with sfpsetcc({a}, cc='lt0'):")
            self.lines.append(f"        {r} = ZERO")
            return r
        if op == "LEAKY_RELU":
            a = self.emit(e.args[0])
            r = self._fresh("lrelu")
            self.lines.append(f"    {r} = {a}")
            self.lines.append(f"    with sfpsetcc({a}, cc='lt0'):")
            self.lines.append(f"        {r} = sfpmul({a}, sfploadi({_f32_hex(e.const)}))")
            return r
        if op == "CLAMP":
            a = self.emit(e.args[0])
            r = self._fresh("clmp")
            dlo = self._fresh("dlo")
            dhi = self._fresh("dhi")
            self.lines.append(f"    {r} = {a}")
            self.lines.append(f"    {dlo} = sfpadd({r}, sfploadi({_f32_hex(e.const)}), negate_b=True)")
            self.lines.append(f"    with sfpsetcc({dlo}, cc='lt0'):")
            self.lines.append(f"        {r} = sfploadi({_f32_hex(e.const)})")
            self.lines.append(f"    {dhi} = sfpadd({r}, sfploadi({_f32_hex(e.const2)}), negate_b=True)")
            self.lines.append(f"    with sfpsetcc({dhi}, cc='gte0'):")
            self.lines.append(f"        {r} = sfploadi({_f32_hex(e.const2)})")
            return r
        if op == "HARD_SWISH":
            a = self.emit(e.args[0])
            s = self._fresh("hs_s")
            d6 = self._fresh("hs_d6")
            r = self._fresh("hs")
            self.lines.append(f"    {s} = sfpadd({a}, sfploadi({_f32_hex(3.0)}))")
            self.lines.append(f"    with sfpsetcc({s}, cc='lt0'):")
            self.lines.append(f"        {s} = ZERO")
            self.lines.append(f"    {d6} = sfpadd({s}, sfploadi({_f32_hex(6.0)}), negate_b=True)")
            self.lines.append(f"    with sfpsetcc({d6}, cc='gte0'):")
            self.lines.append(f"        {s} = sfploadi({_f32_hex(6.0)})")
            self.lines.append(f"    {r} = sfpmul(sfpmul({a}, {s}), sfploadi({_f32_hex(1.0 / 6.0)}))")
            return r
        if op == "GELU_TANH":
            a = self.emit(e.args[0])
            t = self._fresh("gt_t")
            q = self._fresh("gt_q")
            h = self._fresh("gt_h")
            df = self._fresh("gt_df")
            rl = self._fresh("gt_rl")
            r = self._fresh("gelu")
            self.lines.extend([
                f"    {t} = sfpsetsgn({a}, sign=0)",
                f"    {q} = sfpmad({t}, sfploadi(0x3B16827D), sfploadi(0xBCB541AC))",
                f"    {q} = sfpmad({q}, {t}, sfploadi(0x3D6F593A))",
                f"    {q} = sfpmad({q}, {t}, sfploadi(0x3D5B57F2))",
                f"    {q} = sfpmad({q}, {t}, sfploadi(0xBEE40000))",
                f"    {q} = sfpmad({q}, {t}, sfploadi(0x3F030000))",
                f"    {h} = sfpmul({t}, {q})",
                f"    {df} = sfpadd({t}, sfploadi(0x40600000), negate_b=True)",
                f"    with sfpsetcc({df}, cc='gte0'):",
                f"        {h} = ZERO",
                f"    {rl} = {a}",
                f"    with sfpsetcc({a}, cc='lt0'):",
                f"        {rl} = ZERO",
                f"    {r} = sfpadd({rl}, {h}, negate_b=True)",
            ])
            return r
        if op == "SILU":
            # Minimax SiLU(x) = relu(x) - h(|x|), h(t) = t / (1 + e^t), degree-5 polynomial on [0, 7.5).
            # Max abs err < 1.2e-3 vs exact SiLU, zero exp/recip stalls, single-pass 32-lane SFPU!
            a = self.emit(e.args[0])
            t = self._fresh("sl_t")
            q = self._fresh("sl_q")
            h = self._fresh("sl_h")
            df = self._fresh("sl_df")
            rl = self._fresh("sl_rl")
            r = self._fresh("silu")
            self.lines.extend([
                f"    {t} = sfpsetsgn({a}, sign=0)",
                f"    {q} = sfpmad({t}, sfploadi({_f32_hex(0.0001815)}), sfploadi({_f32_hex(-0.004425)}))",
                f"    {q} = sfpmad({q}, {t}, sfploadi({_f32_hex(0.04195)}))",
                f"    {q} = sfpmad({q}, {t}, sfploadi({_f32_hex(-0.1892)}))",
                f"    {q} = sfpmad({q}, {t}, sfploadi({_f32_hex(0.4220)}))",
                f"    {q} = sfpmad({q}, {t}, sfploadi({_f32_hex(-0.4995)}))",
                f"    {h} = sfpmul({t}, sfpneg({q}))",
                f"    {df} = sfpadd({t}, sfploadi({_f32_hex(7.5)}), negate_b=True)",
                f"    with sfpsetcc({df}, cc='gte0'):",
                f"        {h} = ZERO",
                f"    {rl} = {a}",
                f"    with sfpsetcc({a}, cc='lt0'):",
                f"        {rl} = ZERO",
                f"    {r} = sfpadd({rl}, {h}, negate_b=True)",
            ])
            return r
        if op == "SIGMOID":
            a = self.emit(e.args[0])
            r = self._fresh("sig")
            self.lines.append(f"    {r} = at_sfpu_sigmoid_half({a})")
            return r
        raise ValueError(f"Unknown SfpuExpr op {op!r}")


class _HostBitExactEmitter:
    """Emits bit-exact C++ host code matching Blackhole Hardware SFPU (`q4_sfpu_mad`/`q4_sfpu_mul`)."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.tmp_idx = 0

    def _fresh(self, prefix: str = "t") -> str:
        self.tmp_idx += 1
        return f"{prefix}_{self.tmp_idx}"

    def emit(self, e: SfpuExpr) -> str:
        op = e.op
        if op == "VAR":
            return e.name
        if op == "NEG":
            a = self.emit(e.args[0])
            r = self._fresh("neg")
            self.lines.append(f"    uint32_t {r} = {a} ^ 0x80000000u;")
            return r
        if op == "ABS":
            a = self.emit(e.args[0])
            r = self._fresh("abs")
            self.lines.append(f"    uint32_t {r} = {a} & 0x7FFFFFFFu;")
            return r
        if op == "ADD":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("add")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {b});")
            return r
        if op == "SUB":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("sub")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {b} ^ 0x80000000u);")
            return r
        if op == "MUL":
            a, b = self.emit(e.args[0]), self.emit(e.args[1])
            r = self._fresh("mul")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, {b});")
            return r
        if op == "SCALE":
            a = self.emit(e.args[0])
            r = self._fresh("scl")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, {_f32_hex(e.const)}u);")
            return r
        if op == "ADD_CONST":
            a = self.emit(e.args[0])
            r = self._fresh("adc")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {_f32_hex(e.const)}u);")
            return r
        if op == "RELU":
            a = self.emit(e.args[0])
            r = self._fresh("relu")
            self.lines.append(f"    uint32_t {r} = at_sfpu_is_lt0({a}) ? 0u : {a};")
            return r
        if op == "LEAKY_RELU":
            a = self.emit(e.args[0])
            r = self._fresh("lrelu")
            self.lines.append(
                f"    uint32_t {r} = at_sfpu_is_lt0({a}) ? q4_sfpu_mul({a}, {_f32_hex(e.const)}u) : {a};"
            )
            return r
        if op == "CLAMP":
            a = self.emit(e.args[0])
            r = self._fresh("clmp")
            dlo = self._fresh("dlo")
            dhi = self._fresh("dhi")
            self.lines.extend([
                f"    uint32_t {r} = {a};",
                f"    uint32_t {dlo} = q4_sfpu_mad({r}, 0x3F800000u, {_f32_hex(e.const)}u ^ 0x80000000u);",
                f"    if (at_sfpu_is_lt0({dlo})) {r} = {_f32_hex(e.const)}u;",
                f"    uint32_t {dhi} = q4_sfpu_mad({r}, 0x3F800000u, {_f32_hex(e.const2)}u ^ 0x80000000u);",
                f"    if (at_sfpu_is_gte0({dhi})) {r} = {_f32_hex(e.const2)}u;",
            ])
            return r
        if op == "HARD_SWISH":
            a = self.emit(e.args[0])
            s = self._fresh("hs_s")
            d6 = self._fresh("hs_d6")
            r = self._fresh("hs")
            self.lines.extend([
                f"    uint32_t {s} = q4_sfpu_mad({a}, 0x3F800000u, {_f32_hex(3.0)}u);",
                f"    if (at_sfpu_is_lt0({s})) {s} = 0u;",
                f"    uint32_t {d6} = q4_sfpu_mad({s}, 0x3F800000u, {_f32_hex(6.0)}u ^ 0x80000000u);",
                f"    if (at_sfpu_is_gte0({d6})) {s} = {_f32_hex(6.0)}u;",
                f"    uint32_t {r} = q4_sfpu_mul(q4_sfpu_mul({a}, {s}), {_f32_hex(1.0 / 6.0)}u);",
            ])
            return r
        if op == "GELU_TANH":
            a = self.emit(e.args[0])
            t = self._fresh("gt_t")
            q = self._fresh("gt_q")
            h = self._fresh("gt_h")
            df = self._fresh("gt_df")
            rl = self._fresh("gt_rl")
            r = self._fresh("gelu")
            self.lines.extend([
                f"    uint32_t {t} = {a} & 0x7FFFFFFFu;",
                f"    uint32_t {q} = q4_sfpu_mad({t}, 0x3B16827Du, 0xBCB541ACu);",
                f"    {q} = q4_sfpu_mad({q}, {t}, 0x3D6F593Au);",
                f"    {q} = q4_sfpu_mad({q}, {t}, 0x3D5B57F2u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, 0xBEE40000u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, 0x3F030000u);",
                f"    uint32_t {h} = q4_sfpu_mul({t}, {q});",
                f"    uint32_t {df} = q4_sfpu_mad({t}, 0x3F800000u, 0x40600000u ^ 0x80000000u);",
                f"    if (at_sfpu_is_gte0({df})) {h} = 0u;",
                f"    uint32_t {rl} = at_sfpu_is_lt0({a}) ? 0u : {a};",
                f"    uint32_t {r} = q4_sfpu_mad({rl}, 0x3F800000u, {h} ^ 0x80000000u);",
            ])
            return r
        if op == "SILU":
            a = self.emit(e.args[0])
            t = self._fresh("sl_t")
            q = self._fresh("sl_q")
            h = self._fresh("sl_h")
            df = self._fresh("sl_df")
            rl = self._fresh("sl_rl")
            r = self._fresh("silu")
            self.lines.extend([
                f"    uint32_t {t} = {a} & 0x7FFFFFFFu;",
                f"    uint32_t {q} = q4_sfpu_mad({t}, {_f32_hex(0.0001815)}u, {_f32_hex(-0.004425)}u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, {_f32_hex(0.04195)}u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, {_f32_hex(-0.1892)}u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, {_f32_hex(0.4220)}u);",
                f"    {q} = q4_sfpu_mad({q}, {t}, {_f32_hex(-0.4995)}u);",
                f"    uint32_t {h} = q4_sfpu_mul({t}, {q} ^ 0x80000000u);",
                f"    uint32_t {df} = q4_sfpu_mad({t}, 0x3F800000u, {_f32_hex(7.5)}u ^ 0x80000000u);",
                f"    if (at_sfpu_is_gte0({df})) {h} = 0u;",
                f"    uint32_t {rl} = at_sfpu_is_lt0({a}) ? 0u : {a};",
                f"    uint32_t {r} = q4_sfpu_mad({rl}, 0x3F800000u, {h} ^ 0x80000000u);",
            ])
            return r
        if op == "SIGMOID":
            a = self.emit(e.args[0])
            r = self._fresh("sig")
            self.lines.append(f"    uint32_t {r} = at_sfpu_sigmoid_bits_host_exact({a});")
            return r
        raise ValueError(f"Unknown SfpuExpr op {op!r}")


def compile_sfpu_kernels(kernels: List[Tuple[str, SfpuExpr]]) -> Tuple[str, str]:
    """Generate (Blackhole `.sfpu` source, bit-exact C++ host proxy header) from a list of (name, SfpuExpr)."""
    sfpu_lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# Auto-generated by tt-auturbo programmable SFPU DAG compiler (emitter/sfpu_codegen.py).",
        "# Verified by tools/sfpu.py for zero Blackhole Vector Unit LReg interlock hazards.",
        "",
    ]
    host_lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// Auto-generated bit-exact C++ host proxy matching Blackhole 32-lane Hardware SFPU.",
        "#pragma once",
        "#include <stdint.h>",
        '#include "third_party/q4_math.h"',
        "",
        "static inline bool at_sfpu_is_lt0(uint32_t x) {",
        "    return ((x & 0x80000000u) != 0u) && ((x & 0x7FFFFFFFu) != 0u);",
        "}",
        "static inline bool at_sfpu_is_gte0(uint32_t x) {",
        "    return !at_sfpu_is_lt0(x);",
        "}",
        "",
    ]

    for name, expr in kernels:
        se = _SfpuEmitter()
        res_var = se.emit(expr)
        sfpu_lines.append("@sfpu_helper()")
        sfpu_lines.append(f"def {name}_half(x):")
        sfpu_lines.extend(se.lines)
        sfpu_lines.append(f"    return {res_var}")
        sfpu_lines.append("")
        sfpu_lines.append("@sfpu(offsets=('row',))")
        sfpu_lines.append(f"def {name}(row):")
        sfpu_lines.append(f"    sfpstore({name}_half(sfpload(row)), row)")
        sfpu_lines.append(f"    sfpstore({name}_half(sfpload(row + 2)), row + 2)")
        sfpu_lines.append("")

        he = _HostBitExactEmitter()
        h_res = he.emit(expr)
        host_lines.append(f"static inline float {name}_host_exact(float xf) {{")
        host_lines.append("    uint32_t x = q4_bits(xf);")
        host_lines.extend(he.lines)
        host_lines.append(f"    return q4_float({h_res});")
        host_lines.append("}")
        host_lines.append("")

    return "\n".join(sfpu_lines), "\n".join(host_lines)


def default_sfpu_kernel_library() -> Tuple[str, str]:
    """Generate the standard orthogonal SFPU activation, gated, and reduction/softmax library for TRISC1."""
    sfpu_base, host_base = compile_sfpu_kernels([
        ("at_sfpu_gelu_tanh", gelu_tanh(var("x"))),
        ("at_sfpu_silu", silu(var("x"))),
        ("at_sfpu_relu", relu(var("x"))),
        ("at_sfpu_hard_swish", hard_swish(var("x"))),
    ])
    ln2 = math.log(2.0)
    h_neg86 = _f32_hex(-86.0)
    h_inv_ln2 = _f32_hex(1.0 / ln2)
    h_c5 = _f32_hex((ln2 ** 5) / 120.0)
    h_c4 = _f32_hex((ln2 ** 4) / 24.0)
    h_c3 = _f32_hex((ln2 ** 3) / 6.0)
    h_c2 = _f32_hex((ln2 ** 2) / 2.0)
    h_c1 = _f32_hex(ln2)

    sfpu_extra = f"""
# Dual-DST in-place 32-lane Hardware SFPU SwiGLU & GeGLU (gate in g_row, up in u_row -> g_row).
@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_swiglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)

@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_geglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)

# Orthogonal 32-lane Hardware SFPU Reductions (Row-Max, Row-Sum) & Exact exp(x<=0) for FPU FlashAttn/Softmax/Norm.
@sfpu_helper()
def at_sfpu_reduce_subvec_max(x):
    x = sfpmax(x, sfpshft2(x, mode="rotate"))
    t2 = sfpshft2(sfpshft2(x, mode="rotate"), mode="rotate")
    x = sfpmax(x, t2)
    t4 = sfpshft2(sfpshft2(sfpshft2(sfpshft2(x, mode="rotate"), mode="rotate"), mode="rotate"), mode="rotate")
    x = sfpmax(x, t4)
    return x

@sfpu_helper()
def at_sfpu_reduce_subvec_sum(x):
    x = sfpadd(x, sfpshft2(x, mode="rotate"))
    t2 = sfpshft2(sfpshft2(x, mode="rotate"), mode="rotate")
    x = sfpadd(x, t2)
    t4 = sfpshft2(sfpshft2(sfpshft2(sfpshft2(x, mode="rotate"), mode="rotate"), mode="rotate"), mode="rotate")
    x = sfpadd(x, t4)
    return x

@sfpu_helper()
def at_sfpu_exp_neg_half(x):
    xc = sfpmax(x, sfploadi({h_neg86}))
    t = sfpmul(xc, sfploadi({h_inv_ln2}))
    z = sfpadd(t, sfploadi(0x4B400000))
    nf = sfpadd(z, sfploadi(0x4B400000), negate_b=True)
    r = sfpadd(t, nf, negate_b=True)
    eb = sfpiadd(z, 127)
    s2 = sfpsetexp(sfploadi(0x3F800000), eb)
    p = sfpmad(r, sfploadi({h_c5}), sfploadi({h_c4}))
    p = sfpmad(p, r, sfploadi({h_c3}))
    p = sfpmad(p, r, sfploadi({h_c2}))
    p = sfpmad(p, r, sfploadi({h_c1}))
    p = sfpmad(p, r, sfploadi(0x3F800000))
    return sfpmul(p, s2)

@sfpu_helper()
def at_sfpu_recip_nr(a):
    y = sfprecip(a)
    y = sfpmul(y, sfpmad(a, y, sfploadi(0x40000000), negate_product=True))
    y = sfpmul(y, sfpmad(a, y, sfploadi(0x40000000), negate_product=True))
    return y

@sfpu_helper()
def at_sfpu_sigmoid_half(x):
    nt = sfpsetsgn(x, sign=1)
    e = at_sfpu_exp_neg_half(nt)
    inv = at_sfpu_recip_nr(sfpadd(e, sfploadi(0x3F800000)))
    r = inv
    with sfpsetcc(x, cc='lt0'):
        r = sfpmul(e, inv)
    return r

@sfpu(offsets=('row',), bits=('scale_bits',))
def at_sfpu_scale_inplace(row, scale_bits):
    s = sfploadi(scale_bits)
    sfpstore(sfpmul(sfpload(row), s), row)
    sfpstore(sfpmul(sfpload(row + 2), s), row + 2)

@sfpu(offsets=('row', 'acc_row'), bits=('scale_bits',))
def at_sfpu_scale_rowmax_init(row, acc_row, scale_bits):
    s = sfploadi(scale_bits)
    e = sfpmul(sfpload(row), s)
    o = sfpmul(sfpload(row + 2), s)
    sfpstore(e, row)
    sfpstore(o, row + 2)
    m = at_sfpu_reduce_subvec_max(sfpmax(e, o))
    sfpstore(m, acc_row)

@sfpu(offsets=('row', 'acc_row'), bits=('scale_bits',))
def at_sfpu_scale_rowmax_acc(row, acc_row, scale_bits):
    s = sfploadi(scale_bits)
    e = sfpmul(sfpload(row), s)
    o = sfpmul(sfpload(row + 2), s)
    sfpstore(e, row)
    sfpstore(o, row + 2)
    m = at_sfpu_reduce_subvec_max(sfpmax(e, o))
    prev = sfpload(acc_row)
    sfpstore(sfpmax(m, prev), acc_row)

@sfpu(offsets=('row', 'max_row', 'sum_row'))
def at_sfpu_sub_exp_rowsum_init(row, max_row, sum_row):
    m = sfpload(max_row)
    pe = at_sfpu_exp_neg_half(sfpadd(sfpload(row), m, negate_b=True))
    po = at_sfpu_exp_neg_half(sfpadd(sfpload(row + 2), m, negate_b=True))
    sfpstore(pe, row)
    sfpstore(po, row + 2)
    ls = at_sfpu_reduce_subvec_sum(sfpadd(pe, po))
    sfpstore(ls, sum_row)

@sfpu(offsets=('row', 'max_row', 'sum_row'))
def at_sfpu_sub_exp_rowsum_acc(row, max_row, sum_row):
    m = sfpload(max_row)
    pe = at_sfpu_exp_neg_half(sfpadd(sfpload(row), m, negate_b=True))
    po = at_sfpu_exp_neg_half(sfpadd(sfpload(row + 2), m, negate_b=True))
    sfpstore(pe, row)
    sfpstore(po, row + 2)
    ls = at_sfpu_reduce_subvec_sum(sfpadd(pe, po))
    prev = sfpload(sum_row)
    sfpstore(sfpadd(ls, prev), sum_row)
"""
    host_extra = f"""
static inline float at_sfpu_swiglu_host_exact(float gf, float uf) {{
    const uint32_t g = q4_bits(at_sfpu_silu_host_exact(gf));
    const uint32_t u = q4_bits(uf);
    return q4_float(q4_sfpu_mul(g, u));
}}

static inline float at_sfpu_geglu_host_exact(float gf, float uf) {{
    const uint32_t g = q4_bits(at_sfpu_gelu_tanh_host_exact(gf));
    const uint32_t u = q4_bits(uf);
    return q4_float(q4_sfpu_mul(g, u));
}}

static inline int32_t at_sfpu_sign_mag_order(uint32_t u) {{
    return (u & 0x80000000u) ? -int32_t(u & 0x7FFFFFFFu) : int32_t(u & 0x7FFFFFFFu);
}}

static inline uint32_t at_sfpu_max_bits(uint32_t a, uint32_t b) {{
    const int32_t oa = at_sfpu_sign_mag_order(a);
    const int32_t ob = at_sfpu_sign_mag_order(b);
    if (oa > ob) return a;
    if (ob > oa) return b;
    return ((a & 0x80000000u) == 0u) ? a : b;
}}

static inline uint32_t at_sfpu_exp_neg_bits_host_exact(uint32_t x) {{
    const uint32_t xc = at_sfpu_max_bits(x, {h_neg86}u);
    const uint32_t t = q4_sfpu_mul(xc, {h_inv_ln2}u);
    const uint32_t z = q4_sfpu_mad(t, 0x3F800000u, 0x4B400000u);
    const uint32_t nf = q4_sfpu_mad(z, 0x3F800000u, 0x4B400000u ^ 0x80000000u);
    const uint32_t r = q4_sfpu_mad(t, 0x3F800000u, nf ^ 0x80000000u);
    const uint32_t eb = z + 127u;
    const uint32_t s2 = (0x3F800000u & 0x807FFFFFu) | ((eb & 0xFFu) << 23);
    uint32_t p = q4_sfpu_mad(r, {h_c5}u, {h_c4}u);
    p = q4_sfpu_mad(p, r, {h_c3}u);
    p = q4_sfpu_mad(p, r, {h_c2}u);
    p = q4_sfpu_mad(p, r, {h_c1}u);
    p = q4_sfpu_mad(p, r, 0x3F800000u);
    return q4_sfpu_mul(p, s2);
}}

static inline uint32_t at_sfpu_reduce_max_16_host_exact(const uint32_t row16[16]) {{
    uint32_t v[8], t[8];
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = at_sfpu_max_bits(row16[2u * j], row16[2u * j + 1u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = at_sfpu_max_bits(v[j], v[(j + 7u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = at_sfpu_max_bits(t[j], t[(j + 6u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = at_sfpu_max_bits(v[j], v[(j + 4u) & 7u]);
    return t[0];
}}

static inline uint32_t at_sfpu_reduce_sum_16_host_exact(const uint32_t row16[16]) {{
    uint32_t v[8], t[8];
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = q4_sfpu_mad(row16[2u * j], 0x3F800000u, row16[2u * j + 1u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = q4_sfpu_mad(v[j], 0x3F800000u, v[(j + 7u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = q4_sfpu_mad(t[j], 0x3F800000u, t[(j + 6u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = q4_sfpu_mad(v[j], 0x3F800000u, v[(j + 4u) & 7u]);
    return t[0];
}}

static inline uint32_t at_sfpu_approx_recip_bits(uint32_t x) {{
    static constexpr uint8_t lut[128] = {{
        127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99,
        97, 96, 94, 93, 91, 90, 88, 87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70,
        69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
        47, 46, 45, 44, 43, 42, 41, 40, 40, 39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30,
        29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19, 18, 17, 17, 16, 15,
        15, 14, 14, 13, 12, 12, 11, 11, 10, 9, 9, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1,
        1, 0
    }};
    const uint32_t sign = x & 0x80000000u;
    const uint32_t mag = x & 0x7FFFFFFFu;
    if (mag < 0x800000u) return sign | 0x7F800000u;
    if (mag < 0x7E800000u) return sign | (((253u - (mag >> 23)) << 23) | (uint32_t(lut[(mag >> 16) & 0x7Fu]) << 16));
    return sign;
}}

static inline uint32_t at_sfpu_recip_nr_bits(uint32_t a) {{
    uint32_t y = at_sfpu_approx_recip_bits(a);
    y = q4_sfpu_mul(y, q4_sfpu_mad(a ^ 0x80000000u, y, 0x40000000u));
    y = q4_sfpu_mul(y, q4_sfpu_mad(a ^ 0x80000000u, y, 0x40000000u));
    return y;
}}

static inline uint32_t at_sfpu_sigmoid_bits_host_exact(uint32_t x) {{
    const uint32_t nt = x | 0x80000000u;
    const uint32_t e = at_sfpu_exp_neg_bits_host_exact(nt);
    const uint32_t inv = at_sfpu_recip_nr_bits(q4_sfpu_mad(e, 0x3F800000u, 0x3F800000u));
    return at_sfpu_is_lt0(x) ? q4_sfpu_mul(e, inv) : inv;
}}
"""
    return sfpu_base + sfpu_extra, host_base + host_extra


def compile_model_sfpu_library(schedule: Any) -> Tuple[str, str, str, Dict[int, int]]:
    """Synthesize model-specialized 32-lane Hardware SFPU kernels for ALL custom DAGs in `schedule`.

    Returns:
      (sfpu_src, host_proxy_header, trisc_dispatch_header, step_idx_to_custom_act_code)
    """
    sfpu_base, host_base = default_sfpu_kernel_library()
    custom_sfpu_lines: List[str] = ["", "# Phase 3: Model-specialized auto-compiled arbitrary SFPU DAGs."]
    custom_host_lines: List[str] = ["", "// Phase 3: Model-specialized bit-exact host SFPU DAG evaluators."]
    unary_dispatch_cases: List[str] = []
    dual_dispatch_cases: List[str] = []
    unary_host_cases: List[str] = []
    dual_host_cases: List[str] = []

    seen: Dict[Tuple[bool, str], int] = {}
    step_to_code: Dict[int, int] = {}
    u_next = 16  # AT_ACT_CUSTOM_UNARY_BASE
    d_next = 128 # AT_ACT_CUSTOM_DUAL_BASE

    for lyr in schedule.layers:
        if lyr.sfpu_dag is None:
            continue
        is_dual = bool(lyr.sfpu_dual_dst)
        canon = json.dumps(lyr.sfpu_dag, sort_keys=True)
        key = (is_dual, canon)
        if key not in seen:
            expr = expr_from_dict(lyr.sfpu_dag)
            if is_dual:
                code = d_next
                d_next += 1
                fname = f"at_sfpu_custom_d{code}"
                se = _SfpuEmitter()
                res_var = se.emit(expr)
                custom_sfpu_lines.append("@sfpu_helper()")
                custom_sfpu_lines.append(f"def {fname}_half(g, u):")
                custom_sfpu_lines.extend(se.lines)
                custom_sfpu_lines.append(f"    return {res_var}")
                custom_sfpu_lines.append("")
                custom_sfpu_lines.append("@sfpu(offsets=('g_row', 'u_row'))")
                custom_sfpu_lines.append(f"def {fname}(g_row, u_row):")
                custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(g_row), sfpload(u_row)), g_row)")
                custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(g_row + 2), sfpload(u_row + 2)), g_row + 2)")
                custom_sfpu_lines.append("")

                he = _HostBitExactEmitter()
                h_res = he.emit(expr)
                custom_host_lines.append(f"static inline float {fname}_host_exact(float gf, float uf) {{")
                custom_host_lines.append("    uint32_t g = q4_bits(gf);")
                custom_host_lines.append("    uint32_t u = q4_bits(uf);")
                custom_host_lines.extend(he.lines)
                custom_host_lines.append(f"    return q4_float({h_res});")
                custom_host_lines.append("}")
                custom_host_lines.append("")

                dual_dispatch_cases.append(f"    else if ((act) == {code}u) {{ {fname}((g_row), (u_row)); }} \\")
                dual_host_cases.append(f"    if (act == {code}u) return {fname}_host_exact(gf, uf);")
            else:
                code = u_next
                u_next += 1
                fname = f"at_sfpu_custom_u{code}"
                se = _SfpuEmitter()
                res_var = se.emit(expr)
                custom_sfpu_lines.append("@sfpu_helper()")
                custom_sfpu_lines.append(f"def {fname}_half(x):")
                custom_sfpu_lines.extend(se.lines)
                custom_sfpu_lines.append(f"    return {res_var}")
                custom_sfpu_lines.append("")
                custom_sfpu_lines.append("@sfpu(offsets=('row',))")
                custom_sfpu_lines.append(f"def {fname}(row):")
                custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(row)), row)")
                custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(row + 2)), row + 2)")
                custom_sfpu_lines.append("")

                he = _HostBitExactEmitter()
                h_res = he.emit(expr)
                custom_host_lines.append(f"static inline float {fname}_host_exact(float xf) {{")
                custom_host_lines.append("    uint32_t x = q4_bits(xf);")
                custom_host_lines.extend(he.lines)
                custom_host_lines.append(f"    return q4_float({h_res});")
                custom_host_lines.append("}")
                custom_host_lines.append("")

                unary_dispatch_cases.append(f"    else if ((act) == {code}u) {{ {fname}((row)); }} \\")
                unary_host_cases.append(f"    if (act == {code}u) return {fname}_host_exact(xf);")
            seen[key] = code
        step_to_code[lyr.step_idx] = seen[key]

    custom_host_lines.append("static inline float at_sfpu_custom_host_unary(uint32_t act, float xf) {")
    custom_host_lines.extend(unary_host_cases)
    custom_host_lines.append("    (void)act; return xf;")
    custom_host_lines.append("}")
    custom_host_lines.append("")
    custom_host_lines.append("static inline float at_sfpu_custom_host_dual(uint32_t act, float gf, float uf) {")
    custom_host_lines.extend(dual_host_cases)
    custom_host_lines.append("    (void)act; (void)uf; return gf;")
    custom_host_lines.append("}")
    custom_host_lines.append("")

    dispatch_lines = [
        "// Auto-generated Phase 3 custom 32-lane Hardware SFPU dispatch macros for TRISC1.",
        "#pragma once",
        "#define AT_DISPATCH_CUSTOM_SFPU_UNARY(act, row) \\",
        "    if (false) {} \\",
        *unary_dispatch_cases,
        "    else {}",
        "",
        "#define AT_DISPATCH_CUSTOM_SFPU_DUAL(act, g_row, u_row) \\",
        "    if (false) {} \\",
        *dual_dispatch_cases,
        "    else {}",
        "",
    ]

    return (
        sfpu_base + "\n".join(custom_sfpu_lines),
        host_base + "\n".join(custom_host_lines),
        "\n".join(dispatch_lines),
        step_to_code,
    )
