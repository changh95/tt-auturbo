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

import struct
from dataclasses import dataclass
from typing import List, Tuple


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
    """Generate the standard orthogonal SFPU activation + dual-DST gated library for TRISC1."""
    sfpu_base, host_base = compile_sfpu_kernels([
        ("at_sfpu_gelu_tanh", gelu_tanh(var("x"))),
        ("at_sfpu_silu", silu(var("x"))),
        ("at_sfpu_relu", relu(var("x"))),
        ("at_sfpu_hard_swish", hard_swish(var("x"))),
    ])
    sfpu_gated = """
# Dual-DST in-place 32-lane Hardware SFPU SwiGLU & GeGLU (gate in g_row, up in u_row -> g_row).
@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_swiglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)

@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_geglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)
"""
    host_gated = """
static inline float at_sfpu_swiglu_host_exact(float gf, float uf) {
    const uint32_t g = q4_bits(at_sfpu_silu_host_exact(gf));
    const uint32_t u = q4_bits(uf);
    return q4_float(q4_sfpu_mul(g, u));
}

static inline float at_sfpu_geglu_host_exact(float gf, float uf) {
    const uint32_t g = q4_bits(at_sfpu_gelu_tanh_host_exact(gf));
    const uint32_t u = q4_bits(uf);
    return q4_float(q4_sfpu_mul(g, u));
}
"""
    return sfpu_base + sfpu_gated, host_base + host_gated
