# SPDX-License-Identifier: Apache-2.0
"""Programmable Blackhole 32-Lane Hardware SFPU Fusion DAG Compiler.

Compiles arbitrary elementwise epilogue DAGs (composable from orthogonal
primitives: Identity, Const, Neg, Abs, Scale, AddConst, Clamp, ReLU, LeakyReLU,
GELU_tanh, HardSwish, SiLU, Sigmoid, Exp, Tanh, Rcp, Rsqrt, Log, Pow, Erf,
Sin, Cos, Residual/Bias Add, Sub, Mul, Div) into BOTH:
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
    """Immutable AST node representing an elementwise SFPU epilogue expression."""

    op: str
    args: Tuple["SfpuExpr", ...] = ()
    const: float = 0.0
    const2: float = 0.0
    name: str = ""


def var(name: str = "x") -> SfpuExpr:
    """Create a leaf variable reference (``"x"`` for unary DAGs; ``"g"`` and ``"u"`` for dual-DST)."""
    return SfpuExpr("VAR", name=name)


def const(c: float) -> SfpuExpr:
    """Scalar FP32 constant leaf ``c``."""
    return SfpuExpr("CONST", (), const=float(c))


def neg(a: SfpuExpr) -> SfpuExpr:
    """Unary arithmetic negation ``-a``."""
    return SfpuExpr("NEG", (a,))


def abs_(a: SfpuExpr) -> SfpuExpr:
    """Unary absolute value ``|a|``."""
    return SfpuExpr("ABS", (a,))


def add(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    """Elementwise addition ``a + b``."""
    return SfpuExpr("ADD", (a, b))


def sub(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    """Elementwise subtraction ``a - b``."""
    return SfpuExpr("SUB", (a, b))


def mul(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    """Elementwise multiplication ``a * b``."""
    return SfpuExpr("MUL", (a, b))


def div(a: SfpuExpr, b: SfpuExpr) -> SfpuExpr:
    """Elementwise division ``a / b = a * rcp(b)``."""
    return SfpuExpr("DIV", (a, b))


def scale(a: SfpuExpr, c: float) -> SfpuExpr:
    """Multiply expression ``a`` by FP32 scalar constant ``c``."""
    return SfpuExpr("SCALE", (a,), const=c)


def add_const(a: SfpuExpr, c: float) -> SfpuExpr:
    """Add FP32 scalar constant ``c`` to expression ``a``."""
    return SfpuExpr("ADD_CONST", (a,), const=c)


def relu(a: SfpuExpr) -> SfpuExpr:
    """Rectified linear unit ``max(a, 0)``."""
    return SfpuExpr("RELU", (a,))


def leaky_relu(a: SfpuExpr, alpha: float = 0.01) -> SfpuExpr:
    """Leaky ReLU with negative slope ``alpha``."""
    return SfpuExpr("LEAKY_RELU", (a,), const=alpha)


def clamp(a: SfpuExpr, lo: float, hi: float) -> SfpuExpr:
    """Clamp expression ``a`` to ``[lo, hi]``."""
    return SfpuExpr("CLAMP", (a,), const=lo, const2=hi)


def gelu_tanh(a: SfpuExpr) -> SfpuExpr:
    """Tanh-approximated GELU activation."""
    return SfpuExpr("GELU_TANH", (a,))


def hard_swish(a: SfpuExpr) -> SfpuExpr:
    """HardSwish activation ``a * clamp(a + 3, 0, 6) / 6``."""
    return SfpuExpr("HARD_SWISH", (a,))


def silu(a: SfpuExpr) -> SfpuExpr:
    """SiLU (Swish) activation ``a * sigmoid(a)``."""
    return SfpuExpr("SILU", (a,))


def sigmoid(a: SfpuExpr) -> SfpuExpr:
    """Logistic sigmoid activation ``1 / (1 + exp(-a))``."""
    return SfpuExpr("SIGMOID", (a,))


def exp(a: SfpuExpr) -> SfpuExpr:
    """Natural exponential ``exp(a)`` (clamped to ``[-86, 88]``)."""
    return SfpuExpr("EXP", (a,))


def tanh(a: SfpuExpr) -> SfpuExpr:
    """Hyperbolic tangent ``tanh(a) = 2 * sigmoid(2 * a) - 1``."""
    return SfpuExpr("TANH", (a,))


def rcp(a: SfpuExpr) -> SfpuExpr:
    """Reciprocal ``1 / a`` via Blackhole hardware ``SFPARECIP`` + 2 Newton-Raphson steps."""
    return SfpuExpr("RCP", (a,))


def rsqrt(a: SfpuExpr) -> SfpuExpr:
    """Inverse square root ``1 / sqrt(a)`` for ``a > 0`` via exponent reduction + Newton-Raphson."""
    return SfpuExpr("RSQRT", (a,))


def log(a: SfpuExpr) -> SfpuExpr:
    """Natural logarithm ``ln(a)`` for ``a > 0`` via binary exponent reduction + odd rational series."""
    return SfpuExpr("LOG", (a,))


def pow_(a: SfpuExpr, exponent: float) -> SfpuExpr:
    """Elementwise power ``a ** exponent`` with exact fast paths for common exponents."""
    return SfpuExpr("POW", (a,), const=float(exponent))


def erf(a: SfpuExpr) -> SfpuExpr:
    """Gauss error function ``erf(a)`` via Abramowitz-Stegun 7.1.26 polynomial."""
    return SfpuExpr("ERF", (a,))


def sin(a: SfpuExpr) -> SfpuExpr:
    """Sine ``sin(a)`` via Cody-Waite mod-pi range reduction and degree-9 odd minimax polynomial."""
    return SfpuExpr("SIN", (a,))


def cos(a: SfpuExpr) -> SfpuExpr:
    """Cosine ``cos(a)`` via Cody-Waite mod-pi range reduction and degree-10 even minimax polynomial."""
    return SfpuExpr("COS", (a,))


def expr_to_dict(e: SfpuExpr) -> Dict[str, Any]:
    """Serialize an ``SfpuExpr`` DAG into a JSON-compatible dictionary."""
    return {
        "op": e.op,
        "args": [expr_to_dict(a) for a in e.args],
        "const": float(e.const),
        "const2": float(e.const2),
        "name": e.name,
    }


def expr_from_dict(d: Dict[str, Any]) -> SfpuExpr:
    """Deserialize an ``SfpuExpr`` DAG from a JSON dictionary."""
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
    if op == "CONST":
        return np.float32(e.const)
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
    if op == "DIV":
        return eval_sfpu_expr_np(e.args[0], env) / eval_sfpu_expr_np(e.args[1], env)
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
    if op == "EXP":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return np.exp(np.clip(a, np.float32(-86.0), np.float32(88.0))).astype(np.float32)
    if op == "TANH":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return np.tanh(a).astype(np.float32)
    if op == "RCP":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return (np.float32(1.0) / a).astype(np.float32)
    if op == "RSQRT":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return (np.float32(1.0) / np.sqrt(np.maximum(a, np.float32(2.0 ** -126)))).astype(np.float32)
    if op == "LOG":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return np.log(np.maximum(a, np.float32(2.0 ** -126))).astype(np.float32)
    if op == "POW":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        p = float(e.const)
        if p == 2.0:
            return (a * a).astype(np.float32)
        if p == 0.5:
            return np.sqrt(np.maximum(a, np.float32(0.0))).astype(np.float32)
        if p == -0.5:
            return (np.float32(1.0) / np.sqrt(np.maximum(a, np.float32(2.0 ** -126)))).astype(np.float32)
        if p == -1.0:
            return (np.float32(1.0) / a).astype(np.float32)
        if p == 1.0:
            return a.astype(np.float32)
        if p == 0.0:
            return np.ones_like(a, dtype=np.float32)
        if p == 3.0:
            return (a * a * a).astype(np.float32)
        if p == -2.0:
            return (np.float32(1.0) / (a * a)).astype(np.float32)
        return np.exp(np.clip(np.log(np.maximum(a, np.float32(2.0 ** -126))) * np.float32(p), np.float32(-86.0), np.float32(88.0))).astype(np.float32)
    if op == "ERF":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        if a.ndim == 0:
            return np.float32(math.erf(float(a)))
        return np.fromiter((math.erf(float(v)) for v in a.flat), dtype=np.float32, count=a.size).reshape(a.shape)
    if op == "SIN":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return np.sin(a).astype(np.float32)
    if op == "COS":
        a = np.asarray(eval_sfpu_expr_np(e.args[0], env), dtype=np.float32)
        return np.cos(a).astype(np.float32)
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
    if key == "SIGMOID":
        return sigmoid(x)
    if key == "EXP":
        return exp(x)
    if key == "TANH":
        return tanh(x)
    if key == "RCP":
        return rcp(x)
    if key == "RSQRT":
        return rsqrt(x)
    if key == "LOG":
        return log(x)
    if key == "ERF":
        return erf(x)
    if key == "SIN":
        return sin(x)
    if key == "COS":
        return cos(x)
    raise ValueError(f"Unsupported SFPU activation {act_name!r}")


def _count_subexpr_uses(root: SfpuExpr) -> Dict[SfpuExpr, int]:
    """Count syntactic occurrences of non-leaf subexpressions to enable targeted CSE."""
    counts: Dict[SfpuExpr, int] = {}

    def _visit(node: SfpuExpr) -> None:
        if node.op in ("VAR", "CONST"):
            return
        counts[node] = counts.get(node, 0) + 1
        if counts[node] == 1:
            for ch in node.args:
                _visit(ch)

    _visit(root)
    return counts


class _SfpuEmitter:
    """Emits Blackhole `.sfpu` helper statements for an SfpuExpr DAG."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.tmp_idx = 0
        self._use_counts: Dict[SfpuExpr, int] = {}
        self._memo: Dict[SfpuExpr, str] = {}

    def _fresh(self, prefix: str = "t") -> str:
        self.tmp_idx += 1
        return f"{prefix}_{self.tmp_idx}"

    def emit(self, e: SfpuExpr) -> str:
        if not self._use_counts:
            self._use_counts = _count_subexpr_uses(e)
        return self._emit_node(e)

    def _emit_node(self, e: SfpuExpr) -> str:
        op = e.op
        if op == "VAR":
            return e.name
        if op == "CONST":
            r = self._fresh("cst")
            self.lines.append(f"    {r} = sfploadi({_f32_hex(e.const)})")
            return r
        if e in self._memo:
            return self._memo[e]

        if op == "NEG":
            a = self._emit_node(e.args[0])
            r = self._fresh("neg")
            self.lines.append(f"    {r} = sfpneg({a})")
        elif op == "ABS":
            a = self._emit_node(e.args[0])
            r = self._fresh("abs")
            self.lines.append(f"    {r} = sfpsetsgn({a}, sign=0)")
        elif op == "ADD":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("add")
            self.lines.append(f"    {r} = sfpadd({a}, {b})")
        elif op == "SUB":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("sub")
            self.lines.append(f"    {r} = sfpadd({a}, {b}, negate_b=True)")
        elif op == "MUL":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("mul")
            self.lines.append(f"    {r} = sfpmul({a}, {b})")
        elif op == "DIV":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("div")
            self.lines.append(f"    {r} = sfpmul({a}, at_sfpu_recip_nr({b}))")
        elif op == "SCALE":
            a = self._emit_node(e.args[0])
            r = self._fresh("scl")
            self.lines.append(f"    {r} = sfpmul({a}, sfploadi({_f32_hex(e.const)}))")
        elif op == "ADD_CONST":
            a = self._emit_node(e.args[0])
            r = self._fresh("adc")
            self.lines.append(f"    {r} = sfpadd({a}, sfploadi({_f32_hex(e.const)}))")
        elif op == "RELU":
            a = self._emit_node(e.args[0])
            r = self._fresh("relu")
            self.lines.append(f"    {r} = {a}")
            self.lines.append(f"    with sfpsetcc({a}, cc='lt0'):")
            self.lines.append(f"        {r} = ZERO")
        elif op == "LEAKY_RELU":
            a = self._emit_node(e.args[0])
            r = self._fresh("lrelu")
            self.lines.append(f"    {r} = {a}")
            self.lines.append(f"    with sfpsetcc({a}, cc='lt0'):")
            self.lines.append(f"        {r} = sfpmul({a}, sfploadi({_f32_hex(e.const)}))")
        elif op == "CLAMP":
            a = self._emit_node(e.args[0])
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
        elif op == "HARD_SWISH":
            a = self._emit_node(e.args[0])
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
        elif op == "GELU_TANH":
            a = self._emit_node(e.args[0])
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
        elif op == "SILU":
            a = self._emit_node(e.args[0])
            r = self._fresh("silu")
            self.lines.append(f"    {r} = sfpmul({a}, at_sfpu_sigmoid_half({a}))")
        elif op == "SIGMOID":
            a = self._emit_node(e.args[0])
            r = self._fresh("sig")
            self.lines.append(f"    {r} = at_sfpu_sigmoid_half({a})")
        elif op == "EXP":
            a = self._emit_node(e.args[0])
            r = self._fresh("exp")
            self.lines.append(f"    {r} = at_sfpu_exp_half({a})")
        elif op == "TANH":
            a = self._emit_node(e.args[0])
            r = self._fresh("tanh")
            self.lines.append(f"    {r} = at_sfpu_tanh_half({a})")
        elif op == "RCP":
            a = self._emit_node(e.args[0])
            r = self._fresh("rcp")
            self.lines.append(f"    {r} = at_sfpu_recip_nr({a})")
        elif op == "RSQRT":
            a = self._emit_node(e.args[0])
            r = self._fresh("rsq")
            self.lines.append(f"    {r} = at_sfpu_rsqrt_half({a})")
        elif op == "LOG":
            a = self._emit_node(e.args[0])
            r = self._fresh("log")
            self.lines.append(f"    {r} = at_sfpu_log_half({a})")
        elif op == "POW":
            a = self._emit_node(e.args[0])
            p = float(e.const)
            r = self._fresh("pow")
            if p == 2.0:
                self.lines.append(f"    {r} = sfpmul({a}, {a})")
            elif p == 0.5:
                self.lines.append(f"    {r} = sfpmul({a}, at_sfpu_rsqrt_half({a}))")
            elif p == -0.5:
                self.lines.append(f"    {r} = at_sfpu_rsqrt_half({a})")
            elif p == -1.0:
                self.lines.append(f"    {r} = at_sfpu_recip_nr({a})")
            elif p == 1.0:
                r = a
            elif p == 0.0:
                self.lines.append(f"    {r} = sfploadi(0x3F800000)")
            elif p == 3.0:
                sq = self._fresh("pw_sq")
                self.lines.append(f"    {sq} = sfpmul({a}, {a})")
                self.lines.append(f"    {r} = sfpmul({sq}, {a})")
            elif p == -2.0:
                sq = self._fresh("pw_sq")
                self.lines.append(f"    {sq} = sfpmul({a}, {a})")
                self.lines.append(f"    {r} = at_sfpu_recip_nr({sq})")
            else:
                lg = self._fresh("pw_lg")
                sc = self._fresh("pw_sc")
                self.lines.append(f"    {lg} = at_sfpu_log_half({a})")
                self.lines.append(f"    {sc} = sfpmul({lg}, sfploadi({_f32_hex(p)}))")
                self.lines.append(f"    {r} = at_sfpu_exp_half({sc})")
        elif op == "ERF":
            a = self._emit_node(e.args[0])
            r = self._fresh("erf")
            self.lines.append(f"    {r} = at_sfpu_erf_half({a})")
        elif op == "SIN":
            a = self._emit_node(e.args[0])
            r = self._fresh("sin")
            self.lines.append(f"    {r} = at_sfpu_sin_half({a})")
        elif op == "COS":
            a = self._emit_node(e.args[0])
            r = self._fresh("cos")
            self.lines.append(f"    {r} = at_sfpu_cos_half({a})")
        else:
            raise ValueError(f"Unknown SfpuExpr op {op!r}")

        if self._use_counts.get(e, 0) > 1:
            self._memo[e] = r
        return r


class _HostBitExactEmitter:
    """Emits bit-exact C++ host code matching Blackhole Hardware SFPU (`q4_sfpu_mad`/`q4_sfpu_mul`)."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.tmp_idx = 0
        self._use_counts: Dict[SfpuExpr, int] = {}
        self._memo: Dict[SfpuExpr, str] = {}

    def _fresh(self, prefix: str = "t") -> str:
        self.tmp_idx += 1
        return f"{prefix}_{self.tmp_idx}"

    def emit(self, e: SfpuExpr) -> str:
        if not self._use_counts:
            self._use_counts = _count_subexpr_uses(e)
        return self._emit_node(e)

    def _emit_node(self, e: SfpuExpr) -> str:
        op = e.op
        if op == "VAR":
            return e.name
        if op == "CONST":
            r = self._fresh("cst")
            self.lines.append(f"    uint32_t {r} = {_f32_hex(e.const)}u;")
            return r
        if e in self._memo:
            return self._memo[e]

        if op == "NEG":
            a = self._emit_node(e.args[0])
            r = self._fresh("neg")
            self.lines.append(f"    uint32_t {r} = {a} ^ 0x80000000u;")
        elif op == "ABS":
            a = self._emit_node(e.args[0])
            r = self._fresh("abs")
            self.lines.append(f"    uint32_t {r} = {a} & 0x7FFFFFFFu;")
        elif op == "ADD":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("add")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {b});")
        elif op == "SUB":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("sub")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {b} ^ 0x80000000u);")
        elif op == "MUL":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("mul")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, {b});")
        elif op == "DIV":
            a, b = self._emit_node(e.args[0]), self._emit_node(e.args[1])
            r = self._fresh("div")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, at_sfpu_recip_nr_bits({b}));")
        elif op == "SCALE":
            a = self._emit_node(e.args[0])
            r = self._fresh("scl")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, {_f32_hex(e.const)}u);")
        elif op == "ADD_CONST":
            a = self._emit_node(e.args[0])
            r = self._fresh("adc")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mad({a}, 0x3F800000u, {_f32_hex(e.const)}u);")
        elif op == "RELU":
            a = self._emit_node(e.args[0])
            r = self._fresh("relu")
            self.lines.append(f"    uint32_t {r} = at_sfpu_is_lt0({a}) ? 0u : {a};")
        elif op == "LEAKY_RELU":
            a = self._emit_node(e.args[0])
            r = self._fresh("lrelu")
            self.lines.append(
                f"    uint32_t {r} = at_sfpu_is_lt0({a}) ? q4_sfpu_mul({a}, {_f32_hex(e.const)}u) : {a};"
            )
        elif op == "CLAMP":
            a = self._emit_node(e.args[0])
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
        elif op == "HARD_SWISH":
            a = self._emit_node(e.args[0])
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
        elif op == "GELU_TANH":
            a = self._emit_node(e.args[0])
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
        elif op == "SILU":
            a = self._emit_node(e.args[0])
            r = self._fresh("silu")
            self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, at_sfpu_sigmoid_bits_host_exact({a}));")
        elif op == "SIGMOID":
            a = self._emit_node(e.args[0])
            r = self._fresh("sig")
            self.lines.append(f"    uint32_t {r} = at_sfpu_sigmoid_bits_host_exact({a});")
        elif op == "EXP":
            a = self._emit_node(e.args[0])
            r = self._fresh("exp")
            self.lines.append(f"    uint32_t {r} = at_sfpu_exp_bits_host_exact({a});")
        elif op == "TANH":
            a = self._emit_node(e.args[0])
            r = self._fresh("tanh")
            self.lines.append(f"    uint32_t {r} = at_sfpu_tanh_bits_host_exact({a});")
        elif op == "RCP":
            a = self._emit_node(e.args[0])
            r = self._fresh("rcp")
            self.lines.append(f"    uint32_t {r} = at_sfpu_recip_nr_bits({a});")
        elif op == "RSQRT":
            a = self._emit_node(e.args[0])
            r = self._fresh("rsq")
            self.lines.append(f"    uint32_t {r} = at_sfpu_rsqrt_bits_host_exact({a});")
        elif op == "LOG":
            a = self._emit_node(e.args[0])
            r = self._fresh("log")
            self.lines.append(f"    uint32_t {r} = at_sfpu_log_bits_host_exact({a});")
        elif op == "POW":
            a = self._emit_node(e.args[0])
            p = float(e.const)
            r = self._fresh("pow")
            if p == 2.0:
                self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, {a});")
            elif p == 0.5:
                self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({a}, at_sfpu_rsqrt_bits_host_exact({a}));")
            elif p == -0.5:
                self.lines.append(f"    uint32_t {r} = at_sfpu_rsqrt_bits_host_exact({a});")
            elif p == -1.0:
                self.lines.append(f"    uint32_t {r} = at_sfpu_recip_nr_bits({a});")
            elif p == 1.0:
                r = a
            elif p == 0.0:
                self.lines.append(f"    uint32_t {r} = 0x3F800000u;")
            elif p == 3.0:
                sq = self._fresh("pw_sq")
                self.lines.append(f"    uint32_t {sq} = q4_sfpu_mul({a}, {a});")
                self.lines.append(f"    uint32_t {r} = q4_sfpu_mul({sq}, {a});")
            elif p == -2.0:
                sq = self._fresh("pw_sq")
                self.lines.append(f"    uint32_t {sq} = q4_sfpu_mul({a}, {a});")
                self.lines.append(f"    uint32_t {r} = at_sfpu_recip_nr_bits({sq});")
            else:
                lg = self._fresh("pw_lg")
                sc = self._fresh("pw_sc")
                self.lines.append(f"    uint32_t {lg} = at_sfpu_log_bits_host_exact({a});")
                self.lines.append(f"    uint32_t {sc} = q4_sfpu_mul({lg}, {_f32_hex(p)}u);")
                self.lines.append(f"    uint32_t {r} = at_sfpu_exp_bits_host_exact({sc});")
        elif op == "ERF":
            a = self._emit_node(e.args[0])
            r = self._fresh("erf")
            self.lines.append(f"    uint32_t {r} = at_sfpu_erf_bits_host_exact({a});")
        elif op == "SIN":
            a = self._emit_node(e.args[0])
            r = self._fresh("sin")
            self.lines.append(f"    uint32_t {r} = at_sfpu_sin_bits_host_exact({a});")
        elif op == "COS":
            a = self._emit_node(e.args[0])
            r = self._fresh("cos")
            self.lines.append(f"    uint32_t {r} = at_sfpu_cos_bits_host_exact({a});")
        else:
            raise ValueError(f"Unknown SfpuExpr op {op!r}")

        if self._use_counts.get(e, 0) > 1:
            self._memo[e] = r
        return r


def _sfpu_helper_preludes() -> Tuple[str, str]:
    """Return reusable Blackhole `.sfpu` helper definitions and matching bit-exact host helpers."""
    ln2 = math.log(2.0)
    h_neg86 = _f32_hex(-86.0)
    h_pos88 = _f32_hex(88.0)
    h_inv_ln2 = _f32_hex(1.0 / ln2)
    h_c5 = _f32_hex((ln2 ** 5) / 120.0)
    h_c4 = _f32_hex((ln2 ** 4) / 24.0)
    h_c3 = _f32_hex((ln2 ** 3) / 6.0)
    h_c2 = _f32_hex((ln2 ** 2) / 2.0)
    h_c1 = _f32_hex(ln2)

    sfpu_prelude = f"""# SPDX-License-Identifier: Apache-2.0
# Auto-generated by tt-auturbo programmable SFPU DAG compiler (emitter/sfpu_codegen.py).
# Verified by tools/sfpu.py for zero Blackhole Vector Unit LReg interlock hazards.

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
def at_sfpu_exp_half(x):
    xc = sfpmax(x, sfploadi({h_neg86}))
    xc = sfpmin(xc, sfploadi({h_pos88}))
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

@sfpu_helper()
def at_sfpu_tanh_half(x):
    s = at_sfpu_sigmoid_half(sfpmul(x, sfploadi(0x40000000)))
    return sfpmad(s, sfploadi(0x40000000), sfploadi(0xBF800000))

@sfpu_helper()
def at_sfpu_rsqrt_half(x):
    v = sfpmax(x, sfploadi(0x00800000))
    s = sfploadi(0x3F800000)
    with sfpsetcc(sfpadd(v, sfploadi(0xBF800000)), cc='lt0'):
        v = sfpmul(v, sfploadi(0x5F800000))
        s = sfpmul(s, sfploadi(0x4F800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xBF800000)), cc='lt0'):
        v = sfpmul(v, sfploadi(0x5F800000))
        s = sfpmul(s, sfploadi(0x4F800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xDF800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x1F800000))
        s = sfpmul(s, sfploadi(0x2F800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xCF800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x2F800000))
        s = sfpmul(s, sfploadi(0x37800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC7800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x37800000))
        s = sfpmul(s, sfploadi(0x3B800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC3800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3B800000))
        s = sfpmul(s, sfploadi(0x3D800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC1800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3D800000))
        s = sfpmul(s, sfploadi(0x3E800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC0800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3E800000))
        s = sfpmul(s, sfploadi(0x3F000000))
    y = sfpmad(v, sfploadi(0x3C18776E), sfploadi(0xBDE5ADE5))
    y = sfpmad(y, v, sfploadi(0x3F061547))
    y = sfpmad(y, v, sfploadi(0xBF9C2953))
    y = sfpmad(y, v, sfploadi(0x3FE63F78))
    hv = sfpmul(v, sfploadi(0xBF000000))
    y = sfpmul(y, sfpmad(hv, sfpmul(y, y), sfploadi(0x3FC00000)))
    y = sfpmul(y, sfpmad(hv, sfpmul(y, y), sfploadi(0x3FC00000)))
    return sfpmul(y, s)

@sfpu_helper()
def at_sfpu_log_half(x):
    v = sfpmax(x, sfploadi(0x00800000))
    e = ZERO
    with sfpsetcc(sfpadd(v, sfploadi(0xBF800000)), cc='lt0'):
        v = sfpmul(v, sfploadi(0x5F800000))
        e = sfpadd(e, sfploadi(0xC2800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xBF800000)), cc='lt0'):
        v = sfpmul(v, sfploadi(0x5F800000))
        e = sfpadd(e, sfploadi(0xC2800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xDF800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x1F800000))
        e = sfpadd(e, sfploadi(0x42800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xCF800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x2F800000))
        e = sfpadd(e, sfploadi(0x42000000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC7800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x37800000))
        e = sfpadd(e, sfploadi(0x41800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC3800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3B800000))
        e = sfpadd(e, sfploadi(0x41000000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC1800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3D800000))
        e = sfpadd(e, sfploadi(0x40800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC0800000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3E800000))
        e = sfpadd(e, sfploadi(0x40000000))
    with sfpsetcc(sfpadd(v, sfploadi(0xC0000000)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3F000000))
        e = sfpadd(e, sfploadi(0x3F800000))
    with sfpsetcc(sfpadd(v, sfploadi(0xBFB504F3)), cc='gte0'):
        v = sfpmul(v, sfploadi(0x3F000000))
        e = sfpadd(e, sfploadi(0x3F800000))
    inv = at_sfpu_recip_nr(sfpadd(v, sfploadi(0x3F800000)))
    u = sfpmul(sfpadd(v, sfploadi(0xBF800000)), inv)
    u2 = sfpmul(u, u)
    p = sfpmad(u2, sfploadi(0x3DE38E39), sfploadi(0x3E124925))
    p = sfpmad(p, u2, sfploadi(0x3E4CCCCD))
    p = sfpmad(p, u2, sfploadi(0x3EAAAAAB))
    p = sfpmad(p, u2, sfploadi(0x3F800000))
    ln_m = sfpmul(sfpmul(u, sfploadi(0x40000000)), p)
    return sfpmad(e, sfploadi(0x3F317200), sfpmad(e, sfploadi(0x35BFBE8E), ln_m))

@sfpu_helper()
def at_sfpu_erf_half(x):
    nx = sfpneg(x)
    ax = sfpmin(sfpsetsgn(x, sign=0), sfploadi(0x41200000))
    t = at_sfpu_recip_nr(sfpmad(ax, sfploadi(0x3EA7BA05), sfploadi(0x3F800000)))
    p = sfpmad(t, sfploadi(0x3F87DC22), sfploadi(0xBFBA00E3))
    p = sfpmad(p, t, sfploadi(0x3FB5F0E3))
    p = sfpmad(p, t, sfploadi(0xBE91A98E))
    p = sfpmad(p, t, sfploadi(0x3E827906))
    p = sfpmul(p, t)
    e = at_sfpu_exp_neg_half(sfpsetsgn(sfpmul(ax, ax), sign=1))
    y = sfpmad(p, e, sfploadi(0x3F800000), negate_product=True)
    with sfpsetcc(nx, cc='gte0'):
        y = sfpneg(y)
    return y

@sfpu_helper()
def at_sfpu_sin_half(x):
    t = sfpmul(x, sfploadi(0x3EA2F983))
    z = sfpadd(t, sfploadi(0x4B400000))
    kf = sfpadd(z, sfploadi(0x4B400000), negate_b=True)
    r = sfpmad(kf, sfploadi(0x40490000), x, negate_product=True)
    r = sfpmad(kf, sfploadi(0x3A7DA000), r, negate_product=True)
    r = sfpmad(kf, sfploadi(0x34222169), r, negate_product=True)
    z2 = sfpadd(sfpmul(kf, sfploadi(0x3F000000)), sfploadi(0x4B400000))
    ke = sfpadd(z2, sfploadi(0x4B400000), negate_b=True)
    rem = sfpmad(ke, sfploadi(0x40000000), kf, negate_product=True)
    r2 = sfpmul(r, r)
    p = sfpmad(r2, sfploadi(0x36303AE6), sfploadi(0xB94FCD97))
    p = sfpmad(p, r2, sfploadi(0x3C0887D1))
    p = sfpmad(p, r2, sfploadi(0xBE2AAAA8))
    y = sfpmul(r, sfpmad(p, r2, sfploadi(0x3F800000)))
    with sfpsetcc(rem, cc='ne0'):
        y = sfpneg(y)
    return y

@sfpu_helper()
def at_sfpu_cos_half(x):
    t = sfpmul(x, sfploadi(0x3EA2F983))
    z = sfpadd(t, sfploadi(0x4B400000))
    kf = sfpadd(z, sfploadi(0x4B400000), negate_b=True)
    r = sfpmad(kf, sfploadi(0x40490000), x, negate_product=True)
    r = sfpmad(kf, sfploadi(0x3A7DA000), r, negate_product=True)
    r = sfpmad(kf, sfploadi(0x34222169), r, negate_product=True)
    z2 = sfpadd(sfpmul(kf, sfploadi(0x3F000000)), sfploadi(0x4B400000))
    ke = sfpadd(z2, sfploadi(0x4B400000), negate_b=True)
    rem = sfpmad(ke, sfploadi(0x40000000), kf, negate_product=True)
    r2 = sfpmul(r, r)
    p = sfpmad(r2, sfploadi(0xB48D0FD5), sfploadi(0x37CFCDAC))
    p = sfpmad(p, r2, sfploadi(0xBAB60A5B))
    p = sfpmad(p, r2, sfploadi(0x3D2AAAA7))
    p = sfpmad(p, r2, sfploadi(0xBF000000))
    y = sfpmad(p, r2, sfploadi(0x3F800000))
    with sfpsetcc(rem, cc='ne0'):
        y = sfpneg(y)
    return y
"""
    host_prelude = f"""// SPDX-License-Identifier: Apache-2.0
// Auto-generated bit-exact C++ host proxy matching Blackhole 32-lane Hardware SFPU.
#pragma once
#include <stdint.h>
#include "third_party/q4_math.h"

static inline bool at_sfpu_is_lt0(uint32_t x) {{
    return ((x & 0x80000000u) != 0u) && ((x & 0x7FFFFFFFu) != 0u);
}}
static inline bool at_sfpu_is_gte0(uint32_t x) {{
    return !at_sfpu_is_lt0(x);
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

static inline uint32_t at_sfpu_min_bits(uint32_t a, uint32_t b) {{
    const int32_t oa = at_sfpu_sign_mag_order(a);
    const int32_t ob = at_sfpu_sign_mag_order(b);
    if (oa < ob) return a;
    if (ob < oa) return b;
    return ((a & 0x80000000u) != 0u) ? a : b;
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

static inline uint32_t at_sfpu_exp_bits_host_exact(uint32_t x) {{
    uint32_t xc = at_sfpu_max_bits(x, {h_neg86}u);
    xc = at_sfpu_min_bits(xc, {h_pos88}u);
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

static inline uint32_t at_sfpu_tanh_bits_host_exact(uint32_t x) {{
    const uint32_t s = at_sfpu_sigmoid_bits_host_exact(q4_sfpu_mul(x, 0x40000000u));
    return q4_sfpu_mad(s, 0x40000000u, 0xBF800000u);
}}

static inline uint32_t at_sfpu_rsqrt_bits_host_exact(uint32_t x) {{
    uint32_t v = at_sfpu_max_bits(x, 0x00800000u);
    uint32_t s = 0x3F800000u;
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xBF800000u) & 0x80000000u) != 0u) {{
        v = q4_sfpu_mul(v, 0x5F800000u);
        s = q4_sfpu_mul(s, 0x4F800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xBF800000u) & 0x80000000u) != 0u) {{
        v = q4_sfpu_mul(v, 0x5F800000u);
        s = q4_sfpu_mul(s, 0x4F800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xDF800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x1F800000u);
        s = q4_sfpu_mul(s, 0x2F800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xCF800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x2F800000u);
        s = q4_sfpu_mul(s, 0x37800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC7800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x37800000u);
        s = q4_sfpu_mul(s, 0x3B800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC3800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3B800000u);
        s = q4_sfpu_mul(s, 0x3D800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC1800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3D800000u);
        s = q4_sfpu_mul(s, 0x3E800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC0800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3E800000u);
        s = q4_sfpu_mul(s, 0x3F000000u);
    }}
    uint32_t y = q4_sfpu_mad(v, 0x3C18776Eu, 0xBDE5ADE5u);
    y = q4_sfpu_mad(y, v, 0x3F061547u);
    y = q4_sfpu_mad(y, v, 0xBF9C2953u);
    y = q4_sfpu_mad(y, v, 0x3FE63F78u);
    const uint32_t hv = q4_sfpu_mul(v, 0xBF000000u);
    y = q4_sfpu_mul(y, q4_sfpu_mad(hv, q4_sfpu_mul(y, y), 0x3FC00000u));
    y = q4_sfpu_mul(y, q4_sfpu_mad(hv, q4_sfpu_mul(y, y), 0x3FC00000u));
    return q4_sfpu_mul(y, s);
}}

static inline uint32_t at_sfpu_log_bits_host_exact(uint32_t x) {{
    uint32_t v = at_sfpu_max_bits(x, 0x00800000u);
    uint32_t e = 0u;
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xBF800000u) & 0x80000000u) != 0u) {{
        v = q4_sfpu_mul(v, 0x5F800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0xC2800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xBF800000u) & 0x80000000u) != 0u) {{
        v = q4_sfpu_mul(v, 0x5F800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0xC2800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xDF800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x1F800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x42800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xCF800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x2F800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x42000000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC7800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x37800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x41800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC3800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3B800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x41000000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC1800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3D800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x40800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC0800000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3E800000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x40000000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xC0000000u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3F000000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x3F800000u);
    }}
    if ((q4_sfpu_mad(v, 0x3F800000u, 0xBFB504F3u) & 0x80000000u) == 0u) {{
        v = q4_sfpu_mul(v, 0x3F000000u);
        e = q4_sfpu_mad(e, 0x3F800000u, 0x3F800000u);
    }}
    const uint32_t inv = at_sfpu_recip_nr_bits(q4_sfpu_mad(v, 0x3F800000u, 0x3F800000u));
    const uint32_t u = q4_sfpu_mul(q4_sfpu_mad(v, 0x3F800000u, 0xBF800000u), inv);
    const uint32_t u2 = q4_sfpu_mul(u, u);
    uint32_t p = q4_sfpu_mad(u2, 0x3DE38E39u, 0x3E124925u);
    p = q4_sfpu_mad(p, u2, 0x3E4CCCCDu);
    p = q4_sfpu_mad(p, u2, 0x3EAAAAABu);
    p = q4_sfpu_mad(p, u2, 0x3F800000u);
    const uint32_t ln_m = q4_sfpu_mul(q4_sfpu_mul(u, 0x40000000u), p);
    return q4_sfpu_mad(e, 0x3F317200u, q4_sfpu_mad(e, 0x35BFBE8Eu, ln_m));
}}

static inline uint32_t at_sfpu_erf_bits_host_exact(uint32_t x) {{
    const uint32_t ax = at_sfpu_min_bits(x & 0x7FFFFFFFu, 0x41200000u);
    const uint32_t t = at_sfpu_recip_nr_bits(q4_sfpu_mad(ax, 0x3EA7BA05u, 0x3F800000u));
    uint32_t p = q4_sfpu_mad(t, 0x3F87DC22u, 0xBFBA00E3u);
    p = q4_sfpu_mad(p, t, 0x3FB5F0E3u);
    p = q4_sfpu_mad(p, t, 0xBE91A98Eu);
    p = q4_sfpu_mad(p, t, 0x3E827906u);
    p = q4_sfpu_mul(p, t);
    const uint32_t e = at_sfpu_exp_neg_bits_host_exact(q4_sfpu_mul(ax, ax) | 0x80000000u);
    const uint32_t y = q4_sfpu_mad(p ^ 0x80000000u, e, 0x3F800000u);
    return ((x & 0x80000000u) != 0u) ? (y ^ 0x80000000u) : y;
}}

static inline uint32_t at_sfpu_sin_bits_host_exact(uint32_t x) {{
    const uint32_t t = q4_sfpu_mul(x, 0x3EA2F983u);
    const uint32_t z = q4_sfpu_mad(t, 0x3F800000u, 0x4B400000u);
    const uint32_t kf = q4_sfpu_mad(z, 0x3F800000u, 0x4B400000u ^ 0x80000000u);
    uint32_t r = q4_sfpu_mad(kf ^ 0x80000000u, 0x40490000u, x);
    r = q4_sfpu_mad(kf ^ 0x80000000u, 0x3A7DA000u, r);
    r = q4_sfpu_mad(kf ^ 0x80000000u, 0x34222169u, r);
    const uint32_t z2 = q4_sfpu_mad(q4_sfpu_mul(kf, 0x3F000000u), 0x3F800000u, 0x4B400000u);
    const uint32_t ke = q4_sfpu_mad(z2, 0x3F800000u, 0x4B400000u ^ 0x80000000u);
    const uint32_t rem = q4_sfpu_mad(ke ^ 0x80000000u, 0x40000000u, kf);
    const uint32_t r2 = q4_sfpu_mul(r, r);
    uint32_t p = q4_sfpu_mad(r2, 0x36303AE6u, 0xB94FCD97u);
    p = q4_sfpu_mad(p, r2, 0x3C0887D1u);
    p = q4_sfpu_mad(p, r2, 0xBE2AAAA8u);
    const uint32_t y = q4_sfpu_mul(r, q4_sfpu_mad(p, r2, 0x3F800000u));
    return (rem != 0u) ? (y ^ 0x80000000u) : y;
}}

static inline uint32_t at_sfpu_cos_bits_host_exact(uint32_t x) {{
    const uint32_t t = q4_sfpu_mul(x, 0x3EA2F983u);
    const uint32_t z = q4_sfpu_mad(t, 0x3F800000u, 0x4B400000u);
    const uint32_t kf = q4_sfpu_mad(z, 0x3F800000u, 0x4B400000u ^ 0x80000000u);
    uint32_t r = q4_sfpu_mad(kf ^ 0x80000000u, 0x40490000u, x);
    r = q4_sfpu_mad(kf ^ 0x80000000u, 0x3A7DA000u, r);
    r = q4_sfpu_mad(kf ^ 0x80000000u, 0x34222169u, r);
    const uint32_t z2 = q4_sfpu_mad(q4_sfpu_mul(kf, 0x3F000000u), 0x3F800000u, 0x4B400000u);
    const uint32_t ke = q4_sfpu_mad(z2, 0x3F800000u, 0x4B400000u ^ 0x80000000u);
    const uint32_t rem = q4_sfpu_mad(ke ^ 0x80000000u, 0x40000000u, kf);
    const uint32_t r2 = q4_sfpu_mul(r, r);
    uint32_t p = q4_sfpu_mad(r2, 0xB48D0FD5u, 0x37CFCDACu);
    p = q4_sfpu_mad(p, r2, 0xBAB60A5Bu);
    p = q4_sfpu_mad(p, r2, 0x3D2AAAA7u);
    p = q4_sfpu_mad(p, r2, 0xBF000000u);
    const uint32_t y = q4_sfpu_mad(p, r2, 0x3F800000u);
    return (rem != 0u) ? (y ^ 0x80000000u) : y;
}}
"""
    return sfpu_prelude, host_prelude


def compile_sfpu_kernels(
    kernels: List[Tuple[str, SfpuExpr]],
    include_helpers: bool = True,
) -> Tuple[str, str]:
    """Generate (Blackhole `.sfpu` source, bit-exact C++ host proxy header) from a list of (name, SfpuExpr)."""
    if include_helpers:
        sfpu_prelude, host_prelude = _sfpu_helper_preludes()
        sfpu_lines: List[str] = [sfpu_prelude]
        host_lines: List[str] = [host_prelude]
    else:
        sfpu_lines = []
        host_lines = []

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


def _build_sfpu_library(
    *,
    need_gelu: bool = True,
    need_silu: bool = True,
    need_relu: bool = True,
    need_hard_swish: bool = True,
    need_swiglu: bool = True,
    need_geglu: bool = True,
    need_attn_fpu: bool = True,
) -> Tuple[str, str]:
    """Build Blackhole `.sfpu` source and host proxy header with optional dead-kernel elimination."""
    sfpu_prelude, host_prelude = _sfpu_helper_preludes()

    active_builtins: List[Tuple[str, SfpuExpr]] = []
    stub_sfpu: List[str] = []
    for name, expr, needed in (
        ("at_sfpu_gelu_tanh", gelu_tanh(var("x")), need_gelu or need_geglu),
        ("at_sfpu_silu", silu(var("x")), need_silu or need_swiglu),
        ("at_sfpu_relu", relu(var("x")), need_relu),
        ("at_sfpu_hard_swish", hard_swish(var("x")), need_hard_swish),
    ):
        if needed:
            active_builtins.append((name, expr))
        else:
            stub_sfpu.extend([
                "@sfpu(offsets=('row',))",
                f"def {name}(row):",
                "    _nop = sfpload(row)",
                "",
            ])

    # Always emit all host-exact built-in functions (x86-64 host has no 20 KiB TRISC1 limit).
    _, host_body = compile_sfpu_kernels(
        [
            ("at_sfpu_gelu_tanh", gelu_tanh(var("x"))),
            ("at_sfpu_silu", silu(var("x"))),
            ("at_sfpu_relu", relu(var("x"))),
            ("at_sfpu_hard_swish", hard_swish(var("x"))),
        ],
        include_helpers=False,
    )
    sfpu_body, _ = compile_sfpu_kernels(active_builtins, include_helpers=False)
    if stub_sfpu:
        sfpu_body = sfpu_body + "\n" + "\n".join(stub_sfpu)

    swiglu_def = (
        """@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_swiglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_silu_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)"""
        if need_swiglu
        else """@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_swiglu(g_row, u_row):
    _a = sfpload(g_row)
    _b = sfpload(u_row)"""
    )
    geglu_def = (
        """@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_geglu(g_row, u_row):
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row)), sfpload(u_row)), g_row)
    sfpstore(sfpmul(at_sfpu_gelu_tanh_half(sfpload(g_row + 2)), sfpload(u_row + 2)), g_row + 2)"""
        if need_geglu
        else """@sfpu(offsets=('g_row', 'u_row'))
def at_sfpu_geglu(g_row, u_row):
    _a = sfpload(g_row)
    _b = sfpload(u_row)"""
    )
    attn_defs = (
        """@sfpu(offsets=('row', 'acc_row'), bits=('scale_bits',))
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
    sfpstore(sfpadd(ls, prev), sum_row)"""
        if need_attn_fpu
        else """@sfpu(offsets=('row', 'acc_row'), bits=('scale_bits',))
def at_sfpu_scale_rowmax_init(row, acc_row, scale_bits):
    _a = sfpload(row)
    _b = sfpload(acc_row)
    _s = sfploadi(scale_bits)

@sfpu(offsets=('row', 'acc_row'), bits=('scale_bits',))
def at_sfpu_scale_rowmax_acc(row, acc_row, scale_bits):
    _a = sfpload(row)
    _b = sfpload(acc_row)
    _s = sfploadi(scale_bits)

@sfpu(offsets=('row', 'max_row', 'sum_row'))
def at_sfpu_sub_exp_rowsum_init(row, max_row, sum_row):
    _a = sfpload(row)
    _b = sfpload(max_row)
    _c = sfpload(sum_row)

@sfpu(offsets=('row', 'max_row', 'sum_row'))
def at_sfpu_sub_exp_rowsum_acc(row, max_row, sum_row):
    _a = sfpload(row)
    _b = sfpload(max_row)
    _c = sfpload(sum_row)"""
    )

    sfpu_extra = f"""
# Dual-DST in-place 32-lane Hardware SFPU SwiGLU & GeGLU (gate in g_row, up in u_row -> g_row).
{swiglu_def}

{geglu_def}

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

@sfpu(offsets=('row',), bits=('scale_bits',))
def at_sfpu_scale_inplace(row, scale_bits):
    s = sfploadi(scale_bits)
    sfpstore(sfpmul(sfpload(row), s), row)
    sfpstore(sfpmul(sfpload(row + 2), s), row + 2)

@sfpu(offsets=('oa_row', 'a_row'))
def at_sfpu_row_scale(oa_row, a_row):
    a = sfpload(a_row)
    sfpstore(sfpmul(sfpload(oa_row), a), oa_row)
    sfpstore(sfpmul(sfpload(oa_row + 2), a), oa_row + 2)

@sfpu(offsets=('oa_row', 'pv_row', 'a_row', 'b_row'))
def at_sfpu_axpby(oa_row, pv_row, a_row, b_row):
    a = sfpload(a_row)
    b = sfpload(b_row)
    pe = sfpmul(sfpload(pv_row), b)
    po = sfpmul(sfpload(pv_row + 2), b)
    sfpstore(sfpmad(sfpload(oa_row), a, pe), oa_row)
    sfpstore(sfpmad(sfpload(oa_row + 2), a, po), oa_row + 2)

@sfpu(offsets=('row_a', 'row_b'))
def at_sfpu_binop_add(row_a, row_b):
    sfpstore(sfpadd(sfpload(row_a), sfpload(row_b)), row_a)
    sfpstore(sfpadd(sfpload(row_a + 2), sfpload(row_b + 2)), row_a + 2)

@sfpu(offsets=('row_a', 'row_b'))
def at_sfpu_binop_sub(row_a, row_b):
    sfpstore(sfpadd(sfpload(row_a), sfpload(row_b), negate_b=True), row_a)
    sfpstore(sfpadd(sfpload(row_a + 2), sfpload(row_b + 2), negate_b=True), row_a + 2)

@sfpu(offsets=('row_a', 'row_b'))
def at_sfpu_binop_mul(row_a, row_b):
    sfpstore(sfpmul(sfpload(row_a), sfpload(row_b)), row_a)
    sfpstore(sfpmul(sfpload(row_a + 2), sfpload(row_b + 2)), row_a + 2)

{attn_defs}
"""
    host_extra = """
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

static inline uint32_t at_sfpu_reduce_max_16_host_exact(const uint32_t row16[16]) {
    uint32_t v[8], t[8];
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = at_sfpu_max_bits(row16[2u * j], row16[2u * j + 1u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = at_sfpu_max_bits(v[j], v[(j + 7u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = at_sfpu_max_bits(t[j], t[(j + 6u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = at_sfpu_max_bits(v[j], v[(j + 4u) & 7u]);
    return t[0];
}

static inline uint32_t at_sfpu_reduce_sum_16_host_exact(const uint32_t row16[16]) {
    uint32_t v[8], t[8];
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = q4_sfpu_mad(row16[2u * j], 0x3F800000u, row16[2u * j + 1u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = q4_sfpu_mad(v[j], 0x3F800000u, v[(j + 7u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) v[j] = q4_sfpu_mad(t[j], 0x3F800000u, t[(j + 6u) & 7u]);
    for (uint32_t j = 0u; j < 8u; ++j) t[j] = q4_sfpu_mad(v[j], 0x3F800000u, v[(j + 4u) & 7u]);
    return t[0];
}
"""
    return sfpu_prelude + "\n" + sfpu_body + sfpu_extra, host_prelude + "\n" + host_body + host_extra


def default_sfpu_kernel_library() -> Tuple[str, str]:
    """Generate the standard orthogonal SFPU activation, gated, and reduction/softmax library for TRISC1."""
    return _build_sfpu_library()


_SHARED_SFPU_PRIMS: Dict[str, str] = {
    "EXP": "at_sfpu_exp_half",
    "SIGMOID": "at_sfpu_sigmoid_half",
    "TANH": "at_sfpu_tanh_half",
    "RCP": "at_sfpu_recip_nr",
    "RSQRT": "at_sfpu_rsqrt_half",
    "LOG": "at_sfpu_log_half",
    "ERF": "at_sfpu_erf_half",
    "SIN": "at_sfpu_sin_half",
    "COS": "at_sfpu_cos_half",
}


def _decompose_unary_spine(expr: SfpuExpr) -> List[Tuple[str, Any]]:
    """Decompose a unary SfpuExpr into sequential LReg-0 stages sharing heavy transcendentals.

    Returns a list of ``("PRIM", prim_op)`` and ``("EXPR", sub_expr)`` stages whose
    left-to-right composition on LReg 0 is bit-identical to evaluating ``expr``.
    """
    stages_rev: List[Tuple[str, Any]] = []
    cur = expr
    while True:
        op = cur.op
        if op == "VAR" and cur.name == "x":
            break
        if op in _SHARED_SFPU_PRIMS and len(cur.args) == 1:
            stages_rev.append(("PRIM", op))
            cur = cur.args[0]
            continue
        if op == "POW" and len(cur.args) == 1:
            p = float(cur.const)
            if p == -0.5:
                stages_rev.append(("PRIM", "RSQRT"))
                cur = cur.args[0]
                continue
            if p == -1.0:
                stages_rev.append(("PRIM", "RCP"))
                cur = cur.args[0]
                continue
            if p not in (0.0, 0.5, 1.0, 2.0, 3.0, -2.0):
                stages_rev.append(("PRIM", "EXP"))
                stages_rev.append(("EXPR", scale(var("x"), p)))
                stages_rev.append(("PRIM", "LOG"))
                cur = cur.args[0]
                continue
        if len(cur.args) == 1 and op in ("NEG", "ABS", "SCALE", "ADD_CONST", "RELU", "LEAKY_RELU", "CLAMP", "HARD_SWISH", "GELU_TANH"):
            # Coalesce adjacent lightweight unary ops into a single EXPR stage.
            if stages_rev and stages_rev[-1][0] == "EXPR":
                prev_e: SfpuExpr = stages_rev[-1][1]
                # Replace leaf var("x") in prev_e with cur(var("x")).
                cur_shallow = SfpuExpr(cur.op, (var("x"),), cur.const, cur.const2, cur.name)

                def _subst_x(node: SfpuExpr, repl: SfpuExpr) -> SfpuExpr:
                    if node.op == "VAR" and node.name == "x":
                        return repl
                    return SfpuExpr(node.op, tuple(_subst_x(a, repl) for a in node.args), node.const, node.const2, node.name)

                stages_rev[-1] = ("EXPR", _subst_x(prev_e, cur_shallow))
            else:
                stages_rev.append(("EXPR", SfpuExpr(cur.op, (var("x"),), cur.const, cur.const2, cur.name)))
            cur = cur.args[0]
            continue
        stages_rev.append(("EXPR", cur))
        break
    stages_rev.reverse()
    return stages_rev


def compile_model_sfpu_library(schedule: Any) -> Tuple[str, str, str, Dict[int, int]]:
    """Synthesize model-specialized 32-lane Hardware SFPU kernels for ALL custom DAGs in `schedule`.

    Returns:
      (sfpu_src, host_proxy_header, trisc_dispatch_header, step_idx_to_custom_act_code)
    """
    layers = getattr(schedule, "layers", [])
    sfpu_base, host_base = _build_sfpu_library(
        need_gelu=any(getattr(lyr, "activation", "") == "GELU" for lyr in layers),
        need_silu=any(getattr(lyr, "activation", "") == "SILU" for lyr in layers),
        need_relu=any(getattr(lyr, "activation", "") == "RELU" for lyr in layers),
        need_hard_swish=False,
        need_swiglu=any(getattr(lyr, "activation", "") == "SWIGLU_GU" for lyr in layers),
        need_geglu=any(getattr(lyr, "activation", "") == "GEGLU_GU" for lyr in layers),
        need_attn_fpu=any(
            getattr(lyr, "op_kind", "") == "FLASH_ATTN" and bool(getattr(lyr, "attn_fpu", False))
            for lyr in layers
        ),
    )
    custom_sfpu_lines: List[str] = ["", "# Model-specialized auto-compiled SFPU DAG kernels."]
    custom_host_lines: List[str] = ["", "// Model-specialized bit-exact host SFPU DAG evaluators."]
    prim_wrapper_defs: List[str] = []
    unary_wrapper_defs: List[str] = []
    dual_wrapper_defs: List[str] = []
    unary_dispatch_cases: List[str] = []
    dual_dispatch_cases: List[str] = []
    unary_host_cases: List[str] = []
    dual_host_cases: List[str] = []

    used_prims: List[str] = []
    need_l0_io = False

    def _ensure_prim(prim_op: str) -> str:
        nonlocal need_l0_io
        need_l0_io = True
        pname = f"at_sfpu_prim_{prim_op.lower()}"
        if prim_op not in used_prims:
            used_prims.append(prim_op)
            helper_fn = _SHARED_SFPU_PRIMS[prim_op]
            custom_sfpu_lines.extend([
                "@sfpu(inputs={'x': 0}, outputs={'y': 7})",
                f"def {pname}_l0(x):",
                f"    y = {helper_fn}(x)",
                "    return y",
                "",
            ])
            prim_wrapper_defs.extend([
                f'[[gnu::noinline, gnu::optimize("Os")]] static void {pname}(void) {{',
                f"    {pname}_l0();",
                "    TTI_SFPMOV(0u, 7u, 0u, 2u);",
                "}",
            ])
        return pname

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
                custom_sfpu_lines.append(f"def {fname}_step(g_row, u_row):")
                custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(g_row), sfpload(u_row)), g_row)")
                custom_sfpu_lines.append("")

                dual_wrapper_defs.extend([
                    f'[[gnu::noinline, gnu::optimize("Os")]] static void {fname}(uint32_t g_row, uint32_t u_row) {{',
                    "    for (uint32_t off = 0u; off < 4u; off += 2u) {",
                    f"        {fname}_step(g_row + off, u_row + off);",
                    "    }",
                    "}",
                ])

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
                stages = _decompose_unary_spine(expr)
                uses_shared_prim = any(kind == "PRIM" for kind, _ in stages)
                if uses_shared_prim:
                    need_l0_io = True
                    call_lines: List[str] = ["        at_sfpu_load_l0(row + off);"]
                    for s_idx, (kind, payload) in enumerate(stages):
                        if kind == "PRIM":
                            pname = _ensure_prim(str(payload))
                            call_lines.append(f"        {pname}();")
                        else:
                            sub_e: SfpuExpr = payload
                            if sub_e.op == "VAR" and sub_e.name == "x":
                                continue
                            sname = f"{fname}_s{s_idx}"
                            se = _SfpuEmitter()
                            res_var = se.emit(sub_e)
                            custom_sfpu_lines.append("@sfpu_helper()")
                            custom_sfpu_lines.append(f"def {sname}_half(x):")
                            custom_sfpu_lines.extend(se.lines)
                            custom_sfpu_lines.append(f"    return {res_var}")
                            custom_sfpu_lines.append("")
                            custom_sfpu_lines.append("@sfpu(inputs={'x': 0}, outputs={'y': 7})")
                            custom_sfpu_lines.append(f"def {sname}_l0(x):")
                            custom_sfpu_lines.append(f"    y = {sname}_half(x)")
                            custom_sfpu_lines.append("    return y")
                            custom_sfpu_lines.append("")
                            call_lines.append(f"        {sname}_l0();")
                            call_lines.append("        TTI_SFPMOV(0u, 7u, 0u, 2u);")
                    call_lines.append("        at_sfpu_store_l0(row + off);")
                    unary_wrapper_defs.extend([
                        f'[[gnu::noinline, gnu::optimize("Os")]] static void {fname}(uint32_t row) {{',
                        "    for (uint32_t off = 0u; off < 4u; off += 2u) {",
                        *call_lines,
                        "    }",
                        "}",
                    ])
                else:
                    se = _SfpuEmitter()
                    res_var = se.emit(expr)
                    custom_sfpu_lines.append("@sfpu_helper()")
                    custom_sfpu_lines.append(f"def {fname}_half(x):")
                    custom_sfpu_lines.extend(se.lines)
                    custom_sfpu_lines.append(f"    return {res_var}")
                    custom_sfpu_lines.append("")
                    custom_sfpu_lines.append("@sfpu(offsets=('row',))")
                    custom_sfpu_lines.append(f"def {fname}_step(row):")
                    custom_sfpu_lines.append(f"    sfpstore({fname}_half(sfpload(row)), row)")
                    custom_sfpu_lines.append("")

                    unary_wrapper_defs.extend([
                        f'[[gnu::noinline, gnu::optimize("Os")]] static void {fname}(uint32_t row) {{',
                        "    for (uint32_t off = 0u; off < 4u; off += 2u) {",
                        f"        {fname}_step(row + off);",
                        "    }",
                        "}",
                    ])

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

    if need_l0_io:
        custom_sfpu_lines[2:2] = [
            "@sfpu(offsets=('row',), outputs={'x': 0})",
            "def at_sfpu_load_l0(row):",
            "    x = sfpload(row)",
            "    return x",
            "",
            "@sfpu(offsets=('row',), inputs={'x': 0})",
            "def at_sfpu_store_l0(row, x):",
            "    sfpstore(x, row)",
            "",
        ]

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
        "// Auto-generated custom 32-lane hardware SFPU dispatch macros for TRISC1.",
        "#pragma once",
        *prim_wrapper_defs,
        *unary_wrapper_defs,
        *dual_wrapper_defs,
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
