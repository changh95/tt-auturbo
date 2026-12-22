# SPDX-License-Identifier: Apache-2.0
"""Unit and Gate 0 verification tests for the Milestone M2 TRISC microkernel.

Verifies:
  1. Blackhole ``TT_OP_REPLAY`` bitfield encoding in ``runtime/third_party/ckernel_ops.h``
     and exact ``MVMUL`` instruction-stream equivalence of the full-K-quad replay macro
     (``quad_insns = 4 * phases * g8 <= 32``) across ``g8 in 1..8``, ``phases in 1..4``.
  2. SFPI compilation of ``trisc0``, ``trisc1``, and ``trisc2`` with ``-Wall -Wextra -Werror``,
     binary size bounds from ``targets/blackhole_p150/spec.json``, zero SFPU interlock hazards
     (``tools/sfpu.py``), zero banned FP instructions, bounded stack (``tools/check_stack.py``),
     and disassembled full-quad ``REPLAY`` / native BF16 ``PACR`` stride emission.
  3. Bit-exact host C++20 parity of ``at_bh_pack_bf16`` (``runtime/auturbo_math.h``) against
     Blackhole hardware ``PACR`` FP32->BF16 rounding semantics (``cfg(70u, 0x00000551u)``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

from emitter.sfpu_codegen import default_sfpu_kernel_library

ROOT = Path(__file__).resolve().parent.parent
RT_DIR = ROOT / "runtime"
TOOLS_DIR = ROOT / "tools"
SPEC_PATH = ROOT / "targets/blackhole_p150/spec.json"

# Blackhole REPLAY hardware encoding constants (opcode 0x04):
#   bits 31:24 = opcode (0x04)
#   bits 23:19 = unused (must be 0)
#   bits 18:14 = start_idx (5 bits, 0..31)
#   bits 13:10 = unused (must be 0)
#   bits  9:4  = len (6 bits, 1..32 valid; 0 encodes 64 and is UB with load=1,exec=0)
#   bits  3:2  = unused (must be 0)
#   bit   1    = execute_while_loading (1 bit)
#   bit   0    = load_mode (1 bit)
BH_REPLAY_OPCODE = 0x04
BH_REPLAY_BUF_ENTRIES = 32
BH_REPLAY_UNUSED_MASK = 0x00F83C0C


def _encode_tt_op_replay(
    start_idx: int, length: int, exec_while_loading: int, load_mode: int
) -> int:
    return (
        (BH_REPLAY_OPCODE << 24)
        | (start_idx << 14)
        | (length << 4)
        | (exec_while_loading << 1)
        | load_mode
    )


def _encode_tt_op_mvmul(
    clear_dvalid: int, instr_mod19: int, addr_mode: int, dst: int
) -> int:
    return (
        (0x26 << 24)
        | (clear_dvalid << 22)
        | (instr_mod19 << 19)
        | (addr_mode << 14)
        | dst
    )


def _expand_quad_replay(g8: int, phases: int, k_tiles: int) -> List[int]:
    """Simulate full-K-quad replay recording and playback from trisc_auturbo.cpp."""
    d_last = (g8 - 1) * 8
    quad_insns = 4 * phases * g8
    assert 1 <= quad_insns <= BH_REPLAY_BUF_ENTRIES
    buf: List[int] = []
    for j in range(4):
        for _ph in range(phases - 1):
            for i in range(g8 - 1):
                buf.append(_encode_tt_op_mvmul(0, 0, 3, i * 8))
            buf.append(_encode_tt_op_mvmul(0, 0, 4, d_last))
        for i in range(g8 - 1):
            buf.append(_encode_tt_op_mvmul(0, 0, 3, i * 8))
        last_j = j == 3
        buf.append(_encode_tt_op_mvmul(3 if last_j else 2, 0, 7 if last_j else 6, d_last))
    assert len(buf) == quad_insns
    out: List[int] = []
    for _q in range(k_tiles >> 2):
        out.extend(buf)
    return out


def _expand_phase_baseline(g8: int, phases: int, k_tiles: int) -> List[int]:
    """Simulate the original phase-by-phase MVMUL stream for exact equivalence checking."""
    d_last = (g8 - 1) * 8
    sub_buf = [_encode_tt_op_mvmul(0, 0, 3, i * 8) for i in range(g8 - 1)]
    out: List[int] = []
    for _q in range(k_tiles >> 2):
        for j in range(4):
            for _ph in range(phases - 1):
                if g8 > 1:
                    out.extend(sub_buf)
                out.append(_encode_tt_op_mvmul(0, 0, 4, d_last))
            if g8 > 1:
                out.extend(sub_buf)
            last_j = j == 3
            out.append(_encode_tt_op_mvmul(3 if last_j else 2, 0, 7 if last_j else 6, d_last))
    return out


def test_replay_bitfield_encoding_and_quad_equivalence() -> None:
    """Verify TT_OP_REPLAY macro bitfields in ckernel_ops.h and quad MVMUL stream parity."""
    ckernel_text = (RT_DIR / "third_party/ckernel_ops.h").read_text(encoding="utf-8")
    m = re.search(
        r"#define\s+TT_OP_REPLAY\(start_idx,\s*len,\s*execute_while_loading,\s*load_mode\)\s*\\\n"
        r"\s*TT_OP\(0x04,\s*\(\(\(start_idx\)\s*<<\s*14\)\s*\+\s*\(\(len\)\s*<<\s*4\)\s*\+"
        r"\s*\(\(execute_while_loading\)\s*<<\s*1\)\s*\+\s*\(\(load_mode\)\s*<<\s*0\)\)\)",
        ckernel_text,
    )
    assert m is not None, "TT_OP_REPLAY definition in ckernel_ops.h changed unexpectedly"

    m_valid = re.search(
        r"#define\s+TT_REPLAY_VALID\(start_idx,\s*len,\s*execute_while_loading,\s*load_mode\)\s*\\\n"
        r"\s*\(ckernel::is_valid\(start_idx,\s*10\)\s*&&\s*ckernel::is_valid\(len,\s*10\)\s*&&"
        r"\s*ckernel::is_valid\(execute_while_loading,\s*3\)\s*&&\s*ckernel::is_valid\(load_mode,\s*1\)\)",
        ckernel_text,
    )
    assert m_valid is not None, "TT_REPLAY_VALID bitfield widths in ckernel_ops.h changed unexpectedly"

    # Verify trisc_auturbo.cpp enforces the 32-entry Blackhole replay threshold and BF16 stride.
    trisc_src = (RT_DIR / "trisc_auturbo.cpp").read_text(encoding="utf-8")
    assert "quad_insns = 4u * sd.phases * g8" in trisc_src
    assert "quad_insns <= 32u" in trisc_src
    assert "sd.out_format == AT_FMT_BF16" in trisc_src
    assert "g8 * 256u" in trisc_src and "g8 * 512u" in trisc_src

    # Verify Blackhole hardware encoding for all valid lengths 1..32 (including exact boundary len=32).
    for length in range(1, BH_REPLAY_BUF_ENTRIES + 1):
        for load_mode in (0, 1):
            word = _encode_tt_op_replay(0, length, 0, load_mode)
            assert (word >> 24) == BH_REPLAY_OPCODE
            assert (word & BH_REPLAY_UNUSED_MASK) == 0, f"Unused BH REPLAY bits set for len={length}: 0x{word:08x}"
            decoded_start = (word >> 14) & 0x3FF
            decoded_len = (word >> 4) & 0x3FF
            assert decoded_start == 0
            assert decoded_len == length
            assert decoded_start + decoded_len <= BH_REPLAY_BUF_ENTRIES

    # Exact bit pattern at boundary len=32 (g8=2 HiFi4, g8=4 HiFi2, g8=8 LoFi).
    assert _encode_tt_op_replay(0, 32, 0, 1) == 0x04000201
    assert _encode_tt_op_replay(0, 32, 0, 0) == 0x04000200

    # Verify full-quad eligibility matrix and exact MVMUL instruction-stream equivalence.
    covered_quad_configs = []
    for g8 in range(1, 9):
        for phases in range(1, 5):
            quad_insns = 4 * phases * g8
            if quad_insns <= BH_REPLAY_BUF_ENTRIES:
                covered_quad_configs.append((g8, phases, quad_insns))
                for k_tiles in (4, 8, 16):
                    assert _expand_quad_replay(g8, phases, k_tiles) == _expand_phase_baseline(
                        g8, phases, k_tiles
                    )
    # Must cover g8<=8 at LoFi, g8<=4 at HiFi2, g8<=2 at HiFi3 & HiFi4.
    assert (8, 1, 32) in covered_quad_configs
    assert (4, 2, 32) in covered_quad_configs
    assert (2, 2, 16) in covered_quad_configs
    assert (2, 3, 24) in covered_quad_configs
    assert (2, 4, 32) in covered_quad_configs
    assert (4, 3, 48) not in covered_quad_configs
    assert (8, 2, 64) not in covered_quad_configs


def test_sfpi_compile_and_gate0_trisc012(tmp_path: Path) -> None:
    """Compile trisc0/1/2 with SFPI and enforce Gate 0 (0 warnings, sizes, 0 hazards, 0 banned FP)."""
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    sfpi_root = Path(os.environ.get("SFPI_PATH", spec["toolchain"]["sfpi_default_path"]))
    sfpi_gxx = str(sfpi_root / "compiler/bin/riscv-tt-elf-g++")
    sfpi_objcopy = str(sfpi_root / "compiler/bin/riscv-tt-elf-objcopy")
    sfpi_objdump = str(sfpi_root / "compiler/bin/riscv-tt-elf-objdump")

    # 1. Compile default SFPU library through tools/sfpu.py (verifies 0 SFPU interlock hazards).
    sfpu_src_str, _ = default_sfpu_kernel_library()
    sfpu_src = tmp_path / "kernels_auturbo.sfpu"
    sfpu_inc = tmp_path / "kernels_auturbo_sfpu.inc"
    sfpu_src.write_text(sfpu_src_str, encoding="utf-8")
    (tmp_path / "sfpu_custom_dispatch_gen.h").write_text(
        "#pragma once\n"
        "#define AT_DISPATCH_CUSTOM_SFPU_UNARY(act, row) if (false) {} else {}\n"
        "#define AT_DISPATCH_CUSTOM_SFPU_DUAL(act, g_row, u_row) if (false) {} else {}\n",
        encoding="utf-8",
    )

    sfpu_run = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "sfpu.py"), str(sfpu_src), "-o", str(sfpu_inc)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sfpu_run.returncode == 0, f"tools/sfpu.py failed:\n{sfpu_run.stdout}\n{sfpu_run.stderr}"
    assert sfpu_inc.exists() and sfpu_inc.stat().st_size > 0

    # 2. Compile trisc0, trisc1, trisc2 with exact production SFPI flags (-Wall -Wextra -Werror).
    sfpi_opts = [
        "-O2",
        "-std=gnu++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-threadsafe-statics",
        "-ffreestanding",
        "-fno-builtin",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-fno-tree-loop-distribute-patterns",
        f"-mcpu={spec['toolchain']['mcpu']}",
        f"-march={spec['toolchain']['march']}",
        f"-mabi={spec['toolchain']['mabi']}",
        f"-I{tmp_path}",
        f"-I{RT_DIR}",
        f"-I{RT_DIR / 'third_party'}",
    ]
    banned_re = re.compile("|".join(spec["silicon_hazards"]["banned_fp_instructions"]))
    lay = spec["l1_layout_defaults"]
    disassemblies = {}

    for idx in (0, 1, 2):
        base = lay[f"trisc{idx}_base"]
        nbytes = lay[f"trisc{idx}_bytes"]
        elf = tmp_path / f"trisc{idx}_auturbo.elf"
        bin_path = tmp_path / f"trisc{idx}_auturbo.bin"

        res = subprocess.run(
            [
                sfpi_gxx,
                *sfpi_opts,
                "-Os",
                "-fcallgraph-info=su",
                f"-DTT_TRISC_INDEX={idx}u",
                "-nostdlib",
                f"-Wl,-T,{RT_DIR / 'trisc.ld'}",
                f"-Wl,--defsym=trisc_base=0x{base:x}",
                f"-Wl,--defsym=trisc_bytes=0x{nbytes:x}",
                "-Wl,--no-warn-rwx-segments",
                "-o",
                str(elf),
                str(RT_DIR / "trisc_entry.S"),
                str(RT_DIR / "trisc_auturbo.cpp"),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"SFPI compile failed for trisc{idx}:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Unexpected compiler diagnostics for trisc{idx}:\n{res.stderr}"

        # Verify zero banned FP instructions across the entire ELF.
        dis = subprocess.run(
            [sfpi_objdump, "-d", "-C", str(elf)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        disassemblies[idx] = dis
        banned_hit = banned_re.search(dis)
        assert banned_hit is None, f"Banned FP instruction '{banned_hit.group(0)}' in trisc{idx}"

        # Verify binary size fits strictly below spec.json limit and 32 B mailbox.
        subprocess.run([sfpi_objcopy, "-O", "binary", str(elf), str(bin_path)], check=True)
        bin_size = bin_path.stat().st_size
        assert 0 < bin_size <= nbytes - 32, (
            f"trisc{idx} binary {bin_size} B exceeds cap {nbytes - 32} B (slot {nbytes} B)"
        )

        # Verify call-chain stack fits inside TRISC's 4 KiB private SRAM (0xFFB00000..0xFFB01000).
        ci_file = tmp_path / f"trisc{idx}_auturbo.elf-trisc_auturbo.ci"
        stack_run = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "check_stack.py"), str(ci_file), "trisc_main", "4096"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert stack_run.returncode == 0, f"Stack check failed for trisc{idx}:\n{stack_run.stdout}\n{stack_run.stderr}"

    # 3. Inspect TRISC1 disassembly: confirm full-quad REPLAY opcode (0x04000000 / 0x04000001) emitted.
    dis1 = disassemblies[1]
    assert "strip_math_k_loop(" in dis1
    assert "lui\t" in dis1 and "0x4000" in dis1, "Expected TT_OP_REPLAY opcode 0x04000000 in TRISC1"
    assert "0xffe40" in dis1, "Expected direct TENSIX_INST_BASE store in strip_math_k_loop"
    # Verify both load_mode=1 (0x04000001) in run_strip_trisc1 and playback in strip_math_k_loop.
    assert "# 4000001" in dis1, "Expected TT_OP_REPLAY load_mode=1 (0x04000001) in TRISC1"

    # 4. Inspect TRISC2 disassembly: confirm BF16 (g8 << 8 = 256) and FP32 (g8 << 9 = 512) strides.
    dis2 = disassemblies[2]
    assert re.search(r"slli\s+\w+,\w+,0x9", dis2), "Expected FP32 strip stride (g8 * 512) in TRISC2"
    assert re.search(r"slli\s+\w+,\w+,0x8", dis2), "Expected BF16 strip stride (g8 * 256) in TRISC2"


def test_at_bh_pack_bf16_hardware_pacr_semantics(tmp_path: Path) -> None:
    """Compile and run a host C++20 test checking at_bh_pack_bf16 against BH PACR edge cases."""
    cpp_src = tmp_path / "test_bh_pack_bf16.cpp"
    exe = tmp_path / "test_bh_pack_bf16"
    cpp_src.write_text(
        r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "auturbo_math.h"

// Exact Blackhole hardware PACR FP32->BF16 model (cfg(70u, 0x00000551u), pack_fmt_conv_mode=0x155).
static uint16_t ref_bh_pacr_bf16(uint32_t raw_bits) {
    uint32_t v = raw_bits;
    if ((v & 0x7FFFFFFFu) > 0x7F800000u) {
        v = (v & 0x80000000u) | 0x7F800000u;
    }
    v = (v + 0x8000u) >> 16;
    if ((v & 0x7FFFu) < 0x80u) {
        v = 0u;
    }
    return uint16_t(v);
}

static void check_case(const char *name, uint32_t bits, uint16_t expected) {
    const uint16_t got = at_bh_pack_bf16(q4_float(bits));
    const uint16_t ref = ref_bh_pacr_bf16(bits);
    if (got != expected || got != ref) {
        std::fprintf(stderr, "FAIL %s: in=0x%08x got=0x%04x expected=0x%04x ref=0x%04x\n",
                     name, bits, got, expected, ref);
        std::exit(1);
    }
}

int main() {
    // 1. Normal values (exact, round down, round up).
    check_case("pos_one",           0x3F800000u, 0x3F80u);
    check_case("neg_one",           0xBF800000u, 0xBF80u);
    check_case("pos_just_below_half", 0x3F807FFFu, 0x3F80u);
    check_case("neg_just_below_half", 0xBF807FFFu, 0xBF80u);
    check_case("pos_above_half",    0x3F808001u, 0x3F81u);
    check_case("neg_above_half",    0xBF808001u, 0xBF81u);

    // 2. Tie-at-half (+0x8000): round-half-away-from-zero regardless of LSB parity!
    check_case("pos_tie_even_lsb",  0x3F808000u, 0x3F81u);
    check_case("pos_tie_odd_lsb",   0x3F818000u, 0x3F82u);
    check_case("neg_tie_even_lsb",  0xBF808000u, 0xBF81u);
    check_case("neg_tie_odd_lsb",   0xBF818000u, 0xBF82u);

    // Confirm deliberate divergence vs IEEE RNE at_pack_bf16 on even-LSB tie:
    if (at_pack_bf16(q4_float(0x3F808000u)) != 0x3F80u) {
        std::fprintf(stderr, "FAIL RNE sanity check on at_pack_bf16\n");
        return 1;
    }

    // 3. Subnormal flush-to-zero (< 0x80 after rounding) and exact boundary promotion.
    check_case("pos_subnormal_tiny",     0x00000001u, 0x0000u);
    check_case("pos_subnormal_max_ftz",  0x007F7FFFu, 0x0000u);
    check_case("neg_subnormal_max_ftz",  0x807F7FFFu, 0x0000u);
    check_case("pos_subnormal_promote",  0x007F8000u, 0x0080u);
    check_case("neg_subnormal_promote",  0x807F8000u, 0x8080u);
    check_case("pos_min_normal",         0x00800000u, 0x0080u);
    check_case("neg_min_normal",         0x80800000u, 0x8080u);

    // 4. Positive and negative zero both flush to +0x0000 on BH PACR.
    check_case("pos_zero",          0x00000000u, 0x0000u);
    check_case("neg_zero",          0x80000000u, 0x0000u);

    // 5. Inf, NaN -> Inf clamp (preserving sign bit), and max-finite overflow to Inf.
    check_case("pos_inf",           0x7F800000u, 0x7F80u);
    check_case("neg_inf",           0xFF800000u, 0xFF80u);
    check_case("pos_qnan",          0x7FC00000u, 0x7F80u);
    check_case("neg_qnan",          0xFFC00000u, 0xFF80u);
    check_case("pos_snan",          0x7F800001u, 0x7F80u);
    check_case("neg_snan",          0xFFFFFFFFu, 0xFF80u);
    check_case("pos_max_finite_ovf", 0x7F7FFFFFu, 0x7F80u);
    check_case("neg_max_finite_ovf", 0xFF7FFFFFu, 0xFF80u);
    check_case("pos_max_bf16_keep",  0x7F7F7FFFu, 0x7F7Fu);
    check_case("neg_max_bf16_keep",  0xFF7F7FFFu, 0xFF7Fu);

    // 6. Deterministic pseudo-random sweep across 10,000 bit patterns (all exponents & mantissas).
    uint32_t state = 0x13579BDFu;
    for (uint32_t i = 0u; i < 10000u; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const uint16_t got = at_bh_pack_bf16(q4_float(state));
        const uint16_t ref = ref_bh_pacr_bf16(state);
        if (got != ref) {
            std::fprintf(stderr, "FAIL sweep[%u]: in=0x%08x got=0x%04x ref=0x%04x\n",
                         i, state, got, ref);
            return 1;
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )

    cxx = os.environ.get("CXX", "g++")
    comp = subprocess.run(
        [
            cxx,
            "-O2",
            "-std=gnu++20",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-int-to-pointer-cast",
            f"-I{RT_DIR}",
            f"-I{RT_DIR / 'third_party'}",
            str(cpp_src),
            str(RT_DIR / "third_party/q4_math_host.cpp"),
            "-lm",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Host C++20 compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Host C++20 test failed:\n{run.stdout}\n{run.stderr}"


def test_ckernel_replay_expander_cpp_host_simulation(tmp_path: Path) -> None:
    """Verify actual C++ TT_OP_REPLAY/TT_OP_MVMUL macros through a Blackhole 32-entry replay expander."""
    cpp_src = tmp_path / "test_replay_sim.cpp"
    exe = tmp_path / "test_replay_sim"
    cpp_src.write_text(
        r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "third_party/ckernel_ops.h"
#include "auturbo_fw_abi.h"

namespace ckernel {
static inline bool is_valid(uint32_t v, uint32_t bits) {
    return bits >= 32u || (v < (1u << bits));
}
} // namespace ckernel

struct BhReplayExpander {
    static constexpr uint32_t kBufEntries = 32u;
    uint32_t buf[kBufEntries] = {};
    uint32_t rec_idx = 0u;
    uint32_t rec_left = 0u;
    std::vector<uint32_t> fifo;

    void push(uint32_t inst) {
        if (rec_left > 0u) {
            if ((inst >> 24) == 0x04u) {
                std::fprintf(stderr, "FAIL nested REPLAY inside REPLAY buffer: 0x%08x\n", inst);
                std::exit(1);
            }
            buf[rec_idx++] = inst;
            --rec_left;
            return;
        }
        if ((inst >> 24) == 0x04u) {
            if ((inst & 0x00F83C0Cu) != 0u) {
                std::fprintf(stderr, "FAIL unused BH REPLAY bits set: 0x%08x\n", inst);
                std::exit(1);
            }
            const uint32_t load_mode = inst & 1u;
            const uint32_t exec_while = (inst >> 1) & 1u;
            const uint32_t len = (inst >> 4) & 0x3FFu;
            const uint32_t start_idx = (inst >> 14) & 0x3FFu;
            if (!load_mode && exec_while) {
                std::fprintf(stderr, "FAIL exec_while without load_mode: 0x%08x\n", inst);
                std::exit(1);
            }
            if (len == 0u || start_idx + len > kBufEntries) {
                std::fprintf(stderr, "FAIL invalid BH REPLAY bounds start=%u len=%u\n", start_idx, len);
                std::exit(1);
            }
            if (load_mode) {
                rec_idx = start_idx;
                rec_left = len;
            } else {
                for (uint32_t i = 0u; i < len; ++i) {
                    fifo.push_back(buf[start_idx + i]);
                }
            }
            return;
        }
        fifo.push_back(inst);
    }
};

int main() {
    static_assert(AT_FMT_FP32 == 0u, "AT_FMT_FP32 must be 0");
    static_assert(AT_FMT_BF16 == 5u, "AT_FMT_BF16 must be 5");
    static_assert(sizeof(AuturboStripDesc) == 64u, "AuturboStripDesc must be 64 B");

    for (uint32_t g8 = 1u; g8 <= 8u; ++g8) {
        for (uint32_t phases = 1u; phases <= 4u; ++phases) {
            const uint32_t d_last = (g8 - 1u) * 8u;
            const uint32_t quad_insns = 4u * phases * g8;
            const bool use_quad_replay = (quad_insns > 0u && quad_insns <= 32u);
            const uint32_t k_tiles = 12u; // 3 quads

            BhReplayExpander sim;
            if (use_quad_replay) {
                if (!TT_REPLAY_VALID(0u, quad_insns, 0u, 1u)) return 1;
                sim.push(TT_OP_REPLAY(0u, quad_insns, 0u, 1u));
                for (uint32_t j = 0u; j < 4u; ++j) {
                    for (uint32_t ph = 0u; ph + 1u < phases; ++ph) {
                        for (uint32_t i = 0u; i + 1u < g8; ++i) {
                            if (!TT_MVMUL_VALID(0u, 0u, 3u, i * 8u)) return 1;
                            sim.push(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                        }
                        sim.push(TT_OP_MVMUL(0u, 0u, 4u, d_last));
                    }
                    for (uint32_t i = 0u; i + 1u < g8; ++i) {
                        sim.push(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                    }
                    const bool last_j = (j == 3u);
                    sim.push(TT_OP_MVMUL(last_j ? 3u : 2u, 0u, last_j ? 7u : 6u, d_last));
                }
                for (uint32_t q = 0u; q < (k_tiles >> 2); ++q) {
                    sim.push(TT_OP_REPLAY(0u, quad_insns, 0u, 0u));
                }
            } else {
                if (g8 > 1u) {
                    const uint32_t cnt = g8 - 1u;
                    sim.push(TT_OP_REPLAY(0u, cnt, 0u, 1u));
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        sim.push(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                    }
                }
                for (uint32_t q = 0u; q < (k_tiles >> 2); ++q) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        for (uint32_t ph = 0u; ph + 1u < phases; ++ph) {
                            if (g8 > 1u) sim.push(TT_OP_REPLAY(0u, g8 - 1u, 0u, 0u));
                            sim.push(TT_OP_MVMUL(0u, 0u, 4u, d_last));
                        }
                        if (g8 > 1u) sim.push(TT_OP_REPLAY(0u, g8 - 1u, 0u, 0u));
                        const bool last_j = (j == 3u);
                        sim.push(TT_OP_MVMUL(last_j ? 3u : 2u, 0u, last_j ? 7u : 6u, d_last));
                    }
                }
            }

            if (sim.rec_left != 0u) {
                std::fprintf(stderr, "FAIL incomplete REPLAY load for g8=%u phases=%u\n", g8, phases);
                return 1;
            }

            // Build direct unrolled reference MVMUL stream.
            std::vector<uint32_t> ref;
            for (uint32_t q = 0u; q < (k_tiles >> 2); ++q) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    for (uint32_t ph = 0u; ph + 1u < phases; ++ph) {
                        for (uint32_t i = 0u; i + 1u < g8; ++i) {
                            ref.push_back(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                        }
                        ref.push_back(TT_OP_MVMUL(0u, 0u, 4u, d_last));
                    }
                    for (uint32_t i = 0u; i + 1u < g8; ++i) {
                        ref.push_back(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                    }
                    const bool last_j = (j == 3u);
                    ref.push_back(TT_OP_MVMUL(last_j ? 3u : 2u, 0u, last_j ? 7u : 6u, d_last));
                }
            }

            if (sim.fifo != ref) {
                std::fprintf(stderr, "FAIL MVMUL stream mismatch for g8=%u phases=%u (got=%zu ref=%zu)\n",
                             g8, phases, sim.fifo.size(), ref.size());
                return 1;
            }
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )

    cxx = os.environ.get("CXX", "g++")
    comp = subprocess.run(
        [
            cxx,
            "-O2",
            "-std=gnu++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{RT_DIR}",
            f"-I{RT_DIR / 'third_party'}",
            str(cpp_src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Host C++20 compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Replay simulation test failed:\n{run.stdout}\n{run.stderr}"
