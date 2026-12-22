# SPDX-License-Identifier: Apache-2.0
"""Milestone M3 tooling verification suite.

Tests:
  1. ``runtime/auturbo_proxy_omp.h``: C++20 ``-O3 -fopenmp -ffp-contract=off`` vs
     single-threaded (no ``-fopenmp`` and 1-thread) 0-bit-diff parity across
     ``strip_mvmul`` (BF16/BFP8/BFP4 + K>4096), ``pool2d``, ``resize``,
     ``grid_sample``, ``gather``, and ``adarms_norm``, plus OpenMP speedup.
  2. ``tools/check_reads.py --dual-noc``: backward compatibility, real compiled
     BRISC + NCRISC ELF verification, and negative synthetic disassembly + source
     tests catching cross-NoC guard mismatches (NoC 0 <-> NoC 1) as ``U``.
  3. ``tools/hierarchical_sim.py``: CLI ``--help``, equivalence-class extraction on
     24-layer synthetic Transformer and CNN graphs, and live Tier-1 ``ttsim-race``
     execution asserting ``bit_diffs == 0`` and ``< 30 s`` wall time.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auturbo import cmd_compile_graph
from frontend.export_torch import export_pytorch_model, tt_auturbo_rope
from frontend.fold_fp32 import eval_at_graph_fp32
import tools.check_reads as check_reads
from tools.hierarchical_sim import (
    classify_graph_nodes,
    extract_micro_slice_graph,
    run_hierarchical_ttsim,
    unique_equivalence_classes,
)


_OMP_HARNESS_CPP = r'''
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "auturbo_proxy_omp.h"

namespace {

uint32_t lcg_next(uint32_t &s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f32(uint32_t &s, float scale = 1.0f) {
    const uint32_t u = lcg_next(s);
    const float v = (static_cast<float>(u >> 8) / 16777216.0f) * 2.0f - 1.0f;
    return v * scale;
}

uint64_t fnv1a_bits(const float *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = std::bit_cast<uint32_t>(p[i]);
        h ^= static_cast<uint64_t>(b & 0xFFu);        h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((b >> 8) & 0xFFu); h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((b >> 16) & 0xFFu);h *= 1099511628211ull;
        h ^= static_cast<uint64_t>((b >> 24) & 0xFFu);h *= 1099511628211ull;
    }
    return h;
}

// Naive reference single-threaded strip MVMUL (r-outer, k-inner) matching emitter/emit_p150.py.
void ref_strip_mvmul_serial(const uint16_t *x_bf16, const uint8_t *strips, float *out,
                            uint32_t m_logical, uint32_t n_logical, uint32_t k_padded,
                            uint32_t fmt, uint32_t fidelity,
                            const float *bias, const float *residual,
                            uint32_t act_kind, bool pack_bh_bf16) {
    const uint32_t kt = k_padded >> 4;
    const uint32_t n_strips = (n_logical + 15u) >> 4;
    const size_t sb = at_proxy_strip_bytes(kt, fmt);
    uint32_t a_face[16][16];
    uint32_t b_row[16];
    for (uint32_t s = 0u; s < n_strips; ++s) {
        const uint8_t *strip = strips + static_cast<size_t>(s) * sb;
        for (uint32_t r = 0u; r < m_logical; ++r) {
            uint32_t dst[16] = {};
            const uint16_t *xr = x_bf16 + static_cast<size_t>(r) * k_padded;
            for (uint32_t k = 0u; k < kt; ++k) {
                at_proxy_unpack_strip_face_srca(strip, kt, k, fmt, a_face);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    b_row[i] = static_cast<uint32_t>(xr[k * 16u + i]) << 3;
                }
                for (uint32_t ph = 0u; ph < fidelity; ++ph) {
                    tt_mvmul_row_phase(a_face, b_row, ph, dst);
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t c_idx = s * 16u + i;
                if (c_idx >= n_logical) continue;
                float v = q4_float(dst[i]);
                if (bias) v = q4_add(v, bias[c_idx]);
                if (act_kind != AT_ACT_NONE) v = at_apply_activation(v, act_kind);
                if (residual) v = q4_add(v, residual[static_cast<size_t>(r) * n_logical + c_idx]);
                if (pack_bh_bf16) v = at_bf16_to_f32(at_bh_pack_bf16(v));
                out[static_cast<size_t>(r) * n_logical + c_idx] = v;
            }
        }
    }
}

size_t count_bit_diffs(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 999999u;
    size_t diffs = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            ++diffs;
        }
    }
    return diffs;
}

void write_dump(const std::string &path, const std::vector<float> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

std::vector<float> read_dump(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

std::vector<uint8_t> make_random_strips(uint32_t &seed, uint32_t n_strips, uint32_t kt, uint32_t fmt) {
    const size_t sb = at_proxy_strip_bytes(kt, fmt);
    std::vector<uint8_t> buf(static_cast<size_t>(n_strips) * sb, 0u);
    if (fmt == AT_FMT_BF16) {
        auto *p16 = reinterpret_cast<uint16_t *>(buf.data());
        for (size_t i = 0; i < buf.size() / 2u; ++i) {
            p16[i] = at_pack_bf16(rand_f32(seed, 0.25f));
        }
        return buf;
    }
    for (uint32_t s = 0u; s < n_strips; ++s) {
        uint8_t *strip = buf.data() + static_cast<size_t>(s) * sb;
        for (uint32_t kb = 0u; kb < kt; kb += 256u) {
            const uint32_t kc = (kt - kb < 256u) ? (kt - kb) : 256u;
            uint8_t *blk = strip + static_cast<size_t>(kb) * ((fmt == AT_FMT_BFP8) ? 272u : 144u);
            for (uint32_t i = 0u; i < kc * 16u; ++i) {
                blk[i] = static_cast<uint8_t>(122u + (lcg_next(seed) % 8u));
            }
            const size_t dat_bytes = static_cast<size_t>(kc) * ((fmt == AT_FMT_BFP8) ? 256u : 128u);
            uint8_t *dat = blk + static_cast<size_t>(kc) * 16u;
            for (size_t i = 0; i < dat_bytes; ++i) {
                dat[i] = static_cast<uint8_t>(lcg_next(seed) & 0xFFu);
            }
        }
    }
    return buf;
}

} // namespace

int main(int argc, char **argv) {
    std::string dump_path;
    std::string ref_path;
    int bench_iters = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
        else if (a == "--compare" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench_iters = std::atoi(argv[++i]);
    }

    uint32_t seed = 20261222u;
    std::vector<float> all_outputs;
    auto append_out = [&](const std::vector<float> &v) {
        all_outputs.insert(all_outputs.end(), v.begin(), v.end());
    };

    // 1. strip_mvmul across BF16, BFP8, BFP4 (including K=4608 > 4096 substrip chunking + bias + act + res + bh_bf16).
    size_t ref_diffs_total = 0u;
    struct MvmulCase { uint32_t m, n, k, fmt, fid, act; bool bh_bf16; };
    const MvmulCase cases[] = {
        {24u, 80u, 128u, AT_FMT_BF16, 2u, AT_ACT_GELU, false},
        {32u, 96u, 192u, AT_FMT_BFP8, 2u, AT_ACT_SILU, true},
        {19u, 60u, 128u, AT_FMT_BFP4, 1u, AT_ACT_RELU, false},
        {8u,  48u, 4608u, AT_FMT_BFP8, 2u, AT_ACT_NONE, false},
    };
    for (const auto &tc : cases) {
        const uint32_t kt = tc.k >> 4;
        const uint32_t n_strips = (tc.n + 15u) >> 4;
        std::vector<float> x_f32(static_cast<size_t>(tc.m) * tc.k);
        for (float &v : x_f32) v = rand_f32(seed, 0.2f);
        std::vector<uint16_t> x_bf16(x_f32.size());
        at_proxy_pack_bf16_rows_omp(x_f32.data(), x_bf16.data(), tc.m, tc.k, tc.k, false);
        auto strips = make_random_strips(seed, n_strips, kt, tc.fmt);
        std::vector<float> bias(tc.n);
        for (float &v : bias) v = rand_f32(seed, 0.1f);
        std::vector<float> res(static_cast<size_t>(tc.m) * tc.n);
        for (float &v : res) v = rand_f32(seed, 0.15f);

        std::vector<float> out_omp(static_cast<size_t>(tc.m) * tc.n, 0.0f);
        std::vector<float> out_ref(static_cast<size_t>(tc.m) * tc.n, 0.0f);
        at_proxy_strip_mvmul_omp(x_bf16.data(), strips.data(), out_omp.data(),
                                 tc.m, tc.n, tc.k, tc.fmt, tc.fid,
                                 bias.data(), res.data(), tc.act, tc.bh_bf16);
        ref_strip_mvmul_serial(x_bf16.data(), strips.data(), out_ref.data(),
                               tc.m, tc.n, tc.k, tc.fmt, tc.fid,
                               bias.data(), res.data(), tc.act, tc.bh_bf16);
        ref_diffs_total += count_bit_diffs(out_omp, out_ref);
        append_out(out_omp);
    }

    // 2. pool2d (MaxPool2d, AvgPool2d exclude-pad, AvgPool2d include-pad).
    {
        const uint32_t hi = 16u, wi = 16u, c = 24u, ho = 8u, wo = 8u;
        std::vector<float> x(static_cast<size_t>(hi) * wi * c);
        for (float &v : x) v = rand_f32(seed, 2.0f);
        for (uint32_t mode : {AT_POOL_MAX, AT_POOL_AVG, AT_POOL_AVG_INCLUDE_PAD}) {
            std::vector<float> y(static_cast<size_t>(ho) * wo * c, 0.0f);
            at_proxy_pool2d_f32(x.data(), y.data(), hi, wi, c, ho, wo, 3u, 3u, 2u, 2u, 1u, 1u, mode);
            append_out(y);
        }
    }

    // 3. resize (Nearest and Bilinear, align_corners=false and true).
    {
        const uint32_t hi = 10u, wi = 12u, c = 16u, ho = 20u, wo = 24u;
        std::vector<float> x(static_cast<size_t>(hi) * wi * c);
        for (float &v : x) v = rand_f32(seed, 1.5f);
        for (uint32_t mode : {AT_RESIZE_NEAREST, AT_RESIZE_BILINEAR}) {
            for (bool ac : {false, true}) {
                std::vector<float> y(static_cast<size_t>(ho) * wo * c, 0.0f);
                at_proxy_resize_f32(x.data(), y.data(), hi, wi, c, ho, wo, mode, ac);
                append_out(y);
            }
        }
    }

    // 4. grid_sample (zeros and border, align_corners=false and true, including OOB coords).
    {
        const uint32_t hi = 12u, wi = 12u, c = 16u, ho = 10u, wo = 10u;
        std::vector<float> x(static_cast<size_t>(hi) * wi * c);
        for (float &v : x) v = rand_f32(seed, 1.0f);
        std::vector<float> grid(static_cast<size_t>(ho) * wo * 2u);
        for (float &v : grid) v = rand_f32(seed, 1.25f);
        for (uint32_t pad : {AT_GRID_PAD_ZEROS, AT_GRID_PAD_BORDER}) {
            for (bool ac : {false, true}) {
                std::vector<float> y(static_cast<size_t>(ho) * wo * c, 0.0f);
                at_proxy_grid_sample_f32(x.data(), grid.data(), y.data(), hi, wi, c, ho, wo, pad, ac);
                append_out(y);
            }
        }
    }

    // 5. gather (positive + negative indices).
    {
        const uint32_t n_rows = 64u, width = 32u, n_idx = 48u;
        std::vector<float> table(static_cast<size_t>(n_rows) * width);
        for (float &v : table) v = rand_f32(seed, 3.0f);
        std::vector<int32_t> idx(n_idx);
        for (uint32_t i = 0u; i < n_idx; ++i) {
            const int32_t r = static_cast<int32_t>(lcg_next(seed) % n_rows);
            idx[i] = (i & 3u) == 0u ? (r - static_cast<int32_t>(n_rows)) : r;
        }
        std::vector<float> y(static_cast<size_t>(n_idx) * width, 0.0f);
        at_proxy_gather_f32(table.data(), idx.data(), y.data(), n_rows, width, n_idx);
        append_out(y);
    }

    // 6. adarms_norm (broadcast + per-row conditioning with weight).
    {
        const uint32_t m = 32u, k = 128u;
        std::vector<float> x(static_cast<size_t>(m) * k);
        std::vector<float> scale_b(k), shift_b(k), weight(k);
        std::vector<float> scale_r(static_cast<size_t>(m) * k), shift_r(static_cast<size_t>(m) * k);
        for (float &v : x) v = rand_f32(seed, 1.0f);
        for (float &v : scale_b) v = rand_f32(seed, 0.25f);
        for (float &v : shift_b) v = rand_f32(seed, 0.25f);
        for (float &v : weight) v = 0.5f + rand_f32(seed, 0.2f);
        for (float &v : scale_r) v = rand_f32(seed, 0.25f);
        for (float &v : shift_r) v = rand_f32(seed, 0.25f);
        std::vector<float> y1(static_cast<size_t>(m) * k, 0.0f);
        std::vector<float> y2(static_cast<size_t>(m) * k, 0.0f);
        at_proxy_adarms_norm_f32(x.data(), scale_b.data(), shift_b.data(), y1.data(), m, k, 1e-5f, nullptr, false);
        at_proxy_adarms_norm_f32(x.data(), scale_r.data(), shift_r.data(), y2.data(), m, k, 1e-5f, weight.data(), true);
        append_out(y1);
        append_out(y2);
    }

    const uint64_t hash = fnv1a_bits(all_outputs.data(), all_outputs.size());
    size_t cross_diffs = 0u;
    if (!dump_path.empty()) {
        write_dump(dump_path, all_outputs);
    }
    if (!ref_path.empty()) {
        const auto ref = read_dump(ref_path);
        cross_diffs = count_bit_diffs(all_outputs, ref);
    }

    double bench_ms = 0.0;
    uint64_t bench_hash = 0u;
    if (bench_iters > 0) {
        const uint32_t bm = 64u, bn = 1024u, bk = 1024u;
        const uint32_t bkt = bk >> 4;
        const uint32_t bstrips = bn >> 4;
        uint32_t bseed = 777u;
        std::vector<float> bx_f(static_cast<size_t>(bm) * bk);
        for (float &v : bx_f) v = rand_f32(bseed, 0.1f);
        std::vector<uint16_t> bx(bx_f.size());
        at_proxy_pack_bf16_rows_omp(bx_f.data(), bx.data(), bm, bk, bk, false);
        auto bw = make_random_strips(bseed, bstrips, bkt, AT_FMT_BFP8);
        std::vector<float> bout(static_cast<size_t>(bm) * bn, 0.0f);

        // Warmup
        at_proxy_strip_mvmul_omp(bx.data(), bw.data(), bout.data(), bm, bn, bk, AT_FMT_BFP8, 2u);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < bench_iters; ++it) {
            at_proxy_strip_mvmul_omp(bx.data(), bw.data(), bout.data(), bm, bn, bk, AT_FMT_BFP8, 2u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        bench_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(bench_iters);
        bench_hash = fnv1a_bits(bout.data(), bout.size());
    }

    std::printf(
        "threads=%u total_elems=%zu ref_diffs=%zu cross_diffs=%zu hash=%016llx bench_ms=%.3f bench_hash=%016llx\n",
        at_omp_max_threads(),
        all_outputs.size(),
        ref_diffs_total,
        cross_diffs,
        static_cast<unsigned long long>(hash),
        bench_ms,
        static_cast<unsigned long long>(bench_hash));
    return (ref_diffs_total == 0u && cross_diffs == 0u) ? 0 : 1;
}
'''


def _parse_kv(line: str) -> Dict[str, str]:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def test_omp_proxy_bit_exact_and_speedup(tmp_path: Path) -> None:
    """Verify runtime/auturbo_proxy_omp.h has 0 bit diffs (OMP vs serial & no-OMP) and speeds up MVMUL."""
    rt_dir = ROOT / "runtime"
    src = tmp_path / "omp_harness.cpp"
    src.write_text(_OMP_HARNESS_CPP, encoding="utf-8")

    cxx = os.environ.get("CXX", "g++")
    base_flags = [
        cxx, "-O3", "-std=gnu++20", "-ffp-contract=off", "-march=x86-64-v3",
        "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-Wno-psabi",
        f"-I{rt_dir}", f"-I{rt_dir / 'third_party'}",
        str(src),
        str(rt_dir / "third_party/tt_matvec.cpp"),
        str(rt_dir / "third_party/q4_math_host.cpp"),
        "-lm",
    ]

    bin_serial = tmp_path / "harness_no_omp"
    bin_omp = tmp_path / "harness_omp"
    c_ser = subprocess.run([*base_flags, "-o", str(bin_serial)], capture_output=True, text=True)
    assert c_ser.returncode == 0, f"Serial compile failed:\n{c_ser.stderr}"
    c_omp = subprocess.run([*base_flags, "-fopenmp", "-o", str(bin_omp)], capture_output=True, text=True)
    assert c_omp.returncode == 0, f"OpenMP compile failed:\n{c_omp.stderr}"

    dump_serial = tmp_path / "out_serial.f32"
    r_ser = subprocess.run(
        [str(bin_serial), "--dump", str(dump_serial), "--bench", "3"],
        check=True, capture_output=True, text=True,
    )
    kv_ser = _parse_kv(r_ser.stdout.strip().splitlines()[-1])
    assert int(kv_ser["threads"]) == 1
    assert int(kv_ser["ref_diffs"]) == 0
    assert int(kv_ser["cross_diffs"]) == 0

    env_1t = dict(os.environ, OMP_NUM_THREADS="1")
    r_omp_1t = subprocess.run(
        [str(bin_omp), "--compare", str(dump_serial), "--bench", "3"],
        env=env_1t, check=True, capture_output=True, text=True,
    )
    kv_1t = _parse_kv(r_omp_1t.stdout.strip().splitlines()[-1])
    assert int(kv_1t["ref_diffs"]) == 0
    assert int(kv_1t["cross_diffs"]) == 0
    assert kv_1t["hash"] == kv_ser["hash"]
    assert kv_1t["bench_hash"] == kv_ser["bench_hash"]

    n_cpus = min(8, os.cpu_count() or 1)
    env_mt = dict(os.environ, OMP_NUM_THREADS=str(n_cpus))
    r_omp_mt = subprocess.run(
        [str(bin_omp), "--compare", str(dump_serial), "--bench", "3"],
        env=env_mt, check=True, capture_output=True, text=True,
    )
    kv_mt = _parse_kv(r_omp_mt.stdout.strip().splitlines()[-1])
    assert int(kv_mt["ref_diffs"]) == 0
    assert int(kv_mt["cross_diffs"]) == 0
    assert kv_mt["hash"] == kv_ser["hash"]
    assert kv_mt["bench_hash"] == kv_ser["bench_hash"]

    ms_1t = float(kv_1t["bench_ms"])
    ms_mt = float(kv_mt["bench_ms"])
    speedup = ms_1t / max(ms_mt, 1e-6)
    print(
        f"\n[OMP Proxy Benchmark 64x1024x1024 BFP8 HiFi2] "
        f"1T={ms_1t:.2f}ms {n_cpus}T={ms_mt:.2f}ms speedup={speedup:.2f}x "
        f"bit_diffs=0 hash={kv_mt['hash']}"
    )
    if n_cpus >= 4:
        assert speedup >= 2.0, f"Expected >=2.0x OpenMP speedup on {n_cpus} cores, got {speedup:.2f}x"


def test_check_reads_dual_noc_real_elfs_and_negative(tmp_path: Path) -> None:
    """Verify tools/check_reads.py --dual-noc on real BRISC/NCRISC ELFs and negative cross-NoC cases."""
    tool = ROOT / "tools/check_reads.py"
    rt = ROOT / "runtime"

    # 1. Backward compatibility: --self-test and existing source-level invocations.
    r_st = subprocess.run([sys.executable, str(tool), "--self-test"], capture_output=True, text=True)
    assert r_st.returncode == 0, f"check_reads --self-test failed:\n{r_st.stdout}\n{r_st.stderr}"

    for src_name, allow_name in [
        ("brisc_auturbo.cpp", "read_sites_auturbo.md"),
        ("ncrisc_auturbo.cpp", "read_sites_ncrisc.md"),
    ]:
        r_legacy = subprocess.run(
            [sys.executable, str(tool), str(rt / src_name), str(rt / allow_name)],
            capture_output=True, text=True,
        )
        assert r_legacy.returncode == 0, f"Legacy check_reads failed on {src_name}:\n{r_legacy.stderr}"
        r_dual_src = subprocess.run(
            [sys.executable, str(tool), "--dual-noc", str(rt / src_name), str(rt / allow_name)],
            capture_output=True, text=True,
        )
        assert r_dual_src.returncode == 0, f"Dual-NoC source check failed on {src_name}:\n{r_dual_src.stderr}"

    # 2. Real compiled BRISC & NCRISC firmware ELFs via cmd_compile_graph.
    torch.manual_seed(7)
    tiny_model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.SiLU()).eval()
    x = torch.randn(1, 16, 64)
    graph, params = export_pytorch_model(tiny_model, x, model_name="m3_elf_check")
    build_dir = tmp_path / "elf_build"
    cmd_compile_graph(graph, params, "blackhole_p150", build_dir, weight_format="BFP8", fidelity=2, max_tiles=4)

    brisc_elf = build_dir / "brisc_auturbo.elf"
    ncrisc_elf = build_dir / "ncrisc_auturbo.elf"
    assert brisc_elf.is_file() and ncrisc_elf.is_file()

    r_elf = subprocess.run(
        [sys.executable, str(tool), "--dual-noc", str(brisc_elf), str(ncrisc_elf)],
        capture_output=True, text=True,
    )
    assert r_elf.returncode == 0, f"Dual-NoC ELF check failed:\n{r_elf.stdout}\n{r_elf.stderr}"
    assert "at_noc_read_pcie/NOC0_READ#1" in r_elf.stdout
    assert "at_noc_read/NOC0_READ#1" in r_elf.stdout
    assert "ncrisc_dram_read/NOC0_READ#1" in r_elf.stdout
    assert "3 GUARDED" in r_elf.stdout
    assert "UNGUARDED" not in r_elf.stdout

    # 3. Positive + Negative synthetic RISC-V disassembly catching cross-NoC guard mismatch as U.
    good_dual_dis = tmp_path / "good_dual.dis"
    good_dual_dis.write_text(
        "00001000 <good_noc0>:\n"
        "    1000: lui a5,0xffb20\n"
        "    1004: li t0,1\n"
        "    1008: sw t0,64(a5)\n"
        "    100c: lw a4,520(a5)\n"
        "    1010: sub a4,a4,a7\n"
        "    1014: bltz a4,100c <good_noc0+0xc>\n"
        "    1018: ret\n"
        "00001100 <good_noc1>:\n"
        "    1100: lui a5,0xffb30\n"
        "    1104: li t0,1\n"
        "    1108: sw t0,64(a5)\n"
        "    110c: lw a4,520(a5)\n"
        "    1110: sub a4,a4,a7\n"
        "    1114: bltz a4,110c <good_noc1+0xc>\n"
        "    1118: ret\n",
        encoding="utf-8",
    )
    r_good_dis = subprocess.run(
        [sys.executable, str(tool), "--dual-noc", str(good_dual_dis)],
        capture_output=True, text=True,
    )
    assert r_good_dis.returncode == 0, f"Expected good dual-NoC disasm to pass:\n{r_good_dis.stderr}"
    assert "2 GUARDED" in r_good_dis.stdout

    bad_cross_dis = tmp_path / "bad_cross_noc.dis"
    bad_cross_dis.write_text(
        "00002000 <noc0_read_guarded_by_noc1>:\n"
        "    2000: lui a5,0xffb20\n"
        "    2004: lui a6,0xffb30\n"
        "    2008: li t0,1\n"
        "    200c: sw t0,64(a5)\n"
        "    2010: lw a4,520(a6)\n"
        "    2014: sub a4,a4,a7\n"
        "    2018: bltz a4,2010 <noc0_read_guarded_by_noc1+0x10>\n"
        "    201c: ret\n"
        "00002100 <noc1_read_guarded_by_noc0>:\n"
        "    2100: lui a5,0xffb30\n"
        "    2104: lui a6,0xffb20\n"
        "    2108: li t0,1\n"
        "    210c: sw t0,64(a5)\n"
        "    2110: lw a4,520(a6)\n"
        "    2114: sub a4,a4,a7\n"
        "    2118: bltz a4,2110 <noc1_read_guarded_by_noc0+0x10>\n"
        "    211c: ret\n",
        encoding="utf-8",
    )
    r_bad_dis = subprocess.run(
        [sys.executable, str(tool), "--dual-noc", str(bad_cross_dis)],
        capture_output=True, text=True,
    )
    assert r_bad_dis.returncode == 1, f"Expected cross-NoC guard mismatch to fail:\n{r_bad_dis.stdout}"
    assert "cross-NoC guard mismatch (U)" in r_bad_dis.stderr
    assert "noc0_read_guarded_by_noc1/NOC0_READ#1" in r_bad_dis.stderr
    assert "noc1_read_guarded_by_noc0/NOC1_READ#1" in r_bad_dis.stderr

    sites_bad, errs_bad = check_reads.check_dual_noc_disassembly(bad_cross_dis.read_text(encoding="utf-8"))
    assert len(sites_bad) == 2
    assert all(s["status"] == "UNGUARDED" for s in sites_bad)
    assert len(errs_bad) == 2


class _SyntheticTxBlock(nn.Module):
    def __init__(self, d_model: int = 64, use_gelu: bool = False) -> None:
        super().__init__()
        self.use_gelu = use_gelu
        self.n1 = nn.RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model // 2, bias=False)
        self.wv = nn.Linear(d_model, d_model // 2, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.n2 = nn.LayerNorm(d_model) if use_gelu else nn.RMSNorm(d_model)
        self.wg = nn.Linear(d_model, d_model * 2, bias=False)
        self.wu = nn.Linear(d_model, d_model * 2, bias=False)
        self.wd = nn.Linear(d_model * 2, d_model, bias=False)
        with torch.no_grad():
            self.wo.weight.mul_(0.25)
            self.wd.weight.mul_(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        n = self.n1(x)
        q = tt_auturbo_rope(self.wq(n), 4, 16, 10000.0)
        k = tt_auturbo_rope(self.wk(n), 2, 16, 10000.0)
        v = self.wv(n)
        q4 = q.view(1, seq, 4, 16).transpose(1, 2)
        k4 = k.view(1, seq, 2, 16).transpose(1, 2)
        v4 = v.view(1, seq, 2, 16).transpose(1, 2)
        a = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=True)
        h = x + self.wo(a.transpose(1, 2).reshape(1, seq, 64))
        n2 = self.n2(h)
        if self.use_gelu:
            ff = F.gelu(self.wg(n2), approximate="tanh") * self.wu(n2)
        else:
            ff = F.silu(self.wg(n2)) * self.wu(n2)
        return h + self.wd(ff)


class _Synthetic24LayerTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_SyntheticTxBlock(64, use_gelu=(i == 17)) for i in range(24)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class _Synthetic24LayerCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16))
        self.stage1 = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(16)) for _ in range(11)]
        )
        self.down = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32))
        self.stage2 = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(32, 32, 1, bias=False), nn.BatchNorm2d(32)) for _ in range(11)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        for c in self.stage1:
            h = h + F.silu(c(h))
        h = F.relu(self.down(h))
        for c in self.stage2:
            h = h + F.silu(c(h))
        return h


def _build_24l_transformer() -> Tuple[object, Dict[str, np.ndarray], np.ndarray]:
    torch.manual_seed(2026)
    model = _Synthetic24LayerTransformer().eval()
    x = torch.randn(1, 16, 64) * 0.25
    graph, params = export_pytorch_model(model, x, model_name="synth_tx24")
    return graph, params, x.numpy().astype(np.float32)


def test_hierarchical_sim_cli_help() -> None:
    """Verify tools/hierarchical_sim.py exposes a working CLI --help entry point."""
    res = subprocess.run(
        [sys.executable, str(ROOT / "tools/hierarchical_sim.py"), "--help"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0
    assert "--tier" in res.stdout
    assert "--max-layers" in res.stdout


def test_hierarchical_sim_slicing_24l_transformer_and_cnn() -> None:
    """Verify equivalence-class slicing compresses 24-layer Transformer & CNN graphs with 100% class coverage."""
    tx_graph, tx_params, tx_inp = _build_24l_transformer()
    tx_orig_classes = unique_equivalence_classes(tx_graph)
    tx_node_map = classify_graph_nodes(tx_graph)
    assert len(tx_node_map) == len(tx_graph.nodes)
    assert len(tx_graph.nodes) > 250

    tx_slice, tx_slice_params = extract_micro_slice_graph(tx_graph, tx_params, max_layers=6)
    tx_cov_classes = unique_equivalence_classes(tx_slice)
    assert len(tx_slice.nodes) < len(tx_graph.nodes) // 5
    assert tx_cov_classes == tx_orig_classes
    assert tx_slice.metadata["hierarchical_slice"]["sliced_blocks"] <= 6
    ref_tx = eval_at_graph_fp32(tx_slice, tx_slice_params, {tx_slice.inputs[0]: tx_inp})
    assert np.isfinite(ref_tx[tx_slice.outputs[0]]).all()

    # 24-layer multi-stage CNN with stride-2 downsample + ReLU + SiLU + Residual blocks.
    torch.manual_seed(2027)
    cnn = _Synthetic24LayerCnn().eval()
    x_cnn = torch.randn(1, 16, 8, 8) * 0.25
    cnn_graph, cnn_params = export_pytorch_model(cnn, x_cnn, model_name="synth_cnn24")
    cnn_orig_classes = unique_equivalence_classes(cnn_graph)
    cnn_slice, cnn_slice_params = extract_micro_slice_graph(cnn_graph, cnn_params, max_layers=6)
    cnn_cov_classes = unique_equivalence_classes(cnn_slice)
    assert len(cnn_slice.nodes) < len(cnn_graph.nodes) // 3
    assert cnn_cov_classes == cnn_orig_classes
    in_nhwc = np.ascontiguousarray(x_cnn.numpy().transpose(0, 2, 3, 1).reshape(1, 64, 16))
    ref_cnn = eval_at_graph_fp32(cnn_slice, cnn_slice_params, {cnn_slice.inputs[0]: in_nhwc})
    assert np.isfinite(ref_cnn[cnn_slice.outputs[0]]).all()


def test_hierarchical_sim_tier1_live_ttsim_race(tmp_path: Path) -> None:
    """Execute live Tier-1 ttsim-race validation on a 24-layer synthetic Transformer with bit_diffs == 0."""
    from targets.target_spec import get_target

    sim_path = get_target("blackhole_p150").toolchain["ttsim_default_path"]
    if not Path(sim_path).is_file():
        pytest.skip(f"ttsim-race library not found at {sim_path}")

    tx_graph, tx_params, tx_inp = _build_24l_transformer()
    report = run_hierarchical_ttsim(
        tx_graph,
        tx_params,
        target_id="blackhole_p150",
        out_dir=tmp_path / "hier_tier1_tx24",
        tier=1,
        weight_format="BFP8",
        fidelity=2,
        max_layers=6,
        max_tiles=4,
        input_data=tx_inp,
    )
    assert report.tier == 1
    assert report.original_ops == len(tx_graph.nodes)
    assert report.sliced_ops < report.original_ops // 5
    assert report.classes_covered == report.classes_total
    assert report.bit_diffs == 0
    assert report.sim_cycles > 0
    assert report.pcc >= 0.99
    assert report.elapsed_s < 30.0
