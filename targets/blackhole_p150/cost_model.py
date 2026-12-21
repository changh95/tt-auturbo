# SPDX-License-Identifier: Apache-2.0
"""Analytical critical-path latency cost model for Blackhole p150.

Calibrated against real Blackhole p150b silicon measurements (2026-12-21):
  - Accounts for 3-TRISC Tensix FPU MVMUL + TRISC mailbox launch overhead
  - Accounts for uncached-L1 scalar BRISC pre-norm/scatter/epilogue cost
    (CSR 0x7c0 bit 3 disables L1 dcache on BRISC; ~35 cycles/uncached L1 word)
  - Accounts for DRAM streaming (0 when L1-pinned) and active-tile NoC gather/bcast
"""

from __future__ import annotations

from dataclasses import dataclass
from targets.target_spec import TargetSpec


@dataclass(frozen=True)
class LayerCost:
    compute_cycles: float
    dram_cycles: float
    noc_cycles: float
    epilogue_cycles: float
    total_cycles: float
    l1_pinned: bool

    @property
    def bottleneck(self) -> str:
        if self.dram_cycles >= self.compute_cycles and self.dram_cycles >= self.noc_cycles:
            return "DRAM"
        if self.noc_cycles >= self.compute_cycles:
            return "NOC"
        return "COMPUTE"


def estimate_linear_layer(
    spec: TargetSpec,
    m_rows: int,
    k_padded: int,
    n_padded: int,
    active_tiles: int,
    weight_format: str,
    fidelity: int,
    l1_pinned: bool,
    has_activation: bool,
    has_residual: bool,
    has_pre_norm: bool = False,
) -> LayerCost:
    """Estimate critical-path cycles for a width-sharded Strip/GEMV/GEMM layer."""
    n_strips = n_padded // spec.compute.tile_dim
    max_strips_per_tile = (n_strips + active_tiles - 1) // active_tiles
    k_tiles = k_padded // spec.compute.tile_dim
    g8 = spec.pad_m(m_rows) // spec.compute.min_m_group_rows

    # 3-TRISC Tensix FPU MVMUL + mailbox handshake & Tensix config amortization.
    mvmul_cycles_per_strip = max(1, k_tiles) * g8 * (18.0 * fidelity) + 120.0
    trisc_dispatch_overhead = 2200.0
    compute_cycles = trisc_dispatch_overhead + max_strips_per_tile * mvmul_cycles_per_strip

    # DRAM streaming cost if weights are not pinned in tile L1.
    strip_b = spec.strip_bytes(weight_format, k_padded)
    total_weight_bytes = n_strips * strip_b
    if l1_pinned:
        dram_cycles = 0.0
    else:
        bytes_per_cycle = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)
        dram_cycles = total_weight_bytes / bytes_per_cycle + 300.0

    # Calibrated scalar BRISC uncached-L1 cost (CSR 0x7c0 bit 3 = dcache off):
    # - Tile 0 pre-norm (LayerNorm/RMSNorm): ~36 cycles/elem on uncached L1
    # - BF16 pack + per-tile x_tiled scatter: ~28 cycles/elem
    # - Per-tile epilogue (bias + scalar GELU/SiLU/ReLU + residual)
    pre_norm_cycles = (m_rows * k_padded * 36.0) if has_pre_norm else 0.0
    scatter_cycles = m_rows * k_padded * 28.0
    elems_per_tile = max_strips_per_tile * spec.compute.tile_dim * m_rows
    epilogue_cycles = pre_norm_cycles + scatter_cycles + elems_per_tile * (120.0 if has_activation else 24.0)
    if has_residual:
        epilogue_cycles += elems_per_tile * 30.0

    # Active-tile NoC collective sync (compact BF16 broadcast + gather + barriers).
    if active_tiles <= 1:
        noc_cycles = 0.0
    else:
        bcast_bytes = m_rows * k_padded * 2
        gather_bytes = m_rows * n_padded * 4
        barrier_overhead = 2800.0 + 40.0 * active_tiles
        noc_cycles = barrier_overhead + (bcast_bytes + gather_bytes) / spec.noc.bandwidth_bytes_per_cycle

    total_cycles = max(compute_cycles, dram_cycles) + epilogue_cycles + noc_cycles
    return LayerCost(
        compute_cycles=compute_cycles,
        dram_cycles=dram_cycles,
        noc_cycles=noc_cycles,
        epilogue_cycles=epilogue_cycles,
        total_cycles=total_cycles,
        l1_pinned=l1_pinned,
    )
