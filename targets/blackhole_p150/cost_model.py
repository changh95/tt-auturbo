# SPDX-License-Identifier: Apache-2.0
"""Analytical critical-path latency cost model for Blackhole p150.

Estimates per-layer cycles across compute (3-TRISC Tensix FPU + SFPU), DRAM
streaming (or 0 when L1-pinned), and NoC collective synchronization (gather +
multicast broadcast across active tiles).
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
) -> LayerCost:
    """Estimate critical-path cycles for a width-sharded Strip/GEMV/GEMM layer."""
    n_strips = n_padded // spec.compute.tile_dim
    max_strips_per_tile = (n_strips + active_tiles - 1) // active_tiles
    k_tiles = k_padded // spec.compute.tile_dim
    g8 = spec.pad_m(m_rows) // spec.compute.min_m_group_rows

    # Each 16x16 face x 8-row group MVMUL takes ~16 cycles per fidelity phase on BH FPU,
    # plus ~40 cycles setup/unpack/pack amortization per strip.
    mvmul_cycles_per_strip = max(1, k_tiles) * g8 * (16.0 * fidelity) + 48.0
    compute_cycles = max_strips_per_tile * mvmul_cycles_per_strip

    # DRAM streaming cost if weights are not pinned in tile L1.
    strip_b = spec.strip_bytes(weight_format, k_padded)
    total_weight_bytes = n_strips * strip_b
    if l1_pinned:
        dram_cycles = 0.0
    else:
        bytes_per_cycle = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)
        dram_cycles = total_weight_bytes / bytes_per_cycle + 180.0

    # Epilogue (bias + activation + residual + BF16 pack) runs in parallel across active tiles.
    elems_per_tile = max_strips_per_tile * spec.compute.tile_dim * m_rows
    epilogue_cycles = 24.0 + elems_per_tile * (1.2 if has_activation else 0.3)
    if has_residual:
        epilogue_cycles += elems_per_tile * 0.3

    # Inter-tile gather to root + broadcast back to active tiles for next layer (only when >1 tile).
    if active_tiles <= 1:
        noc_cycles = 0.0
    else:
        out_bytes = m_rows * n_padded * 2  # BF16 activation handoff
        barrier_overhead = 220.0 + 6.0 * active_tiles
        gather_bcast = (out_bytes * 2.0) / spec.noc.bandwidth_bytes_per_cycle
        noc_cycles = barrier_overhead + gather_bcast

    # DRAM reads overlap with compute on double-buffered streaming; noc + epilogue serialize at boundary.
    total_cycles = max(compute_cycles, dram_cycles) + epilogue_cycles + noc_cycles
    return LayerCost(
        compute_cycles=compute_cycles,
        dram_cycles=dram_cycles,
        noc_cycles=noc_cycles,
        epilogue_cycles=epilogue_cycles,
        total_cycles=total_cycles,
        l1_pinned=l1_pinned,
    )
