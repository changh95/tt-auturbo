# SPDX-License-Identifier: Apache-2.0
"""Analytical critical-path latency cost model for Blackhole p150.

Calibrated against real Blackhole p150b silicon measurements (2026-12-21):
  - 3-TRISC Tensix FPU MVMUL (including dual-DST SwiGLU/GeGLU Hardware SFPU)
  - Row-parallel direct FP32 -> x_tiled BF16 packing & x_tiled cache hits
  - Direct-to-x_tiled Linear->Linear fusion & zero-copy async NoC gather
  - Exact 1-rect vs 2-rect active-subgrid multicast cost on Blackhole 10x12 grid
  - Head-aligned 2D-sharded 2-pass local-SRAM FlashAttention & 2D RoPE
"""

from __future__ import annotations

from dataclasses import dataclass
from targets.target_spec import TargetSpec


@dataclass(frozen=True)
class LayerCost:
    """Analytical critical-path cycle breakdown for one scheduled layer."""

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


def _mcast_rects_for_active(spec: TargetSpec, active_tiles: int) -> int:
    cols = max(1, spec.grid.usable_cols)
    if active_tiles <= 1:
        return 0
    if active_tiles <= cols or (active_tiles % cols) == 0:
        return 1
    return 2


def _sync_mcast_cycles(spec: TargetSpec, active_tiles: int, bcast_bytes: int) -> float:
    if active_tiles <= 1:
        return 0.0
    rects = _mcast_rects_for_active(spec, active_tiles)
    barrier_pair = 2100.0 + 18.0 * active_tiles + 550.0 * rects
    return barrier_pair + bcast_bytes / spec.noc.bandwidth_bytes_per_cycle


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
    dual_dst_gu: bool = False,
    xt_cached: bool = False,
    out_to_xtiled: bool = False,
    has_bias: bool = False,
    hw_sfpu_act: bool = False,
) -> LayerCost:
    """Estimate critical-path cycles for a width-sharded Strip/GEMV/GEMM layer."""
    n_strips = n_padded // spec.compute.tile_dim
    max_strips_per_tile = (n_strips + active_tiles - 1) // active_tiles
    k_tiles = k_padded // spec.compute.tile_dim
    chunks = max(1, (m_rows + 63) // 64)
    chunk_rows = min(64, m_rows)
    g8 = max(1, (spec.pad_m(chunk_rows) // spec.compute.min_m_group_rows))
    gu_mult = 2 if dual_dst_gu else 1

    # 3-TRISC Tensix FPU MVMUL + mailbox handshake & Tensix config amortization (per 64-row SrcB chunk).
    mvmul_cycles_per_strip = max(1, k_tiles) * g8 * (14.0 * fidelity) * gu_mult + (320.0 if dual_dst_gu else 120.0)
    trisc_dispatch_overhead = 1800.0
    compute_cycles = chunks * (trisc_dispatch_overhead + max_strips_per_tile * mvmul_cycles_per_strip)

    # DRAM streaming cost if weights are not pinned in tile L1.
    strip_b = spec.strip_bytes(weight_format, k_padded) * gu_mult
    total_weight_bytes = n_strips * strip_b
    if l1_pinned:
        dram_cycles = 0.0
    else:
        bytes_per_cycle = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)
        dram_cycles = total_weight_bytes / bytes_per_cycle + 300.0

    # Input packing (skipped on x_tiled cache hit from NORM or out_to_xtiled).
    epilogue_cycles = 0.0
    noc_cycles = 0.0
    if not xt_cached:
        rows_per_tile = max(1, (chunk_rows + active_tiles - 1) // active_tiles)
        pack_per_elem = 26.0 if has_pre_norm else 18.0
        epilogue_cycles += chunks * rows_per_tile * k_padded * pack_per_elem
        noc_cycles += chunks * _sync_mcast_cycles(spec, active_tiles, chunk_rows * k_padded * 2)

    # Output epilogue & gather/broadcast.
    elems_per_tile = max_strips_per_tile * spec.compute.tile_dim * m_rows
    passthrough = (not has_bias) and (not has_residual) and ((not has_activation) or hw_sfpu_act)
    if out_to_xtiled:
        epilogue_cycles += elems_per_tile * (12.0 if passthrough else 26.0)
        noc_cycles += _sync_mcast_cycles(spec, active_tiles, spec.pad_m(m_rows) * n_padded * 2)
    else:
        if passthrough:
            epilogue_cycles += elems_per_tile * 3.0
        else:
            per_elem = 22.0 if (has_residual and not has_bias and not (has_activation and not hw_sfpu_act)) else 32.0
            if has_activation and not hw_sfpu_act:
                per_elem += 30.0
            epilogue_cycles += elems_per_tile * per_elem
        noc_cycles += _sync_mcast_cycles(spec, active_tiles, m_rows * n_padded * 4)

    total_cycles = max(compute_cycles, dram_cycles) + epilogue_cycles + noc_cycles
    return LayerCost(
        compute_cycles=compute_cycles,
        dram_cycles=dram_cycles,
        noc_cycles=noc_cycles,
        epilogue_cycles=epilogue_cycles,
        total_cycles=total_cycles,
        l1_pinned=l1_pinned,
    )


def estimate_linear_block2d_layer(
    spec: TargetSpec,
    m_rows: int,
    k_padded: int,
    n_padded: int,
    active_tiles: int,
    m_groups: int,
    n_groups: int,
    weight_format: str,
    fidelity: int,
    l1_pinned: bool,
    has_activation: bool,
    has_residual: bool,
    has_pre_norm: bool = False,
    dual_dst_gu: bool = False,
    has_bias: bool = False,
    hw_sfpu_act: bool = False,
    out_height_sharded: bool = False,
    shared_pack: bool = False,
    xt_cached: bool = False,
    out_to_xtiled: bool = False,
) -> LayerCost:
    """Estimate critical-path cycles for 2D BLOCK_2D(M_G x N_G) or HEIGHT_SHARDED(P x 1) Linear."""
    n_strips = n_padded // spec.compute.tile_dim
    max_strips_per_tile = (n_strips + n_groups - 1) // n_groups
    rows_per_tile = max(1, (m_rows + m_groups - 1) // m_groups)
    chunks = max(1, (rows_per_tile + 63) // 64)
    chunk_rows = min(64, rows_per_tile)
    k_tiles = k_padded // spec.compute.tile_dim
    g8 = max(1, ((chunk_rows + 7) // 8))
    gu_mult = 2 if dual_dst_gu else 1

    # 3-TRISC Tensix FPU MVMUL on local rows_per_tile.
    mvmul_per_strip = max(1, k_tiles) * g8 * (14.0 * fidelity) * gu_mult + (320.0 if dual_dst_gu else 120.0)
    compute_cycles = chunks * (1800.0 + max_strips_per_tile * mvmul_per_strip)

    strip_b = spec.strip_bytes(weight_format, k_padded) * gu_mult
    if l1_pinned:
        dram_cycles = 0.0
    else:
        bytes_per_cycle = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)
        dram_cycles = (n_strips * strip_b) / bytes_per_cycle + 300.0

    noc_cycles = 0.0
    if xt_cached:
        pack_cyc = 0.0
    elif shared_pack:
        # All active tiles collaboratively pack M rows in 1 pass + 1 compact BF16 mcast.
        r_per_t = max(1, (m_rows + active_tiles - 1) // active_tiles)
        pack_per_elem = 26.0 if has_pre_norm else 18.0
        pack_cyc = r_per_t * k_padded * pack_per_elem
        nt_g = ((rows_per_tile + 7) // 8) * 8
        noc_cycles += _sync_mcast_cycles(spec, active_tiles, m_groups * k_tiles * nt_g * 32)
    else:
        # Local 4-CPU on-tile parallel pack (BRISC + TRISC0/1/2): calibrated for single-tile L1 port contention (~1.8x eff).
        eff_cores = 1.8 if rows_per_tile >= 4 else 1.0
        pack_per_elem = 42.0 if has_pre_norm else 30.0
        pack_cyc = (chunks * 1800.0 if rows_per_tile >= 4 else 0.0) + (rows_per_tile / eff_cores) * k_padded * pack_per_elem

    elems_per_tile = max_strips_per_tile * spec.compute.tile_dim * rows_per_tile
    passthrough = (not has_bias) and (not has_residual) and ((not has_activation) or hw_sfpu_act)
    if out_to_xtiled:
        ep_out = elems_per_tile * (10.0 if passthrough else 24.0)
        noc_cycles += _sync_mcast_cycles(spec, active_tiles, m_rows * n_padded * 2)
    else:
        if passthrough:
            ep_out = elems_per_tile * 3.0
        else:
            per_elem = 22.0 if (has_residual and not has_bias and not (has_activation and not hw_sfpu_act)) else 32.0
            if has_activation and not hw_sfpu_act:
                per_elem += 30.0
            ep_out = elems_per_tile * per_elem
        if not out_height_sharded:
            noc_cycles += _sync_mcast_cycles(spec, active_tiles, m_rows * n_padded * 4)

    epilogue_cycles = pack_cyc + ep_out
    total_cycles = max(compute_cycles, dram_cycles) + epilogue_cycles + noc_cycles
    return LayerCost(
        compute_cycles=compute_cycles,
        dram_cycles=dram_cycles,
        noc_cycles=noc_cycles,
        epilogue_cycles=epilogue_cycles,
        total_cycles=total_cycles,
        l1_pinned=l1_pinned,
    )


def estimate_flash_attn_layer(
    spec: TargetSpec,
    seq: int,
    num_q_heads: int,
    head_dim: int,
    active_tiles: int,
) -> float:
    """Silicon-calibrated cycle estimate for head-aligned 2D 2-pass SRAM FlashAttention."""
    if active_tiles >= num_q_heads:
        tiles_per_head = active_tiles // num_q_heads
        rows_per_tile = (seq + tiles_per_head - 1) // tiles_per_head
        heads_per_tile = 1
    else:
        heads_per_tile = (num_q_heads + active_tiles - 1) // active_tiles
        rows_per_tile = seq
    if seq * head_dim <= 512 and seq <= 64 and head_dim <= 64:
        # Uncached L1 K+V head load (~26 cyc/word) once per head + Q load + 1-cycle SRAM 2-pass compute.
        kv_load_cyc = heads_per_tile * (2 * seq * head_dim) * 26.0
        q_load_cyc = heads_per_tile * rows_per_tile * head_dim * 26.0
        compute_cyc = heads_per_tile * rows_per_tile * (seq * head_dim * 5.0 + seq * 28.0)
    else:
        # Exceeds BRISC stack SRAM: uncached L1 reads per (qi, ki, d).
        kv_load_cyc = heads_per_tile * rows_per_tile * (2 * seq * head_dim) * 28.0
        q_load_cyc = heads_per_tile * rows_per_tile * head_dim * 26.0
        compute_cyc = heads_per_tile * rows_per_tile * (seq * head_dim * 8.0 + seq * 60.0)
    noc_cyc = _sync_mcast_cycles(spec, active_tiles, seq * num_q_heads * head_dim * 4)
    return kv_load_cyc + q_load_cyc + compute_cyc + noc_cyc


def estimate_fpu_flash_attn_layer(
    spec: TargetSpec,
    seq: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    active_tiles: int,
    causal: bool = False,
) -> float:
    """Silicon-calibrated cycle estimate for Tiled 3-TRISC Tensix FPU + 32-lane HW SFPU FlashAttention."""
    if active_tiles >= num_q_heads:
        tiles_per_head = active_tiles // num_q_heads
        rows_per_tile = (seq + tiles_per_head - 1) // tiles_per_head
        heads_per_tile = 1
    else:
        heads_per_tile = (num_q_heads + active_tiles - 1) // active_tiles
        rows_per_tile = seq
    bq_chunks = max(1, (rows_per_tile + 63) // 64)
    bq = min(64, rows_per_tile)
    g8 = max(1, ((bq + 7) // 8))
    kt_d = max(4, ((head_dim + 63) // 64) * 4)
    d_strips = max(1, (head_dim + 15) // 16)
    n_k_blocks = (seq + 63) // 64
    eff_k_blocks = max(1.0, n_k_blocks * (0.6 if causal else 1.0))

    # Collaborative multi-tile parallel pack of K_blk + V_blk (16x16 BF16 faces) per BK=64 block.
    faces_per_blk = num_kv_heads * (4 * kt_d + d_strips * 4)
    faces_per_tile = max(1, (faces_per_blk + active_tiles - 1) // active_tiles)
    kv_pack_cyc = n_k_blocks * (
        faces_per_tile * 256 * 14.0
        + _sync_mcast_cycles(spec, active_tiles, faces_per_blk * 512)
    )
    # Per-tile Q pack + 3-TRISC FPU Q@K^T + HW SFPU Softmax + BF16 P pack + FPU P@V + online merge.
    q_pack_cyc = heads_per_tile * rows_per_tile * head_dim * 16.0
    qk_fpu_cyc = 1800.0 + 4 * kt_d * g8 * 28.0 + g8 * 4 * 140.0
    p_pack_cyc = bq * 64 * 12.0
    pv_fpu_cyc = 1800.0 + d_strips * 4 * g8 * 28.0
    merge_cyc = bq * head_dim * 16.0
    per_blk_cyc = qk_fpu_cyc + p_pack_cyc + pv_fpu_cyc + merge_cyc
    compute_cyc = q_pack_cyc + heads_per_tile * bq_chunks * eff_k_blocks * per_blk_cyc
    out_noc_cyc = _sync_mcast_cycles(spec, active_tiles, seq * num_q_heads * head_dim * 4)
    return kv_pack_cyc + compute_cyc + out_noc_cyc


def estimate_bmm_layer(
    spec: TargetSpec,
    m_rows: int,
    k_per_head: int,
    n_per_head: int,
    num_heads_a: int,
    num_heads_b: int,
    active_tiles: int,
) -> float:
    """Silicon-calibrated cycle estimate for 3-TRISC Tensix FPU BatchedMatMul."""
    if active_tiles >= num_heads_a:
        tph = active_tiles // num_heads_a
        rows_per_tile = (m_rows + tph - 1) // tph
        heads_per_tile = 1
    else:
        heads_per_tile = (num_heads_a + active_tiles - 1) // active_tiles
        rows_per_tile = m_rows
    kt_k = max(4, ((k_per_head + 63) // 64) * 4)
    n_blocks = max(1, (n_per_head + 63) // 64)
    g8 = max(1, (min(64, rows_per_tile) + 7) // 8)
    faces_per_blk = num_heads_b * 4 * kt_k
    faces_per_tile = max(1, (faces_per_blk + active_tiles - 1) // active_tiles)
    b_pack_cyc = n_blocks * (faces_per_tile * 256 * 14.0 + _sync_mcast_cycles(spec, active_tiles, faces_per_blk * 512))
    fpu_cyc = heads_per_tile * n_blocks * (1800.0 + 4 * kt_k * g8 * 28.0)
    out_noc_cyc = _sync_mcast_cycles(spec, active_tiles, m_rows * num_heads_a * n_per_head * 4)
    return b_pack_cyc + fpu_cyc + out_noc_cyc


def estimate_rope_layer(
    spec: TargetSpec,
    seq: int,
    num_heads: int,
    head_dim: int,
    active_tiles: int,
) -> float:
    """Silicon-calibrated cycle estimate for 2D (head, pos)-sharded RoPE."""
    work_per_tile = (num_heads * seq + active_tiles - 1) // active_tiles
    return work_per_tile * head_dim * 16.0 + _sync_mcast_cycles(spec, active_tiles, seq * num_heads * head_dim * 4)


def estimate_norm_layer(
    spec: TargetSpec,
    m_rows: int,
    k_logical: int,
    k_padded: int,
    active_tiles: int,
    norm_to_xtiled: bool,
) -> float:
    """Silicon-calibrated cycle estimate for row-parallel folded NORM."""
    rows_per_tile = max(1, (m_rows + active_tiles - 1) // active_tiles)
    bcast_bytes = (spec.pad_m(m_rows) * k_padded * 2) if norm_to_xtiled else (m_rows * k_logical * 4)
    return rows_per_tile * k_logical * 26.0 + _sync_mcast_cycles(spec, active_tiles, bcast_bytes)
