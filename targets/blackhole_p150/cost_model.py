# SPDX-License-Identifier: Apache-2.0
"""Analytical critical-path latency cost model for Blackhole p150.

Calibrated against real Blackhole p150b silicon measurements:
  - 3-TRISC Tensix FPU MVMUL (including dual-DST SwiGLU/GeGLU Hardware SFPU)
  - Row-parallel direct FP32 -> x_tiled BF16 packing & x_tiled cache hits
  - Direct-to-x_tiled Linear->Linear fusion & zero-copy async NoC gather
  - Exact 1-rect vs 2-rect active-subgrid multicast cost on the target grid
  - Head-aligned 2D-sharded 2-pass local-SRAM FlashAttention & 2D RoPE
  - Native BFP2 (DataFormat=15, 80 B/face = 0.3125 B/p) & physical 16x16 block sparsity
  - Extended M3 primitives (Pool2d, Resize, GridSample, Gather, AdaRMSNorm, Tier-3 DRAM)
  - Silicon HIL CostModelCalibration scaling & per-layer overhead adjustment
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from targets.target_spec import TargetSpec

# Blackhole hardware constants for native BFP2 and physical 16x16 block sparsity.
BFP2_DATA_FORMAT = 15
BFP2_FACE_BYTES = 80  # 16 B shared exponents + 64 B 2-bit mantissas = 0.3125 B/param
MAX_PHYSICAL_SPARSITY = 0.95

# Reference baseline constants used to scale FPU/SFPU cycles from any TargetSpec.
_REF_FPU_MACS_LOFI = 2048.0
_REF_SFPU_LANES = 32.0

_LINEAR_CAL_OPS = frozenset({
    "LINEAR",
    "LINEAR_FUSED",
    "LINEAR_BLOCK2D",
    "LINEAR_COMPRESSED",
    "BMM",
    "MATMUL",
    "BATCHED_MATMUL",
    "CONV2D",
    "DEPTHWISE_CONV2D",
})
_ATTN_CAL_OPS = frozenset({
    "FLASH_ATTN",
    "FPU_FLASH_ATTN",
    "ATTN",
    "CROSS_ATTN",
    "SCALED_DOT_PRODUCT_ATTN",
})
_DRAM_READ_DIRS = frozenset({"read", "load", "dram_load", "prefetch", "d2l1"})
_DRAM_WRITE_DIRS = frozenset({"write", "spill", "dram_spill", "evict", "l12d"})


@dataclass
class CostModelCalibration:
    """HIL silicon calibration multipliers and per-layer dispatch overhead."""

    scale_linear: float = 1.0
    scale_attn: float = 1.0
    scale_misc: float = 1.0
    overhead_cycles_per_layer: float = 0.0

    def __post_init__(self) -> None:
        self.scale_linear = float(self.scale_linear)
        self.scale_attn = float(self.scale_attn)
        self.scale_misc = float(self.scale_misc)
        self.overhead_cycles_per_layer = float(self.overhead_cycles_per_layer)
        if self.scale_linear <= 0.0 or self.scale_attn <= 0.0 or self.scale_misc <= 0.0:
            raise ValueError(
                "Calibration scales must be positive, got "
                f"linear={self.scale_linear}, attn={self.scale_attn}, misc={self.scale_misc}"
            )
        if self.overhead_cycles_per_layer < 0.0:
            raise ValueError(
                f"overhead_cycles_per_layer must be >= 0, got {self.overhead_cycles_per_layer}"
            )

    def scale_for_op(self, op_kind: str) -> float:
        """Return the multiplicative calibration factor for ``op_kind``."""
        kind = op_kind.strip().upper()
        if kind in _LINEAR_CAL_OPS:
            return self.scale_linear
        if kind in _ATTN_CAL_OPS:
            return self.scale_attn
        return self.scale_misc

    def apply(self, op_kind: str, raw_cycles: float) -> float:
        """Apply calibration scale and per-layer overhead to raw analytical cycles."""
        if raw_cycles < 0.0:
            raise ValueError(f"raw_cycles must be >= 0, got {raw_cycles}")
        return max(0.0, float(raw_cycles) * self.scale_for_op(op_kind) + self.overhead_cycles_per_layer)

    def to_dict(self) -> Dict[str, float]:
        """Serialize calibration parameters to a JSON-compatible dictionary."""
        return {
            "scale_linear": float(self.scale_linear),
            "scale_attn": float(self.scale_attn),
            "scale_misc": float(self.scale_misc),
            "overhead_cycles_per_layer": float(self.overhead_cycles_per_layer),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CostModelCalibration":
        """Reconstruct a ``CostModelCalibration`` from a serialized dictionary."""
        return cls(
            scale_linear=float(data.get("scale_linear", 1.0)),
            scale_attn=float(data.get("scale_attn", 1.0)),
            scale_misc=float(data.get("scale_misc", 1.0)),
            overhead_cycles_per_layer=float(data.get("overhead_cycles_per_layer", 0.0)),
        )

    def save(self, path: Path) -> None:
        """Write calibration parameters to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CostModelCalibration":
        """Load calibration parameters from a JSON file."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class LayerCost:
    """Analytical critical-path cycle breakdown for one scheduled layer."""

    compute_cycles: float
    dram_cycles: float
    noc_cycles: float
    epilogue_cycles: float
    total_cycles: float
    l1_pinned: bool
    weight_bytes: int = 0

    @property
    def bottleneck(self) -> str:
        """Return the dominant critical-path bottleneck (DRAM, NOC, or COMPUTE)."""
        if self.dram_cycles >= self.compute_cycles and self.dram_cycles >= self.noc_cycles:
            return "DRAM"
        if self.noc_cycles >= self.compute_cycles:
            return "NOC"
        return "COMPUTE"


def _dram_bytes_per_cycle(spec: TargetSpec) -> float:
    """Return aggregate sustained DRAM throughput in bytes per Tensix clock cycle."""
    return (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)


def _fpu_scale_factor(spec: TargetSpec) -> float:
    """Return FPU cycle scaling factor relative to the 2048 MAC/cycle LoFi reference."""
    return _REF_FPU_MACS_LOFI / float(max(1, spec.compute.fpu_macs_per_cycle_lofi))


def _sfpu_scale_factor(spec: TargetSpec) -> float:
    """Return SFPU cycle scaling factor relative to the 32-lane SIMD reference."""
    return _REF_SFPU_LANES / float(max(1, spec.compute.sfpu_lanes))


def _clamp_active_tiles(spec: TargetSpec, active_tiles: int) -> int:
    """Clamp requested active tile count into ``[1, spec.grid.usable_tiles]``."""
    return max(1, min(int(active_tiles), max(1, spec.grid.usable_tiles)))


def strip_bytes_for_format(spec: TargetSpec, weight_format: str, k_padded: int) -> int:
    """Return packed bytes for one ``tile_dim``-row weight strip across ``k_padded`` columns.

    Extends ``TargetSpec.strip_bytes`` with Blackhole native ``BFP2``
    (``DataFormat=15``, ``80 B/face = 0.3125 B/param`` for 16x16 faces).
    """
    fmt = weight_format.strip().upper()
    if fmt in ("BFP2", "BFP2_B"):
        td = spec.compute.tile_dim
        kt = k_padded // td
        face_bytes = td + (td * td) // 4
        return kt * face_bytes
    return spec.strip_bytes(fmt, k_padded)


def compressed_weight_bytes(
    spec: TargetSpec,
    k_padded: int,
    n_padded: int,
    weight_format: str,
    sparsity: float = 0.0,
    dual_dst_gu: bool = False,
) -> int:
    """Compute effective weight footprint under format compression and physical block sparsity."""
    if not (0.0 <= sparsity < MAX_PHYSICAL_SPARSITY):
        raise ValueError(f"sparsity must be in [0.0, {MAX_PHYSICAL_SPARSITY}), got {sparsity}")
    n_strips = max(1, n_padded // spec.compute.tile_dim)
    gu_mult = 2 if dual_dst_gu else 1
    dense_bytes = n_strips * strip_bytes_for_format(spec, weight_format, k_padded) * gu_mult
    if sparsity == 0.0:
        return dense_bytes
    return max(1, int(math.ceil(dense_bytes * (1.0 - sparsity))))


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
    fpu_scale = _fpu_scale_factor(spec)

    # 3-TRISC Tensix FPU MVMUL + mailbox handshake & Tensix config amortization (per 64-row SrcB chunk).
    mvmul_cycles_per_strip = (
        max(1, k_tiles) * g8 * (14.0 * fidelity) * fpu_scale * gu_mult
        + (320.0 if dual_dst_gu else 120.0)
    )
    trisc_dispatch_overhead = 1800.0
    compute_cycles = chunks * (trisc_dispatch_overhead + max_strips_per_tile * mvmul_cycles_per_strip)

    # DRAM streaming cost if weights are not pinned in tile L1.
    strip_b = strip_bytes_for_format(spec, weight_format, k_padded) * gu_mult
    total_weight_bytes = n_strips * strip_b
    if l1_pinned:
        dram_cycles = 0.0
    else:
        dram_cycles = total_weight_bytes / _dram_bytes_per_cycle(spec) + 300.0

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
        weight_bytes=total_weight_bytes,
    )


def estimate_linear_compressed_layer(
    spec: TargetSpec,
    m_rows: int,
    k_padded: int,
    n_padded: int,
    active_tiles: int,
    weight_format: str = "BFP2",
    fidelity: int = 1,
    l1_pinned: bool = False,
    sparsity: float = 0.0,
    hadamard_block_dim: int = 0,
    has_activation: bool = False,
    has_residual: bool = False,
    has_pre_norm: bool = False,
    dual_dst_gu: bool = False,
    xt_cached: bool = False,
    out_to_xtiled: bool = False,
    has_bias: bool = False,
    hw_sfpu_act: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> LayerCost:
    """Estimate critical-path cycles for a BFP2/BFP4/BFP8/BF16 linear layer with 16x16 block sparsity.

    Models native Blackhole ``BFP2`` (``DataFormat=15``, ``80 B/face = 0.3125 B/p``),
    optional online Block-16 Walsh-Hadamard activation rotation (``hadamard_block_dim=16``),
    and physical ``16x16`` face block sparsity (``sparsity in [0.0, 0.95)``) which skips
    zero faces in both GDDR6/L1 weight storage and 3-TRISC Tensix FPU compute by
    ``(1.0 - sparsity)``.
    """
    if not (0.0 <= sparsity < MAX_PHYSICAL_SPARSITY):
        raise ValueError(f"sparsity must be in [0.0, {MAX_PHYSICAL_SPARSITY}), got {sparsity}")
    td = spec.compute.tile_dim
    if hadamard_block_dim not in (0, td):
        raise ValueError(f"hadamard_block_dim must be 0 or {td}, got {hadamard_block_dim}")
    if m_rows < 1 or k_padded < td or n_padded < td or fidelity < 1:
        raise ValueError(
            f"Invalid linear dimensions/fidelity: m={m_rows}, k={k_padded}, n={n_padded}, fid={fidelity}"
        )

    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    density = 1.0 - float(sparsity)
    n_strips = max(1, n_padded // td)
    max_strips_per_tile = (n_strips + eff_tiles - 1) // eff_tiles
    k_tiles = max(1, k_padded // td)
    chunks = max(1, (m_rows + 63) // 64)
    chunk_rows = min(64, m_rows)
    g8 = max(1, spec.pad_m(chunk_rows) // spec.compute.min_m_group_rows)
    gu_mult = 2 if dual_dst_gu else 1
    fpu_scale = _fpu_scale_factor(spec)

    # Physical 16x16 block sparsity skips zero faces in FPU MVMUL proportionally to (1 - sparsity).
    eff_k_tiles = max(1.0, k_tiles * density)
    mvmul_cycles_per_strip = (
        eff_k_tiles * g8 * (14.0 * fidelity) * fpu_scale * gu_mult
        + (320.0 if dual_dst_gu else 120.0)
    )
    trisc_dispatch_overhead = 1800.0
    compute_cycles = chunks * (trisc_dispatch_overhead + max_strips_per_tile * mvmul_cycles_per_strip)

    # Effective compressed weight bytes in L1/DRAM scale by format (e.g. 80 B/face for BFP2) and (1 - sparsity).
    total_weight_bytes = compressed_weight_bytes(
        spec,
        k_padded=k_padded,
        n_padded=n_padded,
        weight_format=weight_format,
        sparsity=sparsity,
        dual_dst_gu=dual_dst_gu,
    )
    if l1_pinned:
        dram_cycles = 0.0
    else:
        dram_cycles = total_weight_bytes / _dram_bytes_per_cycle(spec) + 300.0

    epilogue_cycles = 0.0
    noc_cycles = 0.0
    if not xt_cached:
        rows_per_tile = max(1, (chunk_rows + eff_tiles - 1) // eff_tiles)
        pack_per_elem = 26.0 if has_pre_norm else 18.0
        if hadamard_block_dim == td:
            # Online H_16 butterfly rotation adds log2(16)=4 vector add/sub stages per element.
            pack_per_elem += 4.0 * _sfpu_scale_factor(spec)
        epilogue_cycles += chunks * rows_per_tile * k_padded * pack_per_elem
        noc_cycles += chunks * _sync_mcast_cycles(spec, eff_tiles, chunk_rows * k_padded * 2)

    elems_per_tile = max_strips_per_tile * td * m_rows
    passthrough = (not has_bias) and (not has_residual) and ((not has_activation) or hw_sfpu_act)
    if out_to_xtiled:
        epilogue_cycles += elems_per_tile * (12.0 if passthrough else 26.0)
        noc_cycles += _sync_mcast_cycles(spec, eff_tiles, spec.pad_m(m_rows) * n_padded * 2)
    else:
        if passthrough:
            epilogue_cycles += elems_per_tile * 3.0
        else:
            per_elem = 22.0 if (has_residual and not has_bias and not (has_activation and not hw_sfpu_act)) else 32.0
            if has_activation and not hw_sfpu_act:
                per_elem += 30.0
            epilogue_cycles += elems_per_tile * per_elem
        noc_cycles += _sync_mcast_cycles(spec, eff_tiles, m_rows * n_padded * 4)

    raw_total = max(compute_cycles, dram_cycles) + epilogue_cycles + noc_cycles
    total_cycles = calibration.apply("LINEAR_COMPRESSED", raw_total) if calibration is not None else raw_total
    return LayerCost(
        compute_cycles=compute_cycles,
        dram_cycles=dram_cycles,
        noc_cycles=noc_cycles,
        epilogue_cycles=epilogue_cycles,
        total_cycles=total_cycles,
        l1_pinned=l1_pinned,
        weight_bytes=total_weight_bytes,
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
    g8 = max(1, ((chunk_rows + spec.compute.min_m_group_rows - 1) // spec.compute.min_m_group_rows))
    gu_mult = 2 if dual_dst_gu else 1
    fpu_scale = _fpu_scale_factor(spec)

    # 3-TRISC Tensix FPU MVMUL on local rows_per_tile.
    mvmul_per_strip = (
        max(1, k_tiles) * g8 * (14.0 * fidelity) * fpu_scale * gu_mult
        + (320.0 if dual_dst_gu else 120.0)
    )
    compute_cycles = chunks * (1800.0 + max_strips_per_tile * mvmul_per_strip)

    strip_b = strip_bytes_for_format(spec, weight_format, k_padded) * gu_mult
    total_weight_bytes = n_strips * strip_b
    if l1_pinned:
        dram_cycles = 0.0
    else:
        dram_cycles = total_weight_bytes / _dram_bytes_per_cycle(spec) + 300.0

    noc_cycles = 0.0
    if xt_cached:
        pack_cyc = 0.0
    elif shared_pack:
        # All active tiles collaboratively pack M rows in 1 pass + 1 compact BF16 mcast.
        r_per_t = max(1, (m_rows + active_tiles - 1) // active_tiles)
        pack_per_elem = 26.0 if has_pre_norm else 18.0
        pack_cyc = r_per_t * k_padded * pack_per_elem
        nt_g = spec.pad_m(rows_per_tile)
        noc_cycles += _sync_mcast_cycles(spec, active_tiles, m_groups * k_tiles * nt_g * (spec.compute.tile_dim * 2))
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
        weight_bytes=total_weight_bytes,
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
    td = spec.compute.tile_dim
    k_mult = spec.compute.k_tile_multiple
    fpu_scale = _fpu_scale_factor(spec)
    sfpu_scale = _sfpu_scale_factor(spec)

    if active_tiles >= num_q_heads:
        tiles_per_head = active_tiles // num_q_heads
        rows_per_tile = (seq + tiles_per_head - 1) // tiles_per_head
        heads_per_tile = 1
    else:
        heads_per_tile = (num_q_heads + active_tiles - 1) // active_tiles
        rows_per_tile = seq
    bq_chunks = max(1, (rows_per_tile + 63) // 64)
    bq = min(64, rows_per_tile)
    g8 = max(1, (bq + spec.compute.min_m_group_rows - 1) // spec.compute.min_m_group_rows)
    kt_d = max(k_mult, spec.pad_k(head_dim) // td)
    d_strips = max(1, (head_dim + td - 1) // td)
    n_k_blocks = (seq + 63) // 64
    eff_k_blocks = max(1.0, n_k_blocks * (0.6 if causal else 1.0))

    # Collaborative multi-tile parallel pack of K_blk + V_blk (16x16 BF16 faces) per BK=64 block.
    face_elems = td * td
    face_bf16_bytes = face_elems * 2
    faces_per_blk = num_kv_heads * (4 * kt_d + d_strips * 4)
    faces_per_tile = max(1, (faces_per_blk + active_tiles - 1) // active_tiles)
    kv_pack_cyc = n_k_blocks * (
        faces_per_tile * face_elems * 14.0
        + _sync_mcast_cycles(spec, active_tiles, faces_per_blk * face_bf16_bytes)
    )
    # Per-tile Q pack + 3-TRISC FPU Q@K^T + HW SFPU Softmax + BF16 P pack + FPU P@V + online merge.
    q_pack_cyc = heads_per_tile * rows_per_tile * head_dim * 16.0
    qk_fpu_cyc = 1800.0 + 4 * kt_d * g8 * 28.0 * fpu_scale + g8 * 4 * 140.0 * sfpu_scale
    p_pack_cyc = bq * 64 * 12.0
    pv_fpu_cyc = 1800.0 + d_strips * 4 * g8 * 28.0 * fpu_scale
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
    td = spec.compute.tile_dim
    k_mult = spec.compute.k_tile_multiple
    fpu_scale = _fpu_scale_factor(spec)

    if active_tiles >= num_heads_a:
        tph = active_tiles // num_heads_a
        rows_per_tile = (m_rows + tph - 1) // tph
        heads_per_tile = 1
    else:
        heads_per_tile = (num_heads_a + active_tiles - 1) // active_tiles
        rows_per_tile = m_rows
    kt_k = max(k_mult, spec.pad_k(k_per_head) // td)
    n_blocks = max(1, (n_per_head + 63) // 64)
    g8 = max(1, (min(64, rows_per_tile) + spec.compute.min_m_group_rows - 1) // spec.compute.min_m_group_rows)
    face_elems = td * td
    face_bf16_bytes = face_elems * 2
    faces_per_blk = num_heads_b * 4 * kt_k
    faces_per_tile = max(1, (faces_per_blk + active_tiles - 1) // active_tiles)
    b_pack_cyc = n_blocks * (
        faces_per_tile * face_elems * 14.0
        + _sync_mcast_cycles(spec, active_tiles, faces_per_blk * face_bf16_bytes)
    )
    fpu_cyc = heads_per_tile * n_blocks * (1800.0 + 4 * kt_k * g8 * 28.0 * fpu_scale)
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


def estimate_pool2d_layer(
    spec: TargetSpec,
    h_out: int,
    w_out: int,
    channels: int,
    kh: int,
    kw: int,
    active_tiles: int,
    pool_mode: str = "max",
    out_height_sharded: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate critical-path cycles for row-parallel 2D max/avg pooling."""
    if h_out < 0 or w_out < 0 or channels < 0 or kh < 0 or kw < 0:
        raise ValueError(
            f"Pool2d dimensions must be non-negative, got h={h_out}, w={w_out}, c={channels}, kh={kh}, kw={kw}"
        )
    m_out = h_out * w_out
    if m_out == 0 or channels == 0 or kh == 0 or kw == 0:
        return 0.0
    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    rows_per_tile = max(1, (m_out + eff_tiles - 1) // eff_tiles)
    cyc_per_tap = 12.0 if pool_mode.strip().lower().startswith("avg") else 10.0
    compute_cyc = rows_per_tile * channels * (kh * kw * cyc_per_tap + 6.0)
    out_bytes = m_out * channels * 4
    noc_cyc = 0.0 if out_height_sharded else _sync_mcast_cycles(spec, eff_tiles, out_bytes)
    raw = compute_cyc + noc_cyc
    return calibration.apply("POOL2D", raw) if calibration is not None else raw


def estimate_resize_layer(
    spec: TargetSpec,
    h_out: int,
    w_out: int,
    channels: int,
    active_tiles: int,
    mode: str = "bilinear",
    out_height_sharded: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate critical-path cycles for row-parallel 2D nearest or bilinear Resize."""
    if h_out < 0 or w_out < 0 or channels < 0:
        raise ValueError(f"Resize dimensions must be non-negative, got h={h_out}, w={w_out}, c={channels}")
    m_out = h_out * w_out
    if m_out == 0 or channels == 0:
        return 0.0
    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    rows_per_tile = max(1, (m_out + eff_tiles - 1) // eff_tiles)
    is_nearest = mode.strip().lower() == "nearest"
    per_pixel = 24.0 if is_nearest else 48.0
    per_elem = 14.0 if is_nearest else 44.0
    compute_cyc = rows_per_tile * (per_pixel + channels * per_elem)
    out_bytes = m_out * channels * 4
    noc_cyc = 0.0 if out_height_sharded else _sync_mcast_cycles(spec, eff_tiles, out_bytes)
    raw = compute_cyc + noc_cyc
    return calibration.apply("RESIZE", raw) if calibration is not None else raw


def estimate_grid_sample_layer(
    spec: TargetSpec,
    h_out: int,
    w_out: int,
    channels: int,
    active_tiles: int,
    mode: str = "bilinear",
    out_height_sharded: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate critical-path cycles for row-parallel 2D bilinear/nearest GridSample."""
    if h_out < 0 or w_out < 0 or channels < 0:
        raise ValueError(f"GridSample dimensions must be non-negative, got h={h_out}, w={w_out}, c={channels}")
    m_out = h_out * w_out
    if m_out == 0 or channels == 0:
        return 0.0
    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    rows_per_tile = max(1, (m_out + eff_tiles - 1) // eff_tiles)
    is_nearest = mode.strip().lower() == "nearest"
    per_pixel = 40.0 if is_nearest else 64.0
    per_elem = 18.0 if is_nearest else 52.0
    compute_cyc = rows_per_tile * (per_pixel + channels * per_elem)
    out_bytes = m_out * channels * 4
    noc_cyc = 0.0 if out_height_sharded else _sync_mcast_cycles(spec, eff_tiles, out_bytes)
    raw = compute_cyc + noc_cyc
    return calibration.apply("GRID_SAMPLE", raw) if calibration is not None else raw


def estimate_tier3_dram_transfer(
    bytes: int,
    direction: str,
    spec: TargetSpec,
    num_channels: int = 1,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate cycles for a Tier-3 GDDR6 activation transfer respecting SYS-1419 and Dual-NoC.

    Args:
        bytes: Logical transfer size in bytes (padded to ``spec.memory.dram_min_req_bytes``
            and ``spec.memory.dram_align_bytes``).
        direction: Transfer direction (``"read"``/``"load"``/``"dram_load"`` on ``read_noc``
            or ``"write"``/``"spill"``/``"dram_spill"`` on ``write_noc``).
        spec: Target hardware specification providing clock, DRAM channels/bandwidth,
            SYS-1419 minimum request size, and NoC bulk chunk size.
        num_channels: Number of DRAM channels striped in parallel (clamped to
            ``[1, spec.memory.dram_channels]``).
        calibration: Optional HIL calibration adjustment.
    """
    nbytes = int(bytes)
    if nbytes < 0:
        raise ValueError(f"Transfer size must be >= 0, got {nbytes}")
    dir_norm = direction.strip().lower()
    if dir_norm in _DRAM_READ_DIRS:
        is_read = True
    elif dir_norm in _DRAM_WRITE_DIRS:
        is_read = False
    else:
        raise ValueError(
            f"Unsupported Tier-3 DRAM direction {direction!r}; expected one of "
            f"{sorted(_DRAM_READ_DIRS | _DRAM_WRITE_DIRS)}"
        )
    if nbytes == 0:
        return 0.0

    min_req = max(1, spec.memory.dram_min_req_bytes)
    align = max(1, spec.memory.dram_align_bytes)
    raw_eff = max(nbytes, min_req)
    eff_bytes = ((raw_eff + align - 1) // align) * align

    max_bulk = max(min_req, spec.noc.max_bulk_bytes)
    num_chunks = max(1, (eff_bytes + max_bulk - 1) // max_bulk)

    total_ch = max(1, spec.memory.dram_channels)
    eff_ch = max(1, min(int(num_channels), total_ch))
    per_ch_dram_bpc = _dram_bytes_per_cycle(spec) / float(total_ch)
    eff_bpc = min(eff_ch * per_ch_dram_bpc, eff_ch * spec.noc.bandwidth_bytes_per_cycle)

    base_lat = 360.0 if is_read else 280.0
    per_chunk_lat = 48.0 if is_read else 36.0
    raw = base_lat + num_chunks * per_chunk_lat + eff_bytes / eff_bpc
    op_tag = "DRAM_LOAD" if is_read else "DRAM_SPILL"
    return calibration.apply(op_tag, raw) if calibration is not None else raw


def estimate_gather_layer(
    spec: TargetSpec,
    num_indices: int,
    embed_dim: int,
    active_tiles: int,
    elem_bytes: int = 4,
    table_in_dram: bool = False,
    out_height_sharded: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate critical-path cycles for row-parallel Gather / Embedding lookup."""
    if num_indices < 0 or embed_dim < 0 or elem_bytes < 1:
        raise ValueError(
            f"Gather dimensions invalid: num_indices={num_indices}, embed_dim={embed_dim}, elem_bytes={elem_bytes}"
        )
    if num_indices == 0 or embed_dim == 0:
        return 0.0
    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    rows_per_tile = max(1, (num_indices + eff_tiles - 1) // eff_tiles)
    dram_cyc = (
        rows_per_tile * estimate_tier3_dram_transfer(embed_dim * elem_bytes, "read", spec)
        if table_in_dram
        else 0.0
    )
    compute_cyc = rows_per_tile * (20.0 + embed_dim * 10.0) + dram_cyc
    out_bytes = num_indices * embed_dim * elem_bytes
    noc_cyc = 0.0 if out_height_sharded else _sync_mcast_cycles(spec, eff_tiles, out_bytes)
    raw = compute_cyc + noc_cyc
    return calibration.apply("GATHER", raw) if calibration is not None else raw


def estimate_adarms_norm_layer(
    spec: TargetSpec,
    m_rows: int,
    k_logical: int,
    active_tiles: int,
    per_row_cond: bool = False,
    out_height_sharded: bool = False,
    calibration: Optional[CostModelCalibration] = None,
) -> float:
    """Estimate critical-path cycles for row-parallel Adaptive RMSNorm (AdaRMSNorm)."""
    if m_rows < 0 or k_logical < 0:
        raise ValueError(f"AdaRMSNorm dimensions must be non-negative, got m={m_rows}, k={k_logical}")
    if m_rows == 0 or k_logical == 0:
        return 0.0
    eff_tiles = _clamp_active_tiles(spec, active_tiles)
    rows_per_tile = max(1, (m_rows + eff_tiles - 1) // eff_tiles)
    cyc_per_elem = 38.0 if per_row_cond else 34.0
    compute_cyc = rows_per_tile * (40.0 + k_logical * cyc_per_elem)
    out_bytes = m_rows * k_logical * 4
    noc_cyc = 0.0 if out_height_sharded else _sync_mcast_cycles(spec, eff_tiles, out_bytes)
    raw = compute_cyc + noc_cyc
    return calibration.apply("ADARMS_NORM", raw) if calibration is not None else raw
