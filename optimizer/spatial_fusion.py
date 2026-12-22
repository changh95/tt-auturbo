# SPDX-License-Identifier: Apache-2.0
"""Stage 3: Spatial Halo Exchange & Vertical L1 Strip Fusion Planner.

Partitions chains of 2D convolutions across height-sharded (``SHARD_H``) Tensix
tile rows, propagates exact top/bottom halo rows backward through stacked
``kh x kw`` and strided layers, models line-buffered per-tile vertical L1 strip
footprints, splits into maximal L1-resident chains when exceeding the per-tile
scratch budget, and quantifies DRAM activation spill avoided and 1-hop Dual-NoC
halo exchange latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

from ir.layout import HALO_1HOP_BASE_CYCLES

_DTYPE_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "bfp8": 1.0625,
    "bfp4": 0.5625,
}
_L1_ALIGN = 16
_DUAL_NOC_BPC = 128.0  # 64 B/cycle NoC0 + 64 B/cycle NoC1 bidirectional


def _align_up(value: int, alignment: int = _L1_ALIGN) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class SpatialConvSpec:
    """Static shape and kernel descriptor for a 2D convolution in a spatial chain."""

    op_id: str
    h_in: int
    w_in: int
    c_in: int
    c_out: int
    kh: int
    kw: int
    sh: int
    sw: int
    ph: int
    pw: int
    has_residual: bool = False
    act: str = "SILU"

    def __post_init__(self) -> None:
        if self.h_in < 1 or self.w_in < 1 or self.c_in < 1 or self.c_out < 1:
            raise ValueError(f"Conv {self.op_id!r} has non-positive spatial/channel dims")
        if self.kh < 1 or self.kw < 1 or self.sh < 1 or self.sw < 1:
            raise ValueError(f"Conv {self.op_id!r} has non-positive kernel/stride")
        if self.ph < 0 or self.pw < 0:
            raise ValueError(f"Conv {self.op_id!r} has negative padding")

    @property
    def h_out(self) -> int:
        """Output spatial height."""
        return (self.h_in + 2 * self.ph - self.kh) // self.sh + 1

    @property
    def w_out(self) -> int:
        """Output spatial width."""
        return (self.w_in + 2 * self.pw - self.kw) // self.sw + 1


@dataclass
class SpatialStripChain:
    """Maximal L1-resident vertical strip fusion chain partitioned across ``grid_rows``."""

    chain_id: str
    ops: List[SpatialConvSpec]
    grid_rows: int
    input_rows_per_tile: int
    halo_top_rows: int
    halo_bottom_rows: int
    output_rows_per_tile: int
    peak_l1_activation_bytes_per_tile: int
    fits_in_l1: bool
    dram_spill_bytes_saved: int
    halo_noc_bytes_per_tile: int
    estimated_halo_cycles: float


def propagate_halo_rows(ops: Sequence[SpatialConvSpec], grid_rows: int) -> Tuple[int, int]:
    """Propagate required top and bottom halo rows backward through stacked convolutions.

    For each layer ``(kh, sh, ph)`` mapping output range ``[y0 - ht, y1 + hb)`` back to
    nominal tile input ``[y0 * sh, y1 * sh)``:
      - ``ht_in = max(0, ht * sh + ph)``
      - ``hb_in = max(0, hb * sh + (kh - 1 - ph) - (sh - 1))``
    """
    if grid_rows <= 1 or not ops:
        return (0, 0)
    ht = 0
    hb = 0
    for op in reversed(ops):
        ht = max(0, ht * op.sh + op.ph)
        hb = max(0, hb * op.sh + (op.kh - 1 - op.ph) - (op.sh - 1))
    return (ht, hb)


def _evaluate_chain(
    chain_id: str,
    ops: Sequence[SpatialConvSpec],
    grid_rows: int,
    bpe: float,
    l1_scratch_budget: int,
) -> SpatialStripChain:
    first = ops[0]
    last = ops[-1]
    in_rows_per_tile = max(1, math.ceil(first.h_in / grid_rows))
    out_rows_per_tile = max(1, math.ceil(last.h_out / grid_rows))
    ht, hb = propagate_halo_rows(ops, grid_rows)

    # Line-buffered vertical strip L1 activation footprint per tile:
    #   - Input sliding window for op[0]: min(in_rows + ht + hb, op[0].kh) rows
    #   - Intermediate circular line buffer for each internal edge k -> k+1: op[k+1].kh rows
    #   - Residual skip line buffer (+1 row) for each op with has_residual=True
    #   - Streaming output line buffer (1 row) for op[-1]
    in_win_rows = min(in_rows_per_tile + ht + hb, first.kh)
    l1_bytes = _align_up(int(math.ceil(in_win_rows * first.w_in * first.c_in * bpe)))

    for k in range(len(ops) - 1):
        prod_op = ops[k]
        cons_op = ops[k + 1]
        edge_channels = max(prod_op.c_out, cons_op.c_in)
        edge_bytes = int(math.ceil(cons_op.kh * cons_op.w_in * edge_channels * bpe))
        l1_bytes += _align_up(edge_bytes)

    for op in ops:
        if op.has_residual:
            res_bytes = int(math.ceil(op.w_out * op.c_out * bpe))
            l1_bytes += _align_up(res_bytes)

    out_row_bytes = int(math.ceil(last.w_out * last.c_out * bpe))
    l1_bytes += _align_up(out_row_bytes)

    # DRAM activation spill avoided: every fused internal tensor avoids 1 DRAM write + 1 DRAM read.
    dram_saved = 0
    for k in range(len(ops) - 1):
        op_k = ops[k]
        dram_saved += 2 * int(math.ceil(op_k.h_out * op_k.w_out * op_k.c_out * bpe))

    # 1-hop Dual-NoC boundary halo exchange bytes and zero-barrier latency estimate.
    halo_rows = ht + hb
    halo_noc_bytes = int(math.ceil(halo_rows * first.w_in * first.c_in * bpe)) if halo_rows > 0 else 0
    est_halo_cycles = (
        0.0 if halo_noc_bytes == 0 else round(HALO_1HOP_BASE_CYCLES + halo_noc_bytes / _DUAL_NOC_BPC, 2)
    )

    return SpatialStripChain(
        chain_id=chain_id,
        ops=list(ops),
        grid_rows=grid_rows,
        input_rows_per_tile=in_rows_per_tile,
        halo_top_rows=ht,
        halo_bottom_rows=hb,
        output_rows_per_tile=out_rows_per_tile,
        peak_l1_activation_bytes_per_tile=l1_bytes,
        fits_in_l1=(l1_bytes <= l1_scratch_budget),
        dram_spill_bytes_saved=dram_saved,
        halo_noc_bytes_per_tile=halo_noc_bytes,
        estimated_halo_cycles=est_halo_cycles,
    )


def plan_spatial_strip_fusion(
    convs: Sequence[SpatialConvSpec],
    grid_rows: int = 10,
    dtype: str = "bf16",
    l1_scratch_budget: int = 327680,
) -> List[SpatialStripChain]:
    """Partition 2D convolutions into maximal L1-resident height-sharded vertical strip chains."""
    if grid_rows < 1:
        raise ValueError(f"grid_rows must be >= 1, got {grid_rows}")
    dtype_key = str(dtype).lower()
    if dtype_key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_BYTES)}")
    if l1_scratch_budget < 1:
        raise ValueError(f"l1_scratch_budget must be >= 1, got {l1_scratch_budget}")
    if not convs:
        return []

    bpe = _DTYPE_BYTES[dtype_key]
    chains: List[SpatialStripChain] = []
    cur_ops: List[SpatialConvSpec] = [convs[0]]

    for nxt in convs[1:]:
        prev = cur_ops[-1]
        spatial_match = (prev.h_out == nxt.h_in) and (prev.w_out == nxt.w_in)
        if spatial_match:
            trial_ops = cur_ops + [nxt]
            trial = _evaluate_chain("trial", trial_ops, grid_rows, bpe, l1_scratch_budget)
            one_hop_ok = (
                grid_rows == 1
                or (
                    trial.halo_top_rows <= trial.input_rows_per_tile
                    and trial.halo_bottom_rows <= trial.input_rows_per_tile
                )
            )
            if trial.fits_in_l1 and one_hop_ok:
                cur_ops = trial_ops
                continue

        chain_id = f"strip_chain_{len(chains):02d}"
        chains.append(_evaluate_chain(chain_id, cur_ops, grid_rows, bpe, l1_scratch_budget))
        cur_ops = [nxt]

    chain_id = f"strip_chain_{len(chains):02d}"
    chains.append(_evaluate_chain(chain_id, cur_ops, grid_rows, bpe, l1_scratch_budget))
    return chains
