# SPDX-License-Identifier: Apache-2.0
"""First-class Distributed Layout IR and Blackhole NoC Collective Cost Physics.

Models per-tensor sharding, replication, spatial halo extents, and off-chip DRAM
placement across a 2D Tensix mesh (e.g., Blackhole p150 10x12 = 120 tiles),
together with physics-grounded transfer cycle estimates for Zero-Tile-0 Dual-NoC
collectives vs. legacy Tile-0 gather+multicast baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, Tuple

from targets.target_spec import TargetSpec


class LayoutKind(str, Enum):
    """Canonical distributed tensor placement kinds on a 2D Tensix grid."""

    REPLICATED = "REPLICATED"
    SHARD_H = "SHARD_H"
    SHARD_W = "SHARD_W"
    SHARD_2D = "SHARD_2D"
    SHARD_HEAD = "SHARD_HEAD"
    REPLICATED_ROW = "REPLICATED_ROW"
    REPLICATED_COL = "REPLICATED_COL"
    DRAM_TILED = "DRAM_TILED"
    PERSISTENT_L1_KV = "PERSISTENT_L1_KV"


class CollectiveKind(str, Enum):
    """Supported inter-tile collective communication primitives."""

    NONE = "NONE"
    ROW_ALLGATHER = "ROW_ALLGATHER"
    COL_RING_ALLGATHER = "COL_RING_ALLGATHER"
    RING_ALLGATHER_DUAL_NOC = "RING_ALLGATHER_DUAL_NOC"
    REDUCE_SCATTER_DUAL_NOC = "REDUCE_SCATTER_DUAL_NOC"
    HALO_EXCHANGE_1HOP = "HALO_EXCHANGE_1HOP"
    SUBGRID_SYNC = "SUBGRID_SYNC"
    SUMMA_2D = "SUMMA_2D"
    TILE0_GATHER_MCAST = "TILE0_GATHER_MCAST"


VALID_LAYOUT_KINDS = frozenset(k.value for k in LayoutKind)
VALID_COLLECTIVE_KINDS = frozenset(k.value for k in CollectiveKind)

_DTYPE_BYTES_PER_ELEM: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "bfp8": 1.0625,
    "bfp4": 0.5625,
}

# Silicon-calibrated Blackhole p150b collective overheads at 1.35 GHz.
SUBGRID_ROW_SYNC_CYCLES = 540.0       # ~0.40 us intra-row/subgrid atomic barrier
HALO_1HOP_BASE_CYCLES = 770.0         # ~0.57 us zero-barrier Dual-NoC 1-hop halo
RING_HOP_LATENCY_CYCLES = 18.0        # per-hop torus credit/routing latency
ROW_TILE_OVERHEAD_CYCLES = 12.0       # per-tile intra-row gather arrival skew


@dataclass(frozen=True)
class DistLayout:
    """First-class distributed tensor layout across a 2D Tensix mesh."""

    kind: str
    grid_rows: int = 10
    grid_cols: int = 12
    dtype: str = "bf16"
    shard_axis_0: int = 1
    shard_axis_1: int = 1
    halo_top: int = 0
    halo_bottom: int = 0

    def __post_init__(self) -> None:
        kind_val = self.kind.value if isinstance(self.kind, Enum) else str(self.kind)
        if kind_val not in VALID_LAYOUT_KINDS:
            raise ValueError(
                f"Unknown layout kind {self.kind!r}; expected one of {sorted(VALID_LAYOUT_KINDS)}"
            )
        dtype_val = str(self.dtype).lower()
        if dtype_val not in _DTYPE_BYTES_PER_ELEM:
            raise ValueError(
                f"Unsupported layout dtype {self.dtype!r}; expected one of {sorted(_DTYPE_BYTES_PER_ELEM)}"
            )
        if self.grid_rows < 1 or self.grid_cols < 1:
            raise ValueError(f"Grid dimensions must be >= 1, got ({self.grid_rows}, {self.grid_cols})")
        if self.shard_axis_0 < 1 or self.shard_axis_1 < 1:
            raise ValueError(
                f"Shard factors must be >= 1, got ({self.shard_axis_0}, {self.shard_axis_1})"
            )
        if self.halo_top < 0 or self.halo_bottom < 0:
            raise ValueError(
                f"Halo rows must be >= 0, got top={self.halo_top}, bottom={self.halo_bottom}"
            )
        object.__setattr__(self, "kind", kind_val)
        object.__setattr__(self, "dtype", dtype_val)

    def bytes_per_elem(self) -> float:
        """Return average storage bytes per logical tensor element for ``dtype``."""
        return _DTYPE_BYTES_PER_ELEM[self.dtype]

    @property
    def effective_shard_0(self) -> int:
        """Effective row-axis shard count P_r for this layout."""
        if self.kind == LayoutKind.REPLICATED.value:
            return 1
        if self.kind in (LayoutKind.SHARD_H.value, LayoutKind.REPLICATED_ROW.value):
            return self.shard_axis_0 if self.shard_axis_0 > 1 else self.grid_rows
        if self.kind == LayoutKind.SHARD_W.value:
            return 1
        if self.kind == LayoutKind.REPLICATED_COL.value:
            return self.shard_axis_0 if self.shard_axis_0 > 1 else self.grid_rows
        if self.kind == LayoutKind.SHARD_2D.value:
            if self.shard_axis_0 == 1 and self.shard_axis_1 == 1:
                return self.grid_rows
            return self.shard_axis_0
        if self.shard_axis_0 == 1 and self.shard_axis_1 == 1:
            return self.grid_rows
        return self.shard_axis_0

    @property
    def effective_shard_1(self) -> int:
        """Effective column-axis shard count P_c for this layout."""
        if self.kind == LayoutKind.REPLICATED.value:
            return 1
        if self.kind == LayoutKind.SHARD_H.value:
            return 1
        if self.kind in (LayoutKind.SHARD_W.value, LayoutKind.REPLICATED_COL.value):
            return self.shard_axis_1 if self.shard_axis_1 > 1 else self.grid_cols
        if self.kind == LayoutKind.REPLICATED_ROW.value:
            return self.shard_axis_1 if self.shard_axis_1 > 1 else self.grid_cols
        if self.kind == LayoutKind.SHARD_2D.value:
            if self.shard_axis_0 == 1 and self.shard_axis_1 == 1:
                return self.grid_cols
            return self.shard_axis_1
        if self.shard_axis_0 == 1 and self.shard_axis_1 == 1:
            return self.grid_cols
        return self.shard_axis_1

    @property
    def total_shards(self) -> int:
        """Number of disjoint data partitions across the mesh for one logical tensor."""
        if self.kind == LayoutKind.REPLICATED.value:
            return 1
        if self.kind in (LayoutKind.SHARD_H.value, LayoutKind.REPLICATED_ROW.value):
            return self.effective_shard_0
        if self.kind in (LayoutKind.SHARD_W.value, LayoutKind.REPLICATED_COL.value):
            return self.effective_shard_1
        return self.effective_shard_0 * self.effective_shard_1

    def tile_slice_bytes(self, logical_elems: int) -> int:
        """Compute per-tile L1/DRAM byte footprint for a tensor with ``logical_elems`` elements."""
        if logical_elems <= 0:
            return 0
        per_tile_elems = math.ceil(logical_elems / max(1, self.total_shards))
        return int(math.ceil(per_tile_elems * self.bytes_per_elem()))

    def compatible_zero_comm(self, other: "DistLayout") -> bool:
        """Return True when ``self`` can feed ``other`` locally with zero NoC traffic."""
        if (
            self.grid_rows != other.grid_rows
            or self.grid_cols != other.grid_cols
            or self.dtype != other.dtype
        ):
            return False

        # Off-chip DRAM tensors are only zero-comm compatible with identical DRAM layouts.
        if self.kind == LayoutKind.DRAM_TILED.value or other.kind == LayoutKind.DRAM_TILED.value:
            return (
                self.kind == other.kind
                and self.effective_shard_0 == other.effective_shard_0
                and self.effective_shard_1 == other.effective_shard_1
            )

        # Persistent KV cache slots require exact layout & shard match.
        if (
            self.kind == LayoutKind.PERSISTENT_L1_KV.value
            or other.kind == LayoutKind.PERSISTENT_L1_KV.value
        ):
            return (
                self.kind == other.kind
                and self.effective_shard_0 == other.effective_shard_0
                and self.effective_shard_1 == other.effective_shard_1
            )

        halo_ok = (self.halo_top >= other.halo_top) and (self.halo_bottom >= other.halo_bottom)

        if self.kind == other.kind:
            return (
                self.effective_shard_0 == other.effective_shard_0
                and self.effective_shard_1 == other.effective_shard_1
                and halo_ok
            )

        # A fully replicated L1 tensor satisfies any L1 sharded consumer locally.
        if self.kind == LayoutKind.REPLICATED.value:
            return True

        # Row-replicated tensor already supplies every tile in row r with row r's full width.
        if self.kind == LayoutKind.REPLICATED_ROW.value:
            if other.kind in (LayoutKind.SHARD_H.value, LayoutKind.SHARD_2D.value):
                return self.effective_shard_0 == other.effective_shard_0 and halo_ok

        # Col-replicated tensor already supplies every tile in col c with col c's full height.
        if self.kind == LayoutKind.REPLICATED_COL.value:
            if other.kind in (LayoutKind.SHARD_W.value, LayoutKind.SHARD_2D.value):
                return self.effective_shard_1 == other.effective_shard_1 and halo_ok

        return False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize layout to a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "dtype": self.dtype,
            "shard_axis_0": self.shard_axis_0,
            "shard_axis_1": self.shard_axis_1,
            "halo_top": self.halo_top,
            "halo_bottom": self.halo_bottom,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DistLayout":
        """Deserialize a ``DistLayout`` from a dictionary."""
        return cls(
            kind=str(d["kind"]),
            grid_rows=int(d.get("grid_rows", 10)),
            grid_cols=int(d.get("grid_cols", 12)),
            dtype=str(d.get("dtype", "bf16")),
            shard_axis_0=int(d.get("shard_axis_0", 1)),
            shard_axis_1=int(d.get("shard_axis_1", 1)),
            halo_top=int(d.get("halo_top", 0)),
            halo_bottom=int(d.get("halo_bottom", 0)),
        )


def tile0_gather_mcast_cycles(tensor_bytes: int, active_tiles: int, spec: TargetSpec) -> float:
    """Legacy Tile-0 root hub gather + full-grid multicast cycle model for comparison."""
    if active_tiles <= 1:
        return 0.0
    bw_1noc = max(1.0, float(spec.noc.bandwidth_bytes_per_cycle))
    cols = max(1, spec.grid.usable_cols)
    rects = 1 if (active_tiles <= cols or (active_tiles % cols) == 0) else 2
    two_full_syncs = 2100.0 + 18.0 * active_tiles + 550.0 * rects
    return (2.0 * max(0, tensor_bytes)) / bw_1noc + two_full_syncs


def layout_transfer_cycles(
    src: DistLayout,
    dst: DistLayout,
    tensor_bytes: int,
    spec: TargetSpec,
) -> Tuple[str, float]:
    """Return ``(collective_kind, predicted_cycles)`` to convert ``src`` to ``dst``.

    Grounded in Blackhole p150b Dual-NoC physics:
      - 64 B/cycle per NoC (128 B/cycle bidirectional Dual-NoC)
      - ~540 cycles (0.40 us) subgrid row/column barrier
      - ~770 cycles (0.57 us) zero-barrier 1-hop Dual-NoC spatial halo exchange
      - Legacy Tile-0 hub baseline: ``2 * tensor_bytes / 64 + 2 * full_sync``
    """
    if src.compatible_zero_comm(dst):
        return (CollectiveKind.NONE.value, 0.0)

    nbytes = max(0, int(tensor_bytes))
    bw_1noc = max(1.0, float(spec.noc.bandwidth_bytes_per_cycle))
    bw_2noc = float(max(1, spec.noc.num_nocs)) * bw_1noc
    dram_bw_bpc = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)

    # 1. Spatial 1-hop halo exchange on SHARD_H (zero global barriers).
    if (
        src.kind == LayoutKind.SHARD_H.value
        and dst.kind == LayoutKind.SHARD_H.value
        and src.effective_shard_0 == dst.effective_shard_0
        and (dst.halo_top > src.halo_top or dst.halo_bottom > src.halo_bottom)
    ):
        delta_halo = max(0, dst.halo_top - src.halo_top) + max(0, dst.halo_bottom - src.halo_bottom)
        p_r = max(1, dst.effective_shard_0)
        # Estimate halo payload proportionally to halo row delta (nominal 64 rows per height shard).
        halo_est_bytes = (nbytes / max(1.0, float(p_r * 64))) * float(delta_halo)
        return (CollectiveKind.HALO_EXCHANGE_1HOP.value, HALO_1HOP_BASE_CYCLES + halo_est_bytes / bw_2noc)

    # 2. 1D intra-row All-Gather: SHARD_2D(P_r, P_c) -> REPLICATED_ROW(P_r, P_c) (P_r parallel rows!).
    if (
        src.kind == LayoutKind.SHARD_2D.value
        and dst.kind == LayoutKind.REPLICATED_ROW.value
        and src.effective_shard_0 == dst.effective_shard_0
    ):
        p_r = max(1, src.effective_shard_0)
        p_c = max(1, src.effective_shard_1)
        row_bytes = nbytes / float(p_r)
        gather_frac = float(max(0, p_c - 1)) / float(p_c)
        # Intra-row gather to row leader + 1D row mcast across p_c tiles + 2 subgrid row barriers.
        cyc = ((gather_frac + 1.0) * row_bytes) / bw_1noc + 2.0 * SUBGRID_ROW_SYNC_CYCLES + p_c * ROW_TILE_OVERHEAD_CYCLES
        return (CollectiveKind.ROW_ALLGATHER.value, cyc)

    # 3. 1D intra-column Ring All-Gather: SHARD_2D(P_r, P_c) -> REPLICATED_COL(P_r, P_c)
    #    or REPLICATED_ROW -> REPLICATED (all P_c columns run in parallel).
    if (
        (
            src.kind == LayoutKind.SHARD_2D.value
            and dst.kind == LayoutKind.REPLICATED_COL.value
            and src.effective_shard_1 == dst.effective_shard_1
        )
        or (src.kind == LayoutKind.REPLICATED_ROW.value and dst.kind == LayoutKind.REPLICATED.value)
    ):
        p_r = max(1, src.effective_shard_0)
        p_c = max(1, src.effective_shard_1)
        col_bytes = nbytes if src.kind == LayoutKind.REPLICATED_ROW.value else (nbytes / float(p_c))
        ring_frac = float(max(0, p_r - 1)) / float(p_r)
        hops = max(1, p_r // 2)
        cyc = (ring_frac * col_bytes) / bw_2noc + hops * RING_HOP_LATENCY_CYCLES + SUBGRID_ROW_SYNC_CYCLES
        return (CollectiveKind.COL_RING_ALLGATHER.value, cyc)

    # 4. REPLICATED_COL -> REPLICATED via P_r parallel intra-row all-gathers.
    if src.kind == LayoutKind.REPLICATED_COL.value and dst.kind == LayoutKind.REPLICATED.value:
        p_c = max(1, src.effective_shard_1)
        gather_frac = float(max(0, p_c - 1)) / float(p_c)
        cyc = ((gather_frac + 1.0) * nbytes) / bw_1noc + 2.0 * SUBGRID_ROW_SYNC_CYCLES + p_c * ROW_TILE_OVERHEAD_CYCLES
        return (CollectiveKind.ROW_ALLGATHER.value, cyc)

    # 5. Dual-NoC Reduce-Scatter: partial-K SHARD_2D -> SHARD_W or SHARD_H.
    if src.kind == LayoutKind.SHARD_2D.value and dst.kind in (
        LayoutKind.SHARD_W.value,
        LayoutKind.SHARD_H.value,
    ):
        if dst.kind == LayoutKind.SHARD_W.value:
            p_red = max(1, src.effective_shard_0)
            p_par = max(1, src.effective_shard_1)
        else:
            p_red = max(1, src.effective_shard_1)
            p_par = max(1, src.effective_shard_0)
        grp_bytes = nbytes / float(p_par)
        ring_frac = float(max(0, p_red - 1)) / float(p_red)
        hops = max(1, p_red // 2)
        # Dual-NoC bidirectional ring reduce-scatter + lightweight local accumulation.
        cyc = (ring_frac * grp_bytes) / bw_2noc + hops * (2.0 * RING_HOP_LATENCY_CYCLES) + SUBGRID_ROW_SYNC_CYCLES
        return (CollectiveKind.REDUCE_SCATTER_DUAL_NOC.value, cyc)

    # 6. Off-chip DRAM staging / streaming transitions.
    if src.kind == LayoutKind.DRAM_TILED.value or dst.kind == LayoutKind.DRAM_TILED.value:
        dram_cyc = nbytes / max(1.0, dram_bw_bpc) + 300.0
        if dst.kind == LayoutKind.REPLICATED.value:
            active_t = min(spec.grid.usable_tiles, src.grid_rows * src.grid_cols)
            return (
                CollectiveKind.TILE0_GATHER_MCAST.value,
                dram_cyc + tile0_gather_mcast_cycles(nbytes, active_t, spec),
            )
        return (CollectiveKind.SUBGRID_SYNC.value, dram_cyc + SUBGRID_ROW_SYNC_CYCLES)

    # 7. Zero-Tile-0 Dual-NoC Bidirectional Ring All-Gather:
    #    SHARD_W / SHARD_H / SHARD_2D / SHARD_HEAD -> REPLICATED (or general all-to-all reshuffle).
    p_ring = max(1, src.total_shards)
    if p_ring <= 1:
        return (CollectiveKind.SUBGRID_SYNC.value, SUBGRID_ROW_SYNC_CYCLES)
    ring_frac = float(p_ring - 1) / float(p_ring)
    hops = max(1, p_ring // 2)
    cyc = (ring_frac * nbytes) / bw_2noc + hops * RING_HOP_LATENCY_CYCLES + SUBGRID_ROW_SYNC_CYCLES
    return (CollectiveKind.RING_ALLGATHER_DUAL_NOC.value, cyc)
