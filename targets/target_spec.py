# SPDX-License-Identifier: Apache-2.0
"""Hardware TargetSpec abstraction and registry.

Compiler passes (AT-Turbo optimizer, AT-Verify validator, and AT-Emit codegen)
consume a ``TargetSpec`` rather than hardcoding chip parameters. Supporting a
new accelerator requires adding a ``spec.json``, cost model, and emitter backend
under ``targets/<target_id>/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

TARGETS_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GridSpec:
    """Tensix compute grid dimensions and harvesting capability."""

    usable_rows: int
    usable_cols: int
    usable_tiles: int
    max_tiles: int
    harvest_aware: bool


@dataclass(frozen=True)
class MemorySpec:
    """On-chip per-tile L1 SRAM and off-chip DRAM memory parameters."""

    l1_bytes_per_tile: int
    l1_end_addr: int
    l1_align_bytes: int
    arc_scratch_addr: int
    arc_scratch_bytes: int
    dram_channels: int
    dram_peak_gbps: float
    dram_sustained_gbps: float
    dram_min_req_bytes: int
    dram_align_bytes: int


@dataclass(frozen=True)
class NocSpec:
    """Dual-NoC routing, bulk transfer, and multicast parameters."""

    num_nocs: int
    read_noc: int
    write_noc: int
    max_bulk_bytes: int
    mcast_max_rects: int
    mcast_id: int
    bandwidth_bytes_per_cycle: float


@dataclass(frozen=True)
class SiliconHazardSpec:
    """Silicon-level safety invariants enforced by Stage 4 AT-Verify and Gate 0."""

    noc_read_landing_race: bool
    require_global_landed_barrier: bool
    require_overlay_icache_invalidate: bool
    require_single_cb_producer: bool
    require_trisc_equal_trips: bool
    forbid_unacked_linked_mcast: bool
    require_bounded_waits: bool
    require_sfpu_interlock_check: bool
    banned_fp_instructions: List[str]
    kmd_reserved_tlb_index: int


@dataclass(frozen=True)
class ComputeSpec:
    """Tensix FPU and SFPU tiling, data format, and throughput parameters."""

    tile_dim: int
    k_tile_multiple: int
    min_m_group_rows: int
    supported_formats: List[str]
    supported_fidelities: List[int]
    default_weight_format: str
    default_fidelity: int
    fpu_macs_per_cycle_lofi: int
    sfpu_lanes: int


@dataclass(frozen=True)
class TargetSpec:
    """Complete static hardware specification for a Tenstorrent accelerator target."""

    target_id: str
    display_name: str
    architecture: str
    clock_ghz: float
    grid: GridSpec
    memory: MemorySpec
    noc: NocSpec
    compute: ComputeSpec
    hazards: SiliconHazardSpec
    l1_layout_defaults: Dict[str, int]
    tile_processors: Dict[str, Any]
    toolchain: Dict[str, str]
    raw: Dict[str, Any]

    def total_l1_bytes(self) -> int:
        """Return aggregate usable L1 SRAM capacity across the Tensix grid in bytes."""
        return self.grid.usable_tiles * self.memory.l1_bytes_per_tile

    def strip_bytes(self, fmt: str, k_padded: int) -> int:
        """Return packed size in bytes for one 16-row weight strip across ``k_padded`` columns."""
        kt = k_padded // self.compute.tile_dim
        if fmt == "BF16":
            return kt * 512
        if fmt == "BFP8":
            return kt * 272
        if fmt == "BFP4":
            return kt * 144
        raise ValueError(f"Unsupported weight format {fmt!r} for target {self.target_id}")

    def pad_k(self, k: int) -> int:
        """Round reduction dimension ``k`` up to the hardware tile multiple."""
        mult = self.compute.tile_dim * self.compute.k_tile_multiple
        return ((k + mult - 1) // mult) * mult

    def pad_n(self, n: int) -> int:
        """Round output feature dimension ``n`` up to the hardware strip width."""
        d = self.compute.tile_dim
        return ((n + d - 1) // d) * d

    def pad_m(self, m: int) -> int:
        """Round sequence/row dimension ``m`` up to the minimum FPU row-group multiple."""
        g = self.compute.min_m_group_rows
        return ((m + g - 1) // g) * g

    def cycles_to_us(self, cycles: float) -> float:
        """Convert Tensix clock cycles to microseconds at ``clock_ghz``."""
        return cycles / (self.clock_ghz * 1000.0)


def load_target_spec(path: Path) -> TargetSpec:
    """Load and parse a ``TargetSpec`` from a JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TargetSpec(
        target_id=raw["target_id"],
        display_name=raw["display_name"],
        architecture=raw["architecture"],
        clock_ghz=float(raw["clock_ghz"]),
        grid=GridSpec(**raw["grid"]),
        memory=MemorySpec(**raw["memory"]),
        noc=NocSpec(**raw["noc"]),
        compute=ComputeSpec(**raw["compute"]),
        hazards=SiliconHazardSpec(**raw["silicon_hazards"]),
        l1_layout_defaults=dict(raw["l1_layout_defaults"]),
        tile_processors=dict(raw["tile_processors"]),
        toolchain=dict(raw["toolchain"]),
        raw=raw,
    )


def get_target(target_id: str = "blackhole_p150") -> TargetSpec:
    """Load a registered ``TargetSpec`` by identifier from ``targets/<target_id>/spec.json``."""
    spec_path = TARGETS_ROOT / target_id / "spec.json"
    if not spec_path.exists():
        available = list_targets()
        raise KeyError(f"Unknown target {target_id!r}; available targets: {available}")
    return load_target_spec(spec_path)


def list_targets() -> List[str]:
    """Return sorted identifiers of all hardware targets registered under ``targets/``."""
    return sorted(
        p.parent.name for p in TARGETS_ROOT.glob("*/spec.json") if p.is_file()
    )
