# SPDX-License-Identifier: Apache-2.0
"""Stage 3: Zero-Tile-0 Distributed Collective & General 2D-SUMMA Planner.

Generates Blackhole-safe, deadlock-free collective transfer schedules (`NoCTransfer`
and subgrid `SyncBarrier` with explicit `tile_mask`) adhering strictly to:
  - NoC 0 for READs with Design (A) `GLOBAL_LANDED` guards
  - NoC 1 for WRITEs and acked, non-linked MCASTs (`WR_ACK`)
  - Zero overlapping full-grid multicasts
  - Acyclic `O(|E|)` topological-rank channel dependency certificates

Also plans general 2D-SUMMA GEMMs across normal (`10x12`), transposed (`12x10`),
and active subgrids with separate NoC 0 (A-mcast) and NoC 1 (W-mcast) rings and
static L1 double-buffer feasibility checks.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Set, Tuple

from ir.at_schedule import NoCTransfer, SyncBarrier
from ir.layout import (
    CollectiveKind,
    DistLayout,
    LayoutKind,
    SUBGRID_ROW_SYNC_CYCLES,
    layout_transfer_cycles,
)
from targets.target_spec import TargetSpec

# Channel identifiers in topological-rank deadlock-freedom certificates.
CHAN_NOC0 = 0
CHAN_NOC1 = 1
CHAN_BARRIER = 2

_SUMMA_TILE_DIM = 32
_WEIGHT_TILE_BYTES_32X32: Dict[str, int] = {
    "FP32": 4096,
    "BF16": 2048,
    "BFP8": 1088,   # 4 faces * 272 B
    "BFP4": 576,    # 4 faces * 144 B
}


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def verify_topo_rank_acyclic(edges: Sequence[Tuple[int, int, int]]) -> bool:
    """Verify in O(|V| + |E|) via Kahn's algorithm that ``topo_rank_edges`` form a DAG."""
    if not edges:
        return True
    adj: Dict[int, List[int]] = defaultdict(list)
    indeg: Dict[int, int] = defaultdict(int)
    nodes: Set[int] = set()
    for u, v, _ch in edges:
        if u == v:
            return False
        adj[u].append(v)
        indeg[v] += 1
        nodes.add(u)
        nodes.add(v)
    queue: deque[int] = deque(n for n in nodes if indeg[n] == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in adj.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return visited == len(nodes)


@dataclass
class CollectivePlan:
    """Concrete Zero-Tile-0 collective transfer, barrier, and deadlock-certificate plan."""

    kind: str
    src_layout: DistLayout
    dst_layout: DistLayout
    noc_transfers: List[NoCTransfer]
    barriers: List[SyncBarrier]
    predicted_cycles: float
    peak_l1_staging_bytes: int
    topo_rank_edges: List[Tuple[int, int, int]]


def plan_collective(
    src: DistLayout,
    dst: DistLayout,
    tensor_bytes: int,
    active_tiles: int,
    step_idx: int,
    spec: TargetSpec,
    seq_base: int = 1,
) -> CollectivePlan:
    """Synthesize concrete Blackhole-safe NoC transfers, subgrid barriers, and DAG edges."""
    if active_tiles < 1:
        raise ValueError(f"active_tiles must be >= 1, got {active_tiles}")
    if seq_base < 1:
        raise ValueError(f"seq_base must be >= 1, got {seq_base}")

    kind, pred_cycles = layout_transfer_cycles(src, dst, tensor_bytes, spec)
    nbytes = max(0, int(tensor_bytes))
    l1_align = spec.memory.l1_align_bytes
    base_addr = spec.l1_layout_defaults["scratch_base"]
    read_noc = spec.noc.read_noc
    write_noc = spec.noc.write_noc
    stride = max(128, active_tiles + 1)

    if kind == CollectiveKind.NONE.value or active_tiles == 1:
        return CollectivePlan(
            kind=CollectiveKind.NONE.value,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=[],
            barriers=[],
            predicted_cycles=0.0,
            peak_l1_staging_bytes=0,
            topo_rank_edges=[],
        )

    transfers: List[NoCTransfer] = []
    barriers: List[SyncBarrier] = []
    edges: List[Tuple[int, int, int]] = []
    seq = seq_base

    if kind == CollectiveKind.ROW_ALLGATHER.value:
        p_cols = min(max(1, src.effective_shard_1), active_tiles)
        p_rows = min(max(1, src.effective_shard_0), max(1, (active_tiles + p_cols - 1) // p_cols))
        row_bytes = _align_up(max(l1_align, math.ceil(nbytes / max(1, p_rows))), l1_align)

        for r in range(p_rows):
            row_tiles = [r * p_cols + c for c in range(p_cols) if r * p_cols + c < active_tiles]
            if not row_tiles:
                continue
            leader = row_tiles[-1]
            # Phase 0 -> 1: non-leader tiles gather row slice to row_leader on NoC 1.
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_row{r}_gather_wr",
                    step_idx=step_idx,
                    direction="WRITE",
                    noc_id=write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr,
                    size_bytes=row_bytes,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            for t in row_tiles:
                if t != leader:
                    edges.append((0 * stride + t, 1 * stride + leader, CHAN_NOC1))

            b_gather_id = f"barrier_s{step_idx}_row{r}_gather"
            barriers.append(
                SyncBarrier(
                    barrier_id=b_gather_id,
                    step_idx=step_idx,
                    seq_id=seq,
                    participating_tiles=list(row_tiles),
                    depends_on_barriers=[],
                    bounded_wait=True,
                    tile_mask=list(row_tiles),
                )
            )
            seq += 1
            for t in row_tiles:
                edges.append((1 * stride + leader, 2 * stride + t, CHAN_BARRIER))

            # Phase 2 -> 3: disjoint 1D intra-row acked NoC 1 multicast from row leader.
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_row{r}_bcast_mcast",
                    step_idx=step_idx,
                    direction="MCAST",
                    noc_id=write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr,
                    size_bytes=row_bytes,
                    guard_kind="WR_ACK",
                    linked_mcast=False,
                    acked_mcast=True,
                    bounded_wait=True,
                    used_after=True,
                )
            )
            for t in row_tiles:
                if t != leader:
                    edges.append((2 * stride + leader, 3 * stride + t, CHAN_NOC1))

            b_bcast_id = f"barrier_s{step_idx}_row{r}_bcast"
            barriers.append(
                SyncBarrier(
                    barrier_id=b_bcast_id,
                    step_idx=step_idx,
                    seq_id=seq,
                    participating_tiles=list(row_tiles),
                    depends_on_barriers=[b_gather_id],
                    bounded_wait=True,
                    tile_mask=list(row_tiles),
                )
            )
            seq += 1

        return CollectivePlan(
            kind=kind,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=transfers,
            barriers=barriers,
            predicted_cycles=pred_cycles,
            peak_l1_staging_bytes=row_bytes,
            topo_rank_edges=edges,
        )

    if kind == CollectiveKind.COL_RING_ALLGATHER.value:
        p_cols = min(max(1, src.effective_shard_1), active_tiles)
        p_rows = min(max(1, src.effective_shard_0), max(1, (active_tiles + p_cols - 1) // p_cols))
        col_bytes = (
            _align_up(max(l1_align, nbytes), l1_align)
            if src.kind == LayoutKind.REPLICATED_ROW.value
            else _align_up(max(l1_align, math.ceil(nbytes / max(1, p_cols))), l1_align)
        )
        half_chunk = _align_up(max(l1_align, math.ceil(col_bytes / max(2, 2 * p_rows))), l1_align)
        rounds = max(1, p_rows // 2)

        for c in range(p_cols):
            col_tiles = [r * p_cols + c for r in range(p_rows) if r * p_cols + c < active_tiles]
            if len(col_tiles) < 2:
                continue
            # Dual-NoC bidirectional column ring: NoC 0 pull READ + NoC 1 push WRITE.
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_col{c}_ring_noc0_rd",
                    step_idx=step_idx,
                    direction="READ",
                    noc_id=read_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr,
                    size_bytes=half_chunk,
                    guard_kind="GLOBAL_LANDED",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_col{c}_ring_noc1_wr",
                    step_idx=step_idx,
                    direction="WRITE",
                    noc_id=write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr + half_chunk,
                    size_bytes=half_chunk,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            n_col = len(col_tiles)
            for h in range(rounds):
                for idx, t in enumerate(col_tiles):
                    t_cw = col_tiles[(idx + 1) % n_col]
                    t_ccw = col_tiles[(idx - 1) % n_col]
                    edges.append((h * stride + t, (h + 1) * stride + t_cw, CHAN_NOC0))
                    edges.append((h * stride + t, (h + 1) * stride + t_ccw, CHAN_NOC1))

            barriers.append(
                SyncBarrier(
                    barrier_id=f"barrier_s{step_idx}_col{c}_ring",
                    step_idx=step_idx,
                    seq_id=seq,
                    participating_tiles=list(col_tiles),
                    depends_on_barriers=[],
                    bounded_wait=True,
                    tile_mask=list(col_tiles),
                )
            )
            seq += 1

        return CollectivePlan(
            kind=kind,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=transfers,
            barriers=barriers,
            predicted_cycles=pred_cycles,
            peak_l1_staging_bytes=col_bytes,
            topo_rank_edges=edges,
        )

    if kind == CollectiveKind.RING_ALLGATHER_DUAL_NOC.value:
        ring_tiles = list(range(active_tiles))
        half_bytes = _align_up(max(l1_align, math.ceil(nbytes / 2)), l1_align)
        # Dual-NoC bidirectional ring: clockwise pull via NoC 0 READ, counter-clockwise push via NoC 1 WRITE.
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_ring_cw_noc0_rd",
                step_idx=step_idx,
                direction="READ",
                noc_id=read_noc,
                src_space="L1",
                dst_space="L1",
                addr=base_addr,
                size_bytes=half_bytes,
                guard_kind="GLOBAL_LANDED",
                bounded_wait=True,
                used_after=True,
            )
        )
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_ring_ccw_noc1_wr",
                step_idx=step_idx,
                direction="WRITE",
                noc_id=write_noc,
                src_space="L1",
                dst_space="L1",
                addr=base_addr + half_bytes,
                size_bytes=half_bytes,
                guard_kind="WR_ACK",
                bounded_wait=True,
                used_after=True,
            )
        )
        rounds = max(1, active_tiles // 2)
        for h in range(rounds):
            for idx, t in enumerate(ring_tiles):
                t_cw = ring_tiles[(idx + 1) % active_tiles]
                t_ccw = ring_tiles[(idx - 1) % active_tiles]
                edges.append((h * stride + t, (h + 1) * stride + t_cw, CHAN_NOC0))
                edges.append((h * stride + t, (h + 1) * stride + t_ccw, CHAN_NOC1))

        barriers.append(
            SyncBarrier(
                barrier_id=f"barrier_s{step_idx}_ring_allgather",
                step_idx=step_idx,
                seq_id=seq,
                participating_tiles=list(ring_tiles),
                depends_on_barriers=[],
                bounded_wait=True,
                tile_mask=list(ring_tiles),
            )
        )
        return CollectivePlan(
            kind=kind,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=transfers,
            barriers=barriers,
            predicted_cycles=pred_cycles,
            peak_l1_staging_bytes=_align_up(max(l1_align, nbytes), l1_align),
            topo_rank_edges=edges,
        )

    if kind == CollectiveKind.REDUCE_SCATTER_DUAL_NOC.value:
        reduce_rows = dst.kind == LayoutKind.SHARD_W.value
        p_cols = min(max(1, src.effective_shard_1), active_tiles)
        p_rows = min(max(1, src.effective_shard_0), max(1, (active_tiles + p_cols - 1) // p_cols))
        p_par = p_cols if reduce_rows else p_rows
        p_red = p_rows if reduce_rows else p_cols
        grp_bytes = _align_up(max(l1_align, math.ceil(nbytes / max(1, p_par))), l1_align)
        half_chunk = _align_up(max(l1_align, math.ceil(grp_bytes / max(2, 2 * p_red))), l1_align)
        rounds = max(1, p_red // 2)

        for g in range(p_par):
            if reduce_rows:
                grp_tiles = [r * p_cols + g for r in range(p_rows) if r * p_cols + g < active_tiles]
            else:
                grp_tiles = [g * p_cols + c for c in range(p_cols) if g * p_cols + c < active_tiles]
            if len(grp_tiles) < 2:
                continue
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_rs_g{g}_noc0_rd",
                    step_idx=step_idx,
                    direction="READ",
                    noc_id=read_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr,
                    size_bytes=half_chunk,
                    guard_kind="GLOBAL_LANDED",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_rs_g{g}_noc1_wr",
                    step_idx=step_idx,
                    direction="WRITE",
                    noc_id=write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr + half_chunk,
                    size_bytes=half_chunk,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            ng = len(grp_tiles)
            for h in range(rounds):
                for idx, t in enumerate(grp_tiles):
                    edges.append((h * stride + t, (h + 1) * stride + grp_tiles[(idx + 1) % ng], CHAN_NOC0))
                    edges.append((h * stride + t, (h + 1) * stride + grp_tiles[(idx - 1) % ng], CHAN_NOC1))
            barriers.append(
                SyncBarrier(
                    barrier_id=f"barrier_s{step_idx}_rs_g{g}",
                    step_idx=step_idx,
                    seq_id=seq,
                    participating_tiles=list(grp_tiles),
                    depends_on_barriers=[],
                    bounded_wait=True,
                    tile_mask=list(grp_tiles),
                )
            )
            seq += 1

        return CollectivePlan(
            kind=kind,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=transfers,
            barriers=barriers,
            predicted_cycles=pred_cycles,
            peak_l1_staging_bytes=2 * grp_bytes,
            topo_rank_edges=edges,
        )

    if kind == CollectiveKind.HALO_EXCHANGE_1HOP.value:
        p_rows = min(max(1, dst.effective_shard_0), active_tiles)
        delta_top = max(0, dst.halo_top - src.halo_top)
        delta_bot = max(0, dst.halo_bottom - src.halo_bottom)
        row_est = max(l1_align, math.ceil(nbytes / max(1, p_rows * 64)))
        top_bytes = _align_up(max(l1_align, row_est * max(1, delta_top)), l1_align) if delta_top > 0 else 0
        bot_bytes = _align_up(max(l1_align, row_est * max(1, delta_bot)), l1_align) if delta_bot > 0 else 0

        # Zero global barriers: point-to-point 1-hop Dual-NoC neighbor exchange.
        if top_bytes > 0 and p_rows > 1:
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_halo_top_noc0_rd",
                    step_idx=step_idx,
                    direction="READ",
                    noc_id=read_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr,
                    size_bytes=top_bytes,
                    guard_kind="GLOBAL_LANDED",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            for r in range(1, p_rows):
                edges.append((0 * stride + (r - 1), 1 * stride + r, CHAN_NOC0))

        if bot_bytes > 0 and p_rows > 1:
            transfers.append(
                NoCTransfer(
                    transfer_id=f"s{step_idx}_halo_bot_noc1_wr",
                    step_idx=step_idx,
                    direction="WRITE",
                    noc_id=write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=base_addr + top_bytes,
                    size_bytes=bot_bytes,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            for r in range(0, p_rows - 1):
                edges.append((0 * stride + (r + 1), 1 * stride + r, CHAN_NOC1))

        return CollectivePlan(
            kind=kind,
            src_layout=src,
            dst_layout=dst,
            noc_transfers=transfers,
            barriers=[],
            predicted_cycles=pred_cycles,
            peak_l1_staging_bytes=top_bytes + bot_bytes,
            topo_rank_edges=edges,
        )

    # Fallback: SUBGRID_SYNC or DRAM-backed TILE0_GATHER_MCAST.
    all_tiles = list(range(active_tiles))
    is_dram_src = src.kind == LayoutKind.DRAM_TILED.value
    is_dram_dst = dst.kind == LayoutKind.DRAM_TILED.value
    xfer_size = _align_up(max(l1_align, nbytes), l1_align)
    if is_dram_src or is_dram_dst:
        xfer_size = _align_up(max(spec.memory.dram_min_req_bytes, xfer_size), spec.memory.dram_align_bytes)

    if is_dram_src:
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_dram_stage_rd",
                step_idx=step_idx,
                direction="READ",
                noc_id=read_noc,
                src_space="DRAM",
                dst_space="L1",
                addr=base_addr,
                size_bytes=xfer_size,
                guard_kind="GLOBAL_LANDED",
                bounded_wait=True,
                used_after=True,
            )
        )
    elif is_dram_dst:
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_dram_spill_wr",
                step_idx=step_idx,
                direction="WRITE",
                noc_id=write_noc,
                src_space="L1",
                dst_space="DRAM",
                addr=base_addr,
                size_bytes=xfer_size,
                guard_kind="WR_ACK",
                bounded_wait=True,
                used_after=True,
            )
        )

    if kind == CollectiveKind.TILE0_GATHER_MCAST.value:
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_t0_gather_wr",
                step_idx=step_idx,
                direction="WRITE",
                noc_id=write_noc,
                src_space="L1",
                dst_space="L1",
                addr=base_addr,
                size_bytes=xfer_size,
                guard_kind="WR_ACK",
                bounded_wait=True,
                used_after=True,
            )
        )
        b_g = f"barrier_s{step_idx}_t0_gather"
        barriers.append(
            SyncBarrier(
                barrier_id=b_g,
                step_idx=step_idx,
                seq_id=seq,
                participating_tiles=list(all_tiles),
                depends_on_barriers=[],
                bounded_wait=True,
                tile_mask=list(all_tiles),
            )
        )
        seq += 1
        transfers.append(
            NoCTransfer(
                transfer_id=f"s{step_idx}_t0_bcast_mcast",
                step_idx=step_idx,
                direction="MCAST",
                noc_id=write_noc,
                src_space="L1",
                dst_space="L1",
                addr=base_addr,
                size_bytes=xfer_size,
                guard_kind="WR_ACK",
                linked_mcast=False,
                acked_mcast=True,
                bounded_wait=True,
                used_after=True,
            )
        )
        barriers.append(
            SyncBarrier(
                barrier_id=f"barrier_s{step_idx}_t0_bcast",
                step_idx=step_idx,
                seq_id=seq,
                participating_tiles=list(all_tiles),
                depends_on_barriers=[b_g],
                bounded_wait=True,
                tile_mask=list(all_tiles),
            )
        )
        for t in range(1, active_tiles):
            edges.append((0 * stride + t, 1 * stride + 0, CHAN_NOC1))
            edges.append((1 * stride + 0, 2 * stride + t, CHAN_NOC1))
    else:
        barriers.append(
            SyncBarrier(
                barrier_id=f"barrier_s{step_idx}_subgrid_sync",
                step_idx=step_idx,
                seq_id=seq,
                participating_tiles=list(all_tiles),
                depends_on_barriers=[],
                bounded_wait=True,
                tile_mask=list(all_tiles),
            )
        )
        for t in range(1, active_tiles):
            edges.append((0 * stride + t, 1 * stride + 0, CHAN_BARRIER))

    return CollectivePlan(
        kind=kind,
        src_layout=src,
        dst_layout=dst,
        noc_transfers=transfers,
        barriers=barriers,
        predicted_cycles=pred_cycles,
        peak_l1_staging_bytes=xfer_size,
        topo_rank_edges=edges,
    )


@dataclass(frozen=True)
class Summa2DPlan:
    """Optimal 2D-SUMMA GEMM mesh factorization and Dual-NoC pipeline schedule."""

    p_rows: int
    p_cols: int
    transposed: bool
    m_blocks: int
    n_blocks: int
    k_blocks: int
    a_mcast_noc: int
    w_mcast_noc: int
    l1_double_buf_bytes: int
    predicted_cycles: float
    dram_bytes_total: int


def plan_summa_2d(
    m: int,
    k: int,
    n: int,
    weight_fmt: str,
    fidelity: int,
    spec: TargetSpec,
    active_tiles: int = 120,
) -> Summa2DPlan:
    """Choose the minimum-cycle 2D-SUMMA ``(p_rows, p_cols)`` factorization on the Tensix mesh.

    Evaluates normal ``10x12``, transposed ``12x10`` (eliminating M-wave tail latency
    for ``mb in {11, 12}`` up to 2x faster), and active subgrids when ``active_tiles < 120``.
    Enforces strict NoC 0 (A-mcast) / NoC 1 (W-mcast) separation and checks L1 double-buffer
    feasibility against ``scratch_bytes + handoff_bytes``.
    """
    if m < 1 or k < 1 or n < 1:
        raise ValueError(f"GEMM dimensions must be >= 1, got ({m}, {k}, {n})")
    fmt_key = weight_fmt.upper()
    if fmt_key not in _WEIGHT_TILE_BYTES_32X32:
        raise ValueError(
            f"Unsupported weight_fmt {weight_fmt!r}; expected one of {sorted(_WEIGHT_TILE_BYTES_32X32)}"
        )
    if fidelity not in spec.compute.supported_fidelities:
        raise ValueError(f"Unsupported fidelity {fidelity}; supported {spec.compute.supported_fidelities}")

    max_tiles = max(1, min(active_tiles, spec.grid.usable_tiles))
    r_max = spec.grid.usable_rows
    c_max = spec.grid.usable_cols

    m_tiles = max(1, math.ceil(m / _SUMMA_TILE_DIM))
    k_tiles = max(1, math.ceil(k / _SUMMA_TILE_DIM))
    n_tiles = max(1, math.ceil(n / _SUMMA_TILE_DIM))

    a_tile_bytes = _SUMMA_TILE_DIM * _SUMMA_TILE_DIM * 2  # BF16 activations
    w_tile_bytes = _WEIGHT_TILE_BYTES_32X32[fmt_key]
    dram_bytes_total = n_tiles * k_tiles * w_tile_bytes

    l1_budget = int(spec.l1_layout_defaults["scratch_bytes"]) + int(spec.l1_layout_defaults["handoff_bytes"])
    bw_1noc = max(1.0, float(spec.noc.bandwidth_bytes_per_cycle))
    dram_bw_bpc = (spec.memory.dram_sustained_gbps * 1e9) / (spec.clock_ghz * 1e9)
    macs_per_cycle = float(spec.compute.fpu_macs_per_cycle_lofi) / float(fidelity)
    cycles_per_32x32_tile = float(_SUMMA_TILE_DIM ** 3) / macs_per_cycle

    # Evaluate full normal (10x12) and transposed (12x10) meshes when active_tiles >= usable_tiles,
    # plus active subgrids when active_tiles < usable_tiles (or as L1-feasibility fallback).
    full_cands: List[Tuple[int, int, bool]] = []
    sub_cands: List[Tuple[int, int, bool]] = []
    seen_rc: Set[Tuple[int, int]] = set()
    if r_max * c_max <= max_tiles:
        full_cands.append((r_max, c_max, False))
        seen_rc.add((r_max, c_max))
        if r_max != c_max:
            full_cands.append((c_max, r_max, True))
            seen_rc.add((c_max, r_max))

    for pr in range(1, max(r_max, c_max) + 1):
        pc_cap = min(max_tiles // pr, c_max if pr <= r_max else r_max)
        if pc_cap < 1:
            continue
        for pc in (pc_cap, min(pc_cap, n_tiles)):
            if pc < 1 or (pr, pc) in seen_rc:
                continue
            fits_normal = pr <= r_max and pc <= c_max
            fits_transposed = pr <= c_max and pc <= r_max
            if not (fits_normal or fits_transposed):
                continue
            transposed = not fits_normal
            seen_rc.add((pr, pc))
            sub_cands.append((pr, pc, transposed))

    def _eval_candidates(cands: Sequence[Tuple[int, int, bool]]) -> Tuple[List[Summa2DPlan], List[Summa2DPlan]]:
        feas: List[Summa2DPlan] = []
        fall: List[Summa2DPlan] = []
        for p_rows, p_cols, transposed in cands:
            m_blocks = max(1, math.ceil(m_tiles / p_rows))
            n_blocks = max(1, math.ceil(n_tiles / p_cols))

            # Select the largest K-panel chunk whose A+W double buffers fit in L1 budget.
            chosen_k_chunk = 1
            chosen_db_bytes = 0
            fits = False
            for kc in (8, 4, 2, 1):
                eff_kc = min(kc, k_tiles)
                db_bytes = 2 * eff_kc * (m_blocks * a_tile_bytes + n_blocks * w_tile_bytes)
                if db_bytes <= l1_budget:
                    chosen_k_chunk = eff_kc
                    chosen_db_bytes = db_bytes
                    fits = True
                    break
            if not fits:
                chosen_k_chunk = 1
                chosen_db_bytes = 2 * (m_blocks * a_tile_bytes + n_blocks * w_tile_bytes)

            k_blocks = max(1, math.ceil(k_tiles / chosen_k_chunk))

            # 1. Tensix FPU compute cycles on critical tile.
            compute_cycles = m_blocks * n_blocks * k_tiles * cycles_per_32x32_tile + k_blocks * 64.0 + 1800.0
            # 2. Separate NoC 0 (A-mcast across p_cols) and NoC 1 (W-mcast across p_rows) run concurrently.
            a_panel_bytes = m_blocks * chosen_k_chunk * a_tile_bytes
            w_panel_bytes = n_blocks * chosen_k_chunk * w_tile_bytes
            a_noc0_cycles = k_blocks * (a_panel_bytes / bw_1noc + p_cols * 10.0)
            w_noc1_cycles = k_blocks * (w_panel_bytes / bw_1noc + p_rows * 10.0)
            noc_cycles = max(a_noc0_cycles, w_noc1_cycles)
            # 3. Single-read GDDR6 weight streaming (each W tile read once and mcast across p_rows).
            dram_cycles = dram_bytes_total / max(1.0, dram_bw_bpc) + 300.0
            # 4. Double-buffered pipeline critical path + startup/drain + subgrid sync.
            pred_cycles = (
                max(compute_cycles, dram_cycles, noc_cycles)
                + 0.12 * min(compute_cycles, noc_cycles)
                + SUBGRID_ROW_SYNC_CYCLES
            )

            plan = Summa2DPlan(
                p_rows=p_rows,
                p_cols=p_cols,
                transposed=transposed,
                m_blocks=m_blocks,
                n_blocks=n_blocks,
                k_blocks=k_blocks,
                a_mcast_noc=spec.noc.read_noc,
                w_mcast_noc=spec.noc.write_noc,
                l1_double_buf_bytes=chosen_db_bytes,
                predicted_cycles=round(pred_cycles, 2),
                dram_bytes_total=dram_bytes_total,
            )
            if fits:
                feas.append(plan)
            else:
                fall.append(plan)
        return feas, fall

    if full_cands:
        feasible_plans, fallback_plans = _eval_candidates(full_cands)
        if not feasible_plans:
            sub_feas, sub_fall = _eval_candidates(sub_cands)
            feasible_plans.extend(sub_feas)
            fallback_plans.extend(sub_fall)
    else:
        feasible_plans, fallback_plans = _eval_candidates(sub_cands)

    pool = feasible_plans if feasible_plans else fallback_plans
    pool.sort(key=lambda p: (p.predicted_cycles, p.l1_double_buf_bytes, 1 if p.transposed else 0))
    return pool[0]
