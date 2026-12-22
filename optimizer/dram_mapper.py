# SPDX-License-Identifier: Apache-2.0
"""Topology-Preserving Hungarian (Kuhn-Munkres) Tile-to-DRAM Channel Mapper.

Computes a globally optimal balanced assignment of active Tensix tiles to
Blackhole GDDR6 DRAM channels on the silicon-verified 17x12 physical torus
without permuting logical row-major tile indices (preserving multicast
rectangles and 2D collective topology).

Blackhole p150b Physical 17x12 Torus Geometry:
  - Torus dimensions: TORUS_X = 17, TORUS_Y = 12.
  - Usable 10x12 Tensix grid (row-major tile_idx = r * grid_cols + c):
      * phys_y = r + 2  (rows 2..11)
      * phys_x in default unharvested-representative 12 cols
        [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15] (or caller-supplied coords).
  - DRAM columns: ch 0..3 at phys_x = 0; ch 4..7 at phys_x = 9.
  - Each DRAM channel has 3 translated endpoints ep in {0, 1, 2}. For Dual-NoC
    endpoint isolation (matching auturbo_device.cpp), NoC 0 DRAM READ uses the
    nearest endpoint ep0 in {1, cmfw(ch)}, keeping ep1 = 2 - cmfw(ch) strictly
    disjoint for NoC 1 DRAM WRITE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

TORUS_X = 17
TORUS_Y = 12

# Canonical 12-column physical X coordinates for Blackhole p150b (2 harvested cols removed
# from the 14 physical Tensix columns {1..7, 10..16}).
DEFAULT_TENSIX_PHYS_COLS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15)
ALL_TENSIX_PHYS_COLS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16)

# Physical Y coordinates for each DRAM channel group (ch % 4) and endpoint ep in {0, 1, 2},
# corresponding to translated Y = 12 + 3 * (ch % 4) + ep.
DRAM_EP_PHYS_Y: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 11),  # ch % 4 == 0
    (2, 10, 3),  # ch % 4 == 1
    (9, 4, 8),   # ch % 4 == 2
    (5, 7, 6),   # ch % 4 == 3
)


@dataclass
class DramMappingResult:
    """Globally optimal balanced tile-to-DRAM-channel assignment and hop statistics."""

    tile_channels: List[int]
    tile_slots: List[int]
    channel_counts: List[int]
    avg_resp_hops: float
    max_resp_hops: int
    baseline_avg_resp_hops: float
    hop_reduction_pct: float


def dram_x(ch: int) -> int:
    """Return physical X column of Blackhole DRAM channel ``ch`` (0 for ch 0..3, 9 for ch 4..7)."""
    return 0 if (ch % 8) < 4 else 9


def cmfw_endpoint(ch: int) -> int:
    """Return Blackhole CMFW DRAM endpoint index (0 for ch 1..3, else 2)."""
    c = ch % 8
    return 0 if 1 <= c <= 3 else 2


def dram_ep_phys_y(ch: int, ep: int) -> int:
    """Return physical Y coordinate of DRAM channel ``ch`` endpoint ``ep in {0, 1, 2}``."""
    return DRAM_EP_PHYS_Y[ch % 4][ep]


def noc0_ep_ys(ch: int) -> Tuple[int, int]:
    """Return the two physical Y coordinates eligible for NoC 0 DRAM READ on channel ``ch``."""
    cmfw = cmfw_endpoint(ch)
    return (dram_ep_phys_y(ch, 1), dram_ep_phys_y(ch, cmfw))


def nearest_noc0_endpoint(ch: int, tile_phys_y: int) -> int:
    """Return ``ep0 in {1, cmfw(ch)}`` minimizing NoC 0 DRAM->tile response Y-hops."""
    cmfw = cmfw_endpoint(ch)
    dy_ep1 = (tile_phys_y - dram_ep_phys_y(ch, 1)) % TORUS_Y
    dy_cmfw = (tile_phys_y - dram_ep_phys_y(ch, cmfw)) % TORUS_Y
    return 1 if dy_ep1 <= dy_cmfw else cmfw


def resp_hops(ch: int, tile_x: int, tile_y: int) -> int:
    """Directional NoC 0 (+X, +Y) data-response hops from DRAM ``ch`` to ``(tile_x, tile_y)``."""
    dx = (tile_x - dram_x(ch)) % TORUS_X
    dy = min((tile_y - ep_y) % TORUS_Y for ep_y in noc0_ep_ys(ch))
    return dx + dy


def req_hops(ch: int, tile_x: int, tile_y: int) -> int:
    """Directional NoC 0 (+X, +Y) read-request hops from ``(tile_x, tile_y)`` to DRAM ``ch``."""
    dx = (dram_x(ch) - tile_x) % TORUS_X
    dy = min((ep_y - tile_y) % TORUS_Y for ep_y in noc0_ep_ys(ch))
    return dx + dy


def default_tile_phys_coords(
    active_tiles: int,
    grid_rows: int = 10,
    grid_cols: int = 12,
) -> List[Tuple[int, int]]:
    """Return default row-major physical ``(x, y)`` coordinates for ``active_tiles`` Tensix tiles."""
    if active_tiles < 1:
        raise ValueError(f"active_tiles must be >= 1, got {active_tiles}")
    if grid_rows < 1 or grid_cols < 1:
        raise ValueError(f"grid_rows and grid_cols must be >= 1, got ({grid_rows}, {grid_cols})")
    if grid_cols <= len(DEFAULT_TENSIX_PHYS_COLS):
        phys_cols = DEFAULT_TENSIX_PHYS_COLS[:grid_cols]
    elif grid_cols <= len(ALL_TENSIX_PHYS_COLS):
        phys_cols = ALL_TENSIX_PHYS_COLS[:grid_cols]
    else:
        phys_cols = tuple(c % TORUS_X for c in range(grid_cols))

    coords: List[Tuple[int, int]] = []
    for t in range(active_tiles):
        r = t // grid_cols
        c = t % grid_cols
        coords.append((phys_cols[c], (r + 2) % TORUS_Y))
    return coords


def solve_hungarian(cost_matrix: Sequence[Sequence[int]]) -> Tuple[List[int], int]:
    """Exact O(N^3) Kuhn-Munkres (Hungarian) minimum-cost linear assignment solver.

    Uses the 1-indexed shortest-augmenting-path potential formulation in pure Python
    with zero external solver dependencies.

    Returns ``(row_to_col, total_cost)`` where ``row_to_col[i]`` is the unique column
    assigned to row ``i`` and ``total_cost == sum(cost_matrix[i][row_to_col[i]])``.
    """
    n = len(cost_matrix)
    if n == 0:
        return [], 0
    for row in cost_matrix:
        if len(row) != n:
            raise ValueError(f"cost_matrix must be square ({n}x{n}), got row length {len(row)}")

    inf = 10**18
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    # Dual-feasible row reduction and greedy initial matching (u[i] + v[j] <= cost[i-1][j-1]).
    unmatched: List[int] = []
    for i in range(1, n + 1):
        row = cost_matrix[i - 1]
        rmin = min(row)
        u[i] = rmin
        matched = False
        for j in range(1, n + 1):
            if p[j] == 0 and row[j - 1] == rmin:
                p[j] = i
                matched = True
                break
        if not matched:
            unmatched.append(i)

    for i in unmatched:
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = cost_matrix[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
                        if delta == 0 and p[j1] == 0:
                            break
            if delta:
                for j in range(0, n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [0] * n
    for j in range(1, n + 1):
        row_to_col[p[j] - 1] = j - 1
    total_cost = sum(int(cost_matrix[i][row_to_col[i]]) for i in range(n))
    return row_to_col, total_cost


def compute_tile_dram_assignment(
    active_tiles: int,
    grid_rows: int = 10,
    grid_cols: int = 12,
    dram_channels: int = 8,
    tile_phys_coords: Optional[Sequence[Tuple[int, int]]] = None,
) -> DramMappingResult:
    """Assign each active tile ``t`` to a balanced ``(dram_channel, slot_idx_in_ch)``.

    Globally minimizes total directional NoC 0 response hops across all balanced
    tile-to-channel assignments (with request hops as exact lexicographic tie-break).
    Slot indices within each channel are assigned in ascending ``tile_idx`` order so
    tile 0 always receives slot 0 on its channel and every ``(ch, slot)`` pair is unique.
    """
    if active_tiles < 1:
        raise ValueError(f"active_tiles must be >= 1, got {active_tiles}")
    if dram_channels < 1:
        raise ValueError(f"dram_channels must be >= 1, got {dram_channels}")

    if tile_phys_coords is not None:
        if len(tile_phys_coords) < active_tiles:
            raise ValueError(
                f"tile_phys_coords has {len(tile_phys_coords)} entries, need at least {active_tiles}"
            )
        coords: List[Tuple[int, int]] = []
        for x, y in tile_phys_coords[:active_tiles]:
            ix, iy = int(x), int(y)
            if not (0 <= ix < TORUS_X and 0 <= iy < TORUS_Y):
                raise ValueError(
                    f"physical coordinate ({ix}, {iy}) outside {TORUS_X}x{TORUS_Y} torus"
                )
            coords.append((ix, iy))
    else:
        coords = default_tile_phys_coords(active_tiles, grid_rows=grid_rows, grid_cols=grid_cols)

    # Balanced channel capacities: floor/ceil split summing to active_tiles.
    base_cap, rem_cap = divmod(active_tiles, dram_channels)
    cap = [base_cap + (1 if ch < rem_cap else 0) for ch in range(dram_channels)]

    slot_to_channel: List[int] = []
    for ch, count in enumerate(cap):
        slot_to_channel.extend([ch] * count)

    # Choose response-hop weight strictly larger than maximum possible sum of request hops
    # across all active tiles so sum(resp_hops) is strictly globally minimized first.
    resp_weight = max(100, active_tiles * (TORUS_X + TORUS_Y) + 1)

    cost_matrix: List[List[int]] = []
    for tx, ty in coords:
        ch_costs = [
            resp_hops(ch, tx, ty) * resp_weight + req_hops(ch, tx, ty)
            for ch in range(dram_channels)
        ]
        cost_matrix.append([ch_costs[ch] for ch in slot_to_channel])

    row_to_col, _ = solve_hungarian(cost_matrix)
    tile_channels = [slot_to_channel[row_to_col[t]] for t in range(active_tiles)]

    # Assign unique per-channel slots in ascending tile_idx order (tile 0 always gets slot 0).
    slot_counters = [0] * dram_channels
    tile_slots = [0] * active_tiles
    for t, ch in enumerate(tile_channels):
        tile_slots[t] = slot_counters[ch]
        slot_counters[ch] += 1

    opt_hops = [resp_hops(tile_channels[t], coords[t][0], coords[t][1]) for t in range(active_tiles)]
    base_hops = [resp_hops(t % dram_channels, coords[t][0], coords[t][1]) for t in range(active_tiles)]

    avg_resp = sum(opt_hops) / active_tiles
    max_resp = max(opt_hops)
    baseline_avg_resp = sum(base_hops) / active_tiles
    hop_reduction_pct = (
        100.0 * (baseline_avg_resp - avg_resp) / baseline_avg_resp
        if baseline_avg_resp > 0.0
        else 0.0
    )

    return DramMappingResult(
        tile_channels=tile_channels,
        tile_slots=tile_slots,
        channel_counts=slot_counters,
        avg_resp_hops=avg_resp,
        max_resp_hops=max_resp,
        baseline_avg_resp_hops=baseline_avg_resp,
        hop_reduction_pct=hop_reduction_pct,
    )
