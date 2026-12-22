# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for Hungarian DRAM channel mapper and Dual-NoC scheduling."""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

from frontend.export_torch import export_pytorch_model
from ir.at_schedule import ATSchedule
from optimizer.dram_mapper import (
    TORUS_X,
    TORUS_Y,
    cmfw_endpoint,
    compute_tile_dram_assignment,
    default_tile_phys_coords,
    dram_ep_phys_y,
    nearest_noc0_endpoint,
    req_hops,
    resp_hops,
    solve_hungarian,
)
from optimizer.l1_planner import plan_weights_and_handoff
from optimizer.scheduler import schedule_graph
from targets.target_spec import get_target
from verifier.at_verify import verify_schedule, verify_schedule_python


def _min_cost_balanced_flow(
    coords: List[Tuple[int, int]],
    dram_channels: int,
) -> Tuple[int, int]:
    """Independent Bellman-Ford min-cost max-flow verifier for exact LP global optimality.

    Returns ``(min_total_resp_hops, min_lex_cost)`` over all balanced assignments.
    """
    n = len(coords)
    base_cap, rem_cap = divmod(n, dram_channels)
    caps = [base_cap + (1 if ch < rem_cap else 0) for ch in range(dram_channels)]
    resp_weight = max(100, n * (TORUS_X + TORUS_Y) + 1)

    # Nodes: 0 = src, 1..n = tiles, n+1..n+C = channels, n+C+1 = sink
    src = 0
    sink = n + dram_channels + 1
    num_nodes = sink + 1
    adj: List[List[List[int]]] = [[] for _ in range(num_nodes)]

    def add_edge(u: int, v: int, cap: int, cost: int) -> None:
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])

    for t in range(n):
        add_edge(src, 1 + t, 1, 0)
        tx, ty = coords[t]
        for ch in range(dram_channels):
            c = resp_hops(ch, tx, ty) * resp_weight + req_hops(ch, tx, ty)
            add_edge(1 + t, 1 + n + ch, 1, c)
    for ch in range(dram_channels):
        if caps[ch] > 0:
            add_edge(1 + n + ch, sink, caps[ch], 0)

    inf = 10**18
    total_cost = 0
    pushed = 0
    while pushed < n:
        dist = [inf] * num_nodes
        parent_node = [-1] * num_nodes
        parent_edge = [-1] * num_nodes
        in_q = [False] * num_nodes
        dist[src] = 0
        q = [src]
        in_q[src] = True
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            in_q[u] = False
            du = dist[u]
            for ei, (v, cap, cost, _rev) in enumerate(adj[u]):
                if cap > 0 and du + cost < dist[v]:
                    dist[v] = du + cost
                    parent_node[v] = u
                    parent_edge[v] = ei
                    if not in_q[v]:
                        q.append(v)
                        in_q[v] = True
        assert dist[sink] < inf
        total_cost += dist[sink]
        v = sink
        while v != src:
            u = parent_node[v]
            ei = parent_edge[v]
            edge = adj[u][ei]
            rev_idx = edge[3]
            edge[1] -= 1
            adj[v][rev_idx][1] += 1
            v = u
        pushed += 1

    min_total_resp = total_cost // resp_weight
    return min_total_resp, total_cost


def test_hungarian_exact_global_minimum_bruteforce_8_tiles() -> None:
    """Exhaustive 8! = 40,320 permutation check proves exact global optimality."""
    n = 8
    coords = default_tile_phys_coords(n, grid_rows=2, grid_cols=4)
    res = compute_tile_dram_assignment(n, grid_rows=2, grid_cols=4, dram_channels=8)

    resp_weight = max(100, n * (TORUS_X + TORUS_Y) + 1)
    hungarian_resp = sum(resp_hops(res.tile_channels[t], coords[t][0], coords[t][1]) for t in range(n))
    hungarian_lex = sum(
        resp_hops(res.tile_channels[t], coords[t][0], coords[t][1]) * resp_weight
        + req_hops(res.tile_channels[t], coords[t][0], coords[t][1])
        for t in range(n)
    )

    best_resp = 10**18
    best_lex = 10**18
    for perm in itertools.permutations(range(8)):
        r_sum = sum(resp_hops(perm[t], coords[t][0], coords[t][1]) for t in range(n))
        l_sum = sum(
            resp_hops(perm[t], coords[t][0], coords[t][1]) * resp_weight
            + req_hops(perm[t], coords[t][0], coords[t][1])
            for t in range(n)
        )
        if r_sum < best_resp:
            best_resp = r_sum
        if l_sum < best_lex:
            best_lex = l_sum

    assert hungarian_resp == best_resp
    assert hungarian_lex == best_lex
    assert res.channel_counts == [1] * 8
    assert res.tile_slots == [0] * 8


def test_hungarian_exact_global_minimum_flow_16_and_120_tiles() -> None:
    """Independent Bellman-Ford min-cost max-flow confirms global optimality on 16 and 120 tiles."""
    for active_tiles, rows, cols in [(16, 4, 4), (120, 10, 12)]:
        coords = default_tile_phys_coords(active_tiles, grid_rows=rows, grid_cols=cols)
        res = compute_tile_dram_assignment(active_tiles, grid_rows=rows, grid_cols=cols, dram_channels=8)

        resp_weight = max(100, active_tiles * (TORUS_X + TORUS_Y) + 1)
        hungarian_resp = sum(
            resp_hops(res.tile_channels[t], coords[t][0], coords[t][1]) for t in range(active_tiles)
        )
        hungarian_lex = sum(
            resp_hops(res.tile_channels[t], coords[t][0], coords[t][1]) * resp_weight
            + req_hops(res.tile_channels[t], coords[t][0], coords[t][1])
            for t in range(active_tiles)
        )

        flow_resp, flow_lex = _min_cost_balanced_flow(coords, dram_channels=8)
        assert hungarian_resp == flow_resp
        assert hungarian_lex == flow_lex


def test_hungarian_random_small_matrices_match_bruteforce() -> None:
    """Verify solve_hungarian directly on arbitrary non-symmetric and tie-heavy integer matrices."""
    rng = torch.Generator().manual_seed(42)
    for n in (1, 4, 6):
        for lo, hi in [(-20, 50), (0, 3), (-5, 5)]:
            mat = torch.randint(lo, hi, (n, n), generator=rng).tolist()
            assign, total = solve_hungarian(mat)
            assert sorted(assign) == list(range(n))
            assert total == sum(mat[i][assign[i]] for i in range(n))
            best = min(
                sum(mat[i][p[i]] for i in range(n))
                for p in itertools.permutations(range(n))
            )
            assert total == best


def test_blackhole_120_tiles_balance_hops_and_speed() -> None:
    """120-tile Blackhole 17x12 mapping achieves 15/ch balance, major hop reduction, and <50ms solve."""
    t0 = time.perf_counter()
    res = compute_tile_dram_assignment(active_tiles=120, grid_rows=10, grid_cols=12, dram_channels=8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(res.tile_channels) == 120
    assert len(res.tile_slots) == 120
    assert res.channel_counts == [15] * 8
    assert min(res.channel_counts) == max(res.channel_counts) == 15
    assert res.tile_slots[0] == 0

    pairs = list(zip(res.tile_channels, res.tile_slots))
    assert len(set(pairs)) == 120
    for ch in range(8):
        ch_slots = sorted(s for c, s in pairs if c == ch)
        assert ch_slots == list(range(15))

    assert res.avg_resp_hops < res.baseline_avg_resp_hops
    assert res.avg_resp_hops < 5.0
    assert res.hop_reduction_pct > 50.0
    assert elapsed_ms < 50.0, f"Hungarian solve took {elapsed_ms:.2f} ms (expected < 50 ms)"


def test_nearest_noc0_endpoint_isolation_and_consistency() -> None:
    """nearest_noc0_endpoint stays disjoint from NoC 1 ep1 and matches resp_hops minimizer."""
    for ch in range(8):
        cmfw = cmfw_endpoint(ch)
        ep1 = 2 - cmfw
        assert ep1 not in (1, cmfw)
        for phys_y in range(TORUS_Y):
            ep0 = nearest_noc0_endpoint(ch, phys_y)
            assert ep0 in (1, cmfw)
            assert ep0 != ep1
            chosen_dy = (phys_y - dram_ep_phys_y(ch, ep0)) % TORUS_Y
            other_ep = cmfw if ep0 == 1 else 1
            other_dy = (phys_y - dram_ep_phys_y(ch, other_ep)) % TORUS_Y
            assert chosen_dy < other_dy


def test_custom_tile_phys_coords_supported() -> None:
    """Explicit harvested physical coordinate layouts are honored directly."""
    custom_cols = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
    coords = [(custom_cols[t % 12], 2 + (t // 12)) for t in range(120)]
    res = compute_tile_dram_assignment(
        active_tiles=120,
        grid_rows=10,
        grid_cols=12,
        dram_channels=8,
        tile_phys_coords=coords,
    )
    assert res.channel_counts == [15] * 8
    assert res.avg_resp_hops < res.baseline_avg_resp_hops


@pytest.mark.parametrize("active_tiles", [1, 7, 16, 64, 96, 120])
def test_uneven_tile_counts_exact_floor_ceil_balance(active_tiles: int) -> None:
    """Every active_tiles count gets exact floor/ceil per-channel balance and unique (ch, slot)."""
    res = compute_tile_dram_assignment(active_tiles=active_tiles, grid_rows=10, grid_cols=12, dram_channels=8)
    expected_caps = [active_tiles // 8 + (1 if ch < active_tiles % 8 else 0) for ch in range(8)]
    assert res.channel_counts == expected_caps
    assert sum(res.channel_counts) == active_tiles
    assert max(res.channel_counts) - min(res.channel_counts) <= 1
    assert len(res.tile_channels) == active_tiles
    assert len(res.tile_slots) == active_tiles
    assert res.tile_slots[0] == 0

    pairs = list(zip(res.tile_channels, res.tile_slots))
    assert len(set(pairs)) == active_tiles
    for ch, cap in enumerate(expected_caps):
        ch_slots = sorted(s for c, s in pairs if c == ch)
        assert ch_slots == list(range(cap))
    assert res.avg_resp_hops <= res.baseline_avg_resp_hops + 1e-12


class _MultiLayerMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(128, 256, bias=False)
        self.fc2 = nn.Linear(256, 256, bias=False)
        self.fc3 = nn.Linear(256, 64, bias=False)  # 4 strips -> triggers strip_count == 0 on active_tiles > 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)


def test_scheduler_end_to_end_dram_mapping_dual_noc_and_disjoint_slices(tmp_path: Path) -> None:
    """End-to-end scheduler populates ATSchedule mapping, enforces Dual-NoC, and keeps DRAM slices disjoint."""
    torch.manual_seed(7)
    spec = get_target("blackhole_p150")
    model = _MultiLayerMlp().eval()
    x = torch.randn(1, 16, 128)
    graph, _ = export_pytorch_model(model, x, model_name="dram_dual_noc_mlp")

    sched = schedule_graph(
        graph,
        spec,
        weight_format="BFP8",
        fidelity=2,
        max_tiles=120,
        max_pin_bytes_per_tile=0,
    )

    # Formal verification must pass in BOTH Rust at-verify-rs and Python parity engines.
    v_rs = verify_schedule(sched, spec, graph, prefer_rust=True)
    v_py = verify_schedule_python(sched, spec, graph)
    assert v_rs.accepted, v_rs.summary()
    assert v_py.accepted, v_py.summary()

    # Schedule stores populated Hungarian mapping and hop metrics in summary.
    nt = sched.active_tiles
    assert nt == 120
    assert len(sched.dram_tile_channels) == nt
    assert len(sched.dram_tile_slots) == nt
    assert sched.dram_tile_slots[0] == 0
    assert len(set(zip(sched.dram_tile_channels, sched.dram_tile_slots))) == nt
    assert sched.summary["dram_avg_resp_hops"] < sched.summary["dram_baseline_avg_resp_hops"]
    assert sched.summary["dram_hop_reduction_pct"] > 50.0

    # Roundtrip through to_dict / from_dict and save / load (plus backward compat with missing fields).
    roundtrip = ATSchedule.from_dict(sched.to_dict())
    assert roundtrip.to_dict() == sched.to_dict()
    sched_path = tmp_path / "dram_dual_noc.atschedule.json"
    sched.save(sched_path)
    assert ATSchedule.load(sched_path).to_dict() == sched.to_dict()

    legacy_dict = sched.to_dict()
    legacy_dict.pop("dram_tile_channels")
    legacy_dict.pop("dram_tile_slots")
    legacy_sched = ATSchedule.from_dict(legacy_dict)
    assert legacy_sched.dram_tile_channels == []
    assert legacy_sched.dram_tile_slots == []

    # Strict Dual-NoC alignment: READ on NoC 0 (GLOBAL_LANDED), WRITE/MCAST on NoC 1.
    dram_reads = [tx for tx in sched.noc_transfers if tx.direction == "READ" and tx.src_space == "DRAM"]
    all_reads = [tx for tx in sched.noc_transfers if tx.direction == "READ"]
    writes_and_mcasts = [tx for tx in sched.noc_transfers if tx.direction in ("WRITE", "MCAST")]
    assert len(dram_reads) >= 3
    assert len(writes_and_mcasts) >= 2
    for tx in all_reads:
        assert tx.noc_id == spec.noc.read_noc == 0, f"READ {tx.transfer_id} used noc_id={tx.noc_id}"
        assert tx.guard_kind == "GLOBAL_LANDED"
    for tx in writes_and_mcasts:
        assert tx.noc_id == spec.noc.write_noc == 1, f"{tx.direction} {tx.transfer_id} used noc_id={tx.noc_id}"

    # Verify strictly disjoint DRAM slices per channel across ALL layers and ALL tiles,
    # O(1) layer_dram_base + tile_slot * d_sz contract, and clean strip_count == 0 handling.
    per_ch_intervals: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    dram_layers = [l for l in sched.layers if l.op_kind == "LINEAR_FUSED" and not l.l1_pinned]
    assert len(dram_layers) == 3

    saw_zero_strip_tile = False
    for lyr in dram_layers:
        non_empty = [s for s in lyr.shards if s.strip_count > 0]
        assert non_empty
        layer_base = min(s.dram_offset for s in non_empty)
        layer_d_sz = non_empty[0].dram_bytes
        assert layer_d_sz >= spec.memory.dram_min_req_bytes
        assert layer_d_sz % spec.memory.dram_align_bytes == 0

        for sh in lyr.shards:
            t = sh.tile_idx
            expected_ch = sched.dram_tile_channels[t]
            expected_slot = sched.dram_tile_slots[t]
            assert sh.dram_channel == expected_ch
            if sh.strip_count == 0:
                saw_zero_strip_tile = True
                assert sh.dram_bytes == 0
                assert sh.dram_offset == 0
            else:
                assert sh.dram_bytes == layer_d_sz
                assert sh.dram_offset == layer_base + expected_slot * layer_d_sz
                assert sh.dram_offset % spec.memory.dram_align_bytes == 0
                per_ch_intervals[sh.dram_channel].append(
                    (sh.dram_offset, sh.dram_offset + sh.dram_bytes, f"{lyr.name}:t{t}")
                )

    assert saw_zero_strip_tile, "Expected final 64-col layer to exercise strip_count == 0 tiles"

    for ch, ivs in per_ch_intervals.items():
        ivs.sort()
        for (lo0, hi0, tag0), (lo1, hi1, tag1) in zip(ivs, ivs[1:]):
            assert hi0 <= lo1, f"DRAM overlap on ch {ch}: {tag0} [{lo0},{hi0}) vs {tag1} [{lo1},{hi1})"


def test_l1_planner_default_dram_mapping_when_omitted() -> None:
    """plan_weights_and_handoff computes Hungarian mapping automatically when dram_mapping=None."""
    spec = get_target("blackhole_p150")
    step_reqs = [
        (0, 8192, 0, 0, 1),
        (1, 12288, 0, 0, 1),
    ]
    allocs, regions = plan_weights_and_handoff(
        spec=spec,
        step_reqs=step_reqs,
        active_tiles=64,
        max_pin_bytes_per_tile=0,
    )
    expected = compute_tile_dram_assignment(64, spec.grid.usable_rows, spec.grid.usable_cols, spec.memory.dram_channels)
    assert any(r.name == "dram_ping_a" for r in regions)
    assert any(r.name == "dram_ping_b" for r in regions)
    for wa in allocs:
        assert not wa.l1_pinned
        assert wa.dram_tile_channels == expected.tile_channels
        assert wa.dram_tile_slots == expected.tile_slots
        assert wa.dram_tile_offsets == [wa.dram_offset + s * wa.dram_bytes for s in expected.tile_slots]
    # Layer 1 starts at or after Layer 0's reserved channel span.
    max_slots = max(expected.channel_counts)
    assert allocs[1].dram_offset >= allocs[0].dram_offset + max_slots * allocs[0].dram_bytes
