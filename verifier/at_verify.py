# SPDX-License-Identifier: Apache-2.0
"""Stage 4: AT-Verify — Executable Formal-Rule Schedule Validator.

Delegates to the Kani+Verus-proved Rust ``at-verify-rs`` binary when available
(with a pure-Python parity fallback) and enforces all four verification levels
before AT-Emit generates firmware:
  Level 1: Static L1 & DRAM memory safety (bounds, alignment, ARC scratch, non-overlap, SYS-1419 >=2 KiB)
  Level 2: Blackhole silicon hazard & protocol soundness (Design (A) GLOBAL_LANDED read barrier,
           overlay RISCV_IC_INVALIDATE, single CB producer, equal TRISC0/1/2 trips, bounded waits,
           no unacknowledged linked multicast)
  Level 3: Cross-tile deadlock freedom (Kahn monotonic barrier DAG acyclicity + full tile participation)
  Level 4: Logical tensor semantic equivalence (tile padding, disjoint/complete sharding,
           fused op coverage against ATGraph)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ir.at_graph import ATGraph
from ir.at_schedule import ATSchedule, L1Region
from targets.target_spec import TargetSpec


@dataclass
class Violation:
    """Single formal rule violation reported by Stage 4 AT-Verify."""

    level: int
    rule: str
    message: str


@dataclass
class VerificationVerdict:
    """Structured accept/reject verdict returned by Stage 4 AT-Verify."""

    accepted: bool
    target_id: str
    model_name: str
    checks_passed: List[str] = field(default_factory=list)
    violations: List[Violation] = field(default_factory=list)
    engine: str = "at-verify-py"

    def summary(self) -> str:
        """Format a human-readable summary of passed checks and violations."""
        status = "ACCEPTED" if self.accepted else "REJECTED"
        lines = [
            f"[AT-Verify:{self.engine}] {status} | model={self.model_name} target={self.target_id} "
            f"| passed={len(self.checks_passed)} violations={len(self.violations)}"
        ]
        for v in self.violations:
            lines.append(f"  [L{v.level} {v.rule}] {v.message}")
        return "\n".join(lines)


def _lifetimes_overlap(a: L1Region, b: L1Region) -> bool:
    if a.persistent or b.persistent:
        return True
    return not (a.lifetime_end < b.lifetime_start or b.lifetime_end < a.lifetime_start)


def _ranges_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def verify_schedule(
    schedule: ATSchedule,
    spec: TargetSpec,
    graph: Optional[ATGraph] = None,
    prefer_rust: bool = True,
) -> VerificationVerdict:
    """Primary Stage 4 Formal Gate: executes the Kani+Verus-proved Rust `at-verify-rs` binary when built."""
    if prefer_rust:
        from verifier.rust_verify import rust_verifier_bin, verify_schedule_rs

        if rust_verifier_bin(auto_build=False) is not None:
            return verify_schedule_rs(schedule, spec, graph)
    return verify_schedule_python(schedule, spec, graph)


def verify_schedule_python(
    schedule: ATSchedule,
    spec: TargetSpec,
    graph: Optional[ATGraph] = None,
) -> VerificationVerdict:
    """Pure-Python fallback implementation of Stage 4 Level 1-4 schedule validation."""
    violations: List[Violation] = []
    passed: List[str] = []

    def fail(level: int, rule: str, msg: str) -> None:
        violations.append(Violation(level=level, rule=rule, message=msg))

    # --- Basic target & batch invariants ---
    if schedule.target_id != spec.target_id:
        fail(1, "TARGET_MISMATCH", f"Schedule target {schedule.target_id!r} != {spec.target_id!r}")
    if schedule.batch_size != 1:
        fail(1, "BATCH_NOT_ONE", f"tt-auturbo requires batch_size==1, got {schedule.batch_size}")
    if schedule.active_tiles < 1 or schedule.active_tiles > spec.grid.usable_tiles:
        fail(
            1,
            "ACTIVE_TILES_OUT_OF_RANGE",
            f"active_tiles={schedule.active_tiles} outside [1, {spec.grid.usable_tiles}]",
        )

    # =========================================================================
    # LEVEL 1: Static L1 & DRAM Memory Safety
    # =========================================================================
    l1_end = spec.memory.l1_end_addr
    l1_align = spec.memory.l1_align_bytes
    arc_lo = spec.memory.arc_scratch_addr
    arc_hi = spec.memory.arc_scratch_addr + spec.memory.arc_scratch_bytes

    l1_v_before = len(violations)
    for r in schedule.l1_regions:
        if r.size <= 0:
            fail(1, "L1_NONPOSITIVE_SIZE", f"Region {r.name!r} has size {r.size}")
        if r.addr < 0 or r.end > l1_end:
            fail(
                1,
                "L1_OUT_OF_BOUNDS",
                f"Region {r.name!r} [0x{r.addr:x}, 0x{r.end:x}) exceeds L1 limit 0x{l1_end:x}",
            )
        if r.addr % l1_align != 0 or r.size % l1_align != 0:
            fail(
                1,
                "L1_UNALIGNED",
                f"Region {r.name!r} (addr=0x{r.addr:x}, size={r.size}) not {l1_align}-byte aligned",
            )
        # Non-firmware regions must never touch ARC throttle scratch [0x10, 0x20).
        if r.kind != "firmware" and _ranges_overlap(r.addr, r.end, arc_lo, arc_hi):
            fail(
                1,
                "L1_ARC_SCRATCH_CLOBBER",
                f"Non-firmware region {r.name!r} [0x{r.addr:x}, 0x{r.end:x}) overlaps ARC scratch [0x{arc_lo:x}, 0x{arc_hi:x})",
            )

    # Pairwise non-overlap across overlapping lifetimes.
    regs = schedule.l1_regions
    for i in range(len(regs)):
        for j in range(i + 1, len(regs)):
            a, b = regs[i], regs[j]
            if _lifetimes_overlap(a, b) and _ranges_overlap(a.addr, a.end, b.addr, b.end):
                fail(
                    1,
                    "L1_REGION_OVERLAP",
                    f"Regions {a.name!r} [0x{a.addr:x}, 0x{a.end:x}) and "
                    f"{b.name!r} [0x{b.addr:x}, 0x{b.end:x}) overlap in address and lifetime",
                )

    # Verify per-layer L1 buffer addresses reside inside the unified [scratch_base .. trisc0_base) data arena.
    lay = spec.l1_layout_defaults
    arena_lo, arena_hi = lay["scratch_base"], lay["trisc0_base"]
    scratch_lo, scratch_hi = arena_lo, arena_hi
    handoff_lo, handoff_hi = arena_lo, arena_hi
    pin_lo, pin_hi = arena_lo, arena_hi
    for lyr in schedule.layers:
        if not (scratch_lo <= lyr.input_l1_addr < scratch_hi):
            fail(1, "LAYER_INPUT_ADDR", f"Layer {lyr.name} input_l1_addr 0x{lyr.input_l1_addr:x} outside scratch")
        if not (scratch_lo <= lyr.output_l1_addr < scratch_hi):
            fail(1, "LAYER_OUTPUT_ADDR", f"Layer {lyr.name} output_l1_addr 0x{lyr.output_l1_addr:x} outside scratch")
        if lyr.input_l1_addr == lyr.output_l1_addr:
            fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input and output share L1 addr 0x{lyr.input_l1_addr:x}")
        if lyr.extra_output_l1_addrs:
            all_outs = [lyr.output_l1_addr, *lyr.extra_output_l1_addrs]
            if len(set(all_outs)) != len(all_outs):
                fail(1, "LAYER_MULTI_OUT_ALIAS", f"Layer {lyr.name} horizontal fanout outputs alias in L1")
            for ea in lyr.extra_output_l1_addrs:
                if not (scratch_lo <= ea < scratch_hi):
                    fail(1, "LAYER_EXTRA_OUT_ADDR", f"Layer {lyr.name} extra_output_l1_addr 0x{ea:x} outside scratch")
                if ea == lyr.input_l1_addr:
                    fail(1, "LAYER_INPLACE_CLOBBER", f"Layer {lyr.name} input aliases extra output 0x{ea:x}")
        if lyr.residual_l1_addr != 0:
            if lyr.residual_l1_addr == lyr.output_l1_addr:
                fail(1, "LAYER_RESIDUAL_CLOBBER", f"Layer {lyr.name} residual overlaps output 0x{lyr.output_l1_addr:x}")
            if not (scratch_lo <= lyr.residual_l1_addr < scratch_hi):
                fail(1, "LAYER_RESIDUAL_ADDR", f"Layer {lyr.name} residual_l1_addr outside scratch")
        if lyr.src1_l1_addr != 0 and not (scratch_lo <= lyr.src1_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC1_ADDR", f"Layer {lyr.name} src1_l1_addr outside scratch")
        if lyr.src2_l1_addr != 0 and not (scratch_lo <= lyr.src2_l1_addr < scratch_hi):
            fail(1, "LAYER_SRC2_ADDR", f"Layer {lyr.name} src2_l1_addr outside scratch")
        if lyr.bias_l1_bytes > 0:
            if not (handoff_lo <= lyr.bias_l1_addr and lyr.bias_l1_addr + lyr.bias_l1_bytes <= handoff_hi):
                fail(1, "LAYER_BIAS_ADDR", f"Layer {lyr.name} bias outside handoff L1 region")
        if lyr.aux_l1_bytes > 0:
            if not (handoff_lo <= lyr.aux_l1_addr and lyr.aux_l1_addr + lyr.aux_l1_bytes <= handoff_hi):
                fail(1, "LAYER_AUX_ADDR", f"Layer {lyr.name} aux table outside handoff L1 region")
        for sh in lyr.shards:
            if lyr.l1_pinned and sh.strip_count > 0:
                if not (pin_lo <= sh.pin_l1_addr and sh.pin_l1_addr + sh.pin_l1_bytes <= pin_hi):
                    fail(
                        1,
                        "PIN_WEIGHT_OUT_OF_BOUNDS",
                        f"Layer {lyr.name} tile {sh.tile_idx} pin [0x{sh.pin_l1_addr:x}, +0x{sh.pin_l1_bytes:x}) outside pin region",
                    )
            if (not lyr.l1_pinned) and sh.strip_count > 0:
                if sh.dram_bytes < spec.memory.dram_min_req_bytes:
                    fail(
                        1,
                        "DRAM_SYS1419_MIN_SIZE",
                        f"Layer {lyr.name} tile {sh.tile_idx} DRAM bytes {sh.dram_bytes} < {spec.memory.dram_min_req_bytes}",
                    )
                if sh.dram_offset % spec.memory.dram_align_bytes != 0:
                    fail(
                        1,
                        "DRAM_UNALIGNED",
                        f"Layer {lyr.name} tile {sh.tile_idx} DRAM offset 0x{sh.dram_offset:x} unaligned",
                    )

    if len(violations) == l1_v_before:
        passed.append("L1_STATIC_MEMORY_AND_DRAM_SAFETY")

    # =========================================================================
    # LEVEL 2: Blackhole Silicon Hazard & Protocol Soundness
    # =========================================================================
    l2_v_before = len(violations)
    hz = spec.hazards

    for tx in schedule.noc_transfers:
        if tx.size_bytes <= 0:
            fail(2, "NOC_ZERO_SIZE", f"Transfer {tx.transfer_id} has size_bytes={tx.size_bytes}")
        if tx.src_space == "DRAM" or tx.dst_space == "DRAM":
            if tx.size_bytes < spec.memory.dram_min_req_bytes:
                fail(
                    2,
                    "NOC_DRAM_SYS1419",
                    f"Transfer {tx.transfer_id} DRAM size {tx.size_bytes} < {spec.memory.dram_min_req_bytes} B (SYS-1419)",
                )
        if tx.direction == "READ" and tx.used_after:
            if hz.noc_read_landing_race and hz.require_global_landed_barrier:
                if tx.guard_kind != "GLOBAL_LANDED":
                    fail(
                        2,
                        "BH_NOC_READ_LANDING_RACE",
                        f"Read transfer {tx.transfer_id} uses guard {tx.guard_kind!r}; "
                        f"Blackhole requires GLOBAL_LANDED (NIU_MST_RD_RESP_RECEIVED, Design A)",
                    )
        if tx.direction == "MCAST":
            if hz.forbid_unacked_linked_mcast and (tx.linked_mcast or not tx.acked_mcast):
                fail(
                    2,
                    "BH_UNACKED_OR_LINKED_MCAST",
                    f"Mcast {tx.transfer_id} uses linked={tx.linked_mcast}, acked={tx.acked_mcast}",
                )
        if hz.require_bounded_waits and not tx.bounded_wait:
            fail(2, "UNBOUNDED_NOC_WAIT", f"Transfer {tx.transfer_id} has unbounded wait")

    for ov in schedule.overlay_loads:
        if hz.require_overlay_icache_invalidate and not ov.emits_icache_invalidate:
            fail(
                2,
                "BH_OVERLAY_MISSING_ICACHE_INV",
                f"Overlay load at step {ov.step_idx} (0x{ov.slot_addr:x}) missing RISCV_IC_INVALIDATE",
            )

    for td in schedule.trisc_dispatches:
        if hz.require_trisc_equal_trips:
            if not (td.trisc0_trips == td.trisc1_trips == td.trisc2_trips):
                fail(
                    2,
                    "TRISC_TRIP_MISMATCH",
                    f"Step {td.step_idx} TRISC trips differ: "
                    f"T0={td.trisc0_trips}, T1={td.trisc1_trips}, T2={td.trisc2_trips}",
                )
        if hz.require_single_cb_producer:
            for cb_name, prod in td.cb_producers.items():
                if not prod or "," in prod or "+" in prod or prod.upper() in ("MULTI", "BOTH", "SHARED"):
                    fail(
                        2,
                        "CB_MULTIPLE_PRODUCERS",
                        f"Step {td.step_idx} CB {cb_name!r} violates single-producer rule (producer={prod!r})",
                    )
        if hz.require_bounded_waits and not td.bounded_wait:
            fail(2, "UNBOUNDED_TRISC_WAIT", f"Step {td.step_idx} TRISC dispatch lacks bounded wait")

    if len(violations) == l2_v_before:
        passed.append("L2_BLACKHOLE_SILICON_HAZARD_AND_PROTOCOL_SOUNDNESS")

    # =========================================================================
    # LEVEL 3: Cross-Tile Deadlock Freedom (Kahn Monotonic Barrier DAG)
    # =========================================================================
    l3_v_before = len(violations)
    expected_tiles = set(range(schedule.active_tiles))
    barrier_map: Dict[str, int] = {}
    barrier_deps: Dict[str, List[str]] = {}
    prev_seq = 0

    for b in schedule.barriers:
        if b.barrier_id in barrier_map:
            fail(3, "DUPLICATE_BARRIER_ID", f"Duplicate barrier_id {b.barrier_id!r}")
        if b.seq_id <= prev_seq:
            fail(
                3,
                "BARRIER_SEQ_NON_MONOTONIC",
                f"Barrier {b.barrier_id!r} seq_id={b.seq_id} <= previous {prev_seq} (violates Kahn monotonicity)",
            )
        prev_seq = b.seq_id
        barrier_map[b.barrier_id] = b.seq_id
        barrier_deps[b.barrier_id] = list(b.depends_on_barriers)

        if set(b.participating_tiles) != expected_tiles:
            fail(
                3,
                "BARRIER_PARTIAL_PARTICIPATION",
                f"Collective barrier {b.barrier_id!r} tiles {sorted(b.participating_tiles)} "
                f"!= active tiles {sorted(expected_tiles)}",
            )
        if hz.require_bounded_waits and not b.bounded_wait:
            fail(3, "UNBOUNDED_BARRIER_WAIT", f"Barrier {b.barrier_id!r} lacks bounded wait")

    # Verify dependency DAG is acyclic and references only strictly earlier barriers.
    for bid, deps in barrier_deps.items():
        for dep in deps:
            if dep not in barrier_map:
                fail(3, "BARRIER_UNKNOWN_DEP", f"Barrier {bid!r} depends on unknown barrier {dep!r}")
            elif barrier_map[dep] >= barrier_map[bid]:
                fail(
                    3,
                    "BARRIER_DEPENDENCY_CYCLE",
                    f"Barrier {bid!r} (seq {barrier_map[bid]}) depends on non-earlier {dep!r} (seq {barrier_map[dep]})",
                )

    # DFS cycle check in case seq_ids were mutated alongside cycles.
    visiting: Set[str] = set()
    visited: Set[str] = set()

    def dfs(u: str) -> bool:
        visiting.add(u)
        for v in barrier_deps.get(u, []):
            if v in visiting:
                return True
            if v in barrier_deps and v not in visited:
                if dfs(v):
                    return True
        visiting.remove(u)
        visited.add(u)
        return False

    for bid in barrier_deps:
        if bid not in visited and dfs(bid):
            fail(3, "BARRIER_GRAPH_CYCLE", f"Cycle detected in barrier dependency graph at {bid!r}")

    if len(violations) == l3_v_before:
        passed.append("L3_KAHN_CROSS_TILE_DEADLOCK_FREEDOM")

    # =========================================================================
    # LEVEL 4: Logical Tensor Semantic Equivalence
    # =========================================================================
    l4_v_before = len(violations)
    tile_d = spec.compute.tile_dim
    k_mult = tile_d * spec.compute.k_tile_multiple

    for lyr in schedule.layers:
        if lyr.op_kind == "ROPE":
            if lyr.num_q_heads <= 0 or lyr.head_dim <= 0 or (lyr.head_dim % 2) != 0:
                fail(4, "ROPE_INVALID_SHAPE", f"Layer {lyr.name} invalid RoPE heads/dim")
            if lyr.aux_l1_bytes < lyr.m_logical * lyr.head_dim * 4:
                fail(4, "ROPE_AUX_TOO_SMALL", f"Layer {lyr.name} RoPE table smaller than seq*head_dim*4")
            continue
        if lyr.op_kind == "BMM":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "BMM_INVALID_HEADS", f"Layer {lyr.name} invalid BMM heads ha={lyr.num_q_heads} hb={lyr.num_kv_heads}")
            if lyr.src1_l1_addr == 0:
                fail(4, "BMM_MISSING_SRC1", f"Layer {lyr.name} BMM missing RHS tensor L1 address")
            continue
        if lyr.op_kind == "FLASH_ATTN":
            if lyr.num_q_heads <= 0 or lyr.num_kv_heads <= 0 or (lyr.num_q_heads % lyr.num_kv_heads) != 0:
                fail(4, "ATTN_INVALID_GQA", f"Layer {lyr.name} invalid GQA heads hq={lyr.num_q_heads} hkv={lyr.num_kv_heads}")
            if lyr.src1_l1_addr == 0 or lyr.src2_l1_addr == 0:
                fail(4, "ATTN_MISSING_KV", f"Layer {lyr.name} FLASH_ATTN missing K/V L1 address")
            continue
        if lyr.op_kind in ("NORM", "GATED_ACT", "IM2COL", "CONCAT_C"):
            if lyr.op_kind == "GATED_ACT" and lyr.src1_l1_addr == 0:
                fail(4, "GATED_MISSING_SRC1", f"Layer {lyr.name} GATED_ACT missing src1")
            if lyr.op_kind == "IM2COL":
                if lyr.im2col_kh <= 0 or lyr.im2col_kw <= 0 or lyr.im2col_sh <= 0 or lyr.im2col_sw <= 0:
                    fail(4, "IM2COL_INVALID_PARAMS", f"Layer {lyr.name} invalid Im2Col kernel/stride")
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out:
                    fail(4, "IM2COL_OUT_ROWS", f"Layer {lyr.name} m_logical != h_out * w_out")
                if lyr.n_logical != lyr.im2col_kh * lyr.im2col_kw * lyr.im2col_c_in:
                    fail(4, "IM2COL_OUT_COLS", f"Layer {lyr.name} n_logical != kh * kw * c_in")
            if lyr.op_kind == "CONCAT_C":
                if lyr.src1_l1_addr == 0 or lyr.concat_c0 + lyr.concat_c1 != lyr.n_logical:
                    fail(4, "CONCAT_INVALID_CHANNELS", f"Layer {lyr.name} invalid ConcatC channels")
            continue

        if lyr.k_padded < lyr.k_logical or lyr.k_padded % k_mult != 0:
            fail(
                4,
                "TILE_K_PADDING_INVALID",
                f"Layer {lyr.name} k_padded={lyr.k_padded} invalid for k_logical={lyr.k_logical} (mult {k_mult})",
            )
        if lyr.n_padded < lyr.n_logical or lyr.n_padded % tile_d != 0:
            fail(
                4,
                "TILE_N_PADDING_INVALID",
                f"Layer {lyr.name} n_padded={lyr.n_padded} invalid for n_logical={lyr.n_logical} (mult {tile_d})",
            )
        if lyr.m_padded < lyr.m_logical or lyr.m_padded % spec.compute.min_m_group_rows != 0:
            fail(
                4,
                "TILE_M_PADDING_INVALID",
                f"Layer {lyr.name} m_padded={lyr.m_padded} invalid for m_logical={lyr.m_logical}",
            )
        if lyr.weight_format not in spec.compute.supported_formats:
            fail(4, "UNSUPPORTED_WEIGHT_FMT", f"Layer {lyr.name} unsupported format {lyr.weight_format!r}")
        if lyr.fidelity not in spec.compute.supported_fidelities:
            fail(4, "UNSUPPORTED_FIDELITY", f"Layer {lyr.name} unsupported fidelity {lyr.fidelity}")

        # Verify shards partition [0, n_padded / tile_dim) disjointly and completely
        # (for BLOCK_2D / HEIGHT_SHARDED with m_groups > 1, verify EVERY row-group mg in [0..m_groups)).
        expected_strips = lyr.n_padded // tile_d
        m_g = max(1, lyr.m_groups)
        n_g = lyr.n_groups if m_g > 1 else schedule.active_tiles
        if m_g * n_g > schedule.active_tiles:
            fail(4, "SHARD_2D_OVERFLOW", f"Layer {lyr.name} m_groups*n_groups={m_g}*{n_g} > active_tiles={schedule.active_tiles}")
        seen_tiles: Set[int] = set()
        for sh in lyr.shards:
            if sh.tile_idx in seen_tiles:
                fail(4, "SHARD_DUPLICATE_TILE", f"Layer {lyr.name} duplicate shard for tile {sh.tile_idx}")
            seen_tiles.add(sh.tile_idx)
            if sh.n_start != sh.strip_start * tile_d or sh.n_count != sh.strip_count * tile_d:
                fail(4, "SHARD_N_STRIP_MISMATCH", f"Layer {lyr.name} tile {sh.tile_idx} n/strip mismatch")
            if sh.strip_count < 0:
                fail(4, "SHARD_NEGATIVE_STRIPS", f"Layer {lyr.name} tile {sh.tile_idx} negative strips")
        shard_by_tile = {sh.tile_idx: sh for sh in lyr.shards}
        for mg in range(m_g):
            covered: List[Tuple[int, int]] = []
            t_lo = mg * n_g
            t_hi = t_lo + n_g
            for tid in range(t_lo, t_hi):
                sh = shard_by_tile.get(tid)
                if sh is not None and sh.strip_count > 0:
                    covered.append((sh.strip_start, sh.strip_start + sh.strip_count))
            covered.sort()
            cursor = 0
            for lo, hi in covered:
                if lo != cursor:
                    fail(
                        4,
                        "SHARD_PARTITION_GAP_OR_OVERLAP",
                        f"Layer {lyr.name} mg={mg} shards fail exact partition at strip {cursor} (got [{lo}, {hi}))",
                    )
                    break
                cursor = hi
            if cursor != expected_strips:
                fail(
                    4,
                    "SHARD_INCOMPLETE_COVERAGE",
                    f"Layer {lyr.name} mg={mg} shards cover {cursor} strips != expected {expected_strips}",
                )

    if graph is not None:
        graph_op_ids = [n.op_id for n in graph.nodes]
        sched_op_ids = [oid for lyr in schedule.layers for oid in lyr.source_op_ids]
        if set(sched_op_ids) != set(graph_op_ids) or len(sched_op_ids) != len(graph_op_ids):
            fail(
                4,
                "GRAPH_OP_COVERAGE_MISMATCH",
                f"Scheduled ops ({len(sched_op_ids)}) do not cover ATGraph ops ({len(graph_op_ids)}) 1:1",
            )
        if schedule.input_tensor != graph.inputs[0] or schedule.output_tensor != graph.outputs[0]:
            fail(4, "GRAPH_IO_MISMATCH", "Schedule input/output tensor names diverge from ATGraph")

    if len(violations) == l4_v_before:
        passed.append("L4_TENSOR_SEMANTIC_EQUIVALENCE")

    return VerificationVerdict(
        accepted=(len(violations) == 0),
        target_id=spec.target_id,
        model_name=schedule.model_name,
        checks_passed=passed,
        violations=violations,
    )
