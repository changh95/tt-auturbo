// SPDX-License-Identifier: Apache-2.0
//! Verus Deductive Formal Verification (Z3 SMT) for tt-auturbo Stage 4 (`at-verify-rs`).
//!
//! Proves unbounded (∀) soundness of the executable Rust verification kernel
//! (`check_* == true ==> spec_*_safe(...)`) and universal Blackhole p150 v0.2 (M1)
//! silicon safety metatheorems with zero axioms, zero assumes, zero admits, and zero external_body:
//!   - 5-band L1Frame monotonicity & pairwise band disjointness
//!   - O(R log R) sweep-line soundness, completeness, and permutation equivalence
//!   - Separation-logic StageContract framing (zero cross-stage write aliasing & OOB)
//!   - O(1) StaticLoop mathematical induction over arbitrary trip_count (10..10^9+)
//!   - Dual-NoC (NoC 0 Read / NoC 1 Write) protocol & per-NoC Design (A) read guards
//!   - SYS-1419 tail-safe 16 KiB bulk DRAM chunking termination & safety theorem
//!   - All 8 baseline Blackhole p150 metatheorems (ARC scratch, Design A, SYS-1419,
//!     unlinked/acked MCAST, overlay icache, TRISC trips, Kahn monotonic barriers)
//!
//! Run with:
//!   verus verifier/at_verify_rs/src/verus_proofs.rs

use vstd::prelude::*;

verus! {

pub const NOC_DIR_READ: u8 = 0;
pub const NOC_DIR_WRITE: u8 = 1;
pub const NOC_DIR_MCAST: u8 = 2;

pub const GUARD_NONE: u8 = 0;
pub const GUARD_OUTSTANDING_ID: u8 = 1;
pub const GUARD_GLOBAL_LANDED: u8 = 2;
pub const GUARD_WR_ACK: u8 = 3;
pub const GUARD_GLOBAL_LANDED_NOC0: u8 = 4;
pub const GUARD_GLOBAL_LANDED_NOC1: u8 = 5;

pub const CAP_NONE: u8 = 0;
pub const CAP_RO: u8 = 1;
pub const CAP_WO: u8 = 2;
pub const CAP_APPEND_SLICE: u8 = 3;
pub const CAP_PING_PONG: u8 = 4;

#[derive(Clone, Copy)]
pub struct TargetSpecCore {
    pub usable_tiles: u64,
    pub l1_bytes: u64,
    pub l1_align: u64,
    pub arc_lo: u64,
    pub arc_hi: u64,
    pub dram_min_req: u64,
    pub dram_max_bulk: u64,
    pub dram_align: u64,
    pub require_global_landed: bool,
    pub enforce_dual_noc_dram: bool,
    pub require_overlay_icache: bool,
    pub forbid_unacked_linked_mcast: bool,
    pub require_bounded_waits: bool,
    pub require_trisc_equal_trips: bool,
    pub require_single_cb_producer: bool,
}

#[derive(Clone, Copy)]
pub struct L1Frame {
    pub fw_end: u64,
    pub arena_base: u64,
    pub arena_end: u64,
    pub trisc_base: u64,
    pub l1_end: u64,
}

#[derive(Clone, Copy)]
pub struct Region {
    pub addr: u64,
    pub size: u64,
    pub life_start: u64,
    pub life_end: u64,
    pub persistent: bool,
    pub is_firmware: bool,
}

#[derive(Clone, Copy)]
pub struct StageCap {
    pub stage_idx: u32,
    pub slot_id: u32,
    pub cap: u8,
    pub slice_offset: u64,
    pub slice_len: u64,
    pub slot_capacity: u64,
}

#[derive(Clone, Copy)]
pub struct StaticLoopSpec {
    pub trip_count: u64,
    pub base_offset: u64,
    pub step_stride: u64,
    pub step_bytes: u64,
    pub slot_capacity: u64,
    pub barrier_seq_start: u64,
    pub barrier_seq_delta: u64,
    pub ping_pong: bool,
    pub l1_align_bytes: u64,
}

#[derive(Clone, Copy)]
pub struct NocOp {
    pub direction: u8,
    pub noc_id: u8,
    pub is_dram_src: bool,
    pub is_dram_dst: bool,
    pub size_bytes: u64,
    pub guard_kind: u8,
    pub linked_mcast: bool,
    pub acked_mcast: bool,
    pub bounded_wait: bool,
    pub used_after: bool,
}

#[derive(Clone, Copy)]
pub struct TriscStep {
    pub t0_trips: u64,
    pub t1_trips: u64,
    pub t2_trips: u64,
    pub single_cb_producer: bool,
    pub bounded_wait: bool,
}

#[derive(Clone, Copy)]
pub struct OverlayOp {
    pub slot_addr: u64,
    pub size_bytes: u64,
    pub icache_invalidated: bool,
}

#[derive(Clone, Copy)]
pub struct ShardSpan {
    pub strip_start: u64,
    pub strip_count: u64,
}

// =============================================================================
// Mathematical Specifications (Unbounded Ghost Spec Functions)
// =============================================================================

pub open spec fn spec_bh_p150() -> TargetSpecCore {
    TargetSpecCore {
        usable_tiles: 120,
        l1_bytes: 0x18_0000,
        l1_align: 16,
        arc_lo: 0x10,
        arc_hi: 0x20,
        dram_min_req: 2048,
        dram_max_bulk: 16384,
        dram_align: 64,
        require_global_landed: true,
        enforce_dual_noc_dram: true,
        require_overlay_icache: true,
        forbid_unacked_linked_mcast: true,
        require_bounded_waits: true,
        require_trisc_equal_trips: true,
        require_single_cb_producer: true,
    }
}

pub open spec fn spec_bh_p150_frame() -> L1Frame {
    L1Frame {
        fw_end: 0x01_C000,
        arena_base: 0x03_0000,
        arena_end: 0x16_E000,
        trisc_base: 0x16_E000,
        l1_end: 0x18_0000,
    }
}

pub open spec fn spec_ranges_disjoint(a0: int, a1: int, b0: int, b1: int) -> bool {
    a1 <= b0 || b1 <= a0
}

pub open spec fn spec_ranges_overlap(a0: int, a1: int, b0: int, b1: int) -> bool {
    a0 < b1 && b0 < a1
}

pub open spec fn spec_lifetimes_overlap(a: Region, b: Region) -> bool {
    a.persistent || b.persistent || !(a.life_end < b.life_start || b.life_end < a.life_start)
}

pub open spec fn spec_l1_frame_valid(frame: L1Frame, spec: TargetSpecCore) -> bool {
    spec.l1_align > 0
    && spec.arc_lo <= spec.arc_hi
    && spec.arc_hi < frame.fw_end
    && frame.fw_end <= frame.arena_base
    && frame.arena_base < frame.arena_end
    && frame.arena_end <= frame.trisc_base
    && frame.trisc_base < frame.l1_end
    && frame.l1_end <= spec.l1_bytes
    && (frame.fw_end % spec.l1_align) == 0
    && (frame.arena_base % spec.l1_align) == 0
    && (frame.arena_end % spec.l1_align) == 0
    && (frame.trisc_base % spec.l1_align) == 0
    && (frame.l1_end % spec.l1_align) == 0
}

pub open spec fn spec_l1_frame_bands_disjoint(frame: L1Frame, spec: TargetSpecCore) -> bool {
    spec_ranges_disjoint(0, frame.fw_end as int, frame.fw_end as int, frame.arena_base as int)
    && spec_ranges_disjoint(0, frame.fw_end as int, frame.arena_base as int, frame.arena_end as int)
    && spec_ranges_disjoint(0, frame.fw_end as int, frame.trisc_base as int, frame.l1_end as int)
    && spec_ranges_disjoint(frame.fw_end as int, frame.arena_base as int, frame.arena_base as int, frame.arena_end as int)
    && spec_ranges_disjoint(frame.arena_base as int, frame.arena_end as int, frame.arena_end as int, frame.trisc_base as int)
    && spec_ranges_disjoint(frame.arena_base as int, frame.arena_end as int, frame.trisc_base as int, frame.l1_end as int)
    && (spec.arc_hi as int) < (frame.fw_end as int)
    && (frame.l1_end as int) <= (spec.l1_bytes as int)
}

pub open spec fn spec_region_safe(spec: TargetSpecCore, r: Region) -> bool {
    r.size > 0
    && spec.l1_align > 0
    && (r.addr as int) + (r.size as int) <= (spec.l1_bytes as int)
    && (r.addr % spec.l1_align) == 0
    && (r.size % spec.l1_align) == 0
    && (!r.is_firmware ==> spec_ranges_disjoint(
        r.addr as int,
        (r.addr as int) + (r.size as int),
        spec.arc_lo as int,
        spec.arc_hi as int,
    ))
}

pub open spec fn spec_regions_safe(spec: TargetSpecCore, regs: Seq<Region>) -> bool {
    (forall|i: int| 0 <= i < regs.len() ==> #[trigger] spec_region_safe(spec, regs[i]))
    && (forall|i: int, j: int|
        0 <= i < regs.len() && 0 <= j < regs.len() && i != j
        && spec_lifetimes_overlap(regs[i], regs[j])
        ==> spec_ranges_disjoint(
            regs[i].addr as int,
            (regs[i].addr as int) + (regs[i].size as int),
            regs[j].addr as int,
            (regs[j].addr as int) + (regs[j].size as int),
        ))
}

pub open spec fn spec_regions_sorted_by_addr(regs: Seq<Region>) -> bool {
    forall|i: int, j: int| 0 <= i < j < regs.len() ==> regs[i].addr <= regs[j].addr
}

pub open spec fn spec_sweep_active_safe(spec: TargetSpecCore, regs: Seq<Region>) -> bool {
    (forall|i: int| 0 <= i < regs.len() ==> #[trigger] spec_region_safe(spec, regs[i]))
    && (forall|i: int, j: int|
        0 <= i < j < regs.len()
        && (regs[j].addr as int) < (regs[i].addr as int) + (regs[i].size as int)
        ==> !spec_lifetimes_overlap(regs[i], regs[j]))
}

pub open spec fn spec_is_perm_indices(order: Seq<usize>, inv: Seq<int>, n: int) -> bool {
    order.len() == n
    && inv.len() == n
    && (forall|k: int| 0 <= k < n ==> 0 <= (#[trigger] order[k] as int) < n && inv[order[k] as int] == k)
    && (forall|k: int| 0 <= k < n ==> 0 <= #[trigger] inv[k] < n && (order[inv[k]] as int) == k)
}

pub open spec fn spec_reordered_regions(regs: Seq<Region>, order: Seq<usize>) -> Seq<Region> {
    Seq::new(order.len(), |i: int| regs[order[i] as int])
}

pub open spec fn spec_stage_cap_is_direct_write(cap: u8) -> bool {
    cap == CAP_WO || cap == CAP_APPEND_SLICE
}

pub open spec fn spec_stage_cap_single_safe(c: StageCap) -> bool {
    c.cap <= CAP_PING_PONG
    && (c.slice_offset as int) + (c.slice_len as int) <= (c.slot_capacity as int)
    && (c.cap == CAP_NONE ==> c.slice_len == 0)
    && (c.cap == CAP_PING_PONG ==> (c.slice_len > 0 && 2 * (c.slice_len as int) <= (c.slot_capacity as int)))
}

pub open spec fn spec_stage_contracts_safe(caps: Seq<StageCap>) -> bool {
    (forall|i: int| 0 <= i < caps.len() ==> #[trigger] spec_stage_cap_single_safe(caps[i]))
    && (forall|i: int, j: int|
        0 <= i < caps.len() && 0 <= j < caps.len() && i != j && caps[i].slot_id == caps[j].slot_id
        ==> (
            (spec_stage_cap_is_direct_write(caps[i].cap) && spec_stage_cap_is_direct_write(caps[j].cap)
                ==> spec_ranges_disjoint(
                    caps[i].slice_offset as int,
                    (caps[i].slice_offset as int) + (caps[i].slice_len as int),
                    caps[j].slice_offset as int,
                    (caps[j].slice_offset as int) + (caps[j].slice_len as int),
                ))
            && (caps[i].cap == CAP_PING_PONG && spec_stage_cap_is_direct_write(caps[j].cap)
                ==> spec_ranges_disjoint(
                    0,
                    2 * (caps[i].slice_len as int),
                    caps[j].slice_offset as int,
                    (caps[j].slice_offset as int) + (caps[j].slice_len as int),
                ))
            && (spec_stage_cap_is_direct_write(caps[i].cap) && caps[j].cap == CAP_PING_PONG
                ==> spec_ranges_disjoint(
                    caps[i].slice_offset as int,
                    (caps[i].slice_offset as int) + (caps[i].slice_len as int),
                    0,
                    2 * (caps[j].slice_len as int),
                ))
        ))
}

pub open spec fn spec_static_loop_safe(lp: StaticLoopSpec) -> bool {
    lp.trip_count >= 1
    && lp.step_bytes > 0
    && lp.barrier_seq_delta >= 1
    && lp.l1_align_bytes > 0
    && lp.barrier_seq_start >= 1
    && (lp.base_offset % lp.l1_align_bytes) == 0
    && (lp.step_bytes % lp.l1_align_bytes) == 0
    && (if lp.ping_pong {
        (lp.base_offset as int) + 2 * (lp.step_bytes as int) <= (lp.slot_capacity as int)
    } else {
        (lp.step_stride % lp.l1_align_bytes) == 0
        && (lp.step_stride > 0 ==> lp.step_bytes <= lp.step_stride)
        && (lp.base_offset as int) + ((lp.trip_count as int) - 1) * (lp.step_stride as int) + (lp.step_bytes as int)
            <= (lp.slot_capacity as int)
    })
    && (lp.barrier_seq_start as int) + (lp.trip_count as int) * (lp.barrier_seq_delta as int) <= (u64::MAX as int)
}

pub open spec fn spec_loop_read_offset(lp: StaticLoopSpec, k: nat) -> int {
    if lp.ping_pong {
        (lp.base_offset as int) + ((k % 2) as int) * (lp.step_bytes as int)
    } else {
        (lp.base_offset as int) + (k as int) * (lp.step_stride as int)
    }
}

pub open spec fn spec_loop_write_offset(lp: StaticLoopSpec, k: nat) -> int {
    if lp.ping_pong {
        (lp.base_offset as int) + (((k + 1) % 2) as int) * (lp.step_bytes as int)
    } else {
        (lp.base_offset as int) + (k as int) * (lp.step_stride as int)
    }
}

pub open spec fn spec_loop_barrier(lp: StaticLoopSpec, k: nat) -> int {
    (lp.barrier_seq_start as int) + (k as int) * (lp.barrier_seq_delta as int)
}

pub open spec fn spec_loop_iter_safe(lp: StaticLoopSpec, k: nat) -> bool {
    let rd = spec_loop_read_offset(lp, k);
    let wr = spec_loop_write_offset(lp, k);
    let bar = spec_loop_barrier(lp, k);
    0 <= rd
    && rd + (lp.step_bytes as int) <= (lp.slot_capacity as int)
    && 0 <= wr
    && wr + (lp.step_bytes as int) <= (lp.slot_capacity as int)
    && (rd % (lp.l1_align_bytes as int)) == 0
    && (wr % (lp.l1_align_bytes as int)) == 0
    && ((lp.step_bytes as int) % (lp.l1_align_bytes as int)) == 0
    && 1 <= bar
    && bar <= (u64::MAX as int)
    && (lp.ping_pong ==> spec_ranges_disjoint(
        rd,
        rd + (lp.step_bytes as int),
        wr,
        wr + (lp.step_bytes as int),
    ))
}

pub open spec fn spec_loop_all_iters_safe(lp: StaticLoopSpec) -> bool {
    (forall|k: nat| k < lp.trip_count ==> #[trigger] spec_loop_iter_safe(lp, k))
    && (forall|k1: nat, k2: nat| k1 < k2 && k2 < lp.trip_count
        ==> spec_loop_barrier(lp, k1) < spec_loop_barrier(lp, k2))
    && (!lp.ping_pong && lp.step_stride > 0 ==> (
        forall|k1: nat, k2: nat| k1 < k2 && k2 < lp.trip_count
            ==> spec_ranges_disjoint(
                spec_loop_read_offset(lp, k1),
                spec_loop_read_offset(lp, k1) + (lp.step_bytes as int),
                spec_loop_read_offset(lp, k2),
                spec_loop_read_offset(lp, k2) + (lp.step_bytes as int),
            )
    ))
}

pub open spec fn spec_static_loops_safe(loops: Seq<StaticLoopSpec>) -> bool {
    forall|i: int| 0 <= i < loops.len() ==> #[trigger] spec_static_loop_safe(loops[i])
}

pub open spec fn spec_dram_tail_safe_chunk(rest: int, max_bulk: int, min_req: int) -> int {
    if rest <= max_bulk {
        rest
    } else if rest - max_bulk < min_req {
        max_bulk - min_req
    } else {
        max_bulk
    }
}

pub open spec fn spec_dram_bulk_chunks_safe(size: u64, max_bulk: u64, min_req: u64, align: u64) -> bool {
    align > 0
    && min_req > 0
    && size >= min_req
    && (size % align) == 0
    && (max_bulk as int) >= 2 * (min_req as int)
    && (max_bulk % align) == 0
    && (min_req % align) == 0
}

pub open spec fn spec_dram_all_chunks_safe(rest: int, max_bulk: int, min_req: int, align: int) -> bool
    decreases rest
{
    if rest <= 0 {
        true
    } else if align <= 0 || min_req <= 0 || max_bulk < 2 * min_req {
        false
    } else {
        let c = spec_dram_tail_safe_chunk(rest, max_bulk, min_req);
        min_req <= c
        && c <= max_bulk
        && c <= rest
        && (c % align) == 0
        && spec_dram_all_chunks_safe(rest - c, max_bulk, min_req, align)
    }
}

pub open spec fn spec_noc_is_dram(op: NocOp) -> bool {
    op.is_dram_src || op.is_dram_dst
}

pub open spec fn spec_read_guard_matches_noc(noc_id: u8, guard_kind: u8) -> bool {
    if noc_id == 0 {
        guard_kind == GUARD_GLOBAL_LANDED || guard_kind == GUARD_GLOBAL_LANDED_NOC0
    } else {
        guard_kind == GUARD_GLOBAL_LANDED || guard_kind == GUARD_GLOBAL_LANDED_NOC1
    }
}

pub open spec fn spec_noc_op_safe(spec: TargetSpecCore, op: NocOp) -> bool {
    op.size_bytes > 0
    && op.noc_id <= 1
    && (spec_noc_is_dram(op) ==> (
        op.size_bytes >= spec.dram_min_req
        && spec_dram_bulk_chunks_safe(op.size_bytes, spec.dram_max_bulk, spec.dram_min_req, spec.dram_align)
    ))
    && ((op.direction == NOC_DIR_READ && op.used_after && spec.require_global_landed)
        ==> spec_read_guard_matches_noc(op.noc_id, op.guard_kind))
    && ((spec.enforce_dual_noc_dram && spec_noc_is_dram(op) && op.direction == NOC_DIR_READ)
        ==> op.noc_id == 0)
    && ((spec.enforce_dual_noc_dram && spec_noc_is_dram(op) && op.direction == NOC_DIR_WRITE)
        ==> op.noc_id == 1)
    && ((op.direction == NOC_DIR_MCAST && spec.forbid_unacked_linked_mcast)
        ==> (!op.linked_mcast && op.acked_mcast))
    && (spec.require_bounded_waits ==> op.bounded_wait)
}

pub open spec fn spec_noc_safe(spec: TargetSpecCore, ops: Seq<NocOp>) -> bool {
    forall|i: int| 0 <= i < ops.len() ==> #[trigger] spec_noc_op_safe(spec, ops[i])
}

pub open spec fn spec_trisc_step_safe(spec: TargetSpecCore, st: TriscStep) -> bool {
    (spec.require_trisc_equal_trips ==> (st.t0_trips == st.t1_trips && st.t1_trips == st.t2_trips))
    && (spec.require_single_cb_producer ==> st.single_cb_producer)
    && (spec.require_bounded_waits ==> st.bounded_wait)
}

pub open spec fn spec_trisc_safe(spec: TargetSpecCore, steps: Seq<TriscStep>) -> bool {
    forall|i: int| 0 <= i < steps.len() ==> #[trigger] spec_trisc_step_safe(spec, steps[i])
}

pub open spec fn spec_overlay_safe(spec: TargetSpecCore, ov: OverlayOp) -> bool {
    ov.size_bytes > 0
    && (spec.require_overlay_icache ==> ov.icache_invalidated)
}

pub open spec fn spec_overlays_safe(spec: TargetSpecCore, ovs: Seq<OverlayOp>) -> bool {
    forall|i: int| 0 <= i < ovs.len() ==> #[trigger] spec_overlay_safe(spec, ovs[i])
}

pub open spec fn spec_barriers_strictly_increasing(seqs: Seq<u64>) -> bool {
    (forall|i: int| 0 <= i < seqs.len() ==> seqs[i] > 0)
    && (forall|i: int, j: int| 0 <= i < j < seqs.len() ==> seqs[i] < seqs[j])
}

pub open spec fn spec_span_sum(spans: Seq<ShardSpan>, upto: int) -> int
    decreases upto
{
    if upto <= 0 {
        0
    } else {
        spec_span_sum(spans, upto - 1) + (spans[upto - 1].strip_count as int)
    }
}

pub open spec fn spec_shards_exact_partition(expected: u64, spans: Seq<ShardSpan>) -> bool {
    (forall|i: int|
        0 <= i < spans.len() && spans[i].strip_count > 0
        ==> spans[i].strip_start as int == spec_span_sum(spans, i))
    && spec_span_sum(spans, spans.len() as int) == expected as int
}

// =============================================================================
// Modular Arithmetic & Sweep-Line Equivalence Lemmas (Zero Axioms)
// =============================================================================

pub proof fn lemma_mod_add_zero(a: int, b: int, m: int)
    requires
        m > 0,
        a % m == 0,
        b % m == 0,
    ensures
        (a + b) % m == 0,
{
    vstd::arithmetic::div_mod::lemma_add_mod_noop(a, b, m);
    vstd::arithmetic::div_mod::lemma_small_mod(0, m as nat);
}

pub proof fn lemma_mod_sub_zero(a: int, b: int, m: int)
    requires
        m > 0,
        a % m == 0,
        b % m == 0,
    ensures
        (a - b) % m == 0,
{
    vstd::arithmetic::div_mod::lemma_sub_mod_noop(a, b, m);
    vstd::arithmetic::div_mod::lemma_small_mod(0, m as nat);
}

pub proof fn lemma_mul_mod_zero(k: nat, s: int, m: int)
    requires
        m > 0,
        s % m == 0,
    ensures
        ((k as int) * s) % m == 0,
    decreases k,
{
    if k == 0 {
        assert((0int * s) % m == 0) by (nonlinear_arith) requires m > 0;
    } else {
        lemma_mul_mod_zero((k - 1) as nat, s, m);
        assert((k as int) * s == ((k - 1) as int) * s + s) by (nonlinear_arith);
        lemma_mod_add_zero(((k - 1) as int) * s, s, m);
    }
}

/// Exact Soundness & Completeness Theorem for Sweep-Line Disjointness:
/// When `regs` is sorted by `addr`, the active-window sweep condition is logically
/// equivalent (<==>) to the full O(R^2) pairwise specification `spec_regions_safe`.
pub proof fn thm_sweep_line_sound_and_complete(spec: TargetSpecCore, regs: Seq<Region>)
    requires
        spec_regions_sorted_by_addr(regs),
    ensures
        spec_sweep_active_safe(spec, regs) <==> spec_regions_safe(spec, regs),
{
    if spec_sweep_active_safe(spec, regs) {
        assert forall|i: int, j: int|
            0 <= i < regs.len() && 0 <= j < regs.len() && i != j
            && spec_lifetimes_overlap(regs[i], regs[j])
            implies spec_ranges_disjoint(
                regs[i].addr as int,
                (regs[i].addr as int) + (regs[i].size as int),
                regs[j].addr as int,
                (regs[j].addr as int) + (regs[j].size as int),
            )
        by {
            if i < j {
                if (regs[j].addr as int) < (regs[i].addr as int) + (regs[i].size as int) {
                    assert(!spec_lifetimes_overlap(regs[i], regs[j]));
                }
            } else {
                assert(spec_lifetimes_overlap(regs[j], regs[i]));
                if (regs[i].addr as int) < (regs[j].addr as int) + (regs[j].size as int) {
                    assert(!spec_lifetimes_overlap(regs[j], regs[i]));
                }
            }
        };
    }
    if spec_regions_safe(spec, regs) {
        assert forall|i: int, j: int|
            0 <= i < j < regs.len()
            && (regs[j].addr as int) < (regs[i].addr as int) + (regs[i].size as int)
            implies !spec_lifetimes_overlap(regs[i], regs[j])
        by {
            assert(spec_region_safe(spec, regs[j]));
            assert(regs[i].addr <= regs[j].addr);
            assert(regs[j].size > 0);
            assert((regs[i].addr as int) < (regs[j].addr as int) + (regs[j].size as int));
            if spec_lifetimes_overlap(regs[i], regs[j]) {
                assert(spec_ranges_disjoint(
                    regs[i].addr as int,
                    (regs[i].addr as int) + (regs[i].size as int),
                    regs[j].addr as int,
                    (regs[j].addr as int) + (regs[j].size as int),
                ));
            }
        };
    }
}

/// Permutation invariance of `spec_regions_safe`: sorting indices by a bijection
/// preserves region safety in both directions.
pub proof fn thm_regions_safe_perm_equiv(
    spec: TargetSpecCore,
    regs: Seq<Region>,
    order: Seq<usize>,
    inv: Seq<int>,
)
    requires
        spec_is_perm_indices(order, inv, regs.len() as int),
    ensures
        spec_regions_safe(spec, spec_reordered_regions(regs, order)) <==> spec_regions_safe(spec, regs),
{
    let reord = spec_reordered_regions(regs, order);
    let n = regs.len() as int;
    if spec_regions_safe(spec, reord) {
        assert forall|i: int| 0 <= i < n implies #[trigger] spec_region_safe(spec, regs[i]) by {
            let p = inv[i];
            assert(0 <= p < n);
            assert(order[p] as int == i);
            assert(reord[p] == regs[i]);
            assert(spec_region_safe(spec, reord[p]));
        };
        assert forall|i: int, j: int|
            0 <= i < n && 0 <= j < n && i != j && spec_lifetimes_overlap(regs[i], regs[j])
            implies spec_ranges_disjoint(
                regs[i].addr as int,
                (regs[i].addr as int) + (regs[i].size as int),
                regs[j].addr as int,
                (regs[j].addr as int) + (regs[j].size as int),
            )
        by {
            let pi = inv[i];
            let pj = inv[j];
            assert(0 <= pi < n && order[pi] as int == i);
            assert(0 <= pj < n && order[pj] as int == j);
            assert(pi != pj);
            assert(reord[pi] == regs[i] && reord[pj] == regs[j]);
        };
    }
    if spec_regions_safe(spec, regs) {
        assert forall|p: int| 0 <= p < n implies #[trigger] spec_region_safe(spec, reord[p]) by {
            let i = order[p] as int;
            assert(0 <= i < n);
            assert(reord[p] == regs[i]);
            assert(spec_region_safe(spec, regs[i]));
        };
        assert forall|p: int, q: int|
            0 <= p < n && 0 <= q < n && p != q && spec_lifetimes_overlap(reord[p], reord[q])
            implies spec_ranges_disjoint(
                reord[p].addr as int,
                (reord[p].addr as int) + (reord[p].size as int),
                reord[q].addr as int,
                (reord[q].addr as int) + (reord[q].size as int),
            )
        by {
            let i = order[p] as int;
            let j = order[q] as int;
            assert(0 <= i < n && inv[i] == p);
            assert(0 <= j < n && inv[j] == q);
            assert(i != j);
            assert(reord[p] == regs[i] && reord[q] == regs[j]);
        };
    }
}

// =============================================================================
// Verified executable functions matching src/kernel.rs with formal soundness postconditions.
// =============================================================================

pub fn ranges_overlap(a0: u64, a1: u64, b0: u64, b1: u64) -> (res: bool)
    ensures
        res == spec_ranges_overlap(a0 as int, a1 as int, b0 as int, b1 as int),
        !res == spec_ranges_disjoint(a0 as int, a1 as int, b0 as int, b1 as int),
{
    a0 < b1 && b0 < a1
}

pub fn lifetimes_overlap(a: &Region, b: &Region) -> (res: bool)
    ensures
        res == spec_lifetimes_overlap(*a, *b),
{
    if a.persistent || b.persistent {
        return true;
    }
    !(a.life_end < b.life_start || b.life_end < a.life_start)
}

pub fn check_l1_frame_valid(frame: &L1Frame, spec: &TargetSpecCore) -> (res: bool)
    ensures
        res == spec_l1_frame_valid(*frame, *spec),
{
    if spec.l1_align == 0 || spec.arc_lo > spec.arc_hi {
        return false;
    }
    if !(spec.arc_hi < frame.fw_end
        && frame.fw_end <= frame.arena_base
        && frame.arena_base < frame.arena_end
        && frame.arena_end <= frame.trisc_base
        && frame.trisc_base < frame.l1_end
        && frame.l1_end <= spec.l1_bytes)
    {
        return false;
    }
    (frame.fw_end % spec.l1_align) == 0
        && (frame.arena_base % spec.l1_align) == 0
        && (frame.arena_end % spec.l1_align) == 0
        && (frame.trisc_base % spec.l1_align) == 0
        && (frame.l1_end % spec.l1_align) == 0
}

pub fn region_safe(spec: &TargetSpecCore, r: &Region) -> (res: bool)
    ensures
        res == spec_region_safe(*spec, *r),
{
    if r.size == 0 || spec.l1_align == 0 {
        return false;
    }
    let end = match r.addr.checked_add(r.size) {
        Some(e) => e,
        None => return false,
    };
    if end > spec.l1_bytes {
        return false;
    }
    if (r.addr % spec.l1_align) != 0 || (r.size % spec.l1_align) != 0 {
        return false;
    }
    if !r.is_firmware && ranges_overlap(r.addr, end, spec.arc_lo, spec.arc_hi) {
        return false;
    }
    true
}

pub fn check_regions_safe(spec: &TargetSpecCore, regions: &[Region]) -> (res: bool)
    ensures
        res ==> spec_regions_safe(*spec, regions@),
{
    let n = regions.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == regions@.len(),
            forall|p: int| 0 <= p < i ==> #[trigger] spec_region_safe(*spec, regions@[p]),
            forall|p: int, q: int|
                0 <= p < i && p < q < n && spec_lifetimes_overlap(regions@[p], regions@[q])
                ==> spec_ranges_disjoint(
                    regions@[p].addr as int,
                    (regions@[p].addr as int) + (regions@[p].size as int),
                    regions@[q].addr as int,
                    (regions@[q].addr as int) + (regions@[q].size as int),
                ),
        decreases n - i,
    {
        if !region_safe(spec, &regions[i]) {
            return false;
        }
        let a = &regions[i];
        let a_end = match a.addr.checked_add(a.size) {
            Some(e) => e,
            None => return false,
        };
        let mut j: usize = i + 1;
        while j < n
            invariant
                i < j <= n,
                n == regions@.len(),
                spec_region_safe(*spec, regions@[i as int]),
                a == &regions@[i as int],
                a_end as int == (a.addr as int) + (a.size as int),
                forall|q: int|
                    (i as int) < q < (j as int) && spec_lifetimes_overlap(regions@[i as int], regions@[q])
                    ==> spec_ranges_disjoint(
                        regions@[i as int].addr as int,
                        (regions@[i as int].addr as int) + (regions@[i as int].size as int),
                        regions@[q].addr as int,
                        (regions@[q].addr as int) + (regions@[q].size as int),
                    ),
            decreases n - j,
        {
            let b = &regions[j];
            let b_end = match b.addr.checked_add(b.size) {
                Some(e) => e,
                None => return false,
            };
            if lifetimes_overlap(a, b) && ranges_overlap(a.addr, a_end, b.addr, b_end) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        assert forall|p: int, q: int|
            0 <= p < n && 0 <= q < n && p != q && spec_lifetimes_overlap(regions@[p], regions@[q])
            implies spec_ranges_disjoint(
                regions@[p].addr as int,
                (regions@[p].addr as int) + (regions@[p].size as int),
                regions@[q].addr as int,
                (regions@[q].addr as int) + (regions@[q].size as int),
            )
        by {
            if p < q {
            } else {
                assert(spec_lifetimes_overlap(regions@[q], regions@[p]));
            }
        };
    }
    true
}

/// Verified index sort by `regions[idx].addr` preserving permutation bijection `(order, inv)`.
pub fn sort_region_indices_verified(regions: &[Region]) -> (out: (Vec<usize>, Ghost<Seq<int>>))
    ensures
        spec_is_perm_indices(out.0@, out.1@, regions@.len() as int),
        spec_regions_sorted_by_addr(spec_reordered_regions(regions@, out.0@)),
{
    let n = regions.len();
    let mut order: Vec<usize> = Vec::new();
    let ghost mut inv: Seq<int> = Seq::empty();
    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n == regions@.len(),
            order@.len() == k,
            inv.len() == k,
            forall|p: int| 0 <= p < k ==> (#[trigger] order@[p] as int) == p && inv[p] == p,
        decreases n - k,
    {
        order.push(k);
        proof {
            inv = inv.push(k as int);
        }
        k += 1;
    }
    proof {
        assert forall|p: int| 0 <= p < n implies 0 <= (#[trigger] order@[p] as int) < n && inv[order@[p] as int] == p by {
            assert(order@[p] as int == p);
        };
        assert forall|p: int| 0 <= p < n implies 0 <= #[trigger] inv[p] < n && (order@[inv[p]] as int) == p by {
            assert(order@[p] as int == p);
        };
    }

    let mut i: usize = 1;
    while i < n
        invariant
            n == regions@.len(),
            n == 0 ==> i == 1,
            n > 0 ==> 1 <= i <= n,
            spec_is_perm_indices(order@, inv, n as int),
            forall|p: int, q: int| 0 <= p < q < i && q < n ==> regions@[order@[p] as int].addr <= regions@[order@[q] as int].addr,
        decreases n - i,
    {
        let mut j: usize = i;
        while j > 0 && regions[order[j - 1]].addr > regions[order[j]].addr
            invariant
                1 <= i < n,
                n == regions@.len(),
                0 <= j <= i,
                spec_is_perm_indices(order@, inv, n as int),
                forall|p: int, q: int|
                    0 <= p < q <= i && p != j && q != j
                    ==> regions@[order@[p] as int].addr <= regions@[order@[q] as int].addr,
                forall|q: int|
                    j < q <= i
                    ==> regions@[order@[j as int] as int].addr <= regions@[order@[q] as int].addr,
            decreases j,
        {
            let a_idx = order[j - 1];
            let b_idx = order[j];
            proof {
                assert(0 <= (a_idx as int) < n && inv[a_idx as int] == (j - 1) as int);
                assert(0 <= (b_idx as int) < n && inv[b_idx as int] == j as int);
                assert(a_idx != b_idx);
            }
            order.set(j - 1, b_idx);
            order.set(j, a_idx);
            proof {
                inv = inv.update(b_idx as int, (j - 1) as int).update(a_idx as int, j as int);
            }
            j -= 1;
        }
        i += 1;
    }

    proof {
        let reord = spec_reordered_regions(regions@, order@);
        assert forall|p: int, q: int| 0 <= p < q < reord.len() implies reord[p].addr <= reord[q].addr by {
            assert(reord[p] == regions@[order@[p] as int]);
            assert(reord[q] == regions@[order@[q] as int]);
        };
    }
    (order, Ghost(inv))
}

/// Verified sweep-line active-interval check over sorted indices with early `break`.
pub fn check_regions_sweep_sorted_indices(
    spec: &TargetSpecCore,
    regions: &[Region],
    order: &[usize],
    inv: Ghost<Seq<int>>,
) -> (res: bool)
    requires
        spec_is_perm_indices(order@, inv@, regions@.len() as int),
        spec_regions_sorted_by_addr(spec_reordered_regions(regions@, order@)),
        forall|k: int| 0 <= k < regions@.len() ==> #[trigger] spec_region_safe(*spec, regions@[k]),
    ensures
        res == spec_regions_safe(*spec, regions@),
{
    let n = order.len();
    let ghost reord = spec_reordered_regions(regions@, order@);
    proof {
        assert forall|p: int| 0 <= p < n implies #[trigger] spec_region_safe(*spec, reord[p]) by {
            let idx = order@[p] as int;
            assert(0 <= idx < regions@.len());
            assert(reord[p] == regions@[idx]);
        };
    }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == order@.len(),
            n == regions@.len(),
            reord == spec_reordered_regions(regions@, order@),
            spec_is_perm_indices(order@, inv@, n as int),
            spec_regions_sorted_by_addr(reord),
            forall|p: int| 0 <= p < n ==> #[trigger] spec_region_safe(*spec, reord[p]),
            forall|p: int, q: int|
                0 <= p < i && p < q < n
                && (reord[q].addr as int) < (reord[p].addr as int) + (reord[p].size as int)
                ==> !spec_lifetimes_overlap(reord[p], reord[q]),
        decreases n - i,
    {
        let a = &regions[order[i]];
        let a_end = match a.addr.checked_add(a.size) {
            Some(e) => e,
            None => {
                proof {
                    assert(spec_region_safe(*spec, reord[i as int]));
                }
                return false;
            }
        };
        let mut j: usize = i + 1;
        while j < n
            invariant
                i < j <= n,
                n == order@.len(),
                n == regions@.len(),
                reord == spec_reordered_regions(regions@, order@),
                spec_is_perm_indices(order@, inv@, n as int),
                spec_regions_sorted_by_addr(reord),
                *a == reord[i as int],
                a_end as int == (reord[i as int].addr as int) + (reord[i as int].size as int),
                forall|p: int| 0 <= p < n ==> #[trigger] spec_region_safe(*spec, reord[p]),
                forall|q: int|
                    (i as int) < q < (j as int)
                    && (reord[q].addr as int) < (reord[i as int].addr as int) + (reord[i as int].size as int)
                    ==> !spec_lifetimes_overlap(reord[i as int], reord[q]),
            decreases n - j,
        {
            let b = &regions[order[j]];
            if b.addr >= a_end {
                proof {
                    assert forall|q: int|
                        (j as int) <= q < n
                        implies (reord[q].addr as int) >= (reord[i as int].addr as int) + (reord[i as int].size as int)
                    by {
                        if q > j as int {
                            assert(reord[j as int].addr <= reord[q].addr);
                        }
                    };
                }
                j = n;
            } else {
                if lifetimes_overlap(a, b) {
                    proof {
                        assert(reord[j as int] == *b);
                        assert(!spec_sweep_active_safe(*spec, reord));
                        thm_sweep_line_sound_and_complete(*spec, reord);
                        thm_regions_safe_perm_equiv(*spec, regions@, order@, inv@);
                    }
                    return false;
                }
                j += 1;
            }
        }
        i += 1;
    }
    proof {
        assert(spec_sweep_active_safe(*spec, reord));
        thm_sweep_line_sound_and_complete(*spec, reord);
        thm_regions_safe_perm_equiv(*spec, regions@, order@, inv@);
    }
    true
}

/// Verified end-to-end sweep-line region checker: exact biconditional equivalence
/// with `spec_regions_safe(*spec, regions@)` for arbitrary unbounded slices.
pub fn check_regions_sweep_safe(regions: &[Region], spec: &TargetSpecCore) -> (res: bool)
    ensures
        res == spec_regions_safe(*spec, regions@),
{
    let n = regions.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == regions@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_region_safe(*spec, regions@[k]),
        decreases n - i,
    {
        if !region_safe(spec, &regions[i]) {
            return false;
        }
        i += 1;
    }
    let (order, inv) = sort_region_indices_verified(regions);
    check_regions_sweep_sorted_indices(spec, regions, order.as_slice(), inv)
}

pub fn stage_cap_is_direct_write(cap: u8) -> (res: bool)
    ensures
        res == spec_stage_cap_is_direct_write(cap),
{
    cap == CAP_WO || cap == CAP_APPEND_SLICE
}

pub fn stage_cap_single_safe(c: &StageCap) -> (res: bool)
    ensures
        res == spec_stage_cap_single_safe(*c),
{
    if c.cap > CAP_PING_PONG {
        return false;
    }
    let end = match c.slice_offset.checked_add(c.slice_len) {
        Some(e) => e,
        None => return false,
    };
    if end > c.slot_capacity {
        return false;
    }
    if c.cap == CAP_NONE && c.slice_len != 0 {
        return false;
    }
    if c.cap == CAP_PING_PONG {
        if c.slice_len == 0 {
            return false;
        }
        let two_len = match c.slice_len.checked_mul(2) {
            Some(v) => v,
            None => return false,
        };
        if c.slot_capacity < two_len {
            return false;
        }
    }
    true
}

pub fn check_stage_contracts_safe(caps: &[StageCap]) -> (res: bool)
    ensures
        res == spec_stage_contracts_safe(caps@),
{
    let n = caps.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == caps@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_stage_cap_single_safe(caps@[k]),
        decreases n - i,
    {
        if !stage_cap_single_safe(&caps[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == caps@.len(),
            forall|k: int| 0 <= k < n ==> #[trigger] spec_stage_cap_single_safe(caps@[k]),
            forall|p: int, q: int|
                0 <= p < i && p < q < n && caps@[p].slot_id == caps@[q].slot_id
                ==> (
                    (spec_stage_cap_is_direct_write(caps@[p].cap) && spec_stage_cap_is_direct_write(caps@[q].cap)
                        ==> spec_ranges_disjoint(
                            caps@[p].slice_offset as int,
                            (caps@[p].slice_offset as int) + (caps@[p].slice_len as int),
                            caps@[q].slice_offset as int,
                            (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                        ))
                    && (caps@[p].cap == CAP_PING_PONG && spec_stage_cap_is_direct_write(caps@[q].cap)
                        ==> spec_ranges_disjoint(
                            0,
                            2 * (caps@[p].slice_len as int),
                            caps@[q].slice_offset as int,
                            (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                        ))
                    && (spec_stage_cap_is_direct_write(caps@[p].cap) && caps@[q].cap == CAP_PING_PONG
                        ==> spec_ranges_disjoint(
                            caps@[p].slice_offset as int,
                            (caps@[p].slice_offset as int) + (caps@[p].slice_len as int),
                            0,
                            2 * (caps@[q].slice_len as int),
                        ))
                ),
        decreases n - i,
    {
        let a = &caps[i];
        proof {
            assert(spec_stage_cap_single_safe(caps@[i as int]));
        }
        let a_end = match a.slice_offset.checked_add(a.slice_len) {
            Some(e) => e,
            None => return false,
        };
        let mut j: usize = i + 1;
        while j < n
            invariant
                i < j <= n,
                n == caps@.len(),
                *a == caps@[i as int],
                a_end as int == (a.slice_offset as int) + (a.slice_len as int),
                forall|k: int| 0 <= k < n ==> #[trigger] spec_stage_cap_single_safe(caps@[k]),
                forall|q: int|
                    (i as int) < q < (j as int) && caps@[i as int].slot_id == caps@[q].slot_id
                    ==> (
                        (spec_stage_cap_is_direct_write(caps@[i as int].cap) && spec_stage_cap_is_direct_write(caps@[q].cap)
                            ==> spec_ranges_disjoint(
                                caps@[i as int].slice_offset as int,
                                (caps@[i as int].slice_offset as int) + (caps@[i as int].slice_len as int),
                                caps@[q].slice_offset as int,
                                (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                            ))
                        && (caps@[i as int].cap == CAP_PING_PONG && spec_stage_cap_is_direct_write(caps@[q].cap)
                            ==> spec_ranges_disjoint(
                                0,
                                2 * (caps@[i as int].slice_len as int),
                                caps@[q].slice_offset as int,
                                (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                            ))
                        && (spec_stage_cap_is_direct_write(caps@[i as int].cap) && caps@[q].cap == CAP_PING_PONG
                            ==> spec_ranges_disjoint(
                                caps@[i as int].slice_offset as int,
                                (caps@[i as int].slice_offset as int) + (caps@[i as int].slice_len as int),
                                0,
                                2 * (caps@[q].slice_len as int),
                            ))
                    ),
            decreases n - j,
        {
            let b = &caps[j];
            if a.slot_id == b.slot_id {
                proof {
                    assert(spec_stage_cap_single_safe(caps@[i as int]));
                    assert(spec_stage_cap_single_safe(caps@[j as int]));
                }
                let b_end = match b.slice_offset.checked_add(b.slice_len) {
                    Some(e) => e,
                    None => return false,
                };
                if stage_cap_is_direct_write(a.cap) && stage_cap_is_direct_write(b.cap) {
                    if ranges_overlap(a.slice_offset, a_end, b.slice_offset, b_end) {
                        return false;
                    }
                } else if a.cap == CAP_PING_PONG && stage_cap_is_direct_write(b.cap) {
                    let a_pp_end = match a.slice_len.checked_mul(2) {
                        Some(v) => v,
                        None => return false,
                    };
                    if ranges_overlap(0, a_pp_end, b.slice_offset, b_end) {
                        return false;
                    }
                } else if stage_cap_is_direct_write(a.cap) && b.cap == CAP_PING_PONG {
                    let b_pp_end = match b.slice_len.checked_mul(2) {
                        Some(v) => v,
                        None => return false,
                    };
                    if ranges_overlap(a.slice_offset, a_end, 0, b_pp_end) {
                        return false;
                    }
                }
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        assert forall|p: int, q: int|
            0 <= p < n && 0 <= q < n && p != q && caps@[p].slot_id == caps@[q].slot_id
            implies (
                (spec_stage_cap_is_direct_write(caps@[p].cap) && spec_stage_cap_is_direct_write(caps@[q].cap)
                    ==> spec_ranges_disjoint(
                        caps@[p].slice_offset as int,
                        (caps@[p].slice_offset as int) + (caps@[p].slice_len as int),
                        caps@[q].slice_offset as int,
                        (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                    ))
                && (caps@[p].cap == CAP_PING_PONG && spec_stage_cap_is_direct_write(caps@[q].cap)
                    ==> spec_ranges_disjoint(
                        0,
                        2 * (caps@[p].slice_len as int),
                        caps@[q].slice_offset as int,
                        (caps@[q].slice_offset as int) + (caps@[q].slice_len as int),
                    ))
                && (spec_stage_cap_is_direct_write(caps@[p].cap) && caps@[q].cap == CAP_PING_PONG
                    ==> spec_ranges_disjoint(
                        caps@[p].slice_offset as int,
                        (caps@[p].slice_offset as int) + (caps@[p].slice_len as int),
                        0,
                        2 * (caps@[q].slice_len as int),
                    ))
            )
        by {
            if p < q {
            } else {
                // Symmetric lookup for q < p.
                assert(0 <= q < n && q < p < n && caps@[q].slot_id == caps@[p].slot_id);
            }
        };
    }
    true
}

pub fn check_static_loop_safe(lp: &StaticLoopSpec) -> (res: bool)
    ensures
        res == spec_static_loop_safe(*lp),
{
    if lp.trip_count == 0
        || lp.step_bytes == 0
        || lp.barrier_seq_delta == 0
        || lp.l1_align_bytes == 0
        || lp.barrier_seq_start == 0
    {
        return false;
    }
    if (lp.base_offset % lp.l1_align_bytes) != 0 || (lp.step_bytes % lp.l1_align_bytes) != 0 {
        return false;
    }
    if lp.ping_pong {
        let two_step = match lp.step_bytes.checked_mul(2) {
            Some(v) => v,
            None => return false,
        };
        let pp_end = match lp.base_offset.checked_add(two_step) {
            Some(v) => v,
            None => return false,
        };
        if pp_end > lp.slot_capacity {
            return false;
        }
    } else {
        if (lp.step_stride % lp.l1_align_bytes) != 0 {
            return false;
        }
        if lp.step_stride > 0 && lp.step_bytes > lp.step_stride {
            return false;
        }
        let last_span = match (lp.trip_count - 1).checked_mul(lp.step_stride) {
            Some(v) => v,
            None => return false,
        };
        let last_off = match lp.base_offset.checked_add(last_span) {
            Some(v) => v,
            None => return false,
        };
        let last_end = match last_off.checked_add(lp.step_bytes) {
            Some(v) => v,
            None => return false,
        };
        if last_end > lp.slot_capacity {
            return false;
        }
    }
    let total_bar = match lp.trip_count.checked_mul(lp.barrier_seq_delta) {
        Some(v) => v,
        None => return false,
    };
    if lp.barrier_seq_start.checked_add(total_bar).is_none() {
        return false;
    }
    true
}

pub fn check_static_loops_safe(loops: &[StaticLoopSpec]) -> (res: bool)
    ensures
        res == spec_static_loops_safe(loops@),
{
    let mut i: usize = 0;
    while i < loops.len()
        invariant
            0 <= i <= loops@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_static_loop_safe(loops@[k]),
        decreases loops@.len() - i,
    {
        if !check_static_loop_safe(&loops[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn dram_tail_safe_chunk(rest: u64, max_bulk: u64, min_req: u64) -> (res: u64)
    requires
        max_bulk >= min_req,
    ensures
        res as int == spec_dram_tail_safe_chunk(rest as int, max_bulk as int, min_req as int),
{
    if rest <= max_bulk {
        rest
    } else if rest - max_bulk < min_req {
        max_bulk - min_req
    } else {
        max_bulk
    }
}

pub fn check_dram_bulk_chunks_safe(size: u64, max_bulk: u64, min_req: u64, align: u64) -> (res: bool)
    ensures
        res == spec_dram_bulk_chunks_safe(size, max_bulk, min_req, align),
{
    if align == 0 || min_req == 0 {
        return false;
    }
    let two_min = match min_req.checked_mul(2) {
        Some(v) => v,
        None => return false,
    };
    size >= min_req
        && (size % align) == 0
        && max_bulk >= two_min
        && (max_bulk % align) == 0
        && (min_req % align) == 0
}

pub fn noc_op_safe(spec: &TargetSpecCore, op: &NocOp) -> (res: bool)
    ensures
        res == spec_noc_op_safe(*spec, *op),
{
    if op.size_bytes == 0 || op.noc_id > 1 {
        return false;
    }
    let is_dram = op.is_dram_src || op.is_dram_dst;
    if is_dram {
        if op.size_bytes < spec.dram_min_req {
            return false;
        }
        if !check_dram_bulk_chunks_safe(op.size_bytes, spec.dram_max_bulk, spec.dram_min_req, spec.dram_align) {
            return false;
        }
    }
    if op.direction == NOC_DIR_READ && op.used_after && spec.require_global_landed {
        let guard_ok = if op.noc_id == 0 {
            op.guard_kind == GUARD_GLOBAL_LANDED || op.guard_kind == GUARD_GLOBAL_LANDED_NOC0
        } else {
            op.guard_kind == GUARD_GLOBAL_LANDED || op.guard_kind == GUARD_GLOBAL_LANDED_NOC1
        };
        if !guard_ok {
            return false;
        }
    }
    if spec.enforce_dual_noc_dram && is_dram {
        if op.direction == NOC_DIR_READ && op.noc_id != 0 {
            return false;
        }
        if op.direction == NOC_DIR_WRITE && op.noc_id != 1 {
            return false;
        }
    }
    if op.direction == NOC_DIR_MCAST && spec.forbid_unacked_linked_mcast {
        if op.linked_mcast || !op.acked_mcast {
            return false;
        }
    }
    if spec.require_bounded_waits && !op.bounded_wait {
        return false;
    }
    true
}

pub fn check_noc_safe(spec: &TargetSpecCore, ops: &[NocOp]) -> (res: bool)
    ensures
        res == spec_noc_safe(*spec, ops@),
{
    let mut i: usize = 0;
    while i < ops.len()
        invariant
            0 <= i <= ops@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_noc_op_safe(*spec, ops@[k]),
        decreases ops@.len() - i,
    {
        if !noc_op_safe(spec, &ops[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn trisc_step_safe(spec: &TargetSpecCore, st: &TriscStep) -> (res: bool)
    ensures
        res == spec_trisc_step_safe(*spec, *st),
{
    if spec.require_trisc_equal_trips && !(st.t0_trips == st.t1_trips && st.t1_trips == st.t2_trips) {
        return false;
    }
    if spec.require_single_cb_producer && !st.single_cb_producer {
        return false;
    }
    if spec.require_bounded_waits && !st.bounded_wait {
        return false;
    }
    true
}

pub fn check_trisc_safe(spec: &TargetSpecCore, steps: &[TriscStep]) -> (res: bool)
    ensures
        res == spec_trisc_safe(*spec, steps@),
{
    let mut i: usize = 0;
    while i < steps.len()
        invariant
            0 <= i <= steps@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_trisc_step_safe(*spec, steps@[k]),
        decreases steps@.len() - i,
    {
        if !trisc_step_safe(spec, &steps[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn overlay_op_safe(spec: &TargetSpecCore, ov: &OverlayOp) -> (res: bool)
    ensures
        res == spec_overlay_safe(*spec, *ov),
{
    if ov.size_bytes == 0 {
        return false;
    }
    if spec.require_overlay_icache && !ov.icache_invalidated {
        return false;
    }
    true
}

pub fn check_overlays_safe(spec: &TargetSpecCore, ovs: &[OverlayOp]) -> (res: bool)
    ensures
        res == spec_overlays_safe(*spec, ovs@),
{
    let mut i: usize = 0;
    while i < ovs.len()
        invariant
            0 <= i <= ovs@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_overlay_safe(*spec, ovs@[k]),
        decreases ovs@.len() - i,
    {
        if !overlay_op_safe(spec, &ovs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_barriers_monotonic(seq_ids: &[u64]) -> (res: bool)
    ensures
        res == spec_barriers_strictly_increasing(seq_ids@),
{
    let mut prev: u64 = 0;
    let mut i: usize = 0;
    while i < seq_ids.len()
        invariant
            0 <= i <= seq_ids@.len(),
            i == 0 ==> prev == 0,
            i > 0 ==> prev == seq_ids@[i - 1],
            forall|k: int| 0 <= k < i ==> seq_ids@[k] > 0,
            forall|a: int, b: int| 0 <= a < b < i ==> seq_ids@[a] < seq_ids@[b],
        decreases seq_ids@.len() - i,
    {
        if seq_ids[i] <= prev {
            return false;
        }
        prev = seq_ids[i];
        i += 1;
    }
    true
}

pub fn check_shards_cover_sorted(expected_strips: u64, sorted_shards: &[ShardSpan]) -> (res: bool)
    ensures
        res ==> spec_shards_exact_partition(expected_strips, sorted_shards@),
{
    let mut cursor: u64 = 0;
    let mut i: usize = 0;
    while i < sorted_shards.len()
        invariant
            0 <= i <= sorted_shards@.len(),
            cursor as int == spec_span_sum(sorted_shards@, i as int),
            forall|k: int|
                0 <= k < i && sorted_shards@[k].strip_count > 0
                ==> sorted_shards@[k].strip_start as int == spec_span_sum(sorted_shards@, k),
        decreases sorted_shards@.len() - i,
    {
        let sh = &sorted_shards[i];
        if sh.strip_count > 0 {
            if sh.strip_start != cursor {
                return false;
            }
            cursor = match cursor.checked_add(sh.strip_count) {
                Some(c) => c,
                None => return false,
            };
        }
        i += 1;
    }
    cursor == expected_strips
}

pub fn verify_core_schedule(
    spec: &TargetSpecCore,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    overlays: &[OverlayOp],
    barrier_seqs: &[u64],
) -> (res: bool)
    ensures
        res ==> (
            batch_size == 1
            && 1 <= active_tiles <= spec.usable_tiles
            && spec_regions_safe(*spec, regions@)
            && spec_noc_safe(*spec, noc_ops@)
            && spec_trisc_safe(*spec, trisc_steps@)
            && spec_overlays_safe(*spec, overlays@)
            && spec_barriers_strictly_increasing(barrier_seqs@)
        ),
{
    if batch_size != 1 {
        return false;
    }
    if active_tiles == 0 || active_tiles > spec.usable_tiles {
        return false;
    }
    if !check_regions_sweep_safe(regions, spec) {
        return false;
    }
    if !check_noc_safe(spec, noc_ops) {
        return false;
    }
    if !check_trisc_safe(spec, trisc_steps) {
        return false;
    }
    if !check_overlays_safe(spec, overlays) {
        return false;
    }
    if !check_barriers_monotonic(barrier_seqs) {
        return false;
    }
    true
}

pub fn verify_core_schedule_v2(
    spec: &TargetSpecCore,
    frame: &L1Frame,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    stage_caps: &[StageCap],
    static_loops: &[StaticLoopSpec],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    overlays: &[OverlayOp],
    barrier_seqs: &[u64],
) -> (res: bool)
    ensures
        res ==> (
            spec_l1_frame_valid(*frame, *spec)
            && batch_size == 1
            && 1 <= active_tiles <= spec.usable_tiles
            && spec_regions_safe(*spec, regions@)
            && spec_stage_contracts_safe(stage_caps@)
            && spec_static_loops_safe(static_loops@)
            && spec_noc_safe(*spec, noc_ops@)
            && spec_trisc_safe(*spec, trisc_steps@)
            && spec_overlays_safe(*spec, overlays@)
            && spec_barriers_strictly_increasing(barrier_seqs@)
        ),
{
    if !check_l1_frame_valid(frame, spec) {
        return false;
    }
    if !check_stage_contracts_safe(stage_caps) {
        return false;
    }
    if !check_static_loops_safe(static_loops) {
        return false;
    }
    verify_core_schedule(
        spec,
        batch_size,
        active_tiles,
        regions,
        noc_ops,
        trisc_steps,
        overlays,
        barrier_seqs,
    )
}

// =============================================================================
// Universal Unbounded (∀) Blackhole p150 v0.1 + v0.2 (M1) Safety Metatheorems
// (Zero Axioms, Zero Assumes, Zero Admits)
// =============================================================================

/// Metatheorem 1: Disjointness of half-open memory intervals is symmetric.
pub proof fn thm_disjoint_sym(a0: int, a1: int, b0: int, b1: int)
    ensures
        spec_ranges_disjoint(a0, a1, b0, b1) == spec_ranges_disjoint(b0, b1, a0, a1),
{}

/// Metatheorem 2 (Blackhole Design A): Any used NoC READ guarded only by OUTSTANDING_ID is rejected.
pub proof fn thm_bh_rejects_outstanding_only_read(op: NocOp)
    requires
        op.direction == NOC_DIR_READ,
        op.used_after,
        op.guard_kind == GUARD_OUTSTANDING_ID,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 3 (Blackhole SYS-1419): Any DRAM transfer smaller than 2,048 B is rejected.
pub proof fn thm_bh_rejects_small_dram_sys1419(op: NocOp)
    requires
        spec_noc_is_dram(op),
        op.size_bytes < 2048,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 4: Any linked or unacknowledged Blackhole multicast is rejected.
pub proof fn thm_bh_rejects_linked_or_unacked_mcast(op: NocOp)
    requires
        op.direction == NOC_DIR_MCAST,
        op.linked_mcast || !op.acked_mcast,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 5: Any overlay load missing RISCV_IC_INVALIDATE is rejected on Blackhole.
pub proof fn thm_bh_rejects_uninvalidated_overlay(ov: OverlayOp)
    requires
        !ov.icache_invalidated,
    ensures
        !spec_overlay_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 6: Any TRISC0/1/2 trip-count mismatch is rejected.
pub proof fn thm_trisc_mismatch_rejected(st: TriscStep)
    requires
        st.t0_trips != st.t1_trips || st.t1_trips != st.t2_trips,
    ensures
        !spec_trisc_step_safe(spec_bh_p150(), st),
{}

/// Metatheorem 7: Any non-firmware L1 region touching ARC scratch [0x10, 0x20) is rejected.
pub proof fn thm_bh_rejects_arc_scratch_clobber(r: Region)
    requires
        !r.is_firmware,
        r.size > 0,
        spec_ranges_overlap(r.addr as int, (r.addr as int) + (r.size as int), 0x10, 0x20),
    ensures
        !spec_region_safe(spec_bh_p150(), r),
{}

/// Metatheorem 8: Strict barrier monotonicity implies total strict ordering (Kahn DAG acyclicity).
pub proof fn thm_kahn_barrier_acyclic(seqs: Seq<u64>, i: int, j: int)
    requires
        spec_barriers_strictly_increasing(seqs),
        0 <= i < j < seqs.len(),
    ensures
        seqs[i] < seqs[j] && seqs[i] != seqs[j],
{}

/// Metatheorem 9 (M1 5-Band L1Frame): Valid L1Frame guarantees all 5 bands are pairwise disjoint.
pub proof fn thm_l1_frame_valid_implies_5_bands_disjoint(frame: L1Frame, spec: TargetSpecCore)
    requires
        spec_l1_frame_valid(frame, spec),
    ensures
        spec_l1_frame_bands_disjoint(frame, spec),
{}

/// Metatheorem 10 (M1 Blackhole 5-Band Frame): Canonical Blackhole p150 5-band frame is valid.
pub proof fn thm_bh_p150_l1_frame_valid()
    ensures
        spec_l1_frame_valid(spec_bh_p150_frame(), spec_bh_p150()),
        spec_l1_frame_bands_disjoint(spec_bh_p150_frame(), spec_bh_p150()),
{}

/// Metatheorem 11 (M1 16-Byte L1 Congruence): Every accepted Blackhole L1 region is 16-byte aligned.
pub proof fn thm_bh_region_16b_congruence(r: Region)
    requires
        spec_region_safe(spec_bh_p150(), r),
    ensures
        r.addr % 16 == 0,
        r.size % 16 == 0,
{}

/// Metatheorem 12 (M1 StageContract): Safe stage contracts guarantee zero slot out-of-bounds accesses.
pub proof fn thm_stage_contracts_no_oob_writes(caps: Seq<StageCap>, i: int)
    requires
        spec_stage_contracts_safe(caps),
        0 <= i < caps.len(),
    ensures
        caps[i].cap <= CAP_PING_PONG,
        (caps[i].slice_offset as int) + (caps[i].slice_len as int) <= (caps[i].slot_capacity as int),
{
    assert(spec_stage_cap_single_safe(caps[i]));
}

/// Metatheorem 13 (M1 StageContract): Safe stage contracts guarantee zero cross-stage write aliasing.
pub proof fn thm_stage_contracts_zero_cross_stage_write_alias(caps: Seq<StageCap>, i: int, j: int)
    requires
        spec_stage_contracts_safe(caps),
        0 <= i < caps.len(),
        0 <= j < caps.len(),
        i != j,
        caps[i].slot_id == caps[j].slot_id,
        spec_stage_cap_is_direct_write(caps[i].cap),
        spec_stage_cap_is_direct_write(caps[j].cap),
    ensures
        spec_ranges_disjoint(
            caps[i].slice_offset as int,
            (caps[i].slice_offset as int) + (caps[i].slice_len as int),
            caps[j].slice_offset as int,
            (caps[j].slice_offset as int) + (caps[j].slice_len as int),
        ),
{}

/// Metatheorem 14 (M1 StageContract): CAP_PING_PONG guarantees two non-empty disjoint ping/pong halves.
pub proof fn thm_stage_contracts_ping_pong_halves_disjoint(c: StageCap)
    requires
        spec_stage_cap_single_safe(c),
        c.cap == CAP_PING_PONG,
    ensures
        c.slice_len > 0,
        2 * (c.slice_len as int) <= (c.slot_capacity as int),
        spec_ranges_disjoint(0, c.slice_len as int, c.slice_len as int, 2 * (c.slice_len as int)),
{}

/// Metatheorem 15 (M1 StageContract): CAP_NONE forbids any nonzero slice length.
pub proof fn thm_stage_contracts_none_forbids_nonzero(c: StageCap)
    requires
        c.cap == CAP_NONE,
        c.slice_len > 0,
    ensures
        !spec_stage_cap_single_safe(c),
{}

/// Inductive Step Lemma (M1 StaticLoop): Mathematical induction over k: nat proving
/// every iteration k < trip_count is in-bounds, aligned, disjoint in ping-pong banks,
/// and strictly increasing in barrier sequence ID.
pub proof fn lemma_static_loop_iter_induction(lp: StaticLoopSpec, k: nat)
    requires
        spec_static_loop_safe(lp),
        k < lp.trip_count,
    ensures
        spec_loop_iter_safe(lp, k),
        k > 0 ==> spec_loop_barrier(lp, (k - 1) as nat) < spec_loop_barrier(lp, k),
    decreases k,
{
    let align = lp.l1_align_bytes as int;
    // Barrier bounds and strict increment
    assert((k as int) * (lp.barrier_seq_delta as int) < (lp.trip_count as int) * (lp.barrier_seq_delta as int))
        by (nonlinear_arith)
        requires k < lp.trip_count, lp.barrier_seq_delta >= 1;
    if k > 0 {
        lemma_static_loop_iter_induction(lp, (k - 1) as nat);
        assert(((k - 1) as int) * (lp.barrier_seq_delta as int) + (lp.barrier_seq_delta as int)
            == (k as int) * (lp.barrier_seq_delta as int))
            by (nonlinear_arith);
    }
    if lp.ping_pong {
        let bank_rd: int = (k % 2) as int;
        let bank_wr: int = ((k + 1) % 2) as int;
        assert((bank_rd == 0 && bank_wr == 1) || (bank_rd == 1 && bank_wr == 0));
        lemma_mod_add_zero(lp.base_offset as int, lp.step_bytes as int, align);
    } else {
        assert((k as int) * (lp.step_stride as int) <= ((lp.trip_count as int) - 1) * (lp.step_stride as int))
            by (nonlinear_arith)
            requires k < lp.trip_count, lp.step_stride >= 0;
        lemma_mul_mod_zero(k, lp.step_stride as int, align);
        lemma_mod_add_zero(lp.base_offset as int, (k as int) * (lp.step_stride as int), align);
    }
}

/// Metatheorem 16 (M1 StaticLoop): Strict barrier monotonicity across arbitrary iterations k1 < k2.
pub proof fn thm_static_loop_barrier_strict_mono(lp: StaticLoopSpec, k1: nat, k2: nat)
    requires
        spec_static_loop_safe(lp),
        k1 < k2,
        k2 < lp.trip_count,
    ensures
        spec_loop_barrier(lp, k1) < spec_loop_barrier(lp, k2),
{
    assert((k1 as int) * (lp.barrier_seq_delta as int) < (k2 as int) * (lp.barrier_seq_delta as int))
        by (nonlinear_arith)
        requires k1 < k2, lp.barrier_seq_delta >= 1;
}

/// Metatheorem 17 (M1 StaticLoop): Non-aliasing append slices across arbitrary iterations k1 < k2.
pub proof fn thm_static_loop_append_non_aliasing(lp: StaticLoopSpec, k1: nat, k2: nat)
    requires
        spec_static_loop_safe(lp),
        !lp.ping_pong,
        lp.step_stride > 0,
        k1 < k2,
        k2 < lp.trip_count,
    ensures
        spec_ranges_disjoint(
            spec_loop_read_offset(lp, k1),
            spec_loop_read_offset(lp, k1) + (lp.step_bytes as int),
            spec_loop_read_offset(lp, k2),
            spec_loop_read_offset(lp, k2) + (lp.step_bytes as int),
        ),
{
    assert((k1 as int) + 1 <= (k2 as int));
    assert(((k1 as int) + 1) * (lp.step_stride as int) <= (k2 as int) * (lp.step_stride as int))
        by (nonlinear_arith)
        requires (k1 as int) + 1 <= (k2 as int), lp.step_stride > 0;
    assert((k1 as int) * (lp.step_stride as int) + (lp.step_stride as int) == ((k1 as int) + 1) * (lp.step_stride as int))
        by (nonlinear_arith);
}

/// Metatheorem 18 (M1 StaticLoop O(1) Inductive Soundness):
/// O(1) `check_static_loop_safe(lp)` implies EVERY iteration k in [0, trip_count) is safe,
/// aligned, non-aliasing, and strictly monotonic in barrier seq ID for arbitrary trip_count (e.g. 10^9).
pub proof fn thm_static_loop_inductive_soundness(lp: StaticLoopSpec)
    requires
        spec_static_loop_safe(lp),
    ensures
        spec_loop_all_iters_safe(lp),
{
    assert forall|k: nat| k < lp.trip_count implies #[trigger] spec_loop_iter_safe(lp, k) by {
        lemma_static_loop_iter_induction(lp, k);
    };
    assert forall|k1: nat, k2: nat| k1 < k2 && k2 < lp.trip_count
        implies spec_loop_barrier(lp, k1) < spec_loop_barrier(lp, k2)
    by {
        thm_static_loop_barrier_strict_mono(lp, k1, k2);
    };
    if !lp.ping_pong && lp.step_stride > 0 {
        assert forall|k1: nat, k2: nat| k1 < k2 && k2 < lp.trip_count
            implies spec_ranges_disjoint(
                spec_loop_read_offset(lp, k1),
                spec_loop_read_offset(lp, k1) + (lp.step_bytes as int),
                spec_loop_read_offset(lp, k2),
                spec_loop_read_offset(lp, k2) + (lp.step_bytes as int),
            )
        by {
            thm_static_loop_append_non_aliasing(lp, k1, k2);
        };
    }
}

/// Metatheorem 19 (M1 Dual-NoC): Invalid noc_id (> 1) is rejected on Blackhole.
pub proof fn thm_bh_rejects_invalid_noc_id(op: NocOp)
    requires
        op.noc_id > 1,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 20 (M1 Separate Design A Guards): Cross-NoC read landing guard mismatch is rejected.
pub proof fn thm_bh_rejects_wrong_noc_read_guard(op: NocOp)
    requires
        op.direction == NOC_DIR_READ,
        op.used_after,
        (op.noc_id == 0 && op.guard_kind == GUARD_GLOBAL_LANDED_NOC1)
            || (op.noc_id == 1 && op.guard_kind == GUARD_GLOBAL_LANDED_NOC0),
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 21 (M1 Dual-NoC DRAM Direction): DRAM READ on NoC 1 is rejected on Blackhole.
pub proof fn thm_bh_rejects_dram_read_on_noc1(op: NocOp)
    requires
        op.direction == NOC_DIR_READ,
        spec_noc_is_dram(op),
        op.noc_id != 0,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 22 (M1 Dual-NoC DRAM Direction): DRAM WRITE on NoC 0 is rejected on Blackhole.
pub proof fn thm_bh_rejects_dram_write_on_noc0(op: NocOp)
    requires
        op.direction == NOC_DIR_WRITE,
        spec_noc_is_dram(op),
        op.noc_id != 1,
    ensures
        !spec_noc_op_safe(spec_bh_p150(), op),
{}

/// Metatheorem 23 (M1 SYS-1419 Single-Step Tail-Safe Chunk Invariant):
/// Each chunk returned by `dram_tail_safe_chunk` satisfies min_req <= chunk <= max_bulk,
/// chunk % align == 0, and leaves remainder 0 OR (>= min_req and aligned), strictly decreasing.
pub proof fn thm_sys1419_tail_chunk_step(rest: int, max_bulk: int, min_req: int, align: int)
    requires
        align > 0,
        min_req > 0,
        rest >= min_req,
        rest % align == 0,
        max_bulk >= 2 * min_req,
        max_bulk % align == 0,
        min_req % align == 0,
    ensures
        ({
            let c = spec_dram_tail_safe_chunk(rest, max_bulk, min_req);
            let rem = rest - c;
            min_req <= c
            && c <= max_bulk
            && c <= rest
            && c % align == 0
            && rem < rest
            && (rem == 0 || (rem >= min_req && rem % align == 0))
        }),
{
    let c = spec_dram_tail_safe_chunk(rest, max_bulk, min_req);
    if rest <= max_bulk {
        assert(c == rest);
        assert(rest - c == 0);
    } else if rest - max_bulk < min_req {
        assert(c == max_bulk - min_req);
        lemma_mod_sub_zero(max_bulk, min_req, align);
        lemma_mod_sub_zero(rest, c, align);
        assert(rest - c == (rest - max_bulk) + min_req);
        assert(rest - c >= min_req);
    } else {
        assert(c == max_bulk);
        lemma_mod_sub_zero(rest, max_bulk, align);
        assert(rest - c >= min_req);
    }
}

/// Metatheorem 24 (M1 SYS-1419 Tail-Chunk Termination & Safety Theorem by Strong Induction):
/// For ANY size >= min_req aligned to `align` with max_bulk >= 2 * min_req,
/// the entire bulk DRAM transfer loop terminates and emits ZERO sub-2KiB tail chunks.
pub proof fn thm_sys1419_tail_chunk_all_safe(size: int, max_bulk: int, min_req: int, align: int)
    requires
        align > 0,
        min_req > 0,
        size >= min_req,
        size % align == 0,
        max_bulk >= 2 * min_req,
        max_bulk % align == 0,
        min_req % align == 0,
    ensures
        spec_dram_all_chunks_safe(size, max_bulk, min_req, align),
    decreases size,
{
    thm_sys1419_tail_chunk_step(size, max_bulk, min_req, align);
    let c = spec_dram_tail_safe_chunk(size, max_bulk, min_req);
    let rem = size - c;
    if rem > 0 {
        thm_sys1419_tail_chunk_all_safe(rem, max_bulk, min_req, align);
    } else {
        assert(spec_dram_all_chunks_safe(rem, max_bulk, min_req, align));
    }
}

/// Metatheorem 25 (M1 SYS-1419 Concrete Instantiation):
/// 17,408 B (= 16,384 + 1,024) splits safely into 14,336 B + 3,072 B with zero sub-2KiB tail.
pub proof fn thm_sys1419_example_17408()
    ensures
        spec_dram_tail_safe_chunk(17408, 16384, 2048) == 14336,
        spec_dram_tail_safe_chunk(3072, 16384, 2048) == 3072,
        spec_dram_all_chunks_safe(17408, 16384, 2048, 64),
{
    thm_sys1419_tail_chunk_all_safe(17408, 16384, 2048, 64);
}

fn main() {}

} // verus!
