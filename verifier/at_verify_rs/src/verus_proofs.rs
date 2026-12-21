// SPDX-License-Identifier: Apache-2.0
//! Verus Deductive Formal Verification (Z3 SMT) for tt-auturbo Stage 4 (`at-verify-rs`).
//!
//! Proves UNBOUNDED (∀) mathematical soundness of the executable Rust verification
//! kernel (`check_* == true ==> spec_*_safe(...)`) AND all 8 universal Blackhole p150
//! silicon safety metatheorems with ZERO axioms and ZERO assumes!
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

#[derive(Clone, Copy)]
pub struct TargetSpecCore {
    pub usable_tiles: u64,
    pub l1_bytes: u64,
    pub l1_align: u64,
    pub arc_lo: u64,
    pub arc_hi: u64,
    pub dram_min_req: u64,
    pub require_global_landed: bool,
    pub require_overlay_icache: bool,
    pub forbid_unacked_linked_mcast: bool,
    pub require_bounded_waits: bool,
    pub require_trisc_equal_trips: bool,
    pub require_single_cb_producer: bool,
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
pub struct NocOp {
    pub direction: u8,
    pub from_dram: bool,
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
        require_global_landed: true,
        require_overlay_icache: true,
        forbid_unacked_linked_mcast: true,
        require_bounded_waits: true,
        require_trisc_equal_trips: true,
        require_single_cb_producer: true,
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

pub open spec fn spec_noc_op_safe(spec: TargetSpecCore, op: NocOp) -> bool {
    op.size_bytes > 0
    && (op.from_dram ==> op.size_bytes >= spec.dram_min_req)
    && ((op.direction == NOC_DIR_READ && op.used_after && spec.require_global_landed)
        ==> op.guard_kind == GUARD_GLOBAL_LANDED)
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
// Verified Executable Functions (1:1 Match with `src/kernel.rs` + Formal Soundness!)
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

pub fn noc_op_safe(spec: &TargetSpecCore, op: &NocOp) -> (res: bool)
    ensures
        res == spec_noc_op_safe(*spec, *op),
{
    if op.size_bytes == 0 {
        return false;
    }
    if op.from_dram && op.size_bytes < spec.dram_min_req {
        return false;
    }
    if op.direction == NOC_DIR_READ && op.used_after && spec.require_global_landed {
        if op.guard_kind != GUARD_GLOBAL_LANDED {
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
    if !check_regions_safe(spec, regions) {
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

// =============================================================================
// 8 Universal Unbounded (∀) Blackhole p150 Safety Metatheorems (Zero Axioms!)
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
        op.from_dram,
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

fn main() {}

} // verus!
