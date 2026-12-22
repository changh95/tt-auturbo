// SPDX-License-Identifier: Apache-2.0
//! Verus Deductive Formal Verification (Z3 SMT) for tt-auturbo Stage 4 (`at-verify-rs`).
//!
//! Proves unbounded (∀) soundness of the executable Rust verification kernel
//! (`check_* == true ==> spec_*_safe(...)`) and universal Blackhole p150 v0.4 (M3)
//! silicon safety metatheorems with zero axioms, zero assumes, zero admits, and zero external_body:
//!   - 5-band L1Frame monotonicity & pairwise band disjointness
//!   - O(R log R) sweep-line soundness, completeness, and permutation equivalence
//!   - Separation-logic StageContract framing (zero cross-stage write aliasing & OOB)
//!   - O(1) StaticLoop mathematical induction over arbitrary trip_count (10..10^9+)
//!   - Dual-NoC (NoC 0 Read / NoC 1 Write) protocol & per-NoC Design (A) read guards
//!   - SYS-1419 tail-safe 16 KiB bulk DRAM chunking termination & safety theorem
//!   - 128-bit TileMask subgrid barriers (per-tile strict monotonicity & zero OOB tiles)
//!   - O(|E|) topological-rank collective DAG Graph-Theoretic Acyclicity Theorem
//!   - TriscStepV2 Blackhole HW limits (TTI_REPLAY<=32, 65536-datum BFP, SETADCXX<=64, DST halves, PACR fmt)
//!   - SUMMA 2D disjoint grid ownership & Dual-NoC A/W isolation + Spatial Halo 2D 1-hop bounds
//!   - OverlayOpV2 48 KiB double-buffered ping-pong active-slot non-clobbering & RISCV_IC_INVALIDATE
//!   - Tier3ActivationSpec 4-Zone L1 monotonic disjointness, Dual-NoC spill/load, Design (A), & SYS-1419
//!   - Bfp2SparseSpec native BFP2 (80 B/face), Block-16 Hadamard, & strictly-increasing unique sparse indices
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

pub const AT_MAX_TILES: u64 = 128;

pub const COLLECTIVE_CH_NOC0: u8 = 0;
pub const COLLECTIVE_CH_NOC1: u8 = 1;
pub const COLLECTIVE_CH_CREDIT: u8 = 2;

pub const BH_REPLAY_BUF_MAX: u64 = 32;
pub const BH_BFP_MAX_SUBSTRIP_K_TILES: u64 = 256;
pub const BH_BFP_K_TILE_MULT: u64 = 4;
pub const BH_SETADCXX_MAX_ROWS: u64 = 64;
pub const BH_SETADCXX_ROW_MULT: u64 = 8;
pub const BH_DST_HALF_MAX_ROWS: u64 = 256;

pub const PACK_FMT_FP32: u8 = 0;
pub const PACK_FMT_BF16: u8 = 5;
pub const PACK_FMT_BFP8: u8 = 6;
pub const PACK_FMT_BFP4: u8 = 7;
pub const PACK_FMT_BFP2: u8 = 15;

pub const BH_OVERLAY_SLOT_MAX_BYTES: u64 = 49_152;
pub const BH_BFP2_FACE_BYTES: u64 = 80;
pub const BH_HADAMARD_BLOCK_DIM: u64 = 16;
pub const BH_DRAM_CHANNELS: u64 = 8;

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

#[derive(Clone, Copy)]
pub struct TileMask {
    pub lo: u64,
    pub hi: u64,
}

#[derive(Clone, Copy)]
pub struct SubgridBarrier {
    pub seq_id: u64,
    pub mask: TileMask,
    pub bounded_wait: bool,
}

#[derive(Clone, Copy)]
pub struct CollectiveEdge {
    pub src: u32,
    pub dst: u32,
    pub noc_id: u8,
}

#[derive(Clone, Copy)]
pub struct TriscStepV2 {
    pub t0_trips: u64,
    pub t1_trips: u64,
    pub t2_trips: u64,
    pub replay_len: u64,
    pub substrip_k_tiles: u64,
    pub nt_rows: u64,
    pub dual_dst: bool,
    pub dst_rows_half0: u64,
    pub dst_rows_half1: u64,
    pub out_format: u8,
    pub single_cb_producer: bool,
    pub bounded_wait: bool,
}

#[derive(Clone, Copy)]
pub struct Summa2DSpec {
    pub p_rows: u64,
    pub p_cols: u64,
    pub active_tiles: u64,
    pub m_blocks: u64,
    pub n_blocks: u64,
    pub k_blocks: u64,
    pub a_mcast_noc: u8,
    pub w_mcast_noc: u8,
    pub l1_buf_bytes: u64,
    pub l1_budget: u64,
}

#[derive(Clone, Copy)]
pub struct SpatialHaloSpec {
    pub h_in: u64,
    pub grid_rows: u64,
    pub halo_top: u64,
    pub halo_bottom: u64,
    pub row_bytes: u64,
    pub l1_budget: u64,
}

#[derive(Clone, Copy)]
pub struct OverlayOpV2 {
    pub slot_idx: u8,
    pub prev_executing_slot: u8,
    pub slot0_addr: u64,
    pub slot1_addr: u64,
    pub slot_bytes: u64,
    pub load_bytes: u64,
    pub emits_icache_invalidate: bool,
    pub l1_end: u64,
}

#[derive(Clone, Copy)]
pub struct Tier3ActivationSpec {
    pub arena_base: u64,
    pub arena_end: u64,
    pub z1_base: u64,
    pub z1_end: u64,
    pub z2_base: u64,
    pub z2_end: u64,
    pub z3_base: u64,
    pub z3_end: u64,
    pub z4_base: u64,
    pub z4_end: u64,
    pub spill_noc_id: u8,
    pub load_noc_id: u8,
    pub load_guard_kind: u8,
    pub dram_bytes: u64,
    pub dram_offset: u64,
    pub dram_min_req: u64,
    pub dram_align: u64,
    pub l1_align: u64,
}

#[derive(Clone, Copy)]
pub struct Bfp2SparseSpec {
    pub weight_fmt: u8,
    pub total_blocks: u64,
    pub active_blocks: u64,
    pub hadamard_block_dim: u64,
    pub strip_bytes: u64,
    pub k_tiles: u64,
}

#[derive(Clone, Copy)]
pub struct Tier3RowStripeSpec {
    pub h_rows: u64,
    pub row_bytes: u64,
    pub rows_per_stripe: u64,
    pub row_stride: u64,
    pub dram_base: u64,
    pub weight_dram_end: u64,
    pub dram_min_req: u64,
    pub dram_align: u64,
    pub active_tiles: u64,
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

// --- M2 (v0.3) Mathematical Specifications ---

pub open spec fn spec_mask_empty() -> TileMask {
    TileMask { lo: 0, hi: 0 }
}

pub open spec fn spec_mask_from_active_tiles(n: u64) -> TileMask {
    if n == 0 {
        TileMask { lo: 0, hi: 0 }
    } else if n < 64 {
        TileMask { lo: sub(1u64 << n, 1u64), hi: 0 }
    } else if n == 64 {
        TileMask { lo: u64::MAX, hi: 0 }
    } else if n < AT_MAX_TILES {
        TileMask { lo: u64::MAX, hi: sub(1u64 << sub(n, 64u64), 1u64) }
    } else {
        TileMask { lo: u64::MAX, hi: u64::MAX }
    }
}

pub open spec fn spec_mask_is_non_empty(m: TileMask) -> bool {
    (m.lo | m.hi) != 0
}

pub open spec fn spec_mask_is_subset_of(a: TileMask, b: TileMask) -> bool {
    (a.lo & !b.lo) == 0 && (a.hi & !b.hi) == 0
}

pub open spec fn spec_mask_intersects(a: TileMask, b: TileMask) -> bool {
    ((a.lo & b.lo) | (a.hi & b.hi)) != 0
}

pub open spec fn spec_mask_contains_tile(m: TileMask, t: u64) -> bool {
    if t < 64 {
        ((m.lo >> t) & 1u64) != 0
    } else if t < AT_MAX_TILES {
        ((m.hi >> sub(t, 64u64)) & 1u64) != 0
    } else {
        false
    }
}

pub open spec fn spec_subgrid_barriers_safe(
    barriers: Seq<SubgridBarrier>,
    active_mask: TileMask,
    require_bounded: bool,
) -> bool {
    (forall|i: int| 0 <= i < barriers.len() ==> (
        (#[trigger] barriers[i]).seq_id > 0
        && spec_mask_is_non_empty(barriers[i].mask)
        && spec_mask_is_subset_of(barriers[i].mask, active_mask)
        && (require_bounded ==> barriers[i].bounded_wait)
    ))
    && (forall|i: int, j: int|
        0 <= i < j < barriers.len()
        && spec_mask_intersects(barriers[i].mask, barriers[j].mask)
        ==> barriers[i].seq_id < barriers[j].seq_id)
}

pub open spec fn spec_collective_dag_acyclic(
    num_nodes: u32,
    ranks: Seq<u64>,
    edges: Seq<CollectiveEdge>,
) -> bool {
    ranks.len() == num_nodes as int
    && (forall|e: int| 0 <= e < edges.len() ==> (
        (#[trigger] edges[e]).src < num_nodes
        && edges[e].dst < num_nodes
        && edges[e].noc_id <= COLLECTIVE_CH_CREDIT
        && ranks[edges[e].src as int] < ranks[edges[e].dst as int]
    ))
}

pub open spec fn spec_edge_step(edges: Seq<CollectiveEdge>, u: int, v: int) -> bool {
    exists|e: int|
        0 <= e < edges.len()
        && (#[trigger] edges[e]).src as int == u
        && edges[e].dst as int == v
}

pub open spec fn spec_is_directed_path(edges: Seq<CollectiveEdge>, path: Seq<int>) -> bool {
    path.len() >= 2
    && (forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] spec_edge_step(edges, path[k], path[k + 1]))
}

pub open spec fn spec_pack_format_valid(fmt: u8) -> bool {
    fmt == PACK_FMT_FP32
        || fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
}

pub open spec fn spec_trisc_step_v2_safe(spec: TargetSpecCore, st: TriscStepV2) -> bool {
    (spec.require_trisc_equal_trips ==> (st.t0_trips == st.t1_trips && st.t1_trips == st.t2_trips))
    && st.replay_len <= BH_REPLAY_BUF_MAX
    && 1 <= st.substrip_k_tiles
    && st.substrip_k_tiles <= BH_BFP_MAX_SUBSTRIP_K_TILES
    && (st.substrip_k_tiles % BH_BFP_K_TILE_MULT) == 0
    && 1 <= st.nt_rows
    && st.nt_rows <= BH_SETADCXX_MAX_ROWS
    && (st.nt_rows % BH_SETADCXX_ROW_MULT) == 0
    && st.dst_rows_half0 <= BH_DST_HALF_MAX_ROWS
    && st.dst_rows_half1 <= BH_DST_HALF_MAX_ROWS
    && spec_pack_format_valid(st.out_format)
    && (spec.require_single_cb_producer ==> st.single_cb_producer)
    && (spec.require_bounded_waits ==> st.bounded_wait)
}

pub open spec fn spec_trisc_v2_safe(spec: TargetSpecCore, steps: Seq<TriscStepV2>) -> bool {
    forall|i: int| 0 <= i < steps.len() ==> #[trigger] spec_trisc_step_v2_safe(spec, steps[i])
}

pub open spec fn spec_summa_2d_safe(s: Summa2DSpec) -> bool {
    s.p_rows >= 1
    && s.p_cols >= 1
    && (s.p_rows as int) * (s.p_cols as int) <= (s.active_tiles as int)
    && s.m_blocks >= 1
    && s.n_blocks >= 1
    && s.k_blocks >= 1
    && s.a_mcast_noc == COLLECTIVE_CH_NOC0
    && s.w_mcast_noc == COLLECTIVE_CH_NOC1
    && s.l1_buf_bytes <= s.l1_budget
}

pub open spec fn spec_summa_2d_plans_safe(plans: Seq<Summa2DSpec>) -> bool {
    forall|i: int| 0 <= i < plans.len() ==> #[trigger] spec_summa_2d_safe(plans[i])
}

pub open spec fn spec_summa_tile_id(s: Summa2DSpec, r: int, c: int) -> int {
    r * (s.p_cols as int) + c
}

pub open spec fn spec_halo_min_local_rows(s: SpatialHaloSpec) -> int {
    (s.h_in as int) / (s.grid_rows as int)
}

pub open spec fn spec_halo_rem(s: SpatialHaloSpec) -> int {
    (s.h_in as int) % (s.grid_rows as int)
}

pub open spec fn spec_halo_max_local_rows(s: SpatialHaloSpec) -> int {
    if spec_halo_rem(s) == 0 {
        spec_halo_min_local_rows(s)
    } else {
        spec_halo_min_local_rows(s) + 1
    }
}

pub open spec fn spec_halo_row_start(s: SpatialHaloSpec, r: int) -> int {
    let q = spec_halo_min_local_rows(s);
    let rem = spec_halo_rem(s);
    if r < rem {
        r * (q + 1)
    } else {
        rem * (q + 1) + (r - rem) * q
    }
}

pub open spec fn spec_halo_row_count(s: SpatialHaloSpec, r: int) -> int {
    let q = spec_halo_min_local_rows(s);
    let rem = spec_halo_rem(s);
    if r < rem { q + 1 } else { q }
}

pub open spec fn spec_halo_row_end(s: SpatialHaloSpec, r: int) -> int {
    spec_halo_row_start(s, r) + spec_halo_row_count(s, r)
}

pub open spec fn spec_spatial_halo_safe(s: SpatialHaloSpec) -> bool {
    s.grid_rows >= 1
    && s.h_in >= s.grid_rows
    && s.row_bytes > 0
    && (s.row_bytes % 16) == 0
    && (s.halo_top as int) <= spec_halo_min_local_rows(s)
    && (s.halo_bottom as int) <= spec_halo_min_local_rows(s)
    && (spec_halo_max_local_rows(s) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)
        <= (s.l1_budget as int)
}

pub open spec fn spec_spatial_halos_safe(halos: Seq<SpatialHaloSpec>) -> bool {
    forall|i: int| 0 <= i < halos.len() ==> #[trigger] spec_spatial_halo_safe(halos[i])
}

// --- M3 (v0.4) Mathematical Specifications ---

pub open spec fn spec_overlay_slot_addr(ov: OverlayOpV2, idx: u8) -> int {
    if idx == 0 {
        ov.slot0_addr as int
    } else {
        ov.slot1_addr as int
    }
}

pub open spec fn spec_overlay_op_v2_safe(spec: TargetSpecCore, ov: OverlayOpV2) -> bool {
    spec.l1_align > 0
    && spec.arc_lo <= spec.arc_hi
    && ov.slot_idx <= 1
    && ov.slot_idx != ov.prev_executing_slot
    && ov.slot_bytes > 0
    && ov.slot_bytes <= BH_OVERLAY_SLOT_MAX_BYTES
    && ov.load_bytes > 0
    && ov.load_bytes <= ov.slot_bytes
    && ov.l1_end <= spec.l1_bytes
    && spec.arc_hi <= ov.l1_end
    && (ov.slot0_addr as int) >= (spec.arc_hi as int)
    && (ov.slot0_addr as int) + (ov.slot_bytes as int) <= (ov.l1_end as int)
    && (ov.slot1_addr as int) >= (spec.arc_hi as int)
    && (ov.slot1_addr as int) + (ov.slot_bytes as int) <= (ov.l1_end as int)
    && (ov.slot0_addr % spec.l1_align) == 0
    && (ov.slot1_addr % spec.l1_align) == 0
    && (ov.slot_bytes % spec.l1_align) == 0
    && spec_ranges_disjoint(
        ov.slot0_addr as int,
        (ov.slot0_addr as int) + (ov.slot_bytes as int),
        ov.slot1_addr as int,
        (ov.slot1_addr as int) + (ov.slot_bytes as int),
    )
    && (spec.require_overlay_icache ==> ov.emits_icache_invalidate)
}

pub open spec fn spec_overlays_v2_safe(spec: TargetSpecCore, ovs: Seq<OverlayOpV2>) -> bool {
    forall|i: int| 0 <= i < ovs.len() ==> #[trigger] spec_overlay_op_v2_safe(spec, ovs[i])
}

pub open spec fn spec_tier3_4zone_valid(spec: TargetSpecCore, t: Tier3ActivationSpec) -> bool {
    spec.l1_align > 0
    && t.l1_align > 0
    && (t.l1_align % spec.l1_align) == 0
    && spec.arc_lo <= spec.arc_hi
    && spec.arc_hi <= t.arena_base
    && t.arena_base < t.arena_end
    && t.arena_end <= spec.l1_bytes
    && t.arena_base <= t.z1_base
    && t.z1_base <= t.z1_end
    && t.z1_end <= t.z2_base
    && t.z2_base <= t.z2_end
    && t.z2_end <= t.z3_base
    && t.z3_base <= t.z3_end
    && t.z3_end <= t.z4_base
    && t.z4_base <= t.z4_end
    && t.z4_end <= t.arena_end
    && (t.arena_base % t.l1_align) == 0
    && (t.arena_end % t.l1_align) == 0
    && (t.z1_base % t.l1_align) == 0
    && (t.z1_end % t.l1_align) == 0
    && (t.z2_base % t.l1_align) == 0
    && (t.z2_end % t.l1_align) == 0
    && (t.z3_base % t.l1_align) == 0
    && (t.z3_end % t.l1_align) == 0
    && (t.z4_base % t.l1_align) == 0
    && (t.z4_end % t.l1_align) == 0
}

pub open spec fn spec_tier3_4zone_all_pairs_disjoint(t: Tier3ActivationSpec) -> bool {
    spec_ranges_disjoint(t.z1_base as int, t.z1_end as int, t.z2_base as int, t.z2_end as int)
    && spec_ranges_disjoint(t.z1_base as int, t.z1_end as int, t.z3_base as int, t.z3_end as int)
    && spec_ranges_disjoint(t.z1_base as int, t.z1_end as int, t.z4_base as int, t.z4_end as int)
    && spec_ranges_disjoint(t.z2_base as int, t.z2_end as int, t.z3_base as int, t.z3_end as int)
    && spec_ranges_disjoint(t.z2_base as int, t.z2_end as int, t.z4_base as int, t.z4_end as int)
    && spec_ranges_disjoint(t.z3_base as int, t.z3_end as int, t.z4_base as int, t.z4_end as int)
}

pub open spec fn spec_tier3_activation_safe(spec: TargetSpecCore, t: Tier3ActivationSpec) -> bool {
    spec_tier3_4zone_valid(spec, t)
    && t.spill_noc_id == COLLECTIVE_CH_NOC1
    && t.load_noc_id == COLLECTIVE_CH_NOC0
    && (spec.require_global_landed ==> (
        t.load_guard_kind == GUARD_GLOBAL_LANDED
        || t.load_guard_kind == GUARD_GLOBAL_LANDED_NOC0
    ))
    && t.dram_min_req > 0
    && t.dram_min_req >= spec.dram_min_req
    && t.dram_align > 0
    && spec.dram_align > 0
    && (t.dram_align % spec.dram_align) == 0
    && t.dram_bytes >= t.dram_min_req
    && (t.dram_bytes % t.dram_align) == 0
    && (t.dram_offset % t.dram_align) == 0
    && (t.dram_offset as int) + (t.dram_bytes as int) <= (u64::MAX as int)
}

pub open spec fn spec_tier3_activations_safe(spec: TargetSpecCore, specs: Seq<Tier3ActivationSpec>) -> bool {
    forall|i: int| 0 <= i < specs.len() ==> #[trigger] spec_tier3_activation_safe(spec, specs[i])
}

pub open spec fn spec_bh_p150_canonical_tier3() -> Tier3ActivationSpec {
    Tier3ActivationSpec {
        arena_base: 0x03_0000,
        arena_end: 0x16_E000,
        z1_base: 0x03_0000,
        z1_end: 0x08_0000,
        z2_base: 0x08_0000,
        z2_end: 0x0A_0000,
        z3_base: 0x0A_0000,
        z3_end: 0x15_E000,
        z4_base: 0x15_E000,
        z4_end: 0x16_E000,
        spill_noc_id: COLLECTIVE_CH_NOC1,
        load_noc_id: COLLECTIVE_CH_NOC0,
        load_guard_kind: GUARD_GLOBAL_LANDED_NOC0,
        dram_bytes: 16_384,
        dram_offset: 0,
        dram_min_req: 2048,
        dram_align: 64,
        l1_align: 16,
    }
}

pub open spec fn spec_bfp2_weight_format_valid(fmt: u8) -> bool {
    fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
        || fmt == PACK_FMT_BFP2
}

pub open spec fn spec_bfp2_sparse_safe(s: Bfp2SparseSpec) -> bool {
    spec_bfp2_weight_format_valid(s.weight_fmt)
    && s.k_tiles >= BH_BFP_K_TILE_MULT
    && (s.k_tiles % BH_BFP_K_TILE_MULT) == 0
    && (if s.weight_fmt == PACK_FMT_BFP2 {
        (s.strip_bytes as int) == (s.k_tiles as int) * (BH_BFP2_FACE_BYTES as int)
    } else {
        s.strip_bytes > 0
    })
    && (s.hadamard_block_dim == 0 || s.hadamard_block_dim == BH_HADAMARD_BLOCK_DIM)
    && s.total_blocks >= 1
    && s.active_blocks <= s.total_blocks
}

pub open spec fn spec_bfp2_sparse_specs_safe(specs: Seq<Bfp2SparseSpec>) -> bool {
    forall|i: int| 0 <= i < specs.len() ==> #[trigger] spec_bfp2_sparse_safe(specs[i])
}

pub open spec fn spec_sparse_block_indices_safe(
    total_blocks: u64,
    active_blocks: u64,
    idxs: Seq<u64>,
) -> bool {
    total_blocks >= 1
    && active_blocks <= total_blocks
    && idxs.len() == active_blocks as int
    && (forall|i: int| 0 <= i < idxs.len() ==> (#[trigger] idxs[i]) < total_blocks)
    && (forall|i: int, j: int| 0 <= i < j < idxs.len() ==> idxs[i] < idxs[j])
}

pub open spec fn spec_bfp2_sparse_with_indices_safe(s: Bfp2SparseSpec, idxs: Seq<u64>) -> bool {
    spec_bfp2_sparse_safe(s)
    && spec_sparse_block_indices_safe(s.total_blocks, s.active_blocks, idxs)
}

pub open spec fn spec_ceil_div_pos(a: int, b: int) -> int {
    ((a - 1) / b) + 1
}

pub open spec fn spec_tier3_num_stripes(s: Tier3RowStripeSpec) -> int {
    spec_ceil_div_pos(s.h_rows as int, s.rows_per_stripe as int)
}

pub open spec fn spec_tier3_per_ch_stripes(s: Tier3RowStripeSpec) -> int {
    spec_ceil_div_pos(spec_tier3_num_stripes(s), BH_DRAM_CHANNELS as int)
}

pub open spec fn spec_tier3_stripe_ch(stripe: int) -> int {
    stripe % (BH_DRAM_CHANNELS as int)
}

pub open spec fn spec_tier3_stripe_slot(stripe: int) -> int {
    stripe / (BH_DRAM_CHANNELS as int)
}

pub open spec fn spec_tier3_stripe_addr(s: Tier3RowStripeSpec, stripe: int) -> int {
    (s.dram_base as int) + spec_tier3_stripe_slot(stripe) * (s.row_stride as int)
}

pub open spec fn spec_tier3_row_stripe_idx(s: Tier3RowStripeSpec, row: int) -> int {
    row / (s.rows_per_stripe as int)
}

pub open spec fn spec_tier3_row_in_stripe(s: Tier3RowStripeSpec, row: int) -> int {
    row % (s.rows_per_stripe as int)
}

pub open spec fn spec_tier3_row_addr(s: Tier3RowStripeSpec, row: int) -> int {
    spec_tier3_stripe_addr(s, spec_tier3_row_stripe_idx(s, row))
        + spec_tier3_row_in_stripe(s, row) * (s.row_bytes as int)
}

pub open spec fn spec_tier3_tile_s0(t: int, num_stripes: int, active_tiles: int) -> int {
    (t * num_stripes) / active_tiles
}

pub open spec fn spec_tier3_tile_s1(t: int, num_stripes: int, active_tiles: int) -> int {
    ((t + 1) * num_stripes) / active_tiles
}

pub open spec fn spec_tier3_stripe_owner_tile(stripe: int, num_stripes: int, active_tiles: int) -> int {
    ((stripe + 1) * active_tiles - 1) / num_stripes
}

pub open spec fn spec_tier3_row_stripe_safe(s: Tier3RowStripeSpec) -> bool {
    s.h_rows >= 1
    && s.row_bytes >= 2
    && s.rows_per_stripe >= 1
    && s.active_tiles >= 1
    && s.dram_min_req >= 1
    && s.dram_align >= 1
    && s.row_stride >= s.dram_min_req
    && (s.row_stride % s.dram_align) == 0
    && (s.dram_base % s.dram_align) == 0
    && (s.rows_per_stripe as int) * (s.row_bytes as int) <= (s.row_stride as int)
    && s.dram_base >= s.weight_dram_end
    && (s.dram_base as int) + spec_tier3_per_ch_stripes(s) * (s.row_stride as int) <= (u64::MAX as int)
    && (s.active_tiles as int) * spec_tier3_num_stripes(s) <= (u64::MAX as int)
}

pub open spec fn spec_tier3_row_stripe_for_spec(
    spec: TargetSpecCore,
    s: Tier3RowStripeSpec,
) -> bool {
    spec_tier3_row_stripe_safe(s)
    && spec.dram_min_req > 0
    && s.dram_min_req >= spec.dram_min_req
    && spec.dram_align > 0
    && (s.dram_align % spec.dram_align) == 0
    && s.active_tiles <= spec.usable_tiles
}

pub open spec fn spec_tier3_row_stripes_safe(
    spec: TargetSpecCore,
    stripes: Seq<Tier3RowStripeSpec>,
) -> bool {
    forall|i: int| 0 <= i < stripes.len() ==> #[trigger] spec_tier3_row_stripe_for_spec(spec, stripes[i])
}

pub open spec fn spec_bh_p150_canonical_tier3_row_stripe() -> Tier3RowStripeSpec {
    Tier3RowStripeSpec {
        h_rows: 320,
        row_bytes: 20_480,
        rows_per_stripe: 1,
        row_stride: 20_480,
        dram_base: 0x0100_0000,
        weight_dram_end: 0x0080_0000,
        dram_min_req: 2048,
        dram_align: 64,
        active_tiles: 120,
    }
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

// --- M2 (v0.3) Verified Executable Checkers ---

pub fn tile_mask_empty() -> (res: TileMask)
    ensures
        res == spec_mask_empty(),
{
    TileMask { lo: 0, hi: 0 }
}

pub fn tile_mask_from_active_tiles(n: u64) -> (res: TileMask)
    ensures
        res == spec_mask_from_active_tiles(n),
{
    if n == 0 {
        TileMask { lo: 0, hi: 0 }
    } else if n < 64 {
        proof {
            assert((1u64 << n) >= 1u64) by (bit_vector) requires n < 64;
        }
        let lo = (1u64 << n) - 1;
        TileMask { lo, hi: 0 }
    } else if n == 64 {
        TileMask { lo: u64::MAX, hi: 0 }
    } else if n < AT_MAX_TILES {
        let shift = n - 64;
        proof {
            assert((1u64 << shift) >= 1u64) by (bit_vector) requires shift < 64;
            assert(shift == sub(n, 64u64));
        }
        let hi = (1u64 << shift) - 1;
        TileMask { lo: u64::MAX, hi }
    } else {
        TileMask { lo: u64::MAX, hi: u64::MAX }
    }
}

pub fn tile_mask_is_non_empty(m: &TileMask) -> (res: bool)
    ensures
        res == spec_mask_is_non_empty(*m),
{
    (m.lo | m.hi) != 0
}

pub fn tile_mask_is_subset_of(a: &TileMask, b: &TileMask) -> (res: bool)
    ensures
        res == spec_mask_is_subset_of(*a, *b),
{
    (a.lo & !b.lo) == 0 && (a.hi & !b.hi) == 0
}

pub fn tile_mask_intersects(a: &TileMask, b: &TileMask) -> (res: bool)
    ensures
        res == spec_mask_intersects(*a, *b),
{
    ((a.lo & b.lo) | (a.hi & b.hi)) != 0
}

pub fn tile_mask_contains_tile(m: &TileMask, tile_idx: u64) -> (res: bool)
    ensures
        res == spec_mask_contains_tile(*m, tile_idx),
{
    if tile_idx < 64 {
        ((m.lo >> tile_idx) & 1u64) != 0
    } else if tile_idx < AT_MAX_TILES {
        let shift = tile_idx - 64;
        proof {
            assert(shift == sub(tile_idx, 64u64));
        }
        ((m.hi >> shift) & 1u64) != 0
    } else {
        false
    }
}

pub fn check_subgrid_barriers_safe(
    barriers: &[SubgridBarrier],
    active_mask: TileMask,
    require_bounded: bool,
) -> (res: bool)
    ensures
        res == spec_subgrid_barriers_safe(barriers@, active_mask, require_bounded),
{
    let n = barriers.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == barriers@.len(),
            forall|p: int| 0 <= p < i ==> (
                #[trigger] barriers@[p].seq_id > 0
                && spec_mask_is_non_empty(barriers@[p].mask)
                && spec_mask_is_subset_of(barriers@[p].mask, active_mask)
                && (require_bounded ==> barriers@[p].bounded_wait)
            ),
            forall|p: int, q: int|
                0 <= p < i && p < q < n && spec_mask_intersects(barriers@[p].mask, barriers@[q].mask)
                ==> barriers@[p].seq_id < barriers@[q].seq_id,
        decreases n - i,
    {
        let b = &barriers[i];
        if b.seq_id == 0 {
            return false;
        }
        if !tile_mask_is_non_empty(&b.mask) {
            return false;
        }
        if !tile_mask_is_subset_of(&b.mask, &active_mask) {
            return false;
        }
        if require_bounded && !b.bounded_wait {
            return false;
        }
        let mut j: usize = i + 1;
        while j < n
            invariant
                i < j <= n,
                n == barriers@.len(),
                *b == barriers@[i as int],
                forall|q: int|
                    (i as int) < q < (j as int) && spec_mask_intersects(barriers@[i as int].mask, barriers@[q].mask)
                    ==> barriers@[i as int].seq_id < barriers@[q].seq_id,
            decreases n - j,
        {
            let bj = &barriers[j];
            if tile_mask_intersects(&b.mask, &bj.mask) && b.seq_id >= bj.seq_id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

pub fn check_collective_dag_acyclic(
    num_nodes: u32,
    ranks: &[u64],
    edges: &[CollectiveEdge],
) -> (res: bool)
    ensures
        res == spec_collective_dag_acyclic(num_nodes, ranks@, edges@),
{
    if ranks.len() != (num_nodes as usize) {
        return false;
    }
    let mut i: usize = 0;
    while i < edges.len()
        invariant
            0 <= i <= edges@.len(),
            ranks@.len() == num_nodes as int,
            forall|e: int| 0 <= e < i ==> (
                #[trigger] edges@[e].src < num_nodes
                && edges@[e].dst < num_nodes
                && edges@[e].noc_id <= COLLECTIVE_CH_CREDIT
                && ranks@[edges@[e].src as int] < ranks@[edges@[e].dst as int]
            ),
        decreases edges@.len() - i,
    {
        let e = &edges[i];
        if e.src >= num_nodes || e.dst >= num_nodes {
            return false;
        }
        if e.noc_id > COLLECTIVE_CH_CREDIT {
            return false;
        }
        if ranks[e.src as usize] >= ranks[e.dst as usize] {
            return false;
        }
        i += 1;
    }
    true
}

pub fn pack_format_valid(fmt: u8) -> (res: bool)
    ensures
        res == spec_pack_format_valid(fmt),
{
    fmt == PACK_FMT_FP32
        || fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
}

pub fn check_trisc_step_v2_safe(spec: &TargetSpecCore, st: &TriscStepV2) -> (res: bool)
    ensures
        res == spec_trisc_step_v2_safe(*spec, *st),
{
    if spec.require_trisc_equal_trips && !(st.t0_trips == st.t1_trips && st.t1_trips == st.t2_trips) {
        return false;
    }
    if st.replay_len > BH_REPLAY_BUF_MAX {
        return false;
    }
    if st.substrip_k_tiles == 0
        || st.substrip_k_tiles > BH_BFP_MAX_SUBSTRIP_K_TILES
        || (st.substrip_k_tiles % BH_BFP_K_TILE_MULT) != 0
    {
        return false;
    }
    if st.nt_rows == 0
        || st.nt_rows > BH_SETADCXX_MAX_ROWS
        || (st.nt_rows % BH_SETADCXX_ROW_MULT) != 0
    {
        return false;
    }
    if st.dst_rows_half0 > BH_DST_HALF_MAX_ROWS || st.dst_rows_half1 > BH_DST_HALF_MAX_ROWS {
        return false;
    }
    if !pack_format_valid(st.out_format) {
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

pub fn check_trisc_v2_safe(spec: &TargetSpecCore, steps: &[TriscStepV2]) -> (res: bool)
    ensures
        res == spec_trisc_v2_safe(*spec, steps@),
{
    let mut i: usize = 0;
    while i < steps.len()
        invariant
            0 <= i <= steps@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_trisc_step_v2_safe(*spec, steps@[k]),
        decreases steps@.len() - i,
    {
        if !check_trisc_step_v2_safe(spec, &steps[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_summa_2d_safe(s: &Summa2DSpec) -> (res: bool)
    ensures
        res == spec_summa_2d_safe(*s),
{
    if s.p_rows == 0 || s.p_cols == 0 {
        return false;
    }
    let grid_tiles = match s.p_rows.checked_mul(s.p_cols) {
        Some(v) => v,
        None => return false,
    };
    if grid_tiles > s.active_tiles {
        return false;
    }
    if s.m_blocks == 0 || s.n_blocks == 0 || s.k_blocks == 0 {
        return false;
    }
    if s.a_mcast_noc != COLLECTIVE_CH_NOC0 || s.w_mcast_noc != COLLECTIVE_CH_NOC1 {
        return false;
    }
    s.l1_buf_bytes <= s.l1_budget
}

pub fn check_summa_2d_plans_safe(plans: &[Summa2DSpec]) -> (res: bool)
    ensures
        res == spec_summa_2d_plans_safe(plans@),
{
    let mut i: usize = 0;
    while i < plans.len()
        invariant
            0 <= i <= plans@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_summa_2d_safe(plans@[k]),
        decreases plans@.len() - i,
    {
        if !check_summa_2d_safe(&plans[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_spatial_halo_safe(s: &SpatialHaloSpec) -> (res: bool)
    ensures
        res == spec_spatial_halo_safe(*s),
{
    if s.grid_rows == 0 || s.h_in < s.grid_rows {
        return false;
    }
    if s.row_bytes == 0 || (s.row_bytes % 16) != 0 {
        return false;
    }
    let min_local_rows = s.h_in / s.grid_rows;
    let rem = s.h_in % s.grid_rows;
    let max_local_rows = if rem == 0 {
        min_local_rows
    } else {
        match min_local_rows.checked_add(1) {
            Some(v) => v,
            None => {
                proof {
                    assert((spec_halo_max_local_rows(*s) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)
                        > (s.l1_budget as int))
                        by (nonlinear_arith)
                        requires
                            spec_halo_max_local_rows(*s) > u64::MAX as int,
                            s.halo_top >= 0,
                            s.halo_bottom >= 0,
                            s.row_bytes >= 1,
                            s.l1_budget <= u64::MAX;
                }
                return false;
            }
        }
    };
    if s.halo_top > min_local_rows || s.halo_bottom > min_local_rows {
        return false;
    }
    let with_top = match max_local_rows.checked_add(s.halo_top) {
        Some(v) => v,
        None => {
            proof {
                assert((spec_halo_max_local_rows(*s) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)
                    > (s.l1_budget as int))
                    by (nonlinear_arith)
                    requires
                        spec_halo_max_local_rows(*s) + (s.halo_top as int) > u64::MAX as int,
                        s.halo_bottom >= 0,
                        s.row_bytes >= 1,
                        s.l1_budget <= u64::MAX;
            }
            return false;
        }
    };
    let total_strip_rows = match with_top.checked_add(s.halo_bottom) {
        Some(v) => v,
        None => {
            proof {
                assert((spec_halo_max_local_rows(*s) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)
                    > (s.l1_budget as int))
                    by (nonlinear_arith)
                    requires
                        spec_halo_max_local_rows(*s) + (s.halo_top as int) + (s.halo_bottom as int) > u64::MAX as int,
                        s.row_bytes >= 1,
                        s.l1_budget <= u64::MAX;
            }
            return false;
        }
    };
    let strip_bytes = match total_strip_rows.checked_mul(s.row_bytes) {
        Some(v) => v,
        None => return false,
    };
    strip_bytes <= s.l1_budget
}

pub fn check_spatial_halos_safe(halos: &[SpatialHaloSpec]) -> (res: bool)
    ensures
        res == spec_spatial_halos_safe(halos@),
{
    let mut i: usize = 0;
    while i < halos.len()
        invariant
            0 <= i <= halos@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_spatial_halo_safe(halos@[k]),
        decreases halos@.len() - i,
    {
        if !check_spatial_halo_safe(&halos[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn verify_core_schedule_v3(
    spec: &TargetSpecCore,
    frame: &L1Frame,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    stage_caps: &[StageCap],
    static_loops: &[StaticLoopSpec],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    trisc_steps_v2: &[TriscStepV2],
    overlays: &[OverlayOp],
    barrier_seqs: &[u64],
    subgrid_barriers: &[SubgridBarrier],
    dag_num_nodes: u32,
    dag_ranks: &[u64],
    dag_edges: &[CollectiveEdge],
    summa_plans: &[Summa2DSpec],
    spatial_halos: &[SpatialHaloSpec],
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
            && spec_trisc_v2_safe(*spec, trisc_steps_v2@)
            && spec_overlays_safe(*spec, overlays@)
            && spec_barriers_strictly_increasing(barrier_seqs@)
            && spec_subgrid_barriers_safe(
                subgrid_barriers@,
                spec_mask_from_active_tiles(active_tiles),
                spec.require_bounded_waits,
            )
            && spec_collective_dag_acyclic(dag_num_nodes, dag_ranks@, dag_edges@)
            && spec_summa_2d_plans_safe(summa_plans@)
            && spec_spatial_halos_safe(spatial_halos@)
        ),
{
    if !verify_core_schedule_v2(
        spec,
        frame,
        batch_size,
        active_tiles,
        regions,
        stage_caps,
        static_loops,
        noc_ops,
        trisc_steps,
        overlays,
        barrier_seqs,
    ) {
        return false;
    }
    let active_mask = tile_mask_from_active_tiles(active_tiles);
    if !check_subgrid_barriers_safe(subgrid_barriers, active_mask, spec.require_bounded_waits) {
        return false;
    }
    if !check_collective_dag_acyclic(dag_num_nodes, dag_ranks, dag_edges) {
        return false;
    }
    if !check_trisc_v2_safe(spec, trisc_steps_v2) {
        return false;
    }
    if !check_summa_2d_plans_safe(summa_plans) {
        return false;
    }
    if !check_spatial_halos_safe(spatial_halos) {
        return false;
    }
    true
}

// --- M3 (v0.4) Verified Executable Checkers ---

pub fn check_overlay_op_v2_safe(spec: &TargetSpecCore, ov: &OverlayOpV2) -> (res: bool)
    ensures
        res == spec_overlay_op_v2_safe(*spec, *ov),
{
    if spec.l1_align == 0 || spec.arc_lo > spec.arc_hi {
        return false;
    }
    if ov.slot_idx > 1 {
        return false;
    }
    if ov.slot_idx == ov.prev_executing_slot {
        return false;
    }
    if ov.slot_bytes == 0 || ov.slot_bytes > BH_OVERLAY_SLOT_MAX_BYTES {
        return false;
    }
    if ov.load_bytes == 0 || ov.load_bytes > ov.slot_bytes {
        return false;
    }
    if ov.l1_end > spec.l1_bytes || ov.l1_end < spec.arc_hi {
        return false;
    }
    let s0_end = match ov.slot0_addr.checked_add(ov.slot_bytes) {
        Some(e) => e,
        None => return false,
    };
    let s1_end = match ov.slot1_addr.checked_add(ov.slot_bytes) {
        Some(e) => e,
        None => return false,
    };
    if ov.slot0_addr < spec.arc_hi || s0_end > ov.l1_end {
        return false;
    }
    if ov.slot1_addr < spec.arc_hi || s1_end > ov.l1_end {
        return false;
    }
    if (ov.slot0_addr % spec.l1_align) != 0
        || (ov.slot1_addr % spec.l1_align) != 0
        || (ov.slot_bytes % spec.l1_align) != 0
    {
        return false;
    }
    if ranges_overlap(ov.slot0_addr, s0_end, ov.slot1_addr, s1_end) {
        return false;
    }
    if spec.require_overlay_icache && !ov.emits_icache_invalidate {
        return false;
    }
    true
}

pub fn check_overlays_v2_safe(spec: &TargetSpecCore, ovs: &[OverlayOpV2]) -> (res: bool)
    ensures
        res == spec_overlays_v2_safe(*spec, ovs@),
{
    let mut i: usize = 0;
    while i < ovs.len()
        invariant
            0 <= i <= ovs@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_overlay_op_v2_safe(*spec, ovs@[k]),
        decreases ovs@.len() - i,
    {
        if !check_overlay_op_v2_safe(spec, &ovs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_tier3_4zone_valid(spec: &TargetSpecCore, t: &Tier3ActivationSpec) -> (res: bool)
    ensures
        res == spec_tier3_4zone_valid(*spec, *t),
{
    if spec.l1_align == 0 || t.l1_align == 0 || (t.l1_align % spec.l1_align) != 0 {
        return false;
    }
    if spec.arc_lo > spec.arc_hi {
        return false;
    }
    if !(spec.arc_hi <= t.arena_base
        && t.arena_base < t.arena_end
        && t.arena_end <= spec.l1_bytes
        && t.arena_base <= t.z1_base
        && t.z1_base <= t.z1_end
        && t.z1_end <= t.z2_base
        && t.z2_base <= t.z2_end
        && t.z2_end <= t.z3_base
        && t.z3_base <= t.z3_end
        && t.z3_end <= t.z4_base
        && t.z4_base <= t.z4_end
        && t.z4_end <= t.arena_end)
    {
        return false;
    }
    let a = t.l1_align;
    (t.arena_base % a) == 0
        && (t.arena_end % a) == 0
        && (t.z1_base % a) == 0
        && (t.z1_end % a) == 0
        && (t.z2_base % a) == 0
        && (t.z2_end % a) == 0
        && (t.z3_base % a) == 0
        && (t.z3_end % a) == 0
        && (t.z4_base % a) == 0
        && (t.z4_end % a) == 0
}

pub fn check_tier3_activation_safe(spec: &TargetSpecCore, t: &Tier3ActivationSpec) -> (res: bool)
    ensures
        res == spec_tier3_activation_safe(*spec, *t),
{
    if !check_tier3_4zone_valid(spec, t) {
        return false;
    }
    if t.spill_noc_id != COLLECTIVE_CH_NOC1 {
        return false;
    }
    if t.load_noc_id != COLLECTIVE_CH_NOC0 {
        return false;
    }
    if spec.require_global_landed {
        let guard_ok = t.load_guard_kind == GUARD_GLOBAL_LANDED
            || t.load_guard_kind == GUARD_GLOBAL_LANDED_NOC0;
        if !guard_ok {
            return false;
        }
    }
    if t.dram_min_req == 0
        || t.dram_min_req < spec.dram_min_req
        || t.dram_align == 0
        || spec.dram_align == 0
        || (t.dram_align % spec.dram_align) != 0
    {
        return false;
    }
    if t.dram_bytes < t.dram_min_req
        || (t.dram_bytes % t.dram_align) != 0
        || (t.dram_offset % t.dram_align) != 0
    {
        return false;
    }
    if t.dram_offset.checked_add(t.dram_bytes).is_none() {
        return false;
    }
    true
}

pub fn check_tier3_activations_safe(spec: &TargetSpecCore, specs: &[Tier3ActivationSpec]) -> (res: bool)
    ensures
        res == spec_tier3_activations_safe(*spec, specs@),
{
    let mut i: usize = 0;
    while i < specs.len()
        invariant
            0 <= i <= specs@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_tier3_activation_safe(*spec, specs@[k]),
        decreases specs@.len() - i,
    {
        if !check_tier3_activation_safe(spec, &specs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn bfp2_weight_format_valid(fmt: u8) -> (res: bool)
    ensures
        res == spec_bfp2_weight_format_valid(fmt),
{
    fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
        || fmt == PACK_FMT_BFP2
}

pub fn check_bfp2_sparse_safe(s: &Bfp2SparseSpec) -> (res: bool)
    ensures
        res == spec_bfp2_sparse_safe(*s),
{
    if !bfp2_weight_format_valid(s.weight_fmt) {
        return false;
    }
    if s.k_tiles < BH_BFP_K_TILE_MULT || (s.k_tiles % BH_BFP_K_TILE_MULT) != 0 {
        return false;
    }
    if s.weight_fmt == PACK_FMT_BFP2 {
        let expected = match s.k_tiles.checked_mul(BH_BFP2_FACE_BYTES) {
            Some(v) => v,
            None => return false,
        };
        if s.strip_bytes != expected {
            return false;
        }
    } else if s.strip_bytes == 0 {
        return false;
    }
    if s.hadamard_block_dim != 0 && s.hadamard_block_dim != BH_HADAMARD_BLOCK_DIM {
        return false;
    }
    if s.total_blocks == 0 || s.active_blocks > s.total_blocks {
        return false;
    }
    true
}

pub fn check_bfp2_sparse_specs_safe(specs: &[Bfp2SparseSpec]) -> (res: bool)
    ensures
        res == spec_bfp2_sparse_specs_safe(specs@),
{
    let mut i: usize = 0;
    while i < specs.len()
        invariant
            0 <= i <= specs@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_bfp2_sparse_safe(specs@[k]),
        decreases specs@.len() - i,
    {
        if !check_bfp2_sparse_safe(&specs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_sparse_block_indices_safe(
    total_blocks: u64,
    active_blocks: u64,
    block_indices: &[u64],
) -> (res: bool)
    ensures
        res == spec_sparse_block_indices_safe(total_blocks, active_blocks, block_indices@),
{
    if total_blocks == 0 || active_blocks > total_blocks {
        return false;
    }
    if (block_indices.len() as u64) != active_blocks {
        return false;
    }
    let mut i: usize = 0;
    while i < block_indices.len()
        invariant
            0 <= i <= block_indices@.len(),
            total_blocks >= 1,
            active_blocks <= total_blocks,
            block_indices@.len() == active_blocks as int,
            forall|k: int| 0 <= k < i ==> (#[trigger] block_indices@[k]) < total_blocks,
            forall|a: int, b: int| 0 <= a < b < i ==> block_indices@[a] < block_indices@[b],
        decreases block_indices@.len() - i,
    {
        let idx = block_indices[i];
        if idx >= total_blocks {
            return false;
        }
        if i > 0 && block_indices[i - 1] >= idx {
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_bfp2_sparse_with_indices_safe(s: &Bfp2SparseSpec, block_indices: &[u64]) -> (res: bool)
    ensures
        res == spec_bfp2_sparse_with_indices_safe(*s, block_indices@),
{
    check_bfp2_sparse_safe(s)
        && check_sparse_block_indices_safe(s.total_blocks, s.active_blocks, block_indices)
}

pub fn verify_core_schedule_v4(
    spec: &TargetSpecCore,
    frame: &L1Frame,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    stage_caps: &[StageCap],
    static_loops: &[StaticLoopSpec],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    trisc_steps_v2: &[TriscStepV2],
    overlays: &[OverlayOp],
    overlays_v2: &[OverlayOpV2],
    tier3_activations: &[Tier3ActivationSpec],
    barrier_seqs: &[u64],
    subgrid_barriers: &[SubgridBarrier],
    dag_num_nodes: u32,
    dag_ranks: &[u64],
    dag_edges: &[CollectiveEdge],
    summa_plans: &[Summa2DSpec],
    spatial_halos: &[SpatialHaloSpec],
    bfp2_sparse_specs: &[Bfp2SparseSpec],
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
            && spec_trisc_v2_safe(*spec, trisc_steps_v2@)
            && spec_overlays_safe(*spec, overlays@)
            && spec_overlays_v2_safe(*spec, overlays_v2@)
            && spec_tier3_activations_safe(*spec, tier3_activations@)
            && spec_barriers_strictly_increasing(barrier_seqs@)
            && spec_subgrid_barriers_safe(
                subgrid_barriers@,
                spec_mask_from_active_tiles(active_tiles),
                spec.require_bounded_waits,
            )
            && spec_collective_dag_acyclic(dag_num_nodes, dag_ranks@, dag_edges@)
            && spec_summa_2d_plans_safe(summa_plans@)
            && spec_spatial_halos_safe(spatial_halos@)
            && spec_bfp2_sparse_specs_safe(bfp2_sparse_specs@)
        ),
{
    if !verify_core_schedule_v3(
        spec,
        frame,
        batch_size,
        active_tiles,
        regions,
        stage_caps,
        static_loops,
        noc_ops,
        trisc_steps,
        trisc_steps_v2,
        overlays,
        barrier_seqs,
        subgrid_barriers,
        dag_num_nodes,
        dag_ranks,
        dag_edges,
        summa_plans,
        spatial_halos,
    ) {
        return false;
    }
    if !check_overlays_v2_safe(spec, overlays_v2) {
        return false;
    }
    if !check_tier3_activations_safe(spec, tier3_activations) {
        return false;
    }
    if !check_bfp2_sparse_specs_safe(bfp2_sparse_specs) {
        return false;
    }
    true
}

pub fn ceil_div_pos(a: u64, b: u64) -> (res: u64)
    requires
        a >= 1,
        b >= 1,
    ensures
        res as int == spec_ceil_div_pos(a as int, b as int),
        res >= 1,
        res <= a,
{
    let am1 = a - 1;
    let q = am1 / b;
    assert((q as int) <= (am1 as int)) by (nonlinear_arith)
        requires b >= 1, q as int == (am1 as int) / (b as int), am1 >= 0;
    q + 1
}

pub fn tier3_num_stripes(s: &Tier3RowStripeSpec) -> (res: u64)
    requires
        s.h_rows >= 1,
        s.rows_per_stripe >= 1,
    ensures
        res as int == spec_tier3_num_stripes(*s),
        res >= 1,
        res <= s.h_rows,
{
    ceil_div_pos(s.h_rows, s.rows_per_stripe)
}

pub fn tier3_per_ch_stripes(s: &Tier3RowStripeSpec) -> (res: u64)
    requires
        s.h_rows >= 1,
        s.rows_per_stripe >= 1,
    ensures
        res as int == spec_tier3_per_ch_stripes(*s),
        res >= 1,
{
    let ns = tier3_num_stripes(s);
    ceil_div_pos(ns, BH_DRAM_CHANNELS)
}

pub fn check_tier3_row_stripe_safe(s: &Tier3RowStripeSpec) -> (res: bool)
    ensures
        res == spec_tier3_row_stripe_safe(*s),
{
    if s.h_rows == 0 || s.row_bytes < 2 || s.rows_per_stripe == 0 || s.active_tiles == 0 {
        return false;
    }
    if s.dram_min_req == 0 || s.dram_align == 0 {
        return false;
    }
    if s.row_stride < s.dram_min_req
        || (s.row_stride % s.dram_align) != 0
        || (s.dram_base % s.dram_align) != 0
    {
        return false;
    }
    let stripe_payload = match s.rows_per_stripe.checked_mul(s.row_bytes) {
        Some(v) => v,
        None => return false,
    };
    if stripe_payload > s.row_stride {
        return false;
    }
    if s.dram_base < s.weight_dram_end {
        return false;
    }
    let num_stripes = ceil_div_pos(s.h_rows, s.rows_per_stripe);
    let per_ch_stripes = ceil_div_pos(num_stripes, BH_DRAM_CHANNELS);
    let ch_span = match per_ch_stripes.checked_mul(s.row_stride) {
        Some(v) => v,
        None => return false,
    };
    if s.dram_base.checked_add(ch_span).is_none() {
        return false;
    }
    if s.active_tiles.checked_mul(num_stripes).is_none() {
        return false;
    }
    true
}

pub fn check_tier3_row_stripe_for_spec(
    spec: &TargetSpecCore,
    s: &Tier3RowStripeSpec,
) -> (res: bool)
    ensures
        res == spec_tier3_row_stripe_for_spec(*spec, *s),
{
    if !check_tier3_row_stripe_safe(s) {
        return false;
    }
    if spec.dram_min_req == 0
        || s.dram_min_req < spec.dram_min_req
        || spec.dram_align == 0
        || (s.dram_align % spec.dram_align) != 0
    {
        return false;
    }
    if s.active_tiles > spec.usable_tiles {
        return false;
    }
    true
}

pub fn check_tier3_row_stripes_safe(
    spec: &TargetSpecCore,
    stripes: &[Tier3RowStripeSpec],
) -> (res: bool)
    ensures
        res == spec_tier3_row_stripes_safe(*spec, stripes@),
{
    let mut i: usize = 0;
    while i < stripes.len()
        invariant
            0 <= i <= stripes.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] spec_tier3_row_stripe_for_spec(*spec, stripes@[k]),
        decreases stripes.len() - i,
    {
        if !check_tier3_row_stripe_for_spec(spec, &stripes[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn verify_core_schedule_v5(
    spec: &TargetSpecCore,
    frame: &L1Frame,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    stage_caps: &[StageCap],
    static_loops: &[StaticLoopSpec],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    trisc_steps_v2: &[TriscStepV2],
    overlays: &[OverlayOp],
    overlays_v2: &[OverlayOpV2],
    tier3_activations: &[Tier3ActivationSpec],
    tier3_row_stripes: &[Tier3RowStripeSpec],
    barrier_seqs: &[u64],
    subgrid_barriers: &[SubgridBarrier],
    dag_num_nodes: u32,
    dag_ranks: &[u64],
    dag_edges: &[CollectiveEdge],
    summa_plans: &[Summa2DSpec],
    spatial_halos: &[SpatialHaloSpec],
    bfp2_sparse_specs: &[Bfp2SparseSpec],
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
            && spec_trisc_v2_safe(*spec, trisc_steps_v2@)
            && spec_overlays_safe(*spec, overlays@)
            && spec_overlays_v2_safe(*spec, overlays_v2@)
            && spec_tier3_activations_safe(*spec, tier3_activations@)
            && spec_tier3_row_stripes_safe(*spec, tier3_row_stripes@)
            && spec_barriers_strictly_increasing(barrier_seqs@)
            && spec_subgrid_barriers_safe(
                subgrid_barriers@,
                spec_mask_from_active_tiles(active_tiles),
                spec.require_bounded_waits,
            )
            && spec_collective_dag_acyclic(dag_num_nodes, dag_ranks@, dag_edges@)
            && spec_summa_2d_plans_safe(summa_plans@)
            && spec_spatial_halos_safe(spatial_halos@)
            && spec_bfp2_sparse_specs_safe(bfp2_sparse_specs@)
        ),
{
    if !verify_core_schedule_v4(
        spec,
        frame,
        batch_size,
        active_tiles,
        regions,
        stage_caps,
        static_loops,
        noc_ops,
        trisc_steps,
        trisc_steps_v2,
        overlays,
        overlays_v2,
        tier3_activations,
        barrier_seqs,
        subgrid_barriers,
        dag_num_nodes,
        dag_ranks,
        dag_edges,
        summa_plans,
        spatial_halos,
        bfp2_sparse_specs,
    ) {
        return false;
    }
    if !check_tier3_row_stripes_safe(spec, tier3_row_stripes) {
        return false;
    }
    true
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

// =============================================================================
// Universal Unbounded (∀) Blackhole p150 v0.3 (M2) Safety Metatheorems
// (Zero Axioms, Zero Assumes, Zero Admits)
// =============================================================================

pub proof fn lemma_u64_active_mask_bit(n: u64, t: u64)
    requires
        n < 64,
        t < 64,
    ensures
        ((((sub(1u64 << n, 1u64)) >> t) & 1u64) != 0) <==> (t < n),
{
    assert(((((sub(1u64 << n, 1u64)) >> t) & 1u64) != 0) <==> (t < n)) by (bit_vector)
        requires n < 64, t < 64;
}

pub proof fn lemma_u64_full_mask_bit(t: u64)
    requires
        t < 64,
    ensures
        ((u64::MAX >> t) & 1u64) != 0,
{
    assert(((u64::MAX >> t) & 1u64) != 0) by (bit_vector)
        requires t < 64;
}

pub proof fn lemma_u64_zero_mask_bit(t: u64)
    requires
        t < 64,
    ensures
        ((0u64 >> t) & 1u64) == 0,
{
    assert(((0u64 >> t) & 1u64) == 0) by (bit_vector)
        requires t < 64;
}

pub proof fn lemma_u64_subset_bit(a: u64, b: u64, t: u64)
    requires
        t < 64,
        (a & !b) == 0,
        ((a >> t) & 1u64) != 0,
    ensures
        ((b >> t) & 1u64) != 0,
{
    assert(((b >> t) & 1u64) != 0) by (bit_vector)
        requires t < 64, (a & !b) == 0, ((a >> t) & 1u64) != 0;
}

pub proof fn lemma_u64_common_bit_intersects(a: u64, b: u64, t: u64)
    requires
        t < 64,
        ((a >> t) & 1u64) != 0,
        ((b >> t) & 1u64) != 0,
    ensures
        (a & b) != 0,
{
    assert((a & b) != 0) by (bit_vector)
        requires t < 64, ((a >> t) & 1u64) != 0, ((b >> t) & 1u64) != 0;
}

pub proof fn lemma_mask_subset_implies_contains(a: TileMask, b: TileMask, t: u64)
    requires
        spec_mask_is_subset_of(a, b),
        spec_mask_contains_tile(a, t),
    ensures
        spec_mask_contains_tile(b, t),
{
    if t < 64 {
        lemma_u64_subset_bit(a.lo, b.lo, t);
    } else if t < AT_MAX_TILES {
        let s = sub(t, 64u64);
        assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
        lemma_u64_subset_bit(a.hi, b.hi, s);
    }
}

pub proof fn lemma_mask_common_tile_implies_intersects(a: TileMask, b: TileMask, t: u64)
    requires
        spec_mask_contains_tile(a, t),
        spec_mask_contains_tile(b, t),
    ensures
        spec_mask_intersects(a, b),
{
    if t < 64 {
        lemma_u64_common_bit_intersects(a.lo, b.lo, t);
        let lo_and = a.lo & b.lo;
        let hi_and = a.hi & b.hi;
        assert((lo_and | hi_and) != 0) by (bit_vector) requires lo_and != 0;
    } else if t < AT_MAX_TILES {
        let s = sub(t, 64u64);
        assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
        lemma_u64_common_bit_intersects(a.hi, b.hi, s);
        let lo_and = a.lo & b.lo;
        let hi_and = a.hi & b.hi;
        assert((lo_and | hi_and) != 0) by (bit_vector) requires hi_and != 0;
    }
}

pub proof fn lemma_from_active_tiles_bounds(n: u64, t: u64)
    requires
        n <= AT_MAX_TILES,
        t < AT_MAX_TILES,
    ensures
        spec_mask_contains_tile(spec_mask_from_active_tiles(n), t) <==> (t < n),
{
    if n == 0 {
        if t < 64 {
            lemma_u64_zero_mask_bit(t);
        } else {
            let s = sub(t, 64u64);
            assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
            lemma_u64_zero_mask_bit(s);
        }
    } else if n < 64 {
        if t < 64 {
            lemma_u64_active_mask_bit(n, t);
        } else {
            let s = sub(t, 64u64);
            assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
            lemma_u64_zero_mask_bit(s);
        }
    } else if n == 64 {
        if t < 64 {
            lemma_u64_full_mask_bit(t);
        } else {
            let s = sub(t, 64u64);
            assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
            lemma_u64_zero_mask_bit(s);
        }
    } else if n < AT_MAX_TILES {
        if t < 64 {
            lemma_u64_full_mask_bit(t);
        } else {
            let ns = sub(n, 64u64);
            let ts = sub(t, 64u64);
            assert(ns < 64 && ts < 64 && ((ts < ns) <==> (t < n))) by (bit_vector)
                requires n >= 64, n < 128, t >= 64, t < 128, ns == sub(n, 64u64), ts == sub(t, 64u64);
            lemma_u64_active_mask_bit(ns, ts);
        }
    } else {
        if t < 64 {
            lemma_u64_full_mask_bit(t);
        } else {
            let s = sub(t, 64u64);
            assert(s < 64) by (bit_vector) requires t >= 64, t < 128, s == sub(t, 64u64);
            lemma_u64_full_mask_bit(s);
        }
    }
}

/// Metatheorem 26 (M2 Subgrid Barriers): Per-tile strict monotonic sequence ordering.
/// For any two barriers i < j sharing any tile t, seq_id[i] < seq_id[j].
pub proof fn thm_subgrid_barriers_per_tile_strict_mono(
    barriers: Seq<SubgridBarrier>,
    active_mask: TileMask,
    req_bounded: bool,
    i: int,
    j: int,
    t: u64,
)
    requires
        spec_subgrid_barriers_safe(barriers, active_mask, req_bounded),
        0 <= i < j < barriers.len(),
        spec_mask_contains_tile(barriers[i].mask, t),
        spec_mask_contains_tile(barriers[j].mask, t),
    ensures
        barriers[i].seq_id > 0,
        barriers[i].seq_id < barriers[j].seq_id,
{
    lemma_mask_common_tile_implies_intersects(barriers[i].mask, barriers[j].mask, t);
}

/// Metatheorem 27 (M2 Subgrid Barriers): Zero out-of-grid tile references.
/// Every tile participating in any accepted subgrid barrier strictly satisfies t < active_tiles.
pub proof fn thm_subgrid_barriers_no_oob_tile(
    barriers: Seq<SubgridBarrier>,
    active_tiles: u64,
    req_bounded: bool,
    i: int,
    t: u64,
)
    requires
        active_tiles <= AT_MAX_TILES,
        spec_subgrid_barriers_safe(barriers, spec_mask_from_active_tiles(active_tiles), req_bounded),
        0 <= i < barriers.len(),
        spec_mask_contains_tile(barriers[i].mask, t),
    ensures
        t < active_tiles,
{
    assert(t < AT_MAX_TILES);
    let active_mask = spec_mask_from_active_tiles(active_tiles);
    lemma_mask_subset_implies_contains(barriers[i].mask, active_mask, t);
    lemma_from_active_tiles_bounds(active_tiles, t);
}

/// Metatheorem 28 (M2 Subgrid Barriers): Any empty-mask subgrid barrier is rejected.
pub proof fn thm_subgrid_barriers_reject_empty(
    barriers: Seq<SubgridBarrier>,
    active_mask: TileMask,
    req_bounded: bool,
    i: int,
)
    requires
        0 <= i < barriers.len(),
        barriers[i].mask.lo == 0 && barriers[i].mask.hi == 0,
    ensures
        !spec_subgrid_barriers_safe(barriers, active_mask, req_bounded),
{
    assert((0u64 | 0u64) == 0u64) by (bit_vector);
    assert(!spec_mask_is_non_empty(barriers[i].mask));
}

/// Metatheorem 29 (M2 Subgrid Barriers): Any unbounded subgrid barrier is rejected when required.
pub proof fn thm_subgrid_barriers_reject_unbounded(
    barriers: Seq<SubgridBarrier>,
    active_mask: TileMask,
    i: int,
)
    requires
        0 <= i < barriers.len(),
        !barriers[i].bounded_wait,
    ensures
        !spec_subgrid_barriers_safe(barriers, active_mask, true),
{}

/// Metatheorem 30 (M2 Subgrid Barriers): Disjoint subgrids (e.g. concurrent row barriers)
/// can legally share the same seq_id.
pub proof fn thm_subgrid_barriers_disjoint_same_seq_allowed()
    ensures
        spec_subgrid_barriers_safe(
            seq![
                SubgridBarrier { seq_id: 1, mask: TileMask { lo: 0x0FFFu64, hi: 0u64 }, bounded_wait: true },
                SubgridBarrier { seq_id: 1, mask: TileMask { lo: 0x00FF_F000u64, hi: 0u64 }, bounded_wait: true },
            ],
            spec_mask_from_active_tiles(120),
            true,
        ),
{
    let m0 = TileMask { lo: 0x0FFFu64, hi: 0u64 };
    let m1 = TileMask { lo: 0x00FF_F000u64, hi: 0u64 };
    let am = spec_mask_from_active_tiles(120);
    assert((0x0FFFu64 | 0u64) != 0u64) by (bit_vector);
    assert((0x00FF_F000u64 | 0u64) != 0u64) by (bit_vector);
    assert((0x0FFFu64 & !u64::MAX) == 0u64 && (0u64 & !am.hi) == 0u64) by (bit_vector);
    assert((0x00FF_F000u64 & !u64::MAX) == 0u64 && (0u64 & !am.hi) == 0u64) by (bit_vector);
    assert(((0x0FFFu64 & 0x00FF_F000u64) | (0u64 & 0u64)) == 0u64) by (bit_vector);
    assert(!spec_mask_intersects(m0, m1));
}

/// Inductive Path Lemma (M2 Collective DAG): By induction on path length k >= 1,
/// any directed path v_0 -> v_1 -> ... -> v_k across NoC0/NoC1/Credit satisfies
/// ranks[v_0] < ranks[v_k].
pub proof fn lemma_topo_rank_path_strict_increase(
    num_nodes: u32,
    ranks: Seq<u64>,
    edges: Seq<CollectiveEdge>,
    path: Seq<int>,
)
    requires
        spec_collective_dag_acyclic(num_nodes, ranks, edges),
        spec_is_directed_path(edges, path),
    ensures
        0 <= path[0] < ranks.len(),
        0 <= path[path.len() - 1] < ranks.len(),
        ranks[path[0]] < ranks[path[path.len() - 1]],
    decreases path.len(),
{
    let last = path.len() - 1;
    let prev = last - 1;
    assert(0 <= prev < path.len() - 1 && prev + 1 == last);
    assert(spec_edge_step(edges, path[prev], path[prev + 1]));
    let e = choose|e: int|
        0 <= e < edges.len()
        && edges[e].src as int == path[prev]
        && edges[e].dst as int == path[last];
    assert(edges[e].src < num_nodes && edges[e].dst < num_nodes);
    assert(ranks[path[prev]] < ranks[path[last]]);
    if path.len() > 2 {
        let prefix = path.subrange(0, last);
        assert forall|k: int| 0 <= k < prefix.len() - 1
            implies #[trigger] spec_edge_step(edges, prefix[k], prefix[k + 1])
        by {
            assert(prefix[k] == path[k]);
            assert(prefix[k + 1] == path[k + 1]);
        };
        lemma_topo_rank_path_strict_increase(num_nodes, ranks, edges, prefix);
        assert(prefix[0] == path[0]);
        assert(prefix[prefix.len() - 1] == path[last - 1]);
    }
}

/// Metatheorem 31 (M2 Graph-Theoretic Acyclicity Theorem):
/// If `check_collective_dag_acyclic` returns true, then NO directed cycle (v_0 == v_k, k >= 1)
/// can EVER exist across NoC0, NoC1, and Credit/Sync channels.
pub proof fn thm_topo_rank_forbids_cycles(
    num_nodes: u32,
    ranks: Seq<u64>,
    edges: Seq<CollectiveEdge>,
    cycle: Seq<int>,
)
    requires
        spec_collective_dag_acyclic(num_nodes, ranks, edges),
        spec_is_directed_path(edges, cycle),
    ensures
        cycle[0] != cycle[cycle.len() - 1],
{
    lemma_topo_rank_path_strict_increase(num_nodes, ranks, edges, cycle);
}

/// Metatheorem 32 (M2 Collective DAG): Any self-loop edge (src == dst) is rejected.
pub proof fn thm_collective_dag_rejects_self_loop(
    num_nodes: u32,
    ranks: Seq<u64>,
    edges: Seq<CollectiveEdge>,
    e: int,
)
    requires
        0 <= e < edges.len(),
        edges[e].src == edges[e].dst,
    ensures
        !spec_collective_dag_acyclic(num_nodes, ranks, edges),
{}

/// Metatheorem 33 (M2 Collective DAG): Any edge with invalid channel (noc_id > 2) is rejected.
pub proof fn thm_collective_dag_rejects_invalid_channel(
    num_nodes: u32,
    ranks: Seq<u64>,
    edges: Seq<CollectiveEdge>,
    e: int,
)
    requires
        0 <= e < edges.len(),
        edges[e].noc_id > COLLECTIVE_CH_CREDIT,
    ensures
        !spec_collective_dag_acyclic(num_nodes, ranks, edges),
{}

/// Metatheorem 34 (M2 TriscStepV2 HW Limit 1): Blackhole 32-entry TTI_REPLAY overflow is rejected.
pub proof fn thm_bh_trisc_v2_rejects_replay_overflow(st: TriscStepV2)
    requires
        st.replay_len > BH_REPLAY_BUF_MAX,
    ensures
        !spec_trisc_step_v2_safe(spec_bh_p150(), st),
{}

/// Metatheorem 35 (M2 TriscStepV2 HW Limit 2): Blackhole 65,536-datum BFP unpacker overflow
/// or non-multiple-of-4 substrip_k_tiles is rejected, and accepted steps fit within 65,536 datums.
pub proof fn thm_bh_trisc_v2_bfp_65536_limit(st: TriscStepV2)
    ensures
        (st.substrip_k_tiles == 0 || st.substrip_k_tiles > 256 || (st.substrip_k_tiles % 4) != 0)
            ==> !spec_trisc_step_v2_safe(spec_bh_p150(), st),
        spec_trisc_step_v2_safe(spec_bh_p150(), st)
            ==> (st.substrip_k_tiles as int) * 256 <= 65536,
{}

/// Metatheorem 36 (M2 TriscStepV2 HW Limit 3): Blackhole SETADCXX 64-row limit
/// (1 <= nt_rows <= 64 and nt_rows % 8 == 0) violation is rejected.
pub proof fn thm_bh_trisc_v2_rejects_setadcxx_64row_overflow(st: TriscStepV2)
    requires
        st.nt_rows == 0 || st.nt_rows > BH_SETADCXX_MAX_ROWS || (st.nt_rows % BH_SETADCXX_ROW_MULT) != 0,
    ensures
        !spec_trisc_step_v2_safe(spec_bh_p150(), st),
{}

/// Metatheorem 37 (M2 TriscStepV2 HW Limit 4): DST double-buffer non-aliasing theorem.
/// Accepted steps keep half 0 in [0..256) and half 1 in [256..512), strictly disjoint.
pub proof fn thm_bh_trisc_v2_dst_halves_disjoint(st: TriscStepV2)
    requires
        spec_trisc_step_v2_safe(spec_bh_p150(), st),
    ensures
        spec_ranges_disjoint(0, st.dst_rows_half0 as int, 256, 256 + (st.dst_rows_half1 as int)),
        256 + (st.dst_rows_half1 as int) <= 512,
{}

/// Metatheorem 38 (M2 TriscStepV2 HW Limit 4b): DST double-buffer overflow (>256 rows/half) is rejected.
pub proof fn thm_bh_trisc_v2_rejects_dst_overflow(st: TriscStepV2)
    requires
        st.dst_rows_half0 > BH_DST_HALF_MAX_ROWS || st.dst_rows_half1 > BH_DST_HALF_MAX_ROWS,
    ensures
        !spec_trisc_step_v2_safe(spec_bh_p150(), st),
{}

/// Metatheorem 39 (M2 TriscStepV2 HW Limit 5): Unsupported PACR output format (not in {0,5,6,7}) is rejected.
pub proof fn thm_bh_trisc_v2_rejects_unsupported_pack_fmt(st: TriscStepV2)
    requires
        !spec_pack_format_valid(st.out_format),
    ensures
        !spec_trisc_step_v2_safe(spec_bh_p150(), st),
{}

/// Metatheorem 40 (M2 TriscStepV2 HW Limit 6): TRISC0/1/2 trip mismatch, multi-producer CB,
/// or unbounded wait is rejected on Blackhole.
pub proof fn thm_bh_trisc_v2_rejects_trip_cb_or_wait_violation(st: TriscStepV2)
    requires
        st.t0_trips != st.t1_trips
            || st.t1_trips != st.t2_trips
            || !st.single_cb_producer
            || !st.bounded_wait,
    ensures
        !spec_trisc_step_v2_safe(spec_bh_p150(), st),
{}

/// Metatheorem 41 (M2 SUMMA 2D): Disjoint 2D grid ownership theorem.
/// Distinct (r1, c1) != (r2, c2) in [0, p_rows) x [0, p_cols) map injectively to distinct
/// tile IDs strictly inside [0, active_tiles).
pub proof fn thm_summa_2d_disjoint_grid_ownership(
    s: Summa2DSpec,
    r1: int,
    c1: int,
    r2: int,
    c2: int,
)
    requires
        spec_summa_2d_safe(s),
        0 <= r1 < s.p_rows as int,
        0 <= c1 < s.p_cols as int,
        0 <= r2 < s.p_rows as int,
        0 <= c2 < s.p_cols as int,
        r1 != r2 || c1 != c2,
    ensures
        0 <= spec_summa_tile_id(s, r1, c1) < s.active_tiles as int,
        0 <= spec_summa_tile_id(s, r2, c2) < s.active_tiles as int,
        spec_summa_tile_id(s, r1, c1) != spec_summa_tile_id(s, r2, c2),
{
    let pc = s.p_cols as int;
    assert(r1 + 1 <= s.p_rows as int);
    assert(r2 + 1 <= s.p_rows as int);
    assert(r1 * pc + c1 < (r1 + 1) * pc && (r1 + 1) * pc <= (s.p_rows as int) * pc)
        by (nonlinear_arith)
        requires 0 <= r1, r1 + 1 <= s.p_rows as int, 0 <= c1 < pc;
    assert(r2 * pc + c2 < (r2 + 1) * pc && (r2 + 1) * pc <= (s.p_rows as int) * pc)
        by (nonlinear_arith)
        requires 0 <= r2, r2 + 1 <= s.p_rows as int, 0 <= c2 < pc;
    if r1 < r2 {
        assert(r1 * pc + c1 < (r1 + 1) * pc && (r1 + 1) * pc <= r2 * pc)
            by (nonlinear_arith)
            requires r1 + 1 <= r2, 0 <= c1 < pc;
    } else if r2 < r1 {
        assert(r2 * pc + c2 < (r2 + 1) * pc && (r2 + 1) * pc <= r1 * pc)
            by (nonlinear_arith)
            requires r2 + 1 <= r1, 0 <= c2 < pc;
    }
}

/// Metatheorem 42 (M2 SUMMA 2D): Dual-NoC A/W multicast isolation theorem.
/// Accepted SUMMA plans strictly isolate A multicast on NoC 0 and W multicast on NoC 1.
pub proof fn thm_summa_2d_dual_noc_isolation(s: Summa2DSpec)
    ensures
        spec_summa_2d_safe(s) ==> (s.a_mcast_noc == 0 && s.w_mcast_noc == 1 && s.a_mcast_noc != s.w_mcast_noc),
        (s.a_mcast_noc == s.w_mcast_noc || s.a_mcast_noc != 0 || s.w_mcast_noc != 1) ==> !spec_summa_2d_safe(s),
{}

/// Metatheorem 43 (M2 SUMMA 2D): Double-buffered L1 fit and positive block bounds.
pub proof fn thm_summa_2d_l1_and_blocks_safe(s: Summa2DSpec)
    requires
        spec_summa_2d_safe(s),
    ensures
        s.l1_buf_bytes <= s.l1_budget,
        s.m_blocks >= 1 && s.n_blocks >= 1 && s.k_blocks >= 1,
{}

/// Exact Balanced Partition Lemma (M2 Spatial Halo 2D):
/// Row strips [row_start(r), row_end(r)) form an exact contiguous partition of [0, h_in)
/// with every strip having between min_local_rows and max_local_rows rows.
pub proof fn lemma_spatial_halo_partition_exact(s: SpatialHaloSpec, r: int)
    requires
        s.grid_rows >= 1,
        s.h_in >= s.grid_rows,
        0 <= r < s.grid_rows as int,
    ensures
        spec_halo_row_start(s, 0) == 0,
        spec_halo_row_end(s, (s.grid_rows as int) - 1) == s.h_in as int,
        0 <= spec_halo_row_start(s, r),
        spec_halo_row_start(s, r) < spec_halo_row_end(s, r),
        spec_halo_row_end(s, r) <= s.h_in as int,
        spec_halo_min_local_rows(s) <= spec_halo_row_count(s, r),
        spec_halo_row_count(s, r) <= spec_halo_max_local_rows(s),
        (r + 1 < s.grid_rows as int) ==> spec_halo_row_end(s, r) == spec_halo_row_start(s, r + 1),
{
    let g = s.grid_rows as int;
    let h = s.h_in as int;
    let q = spec_halo_min_local_rows(s);
    let rem = spec_halo_rem(s);
    assert(h == g * q + rem && 0 <= rem < g && q >= 1) by (nonlinear_arith)
        requires g >= 1, h >= g, q == h / g, rem == h % g;
    assert(rem * (q + 1) + (g - rem) * q == h) by (nonlinear_arith)
        requires h == g * q + rem;

    // Start of tile 0
    if 0 < rem {
        assert(0 * (q + 1) == 0);
    } else {
        assert(rem == 0);
        assert(rem * (q + 1) + (0 - rem) * q == 0);
    }

    // Endpoint of last tile g - 1
    if g - 1 < rem {
        assert(false);
    } else {
        assert(rem * (q + 1) + ((g - 1) - rem) * q + q == h) by (nonlinear_arith)
            requires rem * (q + 1) + (g - rem) * q == h;
    }

    // Bounds for tile r
    if r < rem {
        assert(0 <= r * (q + 1)) by (nonlinear_arith) requires 0 <= r, q >= 1;
        assert(r * (q + 1) + (q + 1) == (r + 1) * (q + 1)) by (nonlinear_arith);
        assert((r + 1) * (q + 1) <= rem * (q + 1)) by (nonlinear_arith)
            requires r + 1 <= rem, q >= 1;
        assert(rem * (q + 1) <= h) by (nonlinear_arith)
            requires rem * (q + 1) + (g - rem) * q == h, g - rem >= 0, q >= 1;
    } else {
        assert(0 <= rem * (q + 1) + (r - rem) * q) by (nonlinear_arith)
            requires 0 <= rem, r >= rem, q >= 1;
        assert(rem * (q + 1) + (r - rem) * q + q == rem * (q + 1) + (r + 1 - rem) * q) by (nonlinear_arith);
        assert(rem * (q + 1) + (r + 1 - rem) * q <= rem * (q + 1) + (g - rem) * q) by (nonlinear_arith)
            requires r + 1 <= g, q >= 1;
    }

    // Contiguity r -> r + 1
    if r + 1 < g {
        if r + 1 < rem {
            assert(r * (q + 1) + (q + 1) == (r + 1) * (q + 1)) by (nonlinear_arith);
        } else if r + 1 == rem {
            assert(r * (q + 1) + (q + 1) == rem * (q + 1) + ((r + 1) - rem) * q) by (nonlinear_arith)
                requires r + 1 == rem;
        } else {
            assert(rem * (q + 1) + (r - rem) * q + q == rem * (q + 1) + ((r + 1) - rem) * q) by (nonlinear_arith);
        }
    }
}

/// Metatheorem 44 (M2 Spatial Halo 2D): 1-hop neighbor containment and L1 budget soundness.
/// For every tile r, top/bottom 1-hop halo reads stay strictly inside immediate neighbors
/// r-1 and r+1 within [0, h_in), and the padded strip fits inside 16-byte aligned L1.
pub proof fn thm_spatial_halo_1hop_neighbor_and_l1_bounds(s: SpatialHaloSpec, r: int)
    requires
        spec_spatial_halo_safe(s),
        0 <= r < s.grid_rows as int,
    ensures
        0 <= spec_halo_row_start(s, r) && spec_halo_row_end(s, r) <= s.h_in as int,
        r > 0 ==> (
            0 <= spec_halo_row_start(s, r - 1)
            && spec_halo_row_start(s, r - 1) <= spec_halo_row_start(s, r) - (s.halo_top as int)
            && spec_halo_row_start(s, r) - (s.halo_top as int) <= spec_halo_row_start(s, r)
        ),
        r + 1 < s.grid_rows as int ==> (
            spec_halo_row_end(s, r) <= spec_halo_row_end(s, r) + (s.halo_bottom as int)
            && spec_halo_row_end(s, r) + (s.halo_bottom as int) <= spec_halo_row_end(s, r + 1)
            && spec_halo_row_end(s, r) + (s.halo_bottom as int) <= s.h_in as int
        ),
        (spec_halo_row_count(s, r) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)
            <= (s.l1_budget as int),
        ((spec_halo_row_count(s, r) + (s.halo_top as int) + (s.halo_bottom as int)) * (s.row_bytes as int)) % 16 == 0,
{
    lemma_spatial_halo_partition_exact(s, r);
    if r > 0 {
        lemma_spatial_halo_partition_exact(s, r - 1);
    }
    if r + 1 < s.grid_rows as int {
        lemma_spatial_halo_partition_exact(s, r + 1);
    }
    let cnt = spec_halo_row_count(s, r);
    let max_cnt = spec_halo_max_local_rows(s);
    let tot = cnt + (s.halo_top as int) + (s.halo_bottom as int);
    let max_tot = max_cnt + (s.halo_top as int) + (s.halo_bottom as int);
    assert(tot * (s.row_bytes as int) <= max_tot * (s.row_bytes as int)) by (nonlinear_arith)
        requires cnt <= max_cnt, tot == cnt + (s.halo_top as int) + (s.halo_bottom as int),
                 max_tot == max_cnt + (s.halo_top as int) + (s.halo_bottom as int),
                 s.row_bytes > 0;
    assert(tot >= 0);
    lemma_mul_mod_zero(tot as nat, s.row_bytes as int, 16);
}

/// Metatheorem 45 (M2 Spatial Halo 2D): Any halo exceeding min_local_rows (crossing past 1 hop) is rejected.
pub proof fn thm_spatial_halo_rejects_excessive_halo(s: SpatialHaloSpec)
    requires
        s.grid_rows >= 1,
        (s.halo_top as int) > spec_halo_min_local_rows(s)
            || (s.halo_bottom as int) > spec_halo_min_local_rows(s),
    ensures
        !spec_spatial_halo_safe(s),
{}

/// Metatheorem 46 (M2 Spatial Halo 2D): Non-16B-aligned row_bytes or insufficient grid/L1 is rejected.
pub proof fn thm_spatial_halo_rejects_unaligned_or_small_l1(s: SpatialHaloSpec)
    requires
        s.grid_rows == 0 || s.h_in < s.grid_rows || s.row_bytes == 0 || (s.row_bytes % 16) != 0,
    ensures
        !spec_spatial_halo_safe(s),
{}

// =============================================================================
// Universal Unbounded (∀) Blackhole p150 v0.4 (M3) Safety Metatheorems
// (Zero Axioms, Zero Assumes, Zero Admits, Zero external_body)
// =============================================================================

/// Helper divisibility transitivity lemma: if a % m == 0 and m % d == 0 (m, d > 0), then a % d == 0.
pub proof fn lemma_divisibility_trans(a: int, m: int, d: int)
    requires
        d > 0,
        m > 0,
        a % m == 0,
        m % d == 0,
    ensures
        a % d == 0,
{
    let q1 = a / m;
    let q2 = m / d;
    assert(a == q1 * m && m == q2 * d) by (nonlinear_arith)
        requires d > 0, m > 0, a % m == 0, m % d == 0, q1 == a / m, q2 == m / d;
    assert(a == (q1 * q2) * d) by (nonlinear_arith)
        requires a == q1 * m, m == q2 * d;
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q1 * q2, d);
}

/// Metatheorem 47 (M3 OverlayOpV2): Active-slot non-clobbering theorem.
/// Any accepted double-buffered overlay loads into a slot strictly disjoint from
/// the currently executing slot (`prev_executing_slot` when `<= 1`).
pub proof fn thm_bh_overlay_v2_never_clobbers_active_slot(ov: OverlayOpV2)
    requires
        spec_overlay_op_v2_safe(spec_bh_p150(), ov),
    ensures
        ov.slot_idx <= 1,
        ov.slot_idx != ov.prev_executing_slot,
        ov.prev_executing_slot <= 1 ==> spec_ranges_disjoint(
            spec_overlay_slot_addr(ov, ov.slot_idx),
            spec_overlay_slot_addr(ov, ov.slot_idx) + (ov.slot_bytes as int),
            spec_overlay_slot_addr(ov, ov.prev_executing_slot),
            spec_overlay_slot_addr(ov, ov.prev_executing_slot) + (ov.slot_bytes as int),
        ),
{
    if ov.prev_executing_slot <= 1 {
        if ov.slot_idx == 0 {
            assert(ov.prev_executing_slot == 1);
        } else {
            assert(ov.slot_idx == 1);
            assert(ov.prev_executing_slot == 0);
        }
    }
}

/// Metatheorem 48 (M3 OverlayOpV2): Loading over the currently executing slot is rejected.
pub proof fn thm_bh_overlay_v2_rejects_active_slot_clobber(ov: OverlayOpV2)
    requires
        ov.slot_idx == ov.prev_executing_slot,
    ensures
        !spec_overlay_op_v2_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 49 (M3 OverlayOpV2): Out-of-range slot index (> 1) is rejected.
pub proof fn thm_bh_overlay_v2_rejects_invalid_slot_idx(ov: OverlayOpV2)
    requires
        ov.slot_idx > 1,
    ensures
        !spec_overlay_op_v2_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 50 (M3 OverlayOpV2): 48 KiB (49,152 B) overlay slot cap & positive load soundness.
pub proof fn thm_bh_overlay_v2_48k_size_cap(ov: OverlayOpV2)
    ensures
        spec_overlay_op_v2_safe(spec_bh_p150(), ov)
            ==> (0 < ov.load_bytes && ov.load_bytes <= ov.slot_bytes && ov.slot_bytes <= 49_152),
        (ov.load_bytes == 0 || ov.load_bytes > ov.slot_bytes || ov.slot_bytes == 0 || ov.slot_bytes > 49_152)
            ==> !spec_overlay_op_v2_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 51 (M3 OverlayOpV2): Missing `RISCV_IC_INVALIDATE` is rejected on Blackhole.
pub proof fn thm_bh_overlay_v2_rejects_missing_icache_inv(ov: OverlayOpV2)
    requires
        !ov.emits_icache_invalidate,
    ensures
        !spec_overlay_op_v2_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 52 (M3 OverlayOpV2): Disjoint, 16B-aligned slots protected from ARC scratch `[0x10, 0x20)`.
pub proof fn thm_bh_overlay_v2_slots_disjoint_and_arc_safe(ov: OverlayOpV2)
    requires
        spec_overlay_op_v2_safe(spec_bh_p150(), ov),
    ensures
        spec_ranges_disjoint(
            ov.slot0_addr as int,
            (ov.slot0_addr as int) + (ov.slot_bytes as int),
            ov.slot1_addr as int,
            (ov.slot1_addr as int) + (ov.slot_bytes as int),
        ),
        spec_ranges_disjoint(ov.slot0_addr as int, (ov.slot0_addr as int) + (ov.slot_bytes as int), 0x10, 0x20),
        spec_ranges_disjoint(ov.slot1_addr as int, (ov.slot1_addr as int) + (ov.slot_bytes as int), 0x10, 0x20),
        ov.slot0_addr % 16 == 0,
        ov.slot1_addr % 16 == 0,
        ov.slot_bytes % 16 == 0,
        (ov.slot0_addr as int) + (ov.slot_bytes as int) <= 0x18_0000,
        (ov.slot1_addr as int) + (ov.slot_bytes as int) <= 0x18_0000,
{}

/// Metatheorem 53 (M3 OverlayOpV2): Overlapping slots, unaligned slots, or ARC scratch overlap is rejected.
pub proof fn thm_bh_overlay_v2_rejects_slot_overlap_or_unaligned(ov: OverlayOpV2)
    requires
        (ov.slot0_addr % 16) != 0
            || (ov.slot1_addr % 16) != 0
            || (ov.slot_bytes % 16) != 0
            || ov.slot0_addr < 0x20
            || ov.slot1_addr < 0x20
            || !spec_ranges_disjoint(
                ov.slot0_addr as int,
                (ov.slot0_addr as int) + (ov.slot_bytes as int),
                ov.slot1_addr as int,
                (ov.slot1_addr as int) + (ov.slot_bytes as int),
            ),
    ensures
        !spec_overlay_op_v2_safe(spec_bh_p150(), ov),
{}

/// Metatheorem 54 (M3 OverlayOpV2): Ping-pong step alternation `slot_idx = k % 2` NEVER clobbers
/// the active code slot for any unbounded step `k: nat`.
pub proof fn thm_bh_overlay_v2_ping_pong_alternation_safe(k: nat)
    ensures
        ({
            let slot_idx: u8 = (k % 2) as u8;
            let prev_slot: u8 = if k == 0 { 255u8 } else { ((k - 1) % 2) as u8 };
            slot_idx <= 1 && slot_idx != prev_slot
        }),
{
    if k > 0 {
        let m = k % 2;
        let pm = (k - 1) % 2;
        assert((m == 0 && pm == 1) || (m == 1 && pm == 0));
    }
}

/// Metatheorem 55 (M3 Tier3ActivationSpec): All 6 pairs of the 4 L1 zones are pairwise disjoint
/// and strictly contained inside `[arena_base, arena_end)`.
pub proof fn thm_tier3_4zone_all_pairs_disjoint(spec: TargetSpecCore, t: Tier3ActivationSpec)
    requires
        spec_tier3_activation_safe(spec, t),
    ensures
        spec_tier3_4zone_all_pairs_disjoint(t),
        t.arena_base <= t.z1_base && t.z1_end <= t.arena_end,
        t.arena_base <= t.z2_base && t.z2_end <= t.arena_end,
        t.arena_base <= t.z3_base && t.z3_end <= t.arena_end,
        t.arena_base <= t.z4_base && t.z4_end <= t.arena_end,
{}

/// Metatheorem 56 (M3 Tier3ActivationSpec): Total bytes across all 4 zones never exceed the arena,
/// and every zone size is aligned to both `t.l1_align` and hardware `spec.l1_align`.
pub proof fn thm_tier3_4zone_sum_and_alignment(spec: TargetSpecCore, t: Tier3ActivationSpec)
    requires
        spec_tier3_activation_safe(spec, t),
    ensures
        ((t.z1_end as int) - (t.z1_base as int))
            + ((t.z2_end as int) - (t.z2_base as int))
            + ((t.z3_end as int) - (t.z3_base as int))
            + ((t.z4_end as int) - (t.z4_base as int))
            <= (t.arena_end as int) - (t.arena_base as int),
        ((t.z1_end as int) - (t.z1_base as int)) % (spec.l1_align as int) == 0,
        ((t.z2_end as int) - (t.z2_base as int)) % (spec.l1_align as int) == 0,
        ((t.z3_end as int) - (t.z3_base as int)) % (spec.l1_align as int) == 0,
        ((t.z4_end as int) - (t.z4_base as int)) % (spec.l1_align as int) == 0,
{
    let a = t.l1_align as int;
    let hw = spec.l1_align as int;
    lemma_mod_sub_zero(t.z1_end as int, t.z1_base as int, a);
    lemma_mod_sub_zero(t.z2_end as int, t.z2_base as int, a);
    lemma_mod_sub_zero(t.z3_end as int, t.z3_base as int, a);
    lemma_mod_sub_zero(t.z4_end as int, t.z4_base as int, a);
    lemma_divisibility_trans((t.z1_end as int) - (t.z1_base as int), a, hw);
    lemma_divisibility_trans((t.z2_end as int) - (t.z2_base as int), a, hw);
    lemma_divisibility_trans((t.z3_end as int) - (t.z3_base as int), a, hw);
    lemma_divisibility_trans((t.z4_end as int) - (t.z4_base as int), a, hw);
}

/// Metatheorem 57 (M3 Tier3ActivationSpec): All 4 L1 zones are disjoint from Blackhole ARC scratch `[0x10, 0x20)`.
pub proof fn thm_tier3_4zone_arc_scratch_protected(t: Tier3ActivationSpec)
    requires
        spec_tier3_activation_safe(spec_bh_p150(), t),
    ensures
        spec_ranges_disjoint(t.z1_base as int, t.z4_end as int, 0x10, 0x20),
        t.z4_end <= 0x18_0000,
{}

/// Metatheorem 58 (M3 Tier3ActivationSpec): Overlapping or out-of-order 4-Zone boundaries are rejected.
pub proof fn thm_tier3_rejects_zone_overlap(t: Tier3ActivationSpec)
    requires
        t.arena_base > t.z1_base
            || t.z1_base > t.z1_end
            || t.z1_end > t.z2_base
            || t.z2_base > t.z2_end
            || t.z2_end > t.z3_base
            || t.z3_base > t.z3_end
            || t.z3_end > t.z4_base
            || t.z4_base > t.z4_end
            || t.z4_end > t.arena_end,
    ensures
        !spec_tier3_activation_safe(spec_bh_p150(), t),
{}

/// Metatheorem 59 (M3 Tier3ActivationSpec): Any unaligned 4-Zone boundary is rejected.
pub proof fn thm_tier3_rejects_unaligned_zone(t: Tier3ActivationSpec)
    requires
        t.l1_align > 0,
        (t.arena_base % t.l1_align) != 0
            || (t.arena_end % t.l1_align) != 0
            || (t.z1_base % t.l1_align) != 0
            || (t.z1_end % t.l1_align) != 0
            || (t.z2_base % t.l1_align) != 0
            || (t.z2_end % t.l1_align) != 0
            || (t.z3_base % t.l1_align) != 0
            || (t.z3_end % t.l1_align) != 0
            || (t.z4_base % t.l1_align) != 0
            || (t.z4_end % t.l1_align) != 0,
    ensures
        !spec_tier3_activation_safe(spec_bh_p150(), t),
{}

/// Metatheorem 60 (M3 Tier3ActivationSpec): Strict Dual-NoC separation (NoC 1 spill WRITE, NoC 0 load READ).
pub proof fn thm_tier3_dual_noc_isolation(t: Tier3ActivationSpec)
    ensures
        spec_tier3_activation_safe(spec_bh_p150(), t)
            ==> (t.spill_noc_id == 1 && t.load_noc_id == 0 && t.spill_noc_id != t.load_noc_id),
        (t.spill_noc_id != 1 || t.load_noc_id != 0)
            ==> !spec_tier3_activation_safe(spec_bh_p150(), t),
{}

/// Metatheorem 61 (M3 Tier3ActivationSpec): Design (A) read-landing guard soundness on NoC 0 prefetch.
/// Rejects `NONE`, `OUTSTANDING_ID`, `WR_ACK`, and mismatched `GLOBAL_LANDED_NOC1`.
pub proof fn thm_tier3_load_design_a_guard_sound(t: Tier3ActivationSpec)
    ensures
        spec_tier3_activation_safe(spec_bh_p150(), t)
            ==> (t.load_guard_kind == GUARD_GLOBAL_LANDED || t.load_guard_kind == GUARD_GLOBAL_LANDED_NOC0),
        (t.load_guard_kind == GUARD_NONE
            || t.load_guard_kind == GUARD_OUTSTANDING_ID
            || t.load_guard_kind == GUARD_WR_ACK
            || t.load_guard_kind == GUARD_GLOBAL_LANDED_NOC1)
            ==> !spec_tier3_activation_safe(spec_bh_p150(), t),
{}

/// Metatheorem 62 (M3 Tier3ActivationSpec): SYS-1419 >=2 KiB + 64B alignment implies full
/// bulk 16 KiB tail-safe chunking termination with zero sub-2 KiB tails on Blackhole p150.
pub proof fn thm_tier3_dram_sys1419_and_bulk_chunks_safe(t: Tier3ActivationSpec)
    requires
        spec_tier3_activation_safe(spec_bh_p150(), t),
    ensures
        t.dram_bytes >= 2048,
        (t.dram_bytes % 64) == 0,
        (t.dram_offset % 64) == 0,
        spec_dram_all_chunks_safe(t.dram_bytes as int, 16384, 2048, 64),
{
    lemma_divisibility_trans(t.dram_bytes as int, t.dram_align as int, 64);
    lemma_divisibility_trans(t.dram_offset as int, t.dram_align as int, 64);
    thm_sys1419_tail_chunk_all_safe(t.dram_bytes as int, 16384, 2048, 64);
}

/// Metatheorem 63 (M3 Tier3ActivationSpec): Undersized (< dram_min_req) or unaligned DRAM spill/load is rejected.
pub proof fn thm_tier3_rejects_sys1419_or_unaligned_dram(t: Tier3ActivationSpec)
    requires
        t.dram_align > 0,
        t.dram_bytes < t.dram_min_req
            || t.dram_bytes < 2048
            || (t.dram_bytes % t.dram_align) != 0
            || (t.dram_offset % t.dram_align) != 0,
    ensures
        !spec_tier3_activation_safe(spec_bh_p150(), t),
{}

/// Metatheorem 64 (M3 Tier3ActivationSpec): Canonical Blackhole p150 4-Zone layout `[0x30000, 0x16E000)` is valid.
pub proof fn thm_bh_p150_canonical_tier3_valid()
    ensures
        spec_tier3_activation_safe(spec_bh_p150(), spec_bh_p150_canonical_tier3()),
        spec_tier3_4zone_all_pairs_disjoint(spec_bh_p150_canonical_tier3()),
{}

/// Metatheorem 65 (M3 Bfp2SparseSpec): Any format outside `{5=BF16, 6=BFP8, 7=BFP4, 15=BFP2}` is rejected.
pub proof fn thm_bfp2_rejects_invalid_format(s: Bfp2SparseSpec)
    requires
        !spec_bfp2_weight_format_valid(s.weight_fmt),
    ensures
        !spec_bfp2_sparse_safe(s),
{}

/// Metatheorem 66 (M3 Bfp2SparseSpec): Native BFP2 (`weight_fmt == 15`) exact `80 B/face`
/// sizing, 320B 4-tile alignment, and strict byte reduction vs BFP4 (144 B) and BFP8 (272 B).
pub proof fn thm_bfp2_exact_80b_face_and_compression(s: Bfp2SparseSpec)
    requires
        spec_bfp2_sparse_safe(s),
        s.weight_fmt == PACK_FMT_BFP2,
    ensures
        (s.strip_bytes as int) == (s.k_tiles as int) * 80,
        (s.strip_bytes as int) % 320 == 0,
        (s.strip_bytes as int) < (s.k_tiles as int) * 144,
        (s.strip_bytes as int) < (s.k_tiles as int) * 272,
{
    let q = (s.k_tiles as int) / 4;
    assert((s.k_tiles as int) == q * 4) by (nonlinear_arith)
        requires s.k_tiles >= 4, (s.k_tiles % 4) == 0, q == (s.k_tiles as int) / 4;
    assert((s.strip_bytes as int) == q * 320) by (nonlinear_arith)
        requires (s.strip_bytes as int) == (s.k_tiles as int) * 80, (s.k_tiles as int) == q * 4;
    assert((q * 320) % 320 == 0) by (nonlinear_arith);
    assert((s.k_tiles as int) * 80 < (s.k_tiles as int) * 144) by (nonlinear_arith)
        requires s.k_tiles >= 4;
    assert((s.k_tiles as int) * 80 < (s.k_tiles as int) * 272) by (nonlinear_arith)
        requires s.k_tiles >= 4;
}

/// Metatheorem 67 (M3 Bfp2SparseSpec): BFP2 strip byte mismatch (`strip_bytes != k_tiles * 80`) is rejected.
pub proof fn thm_bfp2_rejects_strip_bytes_mismatch(s: Bfp2SparseSpec)
    requires
        s.weight_fmt == PACK_FMT_BFP2,
        (s.strip_bytes as int) != (s.k_tiles as int) * 80,
    ensures
        !spec_bfp2_sparse_safe(s),
{}

/// Metatheorem 68 (M3 Bfp2SparseSpec): Invalid `k_tiles` (< 4 or not multiple of 4) is rejected.
pub proof fn thm_bfp2_rejects_invalid_k_tiles(s: Bfp2SparseSpec)
    requires
        s.k_tiles < 4 || (s.k_tiles % 4) != 0,
    ensures
        !spec_bfp2_sparse_safe(s),
{}

/// Metatheorem 69 (M3 Bfp2SparseSpec): Block-16 Walsh-Hadamard rotation (`H_16`) dim must be 0 or 16.
pub proof fn thm_bfp2_hadamard_block_dim_0_or_16(s: Bfp2SparseSpec)
    ensures
        spec_bfp2_sparse_safe(s) ==> (s.hadamard_block_dim == 0 || s.hadamard_block_dim == 16),
        (s.hadamard_block_dim != 0 && s.hadamard_block_dim != 16) ==> !spec_bfp2_sparse_safe(s),
{}

/// Metatheorem 70 (M3 Bfp2SparseSpec): Physical 16x16 block-sparsity bounds (`1 <= total_blocks`, `active <= total`).
pub proof fn thm_bfp2_sparse_block_bounds(s: Bfp2SparseSpec)
    ensures
        spec_bfp2_sparse_safe(s) ==> (s.total_blocks >= 1 && s.active_blocks <= s.total_blocks),
        (s.total_blocks == 0 || s.active_blocks > s.total_blocks) ==> !spec_bfp2_sparse_safe(s),
{}

/// Metatheorem 71 (M3 Sparse Block Indices): Strictly increasing indices imply global pairwise uniqueness & in-bounds.
pub proof fn thm_sparse_indices_strict_order_and_unique(
    total_blocks: u64,
    active_blocks: u64,
    idxs: Seq<u64>,
    i: int,
    j: int,
)
    requires
        spec_sparse_block_indices_safe(total_blocks, active_blocks, idxs),
        0 <= i < idxs.len(),
        0 <= j < idxs.len(),
        i != j,
    ensures
        idxs[i] < total_blocks,
        idxs[j] < total_blocks,
        idxs[i] != idxs[j],
        i < j ==> idxs[i] < idxs[j],
{
    if i < j {
        assert(idxs[i] < idxs[j]);
    } else {
        assert(idxs[j] < idxs[i]);
    }
}

/// Metatheorem 72 (M3 Sparse Block Indices): Duplicate or unsorted indices are always rejected.
pub proof fn thm_sparse_indices_rejects_dup_or_unsorted(
    total_blocks: u64,
    active_blocks: u64,
    idxs: Seq<u64>,
    i: int,
    j: int,
)
    requires
        0 <= i < j < idxs.len(),
        idxs[i] >= idxs[j],
    ensures
        !spec_sparse_block_indices_safe(total_blocks, active_blocks, idxs),
{}

/// Metatheorem 73 (M3 Sparse Block Indices): Out-of-bounds index or length mismatch is rejected.
pub proof fn thm_sparse_indices_rejects_oob_or_len_mismatch(
    total_blocks: u64,
    active_blocks: u64,
    idxs: Seq<u64>,
    i: int,
)
    requires
        (0 <= i < idxs.len() && idxs[i] >= total_blocks)
            || idxs.len() != active_blocks as int,
    ensures
        !spec_sparse_block_indices_safe(total_blocks, active_blocks, idxs),
{}

/// Inductive Pigeonhole Lower Bound Lemma: Any strictly increasing sequence of u64s satisfies `idxs[i] >= i`.
pub proof fn lemma_sparse_strict_mono_lower_bound(idxs: Seq<u64>, i: int)
    requires
        forall|a: int, b: int| 0 <= a < b < idxs.len() ==> idxs[a] < idxs[b],
        0 <= i < idxs.len(),
    ensures
        (idxs[i] as int) >= i,
    decreases i,
{
    if i > 0 {
        lemma_sparse_strict_mono_lower_bound(idxs, i - 1);
        assert(idxs[i - 1] < idxs[i]);
    }
}

/// Metatheorem 74 (M3 Sparse Block Indices Pigeonhole Compression Soundness):
/// Any strictly increasing in-bounds sparse block index list necessarily satisfies `idxs.len() <= total_blocks`
/// and `idxs[i] >= i` for every position `i`.
pub proof fn thm_sparse_indices_pigeonhole_bound(
    total_blocks: u64,
    active_blocks: u64,
    idxs: Seq<u64>,
)
    requires
        spec_sparse_block_indices_safe(total_blocks, active_blocks, idxs),
    ensures
        idxs.len() <= total_blocks as int,
        forall|i: int| 0 <= i < idxs.len() ==> (#[trigger] idxs[i] as int) >= i,
{
    assert forall|i: int| 0 <= i < idxs.len() implies (#[trigger] idxs[i] as int) >= i by {
        lemma_sparse_strict_mono_lower_bound(idxs, i);
    };
    if idxs.len() > 0 {
        let last = idxs.len() - 1;
        lemma_sparse_strict_mono_lower_bound(idxs, last);
        assert(idxs[last] < total_blocks);
    }
}

/// Metatheorem 75 (M3 Physical 16x16 Block Sparsity): Active BFP2 block footprint never exceeds dense footprint.
pub proof fn thm_bfp2_sparse_footprint_bound(s: Bfp2SparseSpec)
    requires
        spec_bfp2_sparse_safe(s),
    ensures
        (s.active_blocks as int) * (BH_BFP2_FACE_BYTES as int)
            <= (s.total_blocks as int) * (BH_BFP2_FACE_BYTES as int),
{
    assert((s.active_blocks as int) * 80 <= (s.total_blocks as int) * 80) by (nonlinear_arith)
        requires s.active_blocks <= s.total_blocks;
}

/// Metatheorem 76 (M3 End-to-End Composition): Accepted v0.4 schedule guarantees all OverlayOpV2,
/// Tier3ActivationSpec, and Bfp2SparseSpec universal Blackhole safety invariants simultaneously.
pub proof fn thm_verify_v4_implies_overlay_tier3_bfp2_safe(
    ovs_v2: Seq<OverlayOpV2>,
    tier3: Seq<Tier3ActivationSpec>,
    bfp2: Seq<Bfp2SparseSpec>,
    i_ov: int,
    i_t3: int,
    i_b2: int,
)
    requires
        spec_overlays_v2_safe(spec_bh_p150(), ovs_v2),
        spec_tier3_activations_safe(spec_bh_p150(), tier3),
        spec_bfp2_sparse_specs_safe(bfp2),
        0 <= i_ov < ovs_v2.len(),
        0 <= i_t3 < tier3.len(),
        0 <= i_b2 < bfp2.len(),
    ensures
        ovs_v2[i_ov].slot_idx <= 1 && ovs_v2[i_ov].slot_idx != ovs_v2[i_ov].prev_executing_slot,
        ovs_v2[i_ov].load_bytes <= BH_OVERLAY_SLOT_MAX_BYTES && ovs_v2[i_ov].emits_icache_invalidate,
        spec_tier3_4zone_all_pairs_disjoint(tier3[i_t3]),
        tier3[i_t3].spill_noc_id == 1 && tier3[i_t3].load_noc_id == 0,
        spec_dram_all_chunks_safe(tier3[i_t3].dram_bytes as int, 16384, 2048, 64),
        spec_bfp2_weight_format_valid(bfp2[i_b2].weight_fmt),
        bfp2[i_b2].active_blocks <= bfp2[i_b2].total_blocks,
{
    assert(spec_overlay_op_v2_safe(spec_bh_p150(), ovs_v2[i_ov]));
    assert(spec_tier3_activation_safe(spec_bh_p150(), tier3[i_t3]));
    assert(spec_bfp2_sparse_safe(bfp2[i_b2]));
    thm_bh_overlay_v2_never_clobbers_active_slot(ovs_v2[i_ov]);
    thm_tier3_4zone_all_pairs_disjoint(spec_bh_p150(), tier3[i_t3]);
    thm_tier3_dram_sys1419_and_bulk_chunks_safe(tier3[i_t3]);
}

// =============================================================================
// Universal Unbounded (∀) Blackhole p150 v0.5 (M5) Tier3RowStripeSpec Theorems
// (Zero Axioms, Zero Assumes, Zero Admits)
// =============================================================================

/// Helper Lemma: Exact bounds for `spec_ceil_div_pos(a, b) = ((a - 1) / b) + 1`.
pub proof fn lemma_ceil_div_pos_bounds(a: int, b: int)
    requires
        a >= 1,
        b >= 1,
    ensures
        spec_ceil_div_pos(a, b) >= 1,
        spec_ceil_div_pos(a, b) <= a,
        (spec_ceil_div_pos(a, b) - 1) * b < a,
        a <= spec_ceil_div_pos(a, b) * b,
{
    let q = (a - 1) / b;
    let r = (a - 1) % b;
    assert(a - 1 == q * b + r && 0 <= r < b && q >= 0 && q <= a - 1) by (nonlinear_arith)
        requires a >= 1, b >= 1, q == (a - 1) / b, r == (a - 1) % b;
    assert(q * b < a && a <= (q + 1) * b) by (nonlinear_arith)
        requires a - 1 == q * b + r, 0 <= r < b;
}

/// Helper Lemma: For `0 <= x < a` and `b >= 1`, `0 <= x / b < spec_ceil_div_pos(a, b)`.
pub proof fn lemma_ceil_div_pos_div_lt(x: int, a: int, b: int)
    requires
        0 <= x < a,
        b >= 1,
    ensures
        0 <= x / b,
        x / b < spec_ceil_div_pos(a, b),
{
    lemma_ceil_div_pos_bounds(a, b);
    let q = (a - 1) / b;
    let xq = x / b;
    let xr = x % b;
    assert(x == xq * b + xr && 0 <= xr < b && xq >= 0) by (nonlinear_arith)
        requires 0 <= x, b >= 1, xq == x / b, xr == x % b;
    assert(xq <= q) by (nonlinear_arith)
        requires x == xq * b + xr, 0 <= xr < b, x < a, a <= (q + 1) * b, b >= 1;
}

/// Helper Lemma: Every valid stripe `0 <= stripe < num_stripes` has its channel slot strictly
/// below `per_ch_stripes` and its byte range contained within `[dram_base, dram_base + per_ch_stripes * row_stride)`.
pub proof fn lemma_tier3_slot_lt_per_ch(s: Tier3RowStripeSpec, stripe: int)
    requires
        spec_tier3_row_stripe_safe(s),
        0 <= stripe < spec_tier3_num_stripes(s),
    ensures
        0 <= spec_tier3_stripe_ch(stripe) < 8,
        0 <= spec_tier3_stripe_slot(stripe) < spec_tier3_per_ch_stripes(s),
        (s.dram_base as int) <= spec_tier3_stripe_addr(s, stripe),
        spec_tier3_stripe_addr(s, stripe) + (s.row_stride as int)
            <= (s.dram_base as int) + spec_tier3_per_ch_stripes(s) * (s.row_stride as int),
        spec_tier3_stripe_addr(s, stripe) + (s.row_stride as int) <= (u64::MAX as int),
{
    let ns = spec_tier3_num_stripes(s);
    lemma_ceil_div_pos_bounds(s.h_rows as int, s.rows_per_stripe as int);
    lemma_ceil_div_pos_div_lt(stripe, ns, 8);
    let slot = stripe / 8;
    let per_ch = spec_tier3_per_ch_stripes(s);
    assert(0 <= slot && slot < per_ch);
    assert((slot + 1) * (s.row_stride as int) <= per_ch * (s.row_stride as int)) by (nonlinear_arith)
        requires 0 <= slot, slot + 1 <= per_ch, s.row_stride >= 1;
    assert(slot * (s.row_stride as int) >= 0) by (nonlinear_arith)
        requires slot >= 0, s.row_stride >= 1;
    assert(slot * (s.row_stride as int) + (s.row_stride as int) == (slot + 1) * (s.row_stride as int)) by (nonlinear_arith);
}

/// Helper Lemma: Every stripe base address preserves alignment modulo `align`.
pub proof fn lemma_tier3_addr_mod_align(s: Tier3RowStripeSpec, stripe: int, align: int)
    requires
        spec_tier3_row_stripe_safe(s),
        0 <= stripe < spec_tier3_num_stripes(s),
        align > 0,
        (s.dram_align as int) % align == 0,
    ensures
        (s.row_stride as int) % align == 0,
        spec_tier3_stripe_addr(s, stripe) % align == 0,
{
    let a = s.dram_align as int;
    let slot = spec_tier3_stripe_slot(stripe);
    assert(slot >= 0) by (nonlinear_arith) requires stripe >= 0, slot == stripe / 8;
    lemma_divisibility_trans(s.row_stride as int, a, align);
    lemma_divisibility_trans(s.dram_base as int, a, align);
    lemma_mul_mod_zero(slot as nat, s.row_stride as int, align);
    lemma_mod_add_zero(s.dram_base as int, slot * (s.row_stride as int), align);
}

/// Metatheorem 77 (M5 Tier3RowStripeSpec — Stripe Address Injectivity):
/// For ANY two distinct stripes `s1 != s2` (`0 <= s1, s2 < num_stripes`), either their GDDR6
/// channels differ (`(s1 % 8) != (s2 % 8)`) OR their byte ranges
/// `[dram_base + (s1 / 8) * row_stride, +row_stride)` and `[dram_base + (s2 / 8) * row_stride, +row_stride)`
/// are strictly disjoint!
pub proof fn thm_tier3_stripe_address_injective(
    s: Tier3RowStripeSpec,
    s1: int,
    s2: int,
)
    requires
        spec_tier3_row_stripe_safe(s),
        0 <= s1 < spec_tier3_num_stripes(s),
        0 <= s2 < spec_tier3_num_stripes(s),
        s1 != s2,
    ensures
        spec_tier3_stripe_ch(s1) != spec_tier3_stripe_ch(s2)
            || spec_ranges_disjoint(
                spec_tier3_stripe_addr(s, s1),
                spec_tier3_stripe_addr(s, s1) + (s.row_stride as int),
                spec_tier3_stripe_addr(s, s2),
                spec_tier3_stripe_addr(s, s2) + (s.row_stride as int),
            ),
{
    let ch1 = s1 % 8;
    let ch2 = s2 % 8;
    let q1 = s1 / 8;
    let q2 = s2 / 8;
    if ch1 == ch2 {
        assert(s1 == 8 * q1 + ch1 && s2 == 8 * q2 + ch2) by (nonlinear_arith)
            requires s1 >= 0, s2 >= 0, q1 == s1 / 8, ch1 == s1 % 8, q2 == s2 / 8, ch2 == s2 % 8;
        assert(q1 != q2);
        let rs = s.row_stride as int;
        if q1 < q2 {
            assert(q1 * rs + rs <= q2 * rs) by (nonlinear_arith)
                requires q1 + 1 <= q2, rs >= 1;
        } else {
            assert(q2 * rs + rs <= q1 * rs) by (nonlinear_arith)
                requires q2 + 1 <= q1, rs >= 1;
        }
    }
}

/// Metatheorem 78 (M5 Tier3RowStripeSpec — Row-Level Containment & Global Injectivity):
/// Every logical row `0 <= r < h_rows` fits completely inside its stripe (`rows_per_stripe * row_bytes <= row_stride`),
/// and any two distinct rows `r1 != r2` occupy either different GDDR6 channels or strictly disjoint DRAM byte ranges.
pub proof fn thm_tier3_row_fits_within_stripe_and_injective(
    s: Tier3RowStripeSpec,
    r1: int,
    r2: int,
)
    requires
        spec_tier3_row_stripe_safe(s),
        0 <= r1 < (s.h_rows as int),
        0 <= r2 < (s.h_rows as int),
        r1 != r2,
    ensures
        spec_tier3_stripe_addr(s, spec_tier3_row_stripe_idx(s, r1)) <= spec_tier3_row_addr(s, r1),
        spec_tier3_row_addr(s, r1) + (s.row_bytes as int)
            <= spec_tier3_stripe_addr(s, spec_tier3_row_stripe_idx(s, r1)) + (s.row_stride as int),
        spec_tier3_stripe_ch(spec_tier3_row_stripe_idx(s, r1))
            != spec_tier3_stripe_ch(spec_tier3_row_stripe_idx(s, r2))
            || spec_ranges_disjoint(
                spec_tier3_row_addr(s, r1),
                spec_tier3_row_addr(s, r1) + (s.row_bytes as int),
                spec_tier3_row_addr(s, r2),
                spec_tier3_row_addr(s, r2) + (s.row_bytes as int),
            ),
{
    let rps = s.rows_per_stripe as int;
    let rb = s.row_bytes as int;
    let rs = s.row_stride as int;
    lemma_ceil_div_pos_div_lt(r1, s.h_rows as int, rps);
    lemma_ceil_div_pos_div_lt(r2, s.h_rows as int, rps);
    let st1 = r1 / rps;
    let off1 = r1 % rps;
    let st2 = r2 / rps;
    let off2 = r2 % rps;
    assert(r1 == st1 * rps + off1 && 0 <= off1 < rps) by (nonlinear_arith)
        requires r1 >= 0, rps >= 1, st1 == r1 / rps, off1 == r1 % rps;
    assert(r2 == st2 * rps + off2 && 0 <= off2 < rps) by (nonlinear_arith)
        requires r2 >= 0, rps >= 1, st2 == r2 / rps, off2 == r2 % rps;
    assert(0 <= off1 * rb && (off1 + 1) * rb <= rps * rb && rps * rb <= rs) by (nonlinear_arith)
        requires 0 <= off1 < rps, rb >= 2, rps * rb <= rs;
    assert(0 <= off2 * rb && (off2 + 1) * rb <= rps * rb && rps * rb <= rs) by (nonlinear_arith)
        requires 0 <= off2 < rps, rb >= 2, rps * rb <= rs;
    assert(off1 * rb + rb == (off1 + 1) * rb && off2 * rb + rb == (off2 + 1) * rb) by (nonlinear_arith);
    if st1 == st2 {
        assert(off1 != off2);
        if off1 < off2 {
            assert(off1 * rb + rb <= off2 * rb) by (nonlinear_arith)
                requires off1 + 1 <= off2, rb >= 2;
        } else {
            assert(off2 * rb + rb <= off1 * rb) by (nonlinear_arith)
                requires off2 + 1 <= off1, rb >= 2;
        }
    } else {
        thm_tier3_stripe_address_injective(s, st1, st2);
    }
}

/// Metatheorem 79 (M5 Tier3RowStripeSpec — Tile Partition Monotonicity & Adjacency):
/// For any `S >= 1` stripes and `P >= 1` active tiles, tile ranges `[s0(t), s1(t))` start at `0`,
/// end at `S`, stay within `[0, S]`, and telescope adjacently (`s1(t) == s0(t + 1)`).
pub proof fn thm_tier3_tile_partition_bounds_and_adjacent(num_stripes: int, active_tiles: int)
    requires
        num_stripes >= 1,
        active_tiles >= 1,
    ensures
        spec_tier3_tile_s0(0, num_stripes, active_tiles) == 0,
        spec_tier3_tile_s1(active_tiles - 1, num_stripes, active_tiles) == num_stripes,
        forall|t: int| 0 <= t < active_tiles ==> (
            0 <= spec_tier3_tile_s0(t, num_stripes, active_tiles)
            && spec_tier3_tile_s0(t, num_stripes, active_tiles)
                <= spec_tier3_tile_s1(t, num_stripes, active_tiles)
            && spec_tier3_tile_s1(t, num_stripes, active_tiles) <= num_stripes
        ),
        forall|t: int| 0 <= t < active_tiles - 1 ==> (
            spec_tier3_tile_s1(t, num_stripes, active_tiles)
                == spec_tier3_tile_s0(t + 1, num_stripes, active_tiles)
        ),
{
    assert((0 * num_stripes) / active_tiles == 0) by (nonlinear_arith)
        requires active_tiles >= 1;
    assert((active_tiles * num_stripes) / active_tiles == num_stripes) by (nonlinear_arith)
        requires num_stripes >= 1, active_tiles >= 1;
    assert forall|t: int| 0 <= t < active_tiles implies (
        0 <= spec_tier3_tile_s0(t, num_stripes, active_tiles)
        && spec_tier3_tile_s0(t, num_stripes, active_tiles)
            <= spec_tier3_tile_s1(t, num_stripes, active_tiles)
        && spec_tier3_tile_s1(t, num_stripes, active_tiles) <= num_stripes
    ) by {
        let a = t * num_stripes;
        let b = (t + 1) * num_stripes;
        assert(0 <= a && a <= b && b <= active_tiles * num_stripes) by (nonlinear_arith)
            requires 0 <= t < active_tiles, num_stripes >= 1, a == t * num_stripes, b == (t + 1) * num_stripes;
        assert(0 <= a / active_tiles && a / active_tiles <= b / active_tiles && b / active_tiles <= num_stripes)
            by (nonlinear_arith)
            requires 0 <= a, a <= b, b <= active_tiles * num_stripes, active_tiles >= 1;
    };
}

/// Metatheorem 80 (M5 Tier3RowStripeSpec — Exact Disjoint & Complete Tile Partition):
/// Tile stripe ownership `[s0(t), s1(t)) = [(t * S) / P, ((t + 1) * S) / P)` partitions `[0, S)`
/// disjointly and completely across `t in 0..P-1`, with every stripe `st in [0, S)` owned by
/// a unique tile `owner = ((st + 1) * P - 1) / S` (zero inter-tile write conflicts!).
pub proof fn thm_tier3_tile_partition_exact(s: Tier3RowStripeSpec)
    requires
        spec_tier3_row_stripe_safe(s),
    ensures
        spec_tier3_tile_s0(0, spec_tier3_num_stripes(s), s.active_tiles as int) == 0,
        spec_tier3_tile_s1((s.active_tiles as int) - 1, spec_tier3_num_stripes(s), s.active_tiles as int)
            == spec_tier3_num_stripes(s),
        forall|t: int| 0 <= t < (s.active_tiles as int) - 1 ==> (
            spec_tier3_tile_s1(t, spec_tier3_num_stripes(s), s.active_tiles as int)
                == spec_tier3_tile_s0(t + 1, spec_tier3_num_stripes(s), s.active_tiles as int)
        ),
        forall|t1: int, t2: int|
            0 <= t1 < (s.active_tiles as int)
            && 0 <= t2 < (s.active_tiles as int)
            && t1 != t2 ==> spec_ranges_disjoint(
                spec_tier3_tile_s0(t1, spec_tier3_num_stripes(s), s.active_tiles as int),
                spec_tier3_tile_s1(t1, spec_tier3_num_stripes(s), s.active_tiles as int),
                spec_tier3_tile_s0(t2, spec_tier3_num_stripes(s), s.active_tiles as int),
                spec_tier3_tile_s1(t2, spec_tier3_num_stripes(s), s.active_tiles as int),
            ),
        forall|st: int| 0 <= st < spec_tier3_num_stripes(s) ==> {
            let owner = #[trigger] spec_tier3_stripe_owner_tile(st, spec_tier3_num_stripes(s), s.active_tiles as int);
            0 <= owner < (s.active_tiles as int)
            && spec_tier3_tile_s0(owner, spec_tier3_num_stripes(s), s.active_tiles as int) <= st
            && st < spec_tier3_tile_s1(owner, spec_tier3_num_stripes(s), s.active_tiles as int)
            && (forall|t: int| 0 <= t < (s.active_tiles as int)
                && #[trigger] spec_tier3_tile_s0(t, spec_tier3_num_stripes(s), s.active_tiles as int) <= st
                && st < spec_tier3_tile_s1(t, spec_tier3_num_stripes(s), s.active_tiles as int)
                ==> t == owner)
        },
{
    let total = spec_tier3_num_stripes(s);
    let p = s.active_tiles as int;
    lemma_ceil_div_pos_bounds(s.h_rows as int, s.rows_per_stripe as int);
    thm_tier3_tile_partition_bounds_and_adjacent(total, p);

    assert forall|t1: int, t2: int|
        0 <= t1 < p && 0 <= t2 < p && t1 != t2 implies spec_ranges_disjoint(
            spec_tier3_tile_s0(t1, total, p),
            spec_tier3_tile_s1(t1, total, p),
            spec_tier3_tile_s0(t2, total, p),
            spec_tier3_tile_s1(t2, total, p),
        ) by {
        if t1 < t2 {
            assert((t1 + 1) * total <= t2 * total) by (nonlinear_arith)
                requires t1 + 1 <= t2, total >= 1;
            assert(((t1 + 1) * total) / p <= (t2 * total) / p) by (nonlinear_arith)
                requires (t1 + 1) * total <= t2 * total, p >= 1;
        } else {
            assert((t2 + 1) * total <= t1 * total) by (nonlinear_arith)
                requires t2 + 1 <= t1, total >= 1;
            assert(((t2 + 1) * total) / p <= (t1 * total) / p) by (nonlinear_arith)
                requires (t2 + 1) * total <= t1 * total, p >= 1;
        }
    };

    assert forall|st: int| 0 <= st < total implies {
        let owner = #[trigger] spec_tier3_stripe_owner_tile(st, total, p);
        0 <= owner < p
        && spec_tier3_tile_s0(owner, total, p) <= st
        && st < spec_tier3_tile_s1(owner, total, p)
        && (forall|t: int| 0 <= t < p
            && #[trigger] spec_tier3_tile_s0(t, total, p) <= st
            && st < spec_tier3_tile_s1(t, total, p)
            ==> t == owner)
    } by {
        let num = (st + 1) * p - 1;
        let owner = num / total;
        let rem = num % total;
        assert(num >= 0 && num < total * p) by (nonlinear_arith)
            requires 0 <= st < total, p >= 1, num == (st + 1) * p - 1;
        assert(num == owner * total + rem && 0 <= rem < total && 0 <= owner && owner < p)
            by (nonlinear_arith)
            requires 0 <= num < total * p, total >= 1, p >= 1, owner == num / total, rem == num % total;
        assert(owner * total <= (st + 1) * p - 1) by (nonlinear_arith)
            requires num == owner * total + rem, 0 <= rem, num == (st + 1) * p - 1;
        assert((owner * total) / p <= st) by (nonlinear_arith)
            requires owner * total <= (st + 1) * p - 1, p >= 1, owner >= 0, total >= 1;
        assert((st + 1) * p <= (owner + 1) * total) by (nonlinear_arith)
            requires num == owner * total + rem, rem < total, num == (st + 1) * p - 1;
        assert(st < ((owner + 1) * total) / p) by (nonlinear_arith)
            requires (st + 1) * p <= (owner + 1) * total, p >= 1, st >= 0;
        assert forall|t: int| 0 <= t < p
            && spec_tier3_tile_s0(t, total, p) <= st
            && st < spec_tier3_tile_s1(t, total, p)
            implies t == owner by {
            if t != owner {
                assert(spec_ranges_disjoint(
                    spec_tier3_tile_s0(t, total, p),
                    spec_tier3_tile_s1(t, total, p),
                    spec_tier3_tile_s0(owner, total, p),
                    spec_tier3_tile_s1(owner, total, p),
                ));
            }
        };
    };
}

/// Metatheorem 81 (M5 Tier3RowStripeSpec — Weight Disjointness & SYS-1419 Alignment):
/// Every Tier-3 row-striped DRAM access on Blackhole p150 is strictly `>= weight_dram_end`
/// (disjoint from `[0, weight_dram_end)`), `>= 2048 B` (SYS-1419), `64 B`-aligned at every stripe,
/// non-wrapping within `u64`, and safe under 16 KiB tail-safe bulk chunking.
pub proof fn thm_tier3_disjoint_from_weights_and_sys1419(
    s: Tier3RowStripeSpec,
    stripe: int,
)
    requires
        spec_tier3_row_stripe_for_spec(spec_bh_p150(), s),
        0 <= stripe < spec_tier3_num_stripes(s),
    ensures
        spec_tier3_stripe_addr(s, stripe) >= (s.weight_dram_end as int),
        spec_ranges_disjoint(
            0,
            s.weight_dram_end as int,
            spec_tier3_stripe_addr(s, stripe),
            spec_tier3_stripe_addr(s, stripe) + (s.row_stride as int),
        ),
        (s.row_stride as int) >= 2048,
        (s.row_stride as int) % 64 == 0,
        spec_tier3_stripe_addr(s, stripe) % 64 == 0,
        spec_tier3_stripe_addr(s, stripe) + (s.row_stride as int) <= (u64::MAX as int),
        spec_dram_all_chunks_safe(s.row_stride as int, 16384, 2048, 64),
{
    lemma_tier3_slot_lt_per_ch(s, stripe);
    lemma_tier3_addr_mod_align(s, stripe, 64);
    thm_sys1419_tail_chunk_all_safe(s.row_stride as int, 16384, 2048, 64);
}

/// Metatheorem 82 (M5 Tier3RowStripeSpec): Weight DRAM overlap (`dram_base < weight_dram_end`) is always rejected.
pub proof fn thm_tier3_row_stripe_rejects_weight_overlap(s: Tier3RowStripeSpec)
    requires
        s.dram_base < s.weight_dram_end,
    ensures
        !spec_tier3_row_stripe_safe(s),
{}

/// Metatheorem 83 (M5 Tier3RowStripeSpec): Sub-2KiB SYS-1419 stride or unaligned base/stride is always rejected on p150.
pub proof fn thm_tier3_row_stripe_rejects_sys1419_or_unaligned(s: Tier3RowStripeSpec)
    requires
        s.row_stride < 2048 || (s.row_stride % 64) != 0 || (s.dram_base % 64) != 0,
    ensures
        !spec_tier3_row_stripe_for_spec(spec_bh_p150(), s),
{
    if spec_tier3_row_stripe_for_spec(spec_bh_p150(), s) {
        lemma_divisibility_trans(s.row_stride as int, s.dram_align as int, 64);
        lemma_divisibility_trans(s.dram_base as int, s.dram_align as int, 64);
    }
}

/// Metatheorem 84 (M5 Tier3RowStripeSpec): Intra-stripe row overflow (`rows_per_stripe * row_bytes > row_stride`) is rejected.
pub proof fn thm_tier3_row_stripe_rejects_row_overflow(s: Tier3RowStripeSpec)
    requires
        (s.rows_per_stripe as int) * (s.row_bytes as int) > (s.row_stride as int),
    ensures
        !spec_tier3_row_stripe_safe(s),
{}

/// Metatheorem 85 (M5 Tier3RowStripeSpec): Invalid dimensions or tile count > 120 are rejected on p150.
pub proof fn thm_tier3_row_stripe_rejects_invalid_dims(s: Tier3RowStripeSpec)
    requires
        s.h_rows == 0 || s.row_bytes < 2 || s.rows_per_stripe == 0 || s.active_tiles == 0 || s.active_tiles > 120,
    ensures
        !spec_tier3_row_stripe_for_spec(spec_bh_p150(), s),
{}

/// Metatheorem 86 (M5 Tier3RowStripeSpec): 64-bit DRAM address wrap-around is rejected.
pub proof fn thm_tier3_row_stripe_rejects_addr_overflow(s: Tier3RowStripeSpec)
    requires
        s.h_rows >= 1,
        s.rows_per_stripe >= 1,
        (s.dram_base as int) + spec_tier3_per_ch_stripes(s) * (s.row_stride as int) > (u64::MAX as int),
    ensures
        !spec_tier3_row_stripe_safe(s),
{}

/// Metatheorem 87 (M5 Tier3RowStripeSpec — Zero Inter-Tile Write Conflicts):
/// Composing exact tile partition + stripe address injectivity: for ANY two distinct tiles `t1 != t2`
/// and ANY stripe `st1` owned by `t1` and `st2` owned by `t2`, either their GDDR6 channels differ
/// or their DRAM byte ranges are strictly disjoint!
pub proof fn thm_tier3_zero_inter_tile_write_conflicts(
    s: Tier3RowStripeSpec,
    t1: int,
    t2: int,
    st1: int,
    st2: int,
)
    requires
        spec_tier3_row_stripe_safe(s),
        0 <= t1 < (s.active_tiles as int),
        0 <= t2 < (s.active_tiles as int),
        t1 != t2,
        spec_tier3_tile_s0(t1, spec_tier3_num_stripes(s), s.active_tiles as int) <= st1,
        st1 < spec_tier3_tile_s1(t1, spec_tier3_num_stripes(s), s.active_tiles as int),
        spec_tier3_tile_s0(t2, spec_tier3_num_stripes(s), s.active_tiles as int) <= st2,
        st2 < spec_tier3_tile_s1(t2, spec_tier3_num_stripes(s), s.active_tiles as int),
    ensures
        st1 != st2,
        spec_tier3_stripe_ch(st1) != spec_tier3_stripe_ch(st2)
            || spec_ranges_disjoint(
                spec_tier3_stripe_addr(s, st1),
                spec_tier3_stripe_addr(s, st1) + (s.row_stride as int),
                spec_tier3_stripe_addr(s, st2),
                spec_tier3_stripe_addr(s, st2) + (s.row_stride as int),
            ),
{
    let total = spec_tier3_num_stripes(s);
    let p = s.active_tiles as int;
    lemma_ceil_div_pos_bounds(s.h_rows as int, s.rows_per_stripe as int);
    thm_tier3_tile_partition_bounds_and_adjacent(total, p);
    thm_tier3_tile_partition_exact(s);
    assert(0 <= st1 < total);
    assert(0 <= st2 < total);
    assert(spec_ranges_disjoint(
        spec_tier3_tile_s0(t1, total, p),
        spec_tier3_tile_s1(t1, total, p),
        spec_tier3_tile_s0(t2, total, p),
        spec_tier3_tile_s1(t2, total, p),
    ));
    assert(st1 != st2);
    thm_tier3_stripe_address_injective(s, st1, st2);
}

/// Metatheorem 88 (M5 Tier3RowStripeSpec): Canonical Blackhole p150 row-striped layout is valid.
pub proof fn thm_bh_p150_canonical_tier3_row_stripe_valid()
    ensures
        spec_tier3_row_stripe_for_spec(spec_bh_p150(), spec_bh_p150_canonical_tier3_row_stripe()),
{}

/// Metatheorem 89 (M5 End-to-End Composition): Accepted v0.5 schedule guarantees every
/// Tier3RowStripeSpec is weight-disjoint, SYS-1419 >=2 KiB, 64B-aligned, injective, and tile-conflict-free.
pub proof fn thm_verify_v5_implies_tier3_row_stripe_safe(
    row_stripes: Seq<Tier3RowStripeSpec>,
    idx: int,
    stripe: int,
)
    requires
        spec_tier3_row_stripes_safe(spec_bh_p150(), row_stripes),
        0 <= idx < row_stripes.len(),
        0 <= stripe < spec_tier3_num_stripes(row_stripes[idx]),
    ensures
        spec_tier3_stripe_addr(row_stripes[idx], stripe) >= (row_stripes[idx].weight_dram_end as int),
        (row_stripes[idx].row_stride as int) >= 2048,
        (row_stripes[idx].row_stride as int) % 64 == 0,
        spec_tier3_stripe_addr(row_stripes[idx], stripe) % 64 == 0,
        spec_dram_all_chunks_safe(row_stripes[idx].row_stride as int, 16384, 2048, 64),
{
    assert(spec_tier3_row_stripe_for_spec(spec_bh_p150(), row_stripes[idx]));
    thm_tier3_disjoint_from_weights_and_sys1419(row_stripes[idx], stripe);
}

fn main() {}

} // verus!
