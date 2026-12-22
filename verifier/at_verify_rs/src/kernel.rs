// SPDX-License-Identifier: Apache-2.0
//! Formally proved (Kani + Verus) core Blackhole p150 safety verification kernel.
//!
//! Zero external dependencies, overflow-checked arithmetic, panic-free by construction.
//! Every production `at-verify-rs` invocation executes these exact functions directly
//! (zero Spec-Code Gap).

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl TargetSpecCore {
    /// Canonical Tenstorrent Blackhole p150 hardware specification.
    pub const fn blackhole_p150() -> Self {
        Self {
            usable_tiles: 120,
            l1_bytes: 0x18_0000, // 1,536 KiB per tile
            l1_align: 16,
            arc_lo: 0x10,
            arc_hi: 0x20,
            dram_min_req: 2048,  // SYS-1419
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
}

/// 5-band static L1 frame layout:
///   [0, fw_end)            : firmware & ARC scratch
///   [fw_end, arena_base)   : control / shared / config
///   [arena_base, arena_end): unified data arena (transient, persistent handoff/KV, pinned weights, prefetch)
///   [arena_end, trisc_base): reserved separation gap (may be empty)
///   [trisc_base, l1_end)   : TRISC0/1/2 code + mm_ctrl + reserved tail
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1Frame {
    pub fw_end: u64,
    pub arena_base: u64,
    pub arena_end: u64,
    pub trisc_base: u64,
    pub l1_end: u64,
}

impl L1Frame {
    /// Canonical Blackhole p150 5-band L1 frame.
    pub const fn blackhole_p150() -> Self {
        Self {
            fw_end: 0x01_C000,
            arena_base: 0x03_0000,
            arena_end: 0x16_E000,
            trisc_base: 0x16_E000,
            l1_end: 0x18_0000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub addr: u64,
    pub size: u64,
    pub life_start: u64,
    pub life_end: u64,
    pub persistent: bool,
    pub is_firmware: bool,
}

/// Separation-logic stage capability framing entry on a persistent state slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageCap {
    pub stage_idx: u32,
    pub slot_id: u32,
    pub cap: u8,
    pub slice_offset: u64,
    pub slice_len: u64,
    pub slot_capacity: u64,
}

/// Static loop specification checked in O(1) time via inductive invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl NocOp {
    #[inline]
    pub const fn is_dram(&self) -> bool {
        self.is_dram_src || self.is_dram_dst
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriscStep {
    pub t0_trips: u64,
    pub t1_trips: u64,
    pub t2_trips: u64,
    pub single_cb_producer: bool,
    pub bounded_wait: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayOp {
    pub slot_addr: u64,
    pub size_bytes: u64,
    pub icache_invalidated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardSpan {
    pub strip_start: u64,
    pub strip_count: u64,
}

/// True iff half-open ranges [a0, a1) and [b0, b1) overlap.
#[inline]
pub const fn ranges_overlap(a0: u64, a1: u64, b0: u64, b1: u64) -> bool {
    a0 < b1 && b0 < a1
}

/// True iff half-open ranges [a0, a1) and [b0, b1) are disjoint.
#[inline]
pub const fn ranges_disjoint(a0: u64, a1: u64, b0: u64, b1: u64) -> bool {
    a1 <= b0 || b1 <= a0
}

/// True iff lifetimes of regions `a` and `b` overlap.
#[inline]
pub const fn lifetimes_overlap(a: &Region, b: &Region) -> bool {
    if a.persistent || b.persistent {
        return true;
    }
    !(a.life_end < b.life_start || b.life_end < a.life_start)
}

/// Level 1 (M1): Validates monotonic non-overlapping 5-band L1Frame boundaries and alignment.
#[inline]
pub const fn check_l1_frame_valid(frame: &L1Frame, spec: &TargetSpecCore) -> bool {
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

/// Level 1a: Single L1 region bounds, 16-byte alignment, non-overflow, and ARC scratch protection.
#[inline]
pub const fn region_safe(spec: &TargetSpecCore, r: &Region) -> bool {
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

/// Level 1b (reference O(R^2)): All L1 regions valid and pairwise disjoint across overlapping lifetimes.
pub fn check_regions_safe(spec: &TargetSpecCore, regions: &[Region]) -> bool {
    let n = regions.len();
    let mut i = 0;
    while i < n {
        if !region_safe(spec, &regions[i]) {
            return false;
        }
        let a = &regions[i];
        let a_end = match a.addr.checked_add(a.size) {
            Some(e) => e,
            None => return false,
        };
        let mut j = i + 1;
        while j < n {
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
    true
}

/// Pure-Rust O(R log R) worst-case / O(R) sorted index sort by `regions[idx].addr`.
fn sort_region_indices_by_addr(regions: &[Region], order: &mut [usize]) {
    let n = order.len();
    if n <= 1 {
        return;
    }
    let mut sorted = true;
    let mut k = 1;
    while k < n {
        if regions[order[k - 1]].addr > regions[order[k]].addr {
            sorted = false;
            break;
        }
        k += 1;
    }
    if sorted {
        return;
    }
    if n <= 16 {
        let mut i = 1;
        while i < n {
            let key = order[i];
            let key_addr = regions[key].addr;
            let mut j = i;
            while j > 0 && regions[order[j - 1]].addr > key_addr {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
            i += 1;
        }
        return;
    }
    let mut scratch = vec![0usize; n];
    let mut width: usize = 1;
    while width < n {
        let mut lo: usize = 0;
        while lo < n {
            let mid = lo.saturating_add(width).min(n);
            let hi = mid.saturating_add(width).min(n);
            let mut l = lo;
            let mut r = mid;
            let mut out = lo;
            while l < mid && r < hi {
                if regions[order[l]].addr <= regions[order[r]].addr {
                    scratch[out] = order[l];
                    l += 1;
                } else {
                    scratch[out] = order[r];
                    r += 1;
                }
                out += 1;
            }
            while l < mid {
                scratch[out] = order[l];
                l += 1;
                out += 1;
            }
            while r < hi {
                scratch[out] = order[r];
                r += 1;
                out += 1;
            }
            lo = hi;
        }
        order.copy_from_slice(&scratch);
        width = width.saturating_mul(2);
    }
}

/// Active-interval sweep over indices sorted by `addr`.
fn sweep_sorted_indices(regions: &[Region], order: &[usize]) -> bool {
    let n = order.len();
    let mut i = 0;
    while i < n {
        let a = &regions[order[i]];
        let a_end = match a.addr.checked_add(a.size) {
            Some(e) => e,
            None => return false,
        };
        let mut j = i + 1;
        while j < n {
            let b = &regions[order[j]];
            if b.addr >= a_end {
                break;
            }
            if lifetimes_overlap(a, b) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Level 1b (M1): O(R log R) worst-case / O(R) sorted sweep-line L1 region disjointness
/// and L1 alignment checker. Provably equivalent to `check_regions_safe`.
pub fn check_regions_sweep_safe(regions: &[Region], spec: &TargetSpecCore) -> bool {
    let n = regions.len();
    let mut i = 0;
    while i < n {
        if !region_safe(spec, &regions[i]) {
            return false;
        }
        i += 1;
    }
    if n <= 1 {
        return true;
    }
    if n <= 16 {
        let mut order = [0usize; 16];
        let mut k = 0;
        while k < n {
            order[k] = k;
            k += 1;
        }
        let slice = &mut order[..n];
        sort_region_indices_by_addr(regions, slice);
        return sweep_sorted_indices(regions, slice);
    }
    let mut order: Vec<usize> = (0..n).collect();
    sort_region_indices_by_addr(regions, &mut order);
    sweep_sorted_indices(regions, &order)
}

/// True iff capability writes directly into `[slice_offset, slice_offset + slice_len)`.
#[inline]
pub const fn stage_cap_is_direct_write(cap: u8) -> bool {
    cap == CAP_WO || cap == CAP_APPEND_SLICE
}

/// Single `StageCap` validity check.
#[inline]
pub const fn stage_cap_single_safe(c: &StageCap) -> bool {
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

/// Level 1/2 (M1): Separation-logic `StageContract` capability framing checker.
/// Guarantees zero out-of-bounds slot writes and zero cross-stage write aliasing.
pub fn check_stage_contracts_safe(caps: &[StageCap]) -> bool {
    let n = caps.len();
    let mut i = 0;
    while i < n {
        if !stage_cap_single_safe(&caps[i]) {
            return false;
        }
        i += 1;
    }
    let mut i = 0;
    while i < n {
        let a = &caps[i];
        let a_end = match a.slice_offset.checked_add(a.slice_len) {
            Some(e) => e,
            None => return false,
        };
        let mut j = i + 1;
        while j < n {
            let b = &caps[j];
            if a.slot_id == b.slot_id {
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
    true
}

/// Level 1/3 (M1): Strict O(1) inductive `StaticLoop` safety checker (zero loop over `trip_count`).
#[inline]
pub const fn check_static_loop_safe(lp: &StaticLoopSpec) -> bool {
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

pub fn check_static_loops_safe(loops: &[StaticLoopSpec]) -> bool {
    let mut i = 0;
    while i < loops.len() {
        if !check_static_loop_safe(&loops[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// SYS-1419 tail-safe 16 KiB bulk DRAM chunking function.
/// Never leaves a remainder smaller than `min_req` (e.g., 17408 B splits as 14336 + 3072).
#[inline]
pub const fn dram_tail_safe_chunk(rest: u64, max_bulk: u64, min_req: u64) -> u64 {
    if rest <= max_bulk {
        rest
    } else if rest - max_bulk < min_req {
        max_bulk.saturating_sub(min_req)
    } else {
        max_bulk
    }
}

/// Level 2 (M1): Checks preconditions for SYS-1419 tail-safe bulk DRAM chunking.
#[inline]
pub const fn check_dram_bulk_chunks_safe(size: u64, max_bulk: u64, min_req: u64, align: u64) -> bool {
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

/// Level 2a: Single NoC transfer safety (Dual-NoC ID/DRAM direction, SYS-1419 >=2 KiB + tail-safe
/// alignment, per-NoC Design A GLOBAL_LANDED guards, unlinked acked MCAST, bounded wait).
#[inline]
pub const fn noc_op_safe(spec: &TargetSpecCore, op: &NocOp) -> bool {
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

/// Alias for `noc_op_safe`.
#[inline]
pub const fn check_noc_op_safe(spec: &TargetSpecCore, op: &NocOp) -> bool {
    noc_op_safe(spec, op)
}

/// Level 2b: All NoC transfers safe.
pub fn check_noc_safe(spec: &TargetSpecCore, ops: &[NocOp]) -> bool {
    let mut i = 0;
    while i < ops.len() {
        if !noc_op_safe(spec, &ops[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 2c: Single TRISC dispatch safety (equal T0/T1/T2 trips, single CB producer, bounded wait).
#[inline]
pub const fn trisc_step_safe(spec: &TargetSpecCore, st: &TriscStep) -> bool {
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

pub fn check_trisc_safe(spec: &TargetSpecCore, steps: &[TriscStep]) -> bool {
    let mut i = 0;
    while i < steps.len() {
        if !trisc_step_safe(spec, &steps[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 2d: Single overlay load safety (RISCV_IC_INVALIDATE required on Blackhole).
#[inline]
pub const fn overlay_op_safe(spec: &TargetSpecCore, ov: &OverlayOp) -> bool {
    if ov.size_bytes == 0 {
        return false;
    }
    if spec.require_overlay_icache && !ov.icache_invalidated {
        return false;
    }
    true
}

pub fn check_overlays_safe(spec: &TargetSpecCore, ovs: &[OverlayOp]) -> bool {
    let mut i = 0;
    while i < ovs.len() {
        if !overlay_op_safe(spec, &ovs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 3: Kahn strict barrier monotonicity (seq[0] > 0 && seq[i] < seq[i+1] => acyclic barrier DAG).
pub fn check_barriers_monotonic(seq_ids: &[u64]) -> bool {
    let mut prev: u64 = 0;
    let mut i = 0;
    while i < seq_ids.len() {
        if seq_ids[i] <= prev {
            return false;
        }
        prev = seq_ids[i];
        i += 1;
    }
    true
}

/// Level 4: Sorted shard spans disjointly and completely cover [0, expected_strips).
pub fn check_shards_cover_sorted(expected_strips: u64, sorted_shards: &[ShardSpan]) -> bool {
    let mut cursor: u64 = 0;
    let mut i = 0;
    while i < sorted_shards.len() {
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

/// End-to-end v0.1 core verification across Levels 1..4 (uses O(R log R) sweep-line).
pub fn verify_core_schedule(
    spec: &TargetSpecCore,
    batch_size: u64,
    active_tiles: u64,
    regions: &[Region],
    noc_ops: &[NocOp],
    trisc_steps: &[TriscStep],
    overlays: &[OverlayOp],
    barrier_seqs: &[u64],
    shard_plans: &[(u64, &[ShardSpan])],
) -> bool {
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
    let mut i = 0;
    while i < shard_plans.len() {
        let (expected, spans) = shard_plans[i];
        if !check_shards_cover_sorted(expected, spans) {
            return false;
        }
        i += 1;
    }
    true
}

/// End-to-end v0.2 (M1) core verification including 5-band L1Frame, StageContracts, and StaticLoops.
#[allow(clippy::too_many_arguments)]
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
    shard_plans: &[(u64, &[ShardSpan])],
) -> bool {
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
        shard_plans,
    )
}

// =============================================================================
// Kani Bounded Model Checking Proof Harnesses (CBMC + SAT/SMT)
// Run via: cargo kani
// =============================================================================
#[cfg(kani)]
pub mod kani_proofs {
    use super::*;

    fn any_l1_frame() -> L1Frame {
        L1Frame {
            fw_end: kani::any(),
            arena_base: kani::any(),
            arena_end: kani::any(),
            trisc_base: kani::any(),
            l1_end: kani::any(),
        }
    }

    fn any_region() -> Region {
        Region {
            addr: kani::any(),
            size: kani::any(),
            life_start: kani::any(),
            life_end: kani::any(),
            persistent: kani::any(),
            is_firmware: kani::any(),
        }
    }

    fn any_stage_cap() -> StageCap {
        StageCap {
            stage_idx: kani::any(),
            slot_id: kani::any(),
            cap: kani::any(),
            slice_offset: kani::any(),
            slice_len: kani::any(),
            slot_capacity: kani::any(),
        }
    }

    fn any_static_loop() -> StaticLoopSpec {
        StaticLoopSpec {
            trip_count: kani::any(),
            base_offset: kani::any(),
            step_stride: kani::any(),
            step_bytes: kani::any(),
            slot_capacity: kani::any(),
            barrier_seq_start: kani::any(),
            barrier_seq_delta: kani::any(),
            ping_pong: kani::any(),
            l1_align_bytes: 16,
        }
    }

    fn any_noc_op() -> NocOp {
        NocOp {
            direction: kani::any(),
            noc_id: kani::any(),
            is_dram_src: kani::any(),
            is_dram_dst: kani::any(),
            size_bytes: kani::any(),
            guard_kind: kani::any(),
            linked_mcast: kani::any(),
            acked_mcast: kani::any(),
            bounded_wait: kani::any(),
            used_after: kani::any(),
        }
    }

    fn any_trisc_step() -> TriscStep {
        TriscStep {
            t0_trips: kani::any(),
            t1_trips: kani::any(),
            t2_trips: kani::any(),
            single_cb_producer: kani::any(),
            bounded_wait: kani::any(),
        }
    }

    fn any_overlay_op() -> OverlayOp {
        OverlayOp {
            slot_addr: kani::any(),
            size_bytes: kani::any(),
            icache_invalidated: kani::any(),
        }
    }

    fn any_shard_span() -> ShardSpan {
        ShardSpan {
            strip_start: kani::any(),
            strip_count: kani::any(),
        }
    }

    #[kani::proof]
    pub fn proof_disjoint_sym_and_complement() {
        let a0: u64 = kani::any();
        let a1: u64 = kani::any();
        let b0: u64 = kani::any();
        let b1: u64 = kani::any();
        assert_eq!(ranges_disjoint(a0, a1, b0, b1), ranges_disjoint(b0, b1, a0, a1));
        assert_eq!(ranges_overlap(a0, a1, b0, b1), !ranges_disjoint(a0, a1, b0, b1));
    }

    #[kani::proof]
    pub fn proof_region_safe_soundness_and_no_overflow() {
        let spec = TargetSpecCore::blackhole_p150();
        let r = any_region();
        if region_safe(&spec, &r) {
            assert!(r.size > 0);
            let end = r.addr.checked_add(r.size).unwrap();
            assert!(end <= spec.l1_bytes);
            assert_eq!(r.addr % spec.l1_align, 0);
            assert_eq!(r.size % spec.l1_align, 0);
            if !r.is_firmware {
                assert!(ranges_disjoint(r.addr, end, spec.arc_lo, spec.arc_hi));
            }
        }
    }

    #[kani::proof]
    pub fn proof_bh_rejects_arc_scratch_clobber() {
        let spec = TargetSpecCore::blackhole_p150();
        let mut r = any_region();
        r.is_firmware = false;
        kani::assume(r.size > 0);
        let end = r.addr.checked_add(r.size);
        kani::assume(end.is_some());
        let end = end.unwrap();
        kani::assume(ranges_overlap(r.addr, end, spec.arc_lo, spec.arc_hi));
        assert!(!region_safe(&spec, &r));
    }

    #[kani::proof]
    pub fn proof_regions_safe_pairwise_disjoint_4() {
        let spec = TargetSpecCore::blackhole_p150();
        let regs = [any_region(), any_region(), any_region(), any_region()];
        if check_regions_safe(&spec, &regs) {
            let i: usize = kani::any();
            let j: usize = kani::any();
            kani::assume(i < 4 && j < 4 && i != j);
            let a = &regs[i];
            let b = &regs[j];
            if lifetimes_overlap(a, b) {
                assert!(ranges_disjoint(a.addr, a.addr + a.size, b.addr, b.addr + b.size));
            }
        }
    }

    #[kani::proof]
    pub fn proof_l1_frame_valid_implies_disjoint_5_bands() {
        let spec = TargetSpecCore::blackhole_p150();
        let f = any_l1_frame();
        if check_l1_frame_valid(&f, &spec) {
            assert!(ranges_disjoint(0, f.fw_end, f.arena_base, f.arena_end));
            assert!(ranges_disjoint(f.fw_end, f.arena_base, f.arena_base, f.arena_end));
            assert!(ranges_disjoint(f.arena_base, f.arena_end, f.trisc_base, f.l1_end));
            assert!(spec.arc_hi < f.fw_end);
            assert!(f.l1_end <= spec.l1_bytes);
            assert_eq!(f.fw_end % spec.l1_align, 0);
            assert_eq!(f.arena_base % spec.l1_align, 0);
            assert_eq!(f.arena_end % spec.l1_align, 0);
            assert_eq!(f.trisc_base % spec.l1_align, 0);
            assert_eq!(f.l1_end % spec.l1_align, 0);
        }
    }

    #[kani::proof]
    pub fn proof_regions_sweep_equiv_pairwise_4() {
        let spec = TargetSpecCore::blackhole_p150();
        let regs = [any_region(), any_region(), any_region(), any_region()];
        assert_eq!(
            check_regions_sweep_safe(&regs, &spec),
            check_regions_safe(&spec, &regs)
        );
    }

    #[kani::proof]
    pub fn proof_stage_contracts_no_write_aliasing_or_oob_3() {
        let caps = [any_stage_cap(), any_stage_cap(), any_stage_cap()];
        if check_stage_contracts_safe(&caps) {
            let i: usize = kani::any();
            let j: usize = kani::any();
            kani::assume(i < 3 && j < 3);
            let a = &caps[i];
            assert!(a.cap <= CAP_PING_PONG);
            let a_end = a.slice_offset.checked_add(a.slice_len).unwrap();
            assert!(a_end <= a.slot_capacity);
            if a.cap == CAP_NONE {
                assert_eq!(a.slice_len, 0);
            }
            if a.cap == CAP_PING_PONG {
                assert!(a.slice_len > 0);
                let two_len = a.slice_len.checked_mul(2).unwrap();
                assert!(two_len <= a.slot_capacity);
                assert!(ranges_disjoint(0, a.slice_len, a.slice_len, two_len));
            }
            if i != j && a.slot_id == caps[j].slot_id {
                let b = &caps[j];
                let b_end = b.slice_offset.checked_add(b.slice_len).unwrap();
                if stage_cap_is_direct_write(a.cap) && stage_cap_is_direct_write(b.cap) {
                    assert!(ranges_disjoint(a.slice_offset, a_end, b.slice_offset, b_end));
                }
            }
        }
    }

    #[kani::proof]
    pub fn proof_static_loop_inductive_safety() {
        // Bounded 4-bit trip/delta and 6-bit stride factors keep CaDiCaL SAT solving
        // sub-second (unbounded u64/nat induction is proved in Verus `verus_proofs.rs`).
        let lp = StaticLoopSpec {
            trip_count: (kani::any::<u8>() & 0x0F) as u64,
            base_offset: (kani::any::<u16>() as u64) * 16,
            step_stride: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            step_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            slot_capacity: kani::any::<u32>() as u64,
            barrier_seq_start: kani::any::<u32>() as u64,
            barrier_seq_delta: (kani::any::<u8>() & 0x0F) as u64,
            ping_pong: kani::any(),
            l1_align_bytes: 16,
        };
        let k1 = (kani::any::<u8>() & 0x0F) as u64;
        let k2 = (kani::any::<u8>() & 0x0F) as u64;
        if check_static_loop_safe(&lp) {
            kani::assume(k1 < lp.trip_count && k2 < lp.trip_count);
            // Barrier monotonicity and non-overflow for arbitrary iterations k1, k2.
            let b1 = lp.barrier_seq_start.checked_add(k1.checked_mul(lp.barrier_seq_delta).unwrap()).unwrap();
            let b2 = lp.barrier_seq_start.checked_add(k2.checked_mul(lp.barrier_seq_delta).unwrap()).unwrap();
            assert!(b1 >= 1 && b2 >= 1);
            if k1 < k2 {
                assert!(b1 < b2);
            }
            if lp.ping_pong {
                let rd_off = lp.base_offset + (k1 % 2) * lp.step_bytes;
                let wr_off = lp.base_offset + ((k1 + 1) % 2) * lp.step_bytes;
                assert!(rd_off + lp.step_bytes <= lp.slot_capacity);
                assert!(wr_off + lp.step_bytes <= lp.slot_capacity);
                assert_eq!(rd_off % lp.l1_align_bytes, 0);
                assert_eq!(wr_off % lp.l1_align_bytes, 0);
                assert!(ranges_disjoint(rd_off, rd_off + lp.step_bytes, wr_off, wr_off + lp.step_bytes));
            } else {
                let off1 = lp.base_offset.checked_add(k1.checked_mul(lp.step_stride).unwrap()).unwrap();
                let off2 = lp.base_offset.checked_add(k2.checked_mul(lp.step_stride).unwrap()).unwrap();
                assert!(off1.checked_add(lp.step_bytes).unwrap() <= lp.slot_capacity);
                assert!(off2.checked_add(lp.step_bytes).unwrap() <= lp.slot_capacity);
                assert_eq!(off1 % lp.l1_align_bytes, 0);
                assert_eq!(off2 % lp.l1_align_bytes, 0);
                if lp.step_stride > 0 && k1 < k2 {
                    assert!(ranges_disjoint(
                        off1,
                        off1 + lp.step_bytes,
                        off2,
                        off2 + lp.step_bytes
                    ));
                }
            }
        }
    }

    #[kani::proof]
    pub fn proof_bh_rejects_outstanding_only_read() {
        let spec = TargetSpecCore::blackhole_p150();
        let mut op = any_noc_op();
        op.direction = NOC_DIR_READ;
        op.used_after = true;
        kani::assume(
            op.guard_kind == GUARD_NONE
                || op.guard_kind == GUARD_OUTSTANDING_ID
                || op.guard_kind == GUARD_WR_ACK
        );
        assert!(!noc_op_safe(&spec, &op));
    }

    #[kani::proof]
    pub fn proof_bh_dual_noc_guard_and_dram_direction() {
        let spec = TargetSpecCore::blackhole_p150();
        let op = any_noc_op();
        if noc_op_safe(&spec, &op) {
            assert!(op.noc_id <= 1);
            if op.direction == NOC_DIR_READ && op.used_after {
                if op.noc_id == 0 {
                    assert!(op.guard_kind == GUARD_GLOBAL_LANDED || op.guard_kind == GUARD_GLOBAL_LANDED_NOC0);
                    assert_ne!(op.guard_kind, GUARD_GLOBAL_LANDED_NOC1);
                } else {
                    assert!(op.guard_kind == GUARD_GLOBAL_LANDED || op.guard_kind == GUARD_GLOBAL_LANDED_NOC1);
                    assert_ne!(op.guard_kind, GUARD_GLOBAL_LANDED_NOC0);
                }
            }
            if op.is_dram() {
                if op.direction == NOC_DIR_READ {
                    assert_eq!(op.noc_id, 0);
                }
                if op.direction == NOC_DIR_WRITE {
                    assert_eq!(op.noc_id, 1);
                }
            }
        }
    }

    #[kani::proof]
    pub fn proof_bh_rejects_small_dram_sys1419() {
        let spec = TargetSpecCore::blackhole_p150();
        let op = any_noc_op();
        kani::assume(op.is_dram_src || op.is_dram_dst);
        kani::assume(op.size_bytes < 2048);
        assert!(!noc_op_safe(&spec, &op));
    }

    #[kani::proof]
    pub fn proof_dram_tail_safe_chunk_step_invariant() {
        let rest: u64 = kani::any();
        let max_bulk: u64 = 16384;
        let min_req: u64 = 2048;
        let align: u64 = 64;
        if check_dram_bulk_chunks_safe(rest, max_bulk, min_req, align) {
            let chunk = dram_tail_safe_chunk(rest, max_bulk, min_req);
            assert!(chunk >= min_req && chunk <= max_bulk);
            assert!(chunk <= rest);
            assert_eq!(chunk % align, 0);
            let rem = rest - chunk;
            assert!(rem < rest);
            assert!(rem == 0 || (rem >= min_req && rem % align == 0));
        }
    }

    #[kani::proof]
    pub fn proof_bh_rejects_linked_or_unacked_mcast() {
        let spec = TargetSpecCore::blackhole_p150();
        let mut op = any_noc_op();
        op.direction = NOC_DIR_MCAST;
        kani::assume(op.linked_mcast || !op.acked_mcast);
        assert!(!noc_op_safe(&spec, &op));
    }

    #[kani::proof]
    pub fn proof_bh_rejects_uninvalidated_overlay() {
        let spec = TargetSpecCore::blackhole_p150();
        let mut ov = any_overlay_op();
        ov.icache_invalidated = false;
        assert!(!overlay_op_safe(&spec, &ov));
    }

    #[kani::proof]
    pub fn proof_trisc_rejects_mismatch_or_dual_producer() {
        let spec = TargetSpecCore::blackhole_p150();
        let st = any_trisc_step();
        if trisc_step_safe(&spec, &st) {
            assert_eq!(st.t0_trips, st.t1_trips);
            assert_eq!(st.t1_trips, st.t2_trips);
            assert!(st.single_cb_producer);
            assert!(st.bounded_wait);
        }
    }

    #[kani::proof]
    pub fn proof_barriers_monotonic_implies_strict_order_4() {
        let seqs: [u64; 4] = kani::any();
        if check_barriers_monotonic(&seqs) {
            let i: usize = kani::any();
            let j: usize = kani::any();
            kani::assume(i < j && j < 4);
            assert!(seqs[0] > 0);
            assert!(seqs[i] < seqs[j]);
        }
    }

    #[kani::proof]
    pub fn proof_shards_cover_implies_exact_partition_4() {
        let expected: u64 = kani::any();
        let spans = [any_shard_span(), any_shard_span(), any_shard_span(), any_shard_span()];
        if check_shards_cover_sorted(expected, &spans) {
            let mut sum: u64 = 0;
            for sh in &spans {
                if sh.strip_count > 0 {
                    assert_eq!(sh.strip_start, sum);
                    sum += sh.strip_count;
                    assert!(sum <= expected);
                }
            }
            assert_eq!(sum, expected);
        }
    }

    #[kani::proof]
    pub fn proof_verify_core_schedule_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let batch_size: u64 = kani::any();
        let active_tiles: u64 = kani::any();
        let regs = [any_region(), any_region()];
        let nocs = [any_noc_op()];
        let triscs = [any_trisc_step()];
        let ovs = [any_overlay_op()];
        let bars: [u64; 2] = kani::any();
        let spans = [any_shard_span(), any_shard_span()];
        let expected: u64 = kani::any();
        let plans = [(expected, spans.as_slice())];

        if verify_core_schedule(&spec, batch_size, active_tiles, &regs, &nocs, &triscs, &ovs, &bars, &plans) {
            assert_eq!(batch_size, 1);
            assert!(active_tiles >= 1 && active_tiles <= 120);
            if lifetimes_overlap(&regs[0], &regs[1]) {
                assert!(ranges_disjoint(
                    regs[0].addr,
                    regs[0].addr + regs[0].size,
                    regs[1].addr,
                    regs[1].addr + regs[1].size
                ));
            }
            assert!(bars[0] > 0 && bars[0] < bars[1]);
        }
    }

    #[kani::proof]
    pub fn proof_verify_core_schedule_v2_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = any_l1_frame();
        let batch_size: u64 = kani::any();
        let active_tiles: u64 = kani::any();
        let regs = [any_region(), any_region()];
        let caps = [any_stage_cap(), any_stage_cap()];
        let loops = [any_static_loop()];
        let nocs = [any_noc_op()];
        let triscs = [any_trisc_step()];
        let ovs = [any_overlay_op()];
        let bars: [u64; 2] = kani::any();
        let spans = [any_shard_span(), any_shard_span()];
        let expected: u64 = kani::any();
        let plans = [(expected, spans.as_slice())];

        if verify_core_schedule_v2(
            &spec, &frame, batch_size, active_tiles, &regs, &caps, &loops, &nocs, &triscs, &ovs, &bars, &plans,
        ) {
            assert!(frame.arc_hi_ok(&spec));
            assert_eq!(batch_size, 1);
            assert!(active_tiles >= 1 && active_tiles <= 120);
            assert!(loops[0].trip_count >= 1);
            assert!(nocs[0].noc_id <= 1);
            if caps[0].slot_id == caps[1].slot_id
                && stage_cap_is_direct_write(caps[0].cap)
                && stage_cap_is_direct_write(caps[1].cap)
            {
                assert!(ranges_disjoint(
                    caps[0].slice_offset,
                    caps[0].slice_offset + caps[0].slice_len,
                    caps[1].slice_offset,
                    caps[1].slice_offset + caps[1].slice_len,
                ));
            }
        }
    }

    trait FrameCheckExt {
        fn arc_hi_ok(&self, spec: &TargetSpecCore) -> bool;
    }

    impl FrameCheckExt for L1Frame {
        fn arc_hi_ok(&self, spec: &TargetSpecCore) -> bool {
            spec.arc_hi < self.fw_end
                && self.fw_end <= self.arena_base
                && self.arena_base < self.arena_end
                && self.arena_end <= self.trisc_base
                && self.trisc_base < self.l1_end
                && self.l1_end <= spec.l1_bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_arc_scratch_clobber_for_non_firmware() {
        let spec = TargetSpecCore::blackhole_p150();
        let bad = Region { addr: 0, size: 64, life_start: 0, life_end: 0, persistent: false, is_firmware: false };
        let ok = Region { addr: 0, size: 64, life_start: 0, life_end: 0, persistent: true, is_firmware: true };
        assert!(!region_safe(&spec, &bad));
        assert!(region_safe(&spec, &ok));
    }

    #[test]
    fn rejects_l1_overlap_on_shared_lifetime() {
        let spec = TargetSpecCore::blackhole_p150();
        let a = Region { addr: 0x30000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false };
        let b_overlap = Region { addr: 0x30800, size: 4096, life_start: 2, life_end: 4, persistent: false, is_firmware: false };
        let b_disjoint_time = Region { addr: 0x30800, size: 4096, life_start: 3, life_end: 4, persistent: false, is_firmware: false };
        assert!(!check_regions_safe(&spec, &[a, b_overlap]));
        assert!(check_regions_safe(&spec, &[a, b_disjoint_time]));
        assert!(!check_regions_sweep_safe(&[b_overlap, a], &spec));
        assert!(check_regions_sweep_safe(&[b_disjoint_time, a], &spec));
    }

    #[test]
    fn validates_5_band_l1_frame_and_large_sweep_line() {
        let spec = TargetSpecCore::blackhole_p150();
        let ok_frame = L1Frame::blackhole_p150();
        assert!(check_l1_frame_valid(&ok_frame, &spec));

        let bad_overlap = L1Frame { fw_end: 0x04_0000, ..ok_frame };
        assert!(!check_l1_frame_valid(&bad_overlap, &spec));

        let bad_align = L1Frame { arena_base: 0x03_0004, ..ok_frame };
        assert!(!check_l1_frame_valid(&bad_align, &spec));

        let bad_oob = L1Frame { l1_end: 0x19_0000, ..ok_frame };
        assert!(!check_l1_frame_valid(&bad_oob, &spec));

        // 40 regions in reversed order to exercise merge-sort path (> 16).
        let mut regs = Vec::new();
        for i in (0..40u64).rev() {
            regs.push(Region {
                addr: 0x03_0000 + i * 1024,
                size: 1024,
                life_start: 0,
                life_end: 10,
                persistent: false,
                is_firmware: false,
            });
        }
        assert!(check_regions_sweep_safe(&regs, &spec));
        // Introduce an overlap between distant unsorted entries.
        regs.push(Region {
            addr: 0x03_0000 + 17 * 1024 + 512,
            size: 1024,
            life_start: 5,
            life_end: 6,
            persistent: false,
            is_firmware: false,
        });
        assert!(!check_regions_sweep_safe(&regs, &spec));
    }

    #[test]
    fn validates_stage_contracts_framing() {
        let ok = [
            StageCap { stage_idx: 0, slot_id: 0, cap: CAP_APPEND_SLICE, slice_offset: 0, slice_len: 4096, slot_capacity: 8192 },
            StageCap { stage_idx: 1, slot_id: 0, cap: CAP_APPEND_SLICE, slice_offset: 4096, slice_len: 4096, slot_capacity: 8192 },
            StageCap { stage_idx: 2, slot_id: 0, cap: CAP_RO, slice_offset: 0, slice_len: 8192, slot_capacity: 8192 },
            StageCap { stage_idx: 0, slot_id: 1, cap: CAP_PING_PONG, slice_offset: 0, slice_len: 2048, slot_capacity: 4096 },
            StageCap { stage_idx: 1, slot_id: 2, cap: CAP_NONE, slice_offset: 0, slice_len: 0, slot_capacity: 4096 },
        ];
        assert!(check_stage_contracts_safe(&ok));

        let append_overlap = [
            StageCap { stage_idx: 0, slot_id: 0, cap: CAP_APPEND_SLICE, slice_offset: 0, slice_len: 4096, slot_capacity: 8192 },
            StageCap { stage_idx: 1, slot_id: 0, cap: CAP_APPEND_SLICE, slice_offset: 2048, slice_len: 4096, slot_capacity: 8192 },
        ];
        assert!(!check_stage_contracts_safe(&append_overlap));

        let bad_pp = [
            StageCap { stage_idx: 0, slot_id: 1, cap: CAP_PING_PONG, slice_offset: 0, slice_len: 4096, slot_capacity: 6144 },
        ];
        assert!(!check_stage_contracts_safe(&bad_pp));

        let bad_none = [
            StageCap { stage_idx: 0, slot_id: 2, cap: CAP_NONE, slice_offset: 0, slice_len: 16, slot_capacity: 4096 },
        ];
        assert!(!check_stage_contracts_safe(&bad_none));

        let bad_oob = [
            StageCap { stage_idx: 0, slot_id: 3, cap: CAP_WO, slice_offset: 4096, slice_len: 4096, slot_capacity: 6144 },
        ];
        assert!(!check_stage_contracts_safe(&bad_oob));
    }

    #[test]
    fn validates_static_loop_inductive_o1() {
        let append_ok = StaticLoopSpec {
            trip_count: 1_000_000,
            base_offset: 0,
            step_stride: 4096,
            step_bytes: 4096,
            slot_capacity: 1_000_000 * 4096,
            barrier_seq_start: 10,
            barrier_seq_delta: 2,
            ping_pong: false,
            l1_align_bytes: 16,
        };
        assert!(check_static_loop_safe(&append_ok));

        let append_oob = StaticLoopSpec { slot_capacity: append_ok.slot_capacity - 16, ..append_ok };
        assert!(!check_static_loop_safe(&append_oob));

        let append_alias = StaticLoopSpec { step_stride: 2048, ..append_ok };
        assert!(!check_static_loop_safe(&append_alias));

        let pp_ok = StaticLoopSpec {
            trip_count: 1_000_000_000,
            base_offset: 0x1000,
            step_stride: 0,
            step_bytes: 4096,
            slot_capacity: 0x1000 + 8192,
            barrier_seq_start: 1,
            barrier_seq_delta: 4,
            ping_pong: true,
            l1_align_bytes: 16,
        };
        assert!(check_static_loop_safe(&pp_ok));

        let pp_oob = StaticLoopSpec { slot_capacity: 0x1000 + 6144, ..pp_ok };
        assert!(!check_static_loop_safe(&pp_oob));

        let bar_overflow = StaticLoopSpec { barrier_seq_start: u64::MAX - 5, ..pp_ok };
        assert!(!check_static_loop_safe(&bar_overflow));
    }

    #[test]
    fn rejects_outstanding_only_read_dual_noc_and_small_dram_sys1419() {
        let spec = TargetSpecCore::blackhole_p150();
        let race = NocOp {
            direction: NOC_DIR_READ, noc_id: 0, is_dram_src: true, is_dram_dst: false, size_bytes: 4096,
            guard_kind: GUARD_OUTSTANDING_ID, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        };
        let sys1419 = NocOp { size_bytes: 1024, guard_kind: GUARD_GLOBAL_LANDED_NOC0, ..race };
        let wrong_guard_noc0 = NocOp { guard_kind: GUARD_GLOBAL_LANDED_NOC1, ..race };
        let wrong_dram_read_noc1 = NocOp { noc_id: 1, guard_kind: GUARD_GLOBAL_LANDED_NOC1, ..race };
        let safe_legacy = NocOp { size_bytes: 4096, guard_kind: GUARD_GLOBAL_LANDED, ..race };
        let safe_noc0 = NocOp { size_bytes: 17408, guard_kind: GUARD_GLOBAL_LANDED_NOC0, ..race };
        let dram_write_ok = NocOp {
            direction: NOC_DIR_WRITE, noc_id: 1, is_dram_src: false, is_dram_dst: true, size_bytes: 4096,
            guard_kind: GUARD_WR_ACK, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        };
        let dram_write_wrong_noc0 = NocOp { noc_id: 0, ..dram_write_ok };
        let l1_read_noc1_ok = NocOp {
            direction: NOC_DIR_READ, noc_id: 1, is_dram_src: false, is_dram_dst: false, size_bytes: 256,
            guard_kind: GUARD_GLOBAL_LANDED_NOC1, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        };
        let l1_read_noc1_wrong_guard = NocOp { guard_kind: GUARD_GLOBAL_LANDED_NOC0, ..l1_read_noc1_ok };

        assert!(!noc_op_safe(&spec, &race));
        assert!(!noc_op_safe(&spec, &sys1419));
        assert!(!noc_op_safe(&spec, &wrong_guard_noc0));
        assert!(!noc_op_safe(&spec, &wrong_dram_read_noc1));
        assert!(noc_op_safe(&spec, &safe_legacy));
        assert!(noc_op_safe(&spec, &safe_noc0));
        assert!(noc_op_safe(&spec, &dram_write_ok));
        assert!(!noc_op_safe(&spec, &dram_write_wrong_noc0));
        assert!(noc_op_safe(&spec, &l1_read_noc1_ok));
        assert!(!noc_op_safe(&spec, &l1_read_noc1_wrong_guard));
    }

    #[test]
    fn validates_sys1419_tail_safe_chunking() {
        assert!(check_dram_bulk_chunks_safe(17408, 16384, 2048, 64));
        assert!(!check_dram_bulk_chunks_safe(1024, 16384, 2048, 64));
        assert!(!check_dram_bulk_chunks_safe(4100, 16384, 2048, 64));

        // 17408 = 16384 + 1024 -> splits into 14336 + 3072 (zero sub-2KiB tails).
        let c1 = dram_tail_safe_chunk(17408, 16384, 2048);
        assert_eq!(c1, 14336);
        let rem1 = 17408 - c1;
        assert_eq!(rem1, 3072);
        let c2 = dram_tail_safe_chunk(rem1, 16384, 2048);
        assert_eq!(c2, 3072);
        assert_eq!(rem1 - c2, 0);
    }

    #[test]
    fn rejects_linked_or_unacked_mcast() {
        let spec = TargetSpecCore::blackhole_p150();
        let linked = NocOp {
            direction: NOC_DIR_MCAST, noc_id: 0, is_dram_src: false, is_dram_dst: false, size_bytes: 4096,
            guard_kind: GUARD_WR_ACK, linked_mcast: true, acked_mcast: true, bounded_wait: true, used_after: true,
        };
        let unacked = NocOp { linked_mcast: false, acked_mcast: false, ..linked };
        let safe = NocOp { linked_mcast: false, acked_mcast: true, ..linked };
        assert!(!noc_op_safe(&spec, &linked));
        assert!(!noc_op_safe(&spec, &unacked));
        assert!(noc_op_safe(&spec, &safe));
    }

    #[test]
    fn rejects_trisc_mismatch_and_uninvalidated_overlay() {
        let spec = TargetSpecCore::blackhole_p150();
        let mismatch = TriscStep { t0_trips: 4, t1_trips: 3, t2_trips: 4, single_cb_producer: true, bounded_wait: true };
        let dual_cb = TriscStep { t0_trips: 4, t1_trips: 4, t2_trips: 4, single_cb_producer: false, bounded_wait: true };
        let ok_trisc = TriscStep { t0_trips: 4, t1_trips: 4, t2_trips: 4, single_cb_producer: true, bounded_wait: true };
        assert!(!trisc_step_safe(&spec, &mismatch));
        assert!(!trisc_step_safe(&spec, &dual_cb));
        assert!(trisc_step_safe(&spec, &ok_trisc));

        assert!(!overlay_op_safe(&spec, &OverlayOp { slot_addr: 0x10000, size_bytes: 4096, icache_invalidated: false }));
        assert!(overlay_op_safe(&spec, &OverlayOp { slot_addr: 0x10000, size_bytes: 4096, icache_invalidated: true }));
    }

    #[test]
    fn enforces_monotonic_barriers_and_exact_shard_cover() {
        assert!(check_barriers_monotonic(&[1, 2, 5, 9]));
        assert!(!check_barriers_monotonic(&[0, 1]));
        assert!(!check_barriers_monotonic(&[1, 3, 3]));
        assert!(check_shards_cover_sorted(
            8,
            &[ShardSpan { strip_start: 0, strip_count: 4 }, ShardSpan { strip_start: 4, strip_count: 4 }]
        ));
        assert!(!check_shards_cover_sorted(
            8,
            &[ShardSpan { strip_start: 0, strip_count: 3 }, ShardSpan { strip_start: 4, strip_count: 4 }]
        ));
    }
}
