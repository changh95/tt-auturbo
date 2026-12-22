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

/// 128-bit active tile bitmask representing tiles 0..127 (Blackhole 120 usable tiles, AT_MAX_TILES=128).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileMask {
    pub lo: u64,
    pub hi: u64,
}

impl TileMask {
    #[inline]
    pub const fn empty() -> Self {
        Self { lo: 0, hi: 0 }
    }

    #[inline]
    pub const fn from_tile(tile_idx: u64) -> Self {
        if tile_idx < 64 {
            Self { lo: 1u64 << tile_idx, hi: 0 }
        } else if tile_idx < AT_MAX_TILES {
            Self { lo: 0, hi: 1u64 << (tile_idx - 64) }
        } else {
            Self { lo: 0, hi: 0 }
        }
    }

    #[inline]
    pub const fn from_active_tiles(n: u64) -> Self {
        if n == 0 {
            Self { lo: 0, hi: 0 }
        } else if n < 64 {
            Self { lo: (1u64 << n) - 1, hi: 0 }
        } else if n == 64 {
            Self { lo: u64::MAX, hi: 0 }
        } else if n < AT_MAX_TILES {
            Self { lo: u64::MAX, hi: (1u64 << (n - 64)) - 1 }
        } else {
            Self { lo: u64::MAX, hi: u64::MAX }
        }
    }

    #[inline]
    pub const fn is_non_empty(&self) -> bool {
        (self.lo | self.hi) != 0
    }

    #[inline]
    pub const fn is_subset_of(&self, other: TileMask) -> bool {
        (self.lo & !other.lo) == 0 && (self.hi & !other.hi) == 0
    }

    #[inline]
    pub const fn intersects(&self, other: TileMask) -> bool {
        ((self.lo & other.lo) | (self.hi & other.hi)) != 0
    }

    #[inline]
    pub const fn contains_tile(&self, tile_idx: u64) -> bool {
        if tile_idx < 64 {
            ((self.lo >> tile_idx) & 1u64) != 0
        } else if tile_idx < AT_MAX_TILES {
            ((self.hi >> (tile_idx - 64)) & 1u64) != 0
        } else {
            false
        }
    }

    #[inline]
    pub const fn union(&self, other: TileMask) -> Self {
        Self { lo: self.lo | other.lo, hi: self.hi | other.hi }
    }
}

/// Partial / subgrid synchronization barrier scoped to a 128-bit `TileMask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgridBarrier {
    pub seq_id: u64,
    pub mask: TileMask,
    pub bounded_wait: bool,
}

/// Directed channel dependency edge across NoC0 (0), NoC1 (1), or Credit/Sync (2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectiveEdge {
    pub src: u32,
    pub dst: u32,
    pub noc_id: u8,
}

/// Blackhole v0.3 (M2) TRISC microkernel hardware-limit step descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// 2D SUMMA distributed matmul grid and Dual-NoC A/W multicast specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// 1-hop 2D spatial halo strip partition specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialHaloSpec {
    pub h_in: u64,
    pub grid_rows: u64,
    pub halo_top: u64,
    pub halo_bottom: u64,
    pub row_bytes: u64,
    pub l1_budget: u64,
}

/// Blackhole v0.4 (M3) 48 KiB double-buffered ping-pong runtime code overlay descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Blackhole v0.4 (M3) 4-Zone L1 arena + Tier-3 GDDR6 activation spill/prefetch specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Blackhole v0.4 (M3/M4) native BFP2 (DataFormat=15), Block-16 Hadamard (H_16),
/// and physical 16x16 face block-sparsity specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bfp2SparseSpec {
    pub weight_fmt: u8,
    pub total_blocks: u64,
    pub active_blocks: u64,
    pub hadamard_block_dim: u64,
    pub strip_bytes: u64,
    pub k_tiles: u64,
}

/// Blackhole v0.5 (M5) Tier-3 GDDR6 8-channel row-striped activation tensor specification.
///
/// Models row-striped DRAM activation tensors across 8 GDDR6 channels:
/// - `num_stripes = ceil(h_rows / rows_per_stripe)`
/// - Stripe `s` maps to channel `s % 8` at byte range `[dram_base + (s / 8) * row_stride, +row_stride)`
/// - Tile `t in [0, active_tiles)` owns stripes `[t * num_stripes / active_tiles, (t + 1) * num_stripes / active_tiles)`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Level 3 (M2): Partial / subgrid barrier soundness checker over 128-bit `TileMask`.
/// Every barrier must be non-empty, positive in `seq_id`, a subset of `active_mask`,
/// bounded (when required), and strictly monotonic across EVERY overlapping tile pair.
/// Disjoint subgrids (e.g., 10 concurrent row barriers) may share the same `seq_id`.
pub fn check_subgrid_barriers_safe(
    barriers: &[SubgridBarrier],
    active_mask: TileMask,
    require_bounded: bool,
) -> bool {
    let n = barriers.len();
    let mut i = 0;
    while i < n {
        let b = &barriers[i];
        if b.seq_id == 0 {
            return false;
        }
        if !b.mask.is_non_empty() {
            return false;
        }
        if !b.mask.is_subset_of(active_mask) {
            return false;
        }
        if require_bounded && !b.bounded_wait {
            return false;
        }
        let mut j = i + 1;
        while j < n {
            let bj = &barriers[j];
            if b.mask.intersects(bj.mask) && b.seq_id >= bj.seq_id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Level 3 (M2): Strict O(|E|) topological-rank collective deadlock-freedom certificate.
/// Checks `ranks.len() == num_nodes`, in-bounds edge endpoints, valid channel (`0=NoC0,
/// 1=NoC1, 2=Credit/Sync`), and `ranks[src] < ranks[dst]` for every edge.
pub fn check_collective_dag_acyclic(
    num_nodes: u32,
    ranks: &[u64],
    edges: &[CollectiveEdge],
) -> bool {
    if ranks.len() != (num_nodes as usize) {
        return false;
    }
    let mut i = 0;
    while i < edges.len() {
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

/// True iff `fmt` is a supported Blackhole hardware PACR output format (`0=FP32, 5=BF16, 6=BFP8, 7=BFP4`).
#[inline]
pub const fn pack_format_valid(fmt: u8) -> bool {
    fmt == PACK_FMT_FP32
        || fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
}

/// Level 2 (M2): Blackhole microkernel hardware limits checker (`TriscStepV2`).
/// Enforces equal T0/T1/T2 trips, 32-entry `TTI_REPLAY` buffer limit, 65,536-datum BFP unpacker
/// substrip limit (`1..=256`, multiple of 4), 64-row `SETADCXX` limit (`1..=64`, multiple of 8),
/// non-aliasing DST double-buffering (`half0 <= 256`, `half1 <= 256`), valid PACR format,
/// single CB producer, and bounded wait.
#[inline]
pub const fn check_trisc_step_v2_safe(spec: &TargetSpecCore, st: &TriscStepV2) -> bool {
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

pub fn check_trisc_v2_safe(spec: &TargetSpecCore, steps: &[TriscStepV2]) -> bool {
    let mut i = 0;
    while i < steps.len() {
        if !check_trisc_step_v2_safe(spec, &steps[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 4 (M2): 2D SUMMA grid ownership, Dual-NoC A/W multicast isolation, and L1 fit checker.
#[inline]
pub const fn check_summa_2d_safe(s: &Summa2DSpec) -> bool {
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

pub fn check_summa_2d_plans_safe(plans: &[Summa2DSpec]) -> bool {
    let mut i = 0;
    while i < plans.len() {
        if !check_summa_2d_safe(&plans[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 4 (M2): 1-hop 2D spatial halo strip partition and L1 budget soundness checker.
#[inline]
pub const fn check_spatial_halo_safe(s: &SpatialHaloSpec) -> bool {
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
            None => return false,
        }
    };
    if s.halo_top > min_local_rows || s.halo_bottom > min_local_rows {
        return false;
    }
    let with_top = match max_local_rows.checked_add(s.halo_top) {
        Some(v) => v,
        None => return false,
    };
    let total_strip_rows = match with_top.checked_add(s.halo_bottom) {
        Some(v) => v,
        None => return false,
    };
    let strip_bytes = match total_strip_rows.checked_mul(s.row_bytes) {
        Some(v) => v,
        None => return false,
    };
    strip_bytes <= s.l1_budget
}

pub fn check_spatial_halos_safe(halos: &[SpatialHaloSpec]) -> bool {
    let mut i = 0;
    while i < halos.len() {
        if !check_spatial_halo_safe(&halos[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// End-to-end v0.3 (M2) core verification combining all v0.1 + v0.2 (M1) + v0.3 (M2) invariants.
#[allow(clippy::too_many_arguments)]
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
    shard_plans: &[(u64, &[ShardSpan])],
) -> bool {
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
        shard_plans,
    ) {
        return false;
    }
    let active_mask = TileMask::from_active_tiles(active_tiles);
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

/// Level 2 (M3): 48 KiB double-buffered ping-pong runtime code overlay safety checker.
/// Guarantees valid slot index (0 or 1), active-slot non-clobbering (`slot_idx != prev_executing_slot`),
/// disjoint 16-byte-aligned slots inside `[arc_hi, l1_end]`, `0 < load_bytes <= slot_bytes <= 49152`,
/// and mandatory `RISCV_IC_INVALIDATE` on Blackhole.
#[inline]
pub const fn check_overlay_op_v2_safe(spec: &TargetSpecCore, ov: &OverlayOpV2) -> bool {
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
    if !ranges_disjoint(ov.slot0_addr, s0_end, ov.slot1_addr, s1_end) {
        return false;
    }
    if spec.require_overlay_icache && !ov.emits_icache_invalidate {
        return false;
    }
    true
}

pub fn check_overlays_v2_safe(spec: &TargetSpecCore, ovs: &[OverlayOpV2]) -> bool {
    let mut i = 0;
    while i < ovs.len() {
        if !check_overlay_op_v2_safe(spec, &ovs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 1 (M3): Validates 4-Zone L1 monotonic disjointness and alignment inside `[arc_hi, l1_bytes]`.
#[inline]
pub const fn check_tier3_4zone_valid(spec: &TargetSpecCore, t: &Tier3ActivationSpec) -> bool {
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

/// Level 1/2 (M3): Validates 4-Zone L1 layout + Tier-3 GDDR6 spill/prefetch Dual-NoC isolation,
/// Design (A) read-landing guard, and SYS-1419 >=2 KiB + 64B alignment.
#[inline]
pub const fn check_tier3_activation_safe(spec: &TargetSpecCore, t: &Tier3ActivationSpec) -> bool {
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

pub fn check_tier3_activations_safe(spec: &TargetSpecCore, specs: &[Tier3ActivationSpec]) -> bool {
    let mut i = 0;
    while i < specs.len() {
        if !check_tier3_activation_safe(spec, &specs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// True iff `fmt` is a supported Blackhole weight format including BFP2 (`{5=BF16, 6=BFP8, 7=BFP4, 15=BFP2}`).
#[inline]
pub const fn bfp2_weight_format_valid(fmt: u8) -> bool {
    fmt == PACK_FMT_BF16
        || fmt == PACK_FMT_BFP8
        || fmt == PACK_FMT_BFP4
        || fmt == PACK_FMT_BFP2
}

/// Level 4 (M3/M4): Validates native BFP2 (`80 B/face`), Block-16 Hadamard (`0` or `16`),
/// and physical 16x16 face block-sparsity bounds.
#[inline]
pub const fn check_bfp2_sparse_safe(s: &Bfp2SparseSpec) -> bool {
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

pub fn check_bfp2_sparse_specs_safe(specs: &[Bfp2SparseSpec]) -> bool {
    let mut i = 0;
    while i < specs.len() {
        if !check_bfp2_sparse_safe(&specs[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Level 4 (M3/M4): Validates that sparse active 16x16 block indices are strictly increasing
/// (sorted + unique), in `[0, total_blocks)`, and match `active_blocks` in length.
pub fn check_sparse_block_indices_safe(
    total_blocks: u64,
    active_blocks: u64,
    block_indices: &[u64],
) -> bool {
    if total_blocks == 0 || active_blocks > total_blocks {
        return false;
    }
    if (block_indices.len() as u64) != active_blocks {
        return false;
    }
    let mut i = 0;
    while i < block_indices.len() {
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

/// End-to-end v0.4 (M3) core verification combining all v0.1 + v0.2 + v0.3 + v0.4 invariants.
#[allow(clippy::too_many_arguments)]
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
    sparse_block_plans: &[(u64, u64, &[u64])],
    shard_plans: &[(u64, &[ShardSpan])],
) -> bool {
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
        shard_plans,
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
    let mut i = 0;
    while i < sparse_block_plans.len() {
        let (total_b, active_b, idxs) = sparse_block_plans[i];
        if !check_sparse_block_indices_safe(total_b, active_b, idxs) {
            return false;
        }
        i += 1;
    }
    true
}

/// Overflow-free `ceil(a / b)` for positive integers `a >= 1, b >= 1`.
#[inline]
pub const fn ceil_div_pos(a: u64, b: u64) -> u64 {
    ((a - 1) / b) + 1
}

/// Total number of Tier-3 row stripes `ceil(h_rows / rows_per_stripe)` (`h_rows >= 1, rows_per_stripe >= 1`).
#[inline]
pub const fn tier3_num_stripes(s: &Tier3RowStripeSpec) -> u64 {
    ceil_div_pos(s.h_rows, s.rows_per_stripe)
}

/// Per-channel stripe count `ceil(num_stripes / 8)` across 8 GDDR6 channels.
#[inline]
pub const fn tier3_per_ch_stripes(s: &Tier3RowStripeSpec) -> u64 {
    ceil_div_pos(tier3_num_stripes(s), BH_DRAM_CHANNELS)
}

/// Level 1/4 (M5): Validates Tier-3 GDDR6 8-channel row-striped activation tensor safety.
#[inline]
pub const fn check_tier3_row_stripe_safe(s: &Tier3RowStripeSpec) -> bool {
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

/// Level 1/4 (M5): TargetSpec-bound Tier-3 row-stripe validation enforcing hardware
/// SYS-1419 (`dram_min_req`), `dram_align` divisibility, and `usable_tiles` bounds.
#[inline]
pub const fn check_tier3_row_stripe_for_spec(
    spec: &TargetSpecCore,
    s: &Tier3RowStripeSpec,
) -> bool {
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
) -> bool {
    let mut i = 0;
    while i < stripes.len() {
        if !check_tier3_row_stripe_for_spec(spec, &stripes[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// End-to-end v0.5 (M5) core verification combining all v0.1 + v0.2 + v0.3 + v0.4 + v0.5 invariants.
#[allow(clippy::too_many_arguments)]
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
    sparse_block_plans: &[(u64, u64, &[u64])],
    shard_plans: &[(u64, &[ShardSpan])],
) -> bool {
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
        sparse_block_plans,
        shard_plans,
    ) {
        return false;
    }
    if !check_tier3_row_stripes_safe(spec, tier3_row_stripes) {
        return false;
    }
    true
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

    fn any_tile_mask() -> TileMask {
        TileMask {
            lo: kani::any(),
            hi: kani::any(),
        }
    }

    fn any_subgrid_barrier() -> SubgridBarrier {
        SubgridBarrier {
            seq_id: kani::any(),
            mask: any_tile_mask(),
            bounded_wait: kani::any(),
        }
    }

    fn any_collective_edge() -> CollectiveEdge {
        CollectiveEdge {
            src: kani::any(),
            dst: kani::any(),
            noc_id: kani::any(),
        }
    }

    fn any_trisc_step_v2() -> TriscStepV2 {
        TriscStepV2 {
            t0_trips: kani::any(),
            t1_trips: kani::any(),
            t2_trips: kani::any(),
            replay_len: kani::any(),
            substrip_k_tiles: kani::any(),
            nt_rows: kani::any(),
            dual_dst: kani::any(),
            dst_rows_half0: kani::any(),
            dst_rows_half1: kani::any(),
            out_format: kani::any(),
            single_cb_producer: kani::any(),
            bounded_wait: kani::any(),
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

    #[kani::proof]
    pub fn proof_tile_mask_subset_and_active_bounds() {
        let n: u64 = kani::any();
        let t: u64 = kani::any();
        kani::assume(n <= AT_MAX_TILES && t < AT_MAX_TILES);
        let active = TileMask::from_active_tiles(n);
        assert_eq!(active.contains_tile(t), t < n);

        let a = any_tile_mask();
        let b = any_tile_mask();
        if a.is_subset_of(b) && a.contains_tile(t) {
            assert!(b.contains_tile(t));
        }
        if a.contains_tile(t) && b.contains_tile(t) {
            assert!(a.intersects(b));
        }
    }

    #[kani::proof]
    pub fn proof_subgrid_barriers_per_tile_strict_mono_and_oob_3() {
        let active_tiles: u64 = kani::any();
        kani::assume(active_tiles <= 120);
        let active_mask = TileMask::from_active_tiles(active_tiles);
        let bars = [
            any_subgrid_barrier(),
            any_subgrid_barrier(),
            any_subgrid_barrier(),
        ];
        if check_subgrid_barriers_safe(&bars, active_mask, true) {
            let i: usize = kani::any();
            let j: usize = kani::any();
            let t: u64 = kani::any();
            kani::assume(i < 3 && j < 3 && t < AT_MAX_TILES);
            assert!(bars[i].seq_id > 0);
            assert!(bars[i].mask.is_non_empty());
            assert!(bars[i].bounded_wait);
            if bars[i].mask.contains_tile(t) {
                assert!(t < active_tiles);
            }
            if i < j && bars[i].mask.contains_tile(t) && bars[j].mask.contains_tile(t) {
                assert!(bars[i].seq_id < bars[j].seq_id);
            }
        }
    }

    #[kani::proof]
    pub fn proof_collective_dag_acyclic_forbids_cycles_4() {
        let ranks: [u64; 4] = kani::any();
        let edges = [
            any_collective_edge(),
            any_collective_edge(),
            any_collective_edge(),
            any_collective_edge(),
        ];
        if check_collective_dag_acyclic(4, &ranks, &edges) {
            let i0: usize = kani::any();
            let i1: usize = kani::any();
            let i2: usize = kani::any();
            let i3: usize = kani::any();
            kani::assume(i0 < 4 && i1 < 4 && i2 < 4 && i3 < 4);
            let e0 = edges[i0];
            let e1 = edges[i1];
            let e2 = edges[i2];
            let e3 = edges[i3];
            assert!(e0.src < 4 && e0.dst < 4 && e0.noc_id <= COLLECTIVE_CH_CREDIT);
            // No 1-cycle (self-loop)
            assert_ne!(e0.src, e0.dst);
            // No 2-cycle
            if e0.dst == e1.src {
                assert_ne!(e1.dst, e0.src);
            }
            // No 3-cycle
            if e0.dst == e1.src && e1.dst == e2.src {
                assert_ne!(e2.dst, e0.src);
            }
            // No 4-cycle
            if e0.dst == e1.src && e1.dst == e2.src && e2.dst == e3.src {
                assert_ne!(e3.dst, e0.src);
            }
        }
    }

    #[kani::proof]
    pub fn proof_trisc_step_v2_blackhole_limits_soundness() {
        let spec = TargetSpecCore::blackhole_p150();
        let st = any_trisc_step_v2();
        if check_trisc_step_v2_safe(&spec, &st) {
            assert_eq!(st.t0_trips, st.t1_trips);
            assert_eq!(st.t1_trips, st.t2_trips);
            assert!(st.replay_len <= BH_REPLAY_BUF_MAX);
            assert!(st.substrip_k_tiles >= 1 && st.substrip_k_tiles <= BH_BFP_MAX_SUBSTRIP_K_TILES);
            assert_eq!(st.substrip_k_tiles % BH_BFP_K_TILE_MULT, 0);
            assert!(st.substrip_k_tiles * 256 <= 65536);
            assert!(st.nt_rows >= 1 && st.nt_rows <= BH_SETADCXX_MAX_ROWS);
            assert_eq!(st.nt_rows % BH_SETADCXX_ROW_MULT, 0);
            assert!(st.dst_rows_half0 <= BH_DST_HALF_MAX_ROWS);
            assert!(st.dst_rows_half1 <= BH_DST_HALF_MAX_ROWS);
            assert!(ranges_disjoint(0, st.dst_rows_half0, 256, 256 + st.dst_rows_half1));
            assert!(256 + st.dst_rows_half1 <= 512);
            assert!(pack_format_valid(st.out_format));
            assert!(st.single_cb_producer);
            assert!(st.bounded_wait);
        }
    }

    #[kani::proof]
    pub fn proof_trisc_step_v2_rejects_each_hw_overflow() {
        let spec = TargetSpecCore::blackhole_p150();
        let st = any_trisc_step_v2();
        kani::assume(
            st.replay_len > BH_REPLAY_BUF_MAX
                || st.substrip_k_tiles == 0
                || st.substrip_k_tiles > BH_BFP_MAX_SUBSTRIP_K_TILES
                || (st.substrip_k_tiles % BH_BFP_K_TILE_MULT) != 0
                || st.nt_rows == 0
                || st.nt_rows > BH_SETADCXX_MAX_ROWS
                || (st.nt_rows % BH_SETADCXX_ROW_MULT) != 0
                || st.dst_rows_half0 > BH_DST_HALF_MAX_ROWS
                || st.dst_rows_half1 > BH_DST_HALF_MAX_ROWS
                || !pack_format_valid(st.out_format),
        );
        assert!(!check_trisc_step_v2_safe(&spec, &st));
    }

    #[kani::proof]
    pub fn proof_summa_2d_disjoint_grid_and_dual_noc_isolation() {
        // Bounded grid dimensions keep CBMC SAT solving sub-second (unbounded u64 proved in Verus).
        let s = Summa2DSpec {
            p_rows: (kani::any::<u8>() & 0x0F) as u64,
            p_cols: (kani::any::<u8>() & 0x0F) as u64,
            active_tiles: kani::any::<u8>() as u64,
            m_blocks: kani::any::<u16>() as u64,
            n_blocks: kani::any::<u16>() as u64,
            k_blocks: kani::any::<u16>() as u64,
            a_mcast_noc: kani::any(),
            w_mcast_noc: kani::any(),
            l1_buf_bytes: kani::any::<u32>() as u64,
            l1_budget: kani::any::<u32>() as u64,
        };
        if check_summa_2d_safe(&s) {
            let r1 = (kani::any::<u8>() & 0x0F) as u64;
            let c1 = (kani::any::<u8>() & 0x0F) as u64;
            let r2 = (kani::any::<u8>() & 0x0F) as u64;
            let c2 = (kani::any::<u8>() & 0x0F) as u64;
            kani::assume(r1 < s.p_rows && c1 < s.p_cols && r2 < s.p_rows && c2 < s.p_cols);
            let t1 = r1 * s.p_cols + c1;
            let t2 = r2 * s.p_cols + c2;
            assert!(t1 < s.active_tiles && t2 < s.active_tiles);
            if r1 != r2 || c1 != c2 {
                assert_ne!(t1, t2);
            }
            assert_eq!(s.a_mcast_noc, COLLECTIVE_CH_NOC0);
            assert_eq!(s.w_mcast_noc, COLLECTIVE_CH_NOC1);
            assert_ne!(s.a_mcast_noc, s.w_mcast_noc);
            assert!(s.l1_buf_bytes <= s.l1_budget);
        }
    }

    #[kani::proof]
    pub fn proof_spatial_halo_1hop_neighbor_and_l1_fit() {
        // Bounded 7-bit spatial dimensions keep CBMC division circuit sub-second (unbounded proved in Verus).
        let s = SpatialHaloSpec {
            h_in: (kani::any::<u8>() & 0x7F) as u64,
            grid_rows: (kani::any::<u8>() & 0x0F) as u64,
            halo_top: (kani::any::<u8>() & 0x0F) as u64,
            halo_bottom: (kani::any::<u8>() & 0x0F) as u64,
            row_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            l1_budget: kani::any::<u32>() as u64,
        };
        if check_spatial_halo_safe(&s) {
            let q = s.h_in / s.grid_rows;
            let rem = s.h_in % s.grid_rows;
            let r = (kani::any::<u8>() & 0x0F) as u64;
            kani::assume(r < s.grid_rows);
            let row_start = |idx: u64| -> u64 {
                if idx < rem {
                    idx * (q + 1)
                } else {
                    rem * (q + 1) + (idx - rem) * q
                }
            };
            let row_count = |idx: u64| -> u64 {
                if idx < rem { q + 1 } else { q }
            };
            let st = row_start(r);
            let cnt = row_count(r);
            let en = st + cnt;
            assert!(en <= s.h_in);
            if r > 0 {
                let prev_st = row_start(r - 1);
                assert!(st >= s.halo_top);
                assert!(st - s.halo_top >= prev_st);
            }
            if r + 1 < s.grid_rows {
                let next_en = row_start(r + 1) + row_count(r + 1);
                assert!(en + s.halo_bottom <= next_en);
                assert!(en + s.halo_bottom <= s.h_in);
            }
            assert!((cnt + s.halo_top + s.halo_bottom) * s.row_bytes <= s.l1_budget);
            assert_eq!(s.row_bytes % 16, 0);
        }
    }

    #[kani::proof]
    pub fn proof_spatial_halo_rejects_neighbor_exceed_or_unaligned() {
        let s = SpatialHaloSpec {
            h_in: (kani::any::<u8>() & 0x7F) as u64,
            grid_rows: (kani::any::<u8>() & 0x0F) as u64,
            halo_top: (kani::any::<u8>() & 0x1F) as u64,
            halo_bottom: (kani::any::<u8>() & 0x1F) as u64,
            row_bytes: kani::any::<u16>() as u64,
            l1_budget: kani::any::<u32>() as u64,
        };
        let bad_grid = s.grid_rows == 0 || s.h_in < s.grid_rows;
        let bad_align = s.row_bytes == 0 || (s.row_bytes % 16) != 0;
        let bad_halo = !bad_grid && (s.halo_top > s.h_in / s.grid_rows || s.halo_bottom > s.h_in / s.grid_rows);
        kani::assume(bad_grid || bad_align || bad_halo);
        assert!(!check_spatial_halo_safe(&s));
    }

    #[kani::proof]
    pub fn proof_verify_core_schedule_v3_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = any_l1_frame();
        let batch_size: u64 = kani::any();
        let active_tiles: u64 = kani::any();
        let regs = [any_region(), any_region()];
        let caps = [any_stage_cap()];
        let loops = [StaticLoopSpec {
            trip_count: (kani::any::<u8>() & 0x0F) as u64,
            base_offset: (kani::any::<u16>() as u64) * 16,
            step_stride: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            step_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            slot_capacity: kani::any::<u32>() as u64,
            barrier_seq_start: kani::any::<u32>() as u64,
            barrier_seq_delta: (kani::any::<u8>() & 0x0F) as u64,
            ping_pong: kani::any(),
            l1_align_bytes: 16,
        }];
        let nocs = [any_noc_op()];
        let triscs = [any_trisc_step()];
        let triscs_v2 = [any_trisc_step_v2()];
        let ovs = [any_overlay_op()];
        let bars: [u64; 2] = kani::any();
        let subgrids = [any_subgrid_barrier(), any_subgrid_barrier()];
        let dag_ranks: [u64; 3] = kani::any();
        let dag_edges = [any_collective_edge(), any_collective_edge()];
        let summa = [Summa2DSpec {
            p_rows: (kani::any::<u8>() & 0x0F) as u64,
            p_cols: (kani::any::<u8>() & 0x0F) as u64,
            active_tiles: kani::any::<u8>() as u64,
            m_blocks: kani::any::<u16>() as u64,
            n_blocks: kani::any::<u16>() as u64,
            k_blocks: kani::any::<u16>() as u64,
            a_mcast_noc: kani::any(),
            w_mcast_noc: kani::any(),
            l1_buf_bytes: kani::any::<u32>() as u64,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let halos = [SpatialHaloSpec {
            h_in: (kani::any::<u8>() & 0x7F) as u64,
            grid_rows: (kani::any::<u8>() & 0x0F) as u64,
            halo_top: (kani::any::<u8>() & 0x0F) as u64,
            halo_bottom: (kani::any::<u8>() & 0x0F) as u64,
            row_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let spans = [any_shard_span(), any_shard_span()];
        let expected: u64 = kani::any();
        let plans = [(expected, spans.as_slice())];

        if verify_core_schedule_v3(
            &spec,
            &frame,
            batch_size,
            active_tiles,
            &regs,
            &caps,
            &loops,
            &nocs,
            &triscs,
            &triscs_v2,
            &ovs,
            &bars,
            &subgrids,
            3,
            &dag_ranks,
            &dag_edges,
            &summa,
            &halos,
            &plans,
        ) {
            assert_eq!(batch_size, 1);
            assert!(active_tiles >= 1 && active_tiles <= 120);
            assert!(triscs_v2[0].replay_len <= 32);
            assert!(triscs_v2[0].dst_rows_half0 <= 256 && triscs_v2[0].dst_rows_half1 <= 256);
            assert!(pack_format_valid(triscs_v2[0].out_format));
            assert_eq!(summa[0].a_mcast_noc, 0);
            assert_eq!(summa[0].w_mcast_noc, 1);
            assert!(halos[0].grid_rows >= 1 && halos[0].h_in >= halos[0].grid_rows);
            if subgrids[0].mask.intersects(subgrids[1].mask) {
                assert!(subgrids[0].seq_id < subgrids[1].seq_id);
            }
            assert_ne!(dag_edges[0].src, dag_edges[0].dst);
        }
    }

    fn any_overlay_op_v2() -> OverlayOpV2 {
        OverlayOpV2 {
            slot_idx: kani::any(),
            prev_executing_slot: kani::any(),
            slot0_addr: kani::any(),
            slot1_addr: kani::any(),
            slot_bytes: kani::any(),
            load_bytes: kani::any(),
            emits_icache_invalidate: kani::any(),
            l1_end: kani::any(),
        }
    }

    fn any_tier3_activation_spec() -> Tier3ActivationSpec {
        // Use constant HW alignments (16 B L1, 64 B DRAM) so CBMC lowers `%` to bitmasks
        // (unbounded arbitrary l1_align/dram_align is proved in Verus `verus_proofs.rs`).
        Tier3ActivationSpec {
            arena_base: kani::any(),
            arena_end: kani::any(),
            z1_base: kani::any(),
            z1_end: kani::any(),
            z2_base: kani::any(),
            z2_end: kani::any(),
            z3_base: kani::any(),
            z3_end: kani::any(),
            z4_base: kani::any(),
            z4_end: kani::any(),
            spill_noc_id: kani::any(),
            load_noc_id: kani::any(),
            load_guard_kind: kani::any(),
            dram_bytes: kani::any(),
            dram_offset: kani::any(),
            dram_min_req: 2048,
            dram_align: 64,
            l1_align: 16,
        }
    }

    fn any_bfp2_sparse_spec() -> Bfp2SparseSpec {
        Bfp2SparseSpec {
            weight_fmt: kani::any(),
            total_blocks: kani::any(),
            active_blocks: kani::any(),
            hadamard_block_dim: kani::any(),
            strip_bytes: kani::any(),
            k_tiles: kani::any(),
        }
    }

    #[kani::proof]
    pub fn proof_overlay_v2_non_clobber_and_48k_soundness() {
        let spec = TargetSpecCore::blackhole_p150();
        let ov = any_overlay_op_v2();
        if check_overlay_op_v2_safe(&spec, &ov) {
            assert!(ov.slot_idx <= 1);
            assert_ne!(ov.slot_idx, ov.prev_executing_slot);
            assert!(ov.slot_bytes > 0 && ov.slot_bytes <= BH_OVERLAY_SLOT_MAX_BYTES);
            assert!(ov.load_bytes > 0 && ov.load_bytes <= ov.slot_bytes);
            assert!(ov.l1_end <= spec.l1_bytes);
            let s0_end = ov.slot0_addr.checked_add(ov.slot_bytes).unwrap();
            let s1_end = ov.slot1_addr.checked_add(ov.slot_bytes).unwrap();
            assert!(ov.slot0_addr >= spec.arc_hi && s0_end <= ov.l1_end);
            assert!(ov.slot1_addr >= spec.arc_hi && s1_end <= ov.l1_end);
            assert_eq!(ov.slot0_addr % spec.l1_align, 0);
            assert_eq!(ov.slot1_addr % spec.l1_align, 0);
            assert_eq!(ov.slot_bytes % spec.l1_align, 0);
            assert!(ranges_disjoint(ov.slot0_addr, s0_end, ov.slot1_addr, s1_end));
            assert!(ranges_disjoint(ov.slot0_addr, s0_end, spec.arc_lo, spec.arc_hi));
            assert!(ranges_disjoint(ov.slot1_addr, s1_end, spec.arc_lo, spec.arc_hi));
            assert!(ov.emits_icache_invalidate);
        }
    }

    #[kani::proof]
    pub fn proof_overlay_v2_rejects_clobber_48k_or_missing_icache() {
        let spec = TargetSpecCore::blackhole_p150();
        let ov = any_overlay_op_v2();
        kani::assume(
            ov.slot_idx > 1
                || ov.slot_idx == ov.prev_executing_slot
                || ov.slot_bytes == 0
                || ov.slot_bytes > BH_OVERLAY_SLOT_MAX_BYTES
                || ov.load_bytes == 0
                || ov.load_bytes > ov.slot_bytes
                || !ov.emits_icache_invalidate,
        );
        assert!(!check_overlay_op_v2_safe(&spec, &ov));
    }

    #[kani::proof]
    pub fn proof_tier3_4zone_disjoint_and_dual_noc_soundness() {
        let spec = TargetSpecCore::blackhole_p150();
        let t = any_tier3_activation_spec();
        if check_tier3_activation_safe(&spec, &t) {
            // All 6 zone pairs strictly disjoint and inside [arc_hi, l1_bytes].
            assert!(t.arena_base >= spec.arc_hi && t.arena_end <= spec.l1_bytes);
            assert!(ranges_disjoint(t.z1_base, t.z1_end, t.z2_base, t.z2_end));
            assert!(ranges_disjoint(t.z1_base, t.z1_end, t.z3_base, t.z3_end));
            assert!(ranges_disjoint(t.z1_base, t.z1_end, t.z4_base, t.z4_end));
            assert!(ranges_disjoint(t.z2_base, t.z2_end, t.z3_base, t.z3_end));
            assert!(ranges_disjoint(t.z2_base, t.z2_end, t.z4_base, t.z4_end));
            assert!(ranges_disjoint(t.z3_base, t.z3_end, t.z4_base, t.z4_end));
            assert!(ranges_disjoint(t.z1_base, t.z4_end, spec.arc_lo, spec.arc_hi));
            // Dual-NoC isolation + Design (A) guard + SYS-1419 alignment.
            assert_eq!(t.spill_noc_id, COLLECTIVE_CH_NOC1);
            assert_eq!(t.load_noc_id, COLLECTIVE_CH_NOC0);
            assert_ne!(t.spill_noc_id, t.load_noc_id);
            assert!(
                t.load_guard_kind == GUARD_GLOBAL_LANDED
                    || t.load_guard_kind == GUARD_GLOBAL_LANDED_NOC0
            );
            assert_ne!(t.load_guard_kind, GUARD_GLOBAL_LANDED_NOC1);
            assert_ne!(t.load_guard_kind, GUARD_OUTSTANDING_ID);
            assert!(t.dram_bytes >= spec.dram_min_req);
            assert_eq!(t.dram_bytes % spec.dram_align, 0);
            assert_eq!(t.dram_offset % spec.dram_align, 0);
            assert!(t.dram_offset.checked_add(t.dram_bytes).is_some());
        }
    }

    #[kani::proof]
    pub fn proof_tier3_rejects_wrong_noc_guard_or_sys1419() {
        let spec = TargetSpecCore::blackhole_p150();
        let t = any_tier3_activation_spec();
        kani::assume(
            t.spill_noc_id != COLLECTIVE_CH_NOC1
                || t.load_noc_id != COLLECTIVE_CH_NOC0
                || (t.load_guard_kind != GUARD_GLOBAL_LANDED
                    && t.load_guard_kind != GUARD_GLOBAL_LANDED_NOC0)
                || t.dram_bytes < 2048
                || (t.dram_bytes % 64) != 0
                || (t.dram_offset % 64) != 0,
        );
        assert!(!check_tier3_activation_safe(&spec, &t));
    }

    #[kani::proof]
    pub fn proof_bfp2_sparse_and_indices_soundness_4() {
        let s = any_bfp2_sparse_spec();
        let idxs: [u64; 4] = kani::any();
        if check_bfp2_sparse_safe(&s) {
            assert!(bfp2_weight_format_valid(s.weight_fmt));
            assert!(s.k_tiles >= 4 && s.k_tiles % 4 == 0);
            if s.weight_fmt == PACK_FMT_BFP2 {
                assert_eq!(s.strip_bytes, s.k_tiles * 80);
                assert_eq!(s.strip_bytes % 320, 0);
            } else {
                assert!(s.strip_bytes > 0);
            }
            assert!(s.hadamard_block_dim == 0 || s.hadamard_block_dim == 16);
            assert!(s.total_blocks >= 1 && s.active_blocks <= s.total_blocks);

            if check_sparse_block_indices_safe(s.total_blocks, s.active_blocks, &idxs) {
                assert_eq!(s.active_blocks, 4);
                let i: usize = kani::any();
                let j: usize = kani::any();
                kani::assume(i < j && j < 4);
                assert!(idxs[i] < idxs[j]);
                assert!(idxs[j] < s.total_blocks);
                assert_ne!(idxs[i], idxs[j]);
            }
        }
    }

    #[kani::proof]
    pub fn proof_bfp2_sparse_rejects_bad_fmt_hadamard_or_dup_indices() {
        let s = any_bfp2_sparse_spec();
        let bad_spec = !bfp2_weight_format_valid(s.weight_fmt)
            || s.k_tiles < 4
            || (s.k_tiles % 4) != 0
            || (s.hadamard_block_dim != 0 && s.hadamard_block_dim != 16)
            || s.total_blocks == 0
            || s.active_blocks > s.total_blocks
            || (s.weight_fmt == PACK_FMT_BFP2
                && s.k_tiles.checked_mul(80).map_or(true, |exp| s.strip_bytes != exp));
        if bad_spec {
            assert!(!check_bfp2_sparse_safe(&s));
        }

        let total: u64 = kani::any();
        let idxs: [u64; 3] = kani::any();
        let bad_idx = idxs[0] >= idxs[1]
            || idxs[1] >= idxs[2]
            || idxs[0] >= total
            || idxs[1] >= total
            || idxs[2] >= total;
        if bad_idx {
            assert!(!check_sparse_block_indices_safe(total, 3, &idxs));
        }
    }

    #[kani::proof]
    pub fn proof_verify_core_schedule_v4_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = any_l1_frame();
        let batch_size: u64 = kani::any();
        let active_tiles: u64 = kani::any();
        let regs = [any_region(), any_region()];
        let caps = [any_stage_cap()];
        let loops = [StaticLoopSpec {
            trip_count: (kani::any::<u8>() & 0x0F) as u64,
            base_offset: (kani::any::<u16>() as u64) * 16,
            step_stride: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            step_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            slot_capacity: kani::any::<u32>() as u64,
            barrier_seq_start: kani::any::<u32>() as u64,
            barrier_seq_delta: (kani::any::<u8>() & 0x0F) as u64,
            ping_pong: kani::any(),
            l1_align_bytes: 16,
        }];
        let nocs = [any_noc_op()];
        let triscs = [any_trisc_step()];
        let triscs_v2 = [any_trisc_step_v2()];
        let ovs = [any_overlay_op()];
        let ovs_v2 = [any_overlay_op_v2()];
        let tier3 = [any_tier3_activation_spec()];
        let bars: [u64; 2] = kani::any();
        let subgrids = [any_subgrid_barrier(), any_subgrid_barrier()];
        let dag_ranks: [u64; 3] = kani::any();
        let dag_edges = [any_collective_edge()];
        let summa = [Summa2DSpec {
            p_rows: (kani::any::<u8>() & 0x0F) as u64,
            p_cols: (kani::any::<u8>() & 0x0F) as u64,
            active_tiles: kani::any::<u8>() as u64,
            m_blocks: kani::any::<u16>() as u64,
            n_blocks: kani::any::<u16>() as u64,
            k_blocks: kani::any::<u16>() as u64,
            a_mcast_noc: kani::any(),
            w_mcast_noc: kani::any(),
            l1_buf_bytes: kani::any::<u32>() as u64,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let halos = [SpatialHaloSpec {
            h_in: (kani::any::<u8>() & 0x7F) as u64,
            grid_rows: (kani::any::<u8>() & 0x0F) as u64,
            halo_top: (kani::any::<u8>() & 0x0F) as u64,
            halo_bottom: (kani::any::<u8>() & 0x0F) as u64,
            row_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let bfp2 = [any_bfp2_sparse_spec()];
        let sparse_idxs: [u64; 2] = kani::any();
        let sparse_plans = [(bfp2[0].total_blocks, bfp2[0].active_blocks, sparse_idxs.as_slice())];
        let spans = [any_shard_span(), any_shard_span()];
        let expected: u64 = kani::any();
        let plans = [(expected, spans.as_slice())];

        if verify_core_schedule_v4(
            &spec,
            &frame,
            batch_size,
            active_tiles,
            &regs,
            &caps,
            &loops,
            &nocs,
            &triscs,
            &triscs_v2,
            &ovs,
            &ovs_v2,
            &tier3,
            &bars,
            &subgrids,
            3,
            &dag_ranks,
            &dag_edges,
            &summa,
            &halos,
            &bfp2,
            &sparse_plans,
            &plans,
        ) {
            assert_eq!(batch_size, 1);
            assert!(active_tiles >= 1 && active_tiles <= 120);
            assert!(ovs_v2[0].slot_idx <= 1 && ovs_v2[0].slot_idx != ovs_v2[0].prev_executing_slot);
            assert!(ovs_v2[0].load_bytes <= BH_OVERLAY_SLOT_MAX_BYTES && ovs_v2[0].emits_icache_invalidate);
            assert_eq!(tier3[0].spill_noc_id, 1);
            assert_eq!(tier3[0].load_noc_id, 0);
            assert!(tier3[0].dram_bytes >= 2048);
            assert!(bfp2_weight_format_valid(bfp2[0].weight_fmt));
            assert!(sparse_idxs[0] < sparse_idxs[1] && sparse_idxs[1] < bfp2[0].total_blocks);
        }
    }

    fn any_tier3_row_stripe_spec() -> Tier3RowStripeSpec {
        // Bounded widths keep CBMC division/multiplication sub-second; full unbounded u64/int
        // soundness is proved in Verus `verus_proofs.rs`.
        Tier3RowStripeSpec {
            h_rows: (kani::any::<u8>() & 0x7F) as u64,
            row_bytes: kani::any::<u16>() as u64,
            rows_per_stripe: (kani::any::<u8>() & 0x1F) as u64,
            row_stride: kani::any::<u16>() as u64,
            dram_base: kani::any::<u32>() as u64,
            weight_dram_end: kani::any::<u32>() as u64,
            dram_min_req: 2048,
            dram_align: 64,
            active_tiles: (kani::any::<u8>() & 0x7F) as u64,
        }
    }

    #[kani::proof]
    pub fn proof_tier3_row_stripe_injective_and_sys1419() {
        let spec = TargetSpecCore::blackhole_p150();
        let s = any_tier3_row_stripe_spec();
        if check_tier3_row_stripe_for_spec(&spec, &s) {
            let num_stripes = tier3_num_stripes(&s);
            let s1 = (kani::any::<u8>() & 0x7F) as u64;
            let s2 = (kani::any::<u8>() & 0x7F) as u64;
            kani::assume(s1 < num_stripes && s2 < num_stripes && s1 != s2);
            let a1 = s.dram_base + (s1 / BH_DRAM_CHANNELS) * s.row_stride;
            let a2 = s.dram_base + (s2 / BH_DRAM_CHANNELS) * s.row_stride;
            assert!(
                (s1 % BH_DRAM_CHANNELS) != (s2 % BH_DRAM_CHANNELS)
                    || ranges_disjoint(a1, a1 + s.row_stride, a2, a2 + s.row_stride)
            );
            assert!(a1 >= s.weight_dram_end);
            assert!(a2 >= s.weight_dram_end);
            assert!(s.row_stride >= 2048);
            assert_eq!(s.row_stride % 64, 0);
            assert_eq!(a1 % 64, 0);
            assert_eq!(a2 % 64, 0);
            assert!(s.rows_per_stripe * s.row_bytes <= s.row_stride);
        }
    }

    #[kani::proof]
    pub fn proof_tier3_row_stripe_tile_partition_exact() {
        let s = Tier3RowStripeSpec {
            h_rows: (kani::any::<u8>() & 0x3F) as u64,
            row_bytes: kani::any::<u16>() as u64,
            rows_per_stripe: (kani::any::<u8>() & 0x0F) as u64,
            row_stride: kani::any::<u16>() as u64,
            dram_base: kani::any::<u32>() as u64,
            weight_dram_end: kani::any::<u32>() as u64,
            dram_min_req: 2048,
            dram_align: 64,
            active_tiles: (kani::any::<u8>() & 0x0F) as u64,
        };
        if check_tier3_row_stripe_safe(&s) {
            let total = tier3_num_stripes(&s);
            let p = s.active_tiles;
            assert_eq!((0 * total) / p, 0);
            assert_eq!((p * total) / p, total);

            let t1 = (kani::any::<u8>() & 0x0F) as u64;
            let t2 = (kani::any::<u8>() & 0x0F) as u64;
            kani::assume(t1 < t2 && t2 < p);
            let s1_t1 = ((t1 + 1) * total) / p;
            let s0_t2 = (t2 * total) / p;
            assert!(s1_t1 <= s0_t2);

            let st = (kani::any::<u8>() & 0x3F) as u64;
            kani::assume(st < total);
            let owner = ((st + 1) * p - 1) / total;
            assert!(owner < p);
            assert!((owner * total) / p <= st);
            assert!(st < ((owner + 1) * total) / p);
        }
    }

    #[kani::proof]
    pub fn proof_tier3_row_stripe_rejects_bad_layout() {
        let spec = TargetSpecCore::blackhole_p150();
        let s = any_tier3_row_stripe_spec();
        let bad_dims = s.h_rows == 0 || s.row_bytes < 2 || s.rows_per_stripe == 0 || s.active_tiles == 0 || s.active_tiles > 120;
        let bad_sys1419 = s.row_stride < 2048 || (s.row_stride % 64) != 0 || (s.dram_base % 64) != 0;
        let bad_row_ovf = s.rows_per_stripe.checked_mul(s.row_bytes).map_or(true, |v| v > s.row_stride);
        let bad_wt_overlap = s.dram_base < s.weight_dram_end;
        kani::assume(bad_dims || bad_sys1419 || bad_row_ovf || bad_wt_overlap);
        assert!(!check_tier3_row_stripe_for_spec(&spec, &s));
    }

    #[kani::proof]
    pub fn proof_verify_core_schedule_v5_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = any_l1_frame();
        let batch_size: u64 = kani::any();
        let active_tiles: u64 = kani::any();
        let regs = [any_region(), any_region()];
        let caps = [any_stage_cap()];
        let loops = [StaticLoopSpec {
            trip_count: (kani::any::<u8>() & 0x0F) as u64,
            base_offset: (kani::any::<u16>() as u64) * 16,
            step_stride: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            step_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            slot_capacity: kani::any::<u32>() as u64,
            barrier_seq_start: kani::any::<u32>() as u64,
            barrier_seq_delta: (kani::any::<u8>() & 0x0F) as u64,
            ping_pong: kani::any(),
            l1_align_bytes: 16,
        }];
        let nocs = [any_noc_op()];
        let triscs = [any_trisc_step()];
        let triscs_v2 = [any_trisc_step_v2()];
        let ovs = [any_overlay_op()];
        let ovs_v2 = [any_overlay_op_v2()];
        let tier3 = [any_tier3_activation_spec()];
        let row_stripes = [any_tier3_row_stripe_spec()];
        let bars: [u64; 2] = kani::any();
        let subgrids = [any_subgrid_barrier(), any_subgrid_barrier()];
        let dag_ranks: [u64; 3] = kani::any();
        let dag_edges = [any_collective_edge()];
        let summa = [Summa2DSpec {
            p_rows: (kani::any::<u8>() & 0x0F) as u64,
            p_cols: (kani::any::<u8>() & 0x0F) as u64,
            active_tiles: kani::any::<u8>() as u64,
            m_blocks: kani::any::<u16>() as u64,
            n_blocks: kani::any::<u16>() as u64,
            k_blocks: kani::any::<u16>() as u64,
            a_mcast_noc: kani::any(),
            w_mcast_noc: kani::any(),
            l1_buf_bytes: kani::any::<u32>() as u64,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let halos = [SpatialHaloSpec {
            h_in: (kani::any::<u8>() & 0x7F) as u64,
            grid_rows: (kani::any::<u8>() & 0x0F) as u64,
            halo_top: (kani::any::<u8>() & 0x0F) as u64,
            halo_bottom: (kani::any::<u8>() & 0x0F) as u64,
            row_bytes: ((kani::any::<u8>() & 0x3F) as u64) * 16,
            l1_budget: kani::any::<u32>() as u64,
        }];
        let bfp2 = [any_bfp2_sparse_spec()];
        let sparse_idxs: [u64; 2] = kani::any();
        let sparse_plans = [(bfp2[0].total_blocks, bfp2[0].active_blocks, sparse_idxs.as_slice())];
        let spans = [any_shard_span(), any_shard_span()];
        let expected: u64 = kani::any();
        let plans = [(expected, spans.as_slice())];

        if verify_core_schedule_v5(
            &spec,
            &frame,
            batch_size,
            active_tiles,
            &regs,
            &caps,
            &loops,
            &nocs,
            &triscs,
            &triscs_v2,
            &ovs,
            &ovs_v2,
            &tier3,
            &row_stripes,
            &bars,
            &subgrids,
            3,
            &dag_ranks,
            &dag_edges,
            &summa,
            &halos,
            &bfp2,
            &sparse_plans,
            &plans,
        ) {
            assert_eq!(batch_size, 1);
            assert!(active_tiles >= 1 && active_tiles <= 120);
            assert!(row_stripes[0].dram_base >= row_stripes[0].weight_dram_end);
            assert!(row_stripes[0].row_stride >= 2048);
            assert_eq!(row_stripes[0].row_stride % 64, 0);
            assert_eq!(row_stripes[0].dram_base % 64, 0);
            assert!(row_stripes[0].rows_per_stripe * row_stripes[0].row_bytes <= row_stripes[0].row_stride);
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

    #[test]
    fn validates_tile_mask_and_subgrid_barriers() {
        let active_120 = TileMask::from_active_tiles(120);
        assert!(active_120.is_non_empty());
        assert!(active_120.contains_tile(0));
        assert!(active_120.contains_tile(63));
        assert!(active_120.contains_tile(64));
        assert!(active_120.contains_tile(119));
        assert!(!active_120.contains_tile(120));
        assert!(!active_120.contains_tile(127));

        // 10 independent 12-tile row subgrid barriers sharing seq_id=1 concurrently,
        // followed by a full-grid barrier at seq_id=2.
        let mut bars = Vec::new();
        for row in 0..10u64 {
            let mut m = TileMask::empty();
            for col in 0..12u64 {
                m = m.union(TileMask::from_tile(row * 12 + col));
            }
            bars.push(SubgridBarrier { seq_id: 1, mask: m, bounded_wait: true });
        }
        bars.push(SubgridBarrier { seq_id: 2, mask: active_120, bounded_wait: true });
        assert!(check_subgrid_barriers_safe(&bars, active_120, true));

        // Overlapping tiles with non-monotonic seq_id must fail.
        let overlap_bad = [
            SubgridBarrier { seq_id: 2, mask: TileMask::from_tile(0).union(TileMask::from_tile(1)), bounded_wait: true },
            SubgridBarrier { seq_id: 2, mask: TileMask::from_tile(1).union(TileMask::from_tile(2)), bounded_wait: true },
        ];
        assert!(!check_subgrid_barriers_safe(&overlap_bad, active_120, true));

        // Out-of-grid tile (tile 120 when active_tiles=120) must fail.
        let oob_bad = [SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(120), bounded_wait: true }];
        assert!(!check_subgrid_barriers_safe(&oob_bad, active_120, true));

        // Empty mask or unbounded wait must fail.
        let empty_bad = [SubgridBarrier { seq_id: 1, mask: TileMask::empty(), bounded_wait: true }];
        assert!(!check_subgrid_barriers_safe(&empty_bad, active_120, true));
        let unb_bad = [SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(0), bounded_wait: false }];
        assert!(!check_subgrid_barriers_safe(&unb_bad, active_120, true));
    }

    #[test]
    fn validates_collective_dag_topo_rank_acyclic() {
        let ranks = [10, 20, 30, 40];
        let ok_edges = [
            CollectiveEdge { src: 0, dst: 1, noc_id: COLLECTIVE_CH_NOC0 },
            CollectiveEdge { src: 1, dst: 2, noc_id: COLLECTIVE_CH_NOC1 },
            CollectiveEdge { src: 2, dst: 3, noc_id: COLLECTIVE_CH_CREDIT },
            CollectiveEdge { src: 0, dst: 3, noc_id: COLLECTIVE_CH_NOC0 },
        ];
        assert!(check_collective_dag_acyclic(4, &ranks, &ok_edges));

        // Cycle / non-increasing rank rejected.
        let bad_cycle = [
            CollectiveEdge { src: 0, dst: 1, noc_id: COLLECTIVE_CH_NOC0 },
            CollectiveEdge { src: 1, dst: 2, noc_id: COLLECTIVE_CH_NOC1 },
            CollectiveEdge { src: 2, dst: 0, noc_id: COLLECTIVE_CH_CREDIT },
        ];
        assert!(!check_collective_dag_acyclic(4, &ranks, &bad_cycle));

        // Invalid channel (> 2) rejected.
        let bad_ch = [CollectiveEdge { src: 0, dst: 1, noc_id: 3 }];
        assert!(!check_collective_dag_acyclic(4, &ranks, &bad_ch));

        // Out-of-bounds node or rank length mismatch rejected.
        let bad_node = [CollectiveEdge { src: 0, dst: 4, noc_id: 0 }];
        assert!(!check_collective_dag_acyclic(4, &ranks, &bad_node));
        assert!(!check_collective_dag_acyclic(5, &ranks, &ok_edges));
    }

    #[test]
    fn validates_trisc_step_v2_blackhole_limits() {
        let spec = TargetSpecCore::blackhole_p150();
        let ok = TriscStepV2 {
            t0_trips: 8,
            t1_trips: 8,
            t2_trips: 8,
            replay_len: 32,
            substrip_k_tiles: 256,
            nt_rows: 64,
            dual_dst: true,
            dst_rows_half0: 256,
            dst_rows_half1: 256,
            out_format: PACK_FMT_BFP8,
            single_cb_producer: true,
            bounded_wait: true,
        };
        assert!(check_trisc_step_v2_safe(&spec, &ok));
        assert!(check_trisc_step_v2_safe(&spec, &TriscStepV2 { out_format: PACK_FMT_FP32, ..ok }));
        assert!(check_trisc_step_v2_safe(&spec, &TriscStepV2 { out_format: PACK_FMT_BF16, ..ok }));
        assert!(check_trisc_step_v2_safe(&spec, &TriscStepV2 { out_format: PACK_FMT_BFP4, ..ok }));

        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { replay_len: 33, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { substrip_k_tiles: 0, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { substrip_k_tiles: 260, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { substrip_k_tiles: 6, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { nt_rows: 0, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { nt_rows: 72, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { nt_rows: 12, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { dst_rows_half0: 257, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { dst_rows_half1: 257, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { out_format: 3, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { t2_trips: 7, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { single_cb_producer: false, ..ok }));
        assert!(!check_trisc_step_v2_safe(&spec, &TriscStepV2 { bounded_wait: false, ..ok }));
    }

    #[test]
    fn validates_summa_2d_and_spatial_halo_partition() {
        let summa_ok = Summa2DSpec {
            p_rows: 10,
            p_cols: 12,
            active_tiles: 120,
            m_blocks: 4,
            n_blocks: 8,
            k_blocks: 16,
            a_mcast_noc: COLLECTIVE_CH_NOC0,
            w_mcast_noc: COLLECTIVE_CH_NOC1,
            l1_buf_bytes: 262_144,
            l1_budget: 524_288,
        };
        assert!(check_summa_2d_safe(&summa_ok));
        assert!(!check_summa_2d_safe(&Summa2DSpec { p_rows: 11, ..summa_ok }));
        assert!(!check_summa_2d_safe(&Summa2DSpec { p_rows: u64::MAX, p_cols: 2, ..summa_ok }));
        assert!(!check_summa_2d_safe(&Summa2DSpec { w_mcast_noc: 0, ..summa_ok }));
        assert!(!check_summa_2d_safe(&Summa2DSpec { a_mcast_noc: 1, ..summa_ok }));
        assert!(!check_summa_2d_safe(&Summa2DSpec { l1_buf_bytes: 524_289, ..summa_ok }));
        assert!(!check_summa_2d_safe(&Summa2DSpec { k_blocks: 0, ..summa_ok }));

        // 10 rows over 4 grid_rows -> min_local_rows=2, max_local_rows=3, total_strip=3+1+2=6 rows * 512 B = 3072 B.
        let halo_ok = SpatialHaloSpec {
            h_in: 10,
            grid_rows: 4,
            halo_top: 1,
            halo_bottom: 2,
            row_bytes: 512,
            l1_budget: 3072,
        };
        assert!(check_spatial_halo_safe(&halo_ok));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { halo_top: 3, ..halo_ok }));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { halo_bottom: 3, ..halo_ok }));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { l1_budget: 3056, ..halo_ok }));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { row_bytes: 516, ..halo_ok }));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { h_in: 3, ..halo_ok }));
        assert!(!check_spatial_halo_safe(&SpatialHaloSpec { grid_rows: 0, ..halo_ok }));
    }

    #[test]
    fn validates_verify_core_schedule_v3_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = L1Frame::blackhole_p150();
        let regs = [
            Region { addr: 0x03_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
            Region { addr: 0x04_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
        ];
        let caps = [
            StageCap { stage_idx: 0, slot_id: 0, cap: CAP_WO, slice_offset: 0, slice_len: 2048, slot_capacity: 4096 },
        ];
        let loops = [StaticLoopSpec {
            trip_count: 10,
            base_offset: 0,
            step_stride: 0,
            step_bytes: 1024,
            slot_capacity: 2048,
            barrier_seq_start: 1,
            barrier_seq_delta: 2,
            ping_pong: true,
            l1_align_bytes: 16,
        }];
        let nocs = [NocOp {
            direction: NOC_DIR_READ, noc_id: 0, is_dram_src: true, is_dram_dst: false, size_bytes: 4096,
            guard_kind: GUARD_GLOBAL_LANDED_NOC0, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        }];
        let triscs = [TriscStep { t0_trips: 4, t1_trips: 4, t2_trips: 4, single_cb_producer: true, bounded_wait: true }];
        let triscs_v2 = [TriscStepV2 {
            t0_trips: 4, t1_trips: 4, t2_trips: 4, replay_len: 16, substrip_k_tiles: 128, nt_rows: 32,
            dual_dst: true, dst_rows_half0: 128, dst_rows_half1: 128, out_format: PACK_FMT_BF16,
            single_cb_producer: true, bounded_wait: true,
        }];
        let ovs = [OverlayOp { slot_addr: 0x01_0000, size_bytes: 4096, icache_invalidated: true }];
        let bars = [1, 2];
        let subgrids = [
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(0).union(TileMask::from_tile(1)), bounded_wait: true },
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(2).union(TileMask::from_tile(3)), bounded_wait: true },
        ];
        let dag_ranks = [0, 1, 2];
        let dag_edges = [
            CollectiveEdge { src: 0, dst: 1, noc_id: 0 },
            CollectiveEdge { src: 1, dst: 2, noc_id: 1 },
        ];
        let summa = [Summa2DSpec {
            p_rows: 2, p_cols: 2, active_tiles: 4, m_blocks: 2, n_blocks: 2, k_blocks: 4,
            a_mcast_noc: 0, w_mcast_noc: 1, l1_buf_bytes: 4096, l1_budget: 8192,
        }];
        let halos = [SpatialHaloSpec {
            h_in: 16, grid_rows: 4, halo_top: 1, halo_bottom: 1, row_bytes: 256, l1_budget: 4096,
        }];
        let spans = [ShardSpan { strip_start: 0, strip_count: 4 }];
        let plans = [(4, spans.as_slice())];

        assert!(verify_core_schedule_v3(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &triscs_v2, &ovs, &bars,
            &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &plans,
        ));
        // Mutating replay_len to 33 must fail v3 verification.
        let bad_v2 = [TriscStepV2 { replay_len: 33, ..triscs_v2[0] }];
        assert!(!verify_core_schedule_v3(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &bad_v2, &ovs, &bars,
            &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &plans,
        ));
    }

    #[test]
    fn validates_overlay_op_v2_ping_pong_and_48k_cap() {
        let spec = TargetSpecCore::blackhole_p150();
        let ok = OverlayOpV2 {
            slot_idx: 0,
            prev_executing_slot: 1,
            slot0_addr: 0x03_0000,
            slot1_addr: 0x03_C000,
            slot_bytes: BH_OVERLAY_SLOT_MAX_BYTES,
            load_bytes: 49_152,
            emits_icache_invalidate: true,
            l1_end: 0x18_0000,
        };
        assert!(check_overlay_op_v2_safe(&spec, &ok));
        assert!(check_overlay_op_v2_safe(&spec, &OverlayOpV2 { prev_executing_slot: 255, ..ok }));
        assert!(check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot_idx: 1, prev_executing_slot: 0, ..ok }));

        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot_idx: 2, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { prev_executing_slot: 0, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot_bytes: 49_168, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { load_bytes: 49_153, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { load_bytes: 0, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot1_addr: 0x03_8000, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot0_addr: 0x03_0004, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { slot0_addr: 0x00_0010, ..ok }));
        assert!(!check_overlay_op_v2_safe(&spec, &OverlayOpV2 { emits_icache_invalidate: false, ..ok }));
    }

    #[test]
    fn validates_tier3_4zone_and_dual_noc_dram() {
        let spec = TargetSpecCore::blackhole_p150();
        let ok = Tier3ActivationSpec {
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
            spill_noc_id: 1,
            load_noc_id: 0,
            load_guard_kind: GUARD_GLOBAL_LANDED_NOC0,
            dram_bytes: 16_384,
            dram_offset: 64,
            dram_min_req: 2048,
            dram_align: 64,
            l1_align: 16,
        };
        assert!(check_tier3_activation_safe(&spec, &ok));
        assert!(check_tier3_activation_safe(&spec, &Tier3ActivationSpec { load_guard_kind: GUARD_GLOBAL_LANDED, ..ok }));

        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { z1_end: 0x09_0000, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { z2_base: 0x08_0004, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { spill_noc_id: 0, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { load_noc_id: 1, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { load_guard_kind: GUARD_OUTSTANDING_ID, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { load_guard_kind: GUARD_GLOBAL_LANDED_NOC1, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { dram_bytes: 1024, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { dram_bytes: 2064, ..ok }));
        assert!(!check_tier3_activation_safe(&spec, &Tier3ActivationSpec { dram_offset: 32, ..ok }));
    }

    #[test]
    fn validates_bfp2_sparse_and_sorted_unique_indices() {
        let ok_bfp2 = Bfp2SparseSpec {
            weight_fmt: PACK_FMT_BFP2,
            total_blocks: 16,
            active_blocks: 4,
            hadamard_block_dim: 16,
            strip_bytes: 16 * 80,
            k_tiles: 16,
        };
        assert!(check_bfp2_sparse_safe(&ok_bfp2));
        assert!(check_bfp2_sparse_safe(&Bfp2SparseSpec { hadamard_block_dim: 0, ..ok_bfp2 }));
        assert!(check_bfp2_sparse_safe(&Bfp2SparseSpec { weight_fmt: PACK_FMT_BFP4, strip_bytes: 16 * 144, ..ok_bfp2 }));
        assert!(check_bfp2_sparse_safe(&Bfp2SparseSpec { weight_fmt: PACK_FMT_BFP8, strip_bytes: 16 * 272, ..ok_bfp2 }));
        assert!(check_bfp2_sparse_safe(&Bfp2SparseSpec { weight_fmt: PACK_FMT_BF16, strip_bytes: 16 * 512, ..ok_bfp2 }));

        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { weight_fmt: 0, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { weight_fmt: 9, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { k_tiles: 2, strip_bytes: 160, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { k_tiles: 6, strip_bytes: 480, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { strip_bytes: 16 * 80 + 16, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { hadamard_block_dim: 8, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { total_blocks: 0, active_blocks: 0, ..ok_bfp2 }));
        assert!(!check_bfp2_sparse_safe(&Bfp2SparseSpec { active_blocks: 17, ..ok_bfp2 }));

        assert!(check_sparse_block_indices_safe(16, 4, &[0, 3, 7, 15]));
        assert!(check_sparse_block_indices_safe(16, 0, &[]));
        assert!(!check_sparse_block_indices_safe(16, 4, &[0, 3, 3, 15]));
        assert!(!check_sparse_block_indices_safe(16, 4, &[0, 7, 3, 15]));
        assert!(!check_sparse_block_indices_safe(16, 4, &[0, 3, 7, 16]));
        assert!(!check_sparse_block_indices_safe(16, 4, &[0, 3, 7]));
    }

    #[test]
    fn validates_verify_core_schedule_v4_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = L1Frame::blackhole_p150();
        let regs = [
            Region { addr: 0x03_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
            Region { addr: 0x04_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
        ];
        let caps = [
            StageCap { stage_idx: 0, slot_id: 0, cap: CAP_WO, slice_offset: 0, slice_len: 2048, slot_capacity: 4096 },
        ];
        let loops = [StaticLoopSpec {
            trip_count: 10, base_offset: 0, step_stride: 0, step_bytes: 1024, slot_capacity: 2048,
            barrier_seq_start: 1, barrier_seq_delta: 2, ping_pong: true, l1_align_bytes: 16,
        }];
        let nocs = [NocOp {
            direction: NOC_DIR_READ, noc_id: 0, is_dram_src: true, is_dram_dst: false, size_bytes: 4096,
            guard_kind: GUARD_GLOBAL_LANDED_NOC0, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        }];
        let triscs = [TriscStep { t0_trips: 4, t1_trips: 4, t2_trips: 4, single_cb_producer: true, bounded_wait: true }];
        let triscs_v2 = [TriscStepV2 {
            t0_trips: 4, t1_trips: 4, t2_trips: 4, replay_len: 16, substrip_k_tiles: 128, nt_rows: 32,
            dual_dst: true, dst_rows_half0: 128, dst_rows_half1: 128, out_format: PACK_FMT_BF16,
            single_cb_producer: true, bounded_wait: true,
        }];
        let ovs = [OverlayOp { slot_addr: 0x01_0000, size_bytes: 4096, icache_invalidated: true }];
        let ovs_v2 = [
            OverlayOpV2 {
                slot_idx: 0, prev_executing_slot: 255, slot0_addr: 0x03_0000, slot1_addr: 0x03_C000,
                slot_bytes: 49_152, load_bytes: 32_768, emits_icache_invalidate: true, l1_end: 0x18_0000,
            },
            OverlayOpV2 {
                slot_idx: 1, prev_executing_slot: 0, slot0_addr: 0x03_0000, slot1_addr: 0x03_C000,
                slot_bytes: 49_152, load_bytes: 49_152, emits_icache_invalidate: true, l1_end: 0x18_0000,
            },
        ];
        let tier3 = [Tier3ActivationSpec {
            arena_base: 0x03_0000, arena_end: 0x16_E000,
            z1_base: 0x03_0000, z1_end: 0x08_0000,
            z2_base: 0x08_0000, z2_end: 0x0A_0000,
            z3_base: 0x0A_0000, z3_end: 0x15_E000,
            z4_base: 0x15_E000, z4_end: 0x16_E000,
            spill_noc_id: 1, load_noc_id: 0, load_guard_kind: GUARD_GLOBAL_LANDED_NOC0,
            dram_bytes: 8192, dram_offset: 0, dram_min_req: 2048, dram_align: 64, l1_align: 16,
        }];
        let bars = [1, 2];
        let subgrids = [
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(0).union(TileMask::from_tile(1)), bounded_wait: true },
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(2).union(TileMask::from_tile(3)), bounded_wait: true },
        ];
        let dag_ranks = [0, 1, 2];
        let dag_edges = [
            CollectiveEdge { src: 0, dst: 1, noc_id: 0 },
            CollectiveEdge { src: 1, dst: 2, noc_id: 1 },
        ];
        let summa = [Summa2DSpec {
            p_rows: 2, p_cols: 2, active_tiles: 4, m_blocks: 2, n_blocks: 2, k_blocks: 4,
            a_mcast_noc: 0, w_mcast_noc: 1, l1_buf_bytes: 4096, l1_budget: 8192,
        }];
        let halos = [SpatialHaloSpec {
            h_in: 16, grid_rows: 4, halo_top: 1, halo_bottom: 1, row_bytes: 256, l1_budget: 4096,
        }];
        let bfp2 = [Bfp2SparseSpec {
            weight_fmt: PACK_FMT_BFP2, total_blocks: 8, active_blocks: 3, hadamard_block_dim: 16,
            strip_bytes: 16 * 80, k_tiles: 16,
        }];
        let sparse_idxs = [0u64, 4, 7];
        let sparse_plans = [(8u64, 3u64, sparse_idxs.as_slice())];
        let spans = [ShardSpan { strip_start: 0, strip_count: 4 }];
        let plans = [(4, spans.as_slice())];

        assert!(verify_core_schedule_v4(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &triscs_v2, &ovs, &ovs_v2,
            &tier3, &bars, &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &bfp2, &sparse_plans, &plans,
        ));

        // Mutating OverlayOpV2 to clobber active slot must fail v4 verification.
        let bad_ov = [OverlayOpV2 { prev_executing_slot: 0, ..ovs_v2[0] }];
        assert!(!verify_core_schedule_v4(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &triscs_v2, &ovs, &bad_ov,
            &tier3, &bars, &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &bfp2, &sparse_plans, &plans,
        ));
    }

    #[test]
    fn validates_tier3_row_stripe_safe_and_rejects_mutations() {
        let spec = TargetSpecCore::blackhole_p150();
        let ok = Tier3RowStripeSpec {
            h_rows: 320,
            row_bytes: 320 * 32 * 2, // 20,480 B per spatial row (BF16)
            rows_per_stripe: 1,
            row_stride: 20_480,
            dram_base: 0x0100_0000,
            weight_dram_end: 0x0080_0000,
            dram_min_req: 2048,
            dram_align: 64,
            active_tiles: 120,
        };
        assert!(check_tier3_row_stripe_safe(&ok));
        assert!(check_tier3_row_stripe_for_spec(&spec, &ok));
        assert_eq!(tier3_num_stripes(&ok), 320);
        assert_eq!(tier3_per_ch_stripes(&ok), 40);

        // Multi-row stripe packing small rows up to >= 2 KiB SYS-1419.
        let ok_packed = Tier3RowStripeSpec {
            h_rows: 20,
            row_bytes: 256,
            rows_per_stripe: 8,
            row_stride: 2048,
            dram_base: 0x0010_0000,
            weight_dram_end: 0x0010_0000,
            dram_min_req: 2048,
            dram_align: 64,
            active_tiles: 16,
        };
        assert!(check_tier3_row_stripe_for_spec(&spec, &ok_packed));
        assert_eq!(tier3_num_stripes(&ok_packed), 3);
        assert_eq!(tier3_per_ch_stripes(&ok_packed), 1);

        // Mutations: weight DRAM overlap, sub-2KiB stride, row overflow, unaligned base/stride, bad dims.
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { dram_base: 0x007F_FFC0, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { row_stride: 1024, row_bytes: 512, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { rows_per_stripe: 2, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { dram_base: 0x0100_0020, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { row_stride: 20_500, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { h_rows: 0, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { row_bytes: 1, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { rows_per_stripe: 0, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { active_tiles: 0, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { active_tiles: 121, ..ok }));
        assert!(!check_tier3_row_stripe_for_spec(&spec, &Tier3RowStripeSpec { dram_base: u64::MAX - 63, ..ok }));
    }

    #[test]
    fn validates_verify_core_schedule_v5_end_to_end() {
        let spec = TargetSpecCore::blackhole_p150();
        let frame = L1Frame::blackhole_p150();
        let regs = [
            Region { addr: 0x03_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
            Region { addr: 0x04_0000, size: 4096, life_start: 0, life_end: 2, persistent: false, is_firmware: false },
        ];
        let caps = [
            StageCap { stage_idx: 0, slot_id: 0, cap: CAP_WO, slice_offset: 0, slice_len: 2048, slot_capacity: 4096 },
        ];
        let loops = [StaticLoopSpec {
            trip_count: 10, base_offset: 0, step_stride: 0, step_bytes: 1024, slot_capacity: 2048,
            barrier_seq_start: 1, barrier_seq_delta: 2, ping_pong: true, l1_align_bytes: 16,
        }];
        let nocs = [NocOp {
            direction: NOC_DIR_READ, noc_id: 0, is_dram_src: true, is_dram_dst: false, size_bytes: 4096,
            guard_kind: GUARD_GLOBAL_LANDED_NOC0, linked_mcast: false, acked_mcast: true, bounded_wait: true, used_after: true,
        }];
        let triscs = [TriscStep { t0_trips: 4, t1_trips: 4, t2_trips: 4, single_cb_producer: true, bounded_wait: true }];
        let triscs_v2 = [TriscStepV2 {
            t0_trips: 4, t1_trips: 4, t2_trips: 4, replay_len: 16, substrip_k_tiles: 128, nt_rows: 32,
            dual_dst: true, dst_rows_half0: 128, dst_rows_half1: 128, out_format: PACK_FMT_BF16,
            single_cb_producer: true, bounded_wait: true,
        }];
        let ovs = [OverlayOp { slot_addr: 0x01_0000, size_bytes: 4096, icache_invalidated: true }];
        let ovs_v2 = [
            OverlayOpV2 {
                slot_idx: 0, prev_executing_slot: 255, slot0_addr: 0x03_0000, slot1_addr: 0x03_C000,
                slot_bytes: 49_152, load_bytes: 32_768, emits_icache_invalidate: true, l1_end: 0x18_0000,
            },
        ];
        let tier3 = [Tier3ActivationSpec {
            arena_base: 0x03_0000, arena_end: 0x16_E000,
            z1_base: 0x03_0000, z1_end: 0x08_0000,
            z2_base: 0x08_0000, z2_end: 0x0A_0000,
            z3_base: 0x0A_0000, z3_end: 0x15_E000,
            z4_base: 0x15_E000, z4_end: 0x16_E000,
            spill_noc_id: 1, load_noc_id: 0, load_guard_kind: GUARD_GLOBAL_LANDED_NOC0,
            dram_bytes: 8192, dram_offset: 0, dram_min_req: 2048, dram_align: 64, l1_align: 16,
        }];
        let row_stripes = [Tier3RowStripeSpec {
            h_rows: 320, row_bytes: 4096, rows_per_stripe: 1, row_stride: 4096,
            dram_base: 0x0020_0000, weight_dram_end: 0x0010_0000, dram_min_req: 2048, dram_align: 64, active_tiles: 4,
        }];
        let bars = [1, 2];
        let subgrids = [
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(0).union(TileMask::from_tile(1)), bounded_wait: true },
            SubgridBarrier { seq_id: 1, mask: TileMask::from_tile(2).union(TileMask::from_tile(3)), bounded_wait: true },
        ];
        let dag_ranks = [0, 1, 2];
        let dag_edges = [
            CollectiveEdge { src: 0, dst: 1, noc_id: 0 },
            CollectiveEdge { src: 1, dst: 2, noc_id: 1 },
        ];
        let summa = [Summa2DSpec {
            p_rows: 2, p_cols: 2, active_tiles: 4, m_blocks: 2, n_blocks: 2, k_blocks: 4,
            a_mcast_noc: 0, w_mcast_noc: 1, l1_buf_bytes: 4096, l1_budget: 8192,
        }];
        let halos = [SpatialHaloSpec {
            h_in: 16, grid_rows: 4, halo_top: 1, halo_bottom: 1, row_bytes: 256, l1_budget: 4096,
        }];
        let bfp2 = [Bfp2SparseSpec {
            weight_fmt: PACK_FMT_BFP2, total_blocks: 8, active_blocks: 3, hadamard_block_dim: 16,
            strip_bytes: 16 * 80, k_tiles: 16,
        }];
        let sparse_idxs = [0u64, 4, 7];
        let sparse_plans = [(8u64, 3u64, sparse_idxs.as_slice())];
        let spans = [ShardSpan { strip_start: 0, strip_count: 4 }];
        let plans = [(4, spans.as_slice())];

        assert!(verify_core_schedule_v5(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &triscs_v2, &ovs, &ovs_v2,
            &tier3, &row_stripes, &bars, &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &bfp2, &sparse_plans, &plans,
        ));

        let bad_rs = [Tier3RowStripeSpec { dram_base: 0x0008_0000, ..row_stripes[0] }];
        assert!(!verify_core_schedule_v5(
            &spec, &frame, 1, 4, &regs, &caps, &loops, &nocs, &triscs, &triscs_v2, &ovs, &ovs_v2,
            &tier3, &bad_rs, &bars, &subgrids, 3, &dag_ranks, &dag_edges, &summa, &halos, &bfp2, &sparse_plans, &plans,
        ));
    }
}
