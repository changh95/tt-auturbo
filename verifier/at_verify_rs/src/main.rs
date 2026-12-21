// SPDX-License-Identifier: Apache-2.0
//! Native <1ms CLI driver for the Kani+Verus formally proved Blackhole p150 AT-Schedule verifier.
//!
//! Usage:
//!   at-verify-rs --spec targets/blackhole_p150/spec.json --schedule model.atschedule.json [--graph model.atgraph.json] [--json]

use at_verify_rs::kernel::{
    self, NocOp, OverlayOp, Region, ShardSpan, TargetSpecCore, TriscStep, GUARD_GLOBAL_LANDED,
    GUARD_NONE, GUARD_OUTSTANDING_ID, GUARD_WR_ACK, NOC_DIR_MCAST, NOC_DIR_READ, NOC_DIR_WRITE,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::process;

#[derive(Debug, Deserialize)]
struct SpecJson {
    target_id: String,
    grid: GridJson,
    memory: MemoryJson,
    compute: ComputeJson,
    #[serde(rename = "silicon_hazards")]
    hazards: HazardsJson,
    l1_layout_defaults: HashMap<String, u64>,
}

#[derive(Debug, Deserialize)]
struct GridJson {
    usable_tiles: u64,
}

#[derive(Debug, Deserialize)]
struct MemoryJson {
    l1_end_addr: u64,
    l1_align_bytes: u64,
    arc_scratch_addr: u64,
    arc_scratch_bytes: u64,
    dram_min_req_bytes: u64,
    dram_align_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct ComputeJson {
    tile_dim: u64,
    k_tile_multiple: u64,
    min_m_group_rows: u64,
    supported_formats: Vec<String>,
    supported_fidelities: Vec<u64>,
}

#[derive(Debug, Deserialize)]
struct HazardsJson {
    noc_read_landing_race: bool,
    require_global_landed_barrier: bool,
    require_overlay_icache_invalidate: bool,
    require_single_cb_producer: bool,
    require_trisc_equal_trips: bool,
    require_bounded_waits: bool,
    forbid_unacked_linked_mcast: bool,
}

#[derive(Debug, Deserialize)]
struct ScheduleJson {
    model_name: String,
    target_id: String,
    batch_size: i64,
    active_tiles: i64,
    input_tensor: String,
    output_tensor: String,
    l1_regions: Vec<L1RegionJson>,
    layers: Vec<LayerJson>,
    noc_transfers: Vec<NocTransferJson>,
    trisc_dispatches: Vec<TriscDispatchJson>,
    #[serde(default)]
    overlay_loads: Vec<OverlayLoadJson>,
    barriers: Vec<BarrierJson>,
}

#[derive(Debug, Deserialize)]
struct L1RegionJson {
    name: String,
    addr: i64,
    size: i64,
    lifetime_start: i64,
    lifetime_end: i64,
    kind: String,
}

#[derive(Debug, Deserialize)]
struct TileShardJson {
    tile_idx: i64,
    strip_start: i64,
    strip_count: i64,
    n_start: i64,
    n_count: i64,
    pin_l1_addr: i64,
    pin_l1_bytes: i64,
    dram_offset: i64,
    dram_bytes: i64,
}

#[derive(Debug, Deserialize)]
struct LayerJson {
    name: String,
    source_op_ids: Vec<String>,
    m_logical: i64,
    m_padded: i64,
    k_logical: i64,
    k_padded: i64,
    n_logical: i64,
    n_padded: i64,
    weight_format: String,
    fidelity: i64,
    l1_pinned: bool,
    input_l1_addr: i64,
    output_l1_addr: i64,
    residual_l1_addr: i64,
    bias_l1_addr: i64,
    bias_l1_bytes: i64,
    shards: Vec<TileShardJson>,
    #[serde(default = "default_kop")]
    op_kind: String,
    #[serde(default)]
    src1_l1_addr: i64,
    #[serde(default)]
    src2_l1_addr: i64,
    #[serde(default)]
    aux_l1_addr: i64,
    #[serde(default)]
    aux_l1_bytes: i64,
    #[serde(default)]
    num_q_heads: i64,
    #[serde(default)]
    num_kv_heads: i64,
    #[serde(default)]
    head_dim: i64,
    #[serde(default)]
    im2col_h_out: i64,
    #[serde(default)]
    im2col_w_out: i64,
    #[serde(default)]
    im2col_c_in: i64,
    #[serde(default)]
    im2col_kh: i64,
    #[serde(default)]
    im2col_kw: i64,
    #[serde(default)]
    im2col_sh: i64,
    #[serde(default)]
    im2col_sw: i64,
    #[serde(default)]
    concat_c0: i64,
    #[serde(default)]
    concat_c1: i64,
    #[serde(default)]
    extra_output_l1_addrs: Vec<i64>,
    #[serde(default = "default_one")]
    m_groups: i64,
    #[serde(default = "default_one")]
    n_groups: i64,
}

fn default_kop() -> String {
    "LINEAR_FUSED".to_string()
}
fn default_one() -> i64 {
    1
}

#[derive(Debug, Deserialize)]
struct NocTransferJson {
    transfer_id: String,
    direction: String,
    src_space: String,
    dst_space: String,
    size_bytes: i64,
    guard_kind: String,
    #[serde(default)]
    linked_mcast: bool,
    #[serde(default = "default_true")]
    acked_mcast: bool,
    #[serde(default = "default_true")]
    bounded_wait: bool,
    #[serde(default = "default_true")]
    used_after: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct TriscDispatchJson {
    step_idx: i64,
    trisc0_trips: i64,
    trisc1_trips: i64,
    trisc2_trips: i64,
    #[serde(default)]
    cb_producers: HashMap<String, String>,
    #[serde(default = "default_true")]
    bounded_wait: bool,
}

#[derive(Debug, Deserialize)]
struct OverlayLoadJson {
    step_idx: i64,
    slot_addr: i64,
    size_bytes: i64,
    emits_icache_invalidate: bool,
}

#[derive(Debug, Deserialize)]
struct BarrierJson {
    barrier_id: String,
    seq_id: i64,
    participating_tiles: Vec<i64>,
    #[serde(default)]
    depends_on_barriers: Vec<String>,
    #[serde(default = "default_true")]
    bounded_wait: bool,
}

#[derive(Debug, Deserialize)]
struct GraphJson {
    inputs: Vec<String>,
    outputs: Vec<String>,
    nodes: Vec<GraphNodeJson>,
}

#[derive(Debug, Deserialize)]
struct GraphNodeJson {
    op_id: String,
}

#[derive(Debug, Serialize)]
struct ViolationOut {
    level: u8,
    rule: String,
    message: String,
}

#[derive(Debug, Serialize)]
struct VerdictOut {
    accepted: bool,
    core_kernel_passed: bool,
    target_id: String,
    model_name: String,
    checks_passed: Vec<String>,
    violations: Vec<ViolationOut>,
}

fn dir_code(s: &str) -> u8 {
    match s {
        "READ" => NOC_DIR_READ,
        "WRITE" => NOC_DIR_WRITE,
        "MCAST" => NOC_DIR_MCAST,
        _ => 255,
    }
}

fn guard_code(s: &str) -> u8 {
    match s {
        "NONE" => GUARD_NONE,
        "OUTSTANDING_ID" => GUARD_OUTSTANDING_ID,
        "GLOBAL_LANDED" => GUARD_GLOBAL_LANDED,
        "WR_ACK" => GUARD_WR_ACK,
        _ => 255,
    }
}

fn single_producer_ok(p: &str) -> bool {
    if p.is_empty() || p.contains(',') || p.contains('+') {
        return false;
    }
    let up = p.to_ascii_uppercase();
    up != "MULTI" && up != "BOTH" && up != "SHARED"
}

fn dfs_cycle(
    u: &str,
    deps: &HashMap<String, Vec<String>>,
    visiting: &mut HashSet<String>,
    visited: &mut HashSet<String>,
) -> bool {
    visiting.insert(u.to_string());
    if let Some(vs) = deps.get(u) {
        for v in vs {
            if visiting.contains(v) {
                return true;
            }
            if deps.contains_key(v) && !visited.contains(v) && dfs_cycle(v, deps, visiting, visited) {
                return true;
            }
        }
    }
    visiting.remove(u);
    visited.insert(u.to_string());
    false
}

fn verify(spec: &SpecJson, sched: &ScheduleJson, graph: Option<&GraphJson>) -> VerdictOut {
    let mut violations: Vec<ViolationOut> = Vec::new();
    let mut passed: Vec<String> = Vec::new();
    macro_rules! fail {
        ($level:expr, $rule:expr, $msg:expr $(,)?) => {{
            violations.push(ViolationOut {
                level: $level,
                rule: ($rule).to_string(),
                message: ($msg),
            });
        }};
    }

    let core_spec = TargetSpecCore {
        usable_tiles: spec.grid.usable_tiles,
        l1_bytes: spec.memory.l1_end_addr,
        l1_align: spec.memory.l1_align_bytes,
        arc_lo: spec.memory.arc_scratch_addr,
        arc_hi: spec.memory.arc_scratch_addr.saturating_add(spec.memory.arc_scratch_bytes),
        dram_min_req: spec.memory.dram_min_req_bytes,
        require_global_landed: spec.hazards.noc_read_landing_race && spec.hazards.require_global_landed_barrier,
        require_overlay_icache: spec.hazards.require_overlay_icache_invalidate,
        forbid_unacked_linked_mcast: spec.hazards.forbid_unacked_linked_mcast,
        require_bounded_waits: spec.hazards.require_bounded_waits,
        require_trisc_equal_trips: spec.hazards.require_trisc_equal_trips,
        require_single_cb_producer: spec.hazards.require_single_cb_producer,
    };

    // Basic target & batch invariants
    if sched.target_id != spec.target_id {
        fail!(1, "TARGET_MISMATCH", format!("Schedule target {:?} != {:?}", sched.target_id, spec.target_id));
    }
    if sched.batch_size != 1 {
        fail!(1, "BATCH_NOT_ONE", format!("tt-auturbo requires batch_size==1, got {}", sched.batch_size));
    }
    if sched.active_tiles < 1 || (sched.active_tiles as u64) > spec.grid.usable_tiles {
        fail!(
            1,
            "ACTIVE_TILES_OUT_OF_RANGE",
            format!("active_tiles={} outside [1, {}]", sched.active_tiles, spec.grid.usable_tiles),
        );
    }

    // =========================================================================
    // LEVEL 1: Static L1 & DRAM Memory Safety
    // =========================================================================
    let l1_v_before = violations.len();
    let mut core_regions: Vec<Region> = Vec::with_capacity(sched.l1_regions.len());
    for r in &sched.l1_regions {
        if r.size <= 0 {
            fail!(1, "L1_NONPOSITIVE_SIZE", format!("Region {:?} has size {}", r.name, r.size));
        }
        let end = r.addr.saturating_add(r.size);
        if r.addr < 0 || end < 0 || (end as u64) > spec.memory.l1_end_addr {
            fail!(
                1,
                "L1_OUT_OF_BOUNDS",
                format!("Region {:?} [0x{:x}, 0x{:x}) exceeds L1 limit 0x{:x}", r.name, r.addr, end, spec.memory.l1_end_addr),
            );
        }
        let align = spec.memory.l1_align_bytes as i64;
        if r.addr % align != 0 || r.size % align != 0 {
            fail!(
                1,
                "L1_UNALIGNED",
                format!("Region {:?} (addr=0x{:x}, size={}) not {}-byte aligned", r.name, r.addr, r.size, align),
            );
        }
        if r.kind != "firmware"
            && r.addr >= 0
            && end >= 0
            && kernel::ranges_overlap(r.addr as u64, end as u64, core_spec.arc_lo, core_spec.arc_hi)
        {
            fail!(
                1,
                "L1_ARC_SCRATCH_CLOBBER",
                format!("Non-firmware region {:?} overlaps ARC scratch [0x{:x}, 0x{:x})", r.name, core_spec.arc_lo, core_spec.arc_hi),
            );
        }
        let persistent = r.lifetime_start < 0 || r.lifetime_end < 0;
        core_regions.push(Region {
            addr: r.addr.max(0) as u64,
            size: r.size.max(0) as u64,
            life_start: r.lifetime_start.max(0) as u64,
            life_end: r.lifetime_end.max(0) as u64,
            persistent,
            is_firmware: r.kind == "firmware",
        });
    }

    for i in 0..sched.l1_regions.len() {
        for j in (i + 1)..sched.l1_regions.len() {
            let a = &core_regions[i];
            let b = &core_regions[j];
            if kernel::lifetimes_overlap(a, b)
                && kernel::ranges_overlap(a.addr, a.addr.saturating_add(a.size), b.addr, b.addr.saturating_add(b.size))
            {
                fail!(
                    1,
                    "L1_REGION_OVERLAP",
                    format!(
                        "Regions {:?} [0x{:x}, 0x{:x}) and {:?} [0x{:x}, 0x{:x}) overlap in address and lifetime",
                        sched.l1_regions[i].name, a.addr, a.addr + a.size,
                        sched.l1_regions[j].name, b.addr, b.addr + b.size
                    ),
                );
            }
        }
    }

    let arena_lo = *spec.l1_layout_defaults.get("scratch_base").unwrap_or(&0x03_0000) as i64;
    let arena_hi = *spec.l1_layout_defaults.get("trisc0_base").unwrap_or(&0x16_E000) as i64;
    for lyr in &sched.layers {
        if !(arena_lo <= lyr.input_l1_addr && lyr.input_l1_addr < arena_hi) {
            fail!(1, "LAYER_INPUT_ADDR", format!("Layer {} input_l1_addr 0x{:x} outside arena", lyr.name, lyr.input_l1_addr));
        }
        if !(arena_lo <= lyr.output_l1_addr && lyr.output_l1_addr < arena_hi) {
            fail!(1, "LAYER_OUTPUT_ADDR", format!("Layer {} output_l1_addr 0x{:x} outside arena", lyr.name, lyr.output_l1_addr));
        }
        if lyr.input_l1_addr == lyr.output_l1_addr {
            fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} input and output share L1 addr 0x{:x}", lyr.name, lyr.input_l1_addr));
        }
        if !lyr.extra_output_l1_addrs.is_empty() {
            let mut seen_outs: HashSet<i64> = HashSet::new();
            seen_outs.insert(lyr.output_l1_addr);
            for &ea in &lyr.extra_output_l1_addrs {
                if !seen_outs.insert(ea) {
                    fail!(1, "LAYER_MULTI_OUT_ALIAS", format!("Layer {} horizontal fanout outputs alias in L1", lyr.name));
                }
                if !(arena_lo <= ea && ea < arena_hi) {
                    fail!(1, "LAYER_EXTRA_OUT_ADDR", format!("Layer {} extra_output_l1_addr 0x{:x} outside arena", lyr.name, ea));
                }
                if ea == lyr.input_l1_addr {
                    fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} input aliases extra output 0x{:x}", lyr.name, ea));
                }
            }
        }
        if lyr.residual_l1_addr != 0 {
            if lyr.residual_l1_addr == lyr.output_l1_addr {
                fail!(1, "LAYER_RESIDUAL_CLOBBER", format!("Layer {} residual overlaps output 0x{:x}", lyr.name, lyr.output_l1_addr));
            }
            if !(arena_lo <= lyr.residual_l1_addr && lyr.residual_l1_addr < arena_hi) {
                fail!(1, "LAYER_RESIDUAL_ADDR", format!("Layer {} residual_l1_addr outside arena", lyr.name));
            }
        }
        if lyr.src1_l1_addr != 0 && !(arena_lo <= lyr.src1_l1_addr && lyr.src1_l1_addr < arena_hi) {
            fail!(1, "LAYER_SRC1_ADDR", format!("Layer {} src1_l1_addr outside arena", lyr.name));
        }
        if lyr.src2_l1_addr != 0 && !(arena_lo <= lyr.src2_l1_addr && lyr.src2_l1_addr < arena_hi) {
            fail!(1, "LAYER_SRC2_ADDR", format!("Layer {} src2_l1_addr outside arena", lyr.name));
        }
        if lyr.bias_l1_bytes > 0 && !(arena_lo <= lyr.bias_l1_addr && lyr.bias_l1_addr + lyr.bias_l1_bytes <= arena_hi) {
            fail!(1, "LAYER_BIAS_ADDR", format!("Layer {} bias outside L1 arena", lyr.name));
        }
        if lyr.aux_l1_bytes > 0 && !(arena_lo <= lyr.aux_l1_addr && lyr.aux_l1_addr + lyr.aux_l1_bytes <= arena_hi) {
            fail!(1, "LAYER_AUX_ADDR", format!("Layer {} aux table outside L1 arena", lyr.name));
        }
        for sh in &lyr.shards {
            if lyr.l1_pinned && sh.strip_count > 0 {
                if !(arena_lo <= sh.pin_l1_addr && sh.pin_l1_addr + sh.pin_l1_bytes <= arena_hi) {
                    fail!(
                        1,
                        "PIN_WEIGHT_OUT_OF_BOUNDS",
                        format!("Layer {} tile {} pin [0x{:x}, +0x{:x}) outside arena", lyr.name, sh.tile_idx, sh.pin_l1_addr, sh.pin_l1_bytes),
                    );
                }
            }
            if !lyr.l1_pinned && sh.strip_count > 0 {
                if (sh.dram_bytes as u64) < spec.memory.dram_min_req_bytes {
                    fail!(
                        1,
                        "DRAM_SYS1419_MIN_SIZE",
                        format!("Layer {} tile {} DRAM bytes {} < {}", lyr.name, sh.tile_idx, sh.dram_bytes, spec.memory.dram_min_req_bytes),
                    );
                }
                if sh.dram_offset < 0 || (sh.dram_offset as u64) % spec.memory.dram_align_bytes != 0 {
                    fail!(1, "DRAM_UNALIGNED", format!("Layer {} tile {} DRAM offset 0x{:x} unaligned", lyr.name, sh.tile_idx, sh.dram_offset));
                }
            }
        }
    }
    if violations.len() == l1_v_before {
        passed.push("L1_STATIC_MEMORY_AND_DRAM_SAFETY".to_string());
    }

    // =========================================================================
    // LEVEL 2: Blackhole Silicon Hazard & Protocol Soundness
    // =========================================================================
    let l2_v_before = violations.len();
    let mut core_nocs: Vec<NocOp> = Vec::with_capacity(sched.noc_transfers.len());
    for tx in &sched.noc_transfers {
        let from_dram = tx.src_space == "DRAM" || tx.dst_space == "DRAM";
        if tx.size_bytes <= 0 {
            fail!(2, "NOC_ZERO_SIZE", format!("Transfer {} has size_bytes={}", tx.transfer_id, tx.size_bytes));
        }
        if from_dram && (tx.size_bytes as u64) < spec.memory.dram_min_req_bytes {
            fail!(
                2,
                "NOC_DRAM_SYS1419",
                format!("Transfer {} DRAM size {} < {} B (SYS-1419)", tx.transfer_id, tx.size_bytes, spec.memory.dram_min_req_bytes),
            );
        }
        if tx.direction == "READ" && tx.used_after && core_spec.require_global_landed && tx.guard_kind != "GLOBAL_LANDED" {
            fail!(
                2,
                "BH_NOC_READ_LANDING_RACE",
                format!("Read transfer {} uses guard {:?}; Blackhole requires GLOBAL_LANDED (Design A)", tx.transfer_id, tx.guard_kind),
            );
        }
        if tx.direction == "MCAST" && core_spec.forbid_unacked_linked_mcast && (tx.linked_mcast || !tx.acked_mcast) {
            fail!(
                2,
                "BH_UNACKED_OR_LINKED_MCAST",
                format!("Mcast {} uses linked={}, acked={}", tx.transfer_id, tx.linked_mcast, tx.acked_mcast),
            );
        }
        if core_spec.require_bounded_waits && !tx.bounded_wait {
            fail!(2, "UNBOUNDED_NOC_WAIT", format!("Transfer {} has unbounded wait", tx.transfer_id));
        }
        core_nocs.push(NocOp {
            direction: dir_code(&tx.direction),
            from_dram,
            size_bytes: tx.size_bytes.max(0) as u64,
            guard_kind: guard_code(&tx.guard_kind),
            linked_mcast: tx.linked_mcast,
            acked_mcast: tx.acked_mcast,
            bounded_wait: tx.bounded_wait,
            used_after: tx.used_after,
        });
    }

    let mut core_overlays: Vec<OverlayOp> = Vec::with_capacity(sched.overlay_loads.len());
    for ov in &sched.overlay_loads {
        if core_spec.require_overlay_icache && !ov.emits_icache_invalidate {
            fail!(
                2,
                "BH_OVERLAY_MISSING_ICACHE_INV",
                format!("Overlay load at step {} (0x{:x}) missing RISCV_IC_INVALIDATE", ov.step_idx, ov.slot_addr),
            );
        }
        core_overlays.push(OverlayOp {
            slot_addr: ov.slot_addr.max(0) as u64,
            size_bytes: ov.size_bytes.max(0) as u64,
            icache_invalidated: ov.emits_icache_invalidate,
        });
    }

    let mut core_triscs: Vec<TriscStep> = Vec::with_capacity(sched.trisc_dispatches.len());
    for td in &sched.trisc_dispatches {
        if core_spec.require_trisc_equal_trips && !(td.trisc0_trips == td.trisc1_trips && td.trisc1_trips == td.trisc2_trips) {
            fail!(
                2,
                "TRISC_TRIP_MISMATCH",
                format!("Step {} TRISC trips differ: T0={}, T1={}, T2={}", td.step_idx, td.trisc0_trips, td.trisc1_trips, td.trisc2_trips),
            );
        }
        let mut all_single = true;
        if core_spec.require_single_cb_producer {
            for (cb_name, prod) in &td.cb_producers {
                if !single_producer_ok(prod) {
                    all_single = false;
                    fail!(
                        2,
                        "CB_MULTIPLE_PRODUCERS",
                        format!("Step {} CB {:?} violates single-producer rule (producer={:?})", td.step_idx, cb_name, prod),
                    );
                }
            }
        }
        if core_spec.require_bounded_waits && !td.bounded_wait {
            fail!(2, "UNBOUNDED_TRISC_WAIT", format!("Step {} TRISC dispatch lacks bounded wait", td.step_idx));
        }
        core_triscs.push(TriscStep {
            t0_trips: td.trisc0_trips.max(0) as u64,
            t1_trips: td.trisc1_trips.max(0) as u64,
            t2_trips: td.trisc2_trips.max(0) as u64,
            single_cb_producer: all_single,
            bounded_wait: td.bounded_wait,
        });
    }
    if violations.len() == l2_v_before {
        passed.push("L2_BLACKHOLE_SILICON_HAZARD_AND_PROTOCOL_SOUNDNESS".to_string());
    }

    // =========================================================================
    // LEVEL 3: Cross-Tile Deadlock Freedom (Kahn Monotonic Barrier DAG)
    // =========================================================================
    let l3_v_before = violations.len();
    let expected_tiles: HashSet<i64> = (0..sched.active_tiles.max(0)).collect();
    let mut barrier_map: HashMap<String, i64> = HashMap::new();
    let mut barrier_deps: HashMap<String, Vec<String>> = HashMap::new();
    let mut core_barriers: Vec<u64> = Vec::with_capacity(sched.barriers.len());
    let mut prev_seq: i64 = 0;

    for b in &sched.barriers {
        if barrier_map.contains_key(&b.barrier_id) {
            fail!(3, "DUPLICATE_BARRIER_ID", format!("Duplicate barrier_id {:?}", b.barrier_id));
        }
        if b.seq_id <= prev_seq {
            fail!(
                3,
                "BARRIER_SEQ_NON_MONOTONIC",
                format!("Barrier {:?} seq_id={} <= previous {} (violates Kahn monotonicity)", b.barrier_id, b.seq_id, prev_seq),
            );
        }
        prev_seq = b.seq_id;
        barrier_map.insert(b.barrier_id.clone(), b.seq_id);
        barrier_deps.insert(b.barrier_id.clone(), b.depends_on_barriers.clone());
        core_barriers.push(b.seq_id.max(0) as u64);

        let part_set: HashSet<i64> = b.participating_tiles.iter().copied().collect();
        if part_set != expected_tiles {
            fail!(
                3,
                "BARRIER_PARTIAL_PARTICIPATION",
                format!("Collective barrier {:?} tiles != active tiles 0..{}", b.barrier_id, sched.active_tiles),
            );
        }
        if core_spec.require_bounded_waits && !b.bounded_wait {
            fail!(3, "UNBOUNDED_BARRIER_WAIT", format!("Barrier {:?} lacks bounded wait", b.barrier_id));
        }
    }

    for (bid, deps) in &barrier_deps {
        for dep in deps {
            match barrier_map.get(dep) {
                None => fail!(3, "BARRIER_UNKNOWN_DEP", format!("Barrier {:?} depends on unknown barrier {:?}", bid, dep)),
                Some(&dep_seq) if dep_seq >= barrier_map[bid] => {
                    fail!(
                        3,
                        "BARRIER_DEPENDENCY_CYCLE",
                        format!("Barrier {:?} (seq {}) depends on non-earlier {:?} (seq {})", bid, barrier_map[bid], dep, dep_seq),
                    );
                }
                _ => {}
            }
        }
    }

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    for bid in barrier_deps.keys() {
        if !visited.contains(bid) && dfs_cycle(bid, &barrier_deps, &mut visiting, &mut visited) {
            fail!(3, "BARRIER_GRAPH_CYCLE", format!("Cycle detected in barrier dependency graph at {:?}", bid));
        }
    }
    if violations.len() == l3_v_before {
        passed.push("L3_KAHN_CROSS_TILE_DEADLOCK_FREEDOM".to_string());
    }

    // =========================================================================
    // LEVEL 4: Logical Tensor Semantic Equivalence & 2D Shard Partitioning
    // =========================================================================
    let l4_v_before = violations.len();
    let tile_d = spec.compute.tile_dim as i64;
    let k_mult = (spec.compute.tile_dim * spec.compute.k_tile_multiple) as i64;
    let min_m = spec.compute.min_m_group_rows as i64;
    let mut core_shard_plans_owned: Vec<(u64, Vec<ShardSpan>)> = Vec::new();

    for lyr in &sched.layers {
        match lyr.op_kind.as_str() {
            "ROPE" => {
                if lyr.num_q_heads <= 0 || lyr.head_dim <= 0 || lyr.head_dim % 2 != 0 {
                    fail!(4, "ROPE_INVALID_SHAPE", format!("Layer {} invalid RoPE heads/dim", lyr.name));
                }
                if lyr.aux_l1_bytes < lyr.m_logical * lyr.head_dim * 4 {
                    fail!(4, "ROPE_AUX_TOO_SMALL", format!("Layer {} RoPE table smaller than seq*head_dim*4", lyr.name));
                }
                continue;
            }
            "BMM" => {
                if lyr.num_q_heads <= 0 || lyr.num_kv_heads <= 0 || lyr.num_q_heads % lyr.num_kv_heads != 0 {
                    fail!(4, "BMM_INVALID_HEADS", format!("Layer {} invalid BMM heads", lyr.name));
                }
                if lyr.src1_l1_addr == 0 {
                    fail!(4, "BMM_MISSING_SRC1", format!("Layer {} BMM missing RHS tensor L1 address", lyr.name));
                }
                continue;
            }
            "FLASH_ATTN" => {
                if lyr.num_q_heads <= 0 || lyr.num_kv_heads <= 0 || lyr.num_q_heads % lyr.num_kv_heads != 0 {
                    fail!(4, "ATTN_INVALID_GQA", format!("Layer {} invalid GQA heads", lyr.name));
                }
                if lyr.src1_l1_addr == 0 || lyr.src2_l1_addr == 0 {
                    fail!(4, "ATTN_MISSING_KV", format!("Layer {} FLASH_ATTN missing K/V L1 address", lyr.name));
                }
                continue;
            }
            "NORM" | "GATED_ACT" | "IM2COL" | "CONCAT_C" => {
                if lyr.op_kind == "GATED_ACT" && lyr.src1_l1_addr == 0 {
                    fail!(4, "GATED_MISSING_SRC1", format!("Layer {} GATED_ACT missing src1", lyr.name));
                }
                if lyr.op_kind == "IM2COL" {
                    if lyr.im2col_kh <= 0 || lyr.im2col_kw <= 0 || lyr.im2col_sh <= 0 || lyr.im2col_sw <= 0 {
                        fail!(4, "IM2COL_INVALID_PARAMS", format!("Layer {} invalid Im2Col kernel/stride", lyr.name));
                    }
                    if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out {
                        fail!(4, "IM2COL_OUT_ROWS", format!("Layer {} m_logical != h_out * w_out", lyr.name));
                    }
                    if lyr.n_logical != lyr.im2col_kh * lyr.im2col_kw * lyr.im2col_c_in {
                        fail!(4, "IM2COL_OUT_COLS", format!("Layer {} n_logical != kh * kw * c_in", lyr.name));
                    }
                }
                if lyr.op_kind == "CONCAT_C" {
                    if lyr.src1_l1_addr == 0 || lyr.concat_c0 + lyr.concat_c1 != lyr.n_logical {
                        fail!(4, "CONCAT_INVALID_CHANNELS", format!("Layer {} invalid ConcatC channels", lyr.name));
                    }
                }
                continue;
            }
            _ => {}
        }

        if lyr.k_padded < lyr.k_logical || lyr.k_padded % k_mult != 0 {
            fail!(4, "TILE_K_PADDING_INVALID", format!("Layer {} k_padded={} invalid", lyr.name, lyr.k_padded));
        }
        if lyr.n_padded < lyr.n_logical || lyr.n_padded % tile_d != 0 {
            fail!(4, "TILE_N_PADDING_INVALID", format!("Layer {} n_padded={} invalid", lyr.name, lyr.n_padded));
        }
        if lyr.m_padded < lyr.m_logical || lyr.m_padded % min_m != 0 {
            fail!(4, "TILE_M_PADDING_INVALID", format!("Layer {} m_padded={} invalid", lyr.name, lyr.m_padded));
        }
        if !spec.compute.supported_formats.contains(&lyr.weight_format) {
            fail!(4, "UNSUPPORTED_WEIGHT_FMT", format!("Layer {} unsupported format {:?}", lyr.name, lyr.weight_format));
        }
        if lyr.fidelity < 0 || !spec.compute.supported_fidelities.contains(&(lyr.fidelity as u64)) {
            fail!(4, "UNSUPPORTED_FIDELITY", format!("Layer {} unsupported fidelity {}", lyr.name, lyr.fidelity));
        }

        let expected_strips = lyr.n_padded / tile_d;
        let m_g = lyr.m_groups.max(1);
        let n_g = if m_g > 1 { lyr.n_groups } else { sched.active_tiles };
        if m_g * n_g > sched.active_tiles {
            fail!(4, "SHARD_2D_OVERFLOW", format!("Layer {} m_groups*n_groups={}*{} > active={}", lyr.name, m_g, n_g, sched.active_tiles));
        }
        let mut seen_tiles: HashSet<i64> = HashSet::new();
        let mut by_tile: HashMap<i64, &TileShardJson> = HashMap::new();
        for sh in &lyr.shards {
            if !seen_tiles.insert(sh.tile_idx) {
                fail!(4, "SHARD_DUPLICATE_TILE", format!("Layer {} duplicate shard for tile {}", lyr.name, sh.tile_idx));
            }
            if sh.n_start != sh.strip_start * tile_d || sh.n_count != sh.strip_count * tile_d {
                fail!(4, "SHARD_N_STRIP_MISMATCH", format!("Layer {} tile {} n/strip mismatch", lyr.name, sh.tile_idx));
            }
            if sh.strip_count < 0 {
                fail!(4, "SHARD_NEGATIVE_STRIPS", format!("Layer {} tile {} negative strips", lyr.name, sh.tile_idx));
            }
            by_tile.insert(sh.tile_idx, sh);
        }

        for mg in 0..m_g {
            let mut spans: Vec<ShardSpan> = Vec::new();
            for tid in (mg * n_g)..((mg + 1) * n_g) {
                if let Some(sh) = by_tile.get(&tid) {
                    if sh.strip_count > 0 {
                        spans.push(ShardSpan {
                            strip_start: sh.strip_start.max(0) as u64,
                            strip_count: sh.strip_count as u64,
                        });
                    }
                }
            }
            spans.sort_by_key(|s| s.strip_start);
            let mut cursor: u64 = 0;
            let mut gap_or_overlap = false;
            for sp in &spans {
                if sp.strip_start != cursor {
                    fail!(
                        4,
                        "SHARD_PARTITION_GAP_OR_OVERLAP",
                        format!("Layer {} mg={} shards fail exact partition at strip {} (got {})", lyr.name, mg, cursor, sp.strip_start),
                    );
                    gap_or_overlap = true;
                    break;
                }
                cursor += sp.strip_count;
            }
            if !gap_or_overlap && cursor != (expected_strips.max(0) as u64) {
                fail!(
                    4,
                    "SHARD_INCOMPLETE_COVERAGE",
                    format!("Layer {} mg={} shards cover {} strips != expected {}", lyr.name, mg, cursor, expected_strips),
                );
            }
            core_shard_plans_owned.push((expected_strips.max(0) as u64, spans));
        }
    }

    if let Some(g) = graph {
        let g_ids: Vec<&str> = g.nodes.iter().map(|n| n.op_id.as_str()).collect();
        let s_ids: Vec<&str> = sched.layers.iter().flat_map(|l| l.source_op_ids.iter().map(|s| s.as_str())).collect();
        let g_set: HashSet<&str> = g_ids.iter().copied().collect();
        let s_set: HashSet<&str> = s_ids.iter().copied().collect();
        if g_set != s_set || g_ids.len() != s_ids.len() {
            fail!(
                4,
                "GRAPH_OP_COVERAGE_MISMATCH",
                format!("Scheduled ops ({}) do not cover ATGraph ops ({}) 1:1", s_ids.len(), g_ids.len()),
            );
        }
        if g.inputs.first().map(|s| s.as_str()) != Some(sched.input_tensor.as_str())
            || g.outputs.first().map(|s| s.as_str()) != Some(sched.output_tensor.as_str())
        {
            fail!(4, "GRAPH_IO_MISMATCH", "Schedule input/output tensor names diverge from ATGraph".to_string());
        }
    }
    if violations.len() == l4_v_before {
        passed.push("L4_TENSOR_SEMANTIC_EQUIVALENCE".to_string());
    }

    // Also run the exact Kani+Verus-proved core decision kernel as a mandatory double-check!
    let core_shard_refs: Vec<(u64, &[ShardSpan])> = core_shard_plans_owned
        .iter()
        .map(|(exp, vec)| (*exp, vec.as_slice()))
        .collect();
    let core_ok = kernel::verify_core_schedule(
        &core_spec,
        sched.batch_size.max(0) as u64,
        sched.active_tiles.max(0) as u64,
        &core_regions,
        &core_nocs,
        &core_triscs,
        &core_overlays,
        &core_barriers,
        &core_shard_refs,
    );
    if !core_ok && violations.is_empty() {
        fail!(1, "CORE_KERNEL_REJECTED", "Formally proved Rust core verification kernel rejected schedule".to_string());
    }

    VerdictOut {
        accepted: violations.is_empty() && core_ok,
        core_kernel_passed: core_ok,
        target_id: spec.target_id.clone(),
        model_name: sched.model_name.clone(),
        checks_passed: passed,
        violations,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut spec_path: Option<String> = None;
    let mut sched_path: Option<String> = None;
    let mut graph_path: Option<String> = None;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--spec" if i + 1 < args.len() => {
                spec_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--schedule" if i + 1 < args.len() => {
                sched_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--graph" if i + 1 < args.len() => {
                graph_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let (Some(sp), Some(scp)) = (spec_path, sched_path) else {
        eprintln!("Usage: at-verify-rs --spec spec.json --schedule model.atschedule.json [--graph model.atgraph.json] [--json]");
        process::exit(2);
    };

    let spec: SpecJson = serde_json::from_str(&fs::read_to_string(&sp).expect("read spec")).expect("parse spec");
    let sched: ScheduleJson = serde_json::from_str(&fs::read_to_string(&scp).expect("read schedule")).expect("parse schedule");
    let graph: Option<GraphJson> = graph_path.map(|gp| {
        serde_json::from_str(&fs::read_to_string(&gp).expect("read graph")).expect("parse graph")
    });

    let verdict = verify(&spec, &sched, graph.as_ref());
    if json_out {
        println!("{}", serde_json::to_string(&verdict).expect("serialize verdict"));
    } else {
        let status = if verdict.accepted { "ACCEPTED" } else { "REJECTED" };
        println!(
            "[AT-Verify-RS (Kani+Verus Proved)] {} | model={} target={} | passed={} violations={}",
            status,
            verdict.model_name,
            verdict.target_id,
            verdict.checks_passed.len(),
            verdict.violations.len()
        );
        for v in &verdict.violations {
            println!("  [L{} {}] {}", v.level, v.rule, v.message);
        }
    }
    if !verdict.accepted {
        process::exit(1);
    }
}
