// SPDX-License-Identifier: Apache-2.0
//! Native <1ms CLI driver for the Kani+Verus formally proved Blackhole p150 AT-Schedule verifier.
//!
//! Usage:
//!   at-verify-rs --spec targets/blackhole_p150/spec.json --schedule model.atschedule.json [--graph model.atgraph.json] [--json]

use at_verify_rs::kernel::{
    self, Bfp2SparseSpec, CollectiveEdge, L1Frame, NocOp, OverlayOp, OverlayOpV2, Region,
    ShardSpan, SpatialHaloSpec, StageCap, StaticLoopSpec, SubgridBarrier, Summa2DSpec,
    TargetSpecCore, Tier3ActivationSpec, Tier3RowStripeSpec, TileMask, TriscStep, TriscStepV2,
    AT_MAX_TILES, BH_BFP2_FACE_BYTES, BH_BFP_K_TILE_MULT, BH_BFP_MAX_SUBSTRIP_K_TILES,
    BH_DRAM_CHANNELS, BH_DST_HALF_MAX_ROWS, BH_HADAMARD_BLOCK_DIM, BH_OVERLAY_SLOT_MAX_BYTES,
    BH_REPLAY_BUF_MAX, BH_SETADCXX_MAX_ROWS, BH_SETADCXX_ROW_MULT, CAP_APPEND_SLICE, CAP_NONE,
    CAP_PING_PONG, CAP_RO, CAP_WO, COLLECTIVE_CH_CREDIT, COLLECTIVE_CH_NOC0, COLLECTIVE_CH_NOC1,
    GUARD_GLOBAL_LANDED, GUARD_GLOBAL_LANDED_NOC0, GUARD_GLOBAL_LANDED_NOC1, GUARD_NONE,
    GUARD_OUTSTANDING_ID, GUARD_WR_ACK, NOC_DIR_MCAST, NOC_DIR_READ, NOC_DIR_WRITE, PACK_FMT_BF16,
    PACK_FMT_BFP2, PACK_FMT_BFP4, PACK_FMT_BFP8, PACK_FMT_FP32,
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
    #[serde(default)]
    noc: Option<NocJson>,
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
struct NocJson {
    #[serde(default)]
    read_noc: u8,
    #[serde(default = "default_write_noc")]
    write_noc: u8,
    #[serde(default = "default_max_bulk")]
    max_bulk_bytes: u64,
}

fn default_write_noc() -> u8 {
    1
}
fn default_max_bulk() -> u64 {
    16384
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
struct L1FrameJson {
    fw_end: i64,
    arena_base: i64,
    arena_end: i64,
    trisc_base: i64,
    l1_end: i64,
}

#[derive(Debug, Deserialize)]
struct StageContractJson {
    #[serde(default)]
    stage_idx: i64,
    #[serde(default)]
    slot_id: i64,
    cap: serde_json::Value,
    #[serde(default)]
    slice_offset: serde_json::Value,
    #[serde(default)]
    slice_len: serde_json::Value,
    #[serde(default)]
    slot_capacity: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct StaticLoopJson {
    #[serde(default)]
    loop_id: String,
    trip_count: serde_json::Value,
    #[serde(default)]
    base_offset: serde_json::Value,
    #[serde(default)]
    step_stride: serde_json::Value,
    step_bytes: serde_json::Value,
    slot_capacity: serde_json::Value,
    #[serde(default = "default_one_val")]
    barrier_seq_start: serde_json::Value,
    #[serde(default = "default_one_val")]
    barrier_seq_delta: serde_json::Value,
    #[serde(default)]
    ping_pong: bool,
    #[serde(default)]
    l1_align_bytes: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Clone)]
struct SubgridBarrierJson {
    #[serde(default)]
    barrier_id: String,
    #[serde(default)]
    seq_id: serde_json::Value,
    #[serde(default)]
    tile_mask: Option<Vec<i64>>,
    #[serde(default)]
    mask_lo: Option<serde_json::Value>,
    #[serde(default)]
    mask_hi: Option<serde_json::Value>,
    #[serde(default = "default_true")]
    bounded_wait: bool,
}

#[derive(Debug, Deserialize, Clone)]
struct CollectiveEdgeJson {
    src: i64,
    dst: i64,
    #[serde(default)]
    noc_id: serde_json::Value,
}

#[derive(Debug, Deserialize, Clone)]
struct CollectiveDagJson {
    num_nodes: i64,
    #[serde(default)]
    ranks: Vec<serde_json::Value>,
    #[serde(default)]
    edges: Vec<CollectiveEdgeJson>,
}

#[derive(Debug, Deserialize, Clone)]
struct TriscStepV2Json {
    #[serde(default)]
    step_idx: i64,
    #[serde(default)]
    t0_trips: serde_json::Value,
    #[serde(default)]
    t1_trips: serde_json::Value,
    #[serde(default)]
    t2_trips: serde_json::Value,
    #[serde(default)]
    replay_len: serde_json::Value,
    #[serde(default)]
    substrip_k_tiles: serde_json::Value,
    #[serde(default)]
    nt_rows: serde_json::Value,
    #[serde(default)]
    dual_dst: bool,
    #[serde(default)]
    dst_rows_half0: serde_json::Value,
    #[serde(default)]
    dst_rows_half1: serde_json::Value,
    #[serde(default)]
    out_format: serde_json::Value,
    #[serde(default = "default_true")]
    single_cb_producer: bool,
    #[serde(default = "default_true")]
    bounded_wait: bool,
}

#[derive(Debug, Deserialize, Clone)]
struct Summa2DJson {
    #[serde(default)]
    layer_name: String,
    #[serde(default)]
    p_rows: serde_json::Value,
    #[serde(default)]
    p_cols: serde_json::Value,
    #[serde(default)]
    active_tiles: Option<serde_json::Value>,
    #[serde(default)]
    m_blocks: serde_json::Value,
    #[serde(default)]
    n_blocks: serde_json::Value,
    #[serde(default)]
    k_blocks: serde_json::Value,
    #[serde(default)]
    a_mcast_noc: serde_json::Value,
    #[serde(default = "default_one_val")]
    w_mcast_noc: serde_json::Value,
    #[serde(default)]
    l1_buf_bytes: serde_json::Value,
    #[serde(default)]
    l1_budget: serde_json::Value,
}

#[derive(Debug, Deserialize, Clone)]
struct SpatialHaloJson {
    #[serde(default)]
    layer_name: String,
    #[serde(default)]
    h_in: serde_json::Value,
    #[serde(default)]
    grid_rows: serde_json::Value,
    #[serde(default)]
    halo_top: serde_json::Value,
    #[serde(default)]
    halo_bottom: serde_json::Value,
    #[serde(default)]
    row_bytes: serde_json::Value,
    #[serde(default)]
    l1_budget: serde_json::Value,
}

#[derive(Debug, Deserialize, Clone)]
struct OverlayOpV2Json {
    #[serde(default)]
    step_idx: i64,
    #[serde(default)]
    slot_idx: serde_json::Value,
    #[serde(default = "default_u8_max_val")]
    prev_executing_slot: serde_json::Value,
    #[serde(default)]
    slot0_addr: serde_json::Value,
    #[serde(default)]
    slot1_addr: serde_json::Value,
    #[serde(default)]
    slot_bytes: serde_json::Value,
    #[serde(default)]
    load_bytes: serde_json::Value,
    #[serde(default)]
    emits_icache_invalidate: bool,
    #[serde(default)]
    l1_end: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Clone)]
struct Tier3ActivationJson {
    #[serde(default)]
    tensor_name: String,
    #[serde(default)]
    arena_base: Option<serde_json::Value>,
    #[serde(default)]
    arena_end: Option<serde_json::Value>,
    #[serde(default)]
    z1_base: serde_json::Value,
    #[serde(default)]
    z1_end: serde_json::Value,
    #[serde(default)]
    z2_base: serde_json::Value,
    #[serde(default)]
    z2_end: serde_json::Value,
    #[serde(default)]
    z3_base: serde_json::Value,
    #[serde(default)]
    z3_end: serde_json::Value,
    #[serde(default)]
    z4_base: serde_json::Value,
    #[serde(default)]
    z4_end: serde_json::Value,
    #[serde(default = "default_one_val")]
    spill_noc_id: serde_json::Value,
    #[serde(default)]
    load_noc_id: serde_json::Value,
    #[serde(default)]
    load_guard_kind: serde_json::Value,
    #[serde(default)]
    dram_bytes: serde_json::Value,
    #[serde(default)]
    dram_offset: serde_json::Value,
    #[serde(default)]
    dram_min_req: Option<serde_json::Value>,
    #[serde(default)]
    dram_align: Option<serde_json::Value>,
    #[serde(default)]
    l1_align: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Clone)]
struct Bfp2SparseJson {
    #[serde(default)]
    layer_name: String,
    #[serde(default)]
    weight_fmt: serde_json::Value,
    #[serde(default)]
    total_blocks: serde_json::Value,
    #[serde(default)]
    active_blocks: serde_json::Value,
    #[serde(default)]
    hadamard_block_dim: serde_json::Value,
    #[serde(default)]
    strip_bytes: serde_json::Value,
    #[serde(default)]
    k_tiles: serde_json::Value,
    #[serde(default)]
    block_indices: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Deserialize, Clone)]
struct Tier3RowStripeJson {
    #[serde(default)]
    tensor_name: String,
    #[serde(default)]
    h_rows: serde_json::Value,
    #[serde(default)]
    row_bytes: serde_json::Value,
    #[serde(default)]
    rows_per_stripe: serde_json::Value,
    #[serde(default)]
    row_stride: serde_json::Value,
    #[serde(default)]
    dram_base: serde_json::Value,
    #[serde(default)]
    weight_dram_end: Option<serde_json::Value>,
    #[serde(default)]
    dram_min_req: Option<serde_json::Value>,
    #[serde(default)]
    dram_align: Option<serde_json::Value>,
    #[serde(default)]
    active_tiles: Option<serde_json::Value>,
}

fn default_one_val() -> serde_json::Value {
    serde_json::Value::from(1u64)
}

fn default_u8_max_val() -> serde_json::Value {
    serde_json::Value::from(255u64)
}

/// Parses a JSON integer into `Ok(u64)`, distinguishing null (default 0), negative, or >u64::MAX.
fn parse_json_u64(v: &serde_json::Value, default_if_null: u64) -> Result<u64, String> {
    if v.is_null() {
        return Ok(default_if_null);
    }
    if let Some(u) = v.as_u64() {
        return Ok(u);
    }
    if let Some(i) = v.as_i64() {
        return Err(format!("negative integer {}", i));
    }
    Err(format!("invalid or out-of-u64-range value {}", v))
}

#[derive(Debug, Deserialize, Clone)]
struct Tier3SlotDesc {
    #[serde(default, alias = "tensor_name", alias = "param_name")]
    name: String,
    #[serde(default, alias = "base")]
    dram_base: i64,
    #[serde(default)]
    row_stride: i64,
    #[serde(default = "default_one")]
    rows_per_stripe: i64,
    #[serde(default)]
    num_rows: i64,
    #[serde(default)]
    num_cols: i64,
    #[serde(default)]
    channels: i64,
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
    #[serde(default)]
    l1_frame: Option<L1FrameJson>,
    #[serde(default)]
    stage_contracts: Vec<StageContractJson>,
    #[serde(default)]
    static_loops: Vec<StaticLoopJson>,
    #[serde(default)]
    subgrid_barriers: Vec<SubgridBarrierJson>,
    #[serde(default)]
    collective_dag: Option<CollectiveDagJson>,
    #[serde(default)]
    trisc_steps_v2: Vec<TriscStepV2Json>,
    #[serde(default)]
    summa_2d_plans: Vec<Summa2DJson>,
    #[serde(default)]
    spatial_halos: Vec<SpatialHaloJson>,
    #[serde(default)]
    overlays_v2: Vec<OverlayOpV2Json>,
    #[serde(default)]
    tier3_activations: Vec<Tier3ActivationJson>,
    #[serde(default)]
    tier3_row_stripes: Vec<Tier3RowStripeJson>,
    #[serde(default)]
    weight_dram_end: Option<serde_json::Value>,
    #[serde(default)]
    bfp2_sparse_specs: Vec<Bfp2SparseJson>,
    #[serde(default)]
    const_param_slots: Vec<Tier3SlotDesc>,
    #[serde(default)]
    tier3_inputs: Vec<Tier3SlotDesc>,
    #[serde(default)]
    tier3_outputs: Vec<Tier3SlotDesc>,
    #[serde(default)]
    summary: serde_json::Value,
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
    im2col_h_in: i64,
    #[serde(default)]
    im2col_w_in: i64,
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
    conv_dh: Option<i64>,
    #[serde(default)]
    conv_dw: Option<i64>,
    #[serde(default)]
    im2col_dh: Option<i64>,
    #[serde(default)]
    im2col_dw: Option<i64>,
    #[serde(default)]
    concat_c0: i64,
    #[serde(default)]
    concat_c1: i64,
    #[serde(default)]
    extra_output_l1_addrs: Vec<i64>,
    #[serde(default)]
    placement: String,
    #[serde(default = "default_one")]
    m_groups: i64,
    #[serde(default = "default_one")]
    n_groups: i64,
    #[serde(default)]
    in_in_dram: bool,
    #[serde(default)]
    out_in_dram: bool,
    #[serde(default)]
    src1_in_dram: bool,
    #[serde(default)]
    res_in_dram: bool,
    #[serde(default, alias = "in_dram_addr", alias = "input_dram_base", alias = "input_dram_addr")]
    in_dram_base: Option<i64>,
    #[serde(default, alias = "in_dram_row_stride", alias = "in_dram_stride")]
    in_row_stride: Option<i64>,
    #[serde(default, alias = "in_dram_rows_per_stripe", alias = "in_dram_rps")]
    in_rows_per_stripe: Option<i64>,
    #[serde(default, alias = "out_dram_addr", alias = "output_dram_base", alias = "output_dram_addr")]
    out_dram_base: Option<i64>,
    #[serde(default, alias = "out_dram_row_stride", alias = "out_dram_stride")]
    out_row_stride: Option<i64>,
    #[serde(default, alias = "out_dram_rows_per_stripe", alias = "out_dram_rps")]
    out_rows_per_stripe: Option<i64>,
    #[serde(default, alias = "src1_dram_addr")]
    src1_dram_base: Option<i64>,
    #[serde(default, alias = "src1_dram_row_stride", alias = "src1_dram_stride")]
    src1_row_stride: Option<i64>,
    #[serde(default, alias = "src1_dram_rows_per_stripe", alias = "src1_dram_rps")]
    src1_rows_per_stripe: Option<i64>,
    #[serde(default, alias = "res_dram_addr", alias = "residual_dram_base", alias = "residual_dram_addr")]
    res_dram_base: Option<i64>,
    #[serde(default, alias = "res_dram_row_stride", alias = "res_dram_stride")]
    res_row_stride: Option<i64>,
    #[serde(default, alias = "res_dram_rows_per_stripe", alias = "res_dram_rps")]
    res_rows_per_stripe: Option<i64>,
    #[serde(default)]
    dram_base: Option<i64>,
    #[serde(default)]
    row_stride: Option<i64>,
    #[serde(default)]
    rows_per_stripe: Option<i64>,
    #[serde(default)]
    bias_in_k: bool,
    #[serde(default)]
    post_res_act: bool,
    #[serde(default = "default_none_str")]
    gated_mode: String,
    #[serde(default)]
    src2_in_dram: bool,
    #[serde(default, alias = "src2_dram_addr")]
    src2_dram_base: Option<i64>,
    #[serde(default, alias = "src2_row_stride", alias = "src2_dram_stride")]
    src2_dram_row_stride: Option<i64>,
    #[serde(default, alias = "src2_rows_per_stripe", alias = "src2_dram_rps")]
    src2_dram_rows_per_stripe: Option<i64>,
    #[serde(default)]
    extra_out_dram_bases: Vec<i64>,
    #[serde(default)]
    extra_out_dram_row_strides: Vec<i64>,
    #[serde(default)]
    extra_out_dram_rows_per_stripe: Vec<i64>,
    #[serde(default)]
    aux_in_dram: bool,
    #[serde(default, alias = "aux_dram_addr")]
    aux_dram_base: i64,
    #[serde(default)]
    aux_dram_bytes: i64,
    #[allow(dead_code)]
    #[serde(default)]
    aux_param: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    aux_param2: Option<String>,
    #[serde(default = "default_rope_style")]
    rope_style: String,
    #[serde(default)]
    slice_dim: i64,
    #[serde(default)]
    slice_start: i64,
    #[serde(default)]
    slice_len: i64,
    #[serde(default)]
    slice_src_rows: i64,
    #[serde(default)]
    slice_src_cols: i64,
    #[serde(default)]
    transpose_perm: Vec<i64>,
    #[serde(default)]
    transpose_in_shape: Vec<i64>,
    #[allow(dead_code)]
    #[serde(default)]
    scalar_const: f64,
    #[allow(dead_code)]
    #[serde(default)]
    scalar_const2: f64,
    #[allow(dead_code)]
    #[serde(default)]
    src1_rows: i64,
    #[allow(dead_code)]
    #[serde(default)]
    src1_cols: i64,
    #[serde(default = "default_one")]
    batch_views: i64,
}

fn resolve_port_dram_base(port_opt: Option<i64>, layer_opt: Option<i64>, l1_addr: i64) -> i64 {
    if let Some(v) = port_opt {
        v
    } else if l1_addr != 0 {
        l1_addr
    } else if let Some(v) = layer_opt {
        v
    } else {
        0
    }
}

fn resolve_port_i64_with_default(port_opt: Option<i64>, layer_opt: Option<i64>, default_val: i64) -> i64 {
    port_opt.or(layer_opt).unwrap_or(default_val)
}

fn default_kop() -> String {
    "LINEAR_FUSED".to_string()
}
fn default_none_str() -> String {
    "NONE".to_string()
}
fn default_rope_style() -> String {
    "THETA".to_string()
}
fn default_one() -> i64 {
    1
}

fn is_gated_act_unary_mode(mode: &str) -> bool {
    matches!(
        mode.trim().to_ascii_uppercase().as_str(),
        "RELU"
            | "SILU"
            | "GELU"
            | "SIGMOID"
            | "SOFTMAX"
            | "RSQRT"
            | "RCP"
            | "EXP"
            | "LOG"
            | "TANH"
            | "SQUARE"
            | "SCALE"
            | "ADD_CONST"
            | "CLAMP"
            | "NEG"
    )
}

#[derive(Debug, Deserialize)]
struct NocTransferJson {
    transfer_id: String,
    direction: String,
    #[serde(default)]
    noc_id: i64,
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
    #[serde(default)]
    tile_mask: Option<Vec<i64>>,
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
        "GLOBAL_LANDED_NOC0" => GUARD_GLOBAL_LANDED_NOC0,
        "GLOBAL_LANDED_NOC1" => GUARD_GLOBAL_LANDED_NOC1,
        _ => 255,
    }
}

fn cap_code(v: &serde_json::Value) -> u8 {
    if let Some(n) = v.as_i64() {
        if (0..=4).contains(&n) {
            return n as u8;
        }
        return 255;
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_uppercase().as_str() {
            "NONE" | "CAP_NONE" => CAP_NONE,
            "RO" | "CAP_RO" => CAP_RO,
            "WO" | "CAP_WO" => CAP_WO,
            "APPEND_SLICE" | "CAP_APPEND_SLICE" => CAP_APPEND_SLICE,
            "PING_PONG" | "CAP_PING_PONG" => CAP_PING_PONG,
            _ => 255,
        };
    }
    255
}

fn noc_channel_code(v: &serde_json::Value, default_if_null: u8) -> u8 {
    if v.is_null() {
        return default_if_null;
    }
    if let Some(n) = v.as_i64() {
        if (0..=254).contains(&n) {
            return n as u8;
        }
        return 255;
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_uppercase().as_str() {
            "0" | "NOC0" | "NOC_0" => COLLECTIVE_CH_NOC0,
            "1" | "NOC1" | "NOC_1" => COLLECTIVE_CH_NOC1,
            "2" | "CREDIT" | "SYNC" | "CREDIT_SYNC" => COLLECTIVE_CH_CREDIT,
            _ => 255,
        };
    }
    255
}

fn pack_fmt_code(v: &serde_json::Value) -> u8 {
    if let Some(n) = v.as_i64() {
        if (0..=254).contains(&n) {
            return n as u8;
        }
        return 255;
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_uppercase().as_str() {
            "FP32" | "FLOAT32" => PACK_FMT_FP32,
            "BF16" | "BFLOAT16" => PACK_FMT_BF16,
            "BFP8" | "BFP8_B" => PACK_FMT_BFP8,
            "BFP4" | "BFP4_B" => PACK_FMT_BFP4,
            _ => 255,
        };
    }
    255
}

fn guard_code_val(v: &serde_json::Value) -> u8 {
    if v.is_null() {
        return GUARD_NONE;
    }
    if let Some(n) = v.as_i64() {
        if (0..=254).contains(&n) {
            return n as u8;
        }
        return 255;
    }
    if let Some(s) = v.as_str() {
        return guard_code(&s.trim().to_ascii_uppercase());
    }
    255
}

fn bfp2_weight_fmt_code(v: &serde_json::Value) -> u8 {
    if let Some(n) = v.as_i64() {
        if (0..=254).contains(&n) {
            return n as u8;
        }
        return 255;
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_uppercase().as_str() {
            "BF16" | "BFLOAT16" => PACK_FMT_BF16,
            "BFP8" | "BFP8_B" => PACK_FMT_BFP8,
            "BFP4" | "BFP4_B" => PACK_FMT_BFP4,
            "BFP2" | "BFP2_B" => PACK_FMT_BFP2,
            _ => 255,
        };
    }
    255
}

fn single_producer_ok(p: &str) -> bool {
    if p.is_empty() || p.contains(',') || p.contains('+') {
        return false;
    }
    let up = p.to_ascii_uppercase();
    up != "MULTI" && up != "BOTH" && up != "SHARED"
}

fn default_l1_frame(spec: &SpecJson) -> L1Frame {
    let brisc_end = spec
        .l1_layout_defaults
        .get("brisc_fw_base")
        .copied()
        .unwrap_or(0)
        .saturating_add(spec.l1_layout_defaults.get("brisc_fw_bytes").copied().unwrap_or(0x01_8000));
    let ncrisc_end = spec
        .l1_layout_defaults
        .get("ncrisc_fw_base")
        .copied()
        .unwrap_or(0x01_8000)
        .saturating_add(spec.l1_layout_defaults.get("ncrisc_fw_bytes").copied().unwrap_or(0x00_4000));
    let fw_end = brisc_end.max(ncrisc_end);
    let arena_base = spec
        .l1_layout_defaults
        .get("scratch_base")
        .copied()
        .unwrap_or(0x03_0000);
    let trisc_base = spec
        .l1_layout_defaults
        .get("trisc0_base")
        .copied()
        .unwrap_or(0x16_E000);
    L1Frame {
        fw_end,
        arena_base,
        arena_end: trisc_base,
        trisc_base,
        l1_end: spec.memory.l1_end_addr,
    }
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

    let read_noc = spec.noc.as_ref().map(|n| n.read_noc).unwrap_or(0);
    let write_noc = spec.noc.as_ref().map(|n| n.write_noc).unwrap_or(1);
    let dram_max_bulk = spec.noc.as_ref().map(|n| n.max_bulk_bytes).unwrap_or(16384);
    let enforce_dual_noc_dram = read_noc == 0 && write_noc == 1;

    let core_spec = TargetSpecCore {
        usable_tiles: spec.grid.usable_tiles,
        l1_bytes: spec.memory.l1_end_addr,
        l1_align: spec.memory.l1_align_bytes,
        arc_lo: spec.memory.arc_scratch_addr,
        arc_hi: spec.memory.arc_scratch_addr.saturating_add(spec.memory.arc_scratch_bytes),
        dram_min_req: spec.memory.dram_min_req_bytes,
        dram_max_bulk,
        dram_align: spec.memory.dram_align_bytes,
        require_global_landed: spec.hazards.noc_read_landing_race && spec.hazards.require_global_landed_barrier,
        enforce_dual_noc_dram,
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
    // LEVEL 1: Static L1 & DRAM Memory Safety (5-Band L1Frame + O(R log R) Sweep-Line
    //          + StageContract Framing + O(1) StaticLoop Bounds)
    // =========================================================================
    let l1_v_before = violations.len();

    // 5-band L1Frame validation (explicit top-level, summary.l1_frame, or target default).
    let mut core_frame = default_l1_frame(spec);
    let explicit_frame: Option<L1FrameJson> = if let Some(ref f) = sched.l1_frame {
        Some(L1FrameJson {
            fw_end: f.fw_end,
            arena_base: f.arena_base,
            arena_end: f.arena_end,
            trisc_base: f.trisc_base,
            l1_end: f.l1_end,
        })
    } else if let Some(fv) = sched.summary.get("l1_frame") {
        if fv.is_null() {
            None
        } else {
            match serde_json::from_value::<L1FrameJson>(fv.clone()) {
                Ok(parsed) => Some(parsed),
                Err(e) => {
                    fail!(1, "L1_FRAME_INVALID", format!("Malformed summary.l1_frame: {}", e));
                    core_frame = L1Frame { fw_end: 0, arena_base: 0, arena_end: 0, trisc_base: 0, l1_end: 0 };
                    None
                }
            }
        }
    } else {
        None
    };

    if let Some(f) = explicit_frame {
        if f.fw_end < 0 || f.arena_base < 0 || f.arena_end < 0 || f.trisc_base < 0 || f.l1_end < 0 {
            fail!(
                1,
                "L1_FRAME_INVALID",
                format!(
                    "Negative L1Frame boundary: fw_end={}, arena=[{}, {}), trisc_base={}, l1_end={}",
                    f.fw_end, f.arena_base, f.arena_end, f.trisc_base, f.l1_end
                ),
            );
            core_frame = L1Frame { fw_end: 0, arena_base: 0, arena_end: 0, trisc_base: 0, l1_end: 0 };
        } else {
            core_frame = L1Frame {
                fw_end: f.fw_end as u64,
                arena_base: f.arena_base as u64,
                arena_end: f.arena_end as u64,
                trisc_base: f.trisc_base as u64,
                l1_end: f.l1_end as u64,
            };
        }
    }
    if !kernel::check_l1_frame_valid(&core_frame, &core_spec) {
        fail!(
            1,
            "L1_FRAME_INVALID",
            format!(
                "L1Frame violates monotonic aligned 5-band invariant: fw_end=0x{:x} arena=[0x{:x}, 0x{:x}) trisc=0x{:x} l1_end=0x{:x}",
                core_frame.fw_end, core_frame.arena_base, core_frame.arena_end, core_frame.trisc_base, core_frame.l1_end
            ),
        );
    }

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

    // O(R log R) sweep-line active-interval overlap check (equivalent to O(R^2) pairwise).
    let mut reg_order: Vec<usize> = (0..core_regions.len())
        .filter(|&idx| core_regions[idx].size > 0)
        .collect();
    reg_order.sort_by_key(|&idx| core_regions[idx].addr);
    for oi in 0..reg_order.len() {
        let i = reg_order[oi];
        let a = &core_regions[i];
        let a_end = a.addr.saturating_add(a.size);
        for &j in &reg_order[(oi + 1)..] {
            let b = &core_regions[j];
            if b.addr >= a_end {
                break;
            }
            if kernel::lifetimes_overlap(a, b) {
                fail!(
                    1,
                    "L1_REGION_OVERLAP",
                    format!(
                        "Regions {:?} [0x{:x}, 0x{:x}) and {:?} [0x{:x}, 0x{:x}) overlap in address and lifetime",
                        sched.l1_regions[i].name, a.addr, a_end,
                        sched.l1_regions[j].name, b.addr, b.addr.saturating_add(b.size)
                    ),
                );
            }
        }
    }

    // Optional StageContract capability framing (top-level or summary.stage_contracts).
    let mut raw_stage_contracts: Vec<StageContractJson> = Vec::new();
    for sc in &sched.stage_contracts {
        raw_stage_contracts.push(StageContractJson {
            stage_idx: sc.stage_idx,
            slot_id: sc.slot_id,
            cap: sc.cap.clone(),
            slice_offset: sc.slice_offset.clone(),
            slice_len: sc.slice_len.clone(),
            slot_capacity: sc.slot_capacity.clone(),
        });
    }
    if let Some(arr) = sched.summary.get("stage_contracts").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<StageContractJson>(item.clone()) {
                Ok(parsed) => raw_stage_contracts.push(parsed),
                Err(e) => {
                    fail!(1, "STAGE_CONTRACT_MALFORMED", format!("Malformed summary.stage_contracts entry: {}", e));
                }
            }
        }
    }

    let mut core_stage_caps: Vec<StageCap> = Vec::with_capacity(raw_stage_contracts.len());
    for sc in &raw_stage_contracts {
        let cap = cap_code(&sc.cap);
        let off_res = parse_json_u64(&sc.slice_offset, 0);
        let len_res = parse_json_u64(&sc.slice_len, 0);
        let cap_res = parse_json_u64(&sc.slot_capacity, 0);
        let range_bad = sc.stage_idx < 0
            || sc.slot_id < 0
            || sc.stage_idx > u32::MAX as i64
            || sc.slot_id > u32::MAX as i64
            || off_res.is_err()
            || len_res.is_err()
            || cap_res.is_err();
        if range_bad {
            fail!(
                1,
                "STAGE_CONTRACT_INVALID_RANGE",
                format!(
                    "StageContract (stage={}, slot={}) has negative or out-of-range fields",
                    sc.stage_idx, sc.slot_id
                ),
            );
        }
        if cap > CAP_PING_PONG {
            fail!(
                1,
                "STAGE_CONTRACT_INVALID_CAP",
                format!("StageContract (stage={}, slot={}) has invalid capability {:?}", sc.stage_idx, sc.slot_id, sc.cap),
            );
        }
        let off = off_res.unwrap_or(0);
        let len = len_res.unwrap_or(0);
        let cap_bytes = cap_res.unwrap_or(0);
        let end_opt = off.checked_add(len);
        if end_opt.map_or(true, |e| e > cap_bytes) {
            fail!(
                1,
                "STAGE_CONTRACT_OOB",
                format!(
                    "StageContract (stage={}, slot={}) slice [{}, +{}) exceeds slot_capacity {}",
                    sc.stage_idx, sc.slot_id, off, len, cap_bytes
                ),
            );
        }
        if cap == CAP_NONE && len != 0 {
            fail!(
                1,
                "STAGE_CONTRACT_NONE_NONZERO",
                format!("StageContract (stage={}, slot={}) CAP_NONE has nonzero slice_len={}", sc.stage_idx, sc.slot_id, len),
            );
        }
        if cap == CAP_PING_PONG && (len == 0 || len.checked_mul(2).map_or(true, |two| cap_bytes < two)) {
            fail!(
                1,
                "STAGE_CONTRACT_PING_PONG_CAPACITY",
                format!(
                    "StageContract (stage={}, slot={}) CAP_PING_PONG requires slice_len>0 and slot_capacity ({}) >= 2*slice_len ({})",
                    sc.stage_idx, sc.slot_id, cap_bytes, len.saturating_mul(2)
                ),
            );
        }
        core_stage_caps.push(StageCap {
            stage_idx: sc.stage_idx.clamp(0, u32::MAX as i64) as u32,
            slot_id: sc.slot_id.clamp(0, u32::MAX as i64) as u32,
            cap: if range_bad { 255 } else { cap },
            slice_offset: off,
            slice_len: len,
            slot_capacity: cap_bytes,
        });
    }
    for i in 0..core_stage_caps.len() {
        let a = &core_stage_caps[i];
        let a_end = a.slice_offset.saturating_add(a.slice_len);
        for j in (i + 1)..core_stage_caps.len() {
            let b = &core_stage_caps[j];
            if a.slot_id == b.slot_id {
                let b_end = b.slice_offset.saturating_add(b.slice_len);
                let alias = if kernel::stage_cap_is_direct_write(a.cap) && kernel::stage_cap_is_direct_write(b.cap) {
                    kernel::ranges_overlap(a.slice_offset, a_end, b.slice_offset, b_end)
                } else if a.cap == CAP_PING_PONG && kernel::stage_cap_is_direct_write(b.cap) {
                    kernel::ranges_overlap(0, a.slice_len.saturating_mul(2), b.slice_offset, b_end)
                } else if kernel::stage_cap_is_direct_write(a.cap) && b.cap == CAP_PING_PONG {
                    kernel::ranges_overlap(a.slice_offset, a_end, 0, b.slice_len.saturating_mul(2))
                } else {
                    false
                };
                if alias {
                    fail!(
                        1,
                        "STAGE_CONTRACT_WRITE_ALIAS",
                        format!(
                            "StageContract write alias on slot {}: stage {} [{}, +{}) overlaps stage {} [{}, +{})",
                            a.slot_id, a.stage_idx, a.slice_offset, a.slice_len, b.stage_idx, b.slice_offset, b.slice_len
                        ),
                    );
                }
            }
        }
    }

    // Optional StaticLoop O(1) inductive checks (top-level or summary.static_loops).
    let mut raw_static_loops: Vec<StaticLoopJson> = Vec::new();
    for lp in &sched.static_loops {
        raw_static_loops.push(StaticLoopJson {
            loop_id: lp.loop_id.clone(),
            trip_count: lp.trip_count.clone(),
            base_offset: lp.base_offset.clone(),
            step_stride: lp.step_stride.clone(),
            step_bytes: lp.step_bytes.clone(),
            slot_capacity: lp.slot_capacity.clone(),
            barrier_seq_start: lp.barrier_seq_start.clone(),
            barrier_seq_delta: lp.barrier_seq_delta.clone(),
            ping_pong: lp.ping_pong,
            l1_align_bytes: lp.l1_align_bytes.clone(),
        });
    }
    if let Some(arr) = sched.summary.get("static_loops").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<StaticLoopJson>(item.clone()) {
                Ok(parsed) => raw_static_loops.push(parsed),
                Err(e) => {
                    fail!(1, "STATIC_LOOP_MALFORMED", format!("Malformed summary.static_loops entry: {}", e));
                }
            }
        }
    }

    let mut core_static_loops: Vec<StaticLoopSpec> = Vec::with_capacity(raw_static_loops.len());
    for (idx, lp) in raw_static_loops.iter().enumerate() {
        let label = if lp.loop_id.is_empty() {
            format!("loop_{}", idx)
        } else {
            lp.loop_id.clone()
        };
        let trip_res = parse_json_u64(&lp.trip_count, 0);
        let base_res = parse_json_u64(&lp.base_offset, 0);
        let stride_res = parse_json_u64(&lp.step_stride, 0);
        let step_res = parse_json_u64(&lp.step_bytes, 0);
        let cap_res = parse_json_u64(&lp.slot_capacity, 0);
        let bstart_res = parse_json_u64(&lp.barrier_seq_start, 1);
        let bdelta_res = parse_json_u64(&lp.barrier_seq_delta, 1);
        let align_res = match &lp.l1_align_bytes {
            Some(v) => parse_json_u64(v, spec.memory.l1_align_bytes),
            None => Ok(spec.memory.l1_align_bytes),
        };

        let mut loop_bad = false;
        let trip = match trip_res {
            Ok(v) if v >= 1 => v,
            _ => {
                loop_bad = true;
                fail!(1, "STATIC_LOOP_INVALID_TRIP", format!("StaticLoop {} has invalid trip_count={}", label, lp.trip_count));
                0
            }
        };
        let step_b = match step_res {
            Ok(v) if v >= 1 => v,
            _ => {
                loop_bad = true;
                fail!(1, "STATIC_LOOP_NONPOSITIVE_STEP", format!("StaticLoop {} has invalid step_bytes={}", label, lp.step_bytes));
                0
            }
        };
        if base_res.is_err() || stride_res.is_err() || cap_res.is_err() {
            loop_bad = true;
            fail!(1, "STATIC_LOOP_NEGATIVE_PARAM", format!("StaticLoop {} has negative or out-of-range offset/stride/capacity", label));
        }
        let base_off = base_res.unwrap_or(0);
        let stride = stride_res.unwrap_or(0);
        let slot_cap = cap_res.unwrap_or(0);
        let align = align_res.unwrap_or(0);
        if align == 0
            || (base_off % align) != 0
            || (step_b % align) != 0
            || (!lp.ping_pong && (stride % align) != 0)
        {
            loop_bad = true;
            fail!(1, "STATIC_LOOP_UNALIGNED", format!("StaticLoop {} violates {}-byte alignment", label, align));
        }
        if lp.ping_pong {
            let pp_oob = step_b
                .checked_mul(2)
                .and_then(|two| base_off.checked_add(two))
                .map_or(true, |end| end > slot_cap);
            if pp_oob {
                loop_bad = true;
                fail!(
                    1,
                    "STATIC_LOOP_PING_PONG_OOB",
                    format!("StaticLoop {} ping-pong requires base+2*step <= slot_capacity ({})", label, slot_cap),
                );
            }
        } else {
            if stride > 0 && step_b > stride {
                loop_bad = true;
                fail!(
                    1,
                    "STATIC_LOOP_STRIDE_ALIAS",
                    format!("StaticLoop {} step_bytes ({}) > step_stride ({}) causes iteration aliasing", label, step_b, stride),
                );
            }
            if trip >= 1 {
                let last_oob = (trip - 1)
                    .checked_mul(stride)
                    .and_then(|span| base_off.checked_add(span))
                    .and_then(|off| off.checked_add(step_b))
                    .map_or(true, |end| end > slot_cap);
                if last_oob {
                    loop_bad = true;
                    fail!(
                        1,
                        "STATIC_LOOP_OOB",
                        format!("StaticLoop {} exceeds slot_capacity={} across {} iterations", label, slot_cap, trip),
                    );
                }
            }
        }
        let (b_start, b_delta) = match (bstart_res, bdelta_res) {
            (Ok(s), Ok(d)) if s >= 1 && d >= 1 => (s, d),
            _ => {
                loop_bad = true;
                fail!(
                    3,
                    "STATIC_LOOP_BARRIER_INVALID",
                    format!("StaticLoop {} barrier start={} delta={} must be >= 1", label, lp.barrier_seq_start, lp.barrier_seq_delta),
                );
                (0, 0)
            }
        };
        if b_start >= 1 && b_delta >= 1 && trip >= 1 {
            if trip
                .checked_mul(b_delta)
                .and_then(|tot| b_start.checked_add(tot))
                .is_none()
            {
                loop_bad = true;
                fail!(
                    3,
                    "STATIC_LOOP_BARRIER_OVERFLOW",
                    format!("StaticLoop {} barrier sequence overflows u64", label),
                );
            }
        }
        core_static_loops.push(StaticLoopSpec {
            trip_count: if loop_bad { 0 } else { trip },
            base_offset: base_off,
            step_stride: stride,
            step_bytes: step_b,
            slot_capacity: slot_cap,
            barrier_seq_start: b_start,
            barrier_seq_delta: b_delta,
            ping_pong: lp.ping_pong,
            l1_align_bytes: align,
        });
    }

    // Optional M3 Tier-3 4-Zone L1 + GDDR6 activation streaming specs (top-level or summary.tier3_activations).
    let mut raw_tier3: Vec<Tier3ActivationJson> = sched.tier3_activations.clone();
    if let Some(arr) = sched.summary.get("tier3_activations").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<Tier3ActivationJson>(item.clone()) {
                Ok(parsed) => raw_tier3.push(parsed),
                Err(e) => {
                    fail!(1, "TIER3_MALFORMED", format!("Malformed summary.tier3_activations entry: {}", e));
                }
            }
        }
    }
    let default_arena_base = *spec.l1_layout_defaults.get("scratch_base").unwrap_or(&0x03_0000);
    let default_arena_end = *spec.l1_layout_defaults.get("trisc0_base").unwrap_or(&0x16_E000);
    let mut core_tier3_activations: Vec<Tier3ActivationSpec> = Vec::with_capacity(raw_tier3.len());
    for (idx, t) in raw_tier3.iter().enumerate() {
        let label = if t.tensor_name.is_empty() {
            format!("tier3_{}", idx)
        } else {
            t.tensor_name.clone()
        };
        let ab_res = match &t.arena_base {
            Some(v) => parse_json_u64(v, default_arena_base),
            None => Ok(default_arena_base),
        };
        let ae_res = match &t.arena_end {
            Some(v) => parse_json_u64(v, default_arena_end),
            None => Ok(default_arena_end),
        };
        let z1b_res = parse_json_u64(&t.z1_base, 0);
        let z1e_res = parse_json_u64(&t.z1_end, 0);
        let z2b_res = parse_json_u64(&t.z2_base, 0);
        let z2e_res = parse_json_u64(&t.z2_end, 0);
        let z3b_res = parse_json_u64(&t.z3_base, 0);
        let z3e_res = parse_json_u64(&t.z3_end, 0);
        let z4b_res = parse_json_u64(&t.z4_base, 0);
        let z4e_res = parse_json_u64(&t.z4_end, 0);
        let db_res = parse_json_u64(&t.dram_bytes, 0);
        let do_res = parse_json_u64(&t.dram_offset, 0);
        let dmin_res = match &t.dram_min_req {
            Some(v) => parse_json_u64(v, spec.memory.dram_min_req_bytes),
            None => Ok(spec.memory.dram_min_req_bytes),
        };
        let dalign_res = match &t.dram_align {
            Some(v) => parse_json_u64(v, spec.memory.dram_align_bytes),
            None => Ok(spec.memory.dram_align_bytes),
        };
        let l1align_res = match &t.l1_align {
            Some(v) => parse_json_u64(v, spec.memory.l1_align_bytes),
            None => Ok(spec.memory.l1_align_bytes),
        };
        let spill_noc = noc_channel_code(&t.spill_noc_id, COLLECTIVE_CH_NOC1);
        let load_noc = noc_channel_code(&t.load_noc_id, COLLECTIVE_CH_NOC0);
        let load_guard = guard_code_val(&t.load_guard_kind);

        let mut t_bad = false;
        if ab_res.is_err()
            || ae_res.is_err()
            || z1b_res.is_err()
            || z1e_res.is_err()
            || z2b_res.is_err()
            || z2e_res.is_err()
            || z3b_res.is_err()
            || z3e_res.is_err()
            || z4b_res.is_err()
            || z4e_res.is_err()
            || db_res.is_err()
            || do_res.is_err()
            || dmin_res.is_err()
            || dalign_res.is_err()
            || l1align_res.is_err()
        {
            t_bad = true;
            fail!(1, "TIER3_MALFORMED", format!("Tier3ActivationSpec {} has negative or out-of-range fields", label));
        }

        let ts = Tier3ActivationSpec {
            arena_base: ab_res.unwrap_or(0),
            arena_end: ae_res.unwrap_or(0),
            z1_base: z1b_res.unwrap_or(0),
            z1_end: z1e_res.unwrap_or(0),
            z2_base: z2b_res.unwrap_or(0),
            z2_end: z2e_res.unwrap_or(0),
            z3_base: z3b_res.unwrap_or(0),
            z3_end: z3e_res.unwrap_or(0),
            z4_base: z4b_res.unwrap_or(0),
            z4_end: z4e_res.unwrap_or(0),
            spill_noc_id: spill_noc,
            load_noc_id: load_noc,
            load_guard_kind: load_guard,
            dram_bytes: db_res.unwrap_or(0),
            dram_offset: do_res.unwrap_or(0),
            dram_min_req: dmin_res.unwrap_or(0),
            dram_align: dalign_res.unwrap_or(0),
            l1_align: l1align_res.unwrap_or(0),
        };
        if !kernel::check_tier3_4zone_valid(&core_spec, &ts) {
            fail!(
                1,
                "TIER3_4ZONE_OVERLAP_OR_UNALIGNED",
                format!("Tier3ActivationSpec {} violates 4-Zone L1 monotonic disjointness or {}-byte alignment", label, ts.l1_align),
            );
        }
        if ts.spill_noc_id != COLLECTIVE_CH_NOC1 {
            fail!(
                2,
                "TIER3_SPILL_WRONG_NOC",
                format!("Tier3ActivationSpec {} spill DRAM WRITE must use NoC 1 (got {})", label, ts.spill_noc_id),
            );
        }
        if ts.load_noc_id != COLLECTIVE_CH_NOC0 {
            fail!(
                2,
                "TIER3_LOAD_WRONG_NOC",
                format!("Tier3ActivationSpec {} load DRAM READ must use NoC 0 (got {})", label, ts.load_noc_id),
            );
        }
        if core_spec.require_global_landed
            && !(ts.load_guard_kind == GUARD_GLOBAL_LANDED || ts.load_guard_kind == GUARD_GLOBAL_LANDED_NOC0)
        {
            fail!(
                2,
                "TIER3_LOAD_MISSING_GUARD",
                format!("Tier3ActivationSpec {} DRAM READ load requires GLOBAL_LANDED or GLOBAL_LANDED_NOC0 (got {:?})", label, t.load_guard_kind),
            );
        }
        let dram_bad = ts.dram_min_req == 0
            || ts.dram_min_req < core_spec.dram_min_req
            || ts.dram_align == 0
            || core_spec.dram_align == 0
            || (ts.dram_align % core_spec.dram_align) != 0
            || ts.dram_bytes < ts.dram_min_req
            || (ts.dram_bytes % ts.dram_align) != 0
            || (ts.dram_offset % ts.dram_align) != 0
            || ts.dram_offset.checked_add(ts.dram_bytes).is_none();
        if dram_bad {
            fail!(
                1,
                "TIER3_DRAM_SYS1419_OR_ALIGN",
                format!(
                    "Tier3ActivationSpec {} violates SYS-1419 >= {} B or {}-byte alignment (dram_bytes={}, dram_offset={})",
                    label, ts.dram_min_req, ts.dram_align, ts.dram_bytes, ts.dram_offset
                ),
            );
        }
        core_tier3_activations.push(Tier3ActivationSpec {
            spill_noc_id: if t_bad { 255 } else { ts.spill_noc_id },
            ..ts
        });
    }

    // Derive effective weight_dram_end across all non-pinned weight shards + optional explicit summary/top-level field.
    let mut effective_weight_dram_end: u64 = 0;
    for lyr in &sched.layers {
        if !lyr.l1_pinned {
            for sh in &lyr.shards {
                if sh.strip_count > 0 && sh.dram_bytes > 0 && sh.dram_offset >= 0 {
                    let end = (sh.dram_offset as u64).saturating_add(sh.dram_bytes as u64);
                    if end > effective_weight_dram_end {
                        effective_weight_dram_end = end;
                    }
                }
            }
        }
    }
    if let Some(ref wv) = sched.weight_dram_end {
        if let Ok(w) = parse_json_u64(wv, 0) {
            if w > effective_weight_dram_end {
                effective_weight_dram_end = w;
            }
        }
    }
    if let Some(wv) = sched.summary.get("weight_dram_end") {
        if let Ok(w) = parse_json_u64(wv, 0) {
            if w > effective_weight_dram_end {
                effective_weight_dram_end = w;
            }
        }
    }

    // Optional M5 (v0.5) Tier-3 GDDR6 8-channel row-striped activation layouts
    // (top-level or summary.tier3_row_stripes).
    let mut raw_row_stripes: Vec<Tier3RowStripeJson> = sched.tier3_row_stripes.clone();
    if let Some(arr) = sched.summary.get("tier3_row_stripes").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<Tier3RowStripeJson>(item.clone()) {
                Ok(parsed) => raw_row_stripes.push(parsed),
                Err(e) => {
                    fail!(1, "TIER3_ROW_STRIPE_MALFORMED", format!("Malformed summary.tier3_row_stripes entry: {}", e));
                }
            }
        }
    }
    let mut core_tier3_row_stripes: Vec<Tier3RowStripeSpec> = Vec::with_capacity(raw_row_stripes.len());
    let sched_active_l1: u64 = sched.active_tiles.max(0) as u64;
    for (idx, rs) in raw_row_stripes.iter().enumerate() {
        let label = if rs.tensor_name.is_empty() {
            format!("row_stripe_{}", idx)
        } else {
            rs.tensor_name.clone()
        };
        let hr_res = parse_json_u64(&rs.h_rows, 0);
        let rb_res = parse_json_u64(&rs.row_bytes, 0);
        let rps_res = parse_json_u64(&rs.rows_per_stripe, 0);
        let str_res = parse_json_u64(&rs.row_stride, 0);
        let base_res = parse_json_u64(&rs.dram_base, 0);
        let wend_res = match &rs.weight_dram_end {
            Some(v) => parse_json_u64(v, effective_weight_dram_end),
            None => Ok(effective_weight_dram_end),
        };
        let dmin_res = match &rs.dram_min_req {
            Some(v) => parse_json_u64(v, spec.memory.dram_min_req_bytes),
            None => Ok(spec.memory.dram_min_req_bytes),
        };
        let dalign_res = match &rs.dram_align {
            Some(v) => parse_json_u64(v, spec.memory.dram_align_bytes),
            None => Ok(spec.memory.dram_align_bytes),
        };
        let act_res = match &rs.active_tiles {
            Some(v) => parse_json_u64(v, sched_active_l1),
            None => Ok(sched_active_l1),
        };

        let mut rs_bad = false;
        if hr_res.is_err()
            || rb_res.is_err()
            || rps_res.is_err()
            || str_res.is_err()
            || base_res.is_err()
            || wend_res.is_err()
            || dmin_res.is_err()
            || dalign_res.is_err()
            || act_res.is_err()
        {
            rs_bad = true;
            fail!(1, "TIER3_ROW_STRIPE_MALFORMED", format!("Tier3RowStripeSpec {} has negative or out-of-range fields", label));
        }

        let sp = Tier3RowStripeSpec {
            h_rows: hr_res.unwrap_or(0),
            row_bytes: rb_res.unwrap_or(0),
            rows_per_stripe: rps_res.unwrap_or(0),
            row_stride: str_res.unwrap_or(0),
            dram_base: base_res.unwrap_or(0),
            weight_dram_end: wend_res.unwrap_or(0),
            dram_min_req: dmin_res.unwrap_or(0),
            dram_align: dalign_res.unwrap_or(0),
            active_tiles: act_res.unwrap_or(0),
        };

        if sp.h_rows == 0
            || sp.row_bytes < 2
            || sp.rows_per_stripe == 0
            || sp.active_tiles == 0
            || sp.active_tiles > sched_active_l1
            || sp.active_tiles > core_spec.usable_tiles
        {
            rs_bad = true;
            fail!(
                1,
                "TIER3_ROW_STRIPE_INVALID_DIMS",
                format!(
                    "Tier3RowStripeSpec {} invalid dims (h_rows={}, row_bytes={}, rows_per_stripe={}, active_tiles={})",
                    label, sp.h_rows, sp.row_bytes, sp.rows_per_stripe, sp.active_tiles
                ),
            );
        }
        let align_bad = sp.dram_min_req == 0
            || sp.dram_min_req < core_spec.dram_min_req
            || sp.dram_align == 0
            || core_spec.dram_align == 0
            || (sp.dram_align % core_spec.dram_align) != 0
            || sp.row_stride < sp.dram_min_req
            || (sp.row_stride % sp.dram_align) != 0
            || (sp.dram_base % sp.dram_align) != 0;
        if align_bad {
            fail!(
                1,
                "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN",
                format!(
                    "Tier3RowStripeSpec {} violates SYS-1419 >= {} B or {}-byte alignment (row_stride={}, dram_base=0x{:x})",
                    label, sp.dram_min_req, sp.dram_align, sp.row_stride, sp.dram_base
                ),
            );
        }
        if sp.rows_per_stripe.checked_mul(sp.row_bytes).map_or(true, |p| p > sp.row_stride) {
            fail!(
                1,
                "TIER3_ROW_STRIPE_ROW_OVERFLOW",
                format!(
                    "Tier3RowStripeSpec {} rows_per_stripe ({}) * row_bytes ({}) exceeds row_stride ({})",
                    label, sp.rows_per_stripe, sp.row_bytes, sp.row_stride
                ),
            );
        }
        if sp.dram_base < sp.weight_dram_end {
            fail!(
                1,
                "TIER3_ROW_STRIPE_WEIGHT_OVERLAP",
                format!(
                    "Tier3RowStripeSpec {} dram_base 0x{:x} overlaps weight DRAM [0, 0x{:x})",
                    label, sp.dram_base, sp.weight_dram_end
                ),
            );
        }
        if sp.h_rows >= 1 && sp.rows_per_stripe >= 1 {
            let num_stripes = kernel::ceil_div_pos(sp.h_rows, sp.rows_per_stripe);
            let per_ch = kernel::ceil_div_pos(num_stripes, BH_DRAM_CHANNELS);
            let span_ovf = per_ch
                .checked_mul(sp.row_stride)
                .and_then(|c| sp.dram_base.checked_add(c))
                .is_none()
                || sp.active_tiles.checked_mul(num_stripes).is_none();
            if span_ovf {
                fail!(
                    1,
                    "TIER3_ROW_STRIPE_ADDR_OVERFLOW",
                    format!("Tier3RowStripeSpec {} DRAM address span or tile stripe product overflows u64", label),
                );
            }
        }
        core_tier3_row_stripes.push(Tier3RowStripeSpec {
            h_rows: if rs_bad { 0 } else { sp.h_rows },
            ..sp
        });
    }

    // Wave-2 Tier-3 GDDR6 slot lists: const_param_slots, tier3_inputs, tier3_outputs.
    let slot_groups: [(&str, &[Tier3SlotDesc]); 3] = [
        ("const_param", &sched.const_param_slots),
        ("tier3_input", &sched.tier3_inputs),
        ("tier3_output", &sched.tier3_outputs),
    ];
    for (slot_kind, slot_list) in slot_groups {
        for (idx, sl) in slot_list.iter().enumerate() {
            let label = if sl.name.is_empty() {
                format!("{}_{}", slot_kind, idx)
            } else {
                sl.name.clone()
            };
            let d_base = sl.dram_base;
            let d_stride = sl.row_stride;
            let d_rps = sl.rows_per_stripe;
            let n_rows = sl.num_rows;
            let n_cols = sl.num_cols;
            let n_ch = sl.channels;
            let hw_dmin_s = spec.memory.dram_min_req_bytes as i64;
            let hw_dalign_s = spec.memory.dram_align_bytes as i64;

            let mut slot_bad = false;
            let dims_bad = d_rps < 1
                || n_rows < 0
                || n_cols < 0
                || n_ch < 0
                || (n_rows == 0 && (n_cols > 0 || n_ch > 0))
                || sched_active_l1 == 0
                || sched_active_l1 > core_spec.usable_tiles;
            if dims_bad {
                slot_bad = true;
                fail!(
                    1,
                    "TIER3_ROW_STRIPE_INVALID_DIMS",
                    format!(
                        "Tier3SlotDesc {} ({}) invalid dims (num_rows={}, num_cols={}, channels={}, rows_per_stripe={}, active_tiles={})",
                        label, slot_kind, n_rows, n_cols, n_ch, d_rps, sched_active_l1
                    ),
                );
            }
            let align_bad = d_base < 0
                || hw_dmin_s <= 0
                || hw_dalign_s <= 0
                || d_stride < hw_dmin_s
                || (d_stride % hw_dalign_s) != 0
                || (d_base % hw_dalign_s) != 0;
            if align_bad {
                slot_bad = true;
                fail!(
                    1,
                    "TIER3_ROW_STRIPE_SYS1419_OR_ALIGN",
                    format!(
                        "Tier3SlotDesc {} ({}) violates SYS-1419 >= {} B or {}-byte alignment (row_stride={}, dram_base=0x{:x})",
                        label, slot_kind, hw_dmin_s, hw_dalign_s, d_stride, d_base
                    ),
                );
            }
            let (h_rows, row_bytes_opt) = if n_rows > 0 {
                let w_eff = if n_cols > 0 { n_cols as u64 } else { 1u64 };
                let c_eff = if n_ch > 0 { n_ch as u64 } else { 1u64 };
                (n_rows as u64, w_eff.checked_mul(c_eff).and_then(|v| v.checked_mul(2)))
            } else {
                (d_rps.max(1) as u64, Some(2u64))
            };
            if d_rps >= 1 && d_stride >= 0 {
                let ovf = match row_bytes_opt {
                    Some(rb) => (d_rps as u64).checked_mul(rb).map_or(true, |p| p > (d_stride as u64)),
                    None => true,
                };
                if ovf {
                    slot_bad = true;
                    fail!(
                        1,
                        "TIER3_ROW_STRIPE_ROW_OVERFLOW",
                        format!(
                            "Tier3SlotDesc {} ({}) rows_per_stripe ({}) * row_bytes ({:?}) exceeds row_stride ({})",
                            label, slot_kind, d_rps, row_bytes_opt, d_stride
                        ),
                    );
                }
            }
            if d_base >= 0 && effective_weight_dram_end > 0 && (d_base as u64) < effective_weight_dram_end {
                slot_bad = true;
                fail!(
                    1,
                    "TIER3_ROW_STRIPE_WEIGHT_OVERLAP",
                    format!(
                        "Tier3SlotDesc {} ({}) dram_base 0x{:x} overlaps weight DRAM [0, 0x{:x})",
                        label, slot_kind, d_base, effective_weight_dram_end
                    ),
                );
            }
            if h_rows >= 1 && d_rps >= 1 && d_base >= 0 && d_stride >= 0 {
                let num_stripes = kernel::ceil_div_pos(h_rows, d_rps as u64);
                let per_ch = kernel::ceil_div_pos(num_stripes, BH_DRAM_CHANNELS);
                let span_ovf = per_ch
                    .checked_mul(d_stride as u64)
                    .and_then(|c| (d_base as u64).checked_add(c))
                    .is_none()
                    || sched_active_l1.checked_mul(num_stripes).is_none();
                if span_ovf {
                    slot_bad = true;
                    fail!(
                        1,
                        "TIER3_ROW_STRIPE_ADDR_OVERFLOW",
                        format!(
                            "Tier3SlotDesc {} ({}) DRAM address span or tile stripe product overflows u64",
                            label, slot_kind
                        ),
                    );
                }
            }
            core_tier3_row_stripes.push(Tier3RowStripeSpec {
                h_rows: if slot_bad { 0 } else { h_rows },
                row_bytes: row_bytes_opt.unwrap_or(0),
                rows_per_stripe: d_rps.max(0) as u64,
                row_stride: d_stride.max(0) as u64,
                dram_base: d_base.max(0) as u64,
                weight_dram_end: effective_weight_dram_end,
                dram_min_req: core_spec.dram_min_req,
                dram_align: core_spec.dram_align,
                active_tiles: sched_active_l1,
            });
        }
    }

    let arena_lo = *spec.l1_layout_defaults.get("scratch_base").unwrap_or(&0x03_0000) as i64;
    let arena_hi = *spec.l1_layout_defaults.get("trisc0_base").unwrap_or(&0x16_E000) as i64;
    for lyr in &sched.layers {
        if !lyr.in_in_dram && !(arena_lo <= lyr.input_l1_addr && lyr.input_l1_addr < arena_hi) {
            fail!(1, "LAYER_INPUT_ADDR", format!("Layer {} input_l1_addr 0x{:x} outside arena", lyr.name, lyr.input_l1_addr));
        }
        if !lyr.out_in_dram && !(arena_lo <= lyr.output_l1_addr && lyr.output_l1_addr < arena_hi) {
            fail!(1, "LAYER_OUTPUT_ADDR", format!("Layer {} output_l1_addr 0x{:x} outside arena", lyr.name, lyr.output_l1_addr));
        }
        if !lyr.in_in_dram && !lyr.out_in_dram && lyr.input_l1_addr == lyr.output_l1_addr {
            fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} input and output share L1 addr 0x{:x}", lyr.name, lyr.input_l1_addr));
        }
        if lyr.in_in_dram && lyr.out_in_dram {
            let shared_fallback = lyr.in_dram_base.is_none()
                && lyr.out_dram_base.is_none()
                && lyr.input_l1_addr == 0
                && lyr.output_l1_addr == 0
                && lyr.dram_base.is_some();
            if !shared_fallback {
                let in_b = resolve_port_dram_base(lyr.in_dram_base, lyr.dram_base, lyr.input_l1_addr);
                let out_b = resolve_port_dram_base(lyr.out_dram_base, lyr.dram_base, lyr.output_l1_addr);
                if in_b == out_b {
                    fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} DRAM input and output share dram_base 0x{:x}", lyr.name, in_b));
                }
            }
        }
        if !lyr.extra_output_l1_addrs.is_empty() {
            let mut seen_outs: HashSet<i64> = HashSet::new();
            if !lyr.out_in_dram {
                seen_outs.insert(lyr.output_l1_addr);
            }
            for &ea in &lyr.extra_output_l1_addrs {
                if !seen_outs.insert(ea) {
                    fail!(1, "LAYER_MULTI_OUT_ALIAS", format!("Layer {} horizontal fanout outputs alias in L1", lyr.name));
                }
                if !(arena_lo <= ea && ea < arena_hi) {
                    fail!(1, "LAYER_EXTRA_OUT_ADDR", format!("Layer {} extra_output_l1_addr 0x{:x} outside arena", lyr.name, ea));
                }
                if !lyr.in_in_dram && ea == lyr.input_l1_addr {
                    fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} input aliases extra output 0x{:x}", lyr.name, ea));
                }
            }
        }
        if lyr.out_in_dram && !lyr.extra_out_dram_bases.is_empty() {
            let out_b0 = resolve_port_dram_base(lyr.out_dram_base, lyr.dram_base, lyr.output_l1_addr);
            let mut seen_dram: HashSet<i64> = HashSet::new();
            seen_dram.insert(out_b0);
            let in_b0 = if lyr.in_in_dram {
                Some(resolve_port_dram_base(lyr.in_dram_base, lyr.dram_base, lyr.input_l1_addr))
            } else {
                None
            };
            for &eb in &lyr.extra_out_dram_bases {
                if !seen_dram.insert(eb) {
                    fail!(1, "LAYER_MULTI_OUT_ALIAS", format!("Layer {} horizontal fanout outputs alias in DRAM", lyr.name));
                }
                if let Some(ib) = in_b0 {
                    if eb == ib {
                        fail!(1, "LAYER_INPLACE_CLOBBER", format!("Layer {} DRAM input aliases extra output 0x{:x}", lyr.name, eb));
                    }
                }
            }
        }
        if !lyr.res_in_dram && lyr.residual_l1_addr != 0 {
            if !lyr.out_in_dram && lyr.residual_l1_addr == lyr.output_l1_addr {
                fail!(1, "LAYER_RESIDUAL_CLOBBER", format!("Layer {} residual overlaps output 0x{:x}", lyr.name, lyr.output_l1_addr));
            }
            if !(arena_lo <= lyr.residual_l1_addr && lyr.residual_l1_addr < arena_hi) {
                fail!(1, "LAYER_RESIDUAL_ADDR", format!("Layer {} residual_l1_addr outside arena", lyr.name));
            }
        }
        if lyr.res_in_dram && lyr.out_in_dram {
            let shared_fallback = lyr.res_dram_base.is_none()
                && lyr.out_dram_base.is_none()
                && lyr.residual_l1_addr == 0
                && lyr.output_l1_addr == 0
                && lyr.dram_base.is_some();
            if !shared_fallback {
                let res_b = resolve_port_dram_base(lyr.res_dram_base, lyr.dram_base, lyr.residual_l1_addr);
                let out_b = resolve_port_dram_base(lyr.out_dram_base, lyr.dram_base, lyr.output_l1_addr);
                if res_b == out_b {
                    fail!(1, "LAYER_RESIDUAL_CLOBBER", format!("Layer {} DRAM residual overlaps output 0x{:x}", lyr.name, out_b));
                }
            }
        }
        if !lyr.src1_in_dram && lyr.src1_l1_addr != 0 && !(arena_lo <= lyr.src1_l1_addr && lyr.src1_l1_addr < arena_hi) {
            fail!(1, "LAYER_SRC1_ADDR", format!("Layer {} src1_l1_addr outside arena", lyr.name));
        }
        if !lyr.src2_in_dram && lyr.src2_l1_addr != 0 && !(arena_lo <= lyr.src2_l1_addr && lyr.src2_l1_addr < arena_hi) {
            fail!(1, "LAYER_SRC2_ADDR", format!("Layer {} src2_l1_addr outside arena", lyr.name));
        }
        if lyr.bias_l1_bytes > 0 && !(arena_lo <= lyr.bias_l1_addr && lyr.bias_l1_addr + lyr.bias_l1_bytes <= arena_hi) {
            fail!(1, "LAYER_BIAS_ADDR", format!("Layer {} bias outside L1 arena", lyr.name));
        }
        if !lyr.aux_in_dram && lyr.aux_l1_bytes > 0 && !(arena_lo <= lyr.aux_l1_addr && lyr.aux_l1_addr + lyr.aux_l1_bytes <= arena_hi) {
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
    // LEVEL 2: Blackhole Silicon Hazard & Dual-NoC Protocol Soundness
    // =========================================================================
    let l2_v_before = violations.len();
    let mut core_nocs: Vec<NocOp> = Vec::with_capacity(sched.noc_transfers.len());
    for tx in &sched.noc_transfers {
        let is_dram_src = tx.src_space == "DRAM";
        let is_dram_dst = tx.dst_space == "DRAM";
        let is_dram = is_dram_src || is_dram_dst;
        if tx.size_bytes <= 0 {
            fail!(2, "NOC_ZERO_SIZE", format!("Transfer {} has size_bytes={}", tx.transfer_id, tx.size_bytes));
        }
        if tx.noc_id < 0 || tx.noc_id > 1 {
            fail!(2, "NOC_INVALID_ID", format!("Transfer {} has invalid noc_id={}", tx.transfer_id, tx.noc_id));
        }
        if is_dram {
            if tx.size_bytes < (spec.memory.dram_min_req_bytes as i64) {
                fail!(
                    2,
                    "NOC_DRAM_SYS1419",
                    format!("Transfer {} DRAM size {} < {} B (SYS-1419)", tx.transfer_id, tx.size_bytes, spec.memory.dram_min_req_bytes),
                );
            } else if !kernel::check_dram_bulk_chunks_safe(
                tx.size_bytes as u64,
                core_spec.dram_max_bulk,
                core_spec.dram_min_req,
                core_spec.dram_align,
            ) {
                fail!(
                    2,
                    "NOC_DRAM_BULK_UNSAFE",
                    format!(
                        "Transfer {} DRAM size {} violates SYS-1419 tail-safe bulk alignment ({}-byte aligned)",
                        tx.transfer_id, tx.size_bytes, core_spec.dram_align
                    ),
                );
            }
        }
        if tx.direction == "READ" && tx.used_after && core_spec.require_global_landed {
            if (tx.noc_id == 0 && tx.guard_kind == "GLOBAL_LANDED_NOC1")
                || (tx.noc_id == 1 && tx.guard_kind == "GLOBAL_LANDED_NOC0")
            {
                fail!(
                    2,
                    "BH_NOC_GUARD_WRONG_NOC",
                    format!(
                        "Read transfer {} on NoC {} uses mismatched guard {:?}",
                        tx.transfer_id, tx.noc_id, tx.guard_kind
                    ),
                );
            } else {
                let guard_ok = if tx.noc_id == 0 {
                    tx.guard_kind == "GLOBAL_LANDED" || tx.guard_kind == "GLOBAL_LANDED_NOC0"
                } else if tx.noc_id == 1 {
                    tx.guard_kind == "GLOBAL_LANDED" || tx.guard_kind == "GLOBAL_LANDED_NOC1"
                } else {
                    false
                };
                if !guard_ok {
                    fail!(
                        2,
                        "BH_NOC_READ_LANDING_RACE",
                        format!(
                            "Read transfer {} on NoC {} uses guard {:?}; Blackhole requires GLOBAL_LANDED or per-NoC GLOBAL_LANDED_NOC{}",
                            tx.transfer_id, tx.noc_id, tx.guard_kind, tx.noc_id
                        ),
                    );
                }
            }
        }
        if core_spec.enforce_dual_noc_dram && is_dram {
            if tx.direction == "READ" && tx.noc_id != 0 {
                fail!(
                    2,
                    "BH_DRAM_READ_WRONG_NOC",
                    format!("DRAM READ transfer {} must use NoC 0 (got NoC {})", tx.transfer_id, tx.noc_id),
                );
            }
            if tx.direction == "WRITE" && tx.noc_id != 1 {
                fail!(
                    2,
                    "BH_DRAM_WRITE_WRONG_NOC",
                    format!("DRAM WRITE transfer {} must use NoC 1 (got NoC {})", tx.transfer_id, tx.noc_id),
                );
            }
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
        let noc_id_u8 = if (0..=255).contains(&tx.noc_id) {
            tx.noc_id as u8
        } else {
            255
        };
        core_nocs.push(NocOp {
            direction: dir_code(&tx.direction),
            noc_id: noc_id_u8,
            is_dram_src,
            is_dram_dst,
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

    // Optional M2 TriscStepV2 Blackhole microkernel hardware limits (top-level or summary.trisc_steps_v2).
    let mut raw_triscs_v2: Vec<TriscStepV2Json> = sched.trisc_steps_v2.clone();
    if let Some(arr) = sched.summary.get("trisc_steps_v2").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<TriscStepV2Json>(item.clone()) {
                Ok(parsed) => raw_triscs_v2.push(parsed),
                Err(e) => {
                    fail!(2, "TRISC_V2_MALFORMED", format!("Malformed summary.trisc_steps_v2 entry: {}", e));
                }
            }
        }
    }
    let mut core_triscs_v2: Vec<TriscStepV2> = Vec::with_capacity(raw_triscs_v2.len());
    for (idx, st) in raw_triscs_v2.iter().enumerate() {
        let step_lbl = if st.step_idx >= 0 { st.step_idx } else { idx as i64 };
        let t0_res = parse_json_u64(&st.t0_trips, 0);
        let t1_res = parse_json_u64(&st.t1_trips, 0);
        let t2_res = parse_json_u64(&st.t2_trips, 0);
        let rep_res = parse_json_u64(&st.replay_len, 0);
        let k_res = parse_json_u64(&st.substrip_k_tiles, 0);
        let nt_res = parse_json_u64(&st.nt_rows, 0);
        let h0_res = parse_json_u64(&st.dst_rows_half0, 0);
        let h1_res = parse_json_u64(&st.dst_rows_half1, 0);
        let out_fmt = pack_fmt_code(&st.out_format);

        let mut step_bad = false;
        if t0_res.is_err()
            || t1_res.is_err()
            || t2_res.is_err()
            || rep_res.is_err()
            || k_res.is_err()
            || nt_res.is_err()
            || h0_res.is_err()
            || h1_res.is_err()
        {
            step_bad = true;
            fail!(2, "TRISC_V2_MALFORMED", format!("TriscStepV2 step {} has negative or out-of-range fields", step_lbl));
        }
        let t0 = t0_res.unwrap_or(0);
        let t1 = t1_res.unwrap_or(0);
        let t2 = t2_res.unwrap_or(0);
        let replay_len = rep_res.unwrap_or(0);
        let substrip_k = k_res.unwrap_or(0);
        let nt_rows = nt_res.unwrap_or(0);
        let dst_h0 = h0_res.unwrap_or(0);
        let dst_h1 = h1_res.unwrap_or(0);

        if core_spec.require_trisc_equal_trips && !(t0 == t1 && t1 == t2) {
            fail!(2, "TRISC_TRIP_MISMATCH", format!("TriscStepV2 step {} trips differ: T0={}, T1={}, T2={}", step_lbl, t0, t1, t2));
        }
        if replay_len > BH_REPLAY_BUF_MAX {
            fail!(2, "BH_REPLAY_BUF_OVERFLOW", format!("TriscStepV2 step {} replay_len={} exceeds 32-entry TTI_REPLAY buffer", step_lbl, replay_len));
        }
        if substrip_k == 0 || substrip_k > BH_BFP_MAX_SUBSTRIP_K_TILES || (substrip_k % BH_BFP_K_TILE_MULT) != 0 {
            fail!(2, "BH_BFP_65536_DATUM_OVERFLOW", format!("TriscStepV2 step {} substrip_k_tiles={} violates Blackhole 65536-datum BFP limit (1..=256, mult 4)", step_lbl, substrip_k));
        }
        if nt_rows == 0 || nt_rows > BH_SETADCXX_MAX_ROWS || (nt_rows % BH_SETADCXX_ROW_MULT) != 0 {
            fail!(2, "BH_SETADCXX_64ROW_OVERFLOW", format!("TriscStepV2 step {} nt_rows={} violates SETADCXX 64-row limit (1..=64, mult 8)", step_lbl, nt_rows));
        }
        if dst_h0 > BH_DST_HALF_MAX_ROWS || dst_h1 > BH_DST_HALF_MAX_ROWS {
            fail!(2, "BH_DST_DOUBLE_BUF_OVERFLOW", format!("TriscStepV2 step {} DST halves ({}, {}) exceed 256-row half limit", step_lbl, dst_h0, dst_h1));
        }
        if !kernel::pack_format_valid(out_fmt) {
            fail!(2, "BH_UNSUPPORTED_PACK_FMT", format!("TriscStepV2 step {} unsupported PACR out_format {:?}", step_lbl, st.out_format));
        }
        if core_spec.require_single_cb_producer && !st.single_cb_producer {
            fail!(2, "CB_MULTIPLE_PRODUCERS", format!("TriscStepV2 step {} violates single CB producer rule", step_lbl));
        }
        if core_spec.require_bounded_waits && !st.bounded_wait {
            fail!(2, "UNBOUNDED_TRISC_WAIT", format!("TriscStepV2 step {} lacks bounded wait", step_lbl));
        }
        core_triscs_v2.push(TriscStepV2 {
            t0_trips: t0,
            t1_trips: t1,
            t2_trips: t2,
            replay_len: if step_bad { BH_REPLAY_BUF_MAX + 1 } else { replay_len },
            substrip_k_tiles: substrip_k,
            nt_rows,
            dual_dst: st.dual_dst,
            dst_rows_half0: dst_h0,
            dst_rows_half1: dst_h1,
            out_format: out_fmt,
            single_cb_producer: st.single_cb_producer,
            bounded_wait: st.bounded_wait,
        });
    }

    // Optional M3 48 KiB Double-Buffered Ping-Pong OverlayOpV2 (top-level or summary.overlays_v2).
    let mut raw_overlays_v2: Vec<OverlayOpV2Json> = sched.overlays_v2.clone();
    if let Some(arr) = sched.summary.get("overlays_v2").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<OverlayOpV2Json>(item.clone()) {
                Ok(parsed) => raw_overlays_v2.push(parsed),
                Err(e) => {
                    fail!(2, "OVERLAY_V2_MALFORMED", format!("Malformed summary.overlays_v2 entry: {}", e));
                }
            }
        }
    }
    let mut core_overlays_v2: Vec<OverlayOpV2> = Vec::with_capacity(raw_overlays_v2.len());
    for (idx, ov) in raw_overlays_v2.iter().enumerate() {
        let step_lbl = if ov.step_idx >= 0 { ov.step_idx } else { idx as i64 };
        let slot_res = parse_json_u64(&ov.slot_idx, 0);
        let prev_res = parse_json_u64(&ov.prev_executing_slot, 255);
        let s0_res = parse_json_u64(&ov.slot0_addr, 0);
        let s1_res = parse_json_u64(&ov.slot1_addr, 0);
        let sb_res = parse_json_u64(&ov.slot_bytes, 0);
        let lb_res = parse_json_u64(&ov.load_bytes, 0);
        let l1e_res = match &ov.l1_end {
            Some(v) => parse_json_u64(v, spec.memory.l1_end_addr),
            None => Ok(spec.memory.l1_end_addr),
        };

        let mut ov_bad = false;
        let prev_oob = prev_res.as_ref().map_or(true, |&v| v > 255);
        if slot_res.is_err()
            || prev_oob
            || s0_res.is_err()
            || s1_res.is_err()
            || sb_res.is_err()
            || lb_res.is_err()
            || l1e_res.is_err()
        {
            ov_bad = true;
            fail!(2, "OVERLAY_V2_MALFORMED", format!("OverlayOpV2 step {} has negative or out-of-range fields", step_lbl));
        }
        let slot_u64 = slot_res.unwrap_or(255);
        let slot_u8 = if slot_u64 <= 255 { slot_u64 as u8 } else { 255 };
        let prev_u8 = prev_res.ok().filter(|&v| v <= 255).map_or(255, |v| v as u8);
        let s0 = s0_res.unwrap_or(0);
        let s1 = s1_res.unwrap_or(0);
        let sb = sb_res.unwrap_or(0);
        let lb = lb_res.unwrap_or(0);
        let l1e = l1e_res.unwrap_or(spec.memory.l1_end_addr);

        if slot_u64 > 1 {
            fail!(2, "BH_OVERLAY_INVALID_SLOT", format!("OverlayOpV2 step {} invalid slot_idx={} (must be 0 or 1)", step_lbl, slot_u64));
        } else if slot_u8 == prev_u8 {
            fail!(2, "BH_OVERLAY_CLOBBERS_ACTIVE_SLOT", format!("OverlayOpV2 step {} slot_idx={} clobbers active prev_executing_slot={}", step_lbl, slot_u8, prev_u8));
        }
        if sb == 0 || sb > BH_OVERLAY_SLOT_MAX_BYTES || lb == 0 || lb > sb {
            fail!(
                2,
                "BH_OVERLAY_SIZE_EXCEEDS_48K",
                format!("OverlayOpV2 step {} load_bytes={} / slot_bytes={} violates 1..={} B (48 KiB) limit", step_lbl, lb, sb, BH_OVERLAY_SLOT_MAX_BYTES),
            );
        }
        let align = core_spec.l1_align;
        let s0_end = s0.checked_add(sb);
        let s1_end = s1.checked_add(sb);
        let slots_bad = align == 0
            || l1e > core_spec.l1_bytes
            || l1e < core_spec.arc_hi
            || s0 < core_spec.arc_hi
            || s1 < core_spec.arc_hi
            || s0_end.map_or(true, |e| e > l1e)
            || s1_end.map_or(true, |e| e > l1e)
            || (s0 % align) != 0
            || (s1 % align) != 0
            || (sb % align) != 0
            || match (s0_end, s1_end) {
                (Some(e0), Some(e1)) => !kernel::ranges_disjoint(s0, e0, s1, e1),
                _ => true,
            };
        if slots_bad {
            fail!(
                2,
                "BH_OVERLAY_SLOTS_OVERLAP_OR_UNALIGNED",
                format!("OverlayOpV2 step {} slots [0x{:x}, +0x{:x}) and [0x{:x}, +0x{:x}) overlap, unaligned, or OOB", step_lbl, s0, sb, s1, sb),
            );
        }
        if core_spec.require_overlay_icache && !ov.emits_icache_invalidate {
            fail!(
                2,
                "BH_OVERLAY_V2_MISSING_ICACHE_INV",
                format!("OverlayOpV2 step {} missing mandatory RISCV_IC_INVALIDATE", step_lbl),
            );
        }
        core_overlays_v2.push(OverlayOpV2 {
            slot_idx: if ov_bad { 255 } else { slot_u8 },
            prev_executing_slot: prev_u8,
            slot0_addr: s0,
            slot1_addr: s1,
            slot_bytes: sb,
            load_bytes: lb,
            emits_icache_invalidate: ov.emits_icache_invalidate,
            l1_end: l1e,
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
    let mut raw_subgrid_barriers: Vec<SubgridBarrierJson> = Vec::new();
    let mut prev_seq: i64 = 0;

    for b in &sched.barriers {
        if barrier_map.contains_key(&b.barrier_id) {
            fail!(3, "DUPLICATE_BARRIER_ID", format!("Duplicate barrier_id {:?}", b.barrier_id));
        }
        barrier_map.insert(b.barrier_id.clone(), b.seq_id);
        barrier_deps.insert(b.barrier_id.clone(), b.depends_on_barriers.clone());

        if let Some(ref tm) = b.tile_mask {
            if !tm.is_empty() {
                raw_subgrid_barriers.push(SubgridBarrierJson {
                    barrier_id: b.barrier_id.clone(),
                    seq_id: serde_json::Value::from(b.seq_id),
                    tile_mask: Some(tm.clone()),
                    mask_lo: None,
                    mask_hi: None,
                    bounded_wait: b.bounded_wait,
                });
                continue;
            }
        }

        if b.seq_id <= prev_seq {
            fail!(
                3,
                "BARRIER_SEQ_NON_MONOTONIC",
                format!("Barrier {:?} seq_id={} <= previous {} (violates Kahn monotonicity)", b.barrier_id, b.seq_id, prev_seq),
            );
        }
        prev_seq = b.seq_id;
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

    // Optional M2 Subgrid Barriers over 128-bit TileMask (top-level, summary.subgrid_barriers, or BarrierJson.tile_mask).
    raw_subgrid_barriers.extend(sched.subgrid_barriers.iter().cloned());
    if let Some(arr) = sched.summary.get("subgrid_barriers").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<SubgridBarrierJson>(item.clone()) {
                Ok(parsed) => raw_subgrid_barriers.push(parsed),
                Err(e) => {
                    fail!(3, "SUBGRID_BARRIER_MALFORMED", format!("Malformed summary.subgrid_barriers entry: {}", e));
                }
            }
        }
    }
    let active_tiles_u64 = sched.active_tiles.max(0) as u64;
    let active_mask = TileMask::from_active_tiles(active_tiles_u64);
    let mut core_subgrid_barriers: Vec<SubgridBarrier> = Vec::with_capacity(raw_subgrid_barriers.len());
    let mut subgrid_labels: Vec<String> = Vec::with_capacity(raw_subgrid_barriers.len());
    for (idx, sb) in raw_subgrid_barriers.iter().enumerate() {
        let label = if sb.barrier_id.is_empty() {
            format!("subgrid_{}", idx)
        } else {
            sb.barrier_id.clone()
        };
        let mut entry_bad = false;
        let seq = match parse_json_u64(&sb.seq_id, 0) {
            Ok(v) if v >= 1 => v,
            _ => {
                entry_bad = true;
                fail!(3, "SUBGRID_BARRIER_NONPOSITIVE_SEQ", format!("SubgridBarrier {} has non-positive or invalid seq_id={}", label, sb.seq_id));
                0
            }
        };
        let mut mask = TileMask::empty();
        if let Some(ref tiles) = sb.tile_mask {
            let mut oob = false;
            for &t in tiles {
                if t < 0 || (t as u64) >= AT_MAX_TILES || t >= sched.active_tiles {
                    oob = true;
                } else {
                    mask = mask.union(TileMask::from_tile(t as u64));
                }
            }
            if oob {
                entry_bad = true;
                fail!(3, "SUBGRID_BARRIER_OOB_TILE", format!("SubgridBarrier {} references tile outside active grid 0..{}", label, sched.active_tiles));
            } else if !mask.is_non_empty() {
                entry_bad = true;
                fail!(3, "SUBGRID_BARRIER_EMPTY_MASK", format!("SubgridBarrier {} has empty tile_mask", label));
            }
        } else if sb.mask_lo.is_some() || sb.mask_hi.is_some() {
            let lo_res = sb.mask_lo.as_ref().map_or(Ok(0), |v| parse_json_u64(v, 0));
            let hi_res = sb.mask_hi.as_ref().map_or(Ok(0), |v| parse_json_u64(v, 0));
            match (lo_res, hi_res) {
                (Ok(lo), Ok(hi)) => {
                    mask = TileMask { lo, hi };
                    if !mask.is_non_empty() {
                        entry_bad = true;
                        fail!(3, "SUBGRID_BARRIER_EMPTY_MASK", format!("SubgridBarrier {} has empty 128-bit TileMask", label));
                    } else if !mask.is_subset_of(active_mask) {
                        entry_bad = true;
                        fail!(3, "SUBGRID_BARRIER_OOB_TILE", format!("SubgridBarrier {} mask exceeds active grid 0..{}", label, sched.active_tiles));
                    }
                }
                _ => {
                    entry_bad = true;
                    fail!(3, "SUBGRID_BARRIER_MALFORMED", format!("SubgridBarrier {} has invalid mask_lo/mask_hi", label));
                }
            }
        } else {
            entry_bad = true;
            fail!(3, "SUBGRID_BARRIER_EMPTY_MASK", format!("SubgridBarrier {} missing tile_mask and mask_lo/mask_hi", label));
        }
        if core_spec.require_bounded_waits && !sb.bounded_wait {
            entry_bad = true;
            fail!(3, "SUBGRID_BARRIER_UNBOUNDED_WAIT", format!("SubgridBarrier {} lacks bounded wait", label));
        }
        core_subgrid_barriers.push(SubgridBarrier {
            seq_id: if entry_bad { 0 } else { seq },
            mask,
            bounded_wait: sb.bounded_wait,
        });
        subgrid_labels.push(label);
    }
    for i in 0..core_subgrid_barriers.len() {
        let a = &core_subgrid_barriers[i];
        if a.seq_id == 0 {
            continue;
        }
        for j in (i + 1)..core_subgrid_barriers.len() {
            let b = &core_subgrid_barriers[j];
            if b.seq_id == 0 {
                continue;
            }
            if a.mask.intersects(b.mask) && a.seq_id >= b.seq_id {
                fail!(
                    3,
                    "SUBGRID_BARRIER_SEQ_NON_MONOTONIC",
                    format!(
                        "Overlapping subgrid barriers {} (seq {}) and {} (seq {}) violate per-tile monotonicity",
                        subgrid_labels[i], a.seq_id, subgrid_labels[j], b.seq_id
                    ),
                );
            }
        }
    }

    // Optional M2 O(|E|) Topological-Rank Collective Deadlock-Freedom Certificate (top-level or summary.collective_dag).
    let mut core_dag_num_nodes: u32 = 0;
    let mut core_dag_ranks: Vec<u64> = Vec::new();
    let mut core_dag_edges: Vec<CollectiveEdge> = Vec::new();
    let explicit_dag: Option<CollectiveDagJson> = if let Some(ref d) = sched.collective_dag {
        Some(d.clone())
    } else if let Some(dv) = sched.summary.get("collective_dag") {
        if dv.is_null() {
            None
        } else {
            match serde_json::from_value::<CollectiveDagJson>(dv.clone()) {
                Ok(parsed) => Some(parsed),
                Err(e) => {
                    fail!(3, "COLLECTIVE_DAG_MALFORMED", format!("Malformed summary.collective_dag: {}", e));
                    core_dag_num_nodes = 1;
                    None
                }
            }
        }
    } else {
        None
    };
    if let Some(dag) = explicit_dag {
        if dag.num_nodes < 0 || dag.num_nodes > (u32::MAX as i64) {
            fail!(3, "COLLECTIVE_DAG_MALFORMED", format!("Collective DAG has invalid num_nodes={}", dag.num_nodes));
            core_dag_num_nodes = 1;
        } else {
            let n = dag.num_nodes as u32;
            core_dag_num_nodes = n;
            let mut ranks_ok = true;
            for (ridx, rv) in dag.ranks.iter().enumerate() {
                if rv.is_null() {
                    ranks_ok = false;
                    fail!(3, "COLLECTIVE_DAG_MALFORMED", format!("Collective DAG rank[{}] is null", ridx));
                } else {
                    match parse_json_u64(rv, 0) {
                        Ok(r) => core_dag_ranks.push(r),
                        Err(e) => {
                            ranks_ok = false;
                            fail!(3, "COLLECTIVE_DAG_MALFORMED", format!("Collective DAG rank[{}] invalid: {}", ridx, e));
                        }
                    }
                }
            }
            if dag.ranks.len() != (n as usize) {
                fail!(
                    3,
                    "COLLECTIVE_DAG_RANK_LEN_MISMATCH",
                    format!("Collective DAG ranks.len()={} != num_nodes={}", dag.ranks.len(), n),
                );
            }
            for (eidx, e) in dag.edges.iter().enumerate() {
                let noc = noc_channel_code(&e.noc_id, 0);
                let nodes_ok = e.src >= 0 && e.src < dag.num_nodes && e.dst >= 0 && e.dst < dag.num_nodes;
                if !nodes_ok {
                    fail!(
                        3,
                        "COLLECTIVE_DAG_NODE_OOB",
                        format!("Collective DAG edge {} ({} -> {}) out of bounds for num_nodes={}", eidx, e.src, e.dst, n),
                    );
                }
                if noc > COLLECTIVE_CH_CREDIT {
                    fail!(
                        3,
                        "COLLECTIVE_DAG_INVALID_CHANNEL",
                        format!("Collective DAG edge {} has invalid channel {:?}", eidx, e.noc_id),
                    );
                }
                if nodes_ok && ranks_ok && core_dag_ranks.len() == (n as usize) {
                    if core_dag_ranks[e.src as usize] >= core_dag_ranks[e.dst as usize] {
                        fail!(
                            3,
                            "COLLECTIVE_DAG_RANK_NOT_INCREASING",
                            format!(
                                "Collective DAG edge {} ({} -> {} ch={}) violates strict rank increase: rank[{}]={} >= rank[{}]={}",
                                eidx, e.src, e.dst, noc, e.src, core_dag_ranks[e.src as usize], e.dst, core_dag_ranks[e.dst as usize]
                            ),
                        );
                    }
                }
                core_dag_edges.push(CollectiveEdge {
                    src: if nodes_ok { e.src as u32 } else { n },
                    dst: if nodes_ok { e.dst as u32 } else { n },
                    noc_id: noc,
                });
            }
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
    let hw_dmin_i64 = spec.memory.dram_min_req_bytes as i64;
    let hw_dalign_i64 = spec.memory.dram_align_bytes as i64;
    let mut core_shard_plans_owned: Vec<(u64, Vec<ShardSpan>)> = Vec::new();

    for lyr in &sched.layers {
        // Tier-3 DRAM row-stripe SYS-1419 & alignment checks on ANY op with DRAM activation ports.
        let dram_ports: [(&str, bool, Option<i64>, Option<i64>, Option<i64>, i64, i64); 5] = [
            ("in", lyr.in_in_dram, lyr.in_dram_base, lyr.in_row_stride, lyr.in_rows_per_stripe, lyr.input_l1_addr, 0),
            ("out", lyr.out_in_dram, lyr.out_dram_base, lyr.out_row_stride, lyr.out_rows_per_stripe, lyr.output_l1_addr, 0),
            ("src1", lyr.src1_in_dram, lyr.src1_dram_base, lyr.src1_row_stride, lyr.src1_rows_per_stripe, lyr.src1_l1_addr, 0),
            ("src2", lyr.src2_in_dram, lyr.src2_dram_base, lyr.src2_dram_row_stride, lyr.src2_dram_rows_per_stripe, lyr.src2_l1_addr, 1),
            ("res", lyr.res_in_dram, lyr.res_dram_base, lyr.res_row_stride, lyr.res_rows_per_stripe, lyr.residual_l1_addr, 0),
        ];
        for (port_name, enabled, p_base, p_stride, p_rps, l1_addr, default_rps) in dram_ports {
            if !enabled {
                continue;
            }
            let d_base = resolve_port_dram_base(p_base, lyr.dram_base, l1_addr);
            let d_stride = resolve_port_i64_with_default(p_stride, lyr.row_stride, 0);
            let d_rps = resolve_port_i64_with_default(p_rps, lyr.rows_per_stripe, default_rps);
            let mut port_bad = false;
            if d_rps < 1 {
                port_bad = true;
                fail!(
                    4,
                    "TIER3_LAYER_ROWS_PER_STRIPE_INVALID",
                    format!("Layer {} ({}) {}_rows_per_stripe={} must be >= 1", lyr.name, lyr.op_kind, port_name, d_rps),
                );
            }
            if hw_dalign_i64 <= 0 || d_stride < hw_dmin_i64 || (d_stride % hw_dalign_i64) != 0 {
                port_bad = true;
                fail!(
                    4,
                    "TIER3_LAYER_ROW_STRIDE_INVALID",
                    format!(
                        "Layer {} ({}) {}_row_stride={} must be >= {} B (SYS-1419) and {}-byte aligned",
                        lyr.name, lyr.op_kind, port_name, d_stride, hw_dmin_i64, hw_dalign_i64
                    ),
                );
            } else if d_rps >= 1 && (d_rps as u64).checked_mul(2).map_or(true, |p| p > (d_stride as u64)) {
                port_bad = true;
                fail!(
                    4,
                    "TIER3_LAYER_ROW_STRIDE_INVALID",
                    format!(
                        "Layer {} ({}) {}_rows_per_stripe ({}) * 2 exceeds {}_row_stride ({})",
                        lyr.name, lyr.op_kind, port_name, d_rps, port_name, d_stride
                    ),
                );
            }
            if d_base < 0 || hw_dalign_i64 <= 0 || (d_base % hw_dalign_i64) != 0 {
                port_bad = true;
                fail!(
                    4,
                    "TIER3_LAYER_DRAM_BASE_UNALIGNED",
                    format!(
                        "Layer {} ({}) {}_dram_base={} must be non-negative and {}-byte aligned",
                        lyr.name, lyr.op_kind, port_name, d_base, hw_dalign_i64
                    ),
                );
            }
            if effective_weight_dram_end > 0 && d_base >= 0 && (d_base as u64) < effective_weight_dram_end {
                port_bad = true;
                fail!(
                    4,
                    "TIER3_LAYER_WEIGHT_DRAM_OVERLAP",
                    format!(
                        "Layer {} ({}) {}_dram_base 0x{:x} overlaps weight DRAM [0, 0x{:x})",
                        lyr.name, lyr.op_kind, port_name, d_base, effective_weight_dram_end
                    ),
                );
            }
            let h_est = lyr.m_logical.max(1) as u64;
            if !port_bad {
                let num_stripes = kernel::ceil_div_pos(h_est, d_rps as u64);
                let per_ch = kernel::ceil_div_pos(num_stripes, BH_DRAM_CHANNELS);
                let span_ovf = per_ch
                    .checked_mul(d_stride as u64)
                    .and_then(|c| (d_base as u64).checked_add(c))
                    .is_none()
                    || sched_active_l1.checked_mul(num_stripes).is_none();
                if span_ovf {
                    port_bad = true;
                    fail!(
                        4,
                        "TIER3_LAYER_ROW_STRIDE_INVALID",
                        format!(
                            "Layer {} ({}) {} DRAM address span overflows u64",
                            lyr.name, lyr.op_kind, port_name
                        ),
                    );
                }
            }
            core_tier3_row_stripes.push(Tier3RowStripeSpec {
                h_rows: if port_bad { 0 } else { h_est },
                row_bytes: 2,
                rows_per_stripe: d_rps.max(0) as u64,
                row_stride: d_stride.max(0) as u64,
                dram_base: d_base.max(0) as u64,
                weight_dram_end: effective_weight_dram_end,
                dram_min_req: core_spec.dram_min_req,
                dram_align: core_spec.dram_align,
                active_tiles: sched_active_l1,
            });
        }
        if lyr.out_in_dram && !lyr.extra_out_dram_bases.is_empty() {
            let h_est = lyr.m_logical.max(1) as u64;
            for (ei, &eb) in lyr.extra_out_dram_bases.iter().enumerate() {
                let e_stride = *lyr.extra_out_dram_row_strides.get(ei).unwrap_or(&0);
                let e_rps = *lyr.extra_out_dram_rows_per_stripe.get(ei).unwrap_or(&0);
                let mut e_bad = false;
                if e_rps < 1 {
                    e_bad = true;
                    fail!(4, "TIER3_LAYER_ROWS_PER_STRIPE_INVALID", format!("Layer {} extra_out[{}] rps={} < 1", lyr.name, ei, e_rps));
                }
                if hw_dalign_i64 <= 0 || e_stride < hw_dmin_i64 || (e_stride % hw_dalign_i64) != 0 {
                    e_bad = true;
                    fail!(4, "TIER3_LAYER_ROW_STRIDE_INVALID", format!("Layer {} extra_out[{}] stride={} invalid", lyr.name, ei, e_stride));
                }
                if eb < 0 || hw_dalign_i64 <= 0 || (eb % hw_dalign_i64) != 0 {
                    e_bad = true;
                    fail!(4, "TIER3_LAYER_DRAM_BASE_UNALIGNED", format!("Layer {} extra_out[{}] base={} unaligned", lyr.name, ei, eb));
                }
                if effective_weight_dram_end > 0 && eb >= 0 && (eb as u64) < effective_weight_dram_end {
                    e_bad = true;
                    fail!(4, "TIER3_LAYER_WEIGHT_DRAM_OVERLAP", format!("Layer {} extra_out[{}] overlaps weight DRAM", lyr.name, ei));
                }
                core_tier3_row_stripes.push(Tier3RowStripeSpec {
                    h_rows: if e_bad { 0 } else { h_est },
                    row_bytes: 2,
                    rows_per_stripe: e_rps.max(0) as u64,
                    row_stride: e_stride.max(0) as u64,
                    dram_base: eb.max(0) as u64,
                    weight_dram_end: effective_weight_dram_end,
                    dram_min_req: core_spec.dram_min_req,
                    dram_align: core_spec.dram_align,
                    active_tiles: sched_active_l1,
                });
            }
        }

        if lyr.aux_in_dram {
            let aux_base = lyr.aux_dram_base;
            let aux_bytes = lyr.aux_dram_bytes;
            if aux_base < 0 || hw_dalign_i64 <= 0 || (aux_base % hw_dalign_i64) != 0 {
                fail!(
                    4,
                    "TIER3_LAYER_DRAM_BASE_UNALIGNED",
                    format!(
                        "Layer {} ({}) aux_dram_base={} must be non-negative and {}-byte aligned",
                        lyr.name, lyr.op_kind, aux_base, hw_dalign_i64
                    ),
                );
            }
            if effective_weight_dram_end > 0 && aux_base >= 0 && (aux_base as u64) < effective_weight_dram_end {
                fail!(
                    4,
                    "TIER3_LAYER_WEIGHT_DRAM_OVERLAP",
                    format!(
                        "Layer {} ({}) aux_dram_base 0x{:x} overlaps weight DRAM [0, 0x{:x})",
                        lyr.name, lyr.op_kind, aux_base, effective_weight_dram_end
                    ),
                );
            }
            if aux_bytes < 0 || (aux_base >= 0 && (aux_base as u64).checked_add(aux_bytes as u64).is_none()) {
                fail!(
                    4,
                    "TIER3_LAYER_AUX_BYTES_INVALID",
                    format!(
                        "Layer {} ({}) aux_dram_bytes={} must be >= 0 and not overflow u64",
                        lyr.name, lyr.op_kind, aux_bytes
                    ),
                );
            }
        }

        match lyr.op_kind.as_str() {
            "ROPE" => {
                if lyr.num_q_heads <= 0 || lyr.head_dim <= 0 || lyr.head_dim % 2 != 0 {
                    fail!(4, "ROPE_INVALID_SHAPE", format!("Layer {} invalid RoPE heads/dim", lyr.name));
                }
                let bv = lyr.batch_views.max(1);
                let seq_per_view = if bv > 1 && lyr.m_logical > 0 && (lyr.m_logical % bv) == 0 {
                    lyr.m_logical / bv
                } else {
                    lyr.m_logical
                };
                let rope_style_up = lyr.rope_style.trim().to_ascii_uppercase();
                let has_alt_cos_sin = lyr.aux_in_dram
                    || lyr.src1_in_dram
                    || lyr.src2_in_dram
                    || (rope_style_up != "THETA" && !rope_style_up.is_empty() && lyr.src1_l1_addr != 0);
                if !has_alt_cos_sin && lyr.aux_l1_bytes < seq_per_view.saturating_mul(lyr.head_dim).saturating_mul(4) {
                    fail!(4, "ROPE_AUX_TOO_SMALL", format!("Layer {} RoPE table smaller than seq*head_dim*4", lyr.name));
                }
                continue;
            }
            "BMM" => {
                if lyr.num_q_heads <= 0 || lyr.num_kv_heads <= 0 || lyr.num_q_heads % lyr.num_kv_heads != 0 {
                    fail!(4, "BMM_INVALID_HEADS", format!("Layer {} invalid BMM heads", lyr.name));
                }
                if !lyr.src1_in_dram && lyr.src1_l1_addr == 0 {
                    fail!(4, "BMM_MISSING_SRC1", format!("Layer {} BMM missing RHS tensor address", lyr.name));
                }
                continue;
            }
            "FLASH_ATTN" => {
                if lyr.num_q_heads <= 0 || lyr.num_kv_heads <= 0 || lyr.num_q_heads % lyr.num_kv_heads != 0 {
                    fail!(4, "ATTN_INVALID_GQA", format!("Layer {} invalid GQA heads", lyr.name));
                }
                if (!lyr.src1_in_dram && lyr.src1_l1_addr == 0) || (!lyr.src2_in_dram && lyr.src2_l1_addr == 0) {
                    fail!(4, "ATTN_MISSING_KV", format!("Layer {} FLASH_ATTN missing K/V address", lyr.name));
                }
                continue;
            }
            "FOCUS_S2D" => {
                if lyr.im2col_h_in <= 0
                    || lyr.im2col_w_in <= 0
                    || (lyr.im2col_h_in % 2) != 0
                    || (lyr.im2col_w_in % 2) != 0
                    || lyr.im2col_c_in <= 0
                {
                    fail!(
                        4,
                        "FOCUS_S2D_INVALID_INPUT_SHAPE",
                        format!(
                            "Layer {} FOCUS_S2D requires positive even H_in/W_in and positive C_in (got H={} W={} C={})",
                            lyr.name, lyr.im2col_h_in, lyr.im2col_w_in, lyr.im2col_c_in
                        ),
                    );
                } else if lyr.im2col_h_out != lyr.im2col_h_in / 2 || lyr.im2col_w_out != lyr.im2col_w_in / 2 {
                    fail!(
                        4,
                        "FOCUS_S2D_INVALID_OUTPUT_SPATIAL",
                        format!(
                            "Layer {} FOCUS_S2D output spatial ({}, {}) != ({}, {})",
                            lyr.name, lyr.im2col_h_out, lyr.im2col_w_out, lyr.im2col_h_in / 2, lyr.im2col_w_in / 2
                        ),
                    );
                }
                if lyr.n_logical != 4 * lyr.im2col_c_in {
                    fail!(
                        4,
                        "FOCUS_S2D_OUT_CHANNELS",
                        format!("Layer {} FOCUS_S2D n_logical={} != 4*c_in ({})", lyr.name, lyr.n_logical, 4 * lyr.im2col_c_in),
                    );
                }
                if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out {
                    fail!(
                        4,
                        "FOCUS_S2D_OUT_ROWS",
                        format!("Layer {} FOCUS_S2D m_logical={} != h_out*w_out", lyr.name, lyr.m_logical),
                    );
                }
                continue;
            }
            "SLICE" => {
                let mut slice_bad = lyr.m_logical <= 0
                    || lyr.n_logical <= 0
                    || (lyr.slice_dim != 0 && lyr.slice_dim != 1)
                    || lyr.slice_len <= 0
                    || lyr.slice_start < 0;
                if !slice_bad {
                    let end_opt = lyr.slice_start.checked_add(lyr.slice_len);
                    if lyr.slice_dim == 0 {
                        if lyr.slice_src_rows < 0
                            || (lyr.slice_src_rows > 0 && end_opt.map_or(true, |e| e > lyr.slice_src_rows))
                            || lyr.m_logical != lyr.slice_len
                        {
                            slice_bad = true;
                        }
                    } else if lyr.slice_src_cols < 0
                        || (lyr.slice_src_cols > 0 && end_opt.map_or(true, |e| e > lyr.slice_src_cols))
                        || lyr.n_logical != lyr.slice_len
                    {
                        slice_bad = true;
                    }
                }
                if slice_bad {
                    fail!(
                        4,
                        "SLICE_INVALID_BOUNDS",
                        format!(
                            "Layer {} SLICE invalid bounds (m={} n={} dim={} start={} len={} src=({},{}))",
                            lyr.name, lyr.m_logical, lyr.n_logical, lyr.slice_dim, lyr.slice_start,
                            lyr.slice_len, lyr.slice_src_rows, lyr.slice_src_cols
                        ),
                    );
                }
                continue;
            }
            "TRANSPOSE" => {
                let ndim = lyr.transpose_perm.len();
                let mut trans_bad = lyr.m_logical <= 0
                    || lyr.n_logical <= 0
                    || !(1..=4).contains(&ndim)
                    || lyr.transpose_in_shape.len() != ndim;
                if !trans_bad {
                    let mut seen = [false; 4];
                    for &ax in &lyr.transpose_perm {
                        if ax < 0 || (ax as usize) >= ndim || seen[ax as usize] {
                            trans_bad = true;
                            break;
                        }
                        seen[ax as usize] = true;
                    }
                }
                if !trans_bad {
                    let mut prod: i128 = 1;
                    for &d in &lyr.transpose_in_shape {
                        if d <= 0 {
                            trans_bad = true;
                            break;
                        }
                        match prod.checked_mul(d as i128) {
                            Some(p) => prod = p,
                            None => {
                                trans_bad = true;
                                break;
                            }
                        }
                    }
                    let expected = (lyr.m_logical as i128) * (lyr.n_logical as i128);
                    if !trans_bad && prod != expected {
                        trans_bad = true;
                    }
                }
                if trans_bad {
                    fail!(
                        4,
                        "TRANSPOSE_INVALID_PERM",
                        format!(
                            "Layer {} TRANSPOSE invalid perm {:?} / in_shape {:?} for ({}, {})",
                            lyr.name, lyr.transpose_perm, lyr.transpose_in_shape, lyr.m_logical, lyr.n_logical
                        ),
                    );
                }
                continue;
            }
            "NORM" | "GATED_ACT" | "IM2COL" | "CONCAT_C" | "POOL2D" | "RESIZE"
            | "GRID_SAMPLE" | "GATHER" | "ADARMS_NORM" | "DRAM_SPILL" | "DRAM_LOAD" => {
                if lyr.op_kind == "GATED_ACT"
                    && !is_gated_act_unary_mode(&lyr.gated_mode)
                    && !lyr.src1_in_dram
                    && lyr.src1_l1_addr == 0
                {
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
                    if (!lyr.src1_in_dram && lyr.src1_l1_addr == 0) || lyr.concat_c0 + lyr.concat_c1 != lyr.n_logical {
                        fail!(4, "CONCAT_INVALID_CHANNELS", format!("Layer {} invalid ConcatC channels", lyr.name));
                    }
                }
                if lyr.op_kind == "POOL2D" {
                    if lyr.im2col_kh <= 0 || lyr.im2col_kw <= 0 || lyr.im2col_sh <= 0 || lyr.im2col_sw <= 0 {
                        fail!(4, "POOL2D_INVALID_PARAMS", format!("Layer {} invalid Pool2d kernel/stride", lyr.name));
                    }
                    if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out {
                        fail!(4, "POOL2D_OUT_ROWS", format!("Layer {} Pool2d m_logical != h_out * w_out", lyr.name));
                    }
                    if lyr.n_logical != lyr.im2col_c_in {
                        fail!(4, "POOL2D_OUT_CHANNELS", format!("Layer {} Pool2d n_logical != c_in", lyr.name));
                    }
                }
                if lyr.op_kind == "RESIZE" {
                    if lyr.im2col_h_out <= 0 || lyr.im2col_w_out <= 0 || lyr.im2col_c_in <= 0 {
                        fail!(4, "RESIZE_INVALID_PARAMS", format!("Layer {} invalid Resize output shape", lyr.name));
                    }
                    if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out {
                        fail!(4, "RESIZE_OUT_ROWS", format!("Layer {} Resize m_logical != h_out * w_out", lyr.name));
                    }
                    if lyr.n_logical != lyr.im2col_c_in {
                        fail!(4, "RESIZE_OUT_CHANNELS", format!("Layer {} Resize n_logical != c_in", lyr.name));
                    }
                }
                if lyr.op_kind == "GRID_SAMPLE" {
                    if !lyr.src1_in_dram && lyr.src1_l1_addr == 0 {
                        fail!(4, "GRID_SAMPLE_MISSING_GRID", format!("Layer {} GridSample missing grid L1 addr", lyr.name));
                    }
                    if lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out {
                        fail!(4, "GRID_SAMPLE_OUT_ROWS", format!("Layer {} GridSample m_logical != h_out * w_out", lyr.name));
                    }
                }
                if lyr.op_kind == "GATHER" {
                    if !lyr.src1_in_dram
                        && lyr.src1_l1_addr == 0
                        && lyr.aux_l1_bytes <= 0
                        && !(lyr.aux_in_dram && lyr.aux_dram_bytes > 0)
                    {
                        fail!(4, "GATHER_MISSING_SOURCE", format!("Layer {} Gather missing table/index source", lyr.name));
                    }
                }
                if matches!(lyr.op_kind.as_str(), "ADARMS_NORM" | "DRAM_SPILL" | "DRAM_LOAD") {
                    if lyr.m_logical <= 0 || lyr.n_logical <= 0 {
                        fail!(4, "EXT_OP_INVALID_SHAPE", format!("Layer {} {} non-positive shape", lyr.name, lyr.op_kind));
                    }
                }
                continue;
            }
            "CONV2D_STREAM" => {
                let dh = lyr.conv_dh.or(lyr.im2col_dh).unwrap_or(1);
                let dw = lyr.conv_dw.or(lyr.im2col_dw).unwrap_or(1);
                if lyr.im2col_kh <= 0
                    || lyr.im2col_kw <= 0
                    || lyr.im2col_sh <= 0
                    || lyr.im2col_sw <= 0
                    || dh <= 0
                    || dw <= 0
                {
                    fail!(
                        4,
                        "CONV2D_STREAM_INVALID_PARAMS",
                        format!(
                            "Layer {} CONV2D_STREAM invalid kernel/stride/dilation (kh={} kw={} sh={} sw={} dh={} dw={})",
                            lyr.name, lyr.im2col_kh, lyr.im2col_kw, lyr.im2col_sh, lyr.im2col_sw, dh, dw
                        ),
                    );
                }
                if lyr.im2col_h_out <= 0
                    || lyr.im2col_w_out <= 0
                    || lyr.m_logical != lyr.im2col_h_out * lyr.im2col_w_out
                {
                    fail!(
                        4,
                        "CONV2D_STREAM_OUT_ROWS",
                        format!("Layer {} CONV2D_STREAM m_logical={} != h_out*w_out", lyr.name, lyr.m_logical),
                    );
                }
                if lyr.placement == "HEIGHT_SHARDED" && (lyr.m_groups != sched.active_tiles || lyr.n_groups != 1) {
                    fail!(
                        4,
                        "CONV2D_STREAM_INVALID_HEIGHT_SHARD",
                        format!(
                            "Layer {} CONV2D_STREAM HEIGHT_SHARDED requires m_groups={} == active_tiles={} and n_groups={} == 1",
                            lyr.name, lyr.m_groups, sched.active_tiles, lyr.n_groups
                        ),
                    );
                }
                if lyr.post_res_act && !lyr.res_in_dram && lyr.residual_l1_addr == 0 {
                    fail!(
                        4,
                        "CONV2D_STREAM_POST_RES_NO_RESIDUAL",
                        format!("Layer {} CONV2D_STREAM sets post_res_act=true without a residual input", lyr.name),
                    );
                }
            }
            _ => {}
        }

        let is_conv_stream = lyr.op_kind == "CONV2D_STREAM";
        let min_k_req = lyr.k_logical.saturating_add(if lyr.bias_in_k { 1 } else { 0 });
        if (is_conv_stream && lyr.k_logical <= 0) || lyr.k_padded < min_k_req || lyr.k_padded % k_mult != 0 {
            fail!(
                4,
                "TILE_K_PADDING_INVALID",
                format!(
                    "Layer {} k_padded={} invalid for k_logical={} (bias_in_k={})",
                    lyr.name, lyr.k_padded, lyr.k_logical, lyr.bias_in_k
                ),
            );
        }
        if lyr.bias_in_k && lyr.bias_l1_bytes != 0 {
            fail!(
                4,
                "BIAS_IN_K_L1_CONFLICT",
                format!(
                    "Layer {} sets bias_in_k=true with non-zero bias_l1_bytes={}",
                    lyr.name, lyr.bias_l1_bytes
                ),
            );
        }
        if (is_conv_stream && lyr.n_logical <= 0) || lyr.n_padded < lyr.n_logical || lyr.n_padded % tile_d != 0 {
            fail!(4, "TILE_N_PADDING_INVALID", format!("Layer {} n_padded={} invalid", lyr.name, lyr.n_padded));
        }
        if !is_conv_stream && (lyr.m_padded < lyr.m_logical || lyr.m_padded % min_m != 0) {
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

    // Optional M2 SUMMA 2D exact grid partition & Dual-NoC isolation (top-level or summary.summa_2d_plans).
    let mut raw_summa: Vec<Summa2DJson> = sched.summa_2d_plans.clone();
    if let Some(arr) = sched.summary.get("summa_2d_plans").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<Summa2DJson>(item.clone()) {
                Ok(parsed) => raw_summa.push(parsed),
                Err(e) => {
                    fail!(4, "SUMMA_2D_MALFORMED", format!("Malformed summary.summa_2d_plans entry: {}", e));
                }
            }
        }
    }
    let mut core_summa_plans: Vec<Summa2DSpec> = Vec::with_capacity(raw_summa.len());
    for (idx, sp) in raw_summa.iter().enumerate() {
        let label = if sp.layer_name.is_empty() {
            format!("summa_{}", idx)
        } else {
            sp.layer_name.clone()
        };
        let pr_res = parse_json_u64(&sp.p_rows, 0);
        let pc_res = parse_json_u64(&sp.p_cols, 0);
        let act_res = match &sp.active_tiles {
            Some(v) => parse_json_u64(v, active_tiles_u64),
            None => Ok(active_tiles_u64),
        };
        let mb_res = parse_json_u64(&sp.m_blocks, 0);
        let nb_res = parse_json_u64(&sp.n_blocks, 0);
        let kb_res = parse_json_u64(&sp.k_blocks, 0);
        let buf_res = parse_json_u64(&sp.l1_buf_bytes, 0);
        let bud_res = parse_json_u64(&sp.l1_budget, 0);
        let a_noc = noc_channel_code(&sp.a_mcast_noc, 0);
        let w_noc = noc_channel_code(&sp.w_mcast_noc, 1);

        let mut plan_bad = false;
        if pr_res.is_err()
            || pc_res.is_err()
            || act_res.is_err()
            || mb_res.is_err()
            || nb_res.is_err()
            || kb_res.is_err()
            || buf_res.is_err()
            || bud_res.is_err()
        {
            plan_bad = true;
            fail!(4, "SUMMA_2D_MALFORMED", format!("SUMMA 2D plan {} has negative or out-of-range fields", label));
        }
        let p_rows = pr_res.unwrap_or(0);
        let p_cols = pc_res.unwrap_or(0);
        let plan_active = act_res.unwrap_or(0);
        let m_blocks = mb_res.unwrap_or(0);
        let n_blocks = nb_res.unwrap_or(0);
        let k_blocks = kb_res.unwrap_or(0);
        let l1_buf = buf_res.unwrap_or(0);
        let l1_budget = bud_res.unwrap_or(0);

        if p_rows == 0 || p_cols == 0 || m_blocks == 0 || n_blocks == 0 || k_blocks == 0 {
            fail!(
                4,
                "SUMMA_2D_INVALID_DIMS",
                format!("SUMMA 2D plan {} requires positive p_rows/p_cols/m_blocks/n_blocks/k_blocks", label),
            );
        }
        let grid_overflow = p_rows
            .checked_mul(p_cols)
            .map_or(true, |g| g > plan_active)
            || plan_active > active_tiles_u64;
        if grid_overflow {
            plan_bad = true;
            fail!(
                4,
                "SUMMA_2D_GRID_OVERFLOW",
                format!(
                    "SUMMA 2D plan {} grid {}x{} exceeds active_tiles={} (schedule active_tiles={})",
                    label, p_rows, p_cols, plan_active, active_tiles_u64
                ),
            );
        }
        if a_noc != COLLECTIVE_CH_NOC0 || w_noc != COLLECTIVE_CH_NOC1 {
            fail!(
                4,
                "BH_SUMMA_NOC_CONFLICT",
                format!("SUMMA 2D plan {} requires Dual-NoC isolation a_mcast_noc=0 and w_mcast_noc=1 (got a={}, w={})", label, a_noc, w_noc),
            );
        }
        if l1_buf > l1_budget {
            fail!(
                4,
                "SUMMA_2D_L1_OVERFLOW",
                format!("SUMMA 2D plan {} double-buffered L1 {} B > budget {} B", label, l1_buf, l1_budget),
            );
        }
        core_summa_plans.push(Summa2DSpec {
            p_rows: if plan_bad { 0 } else { p_rows },
            p_cols,
            active_tiles: plan_active,
            m_blocks,
            n_blocks,
            k_blocks,
            a_mcast_noc: a_noc,
            w_mcast_noc: w_noc,
            l1_buf_bytes: l1_buf,
            l1_budget,
        });
    }

    // Optional M2 Spatial Halo 2D 1-hop partition & L1 budget (top-level or summary.spatial_halos).
    let mut raw_halos: Vec<SpatialHaloJson> = sched.spatial_halos.clone();
    if let Some(arr) = sched.summary.get("spatial_halos").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<SpatialHaloJson>(item.clone()) {
                Ok(parsed) => raw_halos.push(parsed),
                Err(e) => {
                    fail!(4, "SPATIAL_HALO_MALFORMED", format!("Malformed summary.spatial_halos entry: {}", e));
                }
            }
        }
    }
    let mut core_spatial_halos: Vec<SpatialHaloSpec> = Vec::with_capacity(raw_halos.len());
    for (idx, h) in raw_halos.iter().enumerate() {
        let label = if h.layer_name.is_empty() {
            format!("halo_{}", idx)
        } else {
            h.layer_name.clone()
        };
        let hin_res = parse_json_u64(&h.h_in, 0);
        let gr_res = parse_json_u64(&h.grid_rows, 0);
        let ht_res = parse_json_u64(&h.halo_top, 0);
        let hb_res = parse_json_u64(&h.halo_bottom, 0);
        let rb_res = parse_json_u64(&h.row_bytes, 0);
        let bud_res = parse_json_u64(&h.l1_budget, 0);

        let mut halo_bad = false;
        if hin_res.is_err()
            || gr_res.is_err()
            || ht_res.is_err()
            || hb_res.is_err()
            || rb_res.is_err()
            || bud_res.is_err()
        {
            halo_bad = true;
            fail!(4, "SPATIAL_HALO_MALFORMED", format!("SpatialHalo {} has negative or out-of-range fields", label));
        }
        let h_in = hin_res.unwrap_or(0);
        let grid_rows = gr_res.unwrap_or(0);
        let halo_top = ht_res.unwrap_or(0);
        let halo_bottom = hb_res.unwrap_or(0);
        let row_bytes = rb_res.unwrap_or(0);
        let l1_budget = bud_res.unwrap_or(0);

        if grid_rows == 0 || h_in < grid_rows {
            fail!(
                4,
                "SPATIAL_HALO_INVALID_GRID",
                format!("SpatialHalo {} requires grid_rows >= 1 and h_in ({}) >= grid_rows ({})", label, h_in, grid_rows),
            );
        }
        if row_bytes == 0 || (row_bytes % 16) != 0 {
            fail!(
                4,
                "SPATIAL_HALO_ROW_UNALIGNED",
                format!("SpatialHalo {} row_bytes={} must be positive and 16-byte aligned", label, row_bytes),
            );
        }
        if grid_rows >= 1 && h_in >= grid_rows {
            let min_local = h_in / grid_rows;
            let rem = h_in % grid_rows;
            let max_local_opt = if rem == 0 {
                Some(min_local)
            } else {
                min_local.checked_add(1)
            };
            if halo_top > min_local || halo_bottom > min_local {
                fail!(
                    4,
                    "SPATIAL_HALO_EXCEEDS_NEIGHBOR",
                    format!(
                        "SpatialHalo {} halo ({}, {}) exceeds 1-hop min_local_rows={} (h_in={}, grid_rows={})",
                        label, halo_top, halo_bottom, min_local, h_in, grid_rows
                    ),
                );
            }
            let l1_ovf = max_local_opt
                .and_then(|ml| ml.checked_add(halo_top))
                .and_then(|v| v.checked_add(halo_bottom))
                .and_then(|rows| rows.checked_mul(row_bytes))
                .map_or(true, |bytes| bytes > l1_budget);
            if l1_ovf {
                fail!(
                    4,
                    "SPATIAL_HALO_L1_OVERFLOW",
                    format!("SpatialHalo {} padded strip exceeds l1_budget={} B", label, l1_budget),
                );
            }
        }
        core_spatial_halos.push(SpatialHaloSpec {
            h_in,
            grid_rows: if halo_bad { 0 } else { grid_rows },
            halo_top,
            halo_bottom,
            row_bytes,
            l1_budget,
        });
    }

    // Optional M3/M4 BFP2 + Block-16 Hadamard + Physical 16x16 Block-Sparsity specs
    // (top-level or summary.bfp2_sparse_specs).
    let mut raw_bfp2: Vec<Bfp2SparseJson> = sched.bfp2_sparse_specs.clone();
    if let Some(arr) = sched.summary.get("bfp2_sparse_specs").and_then(|v| v.as_array()) {
        for item in arr {
            match serde_json::from_value::<Bfp2SparseJson>(item.clone()) {
                Ok(parsed) => raw_bfp2.push(parsed),
                Err(e) => {
                    fail!(4, "BFP2_SPARSE_MALFORMED", format!("Malformed summary.bfp2_sparse_specs entry: {}", e));
                }
            }
        }
    }
    let mut core_bfp2_sparse_specs: Vec<Bfp2SparseSpec> = Vec::with_capacity(raw_bfp2.len());
    let mut core_sparse_block_plans_owned: Vec<(u64, u64, Vec<u64>)> = Vec::new();
    for (idx, sp) in raw_bfp2.iter().enumerate() {
        let label = if sp.layer_name.is_empty() {
            format!("bfp2_{}", idx)
        } else {
            sp.layer_name.clone()
        };
        let w_fmt = bfp2_weight_fmt_code(&sp.weight_fmt);
        let tot_res = parse_json_u64(&sp.total_blocks, 0);
        let act_res = parse_json_u64(&sp.active_blocks, 0);
        let had_res = parse_json_u64(&sp.hadamard_block_dim, 0);
        let sb_res = parse_json_u64(&sp.strip_bytes, 0);
        let kt_res = parse_json_u64(&sp.k_tiles, 0);

        let mut sp_bad = false;
        if tot_res.is_err()
            || act_res.is_err()
            || had_res.is_err()
            || sb_res.is_err()
            || kt_res.is_err()
        {
            sp_bad = true;
            fail!(4, "BFP2_SPARSE_MALFORMED", format!("Bfp2SparseSpec {} has negative or out-of-range fields", label));
        }
        let total_blocks = tot_res.unwrap_or(0);
        let active_blocks = act_res.unwrap_or(0);
        let hadamard_block_dim = had_res.unwrap_or(0);
        let strip_bytes = sb_res.unwrap_or(0);
        let k_tiles = kt_res.unwrap_or(0);

        if !kernel::bfp2_weight_format_valid(w_fmt) {
            fail!(4, "BH_INVALID_BFP2_FORMAT", format!("Bfp2SparseSpec {} unsupported weight_fmt {:?} (expected BF16=5, BFP8=6, BFP4=7, BFP2=15)", label, sp.weight_fmt));
        }
        if k_tiles < BH_BFP_K_TILE_MULT || (k_tiles % BH_BFP_K_TILE_MULT) != 0 {
            fail!(4, "BH_BFP2_INVALID_K_TILES", format!("Bfp2SparseSpec {} k_tiles={} must be >= 4 and multiple of 4", label, k_tiles));
        }
        if w_fmt == PACK_FMT_BFP2 {
            let exp_opt = k_tiles.checked_mul(BH_BFP2_FACE_BYTES);
            if exp_opt.map_or(true, |exp| strip_bytes != exp) {
                fail!(
                    4,
                    "BH_BFP2_STRIP_BYTES_MISMATCH",
                    format!("Bfp2SparseSpec {} BFP2 strip_bytes={} != k_tiles ({}) * 80", label, strip_bytes, k_tiles),
                );
            }
        } else if strip_bytes == 0 {
            fail!(
                4,
                "BH_BFP2_STRIP_BYTES_MISMATCH",
                format!("Bfp2SparseSpec {} strip_bytes must be > 0", label),
            );
        }
        if hadamard_block_dim != 0 && hadamard_block_dim != BH_HADAMARD_BLOCK_DIM {
            fail!(
                4,
                "BH_HADAMARD_INVALID_DIM",
                format!("Bfp2SparseSpec {} hadamard_block_dim={} must be 0 or 16 (H_16)", label, hadamard_block_dim),
            );
        }
        let mut emitted_oob = false;
        if total_blocks == 0 || active_blocks > total_blocks {
            emitted_oob = true;
            fail!(
                4,
                "BH_SPARSE_BLOCK_OOB",
                format!("Bfp2SparseSpec {} active_blocks={} / total_blocks={} violates 1 <= total and active <= total", label, active_blocks, total_blocks),
            );
        }
        if let Some(ref raw_idxs) = sp.block_indices {
            let mut parsed_idxs: Vec<u64> = Vec::with_capacity(raw_idxs.len());
            let mut idx_malformed = false;
            for rv in raw_idxs {
                if rv.is_null() {
                    idx_malformed = true;
                } else {
                    match parse_json_u64(rv, 0) {
                        Ok(v) => parsed_idxs.push(v),
                        Err(_) => idx_malformed = true,
                    }
                }
            }
            if idx_malformed {
                fail!(4, "BFP2_SPARSE_MALFORMED", format!("Bfp2SparseSpec {} block_indices contains null or negative values", label));
            } else {
                if (parsed_idxs.len() as u64) != active_blocks {
                    fail!(
                        4,
                        "BH_SPARSE_BLOCK_INDEX_LEN_MISMATCH",
                        format!("Bfp2SparseSpec {} block_indices len={} != active_blocks={}", label, parsed_idxs.len(), active_blocks),
                    );
                }
                let mut oob_hit = false;
                let mut order_hit = false;
                for i in 0..parsed_idxs.len() {
                    if parsed_idxs[i] >= total_blocks {
                        oob_hit = true;
                    }
                    if i > 0 && parsed_idxs[i - 1] >= parsed_idxs[i] {
                        order_hit = true;
                    }
                }
                if oob_hit && !emitted_oob {
                    fail!(
                        4,
                        "BH_SPARSE_BLOCK_OOB",
                        format!("Bfp2SparseSpec {} block_indices contains index >= total_blocks={}", label, total_blocks),
                    );
                }
                if order_hit {
                    fail!(
                        4,
                        "BH_SPARSE_BLOCK_INDICES_UNSORTED_OR_DUP",
                        format!("Bfp2SparseSpec {} block_indices must be strictly increasing (sorted and unique)", label),
                    );
                }
            }
            core_sparse_block_plans_owned.push((
                if idx_malformed { 0 } else { total_blocks },
                active_blocks,
                parsed_idxs,
            ));
        }
        core_bfp2_sparse_specs.push(Bfp2SparseSpec {
            weight_fmt: if sp_bad { 255 } else { w_fmt },
            total_blocks,
            active_blocks,
            hadamard_block_dim,
            strip_bytes,
            k_tiles,
        });
    }

    if violations.len() == l4_v_before {
        passed.push("L4_TENSOR_SEMANTIC_EQUIVALENCE".to_string());
    }

    // Double-check against the Kani+Verus-proved v0.5 core decision kernel.
    let core_shard_refs: Vec<(u64, &[ShardSpan])> = core_shard_plans_owned
        .iter()
        .map(|(exp, vec)| (*exp, vec.as_slice()))
        .collect();
    let core_sparse_block_refs: Vec<(u64, u64, &[u64])> = core_sparse_block_plans_owned
        .iter()
        .map(|(tot, act, vec)| (*tot, *act, vec.as_slice()))
        .collect();
    let core_ok = kernel::verify_core_schedule_v5(
        &core_spec,
        &core_frame,
        sched.batch_size.max(0) as u64,
        active_tiles_u64,
        &core_regions,
        &core_stage_caps,
        &core_static_loops,
        &core_nocs,
        &core_triscs,
        &core_triscs_v2,
        &core_overlays,
        &core_overlays_v2,
        &core_tier3_activations,
        &core_tier3_row_stripes,
        &core_barriers,
        &core_subgrid_barriers,
        core_dag_num_nodes,
        &core_dag_ranks,
        &core_dag_edges,
        &core_summa_plans,
        &core_spatial_halos,
        &core_bfp2_sparse_specs,
        &core_sparse_block_refs,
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
