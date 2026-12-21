# SPDX-License-Identifier: Apache-2.0
"""Stage 3: AT-Turbo Single-Chip Batch=1 Lowest-Latency Optimizer & Scheduler.

Fuses AT-Graph ops into bare-metal tile execution plans:
  [LayerNorm | RMSNorm (affine_folded)] -> Linear(+Bias) -> [GELU | SiLU | ReLU] -> [Residual Add]
Distributes 16-row weight strips across active Tensix tiles, pins hot weights in
L1 SRAM via l1_planner, inserts Blackhole Design (A) global-landed NoC read
barriers, equal-trip 3-TRISC dispatches, and monotonic Kahn SyncBarriers, and
produces an AT-Schedule ready for AT-Verify (Stage 4) and AT-Emit (Stage 5).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ir.at_graph import ATGraph, OpNode
from ir.at_schedule import (
    ATSchedule,
    FusedLayerPlan,
    NoCTransfer,
    SyncBarrier,
    TileShard,
    TriscDispatch,
)
from optimizer.l1_planner import (
    align_up,
    build_base_persistent_regions,
    plan_scratch_buffers,
    plan_weights_and_biases,
)
from targets.blackhole_p150.cost_model import estimate_linear_layer
from targets.target_spec import TargetSpec


@dataclass
class _RawFusedGroup:
    source_op_ids: List[str]
    input_tensor: str
    output_tensor: str
    residual_tensor: Optional[str]
    pre_norm: str
    norm_eps: float
    weight_param: str
    bias_param: Optional[str]
    activation: str
    precision_hint: Optional[str]


def _fuse_graph_into_layers(graph: ATGraph) -> List[_RawFusedGroup]:
    """Pattern-match [Norm] -> Linear -> [Act] -> [Residual Add] chains in SSA order."""
    consumers: Dict[str, List[OpNode]] = defaultdict(list)
    for n in graph.nodes:
        for inp in n.inputs:
            consumers[inp].append(n)

    graph_outputs = set(graph.outputs)
    consumed_ids = set()
    groups: List[_RawFusedGroup] = []

    idx = 0
    nodes = graph.nodes
    while idx < len(nodes):
        n = nodes[idx]
        if n.op_id in consumed_ids:
            idx += 1
            continue

        pre_norm = "NONE"
        norm_eps = 1e-5
        source_ids: List[str] = []
        inp_tensor = n.inputs[0]
        cur = n

        # Optional pre-norm (LayerNorm / RMSNorm) folded directly into Linear's input prep.
        if cur.op_type in ("LayerNorm", "RMSNorm"):
            if not cur.attrs.get("affine_folded", False):
                raise ValueError(
                    f"Norm node {cur.op_id} must be folded into downstream Linear before scheduling"
                )
            norm_out = cur.outputs[0]
            norm_cons = consumers.get(norm_out, [])
            if len(norm_cons) != 1 or norm_cons[0].op_type != "Linear":
                raise NotImplementedError(
                    f"Only single-consumer Norm->Linear fusion is supported in v0.1 (node {cur.op_id})"
                )
            pre_norm = "LAYERNORM" if cur.op_type == "LayerNorm" else "RMSNORM"
            norm_eps = float(cur.attrs.get("eps", 1e-5))
            source_ids.append(cur.op_id)
            consumed_ids.add(cur.op_id)
            cur = norm_cons[0]

        if cur.op_type != "Linear":
            raise NotImplementedError(
                f"AT-Turbo v0.1 expects fused [Norm]->Linear->[Act]->[Add] chains; got {cur.op_type} ({cur.op_id})"
            )

        source_ids.append(cur.op_id)
        consumed_ids.add(cur.op_id)
        weight_param = cur.params["weight"]
        bias_param = cur.params.get("bias")
        precision_hint = cur.precision_hint
        out_tensor = cur.outputs[0]

        # Optional fused activation (GELU / SiLU / ReLU).
        activation = "NONE"
        if out_tensor not in graph_outputs:
            cons = consumers.get(out_tensor, [])
            if len(cons) == 1 and cons[0].op_type in ("GELU", "SiLU", "ReLU"):
                act = cons[0]
                activation = act.op_type.upper()
                source_ids.append(act.op_id)
                consumed_ids.add(act.op_id)
                out_tensor = act.outputs[0]

        # Optional fused residual Add.
        residual_tensor: Optional[str] = None
        if out_tensor not in graph_outputs:
            cons = consumers.get(out_tensor, [])
            if len(cons) == 1 and cons[0].op_type == "Add":
                add = cons[0]
                other = add.inputs[1] if add.inputs[0] == out_tensor else add.inputs[0]
                residual_tensor = other
                source_ids.append(add.op_id)
                consumed_ids.add(add.op_id)
                out_tensor = add.outputs[0]

        groups.append(
            _RawFusedGroup(
                source_op_ids=source_ids,
                input_tensor=inp_tensor,
                output_tensor=out_tensor,
                residual_tensor=residual_tensor,
                pre_norm=pre_norm,
                norm_eps=norm_eps,
                weight_param=weight_param,
                bias_param=bias_param,
                activation=activation,
                precision_hint=precision_hint,
            )
        )
        idx += 1

    return groups


def _choose_active_tiles(spec: TargetSpec, max_strips: int, max_tiles_override: Optional[int]) -> int:
    cap = spec.grid.usable_tiles
    if max_tiles_override is not None:
        cap = min(cap, max(1, max_tiles_override))
    return max(1, min(cap, max_strips))


def schedule_graph(
    graph: ATGraph,
    spec: TargetSpec,
    weight_format: Optional[str] = None,
    fidelity: Optional[int] = None,
    max_tiles: Optional[int] = None,
    protect_last_layer_bf16: bool = True,
) -> ATSchedule:
    """Compile an ATGraph into a target-specialized low-latency ATSchedule."""
    graph.validate()
    wfmt_default = weight_format or spec.compute.default_weight_format
    fid_default = fidelity or spec.compute.default_fidelity

    groups = _fuse_graph_into_layers(graph)
    if not groups:
        raise ValueError("Graph contains zero fused layers")

    # Compute logical/padded dimensions per layer.
    layer_dims: List[Tuple[int, int, int, int, int, int, str, int]] = []
    max_strips = 1
    max_act_elems = 0
    max_k_padded = 0
    max_m_padded = 0

    for i, g in enumerate(groups):
        in_shape = graph.tensors[g.input_tensor].shape
        out_shape = graph.tensors[g.output_tensor].shape
        m_log = 1
        for d in in_shape[:-1]:
            m_log *= d
        k_log = in_shape[-1]
        n_log = out_shape[-1]

        m_pad = spec.pad_m(m_log)
        k_pad = spec.pad_k(k_log)
        n_pad = spec.pad_n(n_log)

        # Protect the final output projection head in BF16 (high numerical fidelity for actions/control).
        if g.precision_hint:
            l_fmt = g.precision_hint
        elif protect_last_layer_bf16 and i == len(groups) - 1:
            l_fmt = "BF16"
        else:
            l_fmt = wfmt_default
        l_fid = fid_default

        n_strips = n_pad // spec.compute.tile_dim
        max_strips = max(max_strips, n_strips)
        max_act_elems = max(max_act_elems, m_log * max(k_pad, n_pad))
        max_k_padded = max(max_k_padded, k_pad)
        max_m_padded = max(max_m_padded, m_pad)
        layer_dims.append((m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid))

    active_tiles = _choose_active_tiles(spec, max_strips, max_tiles)

    # Shard each layer's 16-row weight strips evenly across active_tiles.
    per_layer_shards: List[List[Tuple[int, int, int]]] = []  # (tile_idx, strip_start, strip_count)
    weight_reqs: List[Tuple[int, int, int, int]] = []
    max_strips_per_tile_global = 1

    for i, g in enumerate(groups):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid = layer_dims[i]
        n_strips = n_pad // spec.compute.tile_dim
        strip_b = spec.strip_bytes(l_fmt, k_pad)
        shards_raw: List[Tuple[int, int, int]] = []
        base = n_strips // active_tiles
        rem = n_strips % active_tiles
        cursor_s = 0
        max_s = 0
        for t in range(active_tiles):
            cnt = base + (1 if t < rem else 0)
            shards_raw.append((t, cursor_s, cnt))
            cursor_s += cnt
            max_s = max(max_s, cnt)
        max_strips_per_tile_global = max(max_strips_per_tile_global, max_s)
        per_layer_shards.append(shards_raw)

        bias_bytes = (n_pad * 4) if g.bias_param is not None else 0
        reuse_count = int(graph.metadata.get("reuse_steps", 1))
        weight_reqs.append((i, max_s * strip_b, bias_bytes, reuse_count))

    # Static L1 allocation (persistent base + transient scratch + persistent pinned weights & biases).
    base_regions = build_base_persistent_regions(spec)
    scratch = plan_scratch_buffers(
        spec,
        max_act_elems=max_act_elems,
        max_k_padded=max_k_padded,
        max_m_padded=max_m_padded,
        max_strips_per_tile=max_strips_per_tile_global,
        num_steps=len(groups),
    )
    weight_allocs, weight_regions = plan_weights_and_biases(spec, weight_reqs)

    # Track which ping-pong L1 activation buffer holds each SSA tensor.
    tensor_l1_buf: Dict[str, int] = {graph.inputs[0]: scratch.act_a_addr}
    residual_needed = {g.residual_tensor for g in groups if g.residual_tensor is not None}
    residual_saved_buf: Dict[str, int] = {}
    if graph.inputs[0] in residual_needed:
        residual_saved_buf[graph.inputs[0]] = scratch.act_res_addr

    layers: List[FusedLayerPlan] = []
    noc_transfers: List[NoCTransfer] = []
    trisc_dispatches: List[TriscDispatch] = []
    barriers: List[SyncBarrier] = []
    all_tiles_list = list(range(active_tiles))
    prev_barrier_id: Optional[str] = None
    seq_counter = 0

    total_compute_cyc = 0.0
    total_dram_cyc = 0.0
    total_noc_cyc = 0.0
    total_epilogue_cyc = 0.0
    total_cyc = 0.0

    for i, g in enumerate(groups):
        m_log, m_pad, k_log, k_pad, n_log, n_pad, l_fmt, l_fid = layer_dims[i]
        wa = weight_allocs[i]
        strip_b = spec.strip_bytes(l_fmt, k_pad)

        in_addr = tensor_l1_buf[g.input_tensor]
        out_addr = scratch.act_b_addr if in_addr == scratch.act_a_addr else scratch.act_a_addr
        res_addr = 0
        if g.residual_tensor is not None:
            res_addr = residual_saved_buf.get(g.residual_tensor, tensor_l1_buf[g.residual_tensor])

        save_res_addr = scratch.act_res_addr if g.output_tensor in residual_needed else 0
        if save_res_addr:
            residual_saved_buf[g.output_tensor] = save_res_addr
        tensor_l1_buf[g.output_tensor] = out_addr

        tile_shards: List[TileShard] = []
        max_trips = 0
        for tile_idx, s_start, s_cnt in per_layer_shards[i]:
            p_bytes = align_up(s_cnt * strip_b, spec.memory.l1_align_bytes) if (wa.l1_pinned and s_cnt > 0) else 0
            d_bytes = align_up(max(s_cnt * strip_b, spec.memory.dram_min_req_bytes), spec.memory.dram_align_bytes) if (not wa.l1_pinned and s_cnt > 0) else 0
            tile_shards.append(
                TileShard(
                    tile_idx=tile_idx,
                    strip_start=s_start,
                    strip_count=s_cnt,
                    n_start=s_start * spec.compute.tile_dim,
                    n_count=s_cnt * spec.compute.tile_dim,
                    pin_l1_addr=wa.pin_l1_addr if (wa.l1_pinned and s_cnt > 0) else 0,
                    pin_l1_bytes=p_bytes,
                    dram_channel=wa.dram_channel,
                    dram_offset=wa.dram_offset + tile_idx * d_bytes,
                    dram_bytes=d_bytes,
                )
            )
            max_trips = max(max_trips, s_cnt)

        # If weights are DRAM-streamed, emit explicit Design (A) GLOBAL_LANDED NoC0 read transfer.
        if not wa.l1_pinned:
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"l{i}_dram_w_read",
                    step_idx=i,
                    direction="READ",
                    noc_id=spec.noc.read_noc,
                    src_space="DRAM",
                    dst_space="L1",
                    addr=scratch.x_tiled_addr,
                    size_bytes=max(wa.dram_bytes, spec.memory.dram_min_req_bytes),
                    guard_kind="GLOBAL_LANDED",
                    bounded_wait=True,
                    used_after=True,
                )
            )

        # Emit equal-trip 3-TRISC dispatch for STRIP_MM (all 3 TRISCs execute identical strip iterations).
        trisc_dispatches.append(
            TriscDispatch(
                step_idx=i,
                kernel_kind="STRIP_MM",
                trisc0_trips=max_trips,
                trisc1_trips=max_trips,
                trisc2_trips=max_trips,
                cb_producers={
                    "cb_src_a_w": "TRISC0",
                    "cb_src_b_x": "TRISC0",
                    "cb_dst_acc": "TRISC1",
                    "cb_out_l1": "TRISC2",
                },
                bounded_wait=True,
            )
        )

        # Multi-tile gather to tile 0 + broadcast of next layer activation across tiles.
        if active_tiles > 1:
            out_bytes_l1 = align_up(m_log * n_pad * 4, spec.memory.l1_align_bytes)
            noc_transfers.append(
                NoCTransfer(
                    transfer_id=f"l{i}_gather_write",
                    step_idx=i,
                    direction="WRITE",
                    noc_id=spec.noc.write_noc,
                    src_space="L1",
                    dst_space="L1",
                    addr=out_addr,
                    size_bytes=out_bytes_l1,
                    guard_kind="WR_ACK",
                    bounded_wait=True,
                    used_after=True,
                )
            )
            seq_counter += 1
            b_gather = f"barrier_l{i}_gather"
            barriers.append(
                SyncBarrier(
                    barrier_id=b_gather,
                    step_idx=i,
                    seq_id=seq_counter,
                    participating_tiles=list(all_tiles_list),
                    depends_on_barriers=[prev_barrier_id] if prev_barrier_id else [],
                    bounded_wait=True,
                )
            )
            prev_barrier_id = b_gather

            # Broadcast gathered output from root tile 0 to all active tiles for the next layer.
            if i + 1 < len(groups):
                noc_transfers.append(
                    NoCTransfer(
                        transfer_id=f"l{i}_bcast_mcast",
                        step_idx=i,
                        direction="MCAST",
                        noc_id=spec.noc.read_noc,
                        src_space="L1",
                        dst_space="L1",
                        addr=out_addr,
                        size_bytes=out_bytes_l1,
                        guard_kind="WR_ACK",
                        linked_mcast=False,
                        acked_mcast=True,
                        bounded_wait=True,
                        used_after=True,
                    )
                )
                seq_counter += 1
                b_bcast = f"barrier_l{i}_bcast"
                barriers.append(
                    SyncBarrier(
                        barrier_id=b_bcast,
                        step_idx=i,
                        seq_id=seq_counter,
                        participating_tiles=list(all_tiles_list),
                        depends_on_barriers=[prev_barrier_id],
                        bounded_wait=True,
                    )
                )
                prev_barrier_id = b_bcast

        cost = estimate_linear_layer(
            spec=spec,
            m_rows=m_log,
            k_padded=k_pad,
            n_padded=n_pad,
            active_tiles=active_tiles,
            weight_format=l_fmt,
            fidelity=l_fid,
            l1_pinned=wa.l1_pinned,
            has_activation=(g.activation != "NONE"),
            has_residual=(g.residual_tensor is not None),
            has_pre_norm=(g.pre_norm != "NONE"),
        )
        total_compute_cyc += cost.compute_cycles
        total_dram_cyc += cost.dram_cycles
        total_noc_cyc += cost.noc_cycles
        total_epilogue_cyc += cost.epilogue_cycles
        total_cyc += cost.total_cycles

        template = (
            "L1_PINNED_STRIP_GEMM"
            if wa.l1_pinned
            else "DRAM_STREAMED_STRIP_GEMM"
        )
        layers.append(
            FusedLayerPlan(
                step_idx=i,
                name=f"layer_{i:02d}_{g.activation.lower()}",
                source_op_ids=g.source_op_ids,
                kernel_template=template,
                input_tensor=g.input_tensor,
                output_tensor=g.output_tensor,
                residual_tensor=g.residual_tensor,
                m_logical=m_log,
                m_padded=m_pad,
                k_logical=k_log,
                k_padded=k_pad,
                n_logical=n_log,
                n_padded=n_pad,
                weight_param=g.weight_param,
                bias_param=g.bias_param,
                weight_format=l_fmt,
                fidelity=l_fid,
                pre_norm=g.pre_norm,
                norm_eps=g.norm_eps,
                activation=g.activation,
                l1_pinned=wa.l1_pinned,
                input_l1_addr=in_addr,
                output_l1_addr=out_addr,
                residual_l1_addr=res_addr,
                save_residual_l1_addr=save_res_addr,
                bias_l1_addr=wa.bias_l1_addr,
                bias_l1_bytes=wa.bias_l1_bytes,
                shards=tile_shards,
                predicted_cycles=cost.total_cycles,
            )
        )

    pinned_layers = sum(1 for lyr in layers if lyr.l1_pinned)
    summary = {
        "num_fused_layers": len(layers),
        "active_tiles": active_tiles,
        "l1_pinned_layers": pinned_layers,
        "l1_pin_ratio": pinned_layers / len(layers),
        "predicted_total_cycles": round(total_cyc, 1),
        "predicted_latency_us": round(spec.cycles_to_us(total_cyc), 2),
        "predicted_compute_cycles": round(total_compute_cyc, 1),
        "predicted_dram_cycles": round(total_dram_cyc, 1),
        "predicted_noc_cycles": round(total_noc_cyc, 1),
        "predicted_epilogue_cycles": round(total_epilogue_cyc, 1),
        "l1_used_bytes_per_tile": sum(r.size for r in base_regions + scratch.regions + weight_regions),
        "l1_capacity_bytes_per_tile": spec.memory.l1_bytes_per_tile,
    }

    return ATSchedule(
        model_name=graph.model_name,
        target_id=spec.target_id,
        batch_size=graph.batch_size,
        active_tiles=active_tiles,
        input_tensor=graph.inputs[0],
        output_tensor=graph.outputs[0],
        input_logical_shape=list(graph.tensors[graph.inputs[0]].shape),
        output_logical_shape=list(graph.tensors[graph.outputs[0]].shape),
        l1_regions=base_regions + scratch.regions + weight_regions,
        layers=layers,
        noc_transfers=noc_transfers,
        trisc_dispatches=trisc_dispatches,
        overlay_loads=[],
        barriers=barriers,
        summary=summary,
    )
