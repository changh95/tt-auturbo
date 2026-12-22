# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Milestone M1 (v0.2): ParamStore, ATGraphV2 regions, loop_opt, and partitioner."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

from frontend.fold_fp32 import eval_at_graph_fp32
from frontend.loop_opt import fold_loop_step_conditioning, hoist_loop_invariants
from frontend.partition_host_device import (
    SUPPORTED_DEVICE_OPS,
    V1_DEVICE_OPS,
    partition_at_graph,
    partition_host_device,
)
from ir.at_graph import ATGraph, OpNode, TensorDesc
from ir.param_store import (
    ParamRef,
    ParamStore,
    TransformOp,
    bf16_uint16_to_fp32,
    fp32_to_bf16_uint16,
)
from ir.regions import (
    ATGraphV2,
    IOSpec,
    SlotCapability,
    StageContract,
    StageRegion,
    StateSlot,
    StaticLoopOp,
)


def _write_safetensors(
    path: Path,
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Dict[str, str] | None = None,
) -> None:
    """Write a compliant binary .safetensors file using pure Python struct/json."""
    header: Dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype_tag, shape, raw_bytes) in tensors.items():
        start = len(payload)
        payload.extend(raw_bytes)
        end = len(payload)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload)


# =============================================================================
# 1. ParamStore Tests
# =============================================================================


def test_param_store_from_dict_and_streaming() -> None:
    """ParamStore.from_dict tracks metadata accurately and streams via materialize_iter."""
    w0 = np.arange(24, dtype=np.float32).reshape(4, 6)
    w1 = np.linspace(-1.0, 1.0, 12, dtype=np.float16).reshape(3, 4)
    store = ParamStore.from_dict({"w0": w0, "w1": w1})

    assert len(store) == 2
    assert store.contains("w0")
    assert "w1" in store
    assert not store.contains("missing")
    assert store.keys() == ["w0", "w1"]
    assert store.ref("w0").nbytes == 24 * 4
    assert store.ref("w1").nbytes == 12 * 2
    assert store.total_bytes() == 24 * 4 + 12 * 2

    streamed = dict(store.materialize_iter(dtype=np.float32))
    assert streamed["w0"].dtype == np.float32
    assert streamed["w1"].dtype == np.float32
    np.testing.assert_allclose(streamed["w0"], w0)
    np.testing.assert_allclose(streamed["w1"], w1.astype(np.float32))


def test_param_store_safetensors_dtypes_and_transforms(tmp_path: Path) -> None:
    """Header-only safetensors indexing supports F32/F16/BF16/I8/U8 and lazy transform chains."""
    rng = np.random.default_rng(42)
    arr_f32 = rng.standard_normal((6, 8)).astype(np.float32)
    arr_f16 = rng.standard_normal((4, 4)).astype(np.float16)
    arr_bf16_src = rng.standard_normal((5, 6)).astype(np.float32)
    arr_bf16_u16 = fp32_to_bf16_uint16(arr_bf16_src)
    arr_bf16_expected = bf16_uint16_to_fp32(arr_bf16_u16)
    arr_i8 = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
    arr_u8 = np.array([0, 1, 127, 255], dtype=np.uint8)

    st_path = tmp_path / "weights.safetensors"
    _write_safetensors(
        st_path,
        {
            "lin.weight": ("F32", arr_f32.shape, arr_f32.astype("<f4").tobytes()),
            "proj.weight": ("F16", arr_f16.shape, arr_f16.astype("<f2").tobytes()),
            "attn.weight": ("BF16", arr_bf16_src.shape, arr_bf16_u16.astype("<u2").tobytes()),
            "quant.weight": ("I8", arr_i8.shape, arr_i8.tobytes()),
            "mask.u8": ("U8", arr_u8.shape, arr_u8.tobytes()),
        },
        metadata={"format": "pt", "model": "unit_test"},
    )

    store = ParamStore.from_safetensors(st_path)
    assert len(store) == 5
    assert store.metadata["safetensors_metadata"]["model"] == "unit_test"
    # Header-only indexing must not eagerly populate memory cache.
    assert len(store._arrays) == 0

    ref_bf16 = store.ref("attn.weight")
    assert ref_bf16.source_kind == "safetensors"
    assert ref_bf16.dtype == "bf16"
    assert ref_bf16.shape == (5, 6)
    assert ref_bf16.byte_length == 5 * 6 * 2
    assert ref_bf16.nbytes == 60

    np.testing.assert_array_equal(store.materialize("lin.weight"), arr_f32)
    np.testing.assert_array_equal(store.materialize("proj.weight"), arr_f16.astype(np.float32))
    np.testing.assert_array_equal(store.materialize("attn.weight"), arr_bf16_expected)
    np.testing.assert_array_equal(store.materialize("quant.weight", dtype=np.int8), arr_i8)
    np.testing.assert_array_equal(store.materialize("mask.u8", dtype=np.uint8), arr_u8)

    # Lazy transform chain: transpose -> slice -> scale -> cast
    store.add_transform("lin.weight", TransformOp("transpose", {"axes": [1, 0]}))
    store.add_transform("lin.weight", TransformOp("slice", {"axis": 0, "start": 1, "stop": 5}))
    store.add_transform("lin.weight", TransformOp("scale", {"factor": 0.25}))
    store.add_transform("lin.weight", TransformOp("cast", {"dtype": "fp16"}))

    t_ref = store.ref("lin.weight")
    assert t_ref.shape == (4, 6)
    assert t_ref.dtype == "fp16"
    assert t_ref.raw_shape == (6, 8)
    assert t_ref.raw_dtype == "fp32"

    expected = ((arr_f32.T[1:5, :].astype(np.float64) * 0.25).astype(np.float32)).astype(np.float16)
    got_fp16 = store.materialize("lin.weight", dtype=np.float16)
    assert got_fp16.dtype == np.float16
    np.testing.assert_array_equal(got_fp16, expected)

    # Derived concat + pad + reshape
    store.register_derived(
        name="merged_proj",
        base_names=["proj.weight", "proj.weight"],
        transforms=[
            TransformOp("concat", {"axis": 0}),
            TransformOp("pad", {"pad_width": [[0, 0], [0, 2]], "value": 0.0}),
            TransformOp("reshape", {"shape": [1, 8, 6]}),
        ],
        shape=(1, 8, 6),
        dtype="fp32",
    )
    merged = store.materialize("merged_proj", dtype=np.float32)
    expected_merged = np.pad(
        np.concatenate([arr_f16.astype(np.float32), arr_f16.astype(np.float32)], axis=0),
        ((0, 0), (0, 2)),
        constant_values=0.0,
    ).reshape(1, 8, 6)
    np.testing.assert_array_equal(merged, expected_merged)

    # JSON manifest roundtrip keeps safetensors parameters materializable without embedding bytes.
    manifest_json = json.dumps(store.to_manifest())
    assert len(manifest_json) < 4096
    reloaded = ParamStore.from_manifest(json.loads(manifest_json))
    assert reloaded.keys() == store.keys()
    np.testing.assert_array_equal(reloaded.materialize("lin.weight", dtype=np.float16), expected)
    np.testing.assert_array_equal(reloaded.materialize("attn.weight"), arr_bf16_expected)
    np.testing.assert_array_equal(reloaded.materialize("merged_proj"), expected_merged)

    # ParamRef direct dict roundtrip
    ref_rt = ParamRef.from_dict(t_ref.to_dict())
    assert ref_rt.to_dict() == t_ref.to_dict()


def test_param_store_sharded_safetensors(tmp_path: Path) -> None:
    """from_safetensors indexes multi-file sharded checkpoints and .index.json manifests."""
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    b_src = np.linspace(-2.0, 2.0, 12, dtype=np.float32).reshape(3, 4)
    b_u16 = fp32_to_bf16_uint16(b_src)

    shard0 = tmp_path / "model-00001-of-00002.safetensors"
    shard1 = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors(shard0, {"layer0.w": ("F32", a.shape, a.astype("<f4").tobytes())})
    _write_safetensors(shard1, {"layer1.w": ("BF16", b_src.shape, b_u16.astype("<u2").tobytes())})

    store = ParamStore.from_safetensors([shard0, shard1])
    assert store.keys() == ["layer0.w", "layer1.w"]
    np.testing.assert_array_equal(store.materialize("layer0.w"), a)
    np.testing.assert_array_equal(store.materialize("layer1.w"), bf16_uint16_to_fp32(b_u16))

    # Index JSON loading
    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "metadata": {"total_size": a.nbytes + b_u16.nbytes},
                "weight_map": {
                    "layer0.w": shard0.name,
                    "layer1.w": shard1.name,
                },
            }
        ),
        encoding="utf-8",
    )
    store_idx = ParamStore.from_safetensors(idx_path)
    assert set(store_idx.keys()) == {"layer0.w", "layer1.w"}
    np.testing.assert_array_equal(store_idx.materialize("layer1.w"), bf16_uint16_to_fp32(b_u16))


def test_param_store_from_torch_module() -> None:
    """from_torch_module registers FP32 and BF16 state_dict entries lazily."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _MixedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_fp32 = nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
            self.w_bf16 = nn.Parameter(torch.randn(8, 4, dtype=torch.bfloat16))
            self.register_buffer("scale", torch.tensor([0.5, 1.5], dtype=torch.float16))

    torch.manual_seed(7)
    mod = _MixedMod()
    store = ParamStore.from_torch_module(mod)

    assert set(store.keys()) == {"w_fp32", "w_bf16", "scale"}
    assert store.ref("w_bf16").dtype == "bf16"
    assert store.ref("w_bf16").source_kind == "lazy_fn"
    assert len(store._arrays) == 0

    np.testing.assert_allclose(store.materialize("w_fp32"), mod.w_fp32.detach().numpy())
    np.testing.assert_allclose(store.materialize("w_bf16"), mod.w_bf16.detach().float().numpy())
    np.testing.assert_allclose(store.materialize("scale"), mod.scale.detach().float().numpy())


# =============================================================================
# 2. ATGraphV2 & Regions Tests
# =============================================================================


def _build_simple_v1_graph() -> ATGraph:
    return ATGraph(
        model_name="tiny_mlp",
        batch_size=1,
        inputs=["x"],
        outputs=["y"],
        tensors={
            "x": TensorDesc("x", [1, 16, 32], "FP32"),
            "h": TensorDesc("h", [1, 16, 32], "FP32"),
            "y": TensorDesc("y", [1, 16, 32], "FP32"),
        },
        nodes=[
            OpNode("n0", "Linear", ["x"], ["h"], params={"weight": "w0"}),
            OpNode("n1", "SiLU", ["h"], ["y"]),
        ],
    )


def _build_vla_graph_v2() -> Tuple[ATGraphV2, ParamStore]:
    """Construct Vision -> Prefix (KV StateSlot) -> 10-step StaticLoopOp Action Expert."""
    store = ParamStore.from_dict(
        {
            "vis.w": np.zeros((32, 32), dtype=np.float32),
            "pref.w": np.zeros((32, 32), dtype=np.float32),
            "exp.w": np.zeros((32, 32), dtype=np.float32),
            "step_emb_table": np.zeros((10, 1, 8, 32), dtype=np.float32),
        }
    )

    vis_g = ATGraph(
        model_name="vision",
        batch_size=1,
        inputs=["img"],
        outputs=["vis_tok"],
        tensors={
            "img": TensorDesc("img", [1, 16, 32]),
            "vis_tok": TensorDesc("vis_tok", [1, 16, 32]),
        },
        nodes=[OpNode("vis_lin", "Linear", ["img"], ["vis_tok"], params={"weight": "vis.w"})],
    )
    vis_stage = StageRegion(
        region_id="vision",
        name="VisionEncoder",
        graph=vis_g,
        inputs=[IOSpec("img", [1, 16, 32], "fp32")],
        outputs=[IOSpec("vis_tok", [1, 16, 32], "fp32", storage="L1_HANDOFF")],
        state_bindings=[],
        contract=StageContract(stage_id="vision", capabilities=[], l1_scratch_budget_bytes=131072),
        domain="DEVICE",
        execution_order=0,
    )

    pref_g = ATGraph(
        model_name="prefix",
        batch_size=1,
        inputs=["vis_tok"],
        outputs=["pref_out"],
        tensors={
            "vis_tok": TensorDesc("vis_tok", [1, 16, 32]),
            "pref_out": TensorDesc("pref_out", [1, 16, 32]),
        },
        nodes=[OpNode("pref_lin", "Linear", ["vis_tok"], ["pref_out"], params={"weight": "pref.w"})],
    )
    kv_wo = SlotCapability("prefix_kv", "WO", slice_offset_bytes=0, slice_len_bytes=16 * 32 * 2)
    pref_stage = StageRegion(
        region_id="prefix",
        name="VLMPrefix",
        graph=pref_g,
        inputs=[IOSpec("vis_tok", [1, 16, 32], "fp32", storage="L1_HANDOFF")],
        outputs=[IOSpec("pref_out", [1, 16, 32], "fp32", storage="L1_HANDOFF")],
        state_bindings=[kv_wo],
        contract=StageContract(
            stage_id="prefix",
            capabilities=[kv_wo],
            l1_scratch_budget_bytes=262144,
            max_dram_bytes=65536,
        ),
        domain="DEVICE",
        execution_order=1,
    )

    exp_g = ATGraph(
        model_name="expert_step",
        batch_size=1,
        inputs=["action_state", "t_emb"],
        outputs=["action_out"],
        tensors={
            "action_state": TensorDesc("action_state", [1, 8, 32]),
            "t_emb": TensorDesc("t_emb", [1, 8, 32]),
            "cond": TensorDesc("cond", [1, 8, 32]),
            "action_out": TensorDesc("action_out", [1, 8, 32]),
        },
        nodes=[
            OpNode("exp_add", "Add", ["action_state", "t_emb"], ["cond"]),
            OpNode("exp_lin", "Linear", ["cond"], ["action_out"], params={"weight": "exp.w"}),
        ],
    )
    kv_ro = SlotCapability("prefix_kv", "RO")
    act_pp = SlotCapability("action_state", "PING_PONG")
    exp_body = StageRegion(
        region_id="expert_body",
        name="ActionExpertBody",
        graph=exp_g,
        inputs=[
            IOSpec("action_state", [1, 8, 32], "fp32", storage="L1_HANDOFF"),
            IOSpec("t_emb", [1, 8, 32], "fp32", storage="L1_HANDOFF"),
        ],
        outputs=[IOSpec("action_out", [1, 8, 32], "fp32", storage="L1_SCRATCH")],
        state_bindings=[kv_ro, act_pp],
        contract=StageContract(
            stage_id="expert_body",
            capabilities=[kv_ro, act_pp],
            l1_scratch_budget_bytes=196608,
        ),
        domain="DEVICE",
        execution_order=2,
    )
    exp_loop = StaticLoopOp(
        loop_id="denoise_loop",
        name="Denoise10",
        trip_count=10,
        body=exp_body,
        carried_slots=["action_state"],
        step_input_tensors={"t_emb": "step_emb_table"},
        step_stride_bytes=8 * 32 * 4,
        ping_pong_slots=["action_state"],
        unroll_hint="DOUBLE_BUFFER",
    )

    slots = {
        "prefix_kv": StateSlot("prefix_kv", [1, 16, 32], dtype="bf16", storage="L1_HANDOFF"),
        "action_state": StateSlot(
            "action_state", [1, 8, 32], dtype="fp32", storage="L1_HANDOFF", ping_pong=True
        ),
    }

    graph_v2 = ATGraphV2(
        model_name="pi05_mini",
        inputs=[IOSpec("img", [1, 16, 32], "fp32")],
        outputs=[IOSpec("action_out", [1, 8, 32], "fp32")],
        state_slots=slots,
        regions=[vis_stage, pref_stage, exp_loop],
        param_store=store,
    )
    return graph_v2, store


def test_atgraph_v2_from_v1_lossless_wrap() -> None:
    """ATGraphV2.from_v1 wraps a v0.1 ATGraph losslessly into a 1-stage graph."""
    v1 = _build_simple_v1_graph()
    store = ParamStore.from_dict({"w0": np.zeros((32, 32), dtype=np.float32)})
    v2 = ATGraphV2.from_v1(v1, param_store=store)

    assert v2.validate() == []
    assert len(v2.regions) == 1
    stage = v2.regions[0]
    assert isinstance(stage, StageRegion)
    assert stage.graph.to_dict() == v1.to_dict()
    assert stage.domain == "DEVICE"

    s = v2.summary()
    assert s["total_stages"] == 1
    assert s["loop_count"] == 0
    assert s["total_static_ops"] == 2
    assert s["state_slot_bytes"] == 0
    assert s["param_store_bytes"] == 32 * 32 * 4


def test_atgraph_v2_multistage_vla_contracts_and_json_roundtrip(tmp_path: Path) -> None:
    """Multi-stage VLA graph validates cleanly, emits verifier dicts, and roundtrips JSON."""
    v2, store = _build_vla_graph_v2()
    assert v2.validate() == []

    # Auto-computed StateSlot capacities (ping_pong doubles storage footprint).
    assert v2.state_slots["prefix_kv"].capacity_bytes == 16 * 32 * 2
    assert v2.state_slots["action_state"].capacity_bytes == 2 * (8 * 32 * 4)

    # StageContract and StaticLoopOp verifier JSON dicts.
    pref_stage = v2.regions[1]
    assert isinstance(pref_stage, StageRegion)
    assert pref_stage.contract is not None
    c_dict = pref_stage.contract.to_verifier_dict()
    assert c_dict["stage_id"] == "prefix"
    assert c_dict["l1_scratch_budget_bytes"] == 262144
    assert c_dict["capabilities"][0]["cap_name"] == "CAP_WO"
    assert c_dict["capabilities"][0]["cap_code"] == 2

    exp_loop = v2.regions[2]
    assert isinstance(exp_loop, StaticLoopOp)
    l_dict = exp_loop.to_verifier_dict()
    assert l_dict["loop_id"] == "denoise_loop"
    assert l_dict["trip_count"] == 10
    assert l_dict["inductive_invariants"]["static_trip_count"] is True
    assert l_dict["inductive_invariants"]["ping_pong_double_buffered"] is True
    assert l_dict["body_contract"]["stage_id"] == "expert_body"

    # Summary checks.
    summary = v2.summary()
    assert summary["total_stages"] == 3
    assert summary["loop_count"] == 1
    assert summary["total_static_ops"] == 4
    assert summary["total_unrolled_ops"] == 1 + 1 + 10 * 2
    assert summary["state_slot_bytes"] == (16 * 32 * 2) + 2 * (8 * 32 * 4)
    assert summary["param_store_bytes"] == store.total_bytes()

    # JSON roundtrip via save/load and to_dict/from_dict.
    out_file = tmp_path / "vla_v2.json"
    v2.save(out_file)
    reloaded = ATGraphV2.load(out_file)
    assert reloaded.to_dict() == v2.to_dict()
    assert reloaded.validate() == []
    assert reloaded.param_store is not None
    assert reloaded.param_store.keys() == store.keys()


def test_atgraph_v2_validation_failures() -> None:
    """ATGraphV2.validate catches missing state slots, bad trip counts, empty regions, and SSA bugs."""
    # Missing state slot in binding & carried_slots
    v2_missing_slot, _ = _build_vla_graph_v2()
    del v2_missing_slot.state_slots["prefix_kv"]
    errs = v2_missing_slot.validate()
    assert any("prefix_kv" in e for e in errs)

    # Non-positive trip_count
    v2_bad_trip, _ = _build_vla_graph_v2()
    loop = v2_bad_trip.regions[2]
    assert isinstance(loop, StaticLoopOp)
    loop.trip_count = 0
    errs = v2_bad_trip.validate()
    assert any("trip_count must be > 0" in e for e in errs)

    # Invalid capability
    v2_bad_cap, _ = _build_vla_graph_v2()
    pref = v2_bad_cap.regions[1]
    assert isinstance(pref, StageRegion)
    pref.state_bindings[0].cap = "READ_WRITE_INVALID"
    errs = v2_bad_cap.validate()
    assert any("Invalid capability" in e for e in errs)

    # Empty stage region
    v2_empty = ATGraphV2.from_v1(_build_simple_v1_graph())
    assert isinstance(v2_empty.regions[0], StageRegion)
    v2_empty.regions[0].graph.nodes = []
    errs = v2_empty.validate()
    assert any("non-empty" in e for e in errs)

    # Broken cross-stage SSA dependency
    v2_bad_ssa, _ = _build_vla_graph_v2()
    pref2 = v2_bad_ssa.regions[1]
    assert isinstance(pref2, StageRegion)
    pref2.inputs = [IOSpec("never_produced", [1, 16, 32])]
    errs = v2_bad_ssa.validate()
    assert any("never_produced" in e for e in errs)


# =============================================================================
# 3. Loop Optimization Tests (LICM + Step Conditioning Table Folding)
# =============================================================================


def _build_denoising_loop_for_licm() -> StaticLoopOp:
    """10-step denoising loop with 3 invariant cross-attn projections and 4 variant ops."""
    body_graph = ATGraph(
        model_name="denoise_step",
        batch_size=1,
        inputs=["prefix_hidden", "x_t", "t_emb"],
        outputs=["x_next"],
        tensors={
            "prefix_hidden": TensorDesc("prefix_hidden", [1, 8, 16]),
            "x_t": TensorDesc("x_t", [1, 8, 16]),
            "t_emb": TensorDesc("t_emb", [1, 8, 16]),
            "k_proj": TensorDesc("k_proj", [1, 8, 16]),
            "v_proj": TensorDesc("v_proj", [1, 8, 16]),
            "k_norm": TensorDesc("k_norm", [1, 8, 16]),
            "q_proj": TensorDesc("q_proj", [1, 8, 16]),
            "q_cond": TensorDesc("q_cond", [1, 8, 16]),
            "attn_out": TensorDesc("attn_out", [1, 8, 16]),
            "x_next": TensorDesc("x_next", [1, 8, 16]),
        },
        nodes=[
            OpNode("op_k", "Linear", ["prefix_hidden"], ["k_proj"], params={"weight": "wk"}),
            OpNode("op_v", "Linear", ["prefix_hidden"], ["v_proj"], params={"weight": "wv"}),
            OpNode("op_knorm", "RMSNorm", ["k_proj"], ["k_norm"], attrs={"eps": 1e-5, "affine_folded": True}),
            OpNode("op_q", "Linear", ["x_t"], ["q_proj"], params={"weight": "wq"}),
            OpNode("op_cond", "Add", ["q_proj", "t_emb"], ["q_cond"]),
            OpNode(
                "op_attn",
                "ScaledDotProductAttn",
                ["q_cond", "k_norm", "v_proj"],
                ["attn_out"],
                attrs={"num_q_heads": 2, "num_kv_heads": 2, "head_dim": 8, "causal": False},
            ),
            OpNode("op_out", "Linear", ["attn_out"], ["x_next"], params={"weight": "wo"}),
        ],
    )
    body = StageRegion(
        region_id="denoise_body",
        name="DenoiseBody",
        graph=body_graph,
        inputs=[
            IOSpec("prefix_hidden", [1, 8, 16], "fp32", storage="L1_HANDOFF"),
            IOSpec("x_t", [1, 8, 16], "fp32", storage="L1_HANDOFF"),
            IOSpec("t_emb", [1, 8, 16], "fp32", storage="L1_HANDOFF"),
        ],
        outputs=[IOSpec("x_next", [1, 8, 16], "fp32", storage="L1_HANDOFF")],
        state_bindings=[SlotCapability("x_t", "PING_PONG")],
        domain="DEVICE",
        execution_order=0,
    )
    return StaticLoopOp(
        loop_id="denoise10",
        name="DenoiseLoop10",
        trip_count=10,
        body=body,
        carried_slots=["x_t"],
        step_input_tensors={"t_emb": "step_table"},
        step_stride_bytes=8 * 16 * 4,
        ping_pong_slots=["x_t"],
    )


def test_hoist_loop_invariants_licm_and_numerical_equivalence() -> None:
    """LICM hoists K/V/Norm out of a 10-step loop, preserves SSA, and matches unoptimized math."""
    loop = _build_denoising_loop_for_licm()
    result = hoist_loop_invariants(loop, invariant_tensors={"prefix_hidden"})

    assert result.pre_loop_stage is not None
    assert result.hoisted_op_ids == ["op_k", "op_v", "op_knorm"]
    assert len(result.pre_loop_stage.graph.nodes) == 3
    assert len(result.optimized_loop.body.graph.nodes) == 4
    assert [n.op_id for n in result.optimized_loop.body.graph.nodes] == [
        "op_q",
        "op_cond",
        "op_attn",
        "op_out",
    ]

    # Pre-loop exports only the hoisted values consumed inside the loop (k_norm, v_proj).
    assert result.pre_loop_stage.graph.outputs == ["v_proj", "k_norm"]
    assert "prefix_hidden" not in result.optimized_loop.body.graph.inputs
    assert set(result.optimized_loop.body.graph.inputs) == {"x_t", "t_emb", "v_proj", "k_norm"}

    # Inner ATGraphs and composed ATGraphV2 validate with zero errors.
    result.pre_loop_stage.graph.validate()
    result.optimized_loop.body.graph.validate()

    composed = ATGraphV2(
        model_name="licm_vla",
        inputs=[IOSpec("prefix_hidden", [1, 8, 16], "fp32")],
        outputs=[IOSpec("x_next", [1, 8, 16], "fp32")],
        state_slots={"x_t": StateSlot("x_t", [1, 8, 16], dtype="fp32", ping_pong=True)},
        regions=[result.pre_loop_stage, result.optimized_loop],
    )
    assert composed.validate() == []

    # Bit-exact FP32 equivalence across 10 denoising steps.
    rng = np.random.default_rng(123)
    params = {
        "wk": rng.standard_normal((16, 16)).astype(np.float32) * 0.2,
        "wv": rng.standard_normal((16, 16)).astype(np.float32) * 0.2,
        "wq": rng.standard_normal((16, 16)).astype(np.float32) * 0.2,
        "wo": rng.standard_normal((16, 16)).astype(np.float32) * 0.2,
    }
    prefix = rng.standard_normal((1, 8, 16)).astype(np.float32)
    x0 = rng.standard_normal((1, 8, 16)).astype(np.float32)
    t_steps = [rng.standard_normal((1, 8, 16)).astype(np.float32) for _ in range(10)]

    # Reference unoptimized 10 steps
    x_ref = x0.copy()
    for s in range(10):
        x_ref = eval_at_graph_fp32(
            loop.body.graph,
            params,
            {"prefix_hidden": prefix, "x_t": x_ref, "t_emb": t_steps[s]},
        )["x_next"]

    # Optimized: 1 pre_loop_stage + 10 body steps
    hoisted_vals = eval_at_graph_fp32(
        result.pre_loop_stage.graph,
        params,
        {"prefix_hidden": prefix},
    )
    x_opt = x0.copy()
    for s in range(10):
        x_opt = eval_at_graph_fp32(
            result.optimized_loop.body.graph,
            params,
            {
                "x_t": x_opt,
                "t_emb": t_steps[s],
                "k_norm": hoisted_vals["k_norm"],
                "v_proj": hoisted_vals["v_proj"],
            },
        )["x_next"]

    np.testing.assert_array_equal(x_opt, x_ref)


def test_hoist_loop_invariants_respects_side_effects() -> None:
    """Side-effecting ops or carried-slot writes are never hoisted."""
    loop = _build_denoising_loop_for_licm()
    loop.body.graph.nodes[0].attrs["side_effect"] = True
    result = hoist_loop_invariants(loop, invariant_tensors={"prefix_hidden"})

    # op_k has side_effect -> op_k and downstream op_knorm must remain; only op_v hoists.
    assert result.hoisted_op_ids == ["op_v"]
    assert result.pre_loop_stage is not None
    assert [n.op_id for n in result.pre_loop_stage.graph.nodes] == ["op_v"]
    assert "op_k" in [n.op_id for n in result.optimized_loop.body.graph.nodes]
    assert "op_knorm" in [n.op_id for n in result.optimized_loop.body.graph.nodes]


def test_fold_loop_step_conditioning_table() -> None:
    """fold_loop_step_conditioning precomputes an exact [10, D] FP32 table in ParamStore."""
    loop = _build_denoising_loop_for_licm()
    loop.step_input_tensors = {}
    loop.step_stride_bytes = 0
    store = ParamStore()
    dim = 64

    def sinusoidal_step_emb(step_idx: int) -> np.ndarray:
        t = float(step_idx) / 10.0
        freqs = np.exp(-np.log(10000.0) * np.arange(dim // 2, dtype=np.float32) / (dim // 2))
        angles = t * freqs
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=0).astype(np.float32)

    folded = fold_loop_step_conditioning(
        loop=loop,
        store=store,
        step_fn=sinusoidal_step_emb,
        table_name="denoise_t_emb_table",
        input_tensor_name="t_emb",
    )

    assert store.contains("denoise_t_emb_table")
    ref = store.ref("denoise_t_emb_table")
    assert ref.shape == (10, dim)
    assert ref.dtype == "fp32"
    assert folded.step_input_tensors["t_emb"] == "denoise_t_emb_table"
    assert folded.step_stride_bytes == dim * 4

    table = store.materialize("denoise_t_emb_table", dtype=np.float32)
    assert table.shape == (10, dim)
    for step_idx in range(10):
        np.testing.assert_array_equal(table[step_idx], sinusoidal_step_emb(step_idx))


# =============================================================================
# 4. Host/Device Partitioner & GapReport Tests
# =============================================================================


def test_partition_clean_host_pre_device_host_post() -> None:
    """Clean HOST_PRE -> DEVICE -> HOST_POST split with exact PCIe byte accounting."""
    tensors = {
        "raw_text": {"shape": [1, 16], "dtype": "INT32"},
        "tok_ids": {"shape": [1, 16], "dtype": "INT32"},
        "norm_emb": {"shape": [1, 16, 64], "dtype": "FP32"},
        "h1": {"shape": [1, 16, 64], "dtype": "FP32"},
        "h2": {"shape": [1, 16, 64], "dtype": "FP32"},
        "attn": {"shape": [1, 16, 64], "dtype": "FP32"},
        "logits": {"shape": [1, 16, 32], "dtype": "FP32"},
        "top_idx": {"shape": [1, 16], "dtype": "INT32"},
        "boxes": {"shape": [1, 8, 4], "dtype": "FP32"},
    }
    nodes = [
        {"op_id": "pre_tok", "op_type": "Tokenize", "inputs": ["raw_text"], "outputs": ["tok_ids"]},
        {"op_id": "pre_norm", "op_type": "Normalize", "inputs": ["tok_ids"], "outputs": ["norm_emb"]},
        {"op_id": "dev_lin", "op_type": "Linear", "inputs": ["norm_emb"], "outputs": ["h1"]},
        {"op_id": "dev_rms", "op_type": "RMSNorm", "inputs": ["h1"], "outputs": ["h2"]},
        {"op_id": "dev_attn", "op_type": "ScaledDotProductAttn", "inputs": ["h2", "h2", "h2"], "outputs": ["attn"]},
        {"op_id": "dev_conv", "op_type": "Conv2d", "inputs": ["attn"], "outputs": ["logits"]},
        {"op_id": "post_argmax", "op_type": "ArgMax", "inputs": ["logits"], "outputs": ["top_idx"]},
        {"op_id": "post_nms", "op_type": "NMS", "inputs": ["logits", "top_idx"], "outputs": ["boxes"]},
    ]

    res = partition_host_device(
        nodes=nodes,
        tensors=tensors,
        inputs=["raw_text"],
        outputs=["boxes"],
        model_name="vla_det",
    )
    rep = res.gap_report
    assert rep.total_ops == 8
    assert rep.host_pre_ops == 2
    assert rep.device_ops == 4
    assert rep.host_post_ops == 2
    assert rep.unsupported_mid_ops == 0
    assert rep.fully_on_device is False

    # Boundary crossing: norm_emb (H2D) and logits (D2H)
    assert rep.pcie_h2d_bytes == 16 * 64 * 4
    assert rep.pcie_d2h_bytes == 16 * 32 * 4

    assert [r.domain for r in res.graph_v2.regions] == ["HOST_PRE", "DEVICE", "HOST_POST"]
    assert res.graph_v2.validate() == []
    assert "PARTITIONED" in rep.summary()


def test_partition_detects_mid_graph_unsupported_op_and_pcie_roundtrip() -> None:
    """Unsupported mid-graph op triggers HOST_FALLBACK gap with exact D2H+H2D byte cost."""
    tensors = {
        "x": {"shape": [1, 8, 32], "dtype": "FP32"},
        "h1": {"shape": [1, 8, 64], "dtype": "FP32"},
        "h2": {"shape": [1, 8, 48], "dtype": "FP32"},
        "y": {"shape": [1, 8, 16], "dtype": "FP32"},
    }
    nodes = [
        {"op_id": "d0", "op_type": "Linear", "inputs": ["x"], "outputs": ["h1"]},
        {"op_id": "mid_gap", "op_type": "CustomDynamicScatter", "inputs": ["h1"], "outputs": ["h2"]},
        {"op_id": "d1", "op_type": "Linear", "inputs": ["h2"], "outputs": ["y"]},
    ]

    res = partition_host_device(
        nodes=nodes,
        tensors=tensors,
        inputs=["x"],
        outputs=["y"],
        model_name="mid_gap_model",
    )
    rep = res.gap_report
    assert rep.total_ops == 3
    assert rep.device_ops == 2
    assert rep.unsupported_mid_ops == 1
    assert rep.fully_on_device is False
    assert len(rep.gaps) == 1

    gap = rep.gaps[0]
    assert gap.op_id == "mid_gap"
    assert gap.op_type == "CustomDynamicScatter"
    assert gap.suggested_domain == "HOST_FALLBACK"
    # Roundtrip caused by mid_gap: h1 (D2H) + h2 (H2D)
    h1_bytes = 8 * 64 * 4
    h2_bytes = 8 * 48 * 4
    x_bytes = 8 * 32 * 4
    y_bytes = 8 * 16 * 4
    assert gap.tensor_bytes == h1_bytes + h2_bytes
    assert rep.pcie_h2d_bytes == x_bytes + h2_bytes
    assert rep.pcie_d2h_bytes == h1_bytes + y_bytes

    assert [r.domain for r in res.graph_v2.regions] == ["DEVICE", "HOST_FALLBACK", "DEVICE"]
    assert res.graph_v2.validate() == []


def test_partition_fully_on_device_and_opset_config() -> None:
    """Fully-on-device graph returns fully_on_device=True; supported_ops selects v0.1 vs v0.4."""
    v1 = _build_simple_v1_graph()
    res = partition_at_graph(v1)
    assert res.gap_report.fully_on_device is True
    assert res.gap_report.gaps == []
    assert res.gap_report.device_ops == 2
    assert res.gap_report.pcie_h2d_bytes == 16 * 32 * 4
    assert res.gap_report.pcie_d2h_bytes == 16 * 32 * 4
    assert len(res.graph_v2.regions) == 1
    assert res.graph_v2.validate() == []

    # Graph using planned v0.4 ops (DepthwiseConv2d, GridSample)
    tensors = {
        "x": {"shape": [1, 16, 32], "dtype": "FP32"},
        "h": {"shape": [1, 16, 32], "dtype": "FP32"},
        "y": {"shape": [1, 16, 32], "dtype": "FP32"},
    }
    nodes = [
        {"op_id": "dw", "op_type": "DepthwiseConv2d", "inputs": ["x"], "outputs": ["h"]},
        {"op_id": "gs", "op_type": "GridSample", "inputs": ["h"], "outputs": ["y"]},
    ]
    res_v4 = partition_host_device(nodes, tensors, ["x"], ["y"], supported_ops=SUPPORTED_DEVICE_OPS)
    assert res_v4.gap_report.fully_on_device is True

    res_v1 = partition_host_device(nodes, tensors, ["x"], ["y"], supported_ops=V1_DEVICE_OPS)
    assert res_v1.gap_report.fully_on_device is False
    assert len(res_v1.gap_report.gaps) == 2


def test_hoist_loop_invariants_auto_inference_and_no_op_case() -> None:
    """LICM infers invariant inputs when invariant_tensors=None and handles all-variant loops."""
    loop = _build_denoising_loop_for_licm()
    auto_res = hoist_loop_invariants(loop)
    assert auto_res.pre_loop_stage is not None
    assert auto_res.hoisted_op_ids == ["op_k", "op_v", "op_knorm"]

    # Running LICM again on the optimized loop (with empty invariant set) hoists nothing.
    second_res = hoist_loop_invariants(auto_res.optimized_loop, invariant_tensors=set())
    assert second_res.pre_loop_stage is None
    assert second_res.hoisted_op_ids == []
    assert len(second_res.optimized_loop.body.graph.nodes) == 4


def test_partition_unsorted_dag_with_skip_across_host_fallback() -> None:
    """Partitioner topologically sorts shuffled nodes and preserves device skip handoffs."""
    tensors = {
        "x": {"shape": [1, 4, 16], "dtype": "FP32"},
        "d0_out": {"shape": [1, 4, 16], "dtype": "FP32"},
        "fb_out": {"shape": [1, 4, 16], "dtype": "FP32"},
        "y": {"shape": [1, 4, 16], "dtype": "FP32"},
    }
    # Deliberately out of topological order; d1 consumes both fb_out (host) and d0_out (device skip).
    shuffled_nodes = [
        {"op_id": "d1", "op_type": "Add", "inputs": ["d0_out", "fb_out"], "outputs": ["y"]},
        {"op_id": "fb", "op_type": "CustomMidOp", "inputs": ["d0_out"], "outputs": ["fb_out"]},
        {"op_id": "d0", "op_type": "Linear", "inputs": ["x"], "outputs": ["d0_out"]},
    ]
    res = partition_host_device(shuffled_nodes, tensors, ["x"], ["y"], model_name="skip_fb")
    assert [r.domain for r in res.graph_v2.regions] == ["DEVICE", "HOST_FALLBACK", "DEVICE"]
    assert res.graph_v2.validate() == []

    # d0_out stays on device for d1 (L1_HANDOFF) while also crossing D2H to fb.
    t_bytes = 4 * 16 * 4
    assert res.gap_report.pcie_h2d_bytes == 2 * t_bytes  # x + fb_out
    assert res.gap_report.pcie_d2h_bytes == 2 * t_bytes  # d0_out + y


def test_param_store_per_channel_scale_and_bf16_cast() -> None:
    """Per-channel scale and BF16 cast transforms execute accurately on materialization."""
    w = np.array([[1.123456, 2.345678], [3.456789, 4.567891]], dtype=np.float32)
    gamma = [0.5, 2.0]
    store = ParamStore.from_dict({"w": w})
    store.add_transform("w", TransformOp("scale", {"factor": gamma, "axis": 0}))
    store.add_transform("w", TransformOp("cast", {"dtype": "bf16"}))

    expected = bf16_uint16_to_fp32(
        fp32_to_bf16_uint16((w.astype(np.float64) * np.array(gamma)[:, None]).astype(np.float32))
    )
    got = store.materialize("w", dtype=np.float32)
    np.testing.assert_array_equal(got, expected)
    # Backing memory array must remain unmodified.
    np.testing.assert_array_equal(w, np.array([[1.123456, 2.345678], [3.456789, 4.567891]], dtype=np.float32))

