# Adding a New Hardware Target

`tt-auturbo` isolates chip-specific topology, cycle models, silicon hazards, and firmware emission behind `TargetSpec` so Stage 1 (`frontend/`), Stage 2 (`ir/`), and core scheduling/verification passes remain hardware-agnostic.

## Reference Files (Blackhole p150)

Use the Blackhole p150 implementation as your template:

- Target registry & loader: `targets/target_spec.py`
- Target specification JSON: `targets/blackhole_p150/spec.json`
- Cycle cost model: `targets/blackhole_p150/cost_model.py`
- Formal kernel target struct: `TargetSpecCore::blackhole_p150()` in `verifier/at_verify_rs/src/kernel.rs`
- Backend codegen & firmware: `emitter/emit_p150.py` and `runtime/`

---

## Integration Checklist

1. **Create `targets/<target_id>/spec.json`**
   - Populate `grid`, `memory`, `noc`, `compute`, `silicon_hazards`, `l1_layout_defaults`, `tile_processors`, and `toolchain` following `targets/blackhole_p150/spec.json`.
   - `targets.target_spec.list_targets()` and `get_target("<target_id>")` auto-discover any `targets/<target_id>/spec.json`.

2. **Add a Calibrated Cost Model (`targets/<target_id>/cost_model.py`)**
   - Implement `estimate_linear_layer`, `estimate_linear_block2d_layer`, `estimate_flash_attn_layer`, `estimate_fpu_flash_attn_layer`, `estimate_bmm_layer`, `estimate_rope_layer`, and `estimate_norm_layer` calibrated to the new chip's FPU throughput, NoC bandwidth, and DRAM channels.

3. **Register Silicon Hazard Rules in `verifier/at_verify_rs/`**
   - Add a `TargetSpecCore::<target_id>()` constructor in `verifier/at_verify_rs/src/kernel.rs`.
   - Add corresponding Verus metatheorems in `verifier/at_verify_rs/src/verus_proofs.rs` and Kani harnesses in `src/kernel.rs` for any generation-specific silicon constraints (for example, relaxing or adding NoC/DRAM rules).
   - Re-verify with `python verifier/rust_verify.py --prove`.

4. **Implement Backend Emitter and Firmware (`emitter/emit_<target_id>.py`, `runtime/`)**
   - Provide target-specific RISC-V linker scripts, Tensix LLK/SFPU sequences, and lockstep host proxy matching the target's exact tile arithmetic and quantization rules.
   - Enforce Gate 0 static ELF/SFPU checks, Gate 1 proxy PCC, Gate 2 simulator `0 bit diffs`, and Gate 3 silicon validation.
