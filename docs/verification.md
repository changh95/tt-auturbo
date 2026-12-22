# Formal Verification and Safety Gates

`tt-auturbo` uses a **translation-validation architecture**: the Stage 3 optimizer (`AT-Turbo`) is untrusted and free to explore aggressive fusion, placement, and memory-packing strategies, while the Stage 4 verifier (`AT-Verify`) and Gate 0–3 checks mathematically and empirically certify every schedule and binary before execution on silicon.

## Key Source Files

| Component | Path | Purpose |
|---|---|---|
| Core Rust Kernel + Kani Proofs | `verifier/at_verify_rs/src/kernel.rs` | Zero-dependency checked-arithmetic core verifier + 39 `#[kani::proof]` harnesses + 21 unit tests |
| Verus Deductive Proofs | `verifier/at_verify_rs/src/verus_proofs.rs` | Unbounded `∀` Z3 soundness proofs & Blackhole metatheorems (`345 verified, 0 errors`) |
| Native Rust CLI (`~6 ms`) | `verifier/at_verify_rs/src/main.rs` | Level 1–4 JSON schedule & `ATGraph` validator + mandatory `verify_core_schedule_v5` double-check |
| Python Bridge & Proof Runner | `verifier/rust_verify.py`, `verifier/at_verify.py` | Subprocess bridge, `--build` / `--prove` CLI, pure-Python parity fallback |
| Planted-Bug Mutation Suite | `tests/test_verifier.py` | 99 planted Blackhole bug tests (114 total tests) asserted against both Rust and Python engines |

---

## Stage 4: Single-Source-of-Truth Rust Verifier (`verifier/at_verify_rs/`)

To eliminate any specification-versus-implementation gap, Stage 4 executes a single native Rust binary (`at-verify-rs`, `~6 ms` on 120-tile schedules) whose zero-dependency, checked-arithmetic core kernel (`src/kernel.rs`) is machine-checked by **two complementary formal verification engines**:

### 1. Verus Deductive Verification (Z3 SMT — Unbounded `∀`)

- Source: `verifier/at_verify_rs/src/verus_proofs.rs`
- Result: **`345 verified, 0 errors`** (zero axioms, zero `assume` statements, zero `admit`/`external_body`)
- Proves unbounded soundness for arbitrary schedule sizes and addresses (`check_* == true ==> spec_*_safe(...)`), plus universal Blackhole p150 safety metatheorems covering:
  1. `thm_disjoint_sym` & `thm_sweep_line_sound_and_complete`: Symmetry of half-open L1 interval disjointness and exact biconditional equivalence between the `O(R log R)` sweep-line checker and pairwise disjointness.
  2. `thm_bh_rejects_arc_scratch_clobber` & 5-band `L1Frame`: Non-firmware allocations never overlap ARC scratch `[0x10, 0x20)`, and monotonic aligned 5-band L1 partitions stay strictly disjoint.
  3. `thm_bh_rejects_outstanding_only_read` & Dual-NoC Design (A) guards: Any NoC read relying only on `NIU_MST_REQS_OUTSTANDING_ID`, using an invalid NoC ID, violating NoC0 DRAM READ / NoC1 DRAM WRITE separation, or pairing NoC0 with a NoC1 guard is rejected.
  4. `thm_bh_rejects_small_dram_sys1419` & `thm_sys1419_tail_chunk_all_safe`: Any DRAM transfer `< 2,048 B` is rejected, and strong induction proves the tail-safe `16 KiB` bulk chunker (`14,336 B` penultimate split) produces zero sub-2 KiB tail chunks for all valid sizes.
  5. `thm_bh_rejects_linked_or_unacked_mcast`: Any linked or unacknowledged NoC multicast is rejected.
  6. `thm_bh_rejects_uninvalidated_overlay` & `OverlayOpV2`: Rejects any runtime code overlay without `RISCV_IC_INVALIDATE`, exceeding 48 KiB, or clobbering the active ping-pong slot.
  7. `thm_trisc_mismatch_rejected` & `TriscStepV2`: Rejects TRISC0/1/2 trip mismatches, dual CB producers, `TTI_REPLAY > 32`, `substrip_k_tiles > 256` (65,536-datum BFP limit), `SETADCXX > 64` rows, DST half-0/half-1 overflow, and unsupported PACR formats.
  8. `thm_kahn_barrier_acyclic`, 128-bit `TileMask` subgrid barriers, & `thm_topo_rank_forbids_cycles`: Proves global/subgrid per-tile strict monotonicity and proves by induction on path length that `O(|E|)` topological-rank certificates forbid cycles of any length across NoC0/NoC1/credit channels.
  9. `thm_stage_contracts_zero_cross_stage_write_alias` & `thm_static_loop_inductive_soundness`: Proves zero cross-stage write aliasing and strict `O(1)` inductive safety over arbitrary `trip_count`.
  10. `thm_summa_2d_disjoint_grid_ownership` & `thm_spatial_halo_1hop_neighbor_and_l1_bounds`: Proves injective 2D-SUMMA grid ownership with NoC0 A / NoC1 W isolation and 1-hop spatial halo neighbor/L1 safety.
  11. `Tier3ActivationSpec`, `Tier3RowStripeSpec`, & `Bfp2SparseSpec`: Proves 4-Zone L1 disjointness, 8-channel Tier-3 row-stripe address injectivity (`thm_tier3_stripe_address_injective`), exact zero-conflict tile stripe ownership (`thm_tier3_tile_partition_exact`), strict separation from weight DRAM + SYS-1419 alignment, and `BFP2` / `H_16` / sorted-unique `16×16` block-sparsity index bounds.

### 2. Kani Bounded Model Checking (CBMC + CaDiCaL SAT/SMT)

- Source: `verifier/at_verify_rs/src/kernel.rs` (`#[cfg(kani)] mod kani_proofs`)
- Result: **`39/39` harnesses `VERIFICATION:- SUCCESSFUL`**, 0 failures
- Verifies directly on the compiled production Rust code (`src/kernel.rs`):
  - Absence of integer overflow, panic, or out-of-bounds indexing.
  - End-to-end soundness of `verify_core_schedule` across symbolic regions, NoC ops, TRISC dispatches, overlays, monotonic barriers, and sorted shard partitions.

### 3. Four Verification Levels Checked on Every `ATSchedule`

1. **Level 1 — Static L1 & DRAM Memory Safety**: Non-positive sizes, `[0, 0x180000)` bounds, 16-byte L1 alignment, ARC scratch `[0x10, 0x20)` preservation, pairwise non-overlap across overlapping step lifetimes, no in-place input/output aliasing, SYS-1419 `>= 2 KiB` and 64-byte alignment on DRAM transfers/shards.
2. **Level 2 — Blackhole Silicon Hazard & Protocol Soundness**: Design (A) `GLOBAL_LANDED` read barriers, `RISCV_IC_INVALIDATE` on overlays, single CB producer, equal `TRISC0/1/2` trip counts, bounded wait loops, no linked or unacknowledged multicasts.
3. **Level 3 — Cross-Tile Deadlock Freedom**: Strictly increasing barrier sequence IDs, full active-tile participation, and DFS cycle detection across barrier dependency graphs.
4. **Level 4 — Logical Tensor Semantic Equivalence**: Valid `K`/`N` hardware tile padding, exact disjoint strip partition per row group (`WIDTH_SHARDED`, `BLOCK_2D`, `HEIGHT_SHARDED`), and 1:1 op coverage against `ATGraph`.

### Reproducing Formal Proofs and Mutation Tests

```bash
# Run Verus (43 verified) + Kani (12/12 harnesses)
python verifier/rust_verify.py --prove

# Run Rust kernel unit tests
cargo test --manifest-path verifier/at_verify_rs/Cargo.toml

# Run 23 planted-bug mutation tests (verified against both at-verify-rs and Python fallback)
pytest tests/test_verifier.py
```

### Example `at-verify-rs` CLI Invocation

```bash
verifier/at_verify_rs/target/release/at-verify-rs \
  --spec targets/blackhole_p150/spec.json \
  --schedule build/bench6/pi05/pi05.atschedule.json \
  --graph build/bench6/pi05/pi05.atgraph.json \
  --json
```

```json
{
  "accepted": true,
  "target_id": "blackhole_p150",
  "model_name": "pi05",
  "checks_passed": ["L1_DRAM_SAFETY", "SILICON_HAZARDS", "BARRIER_DEADLOCK_FREE", "SEMANTIC_EQUIVALENCE"],
  "violations": []
}
```

---

## Downstream Verification Gates (Gate 0 – Gate 3)

| Gate | Command / Mechanism | Pass Criterion |
|---|---|---|
| **Gate 0 (Static ELF & SFPU)** | Automatic inside `emitter/emit_p150.py` | `-Wall -Wextra -Werror` SFPI build; `tools/sfpu.py` `0` interlock hazards; `tools/check_reads.py` `0` unguarded reads on **both** `brisc_auturbo.elf` and `ncrisc_auturbo.elf`; `tools/check_stack.py` `<= 7,168 B`; `tools/check_tp.py` OK; `0` banned FP instructions (`fdiv`, `fsqrt`, `fcvt.w.s.*rtz`) |
| **Gate 1 (Host Proxy)** | `auturbo_run --proxy-only --golden golden.f32` | Exact hardware-mirrored quantization & SFPU vs PyTorch FP32 (`PCC >= 0.999`) |
| **Gate 2 (`ttsim-race`)** | `TTSIM_NOC_RACE=1 TTSIM_NOC_RACE_LIFO=1 TTSIM_NOC_RACE_STEP=1 auturbo_run --sim libttsim.so --check` | **`bit_diffs = 0`** under adversarial LIFO NoC read-completion reordering |
| **Gate 3 (Blackhole p150b)** | `auturbo_run --device --check --golden golden.f32` | **`bit_diffs = 0`** on real silicon, `tiles_verified = 120`, `trisc_mask = 0x7`, `csr_7c0 = 0x40008`, `PCC >= 0.999` |
