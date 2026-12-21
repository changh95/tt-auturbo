// SPDX-License-Identifier: Apache-2.0
//! Single-source-of-truth Stage 4 formal schedule verifier for tt-auturbo.
//!
//! `kernel` contains the zero-dependency, checked-arithmetic core verification engine
//! proved by BOTH:
//!   - Kani Bounded Model Checker (`cargo kani`, CBMC + SAT/SMT) on `src/kernel.rs`
//!   - Verus Deductive SMT Verifier (`verus src/verus_proofs.rs`, Z3) for unbounded ∀ soundness.

pub mod kernel;
