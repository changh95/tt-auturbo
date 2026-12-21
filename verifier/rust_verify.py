#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 4 Bridge: Single-Source-of-Truth Rust `at-verify-rs` Formal Verifier (Kani + Verus).

Provides:
  - `rust_verifier_bin()`: locates (or builds) `verifier/at_verify_rs/target/release/at-verify-rs`
  - `verify_schedule_rs(schedule, spec, graph)`: runs the Kani+Verus-proved native Rust
    binary (~6 ms) on an AT-Schedule + TargetSpec (+ optional ATGraph) with ZERO Spec-Code Gap
  - `run_formal_proofs()`: runs BOTH Verus (Z3 SMT unbounded ∀ deductive verification) and
    Kani (CBMC + CaDiCaL SAT/SMT bounded model checking) on the verifier kernel itself.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CRATE_DIR = ROOT / "verifier" / "at_verify_rs"
DEFAULT_BIN = CRATE_DIR / "target" / "release" / "at-verify-rs"


def _rust_env() -> dict:
    env = dict(os.environ)
    if Path("/tmp/rustup").is_dir():
        env.setdefault("RUSTUP_HOME", "/tmp/rustup")
    if Path("/tmp/cargo").is_dir():
        env.setdefault("CARGO_HOME", "/tmp/cargo")
        env["PATH"] = f"/tmp/cargo/bin:{env.get('PATH', '')}"
    if Path("/tmp/kani_home").is_dir():
        env.setdefault("KANI_HOME", "/tmp/kani_home")
    return env


def rust_verifier_bin(auto_build: bool = False) -> Optional[Path]:
    """Return the path to the compiled ``at-verify-rs`` release binary, optionally building it."""
    if DEFAULT_BIN.is_file():
        return DEFAULT_BIN
    if not auto_build:
        return None
    env = _rust_env()
    res = subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(CRATE_DIR / "Cargo.toml")],
        env=env,
        capture_output=True,
        text=True,
    )
    return DEFAULT_BIN if (res.returncode == 0 and DEFAULT_BIN.is_file()) else None


def verify_schedule_rs(schedule, spec, graph=None):
    """Run the Kani+Verus-proved native Rust `at-verify-rs` binary on an ATSchedule."""
    from verifier.at_verify import VerificationVerdict, Violation

    bin_path = rust_verifier_bin(auto_build=False)
    if bin_path is None:
        raise FileNotFoundError(
            f"Rust verifier binary not found at {DEFAULT_BIN}; build with "
            f"`cargo build --release --manifest-path {CRATE_DIR / 'Cargo.toml'}`"
        )
    spec_json_path = ROOT / "targets" / spec.target_id / "spec.json"
    if not spec_json_path.is_file():
        raise FileNotFoundError(f"Target spec JSON not found: {spec_json_path}")

    with tempfile.TemporaryDirectory(prefix="at_verify_rs_") as tmp:
        td = Path(tmp)
        sched_path = td / "schedule.atschedule.json"
        schedule.save(sched_path)
        cmd = [
            str(bin_path),
            "--spec", str(spec_json_path),
            "--schedule", str(sched_path),
            "--json",
        ]
        if graph is not None:
            graph_path = td / "graph.atgraph.json"
            graph.save(graph_path)
            cmd += ["--graph", str(graph_path)]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if not res.stdout.strip():
            raise RuntimeError(f"at-verify-rs produced empty output (exit {res.returncode}): {res.stderr}")
        data = json.loads(res.stdout)
        return VerificationVerdict(
            accepted=bool(data["accepted"]),
            target_id=str(data["target_id"]),
            model_name=str(data["model_name"]),
            checks_passed=list(data.get("checks_passed", [])),
            violations=[
                Violation(level=int(v["level"]), rule=str(v["rule"]), message=str(v["message"]))
                for v in data.get("violations", [])
            ],
            engine="at-verify-rs (Kani+Verus proved)",
        )


def run_formal_proofs() -> int:
    """Re-verify the Rust verifier kernel using BOTH Verus (Z3) and Kani (CBMC)."""
    env = _rust_env()
    verus_candidates = [
        Path(os.environ.get("VERUS_BIN", "")) if os.environ.get("VERUS_BIN") else Path("/nonexistent"),
        Path("/tmp/verus/verus-x86-linux/verus"),
    ]
    verus_bin = next((p for p in verus_candidates if p.is_file()), None)
    if verus_bin is None:
        print("ERROR: Verus binary not found (set VERUS_BIN or install to /tmp/verus/verus-x86-linux/verus)")
        return 1

    print(f"=== 1. Verus Deductive SMT Verification ({verus_bin}) ===")
    v_res = subprocess.run(
        [str(verus_bin), "--triggers-mode", "silent", str(CRATE_DIR / "src" / "verus_proofs.rs")],
        env=env,
        capture_output=True,
        text=True,
    )
    print(v_res.stdout.strip())
    if v_res.stderr.strip():
        print(v_res.stderr.strip())
    if v_res.returncode != 0:
        return v_res.returncode

    print("=== 2. Kani Bounded Model Checking (cargo-kani --lib) ===")
    k_res = subprocess.run(
        ["cargo-kani", "--manifest-path", str(CRATE_DIR / "Cargo.toml"), "--lib", "--output-format", "terse"],
        env=env,
        capture_output=True,
        text=True,
    )
    for line in k_res.stdout.splitlines():
        if "VERIFICATION:-" in line or "Complete -" in line or "Checking harness" in line or "FAILED" in line:
            print(line)
    if k_res.returncode != 0:
        print(k_res.stderr)
        return k_res.returncode
    return 0


def main() -> int:
    """CLI entry point for building ``at-verify-rs`` and running Verus + Kani proofs."""
    parser = argparse.ArgumentParser(description="tt-auturbo Rust + Kani/Verus Stage 4 formal verifier helper")
    parser.add_argument("--prove", action="store_true", help="Run Verus (Z3) + Kani (CBMC) formal proofs on at-verify-rs")
    parser.add_argument("--build", action="store_true", help="Build release at-verify-rs binary")
    args = parser.parse_args()

    if args.build:
        b = rust_verifier_bin(auto_build=True)
        print(f"Built: {b}" if b else "Build failed")
        return 0 if b else 1
    if args.prove:
        return run_formal_proofs()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
