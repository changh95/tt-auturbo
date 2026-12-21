#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 3: Real AnTT Formal Schedule Certificate Emitter & Dual-Kernel Verifier.

For any AT-Schedule compiled by AT-Turbo:
  1. Emits a self-contained AnTT proof certificate (`Cert.antt`) encoding the
     target TargetSpec, all L1Regions, NoCTransfers, TriscDispatches,
     OverlayLoads, SyncBarrier sequence IDs, and width-sharding StripPlans.
  2. Runs Anthropic's real `antt check` in a fresh empty `ANTT_CACHE_DIR`
     (never trusting stale caches).
  3. Re-checks the compiled proof term from scratch with `antt-core --kernel both`
     (BOTH the fast `antt-judge` kernel AND the Aeneas-verified `antt-proved`
     kernel, with ZERO elaborator in the TCB and ZERO axioms!).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ir.at_schedule import ATSchedule
from targets.target_spec import TargetSpec


ROOT = Path(__file__).resolve().parent.parent
SPEC_DIR = ROOT / "verifier" / "antt_spec"

DIR_MAP = {"READ": 0, "WRITE": 1, "MCAST": 2}
GUARD_MAP = {"NONE": 0, "OUTSTANDING_ID": 1, "GLOBAL_LANDED": 2, "WR_ACK": 3}


def _find_antt_home() -> Optional[Path]:
    candidates = []
    if os.environ.get("ANTT_HOME"):
        candidates.append(Path(os.environ["ANTT_HOME"]))
    candidates.extend([
        Path("/tmp/rattle/antt"),
        ROOT / "third_party" / "antt",
    ])
    for c in candidates:
        if (c / "target" / "release" / "antt").is_file() and (c / "target" / "release" / "antt-core").is_file():
            return c
    return None


def antt_available() -> bool:
    return _find_antt_home() is not None


def _bool_antt(v: bool) -> str:
    return "true" if v else "false"


def _list_antt(items: List[str]) -> str:
    if not items:
        return "[]"
    return "[ " + ", ".join(items) + " ]"


def render_schedule_certificate_antt(schedule: ATSchedule, spec: TargetSpec) -> str:
    """Emit an AnTT module stating and proving `ScheduleSafe ... ≡ true` by `refl`."""
    hz = spec.hazards
    spec_rec = (
        f"record {{ usable_tiles = {spec.grid.usable_tiles}; "
        f"l1_bytes = {spec.memory.l1_end_addr}; "
        f"l1_align = {spec.memory.l1_align_bytes}; "
        f"arc_lo = {spec.memory.arc_scratch_addr}; "
        f"arc_hi = {spec.memory.arc_scratch_addr + spec.memory.arc_scratch_bytes}; "
        f"dram_min_req = {spec.memory.dram_min_req_bytes}; "
        f"require_global_landed = {_bool_antt(hz.noc_read_landing_race and hz.require_global_landed_barrier)}; "
        f"require_overlay_icache = {_bool_antt(hz.require_overlay_icache_invalidate)}; "
        f"forbid_unacked_linked_mcast = {_bool_antt(hz.forbid_unacked_linked_mcast)}; }}"
    )

    reg_items = [
        f"record {{ addr = {r.addr}; size = {r.size}; "
        f"life_start = {max(0, r.lifetime_start)}; life_end = {max(0, r.lifetime_end)}; "
        f"persistent = {_bool_antt(r.persistent)}; is_firmware = {_bool_antt(r.kind == 'firmware')}; }}"
        for r in schedule.l1_regions
    ]

    noc_items = [
        f"record {{ direction = {DIR_MAP.get(tx.direction, 0)}; "
        f"from_dram = {_bool_antt(tx.src_space == 'DRAM' or tx.dst_space == 'DRAM')}; "
        f"size_bytes = {max(0, tx.size_bytes)}; "
        f"guard_kind = {GUARD_MAP.get(tx.guard_kind, 0)}; "
        f"linked_mcast = {_bool_antt(tx.linked_mcast)}; "
        f"acked_mcast = {_bool_antt(tx.acked_mcast)}; "
        f"bounded_wait = {_bool_antt(tx.bounded_wait)}; "
        f"used_after = {_bool_antt(tx.used_after)}; }}"
        for tx in schedule.noc_transfers
    ]

    trisc_items = []
    for td in schedule.trisc_dispatches:
        single_prod = all(
            bool(p) and ("," not in p) and ("+" not in p) and (p.upper() not in ("MULTI", "BOTH", "SHARED"))
            for p in td.cb_producers.values()
        )
        trisc_items.append(
            f"record {{ t0_trips = {td.trisc0_trips}; t1_trips = {td.trisc1_trips}; t2_trips = {td.trisc2_trips}; "
            f"single_cb_producer = {_bool_antt(single_prod)}; bounded_wait = {_bool_antt(td.bounded_wait)}; }}"
        )

    ov_items = [
        f"record {{ slot_addr = {ov.slot_addr}; size_bytes = {ov.size_bytes}; "
        f"icache_invalidated = {_bool_antt(ov.emits_icache_invalidate)}; }}"
        for ov in schedule.overlay_loads
    ]

    barrier_items = [str(max(0, b.seq_id)) for b in schedule.barriers]

    shard_plan_items = []
    for lyr in schedule.layers:
        if lyr.op_kind != "LINEAR_FUSED":
            continue
        expected_strips = lyr.n_padded // spec.compute.tile_dim
        m_g = max(1, lyr.m_groups)
        n_g = lyr.n_groups if m_g > 1 else schedule.active_tiles
        by_tile = {sh.tile_idx: sh for sh in lyr.shards}
        for mg in range(m_g):
            grp = [by_tile[t] for t in range(mg * n_g, (mg + 1) * n_g) if t in by_tile]
            ordered = sorted(grp, key=lambda s: (s.strip_start, s.tile_idx))
            pairs = [f"({sh.strip_start}, {sh.strip_count})" for sh in ordered]
            shard_plan_items.append(
                f"record {{ expected_strips = {expected_strips}; shards = {_list_antt(pairs)}; }}"
            )

    lines = [
        "-- Auto-generated AnTT formal schedule certificate by tt-auturbo (verifier/antt_cert.py).",
        f"-- Model: {schedule.model_name} | Target: {spec.target_id} | Active tiles: {schedule.active_tiles}",
        "",
        "from Prim.Native.Nat use ℕ",
        "from at_verify_spec use",
        "    AllNocSafe, AllOverlaysSafe, AllShardsCover, AllTriscSafe, BarriersMonotonicFrom,",
        "    NocOp, OverlayOp, Region, RegionsSafe, ScheduleSafe, ShardPlan, TargetSpec, TriscStep",
        "from std.Bool use Bool, false, true",
        "from std.List use List, [], ◌∷◌",
        "from std.Path use refl, ◌≡◌",
        "",
        "abbrev pub cert_target : TargetSpec",
        f"cert_target = {spec_rec}",
        "",
        "abbrev pub cert_regions : List Region",
        f"cert_regions = {_list_antt(reg_items)}",
        "",
        "abbrev pub cert_noc : List NocOp",
        f"cert_noc = {_list_antt(noc_items)}",
        "",
        "abbrev pub cert_trisc : List TriscStep",
        f"cert_trisc = {_list_antt(trisc_items)}",
        "",
        "abbrev pub cert_overlays : List OverlayOp",
        f"cert_overlays = {_list_antt(ov_items)}",
        "",
        "abbrev pub cert_barriers : List ℕ",
        f"cert_barriers = {_list_antt(barrier_items)}",
        "",
        "abbrev pub cert_shards : List ShardPlan",
        f"cert_shards = {_list_antt(shard_plan_items)}",
        "",
        "-- Decomposed parallel proofs for each AT-Verify level (keeps per-declaration step count low on deep models).",
        "pub level1_regions_safe : RegionsSafe cert_target cert_regions ≡ true",
        "level1_regions_safe = refl",
        "",
        "pub level2_noc_safe : AllNocSafe cert_target cert_noc ≡ true",
        "level2_noc_safe = refl",
        "",
        "pub level2_trisc_safe : AllTriscSafe cert_trisc ≡ true",
        "level2_trisc_safe = refl",
        "",
        "pub level2_overlays_safe : AllOverlaysSafe cert_target cert_overlays ≡ true",
        "level2_overlays_safe = refl",
        "",
        "pub level3_barriers_safe : BarriersMonotonicFrom 0 cert_barriers ≡ true",
        "level3_barriers_safe = refl",
        "",
        "pub level4_shards_safe : AllShardsCover cert_shards ≡ true",
        "level4_shards_safe = refl",
        "",
        "-- Combined machine-checked theorem: composed from the 6 level proofs (zero axioms, dual-kernel checked).",
        "pub schedule_verified :",
        "    ScheduleSafe cert_target cert_regions cert_noc cert_trisc cert_overlays cert_barriers cert_shards ≡ true",
        "schedule_verified =",
        "    rw (level1_regions_safe, level2_noc_safe, level2_trisc_safe, level2_overlays_safe, level3_barriers_safe, level4_shards_safe) refl",
        "",
    ]
    return "\n".join(lines)


@dataclass
class AnTTCertResult:
    accepted: bool
    kernel_mode: str
    cert_path: Optional[Path]
    stdout: str
    stderr: str


def verify_schedule_with_antt(
    schedule: ATSchedule,
    spec: TargetSpec,
    kernel: str = "both",
    save_cert_to: Optional[Path] = None,
) -> AnTTCertResult:
    """Emit an AnTT certificate and verify it with `antt check` + `antt-core --kernel both`."""
    antt_home = _find_antt_home()
    if antt_home is None:
        raise RuntimeError("AnTT binaries (antt, antt-core) not found; set ANTT_HOME or build /tmp/rattle/antt")

    antt_bin = str(antt_home / "target" / "release" / "antt")
    core_bin = str(antt_home / "target" / "release" / "antt-core")
    cert_src = render_schedule_certificate_antt(schedule, spec)
    if save_cert_to is not None:
        save_cert_to.parent.mkdir(parents=True, exist_ok=True)
        save_cert_to.write_text(cert_src, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="tt_auturbo_antt_") as td:
        tpath = Path(td)
        cache_dir = tpath / "cache"
        cache_dir.mkdir()
        proj_dir = tpath / "cert_proj"
        (proj_dir / "src").mkdir(parents=True)

        # Copy spec into temp dir with portable ANTT_HOME mounts so cert works from any checkout path.
        spec_copy = tpath / "spec_proj"
        shutil.copytree(SPEC_DIR / "src", spec_copy / "src")
        (spec_copy / "antt-project.json").write_text(
            json.dumps(
                {
                    "name": "at_verify_spec",
                    "mounts": {
                        "std": str(antt_home / "lib"),
                        "native": str(antt_home / "lib" / "native"),
                    },
                    "native-extensions": ["nat"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Build a clean standalone project mounting std, native, and portable at_verify_spec.
        proj_cfg = {
            "name": "at_cert",
            "mounts": {
                "std": str(antt_home / "lib"),
                "native": str(antt_home / "lib" / "native"),
                "at_verify_spec": str(spec_copy),
            },
            "native-extensions": ["nat"],
        }
        (proj_dir / "antt-project.json").write_text(json.dumps(proj_cfg, indent=2), encoding="utf-8")
        (proj_dir / "src" / "Lib.antt").write_text(cert_src, encoding="utf-8")

        env = dict(os.environ)
        env["ANTT_CACHE_DIR"] = str(cache_dir)

        r1 = subprocess.run(
            [antt_bin, "check", str(proj_dir / "src")],
            env=env,
            capture_output=True,
            text=True,
        )
        if r1.returncode != 0:
            return AnTTCertResult(
                accepted=False,
                kernel_mode=kernel,
                cert_path=save_cert_to,
                stdout=r1.stdout,
                stderr=r1.stderr,
            )

        # Independent zero-elaborator dual-kernel recheck (antt-judge + Aeneas-verified antt-proved).
        r2 = subprocess.run(
            [
                core_bin,
                "--kernel", kernel,
                "--allow-native-ext", "nat",
                "--show", "at_cert.schedule_verified",
                str(cache_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        ok = (r2.returncode == 0) and ("passed" in r2.stdout) and ("axioms: none" in r2.stdout)
        return AnTTCertResult(
            accepted=ok,
            kernel_mode=kernel,
            cert_path=save_cert_to,
            stdout=r1.stdout + r2.stdout,
            stderr=r1.stderr + r2.stderr,
        )


def verify_antt_metatheorems(kernel: str = "both") -> AnTTCertResult:
    """Check verifier/antt_spec/ (Lib.antt + Theorems.antt) with antt + antt-core --kernel both."""
    antt_home = _find_antt_home()
    if antt_home is None:
        raise RuntimeError("AnTT binaries not found")
    antt_bin = str(antt_home / "target" / "release" / "antt")
    core_bin = str(antt_home / "target" / "release" / "antt-core")

    with tempfile.TemporaryDirectory(prefix="tt_auturbo_spec_") as td:
        tpath = Path(td)
        cache_dir = tpath / "cache"
        cache_dir.mkdir()
        proj_dir = tpath / "spec_proj"
        shutil.copytree(SPEC_DIR / "src", proj_dir / "src")
        proj_cfg = {
            "name": "at_verify_spec",
            "mounts": {
                "std": str(antt_home / "lib"),
                "native": str(antt_home / "lib" / "native"),
            },
            "native-extensions": ["nat"],
        }
        (proj_dir / "antt-project.json").write_text(json.dumps(proj_cfg, indent=2), encoding="utf-8")
        env = dict(os.environ)
        env["ANTT_CACHE_DIR"] = str(cache_dir)

        r1 = subprocess.run([antt_bin, "check", str(proj_dir / "src")], env=env, capture_output=True, text=True)
        if r1.returncode != 0:
            return AnTTCertResult(False, kernel, SPEC_DIR / "src" / "Theorems.antt", r1.stdout, r1.stderr)

        r2 = subprocess.run(
            [
                core_bin,
                "--kernel", kernel,
                "--allow-native-ext", "nat",
                "--show", "at_verify_spec.Theorems.bh_rejects_outstanding_only_read",
                str(cache_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        ok = (r2.returncode == 0) and ("passed" in r2.stdout) and ("axioms: none" in r2.stdout)
        return AnTTCertResult(ok, kernel, SPEC_DIR / "src" / "Theorems.antt", r1.stdout + r2.stdout, r1.stderr + r2.stderr)
