# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the hardware TargetSpec registry and Blackhole p150 specification."""

from __future__ import annotations

import pytest

from targets.target_spec import get_target, list_targets


def test_blackhole_p150_registered() -> None:
    """Blackhole p150 target must be discoverable and expose canonical grid/L1 specs."""
    targets = list_targets()
    assert "blackhole_p150" in targets

    spec = get_target("blackhole_p150")
    assert spec.target_id == "blackhole_p150"
    assert spec.grid.usable_rows == 10
    assert spec.grid.usable_cols == 12
    assert spec.grid.usable_tiles == 120
    assert spec.memory.l1_bytes_per_tile == 1_572_864
    assert spec.total_l1_bytes() == 120 * 1_572_864
    assert spec.memory.dram_channels == 8
    assert spec.memory.dram_min_req_bytes == 2048
    assert spec.hazards.noc_read_landing_race is True
    assert spec.hazards.require_global_landed_barrier is True


def test_padding_and_strip_bytes() -> None:
    """Tile rounding and strip byte sizing must match Blackhole hardware geometry."""
    spec = get_target("blackhole_p150")
    assert spec.pad_k(1) == 64
    assert spec.pad_k(64) == 64
    assert spec.pad_k(65) == 128
    assert spec.pad_n(1) == 16
    assert spec.pad_n(32) == 32
    assert spec.pad_m(1) == 8
    assert spec.pad_m(50) == 56

    assert spec.strip_bytes("BF16", 64) == 4 * 512
    assert spec.strip_bytes("BFP8", 64) == 4 * 272
    assert spec.strip_bytes("BFP4", 64) == 4 * 144
    with pytest.raises(ValueError, match="Unsupported weight format"):
        spec.strip_bytes("INT2", 64)


def test_unknown_target_raises() -> None:
    """Requesting an unregistered target ID must raise KeyError."""
    with pytest.raises(KeyError):
        get_target("nonexistent_chip_9000")
