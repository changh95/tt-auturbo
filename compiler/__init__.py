# SPDX-License-Identifier: Apache-2.0
"""Multi-stage AT-Graph v2 compiler, static state allocator, and E2E orchestration."""

from __future__ import annotations

from compiler.multistage import (
    MultiStageCompileResult,
    compile_graph_v2,
    run_multistage_numpy_reference,
)

__all__ = [
    "MultiStageCompileResult",
    "compile_graph_v2",
    "run_multistage_numpy_reference",
]
