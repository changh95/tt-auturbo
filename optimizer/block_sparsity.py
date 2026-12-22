# SPDX-License-Identifier: Apache-2.0
"""Stage 3/M4: Model-Agnostic Physical 16x16 Face Block-Sparsity and
Tile-Aligned Truncated Low-Rank SVD Weight Factorization.

Blackhole Tensix FPUs have no fine-grained 2:4 sparse tensor core. Dropping
entire physical ``16x16`` hardware faces yields a genuine ``1 / (1 - s)``
reduction in BOTH GDDR6/L1 weight bytes and FPU MAC cycles. Similarly,
tile-aligned (multiple of 16) low-rank SVD splits a dense ``[N, K]`` linear
weight into ``U_factor [N, r]`` and ``V_factor [r, K]`` only when the factored
parameter and FLOP count is strictly below ``85%`` of full rank.

All routines are strictly model-agnostic and emit Stage 4 ``at-verify-rs``
compatible ``Bfp2SparseSpec`` descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

TILE_DIM = 16
K_TILE_MULT = 4
SVD_MAX_COST_RATIO = 0.85

_FMT_SPEC: Dict[Union[str, int], Tuple[int, int]] = {
    "BF16": (5, 512),
    "BFLOAT16": (5, 512),
    5: (5, 512),
    "BFP8": (6, 272),
    "BFP8_B": (6, 272),
    6: (6, 272),
    "BFP4": (7, 144),
    "BFP4_B": (7, 144),
    7: (7, 144),
    "BFP2": (15, 80),
    "BFP2_B": (15, 80),
    15: (15, 80),
}


def _resolve_weight_fmt(weight_fmt: Union[str, int]) -> Tuple[int, int]:
    key: Union[str, int] = weight_fmt.strip().upper() if isinstance(weight_fmt, str) else int(weight_fmt)
    if key not in _FMT_SPEC:
        raise ValueError(f"Unsupported Blackhole weight format {weight_fmt!r}")
    return _FMT_SPEC[key]


@dataclass
class BlockSparseMatrix:
    """Physical ``16x16`` hardware-face block-sparse weight representation.

    Stores strictly sorted, unique active face indices both globally
    (``active_block_indices`` in ``[0, n_strips * k_tiles)``) and per 16-row
    strip (``per_strip_active_indices`` in ``[0, k_tiles)``), directly compatible
    with Stage 4 ``Bfp2SparseSpec.block_indices``.
    """

    n_logical: int
    k_logical: int
    n_padded: int
    k_padded: int
    n_strips: int
    k_tiles: int
    total_blocks: int
    active_blocks: int
    target_sparsity: float
    actual_sparsity: float
    active_block_indices: List[int]
    per_strip_active_indices: List[List[int]]
    active_faces: np.ndarray  # [active_blocks, 16, 16] FP32
    block_norms: np.ndarray  # [n_strips, k_tiles] FP32 Frobenius norms
    face_bytes: int = 272  # Default BFP8 face bytes for byte accounting

    @property
    def compression_ratio(self) -> float:
        """Exact physical face payload reduction ``1 / (1 - actual_sparsity)``."""
        if self.active_blocks == 0:
            return float("inf")
        return float(self.total_blocks) / float(self.active_blocks)

    @property
    def mac_speedup(self) -> float:
        """Exact FPU MAC reduction ``1 / (1 - actual_sparsity)`` from skipped 16x16 faces."""
        if self.active_blocks == 0:
            return float("inf")
        return float(self.total_blocks) / float(self.active_blocks)

    @property
    def dram_bytes_dense(self) -> int:
        """Dense padded DRAM weight bytes at ``self.face_bytes`` per 16x16 face."""
        return self.total_blocks * self.face_bytes

    @property
    def dram_bytes_sparse(self) -> int:
        """Sparse active DRAM payload bytes (excluding 2-byte uint16 block index table)."""
        return self.active_blocks * self.face_bytes

    @property
    def index_metadata_bytes(self) -> int:
        """Compact uint16 active face index metadata footprint in bytes."""
        return self.active_blocks * 2

    @property
    def effective_dram_compression_ratio(self) -> float:
        """Net DRAM compression ratio including uint16 active face index metadata."""
        denom = self.dram_bytes_sparse + self.index_metadata_bytes
        if denom == 0:
            return float("inf")
        return float(self.dram_bytes_dense) / float(denom)

    def dequantize_dense(self) -> np.ndarray:
        """Reconstruct ``[n_logical, k_logical]`` dense FP32 matrix with pruned faces zeroed."""
        dense_pad = np.zeros((self.n_strips, self.k_tiles, TILE_DIM, TILE_DIM), dtype=np.float32)
        for pos, g_idx in enumerate(self.active_block_indices):
            s = g_idx // self.k_tiles
            kt = g_idx % self.k_tiles
            dense_pad[s, kt] = self.active_faces[pos]
        mat = dense_pad.transpose(0, 2, 1, 3).reshape(self.n_padded, self.k_padded)
        return np.ascontiguousarray(mat[: self.n_logical, : self.k_logical], dtype=np.float32)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Execute sparse block matmul ``x @ W_sparse.T`` skipping pruned 16x16 faces."""
        x_f32 = np.asarray(x, dtype=np.float32)
        if x_f32.shape[-1] != self.k_logical:
            raise ValueError(f"Input last dim {x_f32.shape[-1]} != weight k_logical {self.k_logical}")
        lead_shape = x_f32.shape[:-1]
        x_2d = x_f32.reshape(-1, self.k_logical)
        m = x_2d.shape[0]
        x_pad = np.zeros((m, self.k_padded), dtype=np.float32)
        x_pad[:, : self.k_logical] = x_2d

        out_pad = np.zeros((m, self.n_padded), dtype=np.float32)
        for pos, g_idx in enumerate(self.active_block_indices):
            s = g_idx // self.k_tiles
            kt = g_idx % self.k_tiles
            r0 = s * TILE_DIM
            c0 = kt * TILE_DIM
            out_pad[:, r0 : r0 + TILE_DIM] += x_pad[:, c0 : c0 + TILE_DIM] @ self.active_faces[pos].T

        out = out_pad[:, : self.n_logical].reshape(*lead_shape, self.n_logical)
        return np.ascontiguousarray(out, dtype=np.float32)

    def to_verifier_dict(
        self,
        layer_name: str = "sparse_16x16_layer",
        weight_fmt: Union[str, int] = "BFP8",
        hadamard_block_dim: int = 0,
        strip_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Emit Stage 4 ``at-verify-rs`` ``Bfp2SparseSpec`` dictionary.

        When ``strip_idx`` is ``None`` (default), emits the matrix-wide block
        sparsity descriptor with strictly sorted unique global face indices.
        When ``strip_idx`` is specified, emits the per-strip descriptor with
        strictly sorted unique ``k_tile`` indices in ``[0, k_tiles)``.
        """
        fmt_code, fmt_face_bytes = _resolve_weight_fmt(weight_fmt)
        strip_bytes = self.k_tiles * fmt_face_bytes
        if strip_idx is None:
            tot = self.total_blocks
            idxs = list(self.active_block_indices)
            name = str(layer_name)
        else:
            if strip_idx < 0 or strip_idx >= self.n_strips:
                raise IndexError(f"strip_idx={strip_idx} out of range [0, {self.n_strips})")
            tot = self.k_tiles
            idxs = list(self.per_strip_active_indices[strip_idx])
            name = f"{layer_name}_strip{strip_idx}"

        return {
            "layer_name": name,
            "weight_fmt": int(fmt_code),
            "total_blocks": int(tot),
            "active_blocks": int(len(idxs)),
            "hadamard_block_dim": int(hadamard_block_dim),
            "strip_bytes": int(strip_bytes),
            "k_tiles": int(self.k_tiles),
            "block_indices": [int(i) for i in idxs],
        }

    def to_strip_verifier_dicts(
        self,
        layer_name: str = "sparse_16x16_layer",
        weight_fmt: Union[str, int] = "BFP8",
        hadamard_block_dim: int = 0,
    ) -> List[Dict[str, Any]]:
        """Emit one Stage 4 ``Bfp2SparseSpec`` dictionary per 16-row strip."""
        return [
            self.to_verifier_dict(
                layer_name=layer_name,
                weight_fmt=weight_fmt,
                hadamard_block_dim=hadamard_block_dim,
                strip_idx=s,
            )
            for s in range(self.n_strips)
        ]


def prune_16x16_blocks(
    w: np.ndarray,
    target_sparsity: float = 0.5,
    min_keep_blocks: int = 1,
    weight_fmt: Union[str, int] = "BFP8",
) -> BlockSparseMatrix:
    """Prune the lowest-energy ``16x16`` hardware faces of an arbitrary ``[N, K]`` matrix.

    Computes the exact Frobenius (L2) norm of every ``16x16`` hardware face along
    ``(n_strip, k_tile)``, guarantees at least ``min(min_keep_blocks, k_tiles)``
    highest-energy faces remain active in every strip, and drops the lowest-norm
    remaining faces up to ``target_sparsity``.
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"prune_16x16_blocks expects non-empty 2D [N, K], got {arr.shape}")
    if not (0.0 <= target_sparsity <= 1.0):
        raise ValueError(f"target_sparsity must lie in [0.0, 1.0], got {target_sparsity}")
    if min_keep_blocks < 0:
        raise ValueError(f"min_keep_blocks must be >= 0, got {min_keep_blocks}")

    _fmt_code, fmt_face_bytes = _resolve_weight_fmt(weight_fmt)
    n_log, k_log = arr.shape
    n_pad = ((n_log + TILE_DIM - 1) // TILE_DIM) * TILE_DIM
    k_mult = TILE_DIM * K_TILE_MULT
    k_pad = max(k_mult, ((k_log + k_mult - 1) // k_mult) * k_mult)
    n_strips = n_pad // TILE_DIM
    k_tiles = k_pad // TILE_DIM
    total_blocks = n_strips * k_tiles

    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_log, :k_log] = np.where(np.isfinite(arr), arr, np.float32(0.0))

    # Reshape into [n_strips, k_tiles, 16, 16] physical hardware faces.
    faces = w_pad.reshape(n_strips, TILE_DIM, k_tiles, TILE_DIM).transpose(0, 2, 1, 3)
    block_norms = np.linalg.norm(faces.astype(np.float64), axis=(2, 3)).astype(np.float32)

    eff_min_keep = min(int(min_keep_blocks), k_tiles)
    protected = np.zeros((n_strips, k_tiles), dtype=bool)
    if eff_min_keep > 0:
        for s in range(n_strips):
            # Protect the highest-norm eff_min_keep faces in strip s.
            order_desc = np.argsort(-block_norms[s], kind="mergesort")
            protected[s, order_desc[:eff_min_keep]] = True

    droppable: List[Tuple[float, int, int]] = []
    for s in range(n_strips):
        for kt in range(k_tiles):
            if not protected[s, kt]:
                droppable.append((float(block_norms[s, kt]), s, kt))
    droppable.sort(key=lambda item: (item[0], item[1], item[2]))

    target_drop = int(round(float(target_sparsity) * float(total_blocks)))
    actual_drop = min(len(droppable), max(0, target_drop))

    active_mask = np.ones((n_strips, k_tiles), dtype=bool)
    for _norm, s, kt in droppable[:actual_drop]:
        active_mask[s, kt] = False

    per_strip_indices: List[List[int]] = []
    global_indices: List[int] = []
    active_face_list: List[np.ndarray] = []

    for s in range(n_strips):
        strip_idxs: List[int] = []
        for kt in range(k_tiles):
            if active_mask[s, kt]:
                strip_idxs.append(kt)
                global_indices.append(s * k_tiles + kt)
                active_face_list.append(faces[s, kt])
        per_strip_indices.append(strip_idxs)

    if active_face_list:
        active_faces = np.ascontiguousarray(np.stack(active_face_list, axis=0), dtype=np.float32)
    else:
        active_faces = np.zeros((0, TILE_DIM, TILE_DIM), dtype=np.float32)

    active_count = len(global_indices)
    actual_sparsity = 1.0 - (float(active_count) / float(total_blocks))

    return BlockSparseMatrix(
        n_logical=n_log,
        k_logical=k_log,
        n_padded=n_pad,
        k_padded=k_pad,
        n_strips=n_strips,
        k_tiles=k_tiles,
        total_blocks=total_blocks,
        active_blocks=active_count,
        target_sparsity=float(target_sparsity),
        actual_sparsity=actual_sparsity,
        active_block_indices=global_indices,
        per_strip_active_indices=per_strip_indices,
        active_faces=active_faces,
        block_norms=np.ascontiguousarray(block_norms, dtype=np.float32),
        face_bytes=fmt_face_bytes,
    )


@dataclass
class SvdLinearFactors:
    """Tile-aligned truncated low-rank SVD factorization ``W ~= U_factor @ V_factor``.

    Splits ``W [N, K]`` into ``U_factor [N, r]`` and ``V_factor [r, K]`` with
    ``r`` aligned to a multiple of 16 for Blackhole Tensix tiles and strictly
    satisfying ``(K * r + r * N) < 0.85 * (K * N)``.
    """

    u_factor: np.ndarray  # [N, r] FP32
    v_factor: np.ndarray  # [r, K] FP32
    rank: int
    orig_shape: Tuple[int, int]
    rel_error: float
    orig_params: int
    factored_params: int
    param_ratio: float
    byte_reduction_ratio: float
    flop_reduction_ratio: float
    flop_savings_fraction: float

    @property
    def U_factor(self) -> np.ndarray:
        """Alias for ``u_factor`` of shape ``[N, r]``."""
        return self.u_factor

    @property
    def V_factor(self) -> np.ndarray:
        """Alias for ``v_factor`` of shape ``[r, K]``."""
        return self.v_factor

    def reconstruct(self) -> np.ndarray:
        """Reconstruct the low-rank approximation ``U_factor @ V_factor`` of shape ``[N, K]``."""
        return np.ascontiguousarray(np.matmul(self.u_factor, self.v_factor), dtype=np.float32)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Compute factored linear projection ``(x @ V_factor.T) @ U_factor.T``."""
        x_f32 = np.asarray(x, dtype=np.float32)
        h = np.matmul(x_f32, self.v_factor.T)
        return np.ascontiguousarray(np.matmul(h, self.u_factor.T), dtype=np.float32)


def factorize_svd_linear(
    w: np.ndarray,
    max_rel_error: float = 0.05,
    rank: Optional[int] = None,
) -> Optional[SvdLinearFactors]:
    """Factorize an arbitrary ``[N, K]`` linear weight matrix via tile-aligned truncated SVD.

    Selects the minimum rank ``r`` (multiple of 16 for Blackhole tiles) whose
    Frobenius relative error ``||W - U_r V_r||_F / ||W||_F <= max_rel_error``,
    returning ``None`` whenever full rank is cheaper or the factored cost does
    not satisfy ``(K * r + r * N) < 0.85 * (K * N)``.
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"factorize_svd_linear expects non-empty 2D [N, K], got {arr.shape}")
    if max_rel_error < 0.0:
        raise ValueError(f"max_rel_error must be >= 0.0, got {max_rel_error}")

    n, k = arr.shape
    min_dim = min(n, k)
    max_aligned_rank = (min_dim // TILE_DIM) * TILE_DIM
    if max_aligned_rank < TILE_DIM:
        return None

    orig_params = n * k
    cost_limit = SVD_MAX_COST_RATIO * float(orig_params)

    def _is_profitable(r: int) -> bool:
        return (k * r + r * n) < cost_limit

    if rank is not None:
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        aligned_r = ((int(rank) + TILE_DIM - 1) // TILE_DIM) * TILE_DIM
        if aligned_r > max_aligned_rank or not _is_profitable(aligned_r):
            return None
        candidate_ranks = [aligned_r]
    else:
        candidate_ranks = [
            r for r in range(TILE_DIM, max_aligned_rank + 1, TILE_DIM) if _is_profitable(r)
        ]
        if not candidate_ranks:
            return None

    w_f64 = np.where(np.isfinite(arr), arr, np.float32(0.0)).astype(np.float64)
    u, s, vt = np.linalg.svd(w_f64, full_matrices=False)

    s_sq = s * s
    total_energy = float(np.sum(s_sq))

    chosen_r: Optional[int] = None

    if rank is not None:
        chosen_r = candidate_ranks[0]
    else:
        if total_energy == 0.0:
            chosen_r = candidate_ranks[0]
        else:
            for r in candidate_ranks:
                tail_energy = float(np.sum(s_sq[r:]))
                rel_err = float(np.sqrt(tail_energy / total_energy))
                if rel_err <= max_rel_error:
                    chosen_r = r
                    break

    if chosen_r is None:
        return None

    # Balanced sqrt(S) scaling preserves well-conditioned BF16/BFP8 dynamic range.
    sqrt_s = np.sqrt(np.maximum(s[:chosen_r], 0.0))
    u_factor = np.ascontiguousarray((u[:, :chosen_r] * sqrt_s[None, :]).astype(np.float32))
    v_factor = np.ascontiguousarray((sqrt_s[:, None] * vt[:chosen_r, :]).astype(np.float32))

    # Measure actual FP32 reconstruction error so callers see exact realized precision.
    if total_energy > 0.0:
        recon_f64 = u_factor.astype(np.float64) @ v_factor.astype(np.float64)
        realized_err = float(np.linalg.norm(w_f64 - recon_f64) / np.sqrt(total_energy))
    else:
        realized_err = 0.0

    # If caller used automatic error selection, verify FP32 casting didn't push past max_rel_error.
    if rank is None and realized_err > max_rel_error + 1e-6:
        # Advance to next profitable aligned rank if available.
        next_ranks = [r for r in candidate_ranks if r > chosen_r]
        found = False
        for r in next_ranks:
            sqrt_s = np.sqrt(np.maximum(s[:r], 0.0))
            u_try = np.ascontiguousarray((u[:, :r] * sqrt_s[None, :]).astype(np.float32))
            v_try = np.ascontiguousarray((sqrt_s[:, None] * vt[:r, :]).astype(np.float32))
            err_try = float(np.linalg.norm(w_f64 - (u_try.astype(np.float64) @ v_try.astype(np.float64))) / np.sqrt(total_energy))
            if err_try <= max_rel_error:
                chosen_r = r
                u_factor, v_factor = u_try, v_try
                realized_err = err_try
                found = True
                break
        if not found:
            return None

    factored_params = k * chosen_r + chosen_r * n
    param_ratio = float(factored_params) / float(orig_params)
    reduction_ratio = float(orig_params) / float(factored_params)

    return SvdLinearFactors(
        u_factor=u_factor,
        v_factor=v_factor,
        rank=chosen_r,
        orig_shape=(n, k),
        rel_error=realized_err,
        orig_params=orig_params,
        factored_params=factored_params,
        param_ratio=param_ratio,
        byte_reduction_ratio=reduction_ratio,
        flop_reduction_ratio=reduction_ratio,
        flop_savings_fraction=1.0 - param_ratio,
    )
