# SPDX-License-Identifier: Apache-2.0
"""Stage 3/M4: Model-Agnostic Block-16 Walsh-Hadamard Rotation, Native Blackhole
BFP2 (DataFormat=15, 80 B/face) Packing with Diagonal GPTQ, and NF4 SFPLUTFP32 LUT.

Implements hardware-physics-exact sub-4-bit weight compression primitives for
Tenstorrent Blackhole without hardcoding any model names, layer names, or shapes:
  - ``hadamard_16`` & ``apply_block16_hadamard``: orthonormal 16x16 Walsh-Hadamard
    rotation ``H_16`` (``H_16 @ H_16.T == I``, ``det = +-1``) aligning with Blackhole
    16-datum tile faces so ``W @ X == (W @ H_16.T) @ (H_16 @ X)`` while diffusing
    outlier channels across all 16 shared-exponent datums.
  - ``quantize_bfp2_face`` / ``dequantize_bfp2_face`` / ``quantize_bfp2_matrix``:
    exact Blackhole ``BFP2`` (``DataFormat = 15``, 80 bytes per 16x16 face = 16 B
    shared 8-bit biased exponents + 64 B packed 2-bit sign+mantissa datums,
    ``0.3125 B/param``, ``6.4x`` vs BF16, ``3.4x`` vs BFP8), with optional Block-16
    Hadamard rotation and Hessian-weighted block-16 GPTQ error compensation, plus
    Stage 4 ``at-verify-rs`` ``Bfp2SparseSpec`` dictionary emission.
  - ``quantize_nf4_lut``: NormalFloat-4 16-entry codebook mapped cleanly onto the
    Blackhole ``SFPLUTFP32`` 16-entry FP32 hardware lookup table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Blackhole hardware format constants matching Stage 4 at-verify-rs.
BFP2_DATA_FORMAT = 15
BFP2_FACE_BYTES = 80
BF16_FACE_BYTES = 512
BFP8_FACE_BYTES = 272
BFP4_FACE_BYTES = 144
TILE_DIM = 16
K_TILE_MULT = 4
HADAMARD_BLOCK_DIM = 16

# Exact NormalFloat-4 (QLoRA) 16-entry quantile codebook normalized to [-1, +1],
# matching Blackhole SFPLUTFP32 16-entry FP32 lookup table semantics.
NF4_CODEBOOK = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)
_NF4_MIDPOINTS = (0.5 * (NF4_CODEBOOK[:-1] + NF4_CODEBOOK[1:])).astype(np.float32)


def _build_hadamard_16() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return np.ascontiguousarray(h * np.float32(0.25), dtype=np.float32)


_H16_CACHE: np.ndarray = _build_hadamard_16()


def hadamard_16() -> np.ndarray:
    """Return the normalized 16x16 FP32 Sylvester Walsh-Hadamard matrix ``H_16``.

    Satisfies ``H_16 == H_16.T``, ``H_16 @ H_16.T == I_16`` to ``< 1e-6`` (exact
    in IEEE-754 FP32 because ``1/sqrt(16) = 0.25`` is an exact power of two),
    and ``|det(H_16)| == 1``.
    """
    return _H16_CACHE.copy()


def apply_block16_hadamard(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Apply block-wise normalized ``H_16`` along ``axis``, zero-padding to a multiple of 16.

    Because ``H_16`` is symmetric orthonormal (``H_16.T @ H_16 == I_16``), for any
    matrix product ``W @ X`` (or ``X @ W.T``), rotating both operands along the
    contraction axis preserves the product algebraically identically while
    spreading outlier coordinates across all 16 elements of each tile face.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"apply_block16_hadamard requires ndim >= 1, got shape {arr.shape}")

    norm_axis = axis % arr.ndim
    dim = arr.shape[norm_axis]
    if dim == 0:
        return arr.copy()

    moved = np.moveaxis(arr, norm_axis, -1) if norm_axis != arr.ndim - 1 else arr
    pad = (-dim) % HADAMARD_BLOCK_DIM
    if pad:
        pad_width = [(0, 0)] * moved.ndim
        pad_width[-1] = (0, pad)
        moved = np.pad(moved, pad_width, mode="constant", constant_values=0.0)

    lead_shape = moved.shape[:-1]
    padded_dim = moved.shape[-1]
    blocks = moved.reshape(*lead_shape, padded_dim // HADAMARD_BLOCK_DIM, HADAMARD_BLOCK_DIM)
    rotated = np.matmul(blocks, _H16_CACHE.T).reshape(*lead_shape, padded_dim)
    out = np.moveaxis(rotated, -1, norm_axis) if norm_axis != arr.ndim - 1 else rotated
    return np.ascontiguousarray(out, dtype=np.float32)


def _select_bfp2_row_exps_and_codes(
    face: np.ndarray,
    col_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select MSE-optimal Blackhole BFP2 shared exponents and 2-bit codes per row."""
    max_abs = np.max(np.abs(face), axis=1)  # [16]
    nonzero_row = max_abs > np.float32(2.0 ** -126)

    safe_max = np.where(nonzero_row, max_abs, np.float32(1.0))
    e_base = np.floor(np.log2(safe_max)).astype(np.int32) + 127  # [16]

    offsets = np.array([-2, -1, 0, 1], dtype=np.int32)
    cand_e = np.clip(e_base[:, None] + offsets[None, :], 1, 254)  # [16, 4]
    cand_s = np.ldexp(np.ones((16, 4), dtype=np.float32), cand_e - 127)  # [16, 4]

    abs_f = np.abs(face)[:, None, :]  # [16, 1, 16]
    mag = (abs_f >= (np.float32(0.5) * cand_s[:, :, None]))  # [16, 4, 16] bool
    sign_f = np.where(face < 0.0, np.float32(-1.0), np.float32(1.0))[:, None, :]
    recon = np.where(mag, sign_f * cand_s[:, :, None], np.float32(0.0))

    sq_err = (face[:, None, :] - recon) ** 2
    if col_weights is not None:
        sq_err = sq_err * col_weights[None, None, :]
    mse = np.sum(sq_err, axis=2)  # [16, 4]

    best_k = np.argmin(mse, axis=1)  # [16]
    row_idx = np.arange(16)
    best_e = np.where(nonzero_row, cand_e[row_idx, best_k], 0).astype(np.uint8)
    best_mag = np.where(nonzero_row[:, None], mag[row_idx, best_k, :], False)
    sign_bit = (best_mag & (face < 0.0)).astype(np.uint8)
    codes = ((sign_bit << np.uint8(1)) | best_mag.astype(np.uint8)).astype(np.uint8)
    return best_e, codes


def _pack_bfp2_exps_and_codes(exps: np.ndarray, codes: np.ndarray) -> bytes:
    """Pack 16 exponent bytes + [16, 16] 2-bit codes into exact 80-byte Blackhole face."""
    d0 = codes[:, 0::4]
    d1 = codes[:, 1::4]
    d2 = codes[:, 2::4]
    d3 = codes[:, 3::4]
    packed_datums = (d0 | (d1 << np.uint8(2)) | (d2 << np.uint8(4)) | (d3 << np.uint8(6))).astype(
        np.uint8
    )
    return (
        np.ascontiguousarray(exps, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(packed_datums, dtype=np.uint8).tobytes()
    )


def _quantize_bfp2_face_with_gptq(
    face: np.ndarray,
    h_block_f64: np.ndarray,
    u_chol: np.ndarray,
    col_weights: np.ndarray,
) -> bytes:
    """Block-16 Hessian-weighted GPTQ quantization with monotone loss guarantee per row."""
    base_exps, base_codes = _select_bfp2_row_exps_and_codes(face, col_weights=col_weights)
    base_scale = np.where(
        base_exps > 0,
        np.ldexp(np.ones(16, dtype=np.float32), base_exps.astype(np.int32) - 127),
        np.float32(0.0),
    )

    # Sequential column-wise GPTQ compensation within each 16-column tile face.
    w_work = face.astype(np.float64, copy=True)
    gptq_codes = np.zeros((16, 16), dtype=np.uint8)
    q_mat = np.zeros((16, 16), dtype=np.float64)
    scales_f64 = base_scale.astype(np.float64)

    for j in range(16):
        col = w_work[:, j]
        mag = (scales_f64 > 0.0) & (np.abs(col) >= 0.5 * scales_f64)
        neg = mag & (col < 0.0)
        q_col = np.where(mag, np.where(neg, -scales_f64, scales_f64), 0.0)
        q_mat[:, j] = q_col
        gptq_codes[:, j] = ((neg.astype(np.uint8) << np.uint8(1)) | mag.astype(np.uint8))
        if j < 15:
            diag_u = u_chol[j, j]
            if diag_u > 0.0:
                err_scaled = (col - q_col) / diag_u
                w_work[:, j + 1 :] -= err_scaled[:, None] * u_chol[j, j + 1 :][None, :]

    # Compare quadratic Hessian loss (f - q) @ H_b @ (f - q)^T per row and pick the better code.
    f64 = face.astype(np.float64)
    base_mag = (base_codes & np.uint8(1)) != 0
    base_neg = (base_codes & np.uint8(2)) != 0
    q_base = np.where(base_mag, np.where(base_neg, -scales_f64[:, None], scales_f64[:, None]), 0.0)

    diff_base = f64 - q_base
    diff_gptq = f64 - q_mat
    loss_base = np.sum((diff_base @ h_block_f64) * diff_base, axis=1)
    loss_gptq = np.sum((diff_gptq @ h_block_f64) * diff_gptq, axis=1)
    use_gptq = loss_gptq < loss_base
    final_codes = np.where(use_gptq[:, None], gptq_codes, base_codes)
    return _pack_bfp2_exps_and_codes(base_exps, final_codes)


def quantize_bfp2_face(face_16x16: np.ndarray) -> bytes:
    """Quantize a single ``[16, 16]`` FP32 face to exact 80-byte Blackhole BFP2.

    Layout (``DataFormat = 15``):
      - Bytes ``[0..16)``: 16 shared 8-bit biased exponents (bias 127), one per row.
      - Bytes ``[16..80)``: 64 bytes of packed 2-bit sign+mantissa datums (4 datums
        per byte LSB-first; bit 1 = sign, bit 0 = 1-bit mantissa).
    """
    face = np.asarray(face_16x16, dtype=np.float32)
    if face.shape != (TILE_DIM, TILE_DIM):
        raise ValueError(f"quantize_bfp2_face expects shape (16, 16), got {face.shape}")
    face = np.where(np.isfinite(face), face, np.float32(0.0))
    exps, codes = _select_bfp2_row_exps_and_codes(face)
    blob = _pack_bfp2_exps_and_codes(exps, codes)
    assert len(blob) == BFP2_FACE_BYTES
    return blob


def dequantize_bfp2_face(blob: bytes) -> np.ndarray:
    """Dequantize an exact 80-byte Blackhole BFP2 face to ``[16, 16]`` FP32."""
    if len(blob) != BFP2_FACE_BYTES:
        raise ValueError(f"dequantize_bfp2_face expects exactly {BFP2_FACE_BYTES} bytes, got {len(blob)}")
    raw = np.frombuffer(blob, dtype=np.uint8)
    exps = raw[:16].astype(np.int32)
    packed = raw[16:80].reshape(16, 4)

    dat = np.empty((16, 16), dtype=np.uint8)
    dat[:, 0::4] = packed & np.uint8(0x03)
    dat[:, 1::4] = (packed >> np.uint8(2)) & np.uint8(0x03)
    dat[:, 2::4] = (packed >> np.uint8(4)) & np.uint8(0x03)
    dat[:, 3::4] = (packed >> np.uint8(6)) & np.uint8(0x03)

    mag = (dat & np.uint8(0x01)) != 0
    neg = (dat & np.uint8(0x02)) != 0
    scale = np.where(
        exps > 0,
        np.ldexp(np.ones(16, dtype=np.float32), exps - 127),
        np.float32(0.0),
    ).astype(np.float32)
    signed_scale = np.where(neg, -scale[:, None], scale[:, None])
    out = np.where(mag, signed_scale, np.float32(0.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def pack_bfp2_strip_16(w_rows: np.ndarray, k_padded: int) -> bytes:
    """Pack a ``[16, k_padded]`` FP32 strip into concatenated 80-byte Blackhole BFP2 faces."""
    arr = np.asarray(w_rows, dtype=np.float32)
    if arr.shape != (TILE_DIM, k_padded) or k_padded <= 0 or (k_padded % TILE_DIM) != 0:
        raise ValueError(f"Expected shape (16, k_padded) with k_padded % 16 == 0, got {arr.shape}")
    k_tiles = k_padded // TILE_DIM
    return b"".join(
        quantize_bfp2_face(arr[:, kt * TILE_DIM : (kt + 1) * TILE_DIM])
        for kt in range(k_tiles)
    )


def dequant_bfp2_strip_16(strip: bytes, k_padded: int) -> np.ndarray:
    """Dequantize a packed Blackhole BFP2 strip into ``[16, k_padded]`` FP32."""
    k_tiles = k_padded // TILE_DIM
    expected = k_tiles * BFP2_FACE_BYTES
    if len(strip) != expected:
        raise ValueError(f"Expected {expected} bytes for {k_tiles} BFP2 faces, got {len(strip)}")
    out = np.empty((TILE_DIM, k_padded), dtype=np.float32)
    for kt in range(k_tiles):
        off = kt * BFP2_FACE_BYTES
        out[:, kt * TILE_DIM : (kt + 1) * TILE_DIM] = dequantize_bfp2_face(
            strip[off : off + BFP2_FACE_BYTES]
        )
    return out


@dataclass
class Bfp2WeightPack:
    """Packed Blackhole BFP2 weight matrix with optional ``H_16`` rotation and GPTQ."""

    n_logical: int
    k_logical: int
    n_padded: int
    k_padded: int
    n_strips: int
    k_tiles: int
    strip_bytes: int
    use_hadamard: bool
    hadamard_block_dim: int
    use_gptq_diag: bool
    packed_strips: List[bytes]
    total_bytes: int
    bf16_bytes: int
    bfp8_bytes: int
    compression_vs_bf16: float
    compression_vs_bfp8: float
    bytes_per_param: float

    @property
    def compression_ratio(self) -> float:
        """Compression ratio relative to BF16 (exact 6.4x on padded faces)."""
        return self.compression_vs_bf16

    @property
    def total_blocks(self) -> int:
        """Total number of 16x16 hardware faces in the packed matrix."""
        return self.n_strips * self.k_tiles

    def dequantize_rotated(self) -> np.ndarray:
        """Dequantize all strips to ``[n_padded, k_padded]`` FP32 in the packed basis."""
        out = np.empty((self.n_padded, self.k_padded), dtype=np.float32)
        for s, strip in enumerate(self.packed_strips):
            out[s * TILE_DIM : (s + 1) * TILE_DIM, :] = dequant_bfp2_strip_16(strip, self.k_padded)
        return out

    def dequantize(self) -> np.ndarray:
        """Dequantize to ``[n_logical, k_logical]`` FP32 in the original unrotated basis."""
        w_q = self.dequantize_rotated()
        if self.use_hadamard:
            # H_16 is symmetric orthogonal: (W @ H_16.T) @ H_16 == W.
            w_q = apply_block16_hadamard(w_q, axis=-1)
        return np.ascontiguousarray(w_q[: self.n_logical, : self.k_logical], dtype=np.float32)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Compute ``x @ W_q.T`` matching hardware execution (online ``H_16`` on ``x``)."""
        x_f32 = np.asarray(x, dtype=np.float32)
        if x_f32.shape[-1] != self.k_logical:
            raise ValueError(f"Input last dim {x_f32.shape[-1]} != weight k_logical {self.k_logical}")
        pad_k = self.k_padded - self.k_logical
        if pad_k > 0:
            pad_w = [(0, 0)] * x_f32.ndim
            pad_w[-1] = (0, pad_k)
            x_pad = np.pad(x_f32, pad_w, mode="constant", constant_values=0.0)
        else:
            x_pad = x_f32
        if self.use_hadamard:
            x_pad = apply_block16_hadamard(x_pad, axis=-1)
        w_rot = self.dequantize_rotated()
        y = np.matmul(x_pad, w_rot.T)
        return np.ascontiguousarray(y[..., : self.n_logical], dtype=np.float32)

    def to_verifier_dict(
        self,
        layer_name: str = "bfp2_layer",
        active_blocks: Optional[int] = None,
        block_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Emit Stage 4 ``at-verify-rs`` ``Bfp2SparseSpec`` dictionary."""
        tot = self.total_blocks
        act = tot if active_blocks is None else int(active_blocks)
        spec_dict: Dict[str, Any] = {
            "layer_name": str(layer_name),
            "weight_fmt": BFP2_DATA_FORMAT,
            "total_blocks": int(tot),
            "active_blocks": int(act),
            "hadamard_block_dim": int(self.hadamard_block_dim),
            "strip_bytes": int(self.strip_bytes),
            "k_tiles": int(self.k_tiles),
        }
        if block_indices is not None:
            spec_dict["block_indices"] = [int(i) for i in block_indices]
        return spec_dict


def quantize_bfp2_matrix(
    w: np.ndarray,
    use_hadamard: bool = True,
    use_gptq_diag: bool = False,
    hessian_diag: Optional[np.ndarray] = None,
) -> Bfp2WeightPack:
    """Pack an arbitrary ``[N, K]`` FP32 weight matrix into Blackhole BFP2 strips.

    Pads ``N`` to a multiple of 16 and ``K`` to a multiple of 64 (``k_tiles >= 4``
    and ``k_tiles % 4 == 0``, matching Blackhole's BFP ``K_TILE_MULT = 4``),
    optionally applying orthonormal Block-16 Walsh-Hadamard rotation and
    Hessian-weighted block-16 GPTQ error compensation.
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"quantize_bfp2_matrix expects non-empty 2D [N, K], got {arr.shape}")

    n_log, k_log = arr.shape
    n_pad = ((n_log + TILE_DIM - 1) // TILE_DIM) * TILE_DIM
    k_mult = TILE_DIM * K_TILE_MULT
    k_pad = max(k_mult, ((k_log + k_mult - 1) // k_mult) * k_mult)
    n_strips = n_pad // TILE_DIM
    k_tiles = k_pad // TILE_DIM
    strip_bytes = k_tiles * BFP2_FACE_BYTES

    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_log, :k_log] = np.where(np.isfinite(arr), arr, np.float32(0.0))

    w_work = apply_block16_hadamard(w_pad, axis=-1) if use_hadamard else w_pad

    # Prepare diagonal Hessian curvature weights for optional GPTQ error compensation.
    h_pad = np.ones(k_pad, dtype=np.float64)
    if hessian_diag is not None:
        h_in = np.asarray(hessian_diag, dtype=np.float64).ravel()
        if h_in.size not in (k_log, k_pad):
            raise ValueError(
                f"hessian_diag length {h_in.size} must match k_logical={k_log} or k_padded={k_pad}"
            )
        h_clean = np.where(np.isfinite(h_in) & (h_in > 0.0), h_in, 1e-6)
        h_pad[: h_clean.size] = h_clean

    # Precompute block-16 rotated Hessians and GPTQ Cholesky factors once across all strips.
    block_gptq_info: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
    if use_gptq_diag:
        h16_f64 = _H16_CACHE.astype(np.float64)
        eye16 = np.eye(TILE_DIM, dtype=np.float64)
        block_gptq_info = []
        for kt in range(k_tiles):
            h_blk = h_pad[kt * TILE_DIM : (kt + 1) * TILE_DIM]
            damp = max(1e-6, 0.01 * float(np.mean(h_blk)))
            if use_hadamard:
                # Cov(H_16 @ x_b) = H_16 @ diag(h_b) @ H_16.T (full SPD 16x16 block).
                h_mat = (h16_f64 * h_blk[None, :]) @ h16_f64.T + damp * eye16
            else:
                h_mat = np.diag(h_blk) + damp * eye16
            h_inv = np.linalg.inv(h_mat)
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_chol = np.linalg.cholesky(h_inv).T
            col_w = np.diag(h_mat).astype(np.float32)
            block_gptq_info.append((h_mat, u_chol, col_w))

    packed_strips: List[bytes] = []
    for s in range(n_strips):
        r0 = s * TILE_DIM
        r1 = r0 + TILE_DIM
        faces_bytes: List[bytes] = []
        for kt in range(k_tiles):
            c0 = kt * TILE_DIM
            c1 = c0 + TILE_DIM
            face = w_work[r0:r1, c0:c1]
            if block_gptq_info is not None:
                h_mat, u_chol, col_w = block_gptq_info[kt]
                faces_bytes.append(_quantize_bfp2_face_with_gptq(face, h_mat, u_chol, col_w))
            else:
                faces_bytes.append(quantize_bfp2_face(face))
        strip_blob = b"".join(faces_bytes)
        assert len(strip_blob) == strip_bytes
        packed_strips.append(strip_blob)

    total_bytes = n_strips * strip_bytes
    bf16_bytes = n_strips * k_tiles * BF16_FACE_BYTES
    bfp8_bytes = n_strips * k_tiles * BFP8_FACE_BYTES

    return Bfp2WeightPack(
        n_logical=n_log,
        k_logical=k_log,
        n_padded=n_pad,
        k_padded=k_pad,
        n_strips=n_strips,
        k_tiles=k_tiles,
        strip_bytes=strip_bytes,
        use_hadamard=bool(use_hadamard),
        hadamard_block_dim=HADAMARD_BLOCK_DIM if use_hadamard else 0,
        use_gptq_diag=bool(use_gptq_diag),
        packed_strips=packed_strips,
        total_bytes=total_bytes,
        bf16_bytes=bf16_bytes,
        bfp8_bytes=bfp8_bytes,
        compression_vs_bf16=float(bf16_bytes) / float(total_bytes),
        compression_vs_bfp8=float(bfp8_bytes) / float(total_bytes),
        bytes_per_param=float(BFP2_FACE_BYTES) / float(TILE_DIM * TILE_DIM),
    )


@dataclass
class Nf4LutPack:
    """NormalFloat-4 quantized tensor targeting Blackhole ``SFPLUTFP32`` 16-entry LUT."""

    orig_shape: Tuple[int, ...]
    padded_last_dim: int
    group_size: int
    codebook: np.ndarray
    packed_indices: bytes
    scales: np.ndarray
    total_bytes: int
    bf16_bytes: int
    compression_vs_bf16: float

    def sfplutfp32_table(self) -> List[float]:
        """Return the 16 FP32 LUT entries formatted for Blackhole ``SFPLUTFP32``."""
        return [float(v) for v in self.codebook.tolist()]

    def dequantize(self) -> np.ndarray:
        """Reconstruct FP32 tensor via 16-entry ``SFPLUTFP32`` LUT lookup and group scaling."""
        lead_shape = self.orig_shape[:-1]
        n_groups = self.padded_last_dim // self.group_size
        n_elems = int(np.prod(lead_shape, dtype=np.int64)) * self.padded_last_dim if lead_shape else self.padded_last_dim
        packed = np.frombuffer(self.packed_indices, dtype=np.uint8)
        lo = packed & np.uint8(0x0F)
        hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
        unpacked = np.empty(packed.size * 2, dtype=np.uint8)
        unpacked[0::2] = lo
        unpacked[1::2] = hi
        idx = unpacked[:n_elems].reshape(*lead_shape, n_groups, self.group_size)
        vals = self.codebook[idx] * self.scales[..., None]
        full = vals.reshape(*lead_shape, self.padded_last_dim)
        return np.ascontiguousarray(full[..., : self.orig_shape[-1]], dtype=np.float32)


def quantize_nf4_lut(w: np.ndarray, group_size: int = 16) -> Nf4LutPack:
    """Quantize an arbitrary FP32 tensor with NormalFloat-4 for Blackhole ``SFPLUTFP32``.

    Groups values along the last dimension into blocks of ``group_size`` (default 16,
    matching Blackhole tile faces), normalizes by per-group absmax, maps each value
    to the nearest 4-bit entry in ``NF4_CODEBOOK``, and packs two 4-bit indices per byte.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim < 1 or arr.size == 0:
        raise ValueError(f"quantize_nf4_lut expects non-empty tensor, got shape {arr.shape}")

    arr = np.where(np.isfinite(arr), arr, np.float32(0.0))
    orig_shape = tuple(int(d) for d in arr.shape)
    last_dim = orig_shape[-1]
    pad = (-last_dim) % group_size
    if pad:
        pad_w = [(0, 0)] * arr.ndim
        pad_w[-1] = (0, pad)
        arr_pad = np.pad(arr, pad_w, mode="constant", constant_values=0.0)
    else:
        arr_pad = arr

    padded_last = arr_pad.shape[-1]
    lead_shape = orig_shape[:-1]
    n_groups = padded_last // group_size
    grouped = arr_pad.reshape(*lead_shape, n_groups, group_size)

    scales = np.max(np.abs(grouped), axis=-1).astype(np.float32)
    safe_scales = np.where(scales > 0.0, scales, np.float32(1.0))
    normed = np.where(scales[..., None] > 0.0, grouped / safe_scales[..., None], np.float32(0.0))

    idx = np.searchsorted(_NF4_MIDPOINTS, normed, side="right").astype(np.uint8)
    flat = idx.ravel()
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    packed = (flat[0::2] | (flat[1::2] << np.uint8(4))).astype(np.uint8).tobytes()

    # Hardware footprint: packed 4-bit indices + BF16 group scales (2 B/group) + 16-entry FP32 LUT (64 B).
    scale_bytes = int(scales.size) * 2
    lut_bytes = 16 * 4
    total_bytes = len(packed) + scale_bytes + lut_bytes
    bf16_bytes = int(arr_pad.size) * 2

    return Nf4LutPack(
        orig_shape=orig_shape,
        padded_last_dim=padded_last,
        group_size=int(group_size),
        codebook=NF4_CODEBOOK.copy(),
        packed_indices=packed,
        scales=np.ascontiguousarray(scales, dtype=np.float32),
        total_bytes=total_bytes,
        bf16_bytes=bf16_bytes,
        compression_vs_bf16=float(bf16_bytes) / float(total_bytes),
    )
