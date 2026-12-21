// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// 16x16 face / strip geometry shared between host matvec proxy, weight packer, and firmware.
#define TT_MVMUL_TILE_DIM 16u
#define TT_MVMUL_BF16_A_TILE_BYTES 512u
#define TT_MVMUL_BFP8_TILE_EXP_BYTES 16u
#define TT_MVMUL_BFP8_TILE_DATUM_BYTES 256u
#define TT_MVMUL_BFP8_TILE_BYTES 272u
#define TT_MVMUL_BFP4_TILE_EXP_BYTES 16u
#define TT_MVMUL_BFP4_TILE_DATUM_BYTES 128u
#define TT_MVMUL_BFP4_TILE_BYTES 144u

// Legacy defaults referenced by tt_matvec_bfp8 (unused by pi05 chunked paths).
#define TT_MVMUL_K_TILES 180u
#define TT_BFP8_STRIP_EXP_BYTES (TT_MVMUL_K_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES)
