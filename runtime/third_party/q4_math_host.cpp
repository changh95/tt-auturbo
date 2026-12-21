// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host's side of q4_math.h: the BRISC FPU's add, subtract, multiply and fused multiply-add, as tt-lab models them
// (tt_backend.cpp: the SFPU's MAD, which the BRISC shares).

#include "q4_math.h"

#include <bit>
#include <cstdint>

namespace {

uint32_t proxy_denormals_as_zeros(uint32_t value) {
    if ((value & 0x7FFFFFFFu) < 0x800000u) {
        value &= 0x80000000u;
    }
    return value;
}

uint32_t sfpu_mul_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    ret = proxy_denormals_as_zeros(ret);
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    if (!(ret & 0x7FFFFFFFu) && !(a_exp && b_exp && ((a_exp + b_exp) >= 127u))) {
        ret = 0;
    }
    return ret;
}

[[maybe_unused]] uint32_t sfpu_add_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    const uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(ret);
}

uint32_t sfpu_mad_bh(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    const uint32_t c_exp = (c >> 23) & 255u;
    const uint32_t product_sign = (a ^ b) & 0x80000000u;
    const uint32_t c_sign = c & 0x80000000u;
    const int32_t product_exp = int32_t(a_exp + b_exp) - 127;

    if ((a_exp == 255u) || (b_exp == 255u) || (c_exp == 255u) || (product_exp >= 255)) {
        const bool invalid_product = ((a & 0x7FFFFFFFu) > 0x7F800000u) || ((b & 0x7FFFFFFFu) > 0x7F800000u) ||
                                     ((a_exp == 255u) && !b_exp) || ((b_exp == 255u) && !a_exp);
        const bool product_inf = (a_exp == 255u) || (b_exp == 255u);
        if (invalid_product || ((c & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((c_exp == 255u) && product_inf && (c_sign != product_sign))) {
            return 0x7FC00000u;
        }
        return (c_exp == 255u) ? c : (product_sign | 0x7F800000u);
    }

    uint32_t product_man = 0;
    if (!a_exp || !b_exp || (product_exp < 0)) {
        return c_exp ? c : c_sign & product_sign;
    } else {
        const uint64_t product = uint64_t((a & 0x7FFFFFu) | 0x800000u) * ((b & 0x7FFFFFu) | 0x800000u);
        product_man = uint32_t(product >> 20) | ((product & 0xFFFFFu) != 0);
    }

    uint32_t c_man = c_exp ? ((c & 0x7FFFFFu) | 0x800000u) << 3 : 0;
    int32_t aligned_exp = product_exp;
    if (product_exp < int32_t(c_exp)) {
        const uint32_t shift = c_exp - uint32_t(product_exp);
        const uint32_t original = product_man;
        product_man = (shift < 28u) ? (product_man >> shift) : 0;
        if (product_man) {
            product_man |= ((product_man << shift) != original);
        }
        aligned_exp = int32_t(c_exp);
    } else if (product_exp > int32_t(c_exp)) {
        const uint32_t shift = uint32_t(product_exp) - c_exp;
        const uint32_t original = c_man;
        c_man = (shift < 27u) ? (c_man >> shift) : 0;
        if (c_man) {
            c_man |= ((c_man << shift) != original);
        }
    }

    const int32_t sum =
        (product_sign ? -int32_t(product_man) : int32_t(product_man)) + (c_sign ? -int32_t(c_man) : int32_t(c_man));
    if (sum == 0) {
        return product_sign & c_sign;
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(double(sum)) + ((uint64_t(aligned_exp) - 153u) << 52);
    const uint32_t ret = std::bit_cast<uint32_t>(float(std::bit_cast<double>(result64)));
    return (ret & 0x7F800000u) ? ret : (ret & 0x80000000u);
}


} // namespace

uint32_t q4_sfpu_mad(uint32_t a, uint32_t b, uint32_t c) {
    return sfpu_mad_bh(a, b, c);
}

uint32_t q4_sfpu_mul(uint32_t a, uint32_t b) {
    return sfpu_mul_bh(a, b);
}

float q4_fma(float a, float b, float c) {
    return std::bit_cast<float>(sfpu_mad_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c)));
}

float q4_add(float a, float b) {
    return q4_fma(a, 1.0f, b);
}

float q4_sub(float a, float b) {
    return q4_fma(a, 1.0f, std::bit_cast<float>(std::bit_cast<uint32_t>(b) ^ 0x80000000u));
}

float q4_mul(float a, float b) {
    const uint32_t zero = (std::bit_cast<uint32_t>(a) ^ std::bit_cast<uint32_t>(b)) & 0x80000000u;
    return std::bit_cast<float>(sfpu_mad_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), zero));
}
