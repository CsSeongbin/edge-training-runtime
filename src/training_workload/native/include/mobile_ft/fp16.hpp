#pragma once
#include <bit>
#include <cmath>
#include <cstdint>

namespace llama_train {
inline uint16_t to_half(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000, mantissa = bits & 0x7fffff;
    const int exponent = int((bits >> 23) & 255) - 127;
    if (exponent >= 16) return uint16_t(sign | 0x7c00 | (exponent == 128 && mantissa ? 0x200 : 0));
    if (exponent < -25) return uint16_t(sign);
    const unsigned shift = exponent < -14 ? unsigned(-exponent - 1) : 13;
    const uint32_t fraction = exponent < -14 ? mantissa | 0x800000 : mantissa;
    const uint32_t rounded = (fraction + (1u << (shift - 1)) - 1 + ((fraction >> shift) & 1)) >> shift;
    const uint32_t bias = exponent < -14 ? 0u : uint32_t(exponent + 15) << 10;
    return uint16_t(sign | (bias + rounded));
}

inline float from_half(uint16_t value) {
    const int exp = (value >> 10) & 31;
    const int mantissa = value & 1023;
    float f = exp == 31 ? (mantissa ? NAN : INFINITY) :
              exp == 0 ? std::ldexp(float(mantissa), -24) :
                         std::ldexp(float(mantissa + 1024), exp - 25);
    return value & 0x8000 ? -f : f;
}
}
