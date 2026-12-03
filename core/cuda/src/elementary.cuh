// The C library's log, exp and pow on the device (ADR-018 D; Alex's answer 2,
// 2026-11-29): a device form of Arm's optimized-routines, from which glibc's
// double precision log, exp and pow are built, at the commit pinned in
// core/cuda/third_party/optimized-routines/README.md (math/log.c, exp.c, pow.c,
// pow_common.h, math_err.c), with its tables (elementary_tables.cuh, generated
// from Arm's data files).
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
// The algorithms and their constants: Copyright (c) 2018-2026, Arm Limited.
// This device form: the CFD clean room project, under the same licence.
//
// The goal is every bit of this machine's C library, the one the CPU core calls
// (elementary.hpp), not only Arm's accuracy. glibc picks a variant of each
// function when it loads: on a processor with FMA and AVX2, as this one, the
// variant built with -mfma, where Arm's `HAVE_FAST_FMA` paths are taken and GCC
// fuses a multiply into the add that reads it where its rules allow. The
// fused operations are therefore not only Arm's explicit `fma` calls. Each
// `__fma_rn` below is one fused instruction of the installed library's variant,
// found in its disassembly (docs/reports/phase6_device_elementary.md, section 1,
// with the instruction's address), and every other operation is one rounding,
// as the build's --fmad=false keeps it. Where GCC did not fuse (a product read
// in another basic block, exp's and pow's subnormal ranges), the product is
// rounded on its own here too.
//
// Two differences from the C library that no bit of a finite result shows: the
// errno and the floating-point exceptions are not set, and a NaN result is the
// device's own NaN, which the tests compare by its being a NaN (ADR-018 C, the
// rule of round 1 of prompt 103).

#pragma once

#include <cstdint>

#include "elementary_tables.cuh"

namespace cfdcore::cuda::elementary {

namespace form {

__device__ __forceinline__ std::uint64_t as_bits(double x) {
    return static_cast<std::uint64_t>(__double_as_longlong(x));
}
__device__ __forceinline__ double as_double(std::uint64_t b) {
    return __longlong_as_double(static_cast<long long>(b));
}
__device__ __forceinline__ double constant(const std::uint64_t* table, int k) {
    return as_double(table[k]);
}

// exp_data's constants by name (elementary_tables.cuh).
__device__ __forceinline__ double inv_ln2_n() { return constant(tables::exp_constants, 0); }
__device__ __forceinline__ double shift() { return constant(tables::exp_constants, 1); }
__device__ __forceinline__ double neg_ln2_hi_n() { return constant(tables::exp_constants, 2); }
__device__ __forceinline__ double neg_ln2_lo_n() { return constant(tables::exp_constants, 3); }
// C2 to C5 are poly[0] to poly[3] (EXP_POLY_ORDER 5).
__device__ __forceinline__ double c(int k) { return constant(tables::exp_constants, 4 + k - 2); }

constexpr int exp_table_bits = 7;
constexpr std::uint64_t exp_n = 1ULL << exp_table_bits;

// math_err.c: the overflow and the underflow by a product, the division by zero,
// the invalid operation.
__device__ __forceinline__ double xflow(std::uint32_t sign, double y) {
    return (sign != 0 ? -y : y) * y;
}
__device__ __forceinline__ double uflow(std::uint32_t sign) { return xflow(sign, 0x1p-767); }
__device__ __forceinline__ double oflow(std::uint32_t sign) { return xflow(sign, 0x1p769); }
// The division by zero's result, the infinity of the sign: Arm's
// (sign ? -1.0 : 1.0) / 0.0, whose constant divisor nvcc refuses.
__device__ __forceinline__ double divzero(std::uint32_t sign) {
    return as_double(sign != 0 ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL);
}
__device__ __forceinline__ double invalid(double x) { return (x - x) / (x - x); }

// math_config.h, IEEE 754-2008's signalling NaN.
__device__ __forceinline__ bool issignaling(double x) {
    return 2 * (as_bits(x) ^ 0x0008000000000000ULL) > 2 * 0x7ff8000000000000ULL;
}

__device__ __forceinline__ std::uint32_t top12(double x) {
    return static_cast<std::uint32_t>(as_bits(x) >> 52);
}

// exp.c's specialcase: the result scale (1 + tmp) where the scale's exponent
// may have left its range. k > 0: the fused form (0x79d1a). k < 0: the
// product scale * tmp is read twice, once in another basic block, and GCC
// rounded it on its own (0x79c86).
__device__ __forceinline__ double exp_special(double tmp, std::uint64_t sbits, std::uint64_t ki) {
    if ((ki & 0x80000000ULL) == 0) {
        sbits -= 1009ULL << 52;
        const double scale = as_double(sbits);
        return 0x1p1009 * __fma_rn(scale, tmp, scale);
    }
    sbits += 1022ULL << 52;
    const double scale = as_double(sbits);
    const double product = scale * tmp;
    double y = scale + product;
    if (y < 1.0) {
        double lo = scale - y + product;
        const double hi = 1.0 + y;
        lo = 1.0 - hi + y + lo;
        y = (hi + lo) - 1.0;
        if (y == 0.0) {
            y = 0.0;
        }
    }
    return 0x1p-1022 * y;
}

// pow.c's specialcase, which keeps the sign of a negative result: as exp's,
// the product of k < 0 rounded on its own (0x7a586).
__device__ __forceinline__ double pow_special(double tmp, std::uint64_t sbits, std::uint64_t ki) {
    if ((ki & 0x80000000ULL) == 0) {
        sbits -= 1009ULL << 52;
        const double scale = as_double(sbits);
        return __fma_rn(scale, tmp, scale) * 0x1p1009;
    }
    sbits += 1022ULL << 52;
    const double scale = as_double(sbits);
    const double product = scale * tmp;
    double y = scale + product;
    if (fabs(y) < 1.0) {
        double one = 1.0;
        if (y < 0.0) {
            one = -1.0;
        }
        double lo = scale - y + product;
        const double hi = one + y;
        lo = one - hi + y + lo;
        y = (hi + lo) - one;
        if (y == 0.0) {
            y = as_double(sbits & 0x8000000000000000ULL);
        }
    }
    return 0x1p-1022 * y;
}

// exp.c's and pow.c's exp_inline: sign exp(x + xtail), the sign set by
// sign_bias (0, or SIGN_BIAS for pow's negative results). `has_tail` is false
// for exp, whose xtail is the constant 0 and is not added (Arm's
// __builtin_constant_p test). Fused as the variants are: z + Shift (0x79b91,
// 0x7a364), both parts of r (0x79bba and 0x79bc9, 0x7a385 and 0x7a395), the
// polynomial's three (0x79bd9, 0x79c03, 0x79c0c; 0x7a3bc, 0x7a3dc, 0x7a3e5)
// and scale + scale tmp (0x79c1a, 0x7a3f7).
template <bool Pow>
__device__ __forceinline__ double exp_inline(double x, double xtail, std::uint32_t sign_bias) {
    std::uint32_t abstop = top12(x) & 0x7ff;
    // top12(0x1p-54) = 0x3c9, top12(512.0) = 0x408, top12(1024.0) = 0x409.
    if (abstop - 0x3c9u >= 0x408u - 0x3c9u) {
        if (abstop - 0x3c9u >= 0x80000000u) {
            const double one = 1.0 + x;
            if constexpr (Pow) {
                return sign_bias != 0 ? -one : one;
            } else {
                return one;
            }
        }
        if (abstop >= 0x409u) {
            if constexpr (!Pow) {
                if (as_bits(x) == 0xfff0000000000000ULL) {
                    return 0.0;
                }
                if (abstop >= 0x7ffu) {
                    return 1.0 + x;
                }
            }
            if ((as_bits(x) >> 63) != 0) {
                return uflow(sign_bias);
            }
            return oflow(sign_bias);
        }
        abstop = 0;
    }
    double kd = __fma_rn(inv_ln2_n(), x, shift());
    const std::uint64_t ki = as_bits(kd);
    kd = kd - shift();
    double r = __fma_rn(kd, neg_ln2_lo_n(), __fma_rn(kd, neg_ln2_hi_n(), x));
    if constexpr (Pow) {
        r = r + xtail;
    }
    const std::uint64_t idx = 2 * (ki % exp_n);
    const std::uint64_t top = (ki + sign_bias) << (52 - exp_table_bits);
    const double tail = as_double(tables::exp_table[idx]);
    const std::uint64_t sbits = tables::exp_table[idx + 1] + top;
    const double r2 = r * r;
    const double tmp =
        __fma_rn(r2 * r2, __fma_rn(r, c(5), c(4)), __fma_rn(r2, __fma_rn(r, c(3), c(2)), tail + r));
    if (abstop == 0) {
        if constexpr (Pow) {
            return pow_special(tmp, sbits, ki);
        } else {
            return exp_special(tmp, sbits, ki);
        }
    }
    const double scale = as_double(sbits);
    return __fma_rn(scale, tmp, scale);
}

// log_data's constants by name.
__device__ __forceinline__ double log_ln2_hi() { return constant(tables::log_constants, 0); }
__device__ __forceinline__ double log_ln2_lo() { return constant(tables::log_constants, 1); }
__device__ __forceinline__ double log_a(int k) { return constant(tables::log_constants, 2 + k); }
__device__ __forceinline__ double log_b(int k) { return constant(tables::log_constants, 7 + k); }

constexpr int log_table_bits = 7;

// pow_log_data's constants by name.
__device__ __forceinline__ double pow_ln2_hi() { return constant(tables::pow_log_constants, 0); }
__device__ __forceinline__ double pow_ln2_lo() { return constant(tables::pow_log_constants, 1); }
__device__ __forceinline__ double pow_a(int k) {
    return constant(tables::pow_log_constants, 2 + k);
}

constexpr int pow_log_table_bits = 7;

// pow.c's log_inline: log(x) as y + tail, ix the bits of a positive normal x
// (or a subnormal one already normalised). Fused as the variant is: r
// (0x7a2b1), k Ln2hi + logc and k Ln2lo + logctail (0x7a29a, 0x7a2a0), lo3
// (0x7a2e6), the polynomial's (0x7a2bf, 0x7a2c8, 0x7a2ef, 0x7a2fc, 0x7a305)
// and ar3 p into the sum of the lo parts (0x7a318).
__device__ __forceinline__ double log_inline(std::uint64_t ix, double& tail) {
    const std::uint64_t tmp = ix - 0x3fe6955500000000ULL;
    const int i = static_cast<int>((tmp >> (52 - pow_log_table_bits)) % (1u << pow_log_table_bits));
    const int k = static_cast<int>(static_cast<std::int64_t>(tmp) >> 52);
    const std::uint64_t iz = ix - (tmp & (0xfffULL << 52));
    const double z = as_double(iz);
    const double kd = static_cast<double>(k);
    const double invc = as_double(tables::pow_log_table[3 * i]);
    const double logc = as_double(tables::pow_log_table[3 * i + 1]);
    const double logctail = as_double(tables::pow_log_table[3 * i + 2]);

    const double r = __fma_rn(z, invc, -1.0);
    const double t1 = __fma_rn(kd, pow_ln2_hi(), logc);
    const double t2 = t1 + r;
    const double lo1 = __fma_rn(kd, pow_ln2_lo(), logctail);
    const double lo2 = t1 - t2 + r;
    const double ar = pow_a(0) * r;
    const double ar2 = r * ar;
    const double ar3 = r * ar2;
    const double hi = t2 + ar2;
    const double lo3 = __fma_rn(ar, r, -ar2);
    const double lo4 = t2 - hi + ar2;
    const double p = __fma_rn(ar2,
                              __fma_rn(ar2, __fma_rn(r, pow_a(6), pow_a(5)),
                                       __fma_rn(r, pow_a(4), pow_a(3))),
                              __fma_rn(r, pow_a(2), pow_a(1)));
    const double lo = __fma_rn(ar3, p, lo1 + lo2 + lo3 + lo4);
    const double y = hi + lo;
    tail = hi - y + lo;
    return y;
}

// pow_common.h's checkint: 0 for a non-integer, 1 for an odd integer, 2 for an
// even one; iy the bits of a non-zero finite value.
__device__ __forceinline__ int checkint(std::uint64_t iy) {
    const int e = static_cast<int>(iy >> 52 & 0x7ff);
    if (e < 0x3ff) {
        return 0;
    }
    if (e > 0x3ff + 52) {
        return 2;
    }
    if ((iy & ((1ULL << (0x3ff + 52 - e)) - 1)) != 0) {
        return 0;
    }
    if ((iy & (1ULL << (0x3ff + 52 - e))) != 0) {
        return 1;
    }
    return 2;
}

// pow_common.h's zeroinfnan: whether the bits are of 0, an infinity or a NaN.
__device__ __forceinline__ bool zeroinfnan(std::uint64_t i) {
    return 2 * i - 1 >= 2 * 0x7ff0000000000000ULL - 1;
}

}  // namespace form

// log.c: the natural logarithm, as this machine's C library gives it.
//
// Fused as the variant is (0x79d50): near 1, the polynomial's eight
// (0x79e7b to 0x79ed7), r + r 2^27 and the subtraction of r 2^27 (0x79ee0,
// 0x79ee5), hi and lo (0x79efe, 0x79f0b), B0 rlo (rhi + r) into lo (0x79f14)
// and r3 P into lo (0x79f19); elsewhere r (0x79dff), k Ln2hi + logc
// (0x79df9), k Ln2lo into lo (0x79e1e) and the polynomial's five (0x79e05,
// 0x79e2b, 0x79e34, 0x79e3d, 0x79e42).
__device__ __forceinline__ double log(double x) {
    using namespace form;
    std::uint64_t ix = as_bits(x);
    const std::uint32_t top = static_cast<std::uint32_t>(ix >> 48);
    // LOG_POLY1_ORDER 12: the band [1 - 0x1p-4, 1 + 0x1.09p-4).
    constexpr std::uint64_t lo_bound = 0x3fee000000000000ULL;
    constexpr std::uint64_t hi_bound = 0x3ff1090000000000ULL;
    if (ix - lo_bound < hi_bound - lo_bound) {
        if (ix == 0x3ff0000000000000ULL) {
            return 0;
        }
        const double r = x - 1.0;
        const double r2 = r * r;
        const double r3 = r * r2;
        const double inner =
            __fma_rn(r3, log_b(10), __fma_rn(r2, log_b(9), __fma_rn(r, log_b(8), log_b(7))));
        const double middle =
            __fma_rn(r3, inner, __fma_rn(r2, log_b(6), __fma_rn(r, log_b(5), log_b(4))));
        const double poly =
            __fma_rn(r3, middle, __fma_rn(r2, log_b(3), __fma_rn(r, log_b(2), log_b(1))));
        const double w = __fma_rn(r, 0x1p27, r);
        const double rhi = __fma_rn(-0x1p27, r, w);
        const double rlo = r - rhi;
        const double square = rhi * rhi;
        const double hi = __fma_rn(square, log_b(0), r);
        double lo = __fma_rn(square, log_b(0), r - hi);
        lo = __fma_rn(log_b(0) * rlo, rhi + r, lo);
        const double y = __fma_rn(poly, r3, lo);
        return y + hi;
    }
    if (top - 0x0010u >= 0x7ff0u - 0x0010u) {
        if (ix * 2 == 0) {
            return divzero(1);
        }
        if (ix == 0x7ff0000000000000ULL) {
            return x;
        }
        if ((top & 0x8000u) != 0 || (top & 0x7ff0u) == 0x7ff0u) {
            return invalid(x);
        }
        ix = as_bits(x * 0x1p52);
        ix -= 52ULL << 52;
    }
    const std::uint64_t tmp = ix - 0x3fe6000000000000ULL;
    const int i = static_cast<int>((tmp >> (52 - log_table_bits)) % (1u << log_table_bits));
    const int k = static_cast<int>(static_cast<std::int64_t>(tmp) >> 52);
    const std::uint64_t iz = ix - (tmp & (0xfffULL << 52));
    const double invc = as_double(tables::log_table[2 * i]);
    const double logc = as_double(tables::log_table[2 * i + 1]);
    const double z = as_double(iz);
    const double r = __fma_rn(z, invc, -1.0);
    const double kd = static_cast<double>(k);
    const double w = __fma_rn(kd, log_ln2_hi(), logc);
    const double hi = w + r;
    const double lo = __fma_rn(kd, log_ln2_lo(), w - hi + r);
    const double r2 = r * r;
    const double poly = __fma_rn(r2, __fma_rn(r, log_a(4), log_a(3)), __fma_rn(r, log_a(2), log_a(1)));
    const double y = __fma_rn(r * r2, poly, __fma_rn(r2, log_a(0), lo));
    return y + hi;
}

// exp.c: e to the x, as this machine's C library gives it.
__device__ __forceinline__ double exp(double x) { return form::exp_inline<false>(x, 0.0, 0); }

// pow.c: base to the exponent, as this machine's C library gives it. Fused as
// the variant is: log_inline's and exp_inline's, and y lo + (y hi - ehi)
// (0x7a32d, 0x7a34a).
__device__ __forceinline__ double power(double x, double y) {
    using namespace form;
    std::uint32_t sign_bias = 0;
    std::uint64_t ix = as_bits(x);
    const std::uint64_t iy = as_bits(y);
    std::uint32_t topx = top12(x);
    const std::uint32_t topy = top12(y);
    if (topx - 0x001u >= 0x7ffu - 0x001u || (topy & 0x7ffu) - 0x3beu >= 0x43eu - 0x3beu) {
        if (zeroinfnan(iy)) {
            if (2 * iy == 0) {
                return issignaling(x) ? x + y : 1.0;
            }
            if (ix == 0x3ff0000000000000ULL) {
                return issignaling(y) ? x + y : 1.0;
            }
            if (2 * ix > 2 * 0x7ff0000000000000ULL || 2 * iy > 2 * 0x7ff0000000000000ULL) {
                return x + y;
            }
            if (2 * ix == 2 * 0x3ff0000000000000ULL) {
                return 1.0;
            }
            if ((2 * ix < 2 * 0x3ff0000000000000ULL) == ((iy >> 63) == 0)) {
                return 0.0;
            }
            return y * y;
        }
        if (zeroinfnan(ix)) {
            double x2 = x * x;
            if ((ix >> 63) != 0 && checkint(iy) == 1) {
                x2 = -x2;
                sign_bias = 1;
            }
            // WANT_ERRNO, as glibc builds it.
            if (2 * ix == 0 && (iy >> 63) != 0) {
                return divzero(sign_bias);
            }
            return (iy >> 63) != 0 ? 1 / x2 : x2;
        }
        if ((ix >> 63) != 0) {
            const int yint = checkint(iy);
            if (yint == 0) {
                return invalid(x);
            }
            if (yint == 1) {
                sign_bias = 0x800u << exp_table_bits;
            }
            ix &= 0x7fffffffffffffffULL;
            topx &= 0x7ffu;
        }
        if ((topy & 0x7ffu) - 0x3beu >= 0x43eu - 0x3beu) {
            if (ix == 0x3ff0000000000000ULL) {
                return 1.0;
            }
            if ((topy & 0x7ffu) < 0x3beu) {
                return ix > 0x3ff0000000000000ULL ? 1.0 + y : 1.0 - y;
            }
            return (ix > 0x3ff0000000000000ULL) == (topy < 0x800u) ? oflow(0) : uflow(0);
        }
        if (topx == 0) {
            ix = as_bits(x * 0x1p52);
            ix &= 0x7fffffffffffffffULL;
            ix -= 52ULL << 52;
        }
    }
    double lo = 0.0;
    const double hi = log_inline(ix, lo);
    const double ehi = y * hi;
    const double elo = __fma_rn(y, lo, __fma_rn(y, hi, -ehi));
    return exp_inline<true>(ehi, elo, sign_bias);
}

}  // namespace cfdcore::cuda::elementary
