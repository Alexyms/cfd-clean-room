// What the `cuda` tests share: the device check, the comparison by bits, and
// the kernels the tests launch themselves (test_kernels.cu).

#pragma once

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

#include "cfdcore/cuda/device.hpp"
#include "cfdcore/cuda/run.hpp"
#include "test_kernels.hpp"

namespace cuda_tests {

// True when CFD_REQUIRE_CUDA=1: a test that needs the device fails, not skips,
// where none is found (the counterpart of CFD_CORE_REQUIRED=1 for the core's
// parity tests).
inline bool device_required() {
    const char* value = std::getenv("CFD_REQUIRE_CUDA");
    return value != nullptr && std::string_view(value) == "1";
}

inline std::uint64_t bits(double x) { return std::bit_cast<std::uint64_t>(x); }

// The elements where two arrays differ in any bit, the sign of a zero and a
// NaN's payload among them.
inline std::size_t bits_differing(const std::vector<double>& a, const std::vector<double>& b) {
    std::size_t count = a.size() == b.size() ? 0 : 1;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        count += bits(a[i]) != bits(b[i]);
    }
    return count;
}

}  // namespace cuda_tests

// Skips the calling test, with the reason, when no device is found; fails it
// instead under CFD_REQUIRE_CUDA=1.
#define REQUIRE_DEVICE()                                              \
    do {                                                              \
        const auto device = cfdcore::cuda::first_device();            \
        if (!device.available) {                                      \
            if (cuda_tests::device_required()) {                      \
                FAIL() << "CFD_REQUIRE_CUDA=1 and " << device.reason; \
            }                                                         \
            GTEST_SKIP() << device.reason;                            \
        }                                                             \
    } while (false)
