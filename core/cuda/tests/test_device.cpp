// The CUDA toolchain's test (CTest label `cuda`; ADR-017 D: the CUDA tests run
// locally, not in CI). Each test that needs the device skips, with the runtime's
// reason, where none is found, unless CFD_REQUIRE_CUDA=1 is set: the missing
// device is then a failure, as on the machine of record, where a device wrongly
// reported absent would otherwise leave CTest green with nothing run.
//
// The flags that decide parity (core/CMakeLists.txt, CFD_CORE_CUDA) are tested
// by their effect: the device's result of each operation against the host's,
// which this file computes under the host's -ffp-contract=off, bit for bit.
// The input sets of the fused multiply-add and of the subnormal products are
// chosen so that the flag's other setting would give a different result on some
// element, and those tests assert that it would. The division's and the square
// root's inputs are random over many decades and no assertion shows that
// --prec-div or --prec-sqrt would change them (the host has no approximate
// division to compare with); the planted flags of the report's T2 show it.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "cfdcore/cuda/device.hpp"

namespace {

using cfdcore::cuda::operation;

// True when CFD_REQUIRE_CUDA=1: a test that needs the device fails, not skips,
// where none is found (the counterpart of CFD_CORE_REQUIRED=1 for the core's
// parity tests).
bool device_required() {
    const char* value = std::getenv("CFD_REQUIRE_CUDA");
    return value != nullptr && std::string_view(value) == "1";
}

// Skips the calling test, with the reason, when no device is found; fails it
// instead under CFD_REQUIRE_CUDA=1.
#define REQUIRE_DEVICE()                                              \
    do {                                                              \
        const auto device = cfdcore::cuda::first_device();            \
        if (!device.available) {                                      \
            if (device_required()) {                                  \
                FAIL() << "CFD_REQUIRE_CUDA=1 and " << device.reason; \
            }                                                         \
            GTEST_SKIP() << device.reason;                            \
        }                                                             \
    } while (false)

// Random doubles of mixed sign over many decades.
std::vector<double> random_values(std::size_t n, std::uint64_t seed, double low, double high) {
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<double> exponent(low, high);
    std::uniform_int_distribution<int> sign(0, 1);
    std::vector<double> out(n);
    for (double& x : out) {
        x = (sign(engine) ? -1.0 : 1.0) * std::pow(10.0, exponent(engine));
    }
    return out;
}

// The elements where two arrays differ in any bit.
std::size_t bits_differing(const std::vector<double>& a, const std::vector<double>& b) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        count += std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i]);
    }
    return count;
}

std::vector<double> on_device(operation op, const std::vector<double>& a,
                              const std::vector<double>& b, const std::vector<double>& c) {
    std::vector<double> out(a.size());
    cfdcore::cuda::elementwise(op, a, b, c, out);
    return out;
}

constexpr std::size_t count = 1 << 16;

TEST(CudaDevice, FirstDeviceIsTheBuildsTarget) {
    REQUIRE_DEVICE();
    const auto device = cfdcore::cuda::first_device();
    EXPECT_TRUE(device.reason.empty());
    EXPECT_GE(device.major * 10 + device.minor, 89);
    EXPECT_GT(device.multiprocessors, 0);
    EXPECT_GT(device.l2_bytes, 0u);
    EXPECT_GE(device.driver, device.runtime);
}

// --fmad=false: a * b + c keeps two roundings, as -ffp-contract=off keeps them
// on the host. Under --fmad=true the device fuses them and rounds once.
TEST(CudaDevice, MultiplyAndAddAreNotFused) {
    REQUIRE_DEVICE();
    const auto a = random_values(count, 1, -3.0, 3.0);
    const auto b = random_values(count, 2, -3.0, 3.0);
    const auto c = random_values(count, 3, -3.0, 3.0);
    std::vector<double> host(count);
    std::vector<double> fused(count);
    for (std::size_t i = 0; i < count; ++i) {
        host[i] = a[i] * b[i] + c[i];
        fused[i] = std::fma(a[i], b[i], c[i]);
    }
    ASSERT_GT(bits_differing(host, fused), 0u) << "the inputs cannot tell fused from not";
    EXPECT_EQ(bits_differing(on_device(operation::multiply_add, a, b, c), host), 0u);
}

// Double precision division and square root are IEEE round-to-nearest on the
// device whatever --prec-div and --prec-sqrt say (those decide single
// precision), so they are the host's bit for bit.
TEST(CudaDevice, DoubleDivisionAndSquareRootAreCorrectlyRounded) {
    REQUIRE_DEVICE();
    const auto a = random_values(count, 4, -300.0, 300.0);
    const auto b = random_values(count, 5, -300.0, 300.0);
    std::vector<double> quotient(count);
    std::vector<double> root(count);
    std::vector<double> positive(count);
    for (std::size_t i = 0; i < count; ++i) {
        quotient[i] = a[i] / b[i];
        positive[i] = std::fabs(a[i]);
        root[i] = std::sqrt(positive[i]);
    }
    EXPECT_EQ(bits_differing(on_device(operation::divide, a, b, b), quotient), 0u);
    EXPECT_EQ(bits_differing(on_device(operation::square_root, positive, b, b), root), 0u);
}

// Double precision keeps subnormal results.
TEST(CudaDevice, DoubleSubnormalsAreKept) {
    REQUIRE_DEVICE();
    auto a = random_values(count, 6, -160.0, -150.0);
    auto b = random_values(count, 7, -160.0, -150.0);
    std::vector<double> product(count);
    std::size_t subnormal = 0;
    for (std::size_t i = 0; i < count; ++i) {
        product[i] = a[i] * b[i];
        subnormal += std::fpclassify(product[i]) == FP_SUBNORMAL;
    }
    ASSERT_GT(subnormal, count / 4) << "the inputs give too few subnormal products";
    EXPECT_EQ(bits_differing(on_device(operation::multiply, a, b, b), product), 0u);
}

// Single precision under the build's flags: not fused (--fmad=false), IEEE
// division and square root (--prec-div=true, --prec-sqrt=true) and subnormals
// kept (--ftz=false), each the host's float arithmetic bit for bit. The
// single-precision plan of ADR-017 decision 5 rests on these four.
TEST(CudaDevice, SingleArithmeticIsTheHostsUnderTheBuildsFlags) {
    REQUIRE_DEVICE();
    const auto a = random_values(count, 8, -3.0, 3.0);
    const auto b = random_values(count, 9, -3.0, 3.0);
    const auto c = random_values(count, 10, -3.0, 3.0);
    std::vector<double> sum(count);
    std::vector<double> fused(count);
    std::vector<double> quotient(count);
    std::vector<double> root(count);
    std::vector<double> positive(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(a[i]);
        const float y = static_cast<float>(b[i]);
        const float z = static_cast<float>(c[i]);
        sum[i] = static_cast<double>(x * y + z);
        fused[i] = static_cast<double>(std::fma(x, y, z));
        quotient[i] = static_cast<double>(x / y);
        positive[i] = std::fabs(a[i]);
        root[i] = static_cast<double>(std::sqrt(static_cast<float>(positive[i])));
    }
    ASSERT_GT(bits_differing(sum, fused), 0u) << "the inputs cannot tell fused from not";
    EXPECT_EQ(bits_differing(on_device(operation::multiply_add_float, a, b, c), sum), 0u);
    EXPECT_EQ(bits_differing(on_device(operation::divide_float, a, b, c), quotient), 0u);
    EXPECT_EQ(bits_differing(on_device(operation::square_root_float, positive, b, c), root), 0u);

    const auto small_a = random_values(count, 11, -22.0, -18.0);
    const auto small_b = random_values(count, 12, -22.0, -18.0);
    std::vector<double> product(count);
    std::size_t subnormal = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float p = static_cast<float>(small_a[i]) * static_cast<float>(small_b[i]);
        product[i] = static_cast<double>(p);
        subnormal += std::fpclassify(p) == FP_SUBNORMAL;
    }
    ASSERT_GT(subnormal, count / 4) << "the inputs give too few subnormal products";
    EXPECT_EQ(bits_differing(on_device(operation::multiply_float, small_a, small_b, small_b),
                             product),
              0u);
}

// The output's length is the call's; each of the three inputs, when shorter,
// would be read past its end by the copy, so each is refused, and so is an
// output that is shorter than the inputs. No device is needed: the refusal
// comes before the first call into the runtime.
TEST(CudaDevice, ElementwiseRefusesArraysOfDifferentLengths) {
    const std::vector<double> three(3);
    const std::vector<double> two(2);
    std::vector<double> out(3);
    std::vector<double> short_out(2);
    EXPECT_THROW(cfdcore::cuda::elementwise(operation::divide, two, three, three, out),
                 std::invalid_argument);
    EXPECT_THROW(cfdcore::cuda::elementwise(operation::divide, three, two, three, out),
                 std::invalid_argument);
    EXPECT_THROW(cfdcore::cuda::elementwise(operation::divide, three, three, two, out),
                 std::invalid_argument);
    EXPECT_THROW(cfdcore::cuda::elementwise(operation::divide, three, three, three, short_out),
                 std::invalid_argument);
}

// Arrays of no elements are a call that does nothing: a launch of no blocks is
// an error of the runtime's, so the module returns before it.
TEST(CudaDevice, ElementwiseOfNothingIsNothing) {
    const std::vector<double> none;
    std::vector<double> out;
    EXPECT_NO_THROW(cfdcore::cuda::elementwise(operation::divide, none, none, none, out));
    EXPECT_TRUE(out.empty());
}

}  // namespace
