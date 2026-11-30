// The shared face value on the device (faces.hpp; prompt 100, CTest label
// `cuda`): `scalar::limited_face_value` called by a device kernel, bit for bit
// the CPU core's `scalar::limited_face_values` on planted values. T7's captured
// faces are compared in the probe (docs/reports/probe100/), whose inputs are
// records, not files of the repository.

#include <gtest/gtest.h>

#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "cfdcore/cuda/faces.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/scalar.hpp"
#include "device_tests.hpp"

namespace {

using cfdcore::cuda::device_resources;
using cfdcore::cuda::device_span;
using cfdcore::cuda::status;
using cuda_tests::bits_differing;

struct faces {
    std::vector<double> up, cc, cd, quick;
};

// Every combination of twelve values: ties, signed zeros, a zero downstream
// difference, tiny and huge values, NaN and infinities (prompt 98's planted
// special values).
faces special() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double values[] = {0.0,     -0.0,  1.0, -1.0, 0.5, 2.0, 1e-300, -1e-300,
                             1e300,   nan,   inf, -inf};
    faces f;
    for (double a : values) {
        for (double b : values) {
            for (double c : values) {
                for (double d : values) {
                    f.up.push_back(a);
                    f.cc.push_back(b);
                    f.cd.push_back(c);
                    f.quick.push_back(d);
                }
            }
        }
    }
    return f;
}

// Smooth fields' faces: QUICK's value between the cells'.
faces random_fields(std::size_t n) {
    std::mt19937_64 engine(100);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    faces f;
    for (std::size_t i = 0; i < n; ++i) {
        f.up.push_back(unit(engine));
        f.cc.push_back(unit(engine));
        f.cd.push_back(unit(engine));
        f.quick.push_back(f.cc.back() + (f.cd.back() - f.cc.back()) * (0.375 + 0.25 * unit(engine)));
    }
    return f;
}

std::vector<double> on_device(const faces& f) {
    const std::size_t n = f.up.size();
    status s;
    auto run = device_resources::create(5 * device_resources::carve_bytes(n), s);
    EXPECT_TRUE(s.ok()) << s.message;
    const device_span up = run->carve(n), cc = run->carve(n), cd = run->carve(n),
                      quick = run->carve(n), out = run->carve(n);
    EXPECT_TRUE(run->upload(up, f.up).ok());
    EXPECT_TRUE(run->upload(cc, f.cc).ok());
    EXPECT_TRUE(run->upload(cd, f.cd).ok());
    EXPECT_TRUE(run->upload(quick, f.quick).ok());
    EXPECT_TRUE(cfdcore::cuda::limited_face_values(*run, up, cc, cd, quick, out).ok());
    std::vector<double> got(n);
    EXPECT_TRUE(run->download(out, got).ok());
    return got;
}

std::vector<double> on_host(const faces& f) {
    std::vector<double> out(f.up.size());
    cfdcore::scalar::limited_face_values(f.up, f.cc, f.cd, f.quick, out);
    return out;
}

TEST(CudaFaces, TheSharedFaceValueIsTheCpuCoresOnSpecialValues) {
    REQUIRE_DEVICE();
    const faces f = special();
    ASSERT_EQ(f.up.size(), 20736u);
    EXPECT_EQ(bits_differing(on_device(f), on_host(f)), 0u);
}

TEST(CudaFaces, TheSharedFaceValueIsTheCpuCoresOnSmoothFields) {
    REQUIRE_DEVICE();
    const faces f = random_fields(std::size_t{1} << 18);
    EXPECT_EQ(bits_differing(on_device(f), on_host(f)), 0u);
}

TEST(CudaFaces, ArraysOfDifferentLengthsAreRefused) {
    REQUIRE_DEVICE();
    status s;
    auto run = device_resources::create(1 << 16, s);
    ASSERT_TRUE(s.ok());
    const device_span three = run->carve(3);
    const device_span two{three.data, 2};
    const device_span out = run->carve(3);
    for (int which = 0; which < 4; ++which) {
        device_span in[4] = {three, three, three, three};
        in[which] = two;
        EXPECT_THROW(cfdcore::cuda::limited_face_values(*run, in[0], in[1], in[2], in[3], out),
                     std::invalid_argument)
            << which;
    }
    EXPECT_TRUE(cfdcore::cuda::limited_face_values(*run, {}, {}, {}, {}, {}).ok());
}

}  // namespace
