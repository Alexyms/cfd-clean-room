// The CUDA toolchain's module (Phase 6 step 7, prompt 98; ADR-017 A): what the
// device is, and the arithmetic the build's flags decide, run on it.
//
// No kernel of the solver is here. The module answers two questions a port
// needs answered before its first kernel: is there a device this build can run
// on, and does the device round an operation the way the CPU core does under
// the flags the build was given (`core/CMakeLists.txt`, CFD_CORE_CUDA). Its
// test (`core/cuda/tests/test_device.cpp`, CTest label `cuda`) compares the
// device's results with the host's, bit for bit.
//
// The host side of this file is plain C++: it includes no CUDA header, so a
// translation unit built by the host compiler can call it.

#pragma once

#include <cstddef>
#include <span>
#include <string>

namespace cfdcore::cuda {

// The device found, or why none was.
//
// available:          whether a device of compute capability 8.9 or a later one
//                     the build's code runs on was found
// reason:             when none was, the runtime's message (no driver, no device,
//                     an error string); empty when one was found
// name:               the device's name
// major, minor:       its compute capability
// multiprocessors:    its streaming multiprocessors
// l2_bytes:           its L2 cache, bytes
// global_bytes:       its global memory, bytes
// memory_bus_bits:    the memory bus width, bits
// runtime, driver:    the CUDA runtime's and the driver's versions, as
//                     1000 * major + 10 * minor
struct device_info {
    bool available = false;
    std::string reason;
    std::string name;
    int major = 0;
    int minor = 0;
    int multiprocessors = 0;
    std::size_t l2_bytes = 0;
    std::size_t global_bytes = 0;
    int memory_bus_bits = 0;
    int runtime = 0;
    int driver = 0;
};

// The first device, or the reason there is none. Never throws: a missing driver
// or device is a condition a machine can meet, returned as `reason`.
device_info first_device();

// The arithmetic a build's flags decide, elementwise on the device.
//
// op: which operation, on equal-length arrays a, b, c (any unit; the result's
//     is the operation's):
//     multiply_add: a * b + c as written, which --fmad=true lets the compiler
//                   contract into one fused operation and --fmad=false keeps
//                   two roundings, as -ffp-contract=off keeps them on the host
//     divide:       a / b, in double precision IEEE round-to-nearest always
//     square_root:  sqrt(a), in double precision IEEE round-to-nearest always
//     multiply:     a * b, whose subnormal results show whether denormals are
//                   kept (double precision keeps them always; --ftz decides only
//                   single precision)
//     multiply_add_float, divide_float, square_root_float, multiply_float:
//                   the same in single precision, each operand rounded to float
//                   first and the result widened back to double, which
//                   --fmad, --prec-div, --prec-sqrt and --ftz decide
// out: output, one value per element, same length; overlaps no input
//
// Throws std::invalid_argument for arrays of different lengths, and
// std::runtime_error for a CUDA error (no device among them: call
// first_device() first).
enum class operation {
    multiply_add,
    divide,
    square_root,
    multiply,
    multiply_add_float,
    divide_float,
    square_root_float,
    multiply_float,
};
void elementwise(operation op, std::span<const double> a, std::span<const double> b,
                 std::span<const double> c, std::span<double> out);

}  // namespace cfdcore::cuda
