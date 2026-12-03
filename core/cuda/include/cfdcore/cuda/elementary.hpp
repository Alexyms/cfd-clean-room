// The C library's log, exp and pow on the device (Phase 6 step 7, prompt 104;
// ADR-018 D): the host's view of the device form (core/cuda/src/elementary.cuh),
// which the device's kernels call one value per thread. The CPU core keeps
// calling this machine's C library (cfdcore/elementary.hpp); the device form is
// Arm's optimized-routines, from which that library's double precision log,
// exp and pow are built, fused where the library's FMA variant fuses, and is
// tested bit for bit against it (Alex's answer 2, 2026-11-29).
//
// The host side of this header is plain C++, as run.hpp's.

#pragma once

#include "cfdcore/cuda/run.hpp"

namespace cfdcore::cuda::elementary {

// Which function `evaluate` applies.
enum class function { log, exp, power };

// The device form over arrays on the device, one value per thread:
// out[i] = log(x[i]), exp(x[i]) or power(x[i], y[i]).
//
// x:   device array, the argument (the base for power), dimensionless
// y:   device array, the exponent for power, as long as x; empty otherwise
// out: output, as long as x; overlaps no input
//
// Enqueued on the run's stream without a wait. Throws std::invalid_argument for
// arrays of different lengths, or a y given to log or exp.
status evaluate(device_resources& run, function f, device_span x, device_span y,
                device_span out);

}  // namespace cfdcore::cuda::elementary
