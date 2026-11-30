// The limited QUICK face value on the device (Phase 6 step 7, prompt 100;
// ADR-018 G): `scalar::limited_face_value` itself, the CPU core's expression
// shared with the device (CFDCORE_SHARED), called one face per thread. It
// replaces prompt 98's transcription of the same expressions
// (docs/reports/probe98/kernels98.cu), which the probe of this pass compares it
// with on T7's captured faces.

#pragma once

#include "cfdcore/cuda/run.hpp"

namespace cfdcore::cuda {

// The UMIST clamp elementwise on the device (`scalar::limited_face_values`):
// out[i] = scalar::limited_face_value(c_up[i], c_c[i], c_d[i], quick[i]).
//
// c_up, c_c, c_d, quick: device arrays, one value per face, the scalar's unit
// out:                   output, one value per face; overlaps no input
//
// Enqueued on the run's stream without a wait. Throws std::invalid_argument for
// arrays of different lengths.
status limited_face_values(device_resources& run, device_span c_up, device_span c_c,
                           device_span c_d, device_span quick, device_span out);

}  // namespace cfdcore::cuda
