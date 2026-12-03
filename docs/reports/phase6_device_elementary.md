# Phase 6 Step 7, Seventh Pass (first half): the Elementary Functions and the Momentum Predictor on the Device (prompt 104)

**Date:** 2026-12-03
**Prompt:** 104 (`docs/prompts/cc-prompt-104-device-elementary.md`)
**Branch:** `phase6/device-elementary`
**Status:** predictions committed; no run made.

This is the first half of ADR-018 K's seventh item: a device form of the C library's `log`, `exp`
and `pow`, taken from Arm's optimized-routines and tested bit for bit against this machine's C
library (ADR-018 D, Alex's answer 2), and the CPU core's momentum predictor on the device, bit for
bit (ADR-018 C). Nothing under `src/` or `configs/` changes, and the `cuda` backend's stage list
does not change: the predictor is wired with the rest of the flow solve in the next prompt.

## The predictions

Set by the orchestrator in prompt 104 (2026-12-03), and committed alone before any run.

- (a) The device's `log`, `exp` and `pow` equal this machine's C library bit for bit on every
  captured, planted and random argument.
- (b) Every block of the device's momentum predictor equals the CPU core's bit for bit on every
  planted input.
- (c) All 40 captured predictor calls equal the CPU core's bit for bit.
- (d) A predictor call on 320x120, on a device kept busy, is at least three times faster than the
  CPU core's, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, and the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`. "This machine's C library" is the one the WSL2 processes load (Ubuntu 24.04's
glibc), called through the CPU core's `elementary::log`, `elementary::exp` and
`elementary::power`, as the CPU core calls it. The tables are generated from the records by
`docs/reports/probe104/tables104.py`, whose `--check` regenerates them and compares.

"Bit for bit" compares the 64 bits of every value, the sign of a zero among them. The one
exception is ADR-018 C's rule of round 1 of prompt 103: where both values are NaNs they are equal,
whatever their sign and payload bits, since the device's arithmetic writes its own NaN where the
host's writes another. The tables count those NaN pairs apart, so that the rule hides nothing.

- **(a).** Each function of the device form against the C library on the same arguments, in one
  process: prompt 98's captured arguments (`results/builder98/inputs/`, T8's seven sets: the
  turbulence model's logarithms and cubes, `c_mu**0.25`, the inlet's square and `k**1.5`, the
  stopping rule's logarithms and exponentials); planted arguments (zeros of both signs, the
  subnormals at both ends and between, one and its neighbours, the largest and the smallest
  normals, both infinities, NaNs of both signs and several payloads, the negative numbers, every
  power of two over the exponent range, the arguments about each function's thresholds (the
  logarithm's band about one, the exponential's overflow and underflow bounds and its tiny
  arguments, the power's integer and half-integer exponents, negative bases with integer
  exponents, a base of one and an exponent of zero), and the cube's bases over the whole range the
  model meets, from 1e-12 to 1e8 by a fixed ratio); and at least 10^8 random doubles per function,
  drawn with a uniform exponent over the whole range and a uniform mantissa and sign (for `pow`, at
  least 10^8 random pairs with the base so drawn and the exponent drawn over a band about one that
  keeps most results finite, and at least 10^8 random bases for each of the model's exponents 3,
  1.5, 2 and 0.25). Holds when every value of every set equals the C library's. A function that
  differs on any argument fails (a) and stops there (the prompt's rule), with the count and the
  first differing arguments recorded.
- **(b).** The device's predictor against the CPU core's on the same inputs, in the `cuda`
  GoogleTest file of this pass and in its parity module (`tests/test_core_cuda_momentum.py`): u*,
  v* and the two diagonals of `predict`; each component's neighbour coefficients, diagonal and
  source as `equations` leaves them (the source at the unknowns, where it is read); and
  `stencil_viscosity`. The planted rooms: the scalar path (no viscosity field), a fixed eddy
  viscosity field, a field with a wall viscosity on the stencil, a moving lid and resting walls,
  zero-gradient edges, obstacles (one cell, a block, one beside a domain edge, two a cell apart),
  vents whose faces the sweeps keep, one sweep and several (odd and even counts), and grids from
  2x2 up, odd and even sides. Holds when every output of every planted case equals the CPU core's.
- **(c).** Prompt 92's 40 captured calls (`results/builder92/captures/`, ten from each of the
  80x30 product room, the 80x30 vents room, the 40x40 cavity and the Annex 20 room) handed to the
  CPU core's `MomentumPredictor2` and to the device's, built from the same arguments, in one
  process. Holds when, in all 40, u*, v*, a_P of u and a_P of v are equal. A difference is recorded
  at its first place (the call, the output, the face) and stops the pass.
- **(d).** `predict` on the arguments of the first outer iteration of a solve warm-started from the
  stored 320x120 product state (prompt 92's timing call, with its eddy viscosity and wall
  viscosity), the CPU core's and the device's in one process, alternated in rounds. The device's
  call of record is on arrays resident on the device, its inputs already there and its outputs
  left there, as the next prompt's resident flow solve will call it: one graph launch and the
  host's wait for it. The call with the arguments' and outputs' crossings is timed beside it and
  recorded, not scored. The device is held busy for at least a second before each timed set
  (ADR-018 F, round 1 of prompt 100; check 103b), and its clocks are read through each timed set by
  `nvidia-smi` sampling them, the state of the machine (mains power, the processes running) recorded
  with it. Holds when the CPU core's median time per call is at least three times the device's in
  every round.
