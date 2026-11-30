# Phase 6 Step 7, Third Pass: the Device's Run Object (prompt 100)

**Date:** 2026-11-29
**Prompt:** 100 (`docs/prompts/cc-prompt-100-device-run.md`)
**Branch:** `phase6/device-run`
**Status:** predictions committed; no run made.

This is ADR-018 K's third item: the machinery every later port step runs on, tested on planted
work. No stage of the solver moves to the device in this pass.

## The predictions

Set by the orchestrator in prompt 100, and committed alone before any run.

- (a) Every reduction plan is bit for bit the host's `reduce` on every planted array.
- (b) The graph's planted solve stops at the host-driven solve's and the CPU core's iteration count
  with every field bit for bit equal.
- (c) Its time per iteration on 320x120 is at most a third of the host-driven solve's that waits
  each iteration.
- (d) The shared face value is bit for bit prompt 98's transcription on all 763,600 captured faces,
  and the CPU core's parity tests pass unchanged.
- (e) No device memory is left allocated when the run object ends.

## How they are scored (the builder, before any run)

Every measurement is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the Windows
driver), with the CUDA toolkit 13.3 called by its full path and the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before any run, on mains power, the game and any
local model server closed, the machine's state recorded before and after each session. Device
timings are medians of repeated batches after a warm-up, timed by CUDA events, the spread beside
them. The records go under `results/builder100/` (not committed); the tables are generated from
them by `docs/reports/probe100/tables100.py`, whose `--check` regenerates them and compares.

- **(a).** The plans: NumPy's pairwise sum of the first kind against `reduce::pairwise_sum`; the
  dot product in fixed blocks against `reduce::blocked_dot` with the same block, and the norm (the
  square root of a vector's dot product with itself in those blocks) against `std::sqrt` of it;
  the maximum (the largest magnitude, NaN when any value is NaN) against the host's form of it in
  `reduce`. The planted arrays: every length from 1 to 300 and lengths about the pairwise sum's
  boundaries above it (powers of two and multiples of 128 and of 8, each one either side) up to
  the four grids' cell counts, under blocks of 1, 7, 8, 17, 128, 129, a row and the whole length;
  terms that cancel over twelve decades; zeros of both signs; a NaN; infinities of both signs
  (alone and together); subnormals. Holds when every device result's bits equal the host's on
  every array and block, in the CTest test and in the probe's record, the result read back from
  the device after the plan ran inside a CUDA graph.
- **(b).** The planted solve: damped Jacobi sweeps of a five-point system on a 320x120 field
  with SOLID cells, to a bound on the residual's largest magnitude or a cap, its per-cell
  arithmetic one shared block function. Three solves of the same system from the same start:
  the graph's (a conditional while node whose flag a kernel sets from the device's maximum), the
  host-driven one (the same kernels, the stop read on the host after each iteration) and the CPU
  core's (the same block function walked by rows, the stop the OR of the cells' masks). Holds when
  the three take the same number of sweeps and their fields and residuals are equal in every bit,
  on the probe's system and on the CTest test's systems (a stop at the first iteration, one at
  the cap, and one between).
- **(c).** On the probe's 320x120 system: the device's seconds per iteration of the graph's solve
  against the host-driven solve that waits for the stop each iteration, both on the device's
  clock, over the whole solve divided by its iterations, the median of repeated solves. Holds
  when the graph's is at most a third of the other's. The host-driven launches with one wait at
  the end are reported beside, not scored.
- **(d).** The face value: `scalar::limited_face_value` itself, called by a device kernel, against
  prompt 98's transcription (`docs/reports/probe98/kernels98.cu`, linked unchanged into the probe)
  on T7's captured faces of prompt 98 (`results/builder98/inputs/`, 763,600 faces), compared bit
  for bit, the sign of a zero and the payload of a NaN counted; and the CPU core's parity tests
  (`tests/test_core_parity.py` and the other modules of the core's parity, with
  `NPY_DISABLE_CPU_FEATURES=X86_V4` and `CFD_CORE_REQUIRED=1`) and the CPU build's CTest, run on
  the rebuilt module. Holds when no captured face differs from the transcription in any bit and
  every parity test and CPU CTest test passes.
- **(e).** The device's free memory (`cudaMemGetInfo`) before a run object is made and after it
  ends, in a process that has made and ended one run object before, so that the runtime's own
  first allocations are outside the window. The run object holds its fields, its reduction plans'
  arrays and its graphs. Holds when the free memory after equals the free memory before, in the
  CTest test and in the probe's record.

A failed prediction is a finding, recorded and scored as such.
