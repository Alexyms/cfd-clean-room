# Phase 6 Step 7, Eighth Item (opening): the Device's Code Checked and Single Precision's Ceiling (prompt 106)

**Date:** 2026-12-04
**Prompt:** 106 (`docs/prompts/cc-prompt-106-fp32-ceiling.md`)
**Branch:** `phase6/fp32-ceiling`
**Status:** predictions committed; no run made yet.

This pass opens ADR-018 K's eighth item. No stage moves to single precision. Two questions are
answered first, so that the next step builds only what can pay: whether the device's code is clean
under `compute-sanitizer`, now that Alex has enabled the driver's debugger interface (2026-12-04),
and how much of the 320x120 dust release's wall time under `cuda` each single precision candidate
of ADR-018 H could save at most, against Alex's margin of a quarter.

## The predictions

Set by the orchestrator in prompt 106 (2026-12-04), and committed alone before any run.

- (a) The four tools attach and report no error of ours on the `cuda` GoogleTests.
- (b) The flux's bound 1 is under a quarter of the 320x120 dust release's wall time under `cuda`.
- (c) The three candidates' bound 1 together is at least a quarter.
- (d) The flux in single precision on the CPU core moves some class field beyond its band limit on
  at least one of the five 320x120 scenarios.

## How they are scored (the builder, before any run)

Every tool, test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU
through the Windows driver, the debugger interface on), with `compute-sanitizer`, `nsys` and `ncu`
called by their full paths, the module rebuilt with `CFD_CORE_CUDA=ON bash scripts/build_core.sh`
before the runs, the `cuda` tests run with `CFD_REQUIRE_CUDA=1`, and every compared run with
`NPY_DISABLE_CPU_FEATURES=X86_V4` and one BLAS thread. The tables are generated from the records by
`docs/reports/probe106/tables106.py`, whose `--check` regenerates them and compares.

- **(a).** `compute-sanitizer` with each of `memcheck`, `racecheck`, `synccheck` and `initcheck` on
  the `cuda` GoogleTest program whole (every test of CTest's `cuda` label), one process, nothing
  else on the device. Every report a tool gives is read and sorted into one of three: an error of
  ours (the kernel, the line and what it would do), the tool's own limit (an access it cannot
  model, a padding copy), or not understood. Holds when all four tools attach and run the program
  to its end and no report is an error of ours. A report not understood counts against (a) until it
  is understood. A tool that does not attach fails (a) for that tool, and section 1 stops there
  (the prompt's rule).
- **(b).** The time account: the 320x120 dust release (`results/builder105/configs/cuda/dust320.yaml`,
  the scenario of prompt 105b's T18) end to end through `scripts/run_scenario.py` under `cuda`,
  alone on the device, profiled by `nsys` with every kernel of every graph traced
  (`--cuda-graph-trace=node`), then run again unprofiled, the device's clocks sampled into a file
  through both. Each kernel is assigned to one stage by its name (the assignment is a table of the
  probe, listed in the report). The flux candidate is the class step's advective flux and its
  limiter, the kernels that form the class fields' face fluxes; the turbulence model's own
  advection of k and eps is a part of the turbulence stage, reported beside it. Bound 1 of a
  candidate is the sum of its kernels' durations over the whole run divided by the unprofiled
  run's wall time: the fraction of the run that would be saved if the stage took no device time
  at all and every microsecond of it lay on the run's critical path. Holds when the flux's bound 1
  is below 0.25.
- **(c).** The same bound for the three candidates of H's order together: the flux and its
  limiter, the class step's implicit (Jacobi) sweeps, and the pressure correction's V-cycle (its
  smoothing, restriction, prolongation and coarse-level kernels; the conjugate gradients' own
  kernels and the correction's set-up are "the rest of the pressure correction", not the
  V-cycle). Holds when the three kernels' durations together, over the unprofiled wall time, are
  at least 0.25.
- **(d).** A copy of the checkout whose CPU core forms the class step's flux and limiter in
  `float` (the patch under `docs/reports/probe106/`), runs the five 320x120 product scenarios
  (prompt 105's scenario files under `core`: `dust320`, `door320`, `breach320`, `clean320`,
  `seal320`) and the dust release on 80x30 and 160x60 (the band probe's grids, ADR-017 H, read
  here as "the dust release's band runs"). Each is compared by `scripts/compare_runs.py` with the
  double `core` run of the same scenario file, the sweep counts counting the flipped stops. The
  patch is inert unless its switch is set, so the same build with the switch off makes any double
  run missing from prompt 105's records and shows the patch changes nothing when off. Holds when,
  in at least one of the five 320x120 pairs, a class field (the concentration over the stored
  frames, its pointwise reading, or the leftover's change) reads above its band limit.

The bounds are ceilings, not predictions of a speed-up: a stage's device time can be removed from
the wall time only where the host is waiting for it, so the true saving is at most bound 1, and
bound 2 (the arithmetic alone removed, from `ncu`'s measured memory traffic and throughputs) is at
most bound 1.

## Results

To be written from the records.
