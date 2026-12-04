# Phase 6 Step 7, Seventh Pass (second half): the Flow Solve Resident on the Device (prompt 105)

**Date:** 2026-12-03
**Prompt:** 105 (`docs/prompts/cc-prompt-105-device-flow.md`)
**Branch:** `phase6/device-flow`
**Status:** predictions committed; no run made.

This is the second half of ADR-018 K's seventh item: the rest of the flow solve on the device, bit
for bit the CPU core's (ADR-018 C). The turbulence model (the eddy viscosity, the strain, the
production and decay of both variants, the pseudo-time step, the advection of k and eps, the
implicit solves by conjugate gradients with the Jacobi fallback, the positivity test), the wall
functions and the turbulence model's boundary (the wall viscosity, the conditions, the inlet
values, the vents) with prompt 104's elementary functions, the eddy viscosity's relaxation, the
outlets' extrapolation, the stopping rule (conditions (a) to (e), the window, the rate fit, the
median over the FLUID cells, the imbalance sums) and the outer iteration: a chunk of outer
iterations a graph, the stop read on the device, the warm start, the resume and the checkpoints at
the CPU core's iterations. The flow state stays resident and is handed to the march on the device
without crossing to the host. Under `solver.backend: cuda` the stage list names the whole run.

The form of the coarsest pseudo-inverse (ADR-018 F, reopened by Alex in round 1 of prompt 103) is
measured here inside resident solves from rest, and the measurement goes to Alex to choose.

## The predictions

Set by the orchestrator in prompt 105 (2026-12-03), and committed alone before any run.

- (a) Every block of the turbulence model, the walls, the stopping rule and the outer iteration on
  the device equals the CPU core's bit for bit on every planted and captured input.
- (b) Every run under `cuda` equals its `core` run bit for bit in every dataset but the backend's
  name, the stage list and the configuration's hashes, every flow state's outer count included.
- (c) Both restarts equal the uninterrupted `cuda` run bit for bit.
- (d) The steady flow solve from rest on 320x120 is at least twice as fast under `cuda` as under
  `core` in the faster of the two pseudo-inverse forms, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, and every compared run with `NPY_DISABLE_CPU_FEATURES=X86_V4` and one BLAS
thread. At most three solver processes run at once, and at most two on 320x120. The tables are
generated from the records by `docs/reports/probe105/tables105.py`, whose `--check` regenerates
them and compares.

"Bit for bit" compares the 64 bits of every value, the sign of a zero among them, and every count,
flag and status. The one exception is ADR-018 C's rule of round 1 of prompt 103: where both values
are NaNs they are equal whatever their sign and payload bits. The tables count such pairs apart.

- **(a).** Each block of the device's flow solve against the CPU core's on the same inputs, in the
  `cuda` GoogleTest files of this pass and in their parity modules
  (`tests/test_core_cuda_turbulence.py`, `tests/test_core_cuda_flow.py`): the eddy viscosity, the
  corner gradients and the strain, the terms of both variants (RNG's R of both signs), the
  pseudo-time step, the advected and the explicit fields by upwind and by UMIST, the
  conductances, each implicit solve (converged by the conjugate gradients, at their cap, and with
  a value left at or below zero, the last two falling back to Jacobi), the positivity test passing
  and failing, the step whole; the wall viscosity, the conditions (walls moving and resting,
  obstacles and corners, vents, exhausts), the outlets' extrapolation, the effective viscosity and
  its refusals, the relaxation, the cell centres and the largest change; the stopping rule's
  conditions one at a time, (e) on and off, the window filling and full, a non-finite step, the
  median over the FLUID cells (odd and even counts), the imbalance summary; and the outer
  iteration's chunk on planted rooms, its records and failures. Then the captured inputs: prompt
  94's 50 captured turbulence and wall calls (`results/builder94/captures/`, ten from each of five
  rooms) handed to the CPU core's `KEpsilon2` and `TurbulenceBoundary2` and to the device's, built
  from the same arguments; and prompt 95's captured solves (`results/builder95/captures/`: the
  80x30 and 160x60 product rooms, the 40x40 cavity and the 80x30 door leak's states) solved on the
  CPU core's `Flow2` and on the device's flow solve side by side, one outer iteration a chunk, every
  resident field and every record compared after each outer iteration, with each captured window's
  steps handed to both rules. Holds when every output of every planted and captured case, and of
  every outer iteration of every replayed solve, is equal. A difference is recorded at its first
  place (the outer iteration, the stage, the block, the cell) and stops the pass (the prompt's
  rule).
- **(b).** Prompt 102's runs (`docs/reports/probe102/probe102.py`): the five product scenarios on
  80x30 and 320x120 and the 40x40 cavity's steady solve, each under `core` and under `cuda` from
  the same configuration but its backend, compared dataset by dataset and attribute by attribute
  by prompt 102's comparator. Holds when, in every pair, the only differing datasets and
  attributes are the backend's name, the stage list and the configuration's two hashes, and every
  flow state's outer count is equal.
- **(c).** The door leak on 80x30 under `cuda`, interrupted twice and restarted: once at a steady
  checkpoint inside its first flow solve, once at a march checkpoint, each restarted run compared
  with the uninterrupted `cuda` run. Holds when both restarted files equal the uninterrupted one in
  every dataset and attribute.
- **(d).** The steady flow solve from rest of the 320x120 dust release's first flow state, through
  the product's solver (`core_backend.steady_solver(...).solve_steady()`), its wall time: under
  `core`, under `cuda` with the coarsest pseudo-inverse formed on the device (the default), and
  under `cuda` with it formed by the CPU core between two launches (the option), in one process,
  in rounds with their order rotated, the device held busy for at least a second before each
  device solve, the device's clocks sampled by `nvidia-smi` through every timed solve and the
  machine's state (mains power, the processes running) recorded. The 80x30 and 160x60 solves are
  timed the same way and recorded, not scored. Holds when the `core` solve's time is at least
  twice the faster form's in every round. The two forms' times on all three grids go to Alex.
