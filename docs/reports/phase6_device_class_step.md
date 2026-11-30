# Phase 6 Step 7, Fourth Pass: the Class Step on the Device (prompt 101)

**Date:** 2026-11-30
**Prompt:** 101 (`docs/prompts/cc-prompt-101-device-class-step.md`)
**Branch:** `phase6/device-class-step`
**Status:** predictions committed; no run made.

This is ADR-018 K's fourth item: `transport`'s class step on the device, bit for bit the CPU
core's (ADR-018 C, Alex's answer 1), the first stage of the solver to leave the host.

## The predictions

Set by the orchestrator in prompt 101, and committed alone before any run.

- (a) Every block of the class step on the device equals the CPU core's bit for bit on every planted
  input.
- (b) All 200 captured steps equal the CPU core's bit for bit: field, sweeps, cap flag, leftover,
  every budget term and the breach verdict.
- (c) Every step of every chain equals the CPU core's bit for bit.
- (d) The fused form takes fewer graph nodes per Jacobi iteration than the unfused one, and less
  time per iteration.
- (e) On 320x120 the device's class step, fused, is at least five times faster than the CPU core's,
  same session, the device busy.

## How they are scored (the builder, before any run)

Every measurement is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the Windows
driver), with the CUDA toolkit 13.3 called by its full path and the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before any run, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, on mains power, the game and any local model server closed, the machine's
state recorded before and after each session. The records go under `results/builder101/` (not
committed); the tables are generated from them by `docs/reports/probe101/tables101.py`, whose
`--check` regenerates them and compares. "Bit for bit" compares 64-bit patterns: the sign of a
zero counts, and an integer (a sweep count, a flag) compares exactly.

- **(a).** The blocks: the copy and its checks (the field not finite, the step above the class's
  stable step); the interval's quantities (the advecting velocities, their volume fluxes, the
  deposition per face and per cell, the face eddy viscosity, the conductances, the stable step,
  the source's total and its step, the recirculating intakes' drawn flux); the recirculated
  inflow values; the advective fluxes with the limiter and the vents; the explicit update with the
  source; the implicit solve's set-up (the diagonal, the right-hand side, the stop) and its Jacobi
  solve with ADR-016's acceptance (the iterate, the residual, the sweeps, the cap flag, the
  leftover and the count of leftovers formed); the booking of every budget term; the breach test.
  Each is compared with the CPU core's on the same inputs: the CPU core's public functions where
  the block is one (`scalar::advective_flux`, `scalar::implicit_system`, `scalar::implicit_step`),
  the CPU solver's interval quantities and its step's intermediate arrays otherwise, and the budget
  term by term. The planted inputs are the prompt's: the vents with a discharge and an exhaust,
  recirculation in every orientation and fraction (0, a fraction between, 1), SOLID cells, zero and
  subnormal concentrations, a field at rest (no velocity); with them a stop at equality, a stop met
  on the cap's last sweep, a breach and a refused input of every kind the step refuses. Holds when
  every comparison is equal in every bit, in the CTest test (label `cuda`) and in the binding's
  parity module run against the CPU core on prompt 90's meshes.
- **(b).** Prompt 90's 200 captured calls (`results/builder90/captures/`), each replayed on the
  device from its captured inputs and the budget before it, and through the CPU core the same way.
  Holds when, for every call, the device's field, sweeps, cap flag (`converged`), leftover, bound,
  ten budget terms and breach verdict (raised or not, and its four values) equal the CPU core's in
  every bit. The capture's own outputs are compared beside, as prompt 90 compared them.
- **(c).** The chains: each class of the 320x120 dust release from its first step for 1,000 steps,
  the release included, and each class of the 80x30 vents room for 1,000 steps, the field resident
  on the device from the first step to the last and every interval set on the device as the march
  sets it. The inputs of every step (the interval's conditions, faces, eddy viscosity, sources and
  step) are taken from the reference's own march of those runs; the CPU core steps the same chain
  from the same first field. Holds when every step's field (downloaded after the step), sweeps,
  cap flag, leftover, ten budget terms and breach verdict equal the CPU core's in every bit.
- **(d).** The nodes: counted from the recorded graphs of each form, those a Jacobi iteration runs
  (the while node's body, and the nodes of a conditional body in it when its condition holds),
  and those a class step runs outside the solve. The time: the device's seconds per Jacobi
  iteration of the class step on each of 80x30, 160x60 and 320x120, by CUDA events on the device
  held busy for at least a second first, as the difference between steps whose solve is held to
  two numbers of sweeps by the cap (the stop set out of reach), divided by the difference of the
  sweeps; the median of repeated rounds, the forms in rotated order. Holds when the fused form's
  nodes per iteration are fewer than the unfused form's, and its median time per iteration is
  less than the unfused form's on every grid.
- **(e).** On 320x120, a class step of each of the five classes from the last frame of the stored
  dust release (its last interval's conditions, faces and eddy viscosity), the field resident on
  the device: the device's fused step as the host sees it (the step launched, the host's wait for
  it and the read of its record and status, the wall clock) against the CPU core's step through
  its binding, in one process, the device held busy for at least a second first, the ways in
  rounds with their order rotated. Holds when the median over the five classes' steps of the
  device's time is at most a fifth of the CPU core's median. A chunk of steps launched with one
  wait at its end is reported beside, not scored.

A failed prediction is a finding, recorded and scored as such. A block, a captured step or a chain
step that differs from the CPU core's by a bit stops the pass: the first difference (step, class,
block, cell) is recorded and goes to Alex.
