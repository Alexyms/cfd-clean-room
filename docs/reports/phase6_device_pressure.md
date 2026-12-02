# Phase 6 Step 7, Sixth Pass: the Pressure Correction on the Device (prompt 103)

**Date:** 2026-12-02
**Prompt:** 103 (`docs/prompts/cc-prompt-103-device-pressure.md`)
**Branch:** `phase6/device-pressure`
**Status:** predictions committed; no run made.

This is ADR-018 K's sixth item, the first part of the flow solve on the device: the CPU core's
`pressure`, `multigrid` and `dense` modules on the device, bit for bit (ADR-018 C, Alex's answer
1), and the correction run there inside the CPU core's outer iteration under
`solver.backend: cuda`.

## The predictions

Set by the orchestrator in prompt 103, and committed alone before any run.

- (a) Every block equals the CPU core's bit for bit on every planted input, the pseudo-inverse of
  every planted coarsest system included.
- (b) All 50 captured corrections equal the CPU core's bit for bit: the CG count, the cap flag and
  every field.
- (c) Every scenario run under `cuda` equals its `core` run bit for bit in every dataset but the
  backend's name, the stage list and the configuration's hashes, every flow state's outer count
  included.
- (d) A correction on 320x120, the crossings included, is at least twice as fast on the device as
  on the CPU core, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, every run with one BLAS thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, at most
three solver processes at once and at most two on 320x120. Run files are written on the Linux file
system and copied into `results/builder103/` when they end (ADR-017 A). The tables are generated
from the records by `docs/reports/probe103/tables103.py`, whose `--check` regenerates them and
compares. "Bit for bit" compares the 64 bits of every value (the sign of a zero and a NaN's bits
among them), every count and every flag; for a run file, a dataset's dtype, shape and bytes and an
attribute's value.

- **(a).** The device's blocks against the CPU core's on the same inputs, in the `cuda` GoogleTest
  file of this pass and in its parity module (`tests/test_core_cuda_pressure.py`): the p'
  equation's coefficients and d (outlets on each edge, a closed domain, SOLID cells, vents), the
  right-hand side (open and closed), `apply_operator`, the hierarchy's levels (each level's five
  coefficient arrays and smoother, an odd side so that a group is one cell wide, coarsening stopped
  by the cell count and by a side of one cell), the V-cycle, the coarsest level's dense matrix and
  pseudo-inverse (planted coarsest systems, singular ones among them, and a matrix with a value
  that is not finite), the Jacobi preconditioner, the conjugate gradients (at the cap, stopped at
  equality, with a zero right-hand side, under both preconditioners), the closed domain's projection
  and pin, the corrected u, v and p, and the refusals. Holds when every output of every planted
  case equals the CPU core's bit for bit and every count, flag and status is the same.
- **(b).** Prompt 93's 50 captured corrections (`results/builder93/captures/`, ten from each of
  its five cases: the product room and the vents room on 80x30, the closed cavity on 40x40, the
  Annex 20 room and the backward-facing step) handed to the CPU core's corrector and to the
  device's, built from the same arguments, in one process. Holds when, in all 50, the CG count,
  the cap flag, the products and the residual's norm are the same and u, v, p and p' are equal bit
  for bit. A difference is recorded at its first place (the block, the level, the CG iteration,
  the cell) and stops the pass.
- **(c).** The five product scenarios (the clean-out, the door leak, the dust release, the breach,
  the seal leak), each on 80x30 and on 320x120, run from rest through `scripts/run_scenario.py`
  once under `core` and once under `cuda` (the march and the correction on the device), the
  configuration files the same but for `solver.backend`. Each pair's files are compared dataset by
  dataset and attribute by attribute, as prompt 102's probe compared its pairs. Holds when, in all
  ten pairs, both files hold the same datasets, the only dataset that differs is `config/yaml` (the
  stored configuration, whose one difference is `solver.backend`), and the only attributes that
  differ are `config@device_stages` (the stage list), `config@restart_sha256` and `config@sha256`
  (the configuration's hashes), beside the attributes a run measures and does not compute
  (`config@commit`, `config@started`, `config@machine`, `config@concurrent`, and each flow state's
  `wall_seconds` and `stage_seconds`), which are listed apart and not read. A flow state's outer
  count is a dataset of the file and is read with the rest. The door leak on 80x30 under `cuda`
  with checkpoints is run uninterrupted, then stopped by an exception from the march after a step
  past a checkpoint that is not the run's last and restarted from it through
  `scripts/run_scenario.py --restart`; (c) also needs the restarted file to equal the uninterrupted
  one, read the same way with no dataset or attribute differing beyond the measured ones.
- **(d).** One correction's arguments from a 320x120 state (the first outer iteration of a solve
  warm-started from a stored 320x120 dust release run, as prompt 93 timed its correction), handed
  to the CPU core's `PressureCorrector2.correct` and to the device's `correct` in one process, the
  device's time including every crossing (the arguments' copy to the device and the corrected u, v
  and p's copy back, with the host's copies into and out of the pinned buffers), the device held
  busy for at least a second before each timed call, the ways in rounds with their order rotated,
  in three processes each started after twenty seconds of idle, on mains power with the game and
  any local model server closed, the machine's state recorded before and after. Holds when the
  median of the CPU core's time is at least twice the median of the device's in every process.
  Beside it, not scored: the same on 80x30 and 160x60, the device's time with the crossings apart,
  the V-cycle's time by level and the share of the fixed-order dot products.

A failed prediction is a finding, recorded and scored as such. A block, a captured correction or a
run that differs from the CPU core's by a bit stops the pass: the first difference (the block, the
level, the CG iteration, the cell) is recorded and goes to Alex.
