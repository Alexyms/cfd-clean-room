# Phase 6 Step 7, Second Pass: The Sweep Counts in the Run File and the `cuda` Key (prompt 99)

**Date:** 2026-11-29
**Prompt:** 99 (`docs/prompts/cc-prompt-99-sweep-counts.md`)
**Branch:** `phase6/sweep-counts`
**Status:** predictions committed; the build and the probe follow.

This is ADR-018 K's second item: the march's per-step Jacobi sweep counts in the run file from
both backends (ADR-018 I, Alex's answer 4), the comparator's count of flipped stops and its
reading of a class field's middle tier against that count (ADR-018 I, option 1), and
`solver.backend: cuda` accepted with no stage on the device (ADR-018 J, Alex's answer 3).

## The predictions

Set by the orchestrator in prompt 99, and committed alone before any run.

- (a) Under `reference` and `core` every dataset the run file held before this step is bit for bit
  prompt 96's record of the same run, and the new sweep counts of the two backends are equal.
- (b) Every `cuda` run is the `core` run bit for bit in every dataset but the backend's name and
  the list of stages on the device.
- (c) The comparator counts 6,068 differing class-steps on the 320x120 pair, as prompt 97b's
  instrument did, with the same count per class.
- (d) A restarted run's sweep counts are the uninterrupted run's bit for bit.

## How they are scored (the builder, before any run)

Every run is made under WSL2 with the Linux environment (`~/.venvs/cfd_clean_room`), one BLAS
thread, `NPY_DISABLE_CPU_FEATURES=X86_V4` set for every run, the reference's included, through
`scripts/run_scenario.py`, at most three solver processes at once, by the probe
`docs/reports/probe99/probe99.py` on this branch's code with `_cfdcore` built with
`CFD_CORE_CUDA=ON` (nvcc by its full path, `/usr/local/cuda-13.3/bin/nvcc`). A run file is
written on the Linux file system and copied into `results/builder99/` when it ends. The 80x30
scenario files are prompt 96's (`results/builder96/configs/<side>/<name>.yaml`, the five product
scenarios on 80x30 with the grid's `mass_imbalance_tol`), the `cuda` side's being the core's with
`solver.backend: cuda`. Neither `configs/` nor `src/` changed between prompt 96's records
(5b53c7a) and this branch's base, so the merged configurations are the records'.

A run file is compared dataset by dataset: the same groups and datasets, each dataset's dtype,
shape and bytes equal, each attribute equal. Three kinds of attribute are left out of every
comparison, and named in the tables: `/config`'s provenance (`commit`, `started`, `machine`,
`concurrent`), and a flow state's timings (`wall_seconds`, and the attributes of its
`stage_seconds` group), which a run measures and does not compute.

- **(a).** The five 80x30 scenarios from rest under `reference` and under `core`, and the core's
  restarted dust release of prompt 96 (`dust80_c1000`, uninterrupted and stopped after step 1,500
  and restarted from its checkpoint), each against prompt 96's record of the same run
  (`results/builder96/runs/<side>/`, `.../restart/`). Holds when every one of these runs holds
  every dataset and attribute of its record, bit for bit, and nothing else but the new group,
  and when, on each of the five scenarios, the reference's sweep counts and cap flags equal the
  core's at every step and class, bit for bit.
- **(b).** The five 80x30 scenarios from rest under `cuda`, each against the same scenario's run
  under `core` made by this probe. Holds when every dataset and attribute is equal, the sweep
  counts among them, but for `/config`: its YAML text differs in `solver.backend` alone (`cuda`
  against `core`), its two hashes differ with it, and it carries the list of stages on the device
  (empty) where the core's carries none. Any other difference fails it.
- **(c).** The 320x120 dust release (main's `configs/scenario_equipment_dust.yaml` on the product
  grid) under `core`, as it is from rest and with `transport.diffusion_tol` times 0.99, the
  variant taking the base's flow state (`--flows-from`, the transport section being outside the
  flow inputs), compared by `scripts/compare_runs.py`. Holds when the comparator's count of
  class-steps whose sweep counts differ is 6,068 and each class's count is T15's in
  `docs/reports/probe97/tables97.md` (1,385, 1,358, 1,350, 1,323 and 652). The core's counts are
  also read against the instrument's per-step counts of prompt 97b
  (`results/builder97/sweeps/dust_320x120.{base,var}.npz`), step by step, and reported beside.
- **(d).** The dust release on 80x30 with a march checkpoint every 1,000 steps (prompt 96's
  `dust80_c1000`), under `reference`, `core` and `cuda`, run uninterrupted, and run again,
  stopped after step 1,500 and restarted from its checkpoint at step 1,000. Holds when, on each
  backend, the restarted run's `/transport/sweeps/` equals the uninterrupted run's bit for bit.

A failed prediction is a finding, recorded and scored as such.
