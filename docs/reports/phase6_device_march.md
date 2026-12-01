# Phase 6 Step 7, Fifth Pass: the March's Loop on the Device (prompt 102)

**Date:** 2026-12-01
**Prompt:** 102 (`docs/prompts/cc-prompt-102-device-march.md`)
**Branch:** `phase6/device-march`
**Status:** predictions committed; nothing built or run yet.

This is ADR-018 K's fifth item: the CPU core's `march(n)` on the device, bit for bit (ADR-018 C),
so that whole scenario runs go through `solver.backend: cuda` for the first time, the march on the
device and the flow solve on the CPU core.

## The predictions

Set by the orchestrator in prompt 102, and committed alone before any run.

- (a) Every scenario run under `cuda`, on 80x30 and on 320x120, equals its `core` run bit for bit in
  every dataset but the backend's name, the stage list and the configuration's hashes.
- (b) A restarted `cuda` run equals the uninterrupted one bit for bit.
- (c) The device's sweeps of every class equal the CPU core's at every step (part of (a), read from
  the run files' sweep counts).
- (d) On 320x120 the dust release's march window under `cuda` is at least four times faster than
  under `core`, same session.

## How they are scored (the builder, before any run)

Every run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, every run with one BLAS thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, at most
three solver processes at once and at most two on 320x120. Run files are written on the Linux file
system and copied into `results/builder102/` when they end (ADR-017 A). The tables are generated
from the records by `docs/reports/probe102/tables102.py`, whose `--check` regenerates them and
compares. "Bit for bit" compares bytes: a dataset's dtype, shape and bytes, an attribute's value (an
array's dtype and bytes).

- **(a).** The five product scenarios (the clean-out, the door leak, the dust release, the breach,
  the seal leak), each on 80x30 and on 320x120, run from rest through `scripts/run_scenario.py`
  once under `core` and once under `cuda`, the configuration files the same but for
  `solver.backend` (the 80x30 files prompt 99's, the 320x120 files prompt 97's). Each pair's files
  are compared dataset by dataset and attribute by attribute, as prompt 99's probe compared its
  pairs. Holds when, in all ten pairs, both files hold the same datasets, and the only dataset that
  differs is `config/yaml` (the stored configuration, whose one difference is `solver.backend`),
  and the only attributes that differ are `config@device_stages` (the stage list),
  `config@restart_sha256` and `config@sha256` (the configuration's hashes), beside the attributes a
  run measures and does not compute (`config@commit`, `config@started`, `config@machine`,
  `config@concurrent`, and each flow state's `wall_seconds` and `stage_seconds`), which are listed
  apart and not read. A pair in which any other dataset or attribute differs fails (a), and is the
  stop the prompt names.
- **(b).** The door leak on 80x30 under `cuda` with checkpoints, run uninterrupted, then run again,
  stopped by an exception from the march after a step past a checkpoint that is not the run's last,
  and restarted from that checkpoint through `scripts/run_scenario.py --restart`. Holds when the
  restarted file equals the uninterrupted one as (a) reads a pair, with no dataset or attribute
  differing beyond the measured ones (both are `cuda` runs of one file).
- **(c).** In each of (a)'s ten pairs, `/transport/sweeps/` (each step's number, each class's sweeps
  and cap flag) are equal in every byte, and hold one row per step of the run. Holds when every
  pair's three arrays are equal; (c) is read apart from (a) so that a difference in the counts is
  named as such.
- **(d).** The march's window on the 320x120 dust release: a fixed run of steps of the march from a
  state of the stored `core` run, stepped by the CPU core's `March2` and by the device's march in
  one process, the same intervals, the same chunks as the scenario runner asks (to the next frame),
  the readings returned each chunk, the device held busy for at least a second first, the ways in
  rounds with their order rotated, in three processes each started after twenty seconds of idle, on
  mains power with the game and any local model server closed, the machine's state recorded before
  and after. Holds when the median over the rounds of the `core` window's seconds is at least four
  times the median of the `cuda` window's in every process. The same window on 80x30 and 160x60 is
  timed beside it, not scored, and the time per step by part (the class steps, the observation, the
  chunk's copy) and each graph-shape choice's saving are measured on the device and reported, not
  scored.

A failed prediction is a finding, recorded and scored as such. A `cuda` run that differs from its
`core` run by a bit stops the pass: the first difference (the step, the class, the dataset, the
cell) is recorded and goes to Alex.
