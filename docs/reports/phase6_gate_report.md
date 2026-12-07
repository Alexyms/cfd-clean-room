# Phase 6 Completion Report: The Compiled Core and CUDA

**Date:** 2026-12-07
**Phase Gate Verdict:** for Alex (the phase goes to GATE REVIEW; the verdict is his)
**Prompt:** 108 (`docs/prompts/cc-prompt-108-gate.md`), branch `phase6/gate`
**Status:** the predictions, committed alone before any run. The rest of the report follows the
runs.

This report closes Phase 6 (`docs/PROJECT_PLAN.md`, Phase 6): ADR-017's steps 0 to 7 and
ADR-018's items 1 to 9, the ninth being this pass's end-to-end benchmark on the device. Prompt 108
also makes the gate's cleanup (the device form of the coarsest pseudo-inverse removed) and the
scenario runner's interrupt (section 0 of the prompt).

## The predictions

Set by the orchestrator in prompt 108 (2026-12-06), and committed alone before any run.

- (a) With the device form removed and section 0 built, every run file of the ten scenario pairs
  and both restarts equals its file at `origin/main` bit for bit.
- (b) Every `cuda` run of section 2 equals its `core` run in every dataset but the backend's name,
  the stage list and the configuration's hashes, the placement's included.
- (c) Every validation row the device runs keeps the reference's verdict.
- (d) The 320x120 dust release end to end is at least 30 times faster under `cuda` than under the
  reference, same session.

## How they are scored (the builder, before any run)

Every run is made under WSL2 with the Linux environment (`~/.venvs/cfd_clean_room`), one BLAS
thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, through `scripts/run_scenario.py` (or
`scripts/benchmark.py` for a harness row), at most three solver processes at once and at most two
on 320x120. A `cuda` run whose record is scored runs alone on the device. Run files are written on
the Linux file system and copied into `results/builder108/` when they end. A `cuda` run that the
device's error 719 interrupts is made again (CLAUDE.md), not scored with the runner's resume
record.

- **(a).** Prompt 107's set: the five product scenarios on 80x30 and on 320x120, each under `core`
  and under `cuda` (prompt 102's and 105's scenario files, `results/builder107/configs/`), the
  door leak on 80x30 under `cuda` with a checkpoint every 1,000 steps, that run stopped after
  step 1,500 and restarted, and that run stopped at its first steady checkpoint and restarted:
  23 run files. Each is made from this branch's head after sections 0 and 1 are committed, with
  `_cfdcore` built from the head, and from a worktree of `origin/main` (1b6264f) with `_cfdcore`
  built from that tree, and the two files compared by `compare_runs.file_differences`. Holds when
  every one of the 23 is equal with no allowed item (provenance and timings are not compared, as
  in prompt 107). A difference of one bit is a stop (the prompt's rule): its first difference is
  recorded and the pass stops for Alex.
- **(b).** Every `cuda` run of section 2 (the probe's runs, the five 320x120 scenarios and the
  timing runs) against the `core` run of the same scenario file but `solver.backend`, by
  `compare_runs.file_differences` with the allowed items of prompt 102 (`config/yaml`, the stage
  list `config@device_stages`, the hashes `config@sha256` and `config@restart_sha256`). Holds
  when every other dataset and attribute is equal on every pair, and when
  `compare_runs.compare_placement` over the four contaminating 320x120 scenarios, `cuda` against
  `core`, passes every item with no latency moved. A pair that differs beyond the allowed items
  is a stop (the prompt's rule): its first difference is recorded and the pass stops for Alex.
  The band readings against the reference (`compare_runs.compare`, the 320x120 pairs read as
  prompt 97 read them: the flow fields and the sensor channels against the 320x120 spread of
  `results/builder97/compare/band320.json`, the class fields against the probe's) are reported
  beside for REQ-N03 level 2, and are not this prediction's score.
- **(c).** The rows of prompt 97's (d): per case and method the latest row of
  `benchmarks/results.jsonl` made on the reference that is not a tier-2 case (`val022_*`) and
  whose method `scripts/benchmark.py` still runs, each run once through
  `scripts/benchmark.py --backend cuda`. A row the device's stages refuse (a status or an
  exception naming what the device does not carry) is listed with its reason and not scored. Holds
  when every row the device runs has the reference row's `passed` and stop reason; a row whose
  `passed` is None keeps its verdict when the device's is None with the same stop reason, and a
  row bounded at its cap keeps it when the device's stops at the cap too. The core's rows of
  record (prompt 97) are set beside.
- **(d).** The 320x120 dust release from rest, under each of the three backends in its own
  process through `scripts/run_scenario.py`, three sessions; a session is one run of each backend,
  the order rotated from session to session; the sessions on one grid run back to back, each run
  alone on the machine with no other run of this pass, on mains power, the device held busy a
  second before each `cuda` run and its clocks sampled into a file through the session. The wall
  of record is the run's process on Windows' clock, with `time.perf_counter` beside it; the flow
  solve and the march are taken apart from the run's own records (each flow state's
  `wall_seconds`, and the run's wall less them). Each session's ratio is the reference's wall over
  `cuda`'s; holds when the median of the three sessions' ratios is at least 30. Each session's
  ratio is reported, and so are the other grids' and the `core` ratios, which no prediction
  scores.

A failed prediction is a finding, recorded and scored as such.

## Stop rules (the prompt's)

- A run file of section 1 that differs from `origin/main`'s by a bit.
- A `cuda` run of section 2 that differs from its `core` run beyond the allowed items.
- A step that needs `sudo`.

At each the first difference is recorded and the pass stops; it goes to Alex.
