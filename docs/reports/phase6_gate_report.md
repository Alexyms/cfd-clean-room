# Phase 6 Completion Report: The Compiled Core and CUDA

**Date:** 2026-12-07 (the predictions), 2026-12-08 (the runs' end and this report), 2026-12-09 (round 1's fixes; the machine's local date)
**Phase Gate Verdict:** PASS (Alex, 2026-12-09), the builder's proposal, restated in round 1 from CONDITIONAL PASS once criterion 4 was measured whole (The proposed verdict and The decision, at the end).
**Branches Merged:** 24 pull requests, #115 to #138 (Scope, Delivered), and this branch, `phase6/gate`, PR 139
**Prompt:** 108 (`docs/prompts/cc-prompt-108-gate.md`) and round 1's fixes, 108b (`docs/prompts/cc-prompt-108b-round1-fixes.md`, after `docs/prompts/review-108.md` and `test-108.md`), branch `phase6/gate`
**Status:** complete, with round 1's fixes. The predictions were committed alone before any run (e12da5b); the rest follows the runs. Round 1 measured coverage again with every process followed and both platforms combined, sorted what it left, pinned the runner's second interrupt, its child's session and the host step's cutoff, and ran every suite, section 1's runs and every plant again at its head (0b0fb9e).

The numbers live in the tables `docs/reports/probe108/tables108.py` generates from `results/builder108/` (untracked, this machine) into `docs/reports/probe108/tables108.md`; its `--check` regenerates and compares, and checks that each record was made by the probe's code of the commit it names. Round 1's records are in `results/builder108b/` (untracked), its tables R1 to R8 in the same file; three of them are copied into this report between markers, and `--check` compares the copies too. The sentences point at the tables and restate a number only where a verdict turns on it.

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

*Round 1 (prompt 108b, review 108 S5).* `tables108.py` scored looser than the rules above: a
row with no `cuda` record counted as "not run", and a session's walls counted whatever its runs'
exit codes. Every stage is on the device, so no row has a refusal to give: a row with no `cuda`
record, or a non-zero exit, now fails (c), and a session counts only when each of its runs exited
0. A record whose commit is older than the probe is refused by name. On the records no verdict
changes; each rule was shown to fail on a planted record (`results/builder108b/drive_tables.py`).

## Stop rules (the prompt's)

- A run file of section 1 that differs from `origin/main`'s by a bit.
- A `cuda` run of section 2 that differs from its `core` run beyond the allowed items.
- A step that needs `sudo`.

At each the first difference is recorded and the pass stops; it goes to Alex.

## The predictions scored

`tables108.md` T0. All four hold.

- (a) HOLDS: the 23 run files of the ten scenario pairs and both restarts equal origin/main's bit
  for bit (T1).
- (b) HOLDS: 17 `cuda` files (the ten scenarios and the seven timing runs) equal their `core`
  files but for the allowed items, and the placement under `cuda` passes against `core` (T5, T7).
- (c) HOLDS: the sixteen validation rows ran under `cuda`, each with a record, an exit of 0 and the
  reference's verdict and stop (T8).
- (d) HOLDS: the 320x120 dust release's reference over `cuda`, the median of three sessions, is
  46.41 against 30 (T10).

Round 1 changed the runner's wait for its child, which every `cuda` run goes through, so the
ten scenario pairs and both restarts were made again at its head and compared with the same
origin/main files: every one is equal (R5). Nothing round 1 changed computes a field: `turbulence_state` had no
caller, and the exclusions are comments.

## Scope

### Planned

`docs/PROJECT_PLAN.md` Phase 6 as revised on 2026-11-15 (prompt 85) by Alex's six decisions of
that date and ADR-017, accepted on 2026-11-16: the whole step (the flow solve's outer iteration and
the march's step) in a C++ core with the fields resident for a run, matched to the NumPy reference
block by block (REQ-N03 level 1) and run by run inside the noise band (level 2); then the same 2D
core on CUDA, single precision where a measurement shows it pays. Eight steps (0 to 7), the last,
CUDA, set out as ADR-018's nine items (accepted 2026-11-29). The deliverables: ADR-017, the band
probe, `core/` with its CMake, tests and binding, `src/core_backend.py`, the parity tests, the
toolchain, the end-to-end benchmark, `core/cuda/`, and the benchmark results on three grids. The
validation gate: REQ-N03 levels 1 and 2 for the CPU core and for CUDA in every precision it uses,
the toolchain under WSL2, and the validation rows on the core.

### Delivered

Every step and item was built, each as one or more pull requests reviewed and tested before they
were opened. Profile 84 (PR 115) came before the design and is its evidence.

| Step or item | What | Prompts | Pull request | Report |
|---|---|---|---|---|
| Evidence | Where a run's time goes, on the reference | 84 | 115 | `profile84.md` |
| ADR-017 step 0 | The design and the noise band probe | 85 | 116 | `phase6_design.md` |
| Step 1 | The toolchain under WSL2, CTest in CI | 86, 86b | 117 | `phase6_toolchain.md` |
| Step 2 | The scalar scheme: the flux, the implicit solve, the kernels made fast | 87, 88, 89, 89b | 118, 119, 120 | `phase6_scalar_flux.md`, `phase6_scalar_implicit.md`, `phase6_scalar_perf.md` |
| Step 3 | The march: one class step, then the step loop and whole runs | 90, 90b, 91, 91b | 121, 122 | `phase6_class_step.md`, `phase6_march.md` |
| Step 4 | The pressure correction: the momentum predictor, the correction and its multigrid | 92, 92b, 93, 93b | 123, 124 | `phase6_momentum.md`, `phase6_pressure.md` |
| Step 5 | The outer iteration: the turbulence model and walls, the stopping rule and the flow solve | 94, 94b, 95 | 125, 126 | `phase6_turbulence.md`, `phase6_flow.md` |
| Step 6 | End to end: `solver.backend`, the comparator, 80x30; then 320x120, the validation rows, the timing | 96, 96b, 97, 97b | 127, 128 | `phase6_backend.md`, `phase6_end_to_end.md` |
| ADR-018 item 1 | The CUDA toolchain, the device measured, ADR-018 | 98, 98b | 129 | `phase6_cuda_design.md` |
| Item 2 | The sweep counts in the run file, the `cuda` key | 99, 99b | 130 | `phase6_sweep_counts.md` |
| Item 3 | The device's run object, graphs, reduction plans | 100, 100b | 131 | `phase6_device_run.md` |
| Item 4 | The class step on the device | 101, 101b | 132 | `phase6_device_class_step.md` |
| Item 5 | The march on the device | 102, 102b | 133 | `phase6_device_march.md` |
| Item 6 | The pressure correction on the device | 103, 103b | 134 | `phase6_device_pressure.md` |
| Item 7 | The elementary functions and the momentum predictor; then the flow solve resident | 104; 105, 105b | 135; 136 | `phase6_device_elementary.md`; `phase6_device_flow.md` |
| Item 8 | Single precision: the sanitizer and the ceiling; no stage moved | 106, 106b | 137 | `phase6_fp32_ceiling.md` |
| Item 9, preparation | The host's work per step; the device's lock and the resume after 719 | 107, 107b | 138 | `phase6_host_work.md` |
| Item 9 and the gate | The runner's interrupt, the device form removed, the benchmark, this report | 108 | this branch | this report |

Additions to the plan, each by a decision recorded below: the per-step sweep counts in the run
file (ADR-018 I, from prompt 97b's finding), the device's elementary functions from Arm's
optimized-routines (ADR-018 D), the compute-sanitizer pass (prompt 106), the device's lock and the
resume after error 719 (prompt 107), and the runner's interrupt (this pass).

### Deferred

- Single precision: no stage moved (ADR-018 H, K item 8). The flux in float fails the band by its
  own rounding, the sweeps in float fail it because the stop lies under float's rounding; the
  V-cycle's ceiling is about a hundredth. Nothing is deferred here: the decision is recorded.
- The CPU core's threads (ADR-017 G: single-threaded first, parallel later with no bit changed):
  after the CUDA step or at Phase 8's opening (Alex, 2026-11-29).
- The items under "What is carried" below.

## Test Results

Round 1 ran every suite again at its head, 0b0fb9e, the last commit that changes `core/`, `src/`,
`scripts/` or `tests/`: the CUDA build under `-Werror`, CTest and its `cuda` label and the
device's parity modules under `CFD_REQUIRE_CUDA=1`, alone on the device; the Linux suite in two
parts by the `cuda` marker, the second alone on the device, and the Windows suite, each under
coverage that follows every process a test starts. The suites at prompt 108's own commit are T2
(c33b06a's tree); round 1's supersede them.

<!-- tables108 suites begin -->
### R4. The suites at round 1's head

At 0b0fb9ede517: the CUDA build under `-Werror`, CTest and the device's parity modules under `CFD_REQUIRE_CUDA=1`, alone on the device; the Linux suite in two parts by the `cuda` marker (the second alone on the device) and the Windows suite, each under coverage (R1). From the JUnit records in `results/builder108b/suites/head/`.

| suite | tests | passed | failed | errors | skipped |
|---|---|---|---|---|---|
| CTest, every test (the CUDA build) | 436 | 436 | 0 | 0 | 0 |
| CTest, the `cuda` label | 165 | 165 | 0 | 0 | 0 |
| the device's parity modules (`tests/test_core_cuda_*.py`) | 1866 | 1866 | 0 | 0 | 0 |
| the Linux suite, not `cuda` (WSL2) | 9590 | 9573 | 0 | 0 | 17 |
| the Linux suite, `cuda` (WSL2) | 1876 | 1876 | 0 | 0 | 0 |
| the Windows suite | 3516 | 3449 | 0 | 0 | 67 |

The tiers on WSL2, where every test runs: each tier's node ids (`--collect-only -q -m <tier>`) matched to the two parts' JUnit records.

| tier | collected | passed | failed | skipped | not in a record |
|---|---|---|---|---|---|
| unit | 2983 | 2983 | 0 | 0 | 0 |
| integration | 8403 | 8386 | 0 | 17 | 0 |
| validation | 80 | 80 | 0 | 0 | 0 |
| no tier marker | 0 | 0 | 0 | 0 | 0 |
| all | 11466 | 11449 | 0 | 17 | 0 |
<!-- tables108 suites end -->

### Unit Tests and Integration Tests

The tier rows above: every collected test of each tier passed or skipped and none failed. The
skips are the parity module's cases larger than any slice its budget sums (`tests.test_core_parity`,
the same on every run of this phase) on WSL2, and on Windows the modules that need `_cfdcore`
and the tests that send signals or read `prctl`, which run on Linux only.
Every collected test carries a tier marker: round 1 marked prompt 107's four `TestTheResume` tests
`integration`, and moved the interrupt and parent tests from `unit` to `integration`, since they
start and signal processes (review 108 S7).

### Validation Tests

Phase 6's validation is REQ-N03 at its two levels on each backend (the gate's table below) and the
harness's rows of record under each backend, here by VAL id (T8 gives each row's stop and outer
count). The test-carried validation tests of the earlier phases are the `validation` tier above.

<!-- tables108 validation begin -->
### R8. The validation tests of record under each backend

CLAUDE.md's Validation Tests table for the rows the harness runs (`benchmarks/results.jsonl`; T8 gives each row's stop and outer count). A row whose `passed` is None is reported, not scored, on every backend alike.

| ID | case | method | criterion | reference | core | cuda |
|---|---|---|---|---|---|---|
| VAL-001 | val001_80x40 | staggered-cg | l2_relative_error_u_midchannel | reported, 0.00041077 | reported, 0.00041077 | reported, 0.00041077 |
| VAL-001 | val001_80x40 | staggered-mgcg | l2_relative_error_u_midchannel | reported, 0.00041077 | reported, 0.00041077 | reported, 0.00041077 |
| VAL-001 | val001_80x40_stretched | staggered-cg | l2_relative_error_u_midchannel | reported, 0.00302366 | reported, 0.00302366 | reported, 0.00302366 |
| VAL-001 | val001_80x40_stretched | staggered-mgcg | l2_relative_error_u_midchannel | reported, 0.00302366 | reported, 0.00302366 | reported, 0.00302366 |
| VAL-002 | val002_20x20 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.0214363 | reported, 0.0214363 | reported, 0.0214363 |
| VAL-002 | val002_40x40 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.00454871 | reported, 0.00454871 | reported, 0.00454871 |
| VAL-002 | val002_80x80 | staggered-cg | max_normalized_centerline_error_cubic | reported, 0.00105721 | reported, 0.00105721 | reported, 0.00105721 |
| VAL-002 | val002_80x80 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.00105721 | reported, 0.00105721 | reported, 0.00105721 |
| VAL-017 | val017_216x72 | staggered-cg | rms_u_over_published_rms_scored_lines | PASS, 0.843952 | PASS, 0.843952 | PASS, 0.843952 |
| VAL-017 | val017_216x72 | staggered-mgcg | rms_u_over_published_rms_scored_lines | PASS, 0.843952 | PASS, 0.843952 | PASS, 0.843952 |
| VAL-018 | val018_320x120 | staggered-mgcg | outer_iterations_over_cap_report_only | PASS, 0.4389 | PASS, 0.2926 | PASS, 0.2926 |
| VAL-019 | val019_656x60 | staggered-cg | x_r_relative_departure_report_only | reported, 0.223865 | reported, 0.223865 | reported, 0.223865 |
| VAL-019 | val019_656x60 | staggered-mgcg | x_r_relative_departure_report_only | reported, 0.224582 | reported, 0.224582 | reported, 0.224582 |
| VAL-020 | val020_272x90 | staggered-mgcg | centreline_rms_v_over_v0_report_only | reported, 0.0664615 | reported, 0.0664615 | reported, 0.0664615 |
| VAL-024 | val024_280x50 | staggered-mgcg | largest_scored_width_departure | PASS, 0.14725 | PASS, 0.14725 | PASS, 0.14725 |
| VAL-024 | val024_560x100 | staggered-mgcg | largest_scored_width_departure | PASS, 0.148286 | PASS, 0.148286 | PASS, 0.148286 |
<!-- tables108 validation end -->

### Coverage

Prompt 108's figure (T2b) measured the pytest process alone: lines run in the processes a test
starts (the scenario runner's child, the lock's waiting processes) counted as not run, and the two
platforms were not combined, so the account of what was left was wrong (review 108 B1, test 108
B1). Coverage now follows every process (`pyproject.toml`, `[tool.coverage.run] patch =
["subprocess"]`, with branches on), and the Linux suite's two parts and the Windows suite are
combined by `coverage combine` through `[tool.coverage.paths]`, which maps the Windows copy's
`src\` and WSL2's `src/` onto one tree (`results/builder108b/combine.sh`).

<!-- tables108 coverage begin -->
### R1. Coverage, measured three ways (round 1)

Phase 5's gate: statements 100.00%, branches 99.96% (Windows, the Phase 5 report's Cv1). Round 1's measurements follow every process a test starts (`pyproject.toml`, `[tool.coverage.run] patch = ["subprocess"]`) and combine the Linux suite's two parts with the Windows suite (`coverage combine` through `[tool.coverage.paths]`, `results/builder108b/combine.sh`).

| measurement | commit | statements | per cent | branches | per cent | excluded lines |
|---|---|---|---|---|---|---|
| the gate's record: WSL2, the pytest process alone | d1d6b3999e6a | 8346 of 8405 | 99.30 | 2971 of 3006 | 98.84 | 14 |
| round 1's first commit: every process, WSL2 and Windows combined | 353c08dd5645 | 8381 of 8405 | 99.71 | 2984 of 3006 | 99.27 | 14 |
| round 1's head: every process, WSL2 and Windows combined | 0b0fb9ede517 | 8395 of 8395 | 100.00 | 2996 of 2996 | 100.00 | 19 |
<!-- tables108 coverage end -->

R2 lists every statement and branch arm the first commit's measurement left, each with its source
and how round 1 sorted it: removed (`turbulence_state`, which had no caller), reached by a test
named beside it, or excluded with `# pragma: no cover` or `# pragma: no branch` and its reason on
the same line. R3 lists every exclusion under `src/` at the head with its reason, and what the
head's record leaves.

At round 1's head every statement and every branch arm under `src/` that is not excluded is
run (R1's last row, R3), against Phase 5's 100.00% and 99.96%: criterion 4 is met. No
statement was left that was neither reached nor excludable with a stated reason. Neither
platform alone covers every line (R3's parts): the lock's Windows branch runs on Windows only,
and the core's modules on WSL2 only.

## Phase 6's validation gate

| Row | Criterion | Status | Evidence |
|---|---|---|---|
| REQ-N03 (1), the CPU core | Each block of ADR-017 C within 1e-12 of the reference's output, or bit for bit where the order is copied; iterative blocks at the reference's count | MET | Steps 2 to 5 (prompts 87 to 95): every elementwise block bit for bit on planted and captured inputs, every captured iterative solve at the reference's count; the parity modules in T2's Linux suite. Two premises were decided on the way: the pseudo-inverse judged on its condition (Alex, 2026-11-24), and NumPy's AVX-512 `log` and cube off for parity (Alex, 2026-11-25) |
| REQ-N03 (1), CUDA | The same on the device | MET | ADR-018 items 4 to 7 (prompts 101 to 105): every device block bit for bit the CPU core's on planted and captured inputs, the elementary functions the C library's on 10^8 random arguments a set; T2's CTest `cuda` label and the device's parity modules |
| REQ-N03 (2), the CPU core | Every decision and field inside the band, in its three tiers, on the probe's runs and the five 320x120 scenarios with the placement | MET | Prompt 97 at its own commit, and again here: T6's `core against reference` rows, all ten scenarios PASS in the first tier; T7's placement |
| REQ-N03 (2), CUDA, in every precision it uses | The same for `cuda`; FP64 is the only precision used (ADR-018 H, K item 8) | MET | T6's `cuda against reference` rows, all ten PASS in the first tier; T5: every `cuda` file is its `core` file's bytes but for the stage list, the stored configuration and its hashes; T7's placement |
| Toolchain | The probe's 80x30 runs under WSL2 inside the band of the Windows records | MET | Prompt 86 (2026-11-16), `phase6_toolchain.md` |
| Validation on the core | Every validation row of record but tier 2's, the same verdicts | MET | Prompt 97's (d): sixteen rows, each at the stored outer count |
| Validation on the device | Every row the device's stages run | MET | T8: the sixteen rows under `cuda`, each with the reference's verdict, stop and outer count |

The phase gate's criteria (CLAUDE.md): (1) the planned validation, the rows above, met; (2) every
unit and integration test passes (R4); (3) `ruff format --check` and `ruff check` pass on the
branch; (4) coverage does not decrease, met at round 1's head (R1, above); (5) SYSTEM.md is
current with this pass's interfaces (its history rows of 2026-12-07 and 2026-12-09); (6) this
report.

## The benchmark

### REQ-N03 level 2 under `cuda` (T4 to T7)

The probe's runs (the dust release, the door leak and the filter breach on 80x30; the dust
release and the breach on 160x60) and the five product scenarios on 320x120 were run under the
reference, `core` and `cuda` (T4), each side's clean-out, breach and seal leak taking its own dust
release's flow states as prompt 97's did. Every `cuda` file is its `core` file's bytes but for
the stored configuration, its two hashes and the stage list (T5), so every decision, stop, sweep
count, frame, budget and reading under `cuda` is the CPU core's. Against the reference, every one
of the ten scenarios passes in the band's first tier on both backends (T6), with the same records
bit for bit as the core's against the reference; the placement under `cuda` gives the reference's
units, cells and order (T7). FP64 is the only precision `cuda` uses: ADR-018 K item 8 closed with no
stage in single precision.

### The validation rows under `cuda` (T8)

All sixteen steady rows of record ran under `cuda`; the device's stages refused none. Each has the
reference's verdict, stop and outer count, as the core's rows of prompt 97 have, and every value
the core's.

### The wall time (T9 to T11)

The dust release from rest under each backend, each run alone through `scripts/run_scenario.py`:
three sessions on 320x120 and two on 160x60 and 80x30, the order rotated (T9). On 320x120 the
median of the sessions' reference over `cuda` is 46.41 on Windows' wall, each session above 46
(T10), so prediction (d) holds with room: an overlap with another job slows the reference and
raises the ratio. No session was free of other work: T11 lists two Python processes, not
identified, before the first session's `core` and `cuda` runs. The `cuda` run is about a
minute where the reference takes about 45 minutes and `core` six and a half. The march gains more
than the flow solve on every grid (T10's two right columns); the cause was not measured here. The device's lead
over the CPU core grows with the grid, from 1.11 on 80x30 to 2.94 on 160x60 and 6.53 on 320x120,
the device's work on 80x30 being too small to fill it.

The machine was shared, and the records say with what (T11 before each run; the notes in
`results/builder108/timing_set_aside/README.txt` for what started during one):

- A first session 3 on 320x120 ran its reference beside another project's GPU job of twelve
  processor workers, which started a minute into it. It was stopped and set aside (T9b) and the
  session made again whole on 2026-12-08.
- Session 2's reference overlapped another GPU job for its last 18 minutes; its wall is 0.9% above
  session 1's. It is kept.
- The 2026-12-08 sessions ran beside another project's two trial runs in Docker, which shares the
  WSL2 VM, from 25 s into session 3, and from 08:45 beside a third project's scripts and tests
  (T11's `vmmemwsl`, `com.docker.backend` and `python` entries). Session 3's reference wall is 3.4% above session 1's.
- WSL2's clock stepped during the 2026-12-08 runs (T9's clock steps), its `perf_counter` up to 6%
  ahead of Windows' clock on the long ones. The wall of record is Windows' clock, as the scoring
  set before the runs.

The device's SM clock had a median at its full 2,550 to 2,565 MHz in every `cuda` run (T9). Prompt
97's 320x120 timing put the reference over `core` at 6.79; it is 6.75 to 7.44 here (T10).

The overlaps do not bear on (d)'s verdict, since every session holds by more than half again the
threshold; T10's ratios are those of a shared machine, not of the device alone.

## Implementation decisions of this pass

**The runner's interrupt (section 0; Alex, 2026-12-06; test 107 S5).** Since prompt 107 a
`cuda` run's runner runs the scenario in a child that inherits the device's lock, and Ctrl-C killed
the child a quarter of a second after the interrupt (`subprocess.run`'s own wait), where the one
process before it had ended at the end of its current core call. Now the child runs in a session
of its own, so a terminal's interrupt reaches the runner alone; the runner passes it to the child
and waits `GRACE_SECONDS` (30) for it, and kills a child still running then or at a second
interrupt (`run_child`, `stop_child`); the runner then ends by the interrupt, as a one-process run
does, and releases the lock. On Linux the child asks the kernel to end it when the runner dies
(`prctl(PR_SET_PDEATHSIG, SIGKILL)`, `end_with_parent`), and kills itself where its parent is no
longer the runner that named itself in `CFD_RUN_PARENT` (a runner that died before the request
sends no signal). A child started by hand or a test process taking the child's path makes no
request. The tests (`tests/test_run_scenario_interrupt.py`) run the real runner and the real
child's path with the run replaced by a stand-in (Linux, no device, so CI runs them) and one march
on the device interrupted mid-run whose file restarts to the uninterrupted run's bytes; T3 lists
the thirteen planted defects, each caught.

*Round 1 (review 108 S1 to S3, test 108).* `Popen.wait` waits a quarter second after a
KeyboardInterrupt for a child it takes to share the terminal's interrupt, and a second interrupt
inside that quarter second was taken for the first, so the runner waited out the grace period. The
runner now counts its interrupts in a SIGINT handler of its own while the child runs and polls the
child (`Interrupts`, `wait_for`): a second interrupt at any time after the first kills the child,
and a test sends two 0.02, 0.1 and 0.2 s apart. The child's own session is now pinned by a test.
The device's interrupt test waits for the march's first checkpoint before it signals, so it no
longer rests on the march's speed, and its docstring no longer claims to catch a child killed in a
write: a child killed at once leaves a file that restarts from the same checkpoint, which the
stand-in's tests catch instead. A `CFD_RUN_PARENT` that is not a process id is refused by name.
Two limits are recorded and not changed. The device's flow solve is one core call, so an interrupt
during it waits for the whole solve: up to 20.5 s on 320x120 (test 108 S7) against the 30 s grace,
and a flow solve longer than the grace is killed, not ended; its file restarts from what it holds
(test 108 B6). An interrupt read between chunks of the flow solve is carried to Phase 8. And the
child's own session means Ctrl-Z stops the runner and not the child, which runs on and holds the
device's lock until the runner is resumed or ended.

Every plant was applied again at round 1's head (R6): the builder's thirteen and the tester's
fourteen of the runner, ported to the new wait, round 1's own four, and the device code's eighteen.
Each is caught but six. Three are the tester's device variants of the runner's plants (the child
killed at once, SIGTERM passed on, the child in the runner's session), which the device test does
not tell from the unchanged tree, since each leaves a file that restarts from the same checkpoint;
their stand-in variants are caught. Three are device code plants that test 108 found equivalent on
every input it reached (the host step ignoring `go`, the flow solve always passing `go`, a refused
build still inverted): extra host work, the same results. The device interrupt test, run again and
again on the unchanged head, passed every time (R7), which settles test 108's U1.

*Round 1 (review 108 S4, test 108 S5).* No device test passed the host step a cutoff other than
1e-15, so a fixed cutoff passed them all: `DeviceMultigrid.TheCoarsestInverseAtEveryCutoffIsTheCPUCores`
compares the build's status, the inverse and a cycle with the CPU core's at cutoffs of 0, 1e-6, 1e-3
and 0.5, with a guard that the cutoff changes the CPU core's inverse on the planted systems.
`time_graph`'s two launches and host step are pinned by
`DevicePressureCorrection.TimeGraphReplaysTheWholeCorrection`, which writes NaN over the
correction's outputs on the device before it and reads them back after. R6 has both plants caught.

**The device form of the coarsest pseudo-inverse removed (section 1; Alex, 2026-12-04).** The
one-block eigensolver, its planted entry and the switch are gone (ADR-018 F, as built); wherever
there is a coarsest level (the multigrid) the CPU core's eigensolver forms its pseudo-inverse
between two launches, in the corrector, in the planted solver (whose multigrid solve is now two
graphs) and in the flow solve's outer iteration. The host step is written once and the corrector's
form follows its preconditioner (`has_coarsest`). Tests of the device eigensolver alone were
removed (three GoogleTest cases, two parity tests); the rest were rewritten onto the one form, the
planted coarsest systems now through `DeviceMultigrid2`, and one case added for the planted
solver's not-converged status. Five defects planted in the host step were each caught by
GoogleTest and by the parity modules (T3). CLAUDE.md's counts for a change under `core/` are T2's.

A premise of the prompt does not hold in full: the removal takes away the one place the flow solve
nests a while node in a while node under the multigrid only. Under the Jacobi preconditioner
there is no coarsest level and the flow solve's chunk stays one graph with the conjugate gradients'
while node nested in the outer iteration's; the harness's `staggered-cg` rows run that path. The
march's chunk nests too (each step's solves in the steps' while node, ADR-018 F, prompt 102), by
design. So the driver's events on a shared device (CLAUDE.md) can still come from a `cuda` run's
march and from a Jacobi flow solve. Removing the Jacobi path's nesting would put a host wait in
every outer iteration of those solves; it was not done, and is for Alex.

## Alex's decisions in the phase

| Date | Decision | Where recorded |
|---|---|---|
| 2026-11-15 | Six decisions: Linux the primary target; the whole step in C++; the order (the CPU core, then CUDA on 2D, then 3D); written per direction; double precision on the CPU, single precision stage by stage on the device where it pays; parity at two levels | ADR-017, "Decisions already taken" |
| 2026-11-15 | The dust release's several positions deferred until after the port; nine positions approved | PLAN, Deferred |
| 2026-11-15 | A converted-office room type, after the port | PLAN, Deferred |
| 2026-11-16 | ADR-017 accepted on twelve answers, the band in three tiers and single precision held to the same bar among them; the 3D model its own phase (Phase 8) | ADR-017, Status |
| 2026-11-16 | Run files written on the Linux file system and copied into `results/` (prompt 86's (c)) | CLAUDE.md; `phase6_toolchain.md` |
| 2026-11-20 | The core built for `-march=x86-64-v3`, the flux's face value in blocks; `std::experimental::simd` not adopted | CLAUDE.md; `phase6_scalar_perf.md` section 9 |
| 2026-11-23 | The momentum predictor written per direction, ready for 3D | `phase6_momentum.md` |
| 2026-11-24 | NumPy pinned to 2.4.4; the pseudo-inverse judged on its condition | `phase6_pressure.md` |
| 2026-11-25 | The C library's `log` and `pow` in the core, parity with NumPy's AVX-512 loops off; no scale adopted for a corrected velocity | ADR-017 G; `phase6_turbulence.md`; `phase6_pressure.md` |
| 2026-11-27 | The 320x120 limits unchanged, resting on one flipped stop's measured effect; the sweep counts carried to the CUDA step; the 320x120 timing session made again | ADR-017 H; `phase6_end_to_end.md` section 13 |
| 2026-11-28 | On 320x120 the class fields read against the probe's spread (the orchestrator, with every comparison made again) | ADR-017 H |
| 2026-11-29 | ADR-018 accepted on six answers: bit for bit first; Arm's optimized-routines for the elementary functions; the `cuda` backend with the stages ported so far; the sweep counts in the run file; a quarter faster as single precision's margin; WSL2 the platform of record | ADR-018, Status |
| 2026-11-29 | The one-flip effects apply to the product room only (`room_fingerprint`) | ADR-017 H; `phase6_sweep_counts.md` |
| 2026-11-29 | The CPU core's threads after the CUDA step or at Phase 8's opening | this report (first recorded here) |
| 2026-11-30 | The shared marks (`CFDCORE_SHARED`) | `phase6_device_class_step.md`, round 1 |
| 2026-12-01 | The march's two losing forms of the sums removed | ADR-018 F |
| 2026-12-03 | The website's series | this report (first recorded here) |
| 2026-12-04 | The coarsest pseudo-inverse on the host the default (ADR-018 F closed); the device form to be removed at the gate | ADR-018 F; `phase6_device_flow.md` |
| 2026-12-05 | The device's lock and the resume after error 719; both readings of "a quarter faster" recorded | ADR-018 J and H |
| 2026-12-06 | The runner's interrupt: a grace period of 30 s, the child ended with its runner | this report, section 0 |

## What did not go as planned

105 predictions were set across prompts 84 to 107 (with 97b's and 106b's), each committed before
its runs; 85 held and 20 failed. Two failed on their first record and hold on the record of
reference, both because the device had idled before it was timed (100 (c), 102 (d)); one held on a
window chosen after the runs and fails on the prompt's reading (107 (b)). The failures, grouped by
what they taught:

- **Speed on the CPU core, per block, short of ten or five times (87 (b), 88 (c), 93 (d), 94 (d)).**
  The flux reached 9.7 to 12.1 per call on 320x120, the first Jacobi solve 1.5 to 1.7, a
  correction 4.3 to 4.9, a turbulence step 3.9 to 4.3. Each named its cause: a sweep loop the
  compiler did not vectorise (which prompt 89's block style fixed and wrote into CLAUDE.md), the
  conjugate gradients' passes over arrays beyond the L2. The lesson: a speed-up per block is set by
  the loop's form and the memory it walks, and a threshold set before the form is measured is a
  guess.
- **The run's profile (84 (a) to (d)).** The march holds four fifths of a run, but its largest
  stage is the flux, not the implicit solve; the pressure correction is two fifths of an outer
  iteration, not half; the cost per cell falls by half from 80x30 to 320x120, not by five; and
  the flux is above one operation per byte. What it taught set the phase: the plan's two kernels
  bounded a run's speed-up at about 2.3 to 2.8 (profile 84 T12), which is why the whole step went
  to C++ (ADR-017 decision 2).
- **The toolchain's file system (86 (c)).** A run file on `/mnt/c` cost a fifth of the wall
  against the Linux file system; run files are now written on Linux and copied (Alex,
  2026-11-16).
- **The flags (89 (e)).** `-march=native` moved a kernel by 29%: the build is fixed at
  `-march=x86-64-v3` (Alex, 2026-11-20), so its results do not depend on the machine it was built
  on.
- **Parity's premises (93 (b), 94 (a)).** The pseudo-inverse is not within 1e-12 of NumPy's on
  ill-conditioned planted systems, mostly by NumPy's own error: it is judged on its condition and
  NumPy is pinned (Alex, 2026-11-24). NumPy's AVX-512 `log` and cube are not the C library's: the
  core calls the C library and parity runs with those loops off (Alex, 2026-11-25).
- **The band on 320x120 (97 (a)).** A tolerance 1% tighter flipped up to 1,385 Jacobi stops per
  class and moved the class fields beyond two limits with no decision moved. Prompt 97b found the
  mechanism; the limits were kept on one flip's measured effect and the per-step sweep counts went
  into the run file (Alex, 2026-11-27; ADR-018 I).
- **The end-to-end speed on the CPU core (97 (e), 98 (e)).** The reference over the core fell
  from about 13 on 80x30 to 6.8 on 320x120, not the 8 asked: the reference gets cheaper per cell on
  finer grids, the core does not get dearer (98's answer).
- **The device's speed, part by part (101 (e), 103 (d)).** The class step on the device was 3.2
  times as fast as the CPU core's, not 5: its time is its kernels' own durations, not the graph's nodes. The
  correction on the device was slower than the CPU core's on 320x120 (0.36): the one-block
  eigensolver's chain of dependent rotations. The host form of that pseudo-inverse became the
  default (Alex, 2026-12-04) and is removed from the device here.
- **The tools (106 (a)).** compute-sanitizer attached and found no error of ours, but lost the
  context in the graph-driven suites; with the context kept (`--destroy-on-device-error kernel`)
  it ran the march's and the planted solve's suites whole.
- **The host's work (107 (b), (c)).** The march's per-step host work was not where the time was:
  the host's own work fell by less than half (0.602) and the run's time by less than 15% (0.885).
  What is left is the start-up and the flow solve's host side.
- **Timing an idle device (100 (c), 102 (d), first records).** Both failed on a device timed after
  it had idled and hold on a device held busy a second first; that is now CLAUDE.md's rule.

## What is carried

| Item | State | Where recorded |
|---|---|---|
| The shared device's unexplained deaths | Open. A context died twice in a day of shared runs (error 719, once with "SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed"), unexplained; processes sharing the device draw the driver's event 13 from nested conditional nodes with no wrong result. The rule stands: a `cuda` run whose record matters runs alone on the device, and a 719 is a rerun; the runner resumes after one (prompt 107). No run of this pass died. The nesting remains in the march's chunk and in the flow solve under the Jacobi preconditioner (section 1 above) | CLAUDE.md, Testing; `phase6_device_flow.md`, round 1; `docs/prompts/check-105b.md` |
| The sanitizer's open items | Open: racecheck's process ending on the unplanted planted test; `direction_kernel` losing the context when instrumented; synccheck dropping records in the new form; the kernels no finished run instrumented, per tool. The device's code changed here by more than removal: the planted solver's multigrid solve is now two graphs, and its build and preconditioner cross to the host for the pseudo-inverse (section 1). No sanitizer run was made of the new form | `phase6_fp32_ceiling.md`, round 1 section 3 (tables106 T16c); ADR-018 K item 8 |
| The three stalled flow states | Open: the widest inputs on 320x120, the door's open state at the control arm on 160x60, the vents room on 80x30 from rest; the product's inputs converge | PLAN, Deferred |
| The dust release's several positions | Deferred until after the port (Alex, 2026-11-15); the port is done, so the wait is over. Nine positions approved; the set cover's cap measured (prompt 82) | PLAN, Deferred |
| The converted-office room type | After the port (Alex, 2026-11-15); the wait is over | PLAN, Deferred |
| The CPU core's threads | After the CUDA step or at Phase 8's opening (Alex, 2026-11-29); ADR-017 G keeps every bit the same at any thread count | ADR-017 G; this report |
| An interrupt in the device's flow solve | Carried to Phase 8 (round 1). The flow solve is one core call, so an interrupt waits for the whole solve, up to 20.5 s on 320x120 against the 30 s grace; a longer solve is killed, not ended, and its file restarts from what it holds. The proposal: read the interrupt between chunks of the flow solve | this report (Implementation decisions); ADR-018 J; CLAUDE.md, Testing |
| The SysML model of the system's structure | Planned after the port | this report (first recorded here) |
| The website's series | Alex, 2026-12-03; for Phase 7 (the portfolio page is a Phase 7 deliverable) | this report (first recorded here); PLAN, Phase 7 |

## Phase Gate Criteria

1. **All planned validation tests pass.** Holds: the validation gate's rows above, the harness's
   rows by VAL id under each backend (R8), and every test-carried row of the earlier phases in the
   suite's `validation` tier (R4).
2. **All unit and integration tests pass.** Holds: every suite of R4 passes with no failure and no
   error at round 1's head, 0b0fb9e (prompt 108's at c33b06a's tree, T2, also passed).
3. **No ruff errors.** Holds: `ruff format --check .` and `ruff check .` pass at the report's
   commit.
4. **Coverage does not decrease.** Holds at round 1's head: every statement and branch arm not
   excluded is run, with the suites' child processes followed and the Windows and WSL2 suites
   combined (R1), against Phase 5's 100.00% and 99.96%. Prompt 108's figure (T2b) had measured the
   pytest process alone on WSL2, and its account of what was left was wrong (review 108 B1). What
   the whole measurement left at round 1's first commit is sorted line by line in R2: removed,
   reached by a named test, or excluded with its reason on its line (R3 lists the exclusions:
   internal `AssertionError` guards and two branch arms no input can take).
5. **SYSTEM.md is current.** Holds on the generated regions (`scripts/gen_system_map.py --check` at
   the report's commit) and on the hand-authored ones: each step's pull request brought the core/
   row and the contracts current, and the Document History carries this gate (2026-12-07) and its
   round 1 (2026-12-09).
6. **The report is filled out and committed.** This report. The verdict at its head is for Alex.

## Deviations from Architecture

- **Modules.** `core/` (the C++ library `cfdcore`, its CUDA module under `CFD_CORE_CUDA`, the
  binding `_cfdcore` and their tests), `src/core_backend.py` (the `core` and `cuda` backends) and
  `src/device_lock.py` (prompt 107), as ADR-017 E and ADR-018 planned them, the last added by
  decision. SYSTEM.md section 3 is generated from the source.
- **Interfaces of this pass.** `scripts/run_scenario.py` gains `run_child`, `stop_child`,
  `end_with_parent` and `grace_seconds`, and reads `CFD_RUN_GRACE_SECONDS` and `CFD_RUN_PARENT`;
  round 1 adds `Interrupts` and `wait_for`, `stop_child` takes the interrupts' count, and
  `core_backend.turbulence_state`, which had no caller, is removed.
  `_cfdcore.device_pseudo_inverse`, `core_backend.COARSEST_ON_HOST` and the corrector's
  `coarsest_on_host` are removed; the device's corrector gains `has_coarsest`.
- **Configuration.** `solver.backend` (`reference`, `core`, `cuda`; prompts 96 and 99) in the restart
  hash; the device's stage list stored as `config@device_stages`; the per-step sweep counts in the
  run file (ADR-018 I).
- **Requirements.** REQ-N03's two levels as ADR-017 set them, the pseudo-inverse judged on its
  condition (Alex, 2026-11-25).
- **The extension point** `v_ext` is preserved in the core's march (`core/include/cfdcore/transport.hpp`)
  and passed nothing (ADR-007).

Each change was recorded in SYSTEM.md's Document History when it was made.

## Lessons Learned

- **Bit for bit made the gate cheap.** Because the device was held to the CPU core's bytes, every
  `cuda` run here was checked by a byte comparison with named exceptions, not a band, and a stop
  rule could be one bit. A band would have needed a spread per scenario.
- **A threshold set before the loop's form is measured is a guess.** Most of the phase's failed
  predictions were speeds per block, and each failed on a cause the measurement then named.
- **A device that has idled runs slow for a fraction of a second.** Two predictions failed on that
  alone and hold on a device held busy first; it is now CLAUDE.md's rule.
- **The device's time is its kernels' own.** The graph's nodes cost little; the class step and the
  correction were bounded by what their kernels did (a chain of dependent rotations in a single
  block), which is why the host form of the pseudo-inverse won and the device form is gone.
- **Coverage of a program that starts processes has to follow them.** The gate's figure counted
  as not run 26 lines (test 108 B1) the suite runs in the scenario runner's children and the lock's waiting
  processes, and the account of what was left that rested on it was wrong. Measured whole, the
  question was settled in one pass.
- **A shared machine needs a gate on load, not a record of it.** The timing waited for the device to
  be free, but recorded the processor's other users only before each run. A job of another project
  that started a minute into a reference run overlapped it whole; the session was set aside and
  made again (T9b). A run of record should wait for the processor as it waits for the device.

## The proposed verdict

The builder's proposal is PASS, restated in round 1. Prompt 108 proposed CONDITIONAL PASS on
criterion 4 alone; measured whole (every process, both platforms), the coverage left 24 statements
and 22 branch arms, and round 1 removed, reached or excluded each with its reason (R2, R3). The
case, for Alex to decide:

**Why PASS.** Every planned validation row is met; every suite passes at round 1's head (R4); lint
and the system map pass; SYSTEM.md is current; coverage does not decrease (R1). The four
predictions of this pass hold (T0), and the ten scenario pairs and both restarts made again through
round 1's runner equal origin/main's files (R5). Every `cuda` run is its `core` run's bytes but for
the named items, every scenario passes the band's first tier against the reference on both
backends, and nothing found here or in round 1's review and test is a wrong computed result
against a stated contract.

**What a PASS rests on that is not a test.** The exclusions (R3): internal guards that no input
the core accepts can reach, and two branch arms no input can take; each says why on its line. And
two limits of the runner's interrupt, recorded and carried: an interrupt during the device's flow
solve waits for the whole solve, so a solve longer than the 30 s grace is killed, not ended (Phase
8), and Ctrl-Z stops the runner and not its child.

**What Alex may want to decide beside the verdict.**

1. **The nesting that is left.** The flow solve under the Jacobi preconditioner and the march's
   chunk still nest a while node in a while node, which is what draws the driver's event 13 on a
   shared device. Removing it costs a host wait per outer iteration of a Jacobi solve; the rule of
   a `cuda` run of record alone on the device stands meanwhile.
2. **The shared device's deaths.** Still unexplained (What is carried).
3. **The work the port held back.** The dust release's several positions and the converted-office
   room were deferred until after the port (Alex, 2026-11-15); the port is done. The CPU core's
   threads were set for after the CUDA step or Phase 8's opening (2026-11-29).
4. **The interrupt in the flow solve.** Read between chunks of the device's flow solve, so that
   an interrupt there ends the child at a chunk's end (carried to Phase 8 above).

## The decision

Alex, 2026-12-09: PASS. What is carried stays carried as the section of that name records it; none of it is a condition. Phase 7 is next.
