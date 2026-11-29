# Phase 6 Step 7, Second Pass: The Sweep Counts in the Run File and the `cuda` Key (prompt 99)

**Date:** 2026-11-29
**Prompt:** 99 (`docs/prompts/cc-prompt-99-sweep-counts.md`)
**Branch:** `phase6/sweep-counts`
**Status:** done. (a), (b), (c) and (d) hold; every planted defect is caught.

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

## Results

Every number is in `docs/reports/probe99/tables99.md` (T0 to T11), which
`docs/reports/probe99/tables99.py` generates from the records in `results/builder99/`;
`tables99.py --check` refuses a table the records do not generate and a record of a commit whose
files it was computed by differ from HEAD's. The probe's runs, their comparison and the planted
defects are of daed930; the suites ran on 00f7ad4, the code and its tests, and nothing they read
changed after it.

### The predictions scored (T0)

- **(a) HOLDS.** Each of the twelve runs holds every dataset and attribute of prompt 96's record
  of it, bit for bit, with the three datasets of `/transport/sweeps/` added and nothing else; only
  the attributes a run measures differ (`/config`'s provenance and the flow states' timings, named
  in T2). The reference's counts and cap flags equal the core's at every step and class on all
  five scenarios (T3).
- **(b) HOLDS.** Each `cuda` run differs from the `core` run in `/config` alone: its text in
  `solver.backend`, its two hashes with it, and the stage list it carries (empty, where the
  core's file carries none). Every other dataset and attribute is the core's, the sweep counts
  among them (T4).
- **(c) HOLDS.** The comparator counts T15's differing class-steps on the 320x120 pair, class by
  class, every one the variant's one sweep more (T5). The core's counts equal prompt 97b's
  instrument's at every step of both runs (T6), as the core's march being the reference's bit for
  bit implies.
- **(d) HOLDS.** On each backend the restarted run's counts and flags are the uninterrupted run's
  bit for bit, and so is every other record the comparator reads (T8).

No stop rule was met: no dataset changed under `reference` or `core` beyond the new group, the
320x120 flip count is 97b's, and no step needed `sudo`.

### 1. The sweep counts in the run file

`/transport/sweeps/` sits beside `/transport/sensors/` and holds three datasets: `steps` [n]
int64, from step 1 on (step 0 is the initial field, which no solve made); `sweeps` [n, classes]
int32, each class's Jacobi sweeps in its implicit solve; `capped` [n, classes] bool, whether that
solve stopped at `max_diffusion_iter` before its stop held. They are chunked by 1,024 steps, so a
320x120 run's 33,119 steps are 33 chunks. `RunFile.write_sweep_counts` appends them and refuses
counts that are not integers or flags that are not bools, shapes that disagree with each other or
with the file's classes, a count outside 0 to the largest int32, and steps that are not
increasing and above the last; `read_sweep_counts` returns None for a file without the group,
every file before this step, which the comparator reads as counts unknown.

Both marches hold each step's row beside the sensor readings and write it in `flush`, where the
readings are written: with every frame, before every checkpoint and at the end, with or without
sensors. The reference reads `TransportSolver.last_diffusion_sweeps` and `diffusion_converged`
after each class's solve, in class order; the core's rows are `march(n)`'s `sweeps` and the
negation of its `converged`. `discard_after` trims the group with the readings, and
`discard_march` drops it with `/transport/`, so a restart's record is the uninterrupted run's
(T8). A run that breaches loses the rows after its last write, as it loses the readings.

### 2. The comparator's count and its reading of the middle tier

`compare_runs.count_flips` matches the two runs' counts step by step and returns, per class, the
steps whose counts differ, which way, the largest difference and each run's capped steps; it
returns none, with the reason, when either file holds no counts or the two hold counts of other
steps or classes. The comparison carries the result for every pair (`Comparison.flips`, its first
report line and its JSON).

A class field (the concentration over the stored frames, its pointwise reading, the leftover's
change) whose largest difference lies between the spread and the limit is now read per class:
it passes when every class whose difference lies above the spread has differing steps and a
difference at most their number times one flipped stop's effect on the reference's grid
(`ONE_FLIP`). Otherwise it fails as before, its note naming the reason: the counts unknown, no
effect measured on the grid, no differing step for a class, or a difference above its bound. The
constants are T17a's and T22's largest of one sweep more and one fewer, rounded up at the third
digit, with the file each was read from (T11). 80x30 has none, since its variant flipped no
stop, so on 80x30 the middle tier stays unexplained. The sensor channels and the flow fields keep
their rules, and a field beyond its limit fails whatever the counts.

On the 320x120 pair the concentration's middle tier is now explained, and the pointwise
concentration and the leftover's change stay beyond their limits, as prompt 97 found: the limits
are Alex's of 2026-11-27, and the pair fails on them (T7). The bound a class's flips give is far
above the field's difference, the looseness T22's sixth column showed for the fields, which carry
each flip's difference away rather than add it up.

### 3. `solver.backend: cuda`

`config.py` accepts `cuda` (`BACKENDS`), and refuses it with a transient section as it refuses
`core`. `check_core_module(backend)` is where it is refused: `_cfdcore` must import, and under
`cuda` it must answer `cuda_device()` with built and available both true, each refusal naming
its reason (a module built before this step, one built without `CFD_CORE_CUDA`, or no device with
the runtime's message). `core_backend.require_core(config)` calls it first in `CoreSolver` and
`CoreRun`, so a run is refused before it writes a file; reading a finished `cuda` run file needs
neither module nor device. The binding's `cuda_device()` answers from the device module when the
module is built with `CFD_CORE_CUDA`, which `scripts/build_core.sh` now hands pip as it hands
CTest, with the same compiler; built without, it answers built false.

A `cuda` run builds the core's run and solver; the stages on the device are
`core_backend.DEVICE_STAGES`, empty until the class step is ported (ADR-018 K, step 4). The run
file records them in `/config` as `device_stages`, and `restart_hash` hashes them after the
configuration's text when they are given, so a `cuda` file refuses a restart on `core` by the key
and a restart under another set of stages by the list, naming both. Every other backend records
none and hashes as before, so no stored hash moves.

### 4. The tests

| What | Where |
|---|---|
| The group written in chunks and read back bitwise; trimmed by `discard_after` and dropped by `discard_march`; each refusal; a file without it read as unknown | `tests/test_io_manager.py`, `TestSweepCounts` |
| The stage list stored, read and hashed (its order too), `None` hashing as before; a restart on another list refused; each refusal of a list that is not of names | `tests/test_io_manager.py`, `TestDeviceStages` |
| Each step's row is its own five solves by class (an instrument on `implicit_step`, two classes released nothing so the columns differ); a capped solve flagged; the counts written without sensors and carried across a restart; every restart test reads them | `tests/test_time_integration.py`, `TestSweepCounts`, `same_frames` |
| `cuda` refused at the solver, the factory, the run state and the run where no device is found or the module is built without CUDA; the stages recorded and in the restart hash; a cuda file refused on core | `tests/test_time_integration.py`, `TestBackendKeyInTheRun` |
| The core's counts are the reference's on the same run; a core restart carries them | `tests/test_core_backend.py` (parity) |
| A `cuda` run is the core's in every dataset but `/config`'s text, hashes and stages; its restart carries the counts and is refused on core; the key builds the core's parts where a device is found (marked `cuda`) | `tests/test_core_backend.py` |
| `cuda` accepted at load without module or device; refused with a transient section, without the module, by a module of an earlier build, by one built without CUDA, where no device is found; the reference refused as a compiled backend; the harness's copy checked | `tests/test_config.py`, `TestCudaBackend` |
| The count per class on planted counts (which way, the largest, the caps); unknown for a missing file, other steps, other classes | `tests/test_compare_runs.py` |
| On a planted pair: the count reported; the middle tier explained by enough flips; unexplained with no flip, its bound exceeded, the grid unmeasured, the counts unknown, the flips in another class; the sensor channels unexplained by flips; `ONE_FLIP` at or above its measurements | `tests/test_compare_runs.py` |
| The Python module built with CTest's `CFD_CORE_CUDA` and compiler | `tests/test_build_core_script.py` |

The `cuda` tests ran on this machine with `CFD_REQUIRE_CUDA=1` and none skipped; the WSL2
suite's skips (T10) are all `tests/test_core_parity.py`'s, which were there before. Every test
that asserts a stored hash is unchanged: the branch changes six test modules, and the five
functions among them that hold a stored hash at the base are the same at the head
(`results/builder99/hash_tests.json`, `docs/reports/probe99/hash99.py`).

### 5. The planted defects (T9)

`docs/reports/probe99/plants99.py` plants each defect in a copy of the commit's tree and runs the
tests that should catch it. The first seven are the prompt's list: a class's counts written under
another class, a chunk's counts left untrimmed on a restart, the count taken over the steps that
agree, the effect of the wrong grid, a middle tier explained with the counts unknown, `cuda` built
where no device is found, and the stage list left out of the restart hash. The rest are the
builder's, one per rule of the step the list does not reach.

### 6. The suites (T10)

The Windows suite, the WSL2 suite with the core and the device required, and CTest with
`CFD_CORE_CUDA=ON`, each with no failure. `ruff format`, `ruff check` and
`scripts/gen_system_map.py --check` pass.

Every plant is caught (T9): fourteen on Windows, four under WSL2 with the core and the device.
The two Linux plants of the stage list are caught by the `cuda` fixture's restart, which refuses
the stages it is handed against the ones the file holds; they show as an error of the fixture
rather than a failed assertion. The same tests pass on the unchanged tree on both platforms.

### 7. How the records were made

The probe's first queue ran at 2b3bd89. Its comparison then failed on a defect of its own
(`datetime.isoformat` handed the precision as the separator), and the table generated from a
dry run of the fixed comparison read (a) and (b) as failing on attributes that hold lists of
strings, which the instrument compared by the bytes of their object pointers rather than by
their text. Both were defects of the probe, not of the code under test: the datasets and every
numeric attribute were equal. The two fixes went into the probe's commit (amended to daed930),
the first records were moved to `results/builder99/superseded_2b3bd89/`, and every run, the
comparison and the plants were made again at daed930. All 23 remade run files hold the first
set's datasets bit for bit, and the remade comparison equals the dry run's item for item.

## For Alex

Nothing blocks. Three readings of the step as built, for the record:

1. **The bound is loose on 320x120.** One flipped stop's effect times a class's flips is far
   above the field's difference (T7), as T22's sixth column found for the fields. Read with
   Alex's limits, a 320x120 class with at least 39 flips (1e-6 over 2.58e-8) explains its
   concentration anywhere in the middle tier; 15 flips do so for the pointwise reading and 14 for
   the leftover's change. On the diffusion variant every class has hundreds, so the rule there
   reduces to "some flip in each class above the spread". The leftover, which adds exactly over
   its flips (97b's T20), is the field the bound is tight for.
2. **`ONE_FLIP` is keyed by the grid's cell counts alone.** The effects were measured on the
   product room's dust release; another room meshed 320x120 would be read with them. Only the
   product room runs on these grids now.
3. **The constants are rounded up at the third digit** (T11), so that none lies below its
   measurement; the tables of prompt 97b show two digits, rounded to the nearest.
