# Phase 7, step 3: the decision tools in 2D, part 1: the release batch and its reference

**Date:** 2026-12-11
**Prompt:** `docs/prompts/cc-prompt-112-decision-batch.md`, branch `phase7/decision-batch`
**Status:** built; the predictions committed before the gate's product runs. The product
batch is Alex's to run overnight; prompt 113 builds the page against the record this step
puts in the model.

**Erratum (prompt 122, 2026-12-27).** The batch's numbers here (its wall times, coverages, clean
times and tracings) are prompt 112's, on a flow state with no record of its stop and a frame
every 500 steps. The records of record are now prompt 122's batch, on a flow stopped by rule v6
with a frame every 100 steps; its numbers are the tables of `docs/reports/probe122/tables122.md`
(`docs/reports/audit_round3.md`). The numbers below are not rewritten.

## What this step is for

The decision tools answer four questions for a room's vent layout under normal operation:
where sensors should go; given a detection, where the release could have been; how long
until the whole room is clean after a release; and, for any layout, what share of likely
releases it detects. All four rest on one batch of forward runs: the equipment dust release
moved to each spot of a lattice over the room's air, each run read into a record per unit
release. This step builds that batch, the Python reference that answers the four questions
from its records, and the model's contract for the record, which prompt 113's page reads.

## Predictions (builder, 2026-12-11, before the gate's product runs)

Made before any run on 320x120 and committed alone, from three sources: prompt 110's nine
runs of the same release on the same flow state and device (`docs/reports/phase7_dust_positions.md`,
each 27 to 39 s for 120 s of room time); the batch as built; and a coarse trial of the batch on
80x30 on the CPU, 33 spots at a 0.8 m spacing (table T0 of `docs/reports/probe112/tables112.md`).
The trial is not the product's answer: 80x30's cells are four times wider, and its plumes spread
wider than the product grid's (prompt 110 found the product's narrow and separate). (b) to (d)
are scored when Alex's overnight batch lands, at the spacing the gate chooses.

**(a) One spot's wall time on 320x120 under `cuda`: 60 to 95 s for each of the two timed
spots (the releases at 3.8 and 5.1 m), each in two runs (to 120 s, then to 240 s).**
Mechanism: the first run is prompt 110's run of the same release, 27 to 39 s with its start-up;
storing a frame every 500 steps instead of every 100 writes a fifth as much, so it is no slower.
The second run restarts from the first's last-step checkpoint, reads the flow state from the
run file again (about 4 s of start-up), and marches 120 s more, about the same again. Reading
each run's frames into the record adds a second or two. Two runs, because on the trial 24 of
33 spots needed exactly two (T0): a release on a tool top is carried to a return within a
minute of its end, and every air cell then falls below the class limit over the largest size
(35.2 per cubic metre per unit release) within some tens of seconds more, before 240 s less
the 60 s hold. If a spot takes three runs, the room clears more slowly on the fine grid than on
the coarse one and the batch's projection is low; if a run is slower than prompt 110's, the
restart or the record costs more than measured here, and the spacing the gate chooses is too
fine.

**(b) At the default floor (about 707 per cubic metre) and the unit size, the four configured
sensors cover 15 to 35% of the spots, and prompt 110's searched layout 8 to 25%, the
configured layout more than the searched.** Mechanism: a release is detected only by a sensor
on its own plume's path, and the plumes are narrow (prompt 110). The configured sensors sit in
four different streams: above the gap left of the litho tool and above the gap right of it,
where the sweeps off two tool tops converge, by the door, and at the hood's entry. The searched
layout spends two sensors on the door's foot, one region, and two on the litho tool's top,
which only releases upstream on that top reach. On the trial they covered 33% and 24% (T0);
the product's narrower plumes lower both. If the searched layout covers as much as the
configured one, a sensor in the gaps catches fewer sweeps than this says; if either covers more
than 35%, the plumes at the floor's level are wider than prompt 110's at the class limit
suggested.

**(c) The longest clean times, and the spots that reach the cap, are the releases that end in
the pocket above the hood bench at the right wall, beside the exhaust, whether released there
or on the supply's right part above the bench, and next the room's upper corners beyond the
supply's span (x below 0.5 m or above 7.5 m, near the ceiling).** Mechanism: the supply blows
down between x 0.5 and 7.5 m and drives the main flow to the returns in the floor; the pocket
between the bench's top, the right wall and the exhaust above it, and the air beyond the
supply's ends at the top of the side walls, are not swept through but turn in slow eddies that
trade with the main flow only by turbulent mixing, so a release that reaches one decays over
many turnovers instead of being carried to a return. On the trial the two capped spots were
over the bench at 7.4 m and under the supply's right part above it (6.4 m, 2.4 m), and the next
longest at the top of the left wall (T0). If the longest clean times lie elsewhere, in the gaps
between the tools at the floor for instance, the slow air is not where this says.

**(d) Between 3 and 15% of the spots reach the 600 s cap.** Mechanism: a spot reaches the cap
only when, released at 10 s, its largest size still leaves an air cell at or above the class
limit 530 s later (600 s less the hold), which takes a release into one of (c)'s eddies; they
are a small share of the room's air. The trial capped 2 of 33 (T0). The product grid diffuses
less, so its eddies trade more slowly with the main flow and could hold a release longer,
which is why the range runs above the trial's share. Above 15% the slow zones are larger on the
fine grid than the coarse one shows, and the cap, Alex's choice, would bind for a part of the
room the clean-time answer then calls longer than the run allows.

## What was built

### The preamble (Alex, 2026-12-11)

- **(a) Views under the limit.** The Pilot's renderer stops after a thousand model elements
  (`MAX_VISITS` in its PlantUML writer) and titles the drawing "EXCEEDS THE LIMIT". A part
  typed by its definition brings every port and every item behind them into the count, so
  even four of the system's parts drawn together passed it. The views,
  `System-model/07_views.sysml`, draw each part by the system's name with only the ports its
  concern uses: the inputs (what the configuration and the mesh feed), the march, the class
  step, what is recorded, and the decision tools. The march and the step are two views where
  the prompt named one concern: drawn as one, they passed the limit. A model rule holds each
  view to the system: every part, port and connection a view draws is the system's own, and
  every connection of the system is drawn by some view. The whole-system diagrams are gone.
- **(b) The banner refused.** `sysml_tool.py viz` and `all` write no diagram when any view
  comes back marked incomplete, naming the view; `views --check` refuses a committed diagram
  that carries the mark, and a diagram no view draws.
- **(c) The kernel guard in the environment.** `scripts/setup_sysml.sh` runs the tool's new
  `pin-address`, which writes the local discard address into the environment's own kernel
  setting and reads it back; the tool refuses to start a kernel while that setting reads
  anything else. Every command that starts a kernel now runs inside a loopback-only network
  namespace (`unshare -r -n`, netwatch's method, no root), and the tool refuses a process or
  a kernel that sees any interface but loopback.
- **(d) The eleven obligations raised** to REQ-T15 to REQ-T24 and REQ-A08, verbatim from the
  approved draft, with the ledger's destinations moved to them.
- **(e) REQ-T02's test.** Its Verified By names the two tests of the pilot report's finding
  3, in SYSTEM.md's row and in the model.

### The decision tools in the model

REQ-D01 to REQ-D07 verbatim, in a section "Decision tools". The batch
(`src/release_batch.py`) and the reference (`src/decision_reference.py`) are parts of the
system; the page is a planned part, a new role of a part named before it is built, with no
module and the prompt that builds it named; REQ-D07's case is pending on prompt 113 and names
no test yet. The release record is the item `CFD_Interfaces::ReleaseRecord`: eighteen
datasets, each with its shape in terms of the record's spots, points and levels, its dtype and
its unit, the file's attributes (the channel, the ladder's span, the release, the defaults the
page needs, the provenance), and seven named rules. The tool writes it as
`System-model/generated/RECORDS.json`, which `views --check` keeps current, and the batch's
file is tested against it.

### The batch (REQ-D01)

`scripts/run_release_batch.py` with `configs/decision/release_batch.yaml`. For each spot,
`scripts/run_scenario.py` runs the equipment dust scenario with its source moved to the spot,
on the flow state of a stored run file, to 120 s; then, while the room's highest reading per
unit release times the largest size has not stayed below the class limit for the hold, it is
continued (`--restart`) 120 s at a time up to the 600 s cap. The record is read from the run's
stored frames: at every candidate point and the four configured sensors, the first time the
0.5 um channel per unit release reaches each of 62 levels; for the room, the last time any air
cell was at or above each; and the peaks that close the top of each interpolation. Each spot's
record is written whole under a temporary name and moved into place; a killed batch resumes
from the records it holds, and a spot it was running starts again from its beginning.

### The reference (REQ-D02 to REQ-D06)

`src/decision_reference.py`, functions of the records and the user's choices only, numpy and
h5py: `detection_times`, `coverage` with `region_weights` and a budget, `greedy`,
`backtrack` and `clean_times`, each with its rule in its docstring, including the
interpolation in the logarithm of the level between ladder levels.

## Decisions made along the way

Each is a detail under the charter's section 5, listed so the level above can see where
judgment was used.

1. **What the record is read from.** The march records every sensor at every step, but the
   candidates number 8,286 on 320x120, and the room's highest reading is no sensor's: both
   are read from the run's stored frames, so every time in the record is resolved to the frame
   spacing (500 steps, about 1.8 s), not to the step. The four configured sensors are read the
   same way, so every point of a layout is timed alike. Nothing under `core/` or in a solver
   changed.
2. **How a run's length follows the room.** The core's hold is a clean-out's alone, so a run is
   continued in segments from its last-step checkpoint, each to a fixed end (120, 240, 360, 480,
   600 s). A spot's runs are then the same whether or not the batch was interrupted, which is
   what lets a killed spot start again and give the unbroken batch's record. A continued run
   divides its remaining interval again from the checkpoint, so its steps after 120 s differ
   from those of one run straight to the same end; the first 120 s are prompt 110's run.
3. **The unit release** is the scenario's own (its emission for its duration), and a record
   is the run's readings divided by the size the run released.
4. **The ladder** runs from the lowest floor over the largest size (0.01 per cubic metre) to
   the class limit over the smallest, eight levels a decade, 62 levels. **The hold** is 60 s,
   one counting window.
5. **The spots** are boxes of the source's size with their lower-left corners on the lattice;
   their exclusion is the candidates' free set (no SOLID cell, nothing within the standoff of
   an inlet or outlet face). **The points** are the candidates of the room's normal operation
   with no release box excluded: a sensor in a release's box reads it, and the release may be
   anywhere.
6. **Never** is +inf for a first time, -inf for the room's last time, and a point whose
   reading stayed at zero has its peak time at +inf. The interpolation's upper end is the
   point's (or the room's) peak where no higher ladder level was reached.
7. **Backtracking's sizes** are the ladder's, floor over level, so a size's detection times
   are the record's own. Of the sizes consistent with a spot, the best fit is the smallest
   spread, the smaller size on a tie; its release time centres the deviations.
8. **The record's times are float32** (their resolution is the frame), gzip-compressed, to
   keep the file a page can load.
9. **CI and the namespace.** GitHub's hosted Ubuntu 24.04 runner restricts unprivileged user
   namespaces through AppArmor (actions/runner-images issue 10443), so the CI job opts out of
   the namespace by name (`CFD_SYSML_NETWORK_NAMESPACE=off`); it still pins the address and
   the tool still refuses a kernel showing another. The runner's refusal was first seen in CI's
   log of the pushed branch; see "Round 3 fixes (prompt 112d)".
10. **Commit order.** The batch and the reference were committed before their parts entered the
    model, each listed as pending meanwhile, so every commit's `views --check` passes. The
    record's contract tests entered with the model they read.

## The gate

Tables T1 to T3 of `docs/reports/probe112/tables112.md`, generated by `tables112.py` from the
records `gate112.py` wrote in `docs/reports/probe112/records/`.

- **T1, the two spots timed.** Alex confirmed the device free (2026-12-11). The releases at 3.8
  and 5.1 m ran as the batch runs them, one after the other, the device held busy a second
  before each. The process T1 lists before the second spot is the gate script itself, which
  holds the device busy in its own process; nothing else was on the device.
- **T2, reproduction.** Over prompt 110's 120 s, each spot's step numbers, times, readings
  and channel readings at the four configured sensors equal prompt 110's run file bit for
  bit, though the batch stores a frame every 500 steps where prompt 110 stored one every 100
  and checkpoints at its last step: what the device computes does not depend on how the march
  is cut into calls.
- **T3, the projection.** The product batch at each spacing, at the two spots' mean and with
  every spot run to the cap, and the record's size on disk. The finest spacing whose
  projection at the mean fits ten hours is chosen; it is the configuration's spacing. The
  projection at the mean is a prediction the overnight batch scores, committed before it
  runs. Its risk is prediction (d): every spot that runs to the cap takes about two and a half
  times a two-run spot, and the column "if every spot ran to the cap" is the bound.

### Prediction (a), scored

**Holds.** Both spots inside 60 to 95 s, each in two runs to 240 s, each run no slower than
prompt 110's run of the same release (T1).

(b) to (d) are scored when the overnight batch lands.

## The definition of done

| Item | Method | Where it is shown |
|---|---|---|
| 1. Preamble a to e, each with its plant failing | test | a: `tests/test_sysml_tool.py::TestViewRules` (five plants) and the three-plants kernel test with the view's copy removed too; b: `TestIncompleteDiagrams` and `TestThroughTheKernel::test_an_oversized_view_is_refused_and_no_diagram_written`; c: `TestKernelGuardInTheEnvironment` and the kernel class's three tests of the setting, the public address restored and the namespace dropped; d: `TestTheCommittedModel::test_the_raised_requirements_retire_their_obligations`; e: `TestTheCommittedModel::test_req_t02_names_its_two_tests` (the old text "Unit test" names none) |
| 2. REQ-D01 to D07, T15 to T24, A08 verbatim; the drafts' hashes; traceability green with D07 pending | test | the drafts' sha256 checked before use, both as the prompt gives them; `System-model/generated/REQUIREMENTS.md` and `RECONCILIATION.md`; `TestPlannedAndPending`; `views --check` |
| 3. The release record an item with its constraints; the batch's output checked against it | test | `CFD_Interfaces::ReleaseRecord`, `System-model/generated/RECORDS.json`; `tests/test_release_batch.py::TestTheRecordContract` (every dataset and attribute, each of the seven rules by code of its own, each failing on its plant) |
| 4. Linearity on 80x30 | test | `TestTheRuns::test_linearity_two_sizes_give_one_record`: the record per unit release of a release twice the size equals the unit's, the sensors' readings in the ratio |
| 5. Reproduction | demonstration, test | T2 (the two timed spots, bit for bit); `TestTheRuns::test_a_spot_equals_a_direct_run_of_the_same_release` (80x30) |
| 6. The reference against brute force, failing on its plants | test | `tests/test_decision_reference.py`, a class per function, each with its plant |
| 7. The resume | test | `TestTheRuns::test_a_batch_killed_between_spots_resumes_to_the_unbroken_records` and `..._during_a_spot_...`, with the comparison's own control |
| 8. The gate's table | demonstration | T1 to T3 |
| 9. Counts, ruff, the system map, the model, CI's workflow test | test | below |
| 10. The batch command | | below |

**Checks.** Table T4: the collected counts on both platforms before and after, the whole
Windows suite and the tool's kernel class; the one kernel test that failed, the facts' list of
parts, was fixed in its own commit and passed with the validation it reads. `ruff format
--check .` and `ruff check .` are clean; `gen_system_map.py --check` reports SYSTEM.md
current; `sysml_tool.py all` and `views --check` pass; `tests/test_ci_workflow.py` passes,
with a test of its own for the step that pins the kernel's address. Nothing under
`core/` changed, and no solver's behaviour.

## For Alex

1. **The prompt's twelve positions are nine.** Prompt 110 ran nine release positions; its
   twelve events were those nine with the door, the breach and the seal, which are not
   releases at a spot. The batch adds the nine.
2. **CI and the network namespace** (decision 9). Decided by Alex, 2026-12-12: the opt-out stays, honoured only on GitHub Actions and announced in the log (prompt 112d).
3. **The march and the step are two views.** Preamble a named four concerns; drawn as one,
   the march and the transport step passed the renderer's limit, so they are two, and the
   model has five views.
4. **The records' time resolution is the frame**, about 1.8 s on 320x120 (decision 1), well
   inside backtracking's 60 s tolerance. A finer one needs the march to record more, a change
   to the core.
5. **The cap binds where prediction (d) says.** A spot that reaches 600 s is reported as longer
   than the run allows; the share the batch flags is the measure of whether the cap, yours,
   is long enough.

## The batch, for Alex to run overnight

Alone on the device, under WSL2, from the repository's folder:

```bash
wsl -d Ubuntu-24.04 -- bash -lc 'cd /mnt/c/Users/tomat/Projects/cfd_clean_room && OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 ~/.venvs/cfd_clean_room/bin/python -u scripts/run_release_batch.py configs/decision/release_batch.yaml --flows-from results/builder108/runs/cuda/dust_320x120.h5 --work ~/scratch112/batch --out results/decision/release_records.h5 2>&1 | tee -a ~/scratch112/batch.log'
```

- **Duration:** T3's row for the chosen spacing: the hours at the mean, and the hours if every
  spot ran to the cap as the bound.
- **Disk:** the batch file is T3's record size, written to `results/decision/`. In the working
  directory each spot's record (about 4 MB, uncompressed) stays until the batch is assembled,
  the run in progress takes up to about 0.6 GB, and the nine kept run files of prompt 110's
  positions about 0.25 to 0.6 GB each.
- **To resume** after any stop, run the same command: the spots with a record are skipped,
  and a spot that was running starts again from its beginning. A device error 719 restarts a
  spot by itself, at most twice; any other failure stops the batch with the spot's name, and
  its log is `~/scratch112/batch/runs/<spot>.log`.
- **Then:** `scripts/run_release_batch.py` copies the assembled file to `--out`; prediction
  (b) to (d) are scored from it and the `spots.jsonl` log in the working directory.

## Round 1 fixes (prompt 112b)

Review 112 B1 and test 112 B1 and B2, each blocking as a load-bearing behaviour left untested.
None was a wrong result: the tester's own scan of the raw run agreed with the code. The round
adds tests and one line of the model; nothing under `src/`, `core/`, `configs/` or
`benchmarks/` changed, and no run used the GPU.

**Commits.** `203e9ba`: the B1 tests, the scan helpers both closures use, VC-D03 and the model's
regenerated views. `f0eae6e`: the B2 tests. The helpers are shared, so they sit in the first
commit and the second holds the B2 class alone. This commit holds this section, the plants
script `docs/reports/probe112/plants112b.py` and its records. The prompt's list of files for the
diff does not name these three; its own last section asks for them.

**What the tests check.** `TestTheReferenceOnTheBatch` in `tests/test_release_batch.py`:

- every field `read_records` returns against the dataset or attribute of the batch file read
  with h5py under its own name (dtype, shape, values, the sizes in file order, the spot names);
- `reach_times` at ladder levels and between two of them, `detection_times` at a floor and size
  on the ladder, and `clean_times` at several levels and holds and above the room's peak, each
  against a scan of the extra spot's kept run file;
- `coverage` over every spot of the batch, for a one-sensor layout and a several-sensor one,
  with weights and with a budget that sits exactly on the earliest detection, against a count
  of its own over `first_reach` read from the file.

`TestTheRecordsTimeOrigin` in the same file: the batch file's first reach, peak time, room last
time and room peak time against the run file's `transport/times` less the release's start, which
the test reads from the scenario file's event; and the first non-zero frame at a point, read
class by class, against the first reach at the lowest ladder level, which does not depend on how
the classes are summed.

VC-D03's text and `tests` now match REQ-D03's "synthetic record and 80x30 batch".

**Plants.** Table T5 of `docs/reports/probe112/tables112.md`, generated by `tables112.py` from
`records/round1_plants.json`, which `plants112b.py` writes. Each plant is applied in its own
`git archive` copy of the head and both test files are run there, so no plant was ever in the
checkout. Counts and runs: table T6.

## Decisions made in round 1

1. **The channel's classes come from the test's own reading of the configuration**: the base
   file's sizes and the batch's channel diameter, largest first, not `done.classes`. The point
   cells are the batch file's own `point_cell` dataset and the air cells are the mesh's; the
   release's start is the scenario event's.
2. **Expected times are rounded to float32 as the file stores them** where the file is the
   thing read (first reach and peak time); room times are float64 in the file and compared
   exactly.
3. **Ladder levels are reached exactly by choosing sizes of 1 and 8**, where a floor over the
   size is the ladder's level to the last bit; the off-ladder levels are checked against
   `np.interp` on the scanned ladder times, as `test_decision_reference.py` does.
4. **The 80x30 batch has two spots** (one lattice spot at the corner and the extra one), so the
   coverage count is coarse. Weights of 1 and 3 and a budget equal to the earliest detection
   time make the count differ between the layouts and with the budget; plant C-iii is the one the
   synthetic tests do not see, because it needs a time on the budget exactly.
5. **A plant is applied to a scratch copy by a script**, not by editing the checkout and
   restoring it.

## Round 2 fixes (prompt 112c)

Test 112b F1 (review 112b S1 is the same gap): the two branches of `clean_times` where the
room's peak and the last time it stood there close the bracket were reached by no test. It was
not a wrong result. Alex kept the round narrow: one test covering both ends of the clean-time
ladder, each case shown failing on a planted defect.

**Step 0, below the lowest rung.** `clean_times` was called on the synthetic records of
`tests/test_decision_reference.py` and on the 80x30 trial batch file of prompt 112, at a level
0.999 times and half the lowest rung. It raised `ValueError` ("below the ladder's lowest ...:
the records do not read it") all four times, from the shared `_bracket`. It does not
extrapolate, so `src/` is unchanged and the test pins the refusal.

**Commits.** `a904723`: the test. This commit holds this section, the plants script
`docs/reports/probe112/plants112c.py`, its records and tables T7 and T8.

**What the test checks.** `TestCleanTime::test_the_two_ends_of_the_ladder`, on three room
series set by hand and read off by `Synthetic._record`'s loops:

- case 1 (line 593): a peak strictly between two rungs, not at the run's last frame, asked
  between the lower rung and the peak;
- case 2 (line 596): a peak above the top rung, asked between the top rung and the peak;
- case 3 (line 600): a level the room never reached, on the ladder and above its top, is clean
  from the release's start, 0.0; with a hold longer than the run the rule as written gives inf;
- case 4 (lines 149 and 587): a release so large that the level falls below the lowest rung is
  refused, just below and far below; on the lowest rung itself it is an answer, the scan.

Each case asserts its branch is taken at the record before it compares, so a change to the
series that moves a case off its branch fails the test. Expected values are scans of the series
written in the test and `np.interp` over the two points the rule names; none uses
`dr.clean_times`, `dr._bracket` or `dr._between`. VC-D06 already names
`tests/test_decision_reference.py::TestCleanTime`, so the model is unchanged.

**Plants.** Table T7 of `docs/reports/probe112/tables112.md`, from `records/round2_plants.json`.
P8 is the builder's own, chosen as one the new test's cases miss: it survives the new test and
the suite's other clean-time tests catch it, so it is kept as surviving and the test was not
extended for it. Step 0 and the counts and runs: table T8.

## Decisions made in round 2

1. **Step 0 read the 80x30 trial batch file** of prompt 112 (`results/builder112/trial80/out/`,
   not committed), the 80x30 batch the prompt names being made only inside the `coarse` fixture.
2. **A level is asked as `limit` with a size of one** wherever the case needs it exact (cases 1
   to 3, and the lowest rung in case 4); the large release below the ladder is asked as a size
   against the record's class limit, as a user would ask it.
3. **The hand-built records come from `Synthetic.__new__` and `Synthetic._record`**, with the
   room series set and the point series left at zero, so the file's own loops read them and no
   helper was added.
4. **The plant runner records the first line of the new test's failure message**, which names
   the case, and the plant table names the new test as a fixed string rather than a field of the
   record, since the record was written before the table was.

## Round 3 fixes (prompt 112d)

CI's test job failed `TestCommandLine::test_a_model_holding_a_url_stops_every_command` on the
pushed head `e7264bc`: `query parts` returned `unshare`'s exit, not the scan's. `main` re-ran
every kernel command inside `unshare -r -n` before it read a model file, and the scan ran only
in the child. The hosted runner refuses the unprivileged user namespace, so the child never
started. The machine of record makes the namespace and Windows never tries it, so neither
could show this. The log is the first observation of the runner's refusal; decision 9 had
rested on the runner-images issue alone. Alex set the round's scope: the two items below.

**Step 0.** Under WSL2 in the project's venv, with an `unshare` first on `PATH` that writes CI's
line and exits 1, the test failed at `e7264bc` as in CI, with the same assertion and the same
two lines of stderr; after the fix it passes. Table T10 holds both.

**Item 1, the scan first** (`612d07f`). `main` lists the model files and runs the local-only scan
inside its `try`, right after the arguments are parsed and before the `pin-address` branch, the
re-run in the namespace, any kernel, the cache and the environment's kernel setting. A URL or a
missing model exits 3 for all eight commands. The scans in `load_ast` and
`run_validate_and_export` stay. `setup_sysml.sh` and the CI job run `pin-address` from the
checkout, which holds the model. `TestCommandLine::test_the_scan_comes_before_the_namespace`
runs each command against a model holding a URL, with an `unshare` that fails as on the runner
and every kernel, cache and setting route replaced by a stand-in that fails if called. Its
control, a model without a URL, goes through `unshare -r -n` and returns its exit.

**Item 2, the opt-out held to CI** (`6910b11`). `namespace_required` honours
`CFD_SYSML_NETWORK_NAMESPACE=off` only when `GITHUB_ACTIONS` reads `true`, and otherwise raises
a `ToolError` naming the variable. `start_kernel` reads it through `require_isolation`, so the
refusal holds on every route to a kernel. `main` rules on it for every command after the scan,
and where it is honoured writes one line to stderr saying the kernel runs without the
namespace. `test_the_explicit_opt_out_runs_without_the_namespace` now sets `GITHUB_ACTIONS=true`
beside the opt-out, which it needs since this item. The comment above the `sysml` job's `env`
says the opt-out is honoured on GitHub Actions alone, is announced, and cites this log; no step,
value or job changed.

**Plants.** Table T9, from `records/round3_plants.json`, which `plants112d.py` writes. Each
plant changes `scripts/sysml_tool.py` in its own `git archive` copy of the head, and the tool's
test file runs there under WSL2 as CI's test job runs it. P1, the re-run moved before the scan,
also fails the item-1 test's `pin-address` case: moved there, the re-run comes before the
`pin-address` branch as well, and `starts_kernel` is true for that command. P1's tree, run with
the failing `unshare`, gives CI's failure again. P8 is the builder's own and survives: no test
asks for the announcement on `views --check`, which starts no kernel. Counts and runs: table
T10.

## Decisions made in round 3

1. **The announcement is made for every command** where the opt-out is honoured, `views --check`
   and `pin-address` included, since the rule is applied to every command; it says the kernel
   would run without the namespace. P8 shows no test pins it for a command that starts no
   kernel.
2. **The refusal's message tells the reader to unset the variable**, and `require_isolation`'s
   own refusal no longer suggests the opt-out, which is now refused there.
3. **P1 moves the re-run block before the scan and leaves the `pin-address` branch after it.**
   The other reading, the scan moved to the end, puts `pin-address` before the scan too and
   fails the same case for another reason.
4. **The plants and the three-way runs point `CFD_SYSML_ROOT` at nothing** for the test job's
   view, so the launcher finds no environment and the kernel class skips there as on CI.

## For the next level

- Both 80x30 spots run to the cap, so the room is not clean at the class limit within the run.
  The finite clean times the tests compare come from levels near the room's peak and from holds
  shorter than the run's remainder. Prompt 113's parity check on the product records will meet
  real clean times; this fixture has few by construction.
- Plants C-i and C-ii also fail the synthetic `TestCoverage`. Plant C-iii is the tester's R10
  (the budget strict), which the synthetic tests miss; the batch-file test closes it by putting
  the budget on an exact detection time. R6, R7 and R9 stay open as the suggestions they are.
- The time-origin plant that is not zero (B2-ii) passes every existing test and fails the new
  ones, as the zero one does.
