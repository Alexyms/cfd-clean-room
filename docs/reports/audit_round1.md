# Audit round 1: correctness without changing a flow

**Date:** 2026-12-18
**Prompt:** `docs/prompts/cc-prompt-120-audit-correctness.md`, branch `fix/audit-correctness` off
`f2849fb`
**Status:** built. Nothing under `core/`, no flow solve, stopping rule, transport step or value
they read changed. No release batch was run, and the page's data is not regenerated (see
AUD-14).

The audit (`docs/reports/audit_2026-12.md`) named findings in the decision tools, the refusal
path, the budget's reporting, the verification and the traceability. Each was first shown on
main's code by a test or a check; then fixed; then each new test was shown failing on a planted
defect. The numbers are in `docs/reports/probe120/tables120.md`, generated from the records by
`docs/reports/probe120/tables120.py`; this report points at its tables.

## What changed, in plain words

- **Tracing a release** no longer accepts a release time after the first alarm, judges the
  quiet sensors over how long they were watched (a new input on the page, 120 s by default), and
  reports the best release time inside the interval that fits, with the interval.
- **Clean time** means the same thing in the batch, the reference and the page: clean from the
  first stored frame after the last one at which any air cell was at or above the limit. The
  page's "half of all spots" is now a true median.
- **Sensor candidates** follow four stated rules in `configs/decision/page.yaml`: nothing below
  0.5 m on any surface, no stand over a floor return, nothing on the door's leaf, nothing in a
  gap narrower than 0.5 m (or standing in one). The usable candidates fall from 5,982 to 2,572
  (T4). On the existing records, interim, the best four detect 46.9% against the configured
  four's 20.4% (T5; was 50.2%).
- **A flow state its rule did not stop is refused** wherever a march reads one (a kept file or a
  restart), unless `--accept-unconverged-flow` is given, which says so and records it in the run
  file. The release batch now records which flow it ran on, and the page's converter refuses
  records that do not; the product's records predate this, so the page is not regenerated.
- **The budget's leftover** is reported apart from the booking's closure, signed and as a
  running sum of its absolute value. On the runs of record the largest running sum is 0.015 of
  the breach limit (T8): no stop.
- **The model's reconciliation** reads CI's core job's results beside the test job's, fails a CI
  case none of whose tests ran, shows a case pending on later work and the requirement it leaves
  unverified (REQ-D08), and checks the archived register's module-requirement links.

## The findings

Commits are on `fix/audit-correctness`; "repro" is the commit that shows the finding before its
fix.

### AUD-01: backtracking

- **Reproduction.** `tests/test_decision_reference.py::TestCausality` (repro `aedd2f7`) fails on
  main's code: two sensors fired at 100 s and 115 s, at the release instant, fit a release at
  105 to 110 s, after the first alarm. On the product's records main's silent sensors rule out
  no spot for any single-sensor detection: 0 of 85 (configured four) and 0 of 208 (main's best
  four), as the audit states (T1). Main has no observation window (inspection: `backtrack` took
  none).
- **Fix** (`bbc3975`). `src/decision_reference.py::backtrack` and `decision.js::backtrack`: a
  release time no later than the first detection; a spot excluded when a silent sensor's delay
  less the first sensor's delay is shorter than the window less the tolerance; the best time the
  centre clamped into the feasible interval, which is returned (`earliest`, `latest`). The
  window is an input of the page with its default in `configs/decision/page.yaml` (`window`);
  the demonstration watches its release to the run's end.
- **Tests.** `TestCausality`, `TestTheWindow` (reference), `TestTheWindow` (page), the brute-force
  search updated to the definition, windows in the parity cases, the interval's ends compared
  in Node.
- **Plants.** Causality dropped, the window ignored, the time not clamped: each in the reference
  and in `decision.js`; each fails its test.

### AUD-02: the clean time

- **Reproduction.** `tests/test_release_batch.py::TestTheReferenceOnTheBatch::
  test_the_batch_and_the_reference_hold_one_clean_boundary` (repro `e767522`) fails on main: the
  batch held the room clean from the frame after the last dirty one, the reference from the last
  dirty frame, so with a hold between the two the batch and the reference disagree. Main's page
  median is the lower middle value: 33.48 s against 34.28 s at 0.1 units, 70.85 s against
  71.42 s at 100 units (T3), as the audit states.
- **Fix** (`36992d9`). `release_batch.clean_since` holds the definition and `held_clean` reads
  it; the reference adds the run's frame spacing (`spot_frame_interval`, now read) to the last
  dirty frame, the page the same; `decision_reference.median` and `decision.js::median` mean the
  two middle values on an even count, inf when either is.
- **Tests.** The boundary test above; the reference's scans moved to the definition;
  `TestTheMedian`; a median case in the Node parity; the page test that asserted the old median
  now uses NumPy's.
- **Plants.** The last dirty frame restored (reference and page), the lower middle value
  (reference and page): each fails.
- **Limit found.** The records hold each run's median frame spacing, not each frame. Within an
  interval the frames are evenly spaced, so at a ladder level the reference's clean time is the
  batch's frame; across two intervals the spacings differ by a part in a few hundred, and a
  run's last frame is its last step's, sooner. Between two ladder levels the time is
  interpolated, as all the decision tools' times are, and can land up to a frame from the frame
  the batch read: on the product's records, at 100 units, two spots that the batch saw clean
  (the largest size is its stop level) are said not shown clean, their clean time within a
  frame of what their runs confirm. The page test that asserted no such spot now allows a frame
  at that edge. Model feedback 4 proposes the record that removes it.

### AUD-06: the budget's leftover

- **Reproduction** (check). Main reports one signed leftover and the closure with it subtracted;
  a gain in one step cancels a loss in another. On prompt 108's runs of record the running
  absolute sum exceeds the signed leftover's magnitude in most classes, by up to a few times
  (T8's last line).
- **Fix** (`a5758e9`). `solver_transport.leftover_account`: per class, the booking's closure,
  the leftover signed, and the running sum of its absolute change over the stored frames, each
  over the particles supplied; `RunFile.read_frame_budgets`; the runner prints both. The core
  keeps the leftover per run, not per step, and the core is not changed, so the running sum is
  read from the frames: a lower bound on the steps' own, equal where the sign holds within each
  frame interval. The breach check is unchanged.
- **Stop check.** The largest running absolute sum on prompt 108's runs of record is 0.015 of the
  breach limit (T8): below it, no stop.
- **Tests.** `tests/test_conservation_budget.py::TestTheLeftoverAccount` (a hand series 0, +3,
  -1, +2: signed 2, absolute 10); the runner's summary lines. **Plant**: the signed sum used as
  the absolute: fails.

### AUD-09: the candidates

- **Reproduction** (check, T4b). On main's rule the usable candidates hold 400 points below
  0.5 m on a wall, the ceiling or furniture (the lowest at 0.0125 m), 168 within the standoff of
  the door's leaf and 333 in the slot behind the hood; main's best four are stands at 0.5125 m,
  over floor returns 1, 2, 4 and 4.
- **Fix** (`c467fd2`). Four rules in `configs/decision/page.yaml` (`page.candidates`), each
  with its reason:
  `below_height` (0.5 m, every surface), `on_floor_returns` (a stand over a floor opening's
  span), `on_door_leaves` (the segments named, the door), `in_narrow_gaps` (0.5 m, along a row or
  a column, and a stand whose column below it crosses such a gap). The height rule is the
  reference's (`decision_reference.left_out`); the geometric rules read the room
  (`release_batch.candidate_exclusions`) and are handed to the reference and the converter
  alike. The page's assumption row names each rule with its count.
- **Stop check.** Every 2 m by 1.5 m tile of the room keeps at least 126 usable candidates and
  each obstacle-top region at least 48 (T7). The page's "floor-level air" region, 0 to 0.3 m,
  keeps none: it lies wholly below the height the prompt's own rule sets, so no rule that meets
  item 1c can leave a candidate in it. Read as a region of the room, the stop is not met; this
  reading is a decision made here and is listed below.
- **Tests.** `tests/test_decision_reference.py::TestTheCandidateRule`,
  `TestTheRulesConfiguration`; `tests/test_release_batch.py::TestTheCandidateRules` (each rule
  against a loop of its own on the product room) and `TestTheCandidateRulesPlants`;
  `tests/test_decision_page.py::TestTheCandidateRules` (the page, the reference and an
  independent computation of every rule agree).
- **Plants.** The masks ignored, the old default restored, a stand rule applied to every point,
  the door rule without its span, the gap's bound inclusive, the stand's foot ignored: each fails.

### AUD-14: the refusal path

- **Reproduction.** `tests/test_time_integration.py::TestAStateTheRuleDidNotStopIsRefused` (repro
  `48502af`): a kept state marked capped, or marked as stopped under rule version 4, and the run
  file a restart continues marked the same, all march on main (four failures, log
  `results/builder120/repro_main.log`). The batch file names no flow state's stop, and the
  converter checks none (inspection; `TestTheFlowOnRecord` fails on main's batch file).
- **Fix (a)** (`ca24e46`). `RunFile.read_flow_state(fingerprint, required)` refuses with
  `FlowStateRefusedError`, naming the stop and version found and required; every read of a
  march requires them (`io_manager.required_stop`); `--accept-unconverged-flow` is the one way
  past, said on the error stream at the start and the end and recorded in `/config`
  (`accepted_unconverged_flows`).
- **Fix (b, c)** (repro `7e49d0f`, eight failures on main's code,
  `results/builder120/repro_main_14bc.log`; fix `1c5b733`). The batch file records the flow's stop reason, outer count, rule version and
  SHA-256 (`flow_*`); `page_data.py` refuses records without them or with another stop. The
  product's records hold none, so the page's data is not regenerated in this round, and the
  page tests convert the product's records with the check off (`require_flow=False`), said in
  the test file. `view_field.py` and `self_convergence.py` keep drawing unconverged fields and
  write "NOT CONVERGED" and the stop under the title.
- **Plants** (`plants.py`). The reader's refusal removed, the march's reads unchecked, the
  flag's record dropped, the converter's check removed, the batch's hash dropped, each plot's
  label dropped: each fails.

### AUD-22: verification and CI

- **Reproduction** (repro `2c8dbfb`; four tests fail on main's tool and workflow): a CI case
  whose every test was
  skipped for its platform passed; `pendingOn` appears in neither view; the core job writes no
  JUnit and the model's job reads none of it.
- **Fix** (`e43c095`). The core job writes `reports/core-results.xml` and uploads it; the model's job waits
  for both jobs and reads both files (`--junit` given twice), merged so a test skipped in one and
  passed in the other ran; a CI case none of whose tests ran fails; `RTM.md` has a "Pending on"
  column and a section of accepted requirements left unverified, and `RECONCILIATION.md` shows
  REQ-D08 as UNVERIFIED. VC-U03 is split: VC-U03-T (CI, the `[trial]` runs) and VC-U03-P (machine
  of record, the `[product]` runs); a test named with a parameter's id covers that id alone.
- **Tests.** `TestNoneRan`, `TestRunsReadTogether`, `TestAParameterNamed`, `TestPendingShown`
  (`tests/test_sysml_tool.py`); `test_the_reconciliation_reads_the_core_jobs_results`
  (`tests/test_ci_workflow.py`). **Plants**: the last run's outcome kept in the merge (in the
  suite); the none-ran rule removed, the pending column emptied and the parameter's filter
  ignored (`plants.py`): each fails.

### AUD-23: the decision tests

Reproduced by inspection: `TestBacktracking`'s search encoded main's acausal rule, no test used a
size off the ladder, `tests/test_decision_page.py` asserted the lower middle value, and no test
guarded a door's or a low surface's candidacy. Each is covered above (AUD-01, 02, 09). Off the
ladder, the branch's backtracking keeps the true spot in every release traced on the product's
records, both layouts, tolerances 5, 10 and 60 s (T2); the audit measured main's rule.

### AUD-24: traceability and hard-coded values

- **Reproduction** (check). The archived register's links reached by neither route: exactly the
  audit's eight (config to REQ-S10, A02, A03; march_records to REQ-S06, N03; placement to
  REQ-A04; momentum to REQ-S07; solver_staggered to REQ-S15).
- **Fix** (`be411a0`). The five design constraints are satisfied by the part (`05_requirements.sysml`:
  `s10_by_config`, `s06_by_march_records`, `n03_by_march_records`, `s07_by_momentum`,
  `s15_by_solver_staggered`). The three capabilities are satisfied by `watchTheSensors`, and
  neither config nor placement is allocated to it: model feedback 1. The reconciliation now
  checks every archived link (`check_archived_links`), the three named as awaiting that
  decision, and fails on any other, or on a named one that becomes reachable.
- **Hard-coded values** (`8d2d81d`). `COARSEST_CELLS` and `SMOOTHER_FACTOR` (multigrid), `RESIDUAL_FLOOR`
  (pressure), `RATE_WINDOW` (stopping) and `MAX_SET_COVER_UNITS` (placement) are part of their
  method's definition and stay, each now saying so beside its reason. ISO's count of 20 is a
  standard's value: it was already `batch.counter.count` in `configs/decision/release_batch.yaml`,
  and the default the code also held is removed from `default_floor` and `defaultFloor`. The
  line for REQ-C01 is model feedback 2. CUDA's compute-capability check is left to Phase 8.
- **Tests.** `TestArchivedLinks` with its plant; the floor's count read from the configuration.

### AUD-30: documents

`CLAUDE.md`'s overview now names (`f2192f2`) the RANS k-epsilon model with scalable wall functions.
`docs/reports/phase7_decision_page.md` carries an erratum line for the 59.2% and "longer than 10
minutes". The stale REQ-D06 and REQ-U03 text is model feedback 3.

## Audit disputes

1. **AUD-30's line 123.** The audit places a stale 59.2% at `phase7_decision_page.md:123`; the
   report does not contain it. It is in the browser records the report quotes
   (`docs/reports/probe113/records/browser_*.json`). The erratum covers both.
2. **AUD-23's off-ladder losses.** Measured on the branch's rule, no true spot is lost (T2). The
   audit's 0.5 to 1.1% is not reproduced on the branch; it was not measured on main here.

## The interim numbers (item 1e)

Not published: prompt 122 restates them on prompt 121's records. Best four against configured
four: T5. The clean time at one unit, median and tail: T6. The median of T3 is the page's
median at three sizes.

## Decisions made here

1. The window defaults to 120 s, two counting windows; the demonstration watches its release to
   the run's end. With no window given the reference reads the detections' span.
2. The sensor that fired first, on a tie, is the lowest point index among those at the first
   time.
3. A floor return's rule applies to stands only; a ceiling point over a return is kept.
4. A door's leaf is every point within the placement's standoff of the segment, any surface.
5. A narrow gap is read along rows and columns, bounded by a SOLID cell or the domain's edge, a
   gap exactly at the bound kept; a stand standing in a gap is in it.
6. The page's "floor-level air" region holding no candidate is not read as the stop (above).
7. The clean time between ladder levels is the interpolated last dirty frame plus the median
   spacing (AUD-02's limit).
8. The leftover's running sum is read from the frames, the core unchanged (AUD-06).
9. The flow's provenance is four attributes of the batch file, added to the model's
   `ReleaseRecord` under item 2b; a rule without versions is version 0.
10. The page tests convert the product's records with the provenance check off, the command
    never.
11. REQ-C01's notes are not edited: the lines are model feedback 2.
12. CI's two runs are merged by test: failed anywhere is failed, passed anywhere is passed.
13. Model cases were pointed at the new tests (VC-D04, D05, D06, D07, V04, T05) and VC-U03 split.
14. The tests that compare the model with the designs' tables (`tests/test_sysml_tool.py`) join
    the five satisfy links as a stated delta, `AUDIT_SATISFY` (`801f5e4`); the designs' tables
    are the strategy chat's and are not edited.

## Model feedback

1. **Three capability links** of the archived register reach no function their part is
   allocated to: config to REQ-A02 and REQ-A03, placement to REQ-A04, each satisfied by
   `watchTheSensors`. Either allocate config and placement to `watchTheSensors` too, or retire
   the links; the tool names them in `AWAITING_MODEL_FEEDBACK` until then.
2. **REQ-C01's notes.** Proposed lines: "Constants that define a method stay in code with their
   reason: the multigrid's coarsest level (COARSEST_CELLS) and smoother weight
   (SMOOTHER_FACTOR), the pressure correction's rounding floor (RESIDUAL_FLOOR), the
   error-estimate rule's window (RATE_WINDOW, a change of which is a new rule version) and the
   exact set cover's size (MAX_SET_COVER_UNITS). A standard's value (ISO 14644-1's count of 20)
   is configuration."
3. **REQ-D06 and REQ-U03** (`05_requirements.sysml`): REQ-D06 states clean as after the last time
   any cell was at or above the limit; the definition is now the first frame after it. REQ-U03's
   text names "longer than" a time; the page has said "not shown clean within the run, at least"
   a bound since prompt 114.
4. **The release record** could hold, per level, the first frame after the last one dirty, and
   the batch's stop level could be put on the ladder: prompt 121's batch would then make the
   clean time exact at every ladder level and the batch's verdict exact at its own level.
5. **`ReleaseRecord`** gained `flow_stop_reason`, `flow_outer`, `flow_rule_version` and
   `flow_sha256` here, under item 2b: confirm them.
6. **The designs' tables** (`docs/model_migration/logical_layer.md` and the slices' designs) do
   not list the five satisfy links added here; the tests state them as a delta until the tables
   do.

## For the strategy chat

- **A stand in front of the door.** Under the four rules the best four's fourth point is a stand
  0.24 m in front of the door's leaf, at 0.51 m (T5). The prompt's rule leaves out the leaf
  itself; whether the door's swing, or a passage in front of it, should be kept clear too is a
  rule this round did not have.
- **The commits.** Each finding's reproduction precedes its fix, except where one test file
  carried two findings: the parity case that makes causality bite (AUD-01) and the clean-time
  test's frame allowance (AUD-02) landed with the candidate rules in `c467fd2`, the last commit
  to touch `tests/test_decision_page.py`. The model's cases and the regenerated views are one
  commit, `894a094`, after the code.

## Not done in this round

- The page's data is not regenerated: the product's records hold no flow provenance.
- CUDA's compute-capability check: Phase 8.
- `docs/reports/probe114/` and `probe115/` call the old candidate rule; they are the records of
  their prompts and are not run again.

## Checks

Each check's log is under `results/builder120/` (local).

| Definition of done | Method | Result |
|---|---|---|
| 1. Every named finding reproduced or disputed | test; inspection | AUD-01, 02, 14, 22 by tests that fail on main's code (`repro_main.log`, `repro_main_14bc.log`); AUD-06, 09, 24 by checks on main's code and records (T1, T3, T4b, T8; the archived-links check's eight); AUD-23, 30 by inspection; two disputes above |
| 2. Each item with its test, the new tests failing on plants | test | every new test has a plant: in the suite (planted copies of the reference, `decision.js`, the batch module, the tool), on main's code (the reproductions), or one of twelve run on a scratch copy of HEAD (`plants.py`, `plants.log`): 12 of 12 fail planted and pass unplanted, one after its test was made to read the matrix's row (`04fd316`) |
| 3. Reference and page agree; Node parity green | test | `TestParity` and every page test green on the trial and on the product's records (Windows, 241 decision tests); the window, the interval's ends and the median compared in Node |
| 4. No change to a flow, the core or a step | test | the dust release (to 42 s) and the clean-out (to 6 s) on 80x30, reference backend, run on main's code (`git archive f2849fb`) and the branch's: every dataset of the two run files equal bit for bit, the attributes equal but the solve's wall and stage timings; `compare_runs` exit 0 on both (`equality.py`, `equality/equality.json`). No file under `core/` changed |
| 5. Model validates; views current; reconciliation green on a CI-like pair | test | the Pilot kernel: 9 files, 0 errors, 0 warnings (`sysml_all.log`); `views --check` clean at HEAD; `reconcile` on WSL2 against a test-job JUnit (no compiled core, no product records, no SysML environment, Node through the shim) and a core-job JUnit (the parity modules, NumPy's AVX-512 off, the device hidden): every check PASS, no test not run here, REQ-D08 UNVERIFIED (`wsl/reconcile.log`) |
| 6. The interim table | analysis | T5 and T6 |
| 7. Counts, ruff, the CI workflow test | test | collected: Windows 4,074 to 4,170, Linux (device hidden) 10,171 to 10,267, +96 on each; `ruff format --check` and `ruff check` clean; `tests/test_ci_workflow.py` 7 passed |

The suites. Windows, whole: 4,084 passed, 89 skipped, 10 failed, the ten model-table tests that
compare the model with the designs' tables; they failed on the five satisfy links added here and
pass since `801f5e4`, which joins the links to the tables as a stated delta. The CI-like test job
on Linux: 4,086 passed, 87 skipped, the same 10 failed before that commit. The core job: 6,077
passed, 28 skipped (the device hidden). The model tool's tests through the kernel, as CI's model
job runs them (`CFD_REQUIRE_SYSML=1`, WSL2), at `801f5e4`: 285 passed (`wsl/sysml_tests.log`).

Nothing ran on the GPU: every Linux run had `CUDA_VISIBLE_DEVICES` empty.

## Commands

Push and open the pull request (Alex):

```powershell
git push -u origin fix/audit-correctness
```

```powershell
gh pr create --base main --head fix/audit-correctness --title "fix: audit round 1, correctness without changing a flow" --body-file docs/prompts/pr-body-120.md
```

## Round 1 fix (prompt 120b)

**The finding** (review 120 B1, test 120 check 6 and plant T4). The reconciliation kept a result
for a name such as `TestNoAnswerFromAnInputItCannotUse[trial]` only when the result's id ended in
`[trial]`, so the four page tests that take the `shown` fixture and are parametrised again, which
run under joined ids such as `[trial-budget]`, were read by neither VC-U03-T nor VC-U03-P, and a
failure in any of them left both cases green.

**Step 0, on `3b2425f`** (`probe120/step0_120b.py`). With
`test_each_bad_value_shows_no_answer_until_corrected[trial-budget]` set to failed in memory, in
the builder's pair and in the tester's files of prompt 120, VC-U03-T's named tests read no failed
result and check 3 reported nothing. Given the fixed tool, the same script reports the failure.

**The fix** (`9cb1b43`, `results_for` only). A name with a label `[L]` covers a result that
belongs to the named test or lies under it, and whose id holds `L` as whole parts, the parts
joined by `-`, in any place; a label holding a `-` is a run of whole parts in its own order. The
test (`6e27855`, `TestAParameterNamed::test_an_id_is_a_whole_part_of_a_joined_id`) gives its
results by hand: the joined ids with the label first and second are covered with their outcomes,
look-alike ids (`[trials]`, `[pretrial-budget]`, `[product-trial_budget]`) are not, `[product]`
does not cover `[trial-budget]`, and a named test covers its own joined ids. It fails at
`3b2425f`.

**Plants and counts.** Tables P (the plants), C (each case's results by outcome, before and
after), A (what the fix adds and drops) and O (every named test of every case, before and after)
in `docs/reports/probe120/tables120b.md`, generated by `tables120b.py` from
`records/plants120b.json` (`plants120b.py`) and `records/counts120b.json` (`counts120b.py`). The
counts read the same JUnit files with `3b2425f`'s `results_for` and the head's: prompt 120's two
CI-like sets, this round's CI-like pair and the machine-of-record run of
`tests/test_decision_page.py` with the product's records. Each run's log is under
`results/builder120b/` (local).

**Decisions made here.**

1. A named test covers its own joined ids (the prompt's item 5) by the same rule; no case names
   one today.
2. The plants of my own: P3, only the id's first part read; P4, a named test's own joined ids
   dropped; P5, a label holding a `-` read as one part.
3. The test before the fix is run as `3b2425f`'s tree with the head's test file, in the plants
   script beside the plants, so its failure is read from a JUnit file like theirs.
4. Step 0 and the counts are scripts under `probe120/`, so the reading can be run again.

**Checks.**

| Definition of done | Method | Result |
|---|---|---|
| 1. Step 0 | test | above |
| 2. The new test fails before the fix and on each plant, passes on the head | test | table P |
| 3. Both cases' counts before and after, from the same files | test | tables C, A and O |
| 4. VC-U03-P on the machine of record | demonstration | tables C and A, the machine-of-record rows |
| 5. Reconciliation of the CI-like pair; views; system map | test | the Pilot kernel: 9 files, 0 errors, 0 warnings; `views --check` clean, no view regenerated; `reconcile` on WSL2 against this round's test-job and core-job JUnit files: every check PASS, REQ-D08 UNVERIFIED as before; `scripts/gen_system_map.py --check` clean (`wsl/validate.log`, `views.log`, `reconcile.log`, `system_map.log`) |
| 6. The pair; the model tool's tests under WSL2; CI workflow test; ruff | test | the test job (no compiled core, no product records, no SysML environment, Node through the shim, `CFD_REQUIRE_NODE=1`): 4,097 passed, 87 skipped; the core job (the parity modules, NumPy's AVX-512 off, the device hidden): 6,077 passed, 28 skipped; `tests/test_sysml_tool.py` through the kernel (`CFD_REQUIRE_SYSML=1`, WSL2): 286 passed; `tests/test_ci_workflow.py` 7 passed; `ruff format --check` and `ruff check` clean |
| 7. Collected counts | test | Windows 4,170 to 4,171, WSL2 (device hidden) 10,267 to 10,268; the one test added on each, none removed (`ids_*.txt`) |
| 8. Files changed since `3b2425f` | inspection | `scripts/sysml_tool.py`, `tests/test_sysml_tool.py`, this report and `docs/reports/probe120/` |

Nothing ran on the GPU: every Linux run had `CUDA_VISIBLE_DEVICES` empty.
