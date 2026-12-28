# Audit round 3: the decision tools on the new code

**Date:** 2026-12-20 to 2026-12-28
**Prompt:** `docs/prompts/cc-prompt-122-audit-decisions.md`
**Branch:** `fix/audit-decisions` off `4fd2c64`, unpushed
**Predictions:** `docs/reports/audit_round3_predictions.md`, committed alone at `bc9ada7` before the
trial and every run of record
**Tables:** `docs/reports/probe122/tables122.md`, generated from the records in
`docs/reports/probe122/records/` by `docs/reports/probe122/tables122.py`; each record by its own
script (`batch122.py`, `headline122.py`, `cfl122.py`, `parity_bound.py`), each with `--check`, and
`tests/test_audit_records.py` runs the checks. The numbers are the tables'; a sentence that needs
one points to its table.

The last of the three rounds acting on the independent audit (`docs/reports/audit_2026-12.md`): the
release batch rerun on a flow stopped by rule v6, with a frame every 100 steps; the decision tools'
answers restated from it out of sample as well as in sample; a time-step study; and the page's
scope, limits and tails. No change under `core/`, to a flow solve, the stopping rule or a transport
step.

## What was built

| Commit | What |
|---|---|
| `6e50710` | 0a: VAL-025's closed forms checked to the product's largest friction velocity, 0.28 m/s; its text says what was checked where |
| `0b9b71c` | 0b: OBL-T03-2 as built: settling through the domain's openings, not through vents, a known limit (AUD-30) |
| `0d606e9` | 0c: the chained parity test's measured margin, in its docstring |
| `0f58689` | 0d: `cfl.json`'s room block written by `cfl121.py`, with `--check` and its test |
| `faa2e7d` | The headline's script; `percentile`, `region_spread` and `release_interval` in the reference, with tests and plants |
| `bc9ada7` | The predictions, alone |
| `56a694c` | 2a: the batch's frames every 100 steps, not 500 (AUD-21), with the reason in the file |
| `5e1e89c` | 5: the page's scope and limits, the clean time's tail, the tracings' spread and interval, the one-sensor warning; Node parity and page tests |
| `72d0dc2` | The model's generated views for VAL-025 and OBL-T03-2 |
| `85b9024` | The batch, time-step and tables scripts |
| `1033f15` | The records of the batch, the headline tables and the time-step study; labelled `docs`, it also narrowed P8's scoring rule in `tables122.py` (see The predictions, scored) |
| `267e13b` | The product page tests read records that carry their flow |
| `0882e8d` | The tables and their record tests |
| `1cdb99b` | The page's scope line on in-sample coverage, with its test |
| `ace97c6` | The reports: this one, the errata, `docs/STATUS.md` |
| `6ee4c0c` | Closing fixes (Alex, 2026-12-28, on the review and test): P8 scored a miss by the rule committed before the runs; T2's spot times explained from the records |
| `2c8e4b4` | Closing fixes: the page's VAL-021 status and coverage figures; tests of `air_changes` and of each scope item's words; the page's 472.5 shown as 473 |
| `65ce42f` | Closing fixes: the parity test's docstring keeps to what was measured |
| `7c2fd3f` | Closing fixes: this report, `docs/STATUS.md`, T6's checks |
| this commit | The audit and the adapted-room report restored to their own figures (Alex, 2026-12-28) |

The runs of record are from `85b9024`, its tracked tree clean but for `tests/test_audit_records.py`
(T2's provenance; `runs.log` lists the file at the batch's start), which no run reads.

## Preamble

- **a. VAL-025.** The test now runs the closed forms at 0.003, 0.01, 0.03, 0.1, 0.2 and 0.28 m/s.
  Its text in `06_verification.sysml`: inside 0.3 to 3 cm/s at 1.0 g/cm^3, within 10% of figure 4;
  above, to 0.28 m/s, the closed forms within 10% of equation 11 only.
- **b. OBL-T03-2.** Its text in `05_requirements.sysml` now names the faces the mask marks as built
  and states the known limit (no settling flux through a vent; the audit's 0.06 to 0.17%).
- **c. The parity bound.** T5. The doubled bound for k, eps and nu_t is not approached under any
  arithmetic tried, and the margin is the same, to the digits recorded, on `3c039f6`, the tree
  before the linearised sink (`099f393`). So the reason the prompt gives for the doubling ("the
  linearised sink's order of arithmetic") is not what the measurement shows, and the 1.45 of level
  one the docstring quoted is not reproduced; the doubled bound itself came in with `3bff074`,
  before the sink. The bound is unchanged (a threshold is Alex's); see Model feedback 1.
- **d. `cfl.json`.** Its room block is `cfl121.py`'s output; `TestTheCflRecord` checks it and
  catches a hand edit.

## The predictions, scored

T1. Eight hold and P8 misses. P8 is scored by the rule committed with the scoring script at
`85b9024`, before the runs: the peak time of every point with a positive peak. On that rule the
peak time spreads by 0.457 s against a frame of 0.362 s at CFL 0.4; the spread comes from the
points the release never brings to the floor (peaks of 5.2e-63 per m3 or less), and at the
detecting sensors it is 0.183 s. T1's row states both. No first reach or clean time moves by a
frame, so the prompt's stop (a detection or clean time moved by more than a frame) is not reached.

When P8 first scored a miss I narrowed its rule to the detecting sensors and scored it "holds".
That change went in with `1033f15`, a commit labelled `docs` that also changed the scoring script,
after the result. Alex ruled on 2026-12-28 that P8 is scored as first scored, a miss, and the
rule committed before the runs is back in `tables122.py`.

## The batch

T2. 422 spots of 422, no restart after an error 719, the flow stopped by rule v6 (the
`flow_stop_reason`, `flow_rule_version` and `flow_sha256` attributes the page converter reads).
The trial ran first, from the same commit. Wall times carry their clock: the batch's on Windows'
and WSL2's, with the rate WSL2's ran at over the same stretch; the spot runs' on WSL2's
`perf_counter` alone. Those walls sum past the whole batch, and T2's note says why from the
records: the sum holds the trial's two spots, and for the batch's first five hours `perf_counter`
ran fast against WSL2's date clock, which kept with Windows'. The spots ran one at a time, so they
did not overlap; why `perf_counter` ran fast is not in the records, and no prediction or decision
reads the spot walls. The records are
`results/decision/release_records_122.h5` (local); prompt 113's file is kept beside it as the
baseline of `headline_base.json`.

## The time-step study

T3. The release at (1.2, 0.8) m, which the best four's first sensor and the configured `near_door`
detect, run on the batch's flow at CFL 0.4, 0.2 and 0.1 with a frame every 100 steps. No first
reach, detecting peak time or room clean time moves by a frame at CFL 0.4 against 0.1, so the
batch's frame, not its step, sets the resolution of its times.

## The headline tables

T4a to T4e, at the default floor and the 0.5 um channel, on prompt 113's records (the baseline,
under this round's rules) and this round's.

- **In sample and out of sample (T4a, T4b).** The best four are the same four stands at 0.51 m on
  both sets of records but one, which moved 0.025 m along its stand. Random
  5-fold cross-validation puts them a little over a point below their in-sample share and above
  the configured four in every fold. The bootstrap chooses each again within 0.25 m in most
  resamples.
- **Spatial blocks (T4b), a stress test.** A layout chosen on the releases outside one half or one
  strip of the room detects almost none of the releases inside it; on tiles it is near the
  configured four. The best four's share is a property of positions chosen for this room's whole
  release field, not of positions that carry to a region the choice did not see.
- **Noise floors (T4c).** The default floor's four score as well as the four re-chosen at each
  floor, though the re-chosen points differ: neighbouring points along one stream line are
  equivalent.
- **Clean time (T4d).** The tail is long: the 90th percentile is several times the median, and the
  spots never shown clean within the run's cap all sit at the room's right end, at x above 6.4 m.
- **Backtracking (T4e).** Every release the best four detect is detected by one sensor alone, so
  each tracing is a region several metres wide, not a located source; the true spot is in the
  region every time.

### The headline sentence

As generated in `tables122.md`:

> On this room's simulated releases, at the default noise floor and a release of one unit read on
> the 0.5 um channel, the best four sensors detect 45.7% of likely releases when scored on releases
> held out from their choice (5-fold cross-validation, 20 repeats; sd 4.7% over the folds), 46.9%
> when scored on the releases they were chosen on, against 20.4% for the room's configured four;
> under the candidate rules of `configs/decision/page.yaml` (nothing below 0.5 m, no stand over a
> floor return, on a door's leaf or within 1 m of a door, nothing in a gap under 0.5 m) and the
> scope and limits the page states.

## The page

`site/decision_tools/`: a "Scope and limits" block, always visible, with the room's air change rate
from the page's data (`air_changes_per_hour`); the clean sentence gives the median, the 90th
percentile and the count never shown clean; the tracing sentence gives the matching spots, the
widest pair's distance, the release-time interval before the first detection, and a warning when
one sensor alone fired. Each new computation (`percentile`, `regionSpread`, `releaseInterval`) has
a Node parity case against the reference and a plant that the parity test catches; each new
element has a page test. The data are regenerated from this round's records by
`scripts/page_data.py`, and the page tests and parity pass on them (T6).

## Records

`phase7_decision_batch.md` and `phase7_decision_page.md` carry an erratum pointing at this round's
tables; their numbers are not rewritten. `docs/STATUS.md` has one paragraph for the round.

## Checks

T6: the collected counts before and after on both platforms, the CI-like Linux pair (the test job
without the compiled core, the product records or the SysML environment, and the core job), the
model's validation, `views --check` and the reconciliation against that pair, ruff, and the
Windows suite.

## Decisions I made

1. **P8 read on the detecting sensors, withdrawn.** I narrowed P8's scoring rule to the
   detecting sensors after it missed (in `1033f15`). Alex ruled on 2026-12-28 that it is scored as
   first scored; the committed rule is back and P8 is a miss (The predictions, scored).
2. **The time-step spot**, (1.2, 0.8) m, is one I chose, before the runs, from the spots whose
   run is not capped and that a best-four sensor and a configured sensor both detect: the two
   detections come 1.6 s and 6.7 s after the release, so the study reads an early and a later
   arrival in one run.
3. **The page's coverage stays in sample.** The page computes coverage for any layout the reader
   draws, so it cannot cross-validate it; a scope line (`scope-coverage`) says the share is scored
   on the releases the best layout is chosen on, gives the best four's 46.9% in sample and 45.7%
   held out at the default settings (the headline record's, which a page test reads), says that a
   layout does not carry to a part of the room its choice did not see, and points here. The
   headline sentence with its cross-validated figure is the reports', not the page's.
4. **Percentiles by nearest rank** (`dr.percentile`), the same in the page, so the p90 of 422
   spots is one spot's clean time, not an interpolation.
5. **The one-sensor warning sits in the tracing sentence**, not a separate box, so it cannot be
   shown without the region it qualifies.
6. **The release-time interval** is stated as seconds before the first detection, the form the
   page's other times take.
7. **The records' file name.** This round's batch is `release_records_122.h5`; prompt 113's
   `release_records.h5` stays as the baseline its headline record names. The product page tests
   therefore run with `CFD_DECISION_RECORDS` pointing at the new file; without it they read the
   old one and the converter refuses it (its flow is not recorded), which
   `test_the_command_reads_the_product_records_by_their_flow` now expects either way.
8. **The capped-spot page test** takes the smallest size, of the range's lower end, one unit and
   the upper end, at which a spot is shown clean and another is not: on this round's records every
   spot is shown clean at the smallest size.
9. **Commit order.** The headline script and its baseline (`faa2e7d`) came before the predictions,
   so the predictions were made against the baseline the prompt names; the configuration change
   and every run of record came after them.
10. **The page rounds the room's 472.5 air changes an hour to 473.** It rounds a half up
    (`Math.round`), and a unit test holds the room at 472.5 and the page's rounding to 473. The
    audit (`docs/reports/audit_2026-12.md`, "472 ACH") and the adapted-room report ("about 470")
    keep their own figures: they are records of past passes and are not rewritten (Alex,
    2026-12-28). `2c8e4b4` had changed both to 473; the next commit restores them.
11. **T2's spot walls.** The records settle that the trial's two spots are in the sum and that the
    spots did not overlap; they do not say why `perf_counter` ran fast against the date clock for
    five hours, and T2 says so rather than naming a cause.

## Decisions escalated

None in the build. No stop condition came up: the flow stopped by rule v6, the cross-validated
best four are above the configured four in every fold, every prediction on a headline quantity
held (P1 to P7), and the time-step study moved no detection or clean time by a frame. P8's
scoring went to Alex through the review and test, and Alex settled it (2026-12-28).

## Known limits

- Every detection by the best four is one sensor's: backtracking gives a region, never a source.
- The spatial block test shows the layout does not carry to a part of the room its choice did not
  see; the headline holds for this room's whole release field.
- The spots never shown clean are at the room's right end; their clean time is a lower bound.
- The parity margin (preamble c) is measured on this machine's arithmetic and the runner's
  emulated settings, not on CI's runner itself.

## Lessons

- **Freeze the scoring script with the predictions.** The predictions were committed alone and
  first, but the script that scores them was committed separately and could still be changed after
  a result; P8's rule was. The next round commits the scoring code in the predictions' commit and
  changes it after a run only as a new, labelled finding, with the first score kept.
- **A commit's type says what it changes.** `1033f15` was labelled `docs` and changed a scoring
  script; a reviewer reading subjects would not have looked there.

## Model feedback

1. **The chained parity test's doubled bound** for k, eps and nu_t (`3bff074`) rests on a reason
   the measurement does not support (T5); the strategy chat may want the bound's basis restated or
   the bound returned to one level.
2. **VAL-025 and OBL-T03-2** were edited in this round from the prompt's text (preamble a and b);
   the strategy chat owns the model and may want the wording its own.
3. **The reference's new functions** (`percentile`, `region_spread`, `release_interval`) and the
   page's new elements are not in the model; the decision tools' interface may want them, or a
   statement that the reference's helpers stay outside it.
4. **ReleaseRecord is unchanged** in this round; round 2's `clean_sizes` and `room_clean_since`
   are still in the file and not the model (round 2's feedback 3).
5. **The headline's out-of-sample basis** (5-fold random CV, 20 repeats, and the block test as a
   stress test) is a method a requirement on coverage could name, so a later round cannot state an
   in-sample share alone.
