# Phase 7 Completion Report: the Decision Tools and the Portfolio

**Date:** 2026-12-31
**Phase Gate Verdict:** CONDITIONAL PASS (Alex, 2026-12-31), with two conditions (The decision, at the end).
**Branches Merged:** 21 pull requests, #140 to #160 (Scope, Delivered; #159 is Phase 8's evidence), and this branch, `phase7/close`
**Prompt:** 127, branch `phase7/close` off main at `9942696`

This report closes Phase 7 (`docs/PROJECT_PLAN.md`). Tables between markers are written by
`docs/reports/probe127/tables127.py` from the records beside it; every other number is in the
record its line links.

## The headline that stands

**Scored on releases kept out of the choice, the best four sensors detect 45.7% of simulated
releases, against 20.4% for the four first configured.** Scored on the releases they were chosen
on, they detect 46.9% ([tables122](probe122/tables122.md), T1 and the headline sentence).

It is one room, in 2D, with every machine vent off; one release size, one noise floor and 422
release spots. A layout chosen on one part of the room does not carry to another (the same file,
T4b).

It took four figures to get there. All are the same quantity, the share of releases at least one
of the best four sensors detects.

| Figure | When | What changed | What it taught |
| --- | --- | --- | --- |
| 59.2% | Prompt 113, [decision page](phase7_decision_page.md) | The first answer. Every recorded point was allowed, and all four sensors stood 0.11 m above the floor, beside its returns. | The search will use any place it is given. A place nobody would install is not an answer. |
| 50.2% | Prompt 114, [T5](probe114/tables114.md) | No sensor on a stand below 0.5 m. All four moved up to just above the bound, still over the returns. | One rule moves the answer to the rule's edge. The outside audit found this. |
| 46.9% | Audit round 1, [T5](probe120/tables120.md); again on new records in round 3, [T4a](probe122/tables122.md) | Four stated rules: height, returns, doors and narrow gaps. The physics was then corrected and every release run again, and the figure did not move. | The places allowed mattered far more to this figure than the corrected physics did. |
| 45.7% | Audit round 3, [T4b](probe122/tables122.md) | The same layout rule, scored on releases held out from the choice. | A layout looks better on the releases it was chosen on. The held-out figure is the one to quote. |

The configured four stayed at 20.4% throughout.

## Scope

### Planned

The plan's Phase 7 table: animated visualizations, a portfolio website, the decision tools in 2D,
the final README, the system model and the phase reports. An interactive viewer was a stretch.

### Delivered

| Deliverable | State | What and why |
| --- | --- | --- |
| `scripts/visualize.py` | Delivered | Five scenario videos and the deposition figure (#140, [report](phase7_visualize.md)). |
| Animated output per scenario | Delivered, changed | One counter channel for each scenario, not every particle size: the sizes look alike in the air and differ in what deposits (REQ-V02, amended 2026-12-10). Redrawn from the corrected solver (#157, [report](phase7_site_assets.md)). The files are for the website and are not in this repository. |
| Portfolio website series | Not published | Its assets and data files are written (#157, #158). The pages are Alex's draft until he has read all of it. |
| The decision tools in 2D | Delivered | The release batch, the reference that answers the four questions, and a page that answers them in a browser (#143, #145, #146, #156). Placement now also covers failures planned in advance (#160). |
| `README.md` | Delivered | This branch. Its setup was followed in fresh clones on Windows and under WSL2. |
| The system model | Delivered | Every requirement, part and interface in SysML v2, checked against the code in CI (#142, #147 to #152). |
| Phase reports | Delivered | Phases 1 to 6 were committed as each closed; this is the seventh. |
| Interactive web visualization | Deferred | The decision page is interactive; a viewer with time scrubbing was a stretch and served no decision. |

### Added beyond the plan

| Addition | What it was for | The decision it served |
| --- | --- | --- |
| The same release at nine positions ([report](phase7_dust_positions.md), #141) | To ask whether a searched layout catches a release it was not chosen on. | It does not, so layouts are judged by how much of the room they cover, not by a list of events. |
| The system model's migration ([report](model_slice_core_retire.md)) | To replace a written system document that had drifted from the code. | What each change may touch, and whether each requirement is tested. |
| The outside audit and its three rounds ([audit](audit_2026-12.md), [1](audit_round1.md), [2](audit_round2.md), [3](audit_round3.md); #153 to #156) | To have someone with no part in the build look for errors. | Which places a sensor may stand, which physics the answers rest on, and which headline may be quoted. |
| The room after two failures ([report](failed_room.md), #158) | To replace the website's estimates with records. | Whether a rise in coverage after a failure is good news. It is not: the dust spreads and the room clears more slowly. |
| One layout for planned failures ([report](planned_failures.md), #160) | To choose sensors once for a list of failures. | Where to put four or eight sensors when some failures are expected (REQ-D09). |

### Deferred

A second kind of room, an office converted to a clean room, did not settle to a steady flow on
the product grid or on one twice as coarse ([report](phase7_adapted_room.md)). Alex parked it until
3D on 2026-12-16. REQ-D08, which compares two rooms, waits for it and is unverified. The failed
room does not close it (Alex, 2026-12-30).

## Results

What the phase leaves a user of the tool, besides the headline:

- **More sensors help, with less each time.** Held out, eight detect 62.7% and twelve 71.6%
  ([site figures](probe123/site_figures.json)).
- **One reading does not find a source.** With the best four, every detection came from one sensor
  alone, and a median of 59 release spots matched it, spread over 2.97 m. The true spot was always
  among them ([tables122](probe122/tables122.md), T4e).
- **The room is clean 42.7 s after a release starts at the median spot and 224.4 s at the 90th
  percentile.** For 16 of 422 spots the run did not show it clean within 600 s (the same file, T4d).
- **Two failures slow the clearing.** With one run of filters missing and two floor returns blocked,
  the median rises from 41.6 to 75.6 s and the spots not shown clean from 16 of 407 to 93 of 412
  ([failed room](failed_room.md)).
- **A layout for twelve planned states** gains 16.0 points after those two failures and costs 1.5
  in the room as designed, on the full batches. Two of the states asked about never settled and
  have no answer ([planned failures](planned_failures.md)).

### What losing one sensor costs

The four sensors chosen for normal running, each taken away in turn while the others stay, in the
three full batches. The shares are measured, not estimated.

<!-- table lost sensor -->
| Sensor taken away, metres along and up | Room as designed, 407 releases | Every machine vent off, 407 releases | After two failures, 407 releases |
| --- | --- | --- | --- |
| None, all four working | 44.0% | 36.1% | 43.7% |
| (2.36, 0.51) | 29.5%, 14.5 lost | 30.7%, 5.4 lost | 43.2%, 0.5 lost |
| (5.69, 0.54) | 33.4%, 10.6 lost | 26.3%, 9.8 lost | 18.2%, 25.6 lost |
| (3.16, 0.51) | 33.4%, 10.6 lost | 23.6%, 12.5 lost | 43.7%, 0.0 lost |
| (7.64, 0.91) | 35.6%, 8.4 lost | 27.8%, 8.4 lost | 35.6%, 8.1 lost |
<!-- end lost sensor -->

The sensor at (2.36, 0.51) m is worth the most in the room as designed and almost nothing after
the two failures, when the return beside it is blocked and the air there barely moves. The one at
(5.69, 0.54) m goes the other way. Which sensor matters most depends on what has failed, so a
layout cannot be ranked sensor by sensor from normal running alone.

## Test Results

The runs are of the commit `suites.json` names ([probe127](probe127/)), on the machine of record.
The physics changed in all three implementations at prompt 121, so no figure of Phase 6 stands in for
one here.

<!-- table suites -->
| Suite | Tests | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- | --- |
| Windows | 4,560 | 4,471 | 0 | 0 | 89 |
| WSL2, without the device | 10,658 | 10,510 | 0 | 0 | 148 |
| WSL2, the device's | 1,877 | 1,877 | 0 | 0 | 0 |
| CTest, all but the device's | 274 | 274 | 0 | 0 | 0 |
| CTest, the `cuda` label | 166 | 166 | 0 | 0 | 0 |
| Of the device's, its parity modules | 1,867 | 1,867 | 0 | 0 | 0 |
<!-- end suites -->

By tier, on each system:

<!-- table tiers -->
| Tier | On | Tests | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- | --- | --- |
| unit | WSL2 | 3,759 | 3,759 | 0 | 0 | 0 |
| integration | WSL2 | 8,685 | 8,537 | 0 | 0 | 148 |
| validation | WSL2 | 90 | 90 | 0 | 0 | 0 |
| none | WSL2 | 1 | 1 | 0 | 0 | 0 |
| unit | Windows | 3,759 | 3,717 | 0 | 0 | 42 |
| integration | Windows | 697 | 663 | 0 | 0 | 34 |
| validation | Windows | 90 | 90 | 0 | 0 | 0 |
| none | Windows | 1 | 1 | 0 | 0 | 0 |
<!-- end tiers -->

The Windows tiers sum to 13 tests fewer than the Windows suite: 13 test modules of the compiled core
skip whole there, and each counts as one skipped test with no tier.

What is skipped on one system runs on the other: the decision page's tests need Node, which only
Windows has here, and the compiled core's, the shell scripts' and the signal tests need Linux.
The exception is 17 parity cases larger than any slice the budget sums, skipped everywhere, as at
Phase 6. The device's tests and the validation rows ran at `bf363f7`; between it and the commit above
only tests and this report's own script changed. One test carries no tier marker,
`TestTheSpotClock::test_the_trial_and_the_hours_are_kept_apart`.

### Coverage

Statements and branches of `src/`, both systems' runs combined, child processes followed, against
[Phase 6's](phase6_gate_report.md).

<!-- table coverage -->
| Measurement | Statements | Per cent | Branches | Per cent | Lines excluded |
| --- | --- | --- | --- | --- | --- |
| Phase 6's gate | 8,395 of 8,395 | 100.00 | 2,996 of 2,996 | 100.00 | 19 |
| This branch | 10,124 of 10,124 | 100.00 | 3,478 of 3,478 | 100.00 | 19 |
<!-- end coverage -->

### Validation Tests

Phase 6's 16 harness rows, run again on each implementation. Each cell gives the verdict, the
measure's value and the outer iterations. "Reported" is not a verdict: the harness scores those rows
nowhere. VAL-001 and VAL-002 are scored by their tests, in the validation tier above, and VAL-019
and VAL-020 are compared with experiments and not scored, by Alex's decision of 2026-10-15.

The three implementations agree on every row to better than 1e-9 of the measure's value, and in the
outer iterations on all but one: VAL-019 with the conjugate gradient solver takes the reference 3,399
and the other two 3,373, both stopped by the rule. Some rows ran more than once, with the same
answer to the last bit, and `benchmarks/results.jsonl` holds the first run of each. The machine was
busy with the test suites, so these rows' times say nothing of speed.

VAL-022, the cylinder's shedding, is not among the 16. Its rows are prompt 121's: Re 60 and Re 100
pass, and Re 40 fails in one stage, as in every row of it before. Alex's two-stage protocol, which
runs Re 40 on at a tighter tolerance, passed on 2026-10-28 and was not run again. The case is
laminar, so of prompt 121's changes only the stopping rule's check on each time step reaches it,
with the tighter pressure tolerance that check needs
([plan](../PROJECT_PLAN.md), VAL-022; [round 2](audit_round2.md)).

<!-- table validation -->
| ID | Case | Method | Measure | Reference | Compiled core | Device |
| --- | --- | --- | --- | --- | --- | --- |
| VAL-001 | val001_80x40 | staggered-cg | l2_relative_error_u_midchannel | reported, 0.000410762, 1,569 | reported, 0.000410762, 1,569 | reported, 0.000410762, 1,569 |
| VAL-001 | val001_80x40 | staggered-mgcg | l2_relative_error_u_midchannel | reported, 0.000410762, 1,569 | reported, 0.000410762, 1,569 | reported, 0.000410762, 1,569 |
| VAL-001 | val001_80x40_stretched | staggered-cg | l2_relative_error_u_midchannel | reported, 0.00302367, 1,134 | reported, 0.00302367, 1,134 | reported, 0.00302367, 1,134 |
| VAL-001 | val001_80x40_stretched | staggered-mgcg | l2_relative_error_u_midchannel | reported, 0.00302367, 1,134 | reported, 0.00302367, 1,134 | reported, 0.00302367, 1,134 |
| VAL-002 | val002_20x20 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.0214362, 979 | reported, 0.0214362, 979 | reported, 0.0214362, 979 |
| VAL-002 | val002_40x40 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.0045487, 3,444 | reported, 0.0045487, 3,444 | reported, 0.0045487, 3,444 |
| VAL-002 | val002_80x80 | staggered-cg | max_normalized_centerline_error_cubic | reported, 0.00105721, 12,823 | reported, 0.00105721, 12,823 | reported, 0.00105721, 12,823 |
| VAL-002 | val002_80x80 | staggered-mgcg | max_normalized_centerline_error_cubic | reported, 0.00105721, 12,823 | reported, 0.00105721, 12,823 | reported, 0.00105721, 12,823 |
| VAL-017 | val017_216x72 | staggered-cg | rms_u_over_published_rms_scored_lines | PASS, 0.827518, 11,466 | PASS, 0.827518, 11,466 | PASS, 0.827518, 11,466 |
| VAL-017 | val017_216x72 | staggered-mgcg | rms_u_over_published_rms_scored_lines | PASS, 0.827518, 11,465 | PASS, 0.827518, 11,465 | PASS, 0.827518, 11,465 |
| VAL-018 | val018_320x120 | staggered-mgcg | outer_iterations_over_cap_report_only | PASS, 0.381067, 5,716 | PASS, 0.381067, 5,716 | PASS, 0.381067, 5,716 |
| VAL-019 | val019_656x60 | staggered-cg | x_r_relative_departure_report_only | reported, 0.223748, 3,399 | reported, 0.223748, 3,373 | reported, 0.223748, 3,373 |
| VAL-019 | val019_656x60 | staggered-mgcg | x_r_relative_departure_report_only | reported, 0.223748, 3,337 | reported, 0.223748, 3,337 | reported, 0.223748, 3,337 |
| VAL-020 | val020_272x90 | staggered-mgcg | centreline_rms_v_over_v0_report_only | reported, 0.0675258, 18,989 | reported, 0.0675258, 18,989 | reported, 0.0675258, 18,989 |
| VAL-024 | val024_280x50 | staggered-mgcg | largest_scored_width_departure | PASS, 0.147744, 1,389 | PASS, 0.147744, 1,389 | PASS, 0.147744, 1,389 |
| VAL-024 | val024_560x100 | staggered-mgcg | largest_scored_width_departure | PASS, 0.14843, 2,602 | PASS, 0.14843, 2,602 | PASS, 0.14843, 2,602 |
<!-- end validation -->

## Predictions

A prediction is a figure or an outcome written down and committed before the run it describes. The
phase scored 60, and 48 held, 4 held in part and 8 missed. Five more, for the parked room, were never
scored because the room never settled.

| Kind | Scored | Held | In part | Missed | Which |
| --- | --- | --- | --- | --- | --- |
| Coverage, detection and tracing | 23 | 22 | 0 | 1 | 110 (a) to (e); 112 (b); 121 P19; 122 P1, P2, P3, P7; 124 P1, P2, P5, P6; 126 P1 to P8, of which P1 missed |
| Clean time and recovery | 11 | 10 | 1 | 0 | 112 (c) in part, (d); 121 P20, P21; 122 P4, P5, P6; 124 P3, P4, P7, P8 |
| Air flow, turbulence and validation rows | 18 | 12 | 2 | 4 | 121 P1 to P14 and P22, of which P2 and P3 missed and P9 held in part; 114 D1 and D3 missed, D2 in part |
| Deposition | 4 | 1 | 1 | 2 | 121 P16 held, P15 in part, P17 and P18 missed |
| Time step | 2 | 1 | 0 | 1 | 121 P23; 122 P8 missed |
| Run time | 2 | 2 | 0 | 0 | 112 (a); 122 P9 |
| **All** | **60** | **48** | **4** | **8** | |

The verdicts are the reports' own: [110](phase7_dust_positions.md), [112](phase7_decision_batch.md)
with [113](phase7_decision_page.md), [114](phase7_adapted_room.md),
[121](probe121/tables121.md), [122](probe122/tables122.md), [124](failed_room.md) and
[126](planned_failures.md). Phase 8's speed probe scored its own and is not counted.

The tool predicts its own answers well: rooms like the ones it has already run, read the same way.
It predicts new physics badly. Six of the eight misses and two of the four partial results are about
near-wall turbulence, deposition or why a flow cycles.

## Implementation decisions of this pass

- **The carried items of prompts 124 to 126.** Two tests that CI runs now hold a layout's share and
  its places; the planned failures' tables no longer stop on a flow continued later; the model has
  `scripts/room_states.py` as a part, REQ-D09 in the logical layer's table and the carried-layout
  tests named by a case; and the fan's description in `src/quick_estimate.py` says what it does. No
  computed answer changed.
- **Tests for the refusals the phase left untested,** so that coverage does not fall. Tests alone: no
  source line was changed or excluded to raise the figure.
- **The failed room's numbers are compared to 1e-12.** `tables124.py --check` still compares its files
  byte by byte, and so passes on Windows, where they were written, and not everywhere.
- **The status page was cut from about 15,000 words.** What it alone recorded is below (Moved from
  the status page).
- **The README's picture** is the dust release's still from the website's assets, copied to
  `docs/images/dust_release.png` with the hash [its record](phase7_site_assets.md) gives.

### Additions to the system model

Alex approved all four on 2026-12-31. No requirement's text changed.

1. The part `room_states` (`scripts/room_states.py`), its two inputs (the configuration and the
   grid), its five dependencies, its allocation to the function that supports decisions, and two
   views of it.
2. `tests/test_site_figures.py::TestCarried` named by the case `VC-D04-F`.
3. REQ-D09 in the table of `docs/model_migration/logical_layer.md`, as a capability, dated
   2026-12-30.
4. One test in `VC-D04-F` renamed for what it checks, the recorded points and not the usable ones.

## What did not go as planned

- **The first headline was too good.** 59.2% was published on the page before anyone asked whether a
  sensor could stand where the search had put it. The audit found that the next figure had the same
  fault. The strategy chat and the passes had checked the arithmetic, which was right, and not the
  question.
- **A list typed by hand called an unsettled state settled.** The strategy chat's pilot for the
  planned failures listed its unsettled states by hand and left one out, a state that had stopped at
  the iteration cap. It also called a slow state unsettled. The erratum of 2026-12-30 corrects both,
  and the tool now reads the stopping rule's own record: a state that did not stop by the rule gets
  no share ([planned failures](planned_failures.md)).
- **Correcting the physics broke the flow solve.** The new wall treatment made the product room's
  flow cycle at one cell by the hood bench. Treating that cell's sink of turbulence energy on its own
  value cured it ([round 2](audit_round2.md)).
- **A scoring rule was narrowed after its result.** A commit labelled as documentation limited
  prediction P8 of prompt 122 to the points that would have made it hold. The test found it, and it
  is scored as first written: a miss ([tables122](probe122/tables122.md), under T1).
- **The first videos drew air flowing both ways at once.** The arrowheads of two flow states were on
  every frame. The branch's test read a flag, and the review and the orchestrator looked at frames and
  passed them, because an arrowhead does not say which state drew it. Nothing had counted what the
  picture held ([visualize](phase7_visualize.md)).
- **The second room never settled.** Its flow cycles, and the diagnosis ties the cycle to the
  turbulence model's coupling, not to a setting. The room was parked, not forced.
- **Refusals were added without tests.** No report of the phase before this one gives a
  coverage figure, and it had slipped: about 45 lines, nearly all of them refusals of a bad input,
  had no test. This pass wrote the tests.
- **A test held one machine to another's last digit.** The failed room's test compared a file's bytes
  with a file written on Windows, and it failed under WSL2 in this pass's first run. It now compares
  the numbers to 1e-12 ([failed room](failed_room.md)).

## Alex's decisions in the phase

| Date | Decision | Where recorded |
| --- | --- | --- |
| 2026-12-10 | The three questions the 2D tool answers first (coverage, tracing, clearing time); the website's series; Phase 9 | [plan](../PROJECT_PLAN.md), Revision history |
| 2026-12-11 | The charter; the system model in SysML v2, checked in CI | [charter](../CHARTER.md); ADR-019 |
| 2026-12-14 | The model is the design, and the written system document is retired | charter, Amendments |
| 2026-12-16 | The second room parked until 3D | [adapted room](phase7_adapted_room.md) |
| 2026-12-19 | The held cell's sink of turbulence energy taken on its own value; the deposition requirement amended | ADR-012; ADR-011 |
| 2026-12-20 | The dust limiter's cycle recorded for Phase 8, not chased in 2D | ADR-011 |
| 2026-12-30 | No sensor on a machine's vent; the failed room does not close REQ-D08 | [failed room](failed_room.md) |
| 2026-12-31 | The code is under the MIT license | `LICENSE` |
| 2026-12-31 | The four additions to the system model approved | this report, Additions to the system model |
| 2026-12-31 | Phase 7's verdict: CONDITIONAL PASS, with two conditions | this report, The decision |

## What is carried

| Item | To | Where recorded |
| --- | --- | --- |
| Publish the website's pages | Alex | this report, Scope |
| Compare two different rooms (REQ-D08) | Phase 8 | [adapted room](phase7_adapted_room.md) |
| Flows that cycle: the parked room, the plan's three stalled states, the two planned-failure states with no answer | Phase 8, with a flow solved in time | [plan](../PROJECT_PLAN.md), Deferred; [planned failures](planned_failures.md) |
| The dust limiter's cycle at an outlet on the line-source case, seen on CI's processors | Phase 8 (ADR-011 C) | [round 2](audit_round2.md) |
| Turbulent spreading of dust against a room's measurement (VAL-021) | Phase 8 | ADR-012; the plan, Phase 8 |
| No settling flux through a machine's vent; the batch's speed; the 3D readiness items (AUD-27, 28, 30) | Phase 8 | [audit](audit_2026-12.md) |
| The check that a CUDA build suits the device it runs on | Phase 8 | [round 1](audit_round1.md) |
| An interrupt inside the device's flow solve; the CPU core's threads; the shared device's unexplained deaths; the sanitizer's open items | Phase 8 | [Phase 6 report](phase6_gate_report.md), What is carried |
| Where a sensor that declares the room clean should stand, and what clearing late costs | Phase 8 | [plan](../PROJECT_PLAN.md), Deferred |
| A real counter's sample time | When a counter is chosen | ADR-015 C and E |
| Pairs of planned failures: a layout can hold two failures and lose on both at once | Alex, whether REQ-D09 should name pairs | [planned failures](planned_failures.md), Model feedback |
| The doubled parity bound for k, eps and the eddy viscosity rests on a reason the measurement does not support | Alex, a threshold | [round 3](audit_round3.md), Model feedback 1 |
| How far one changed solver stop moves the new product room's fields | Phase 8 | [round 2](audit_round2.md) |

### Suggestions of reviews and tests 124 to 126 not taken here

| Suggestion | Why it is left |
| --- | --- |
| Review 124 S3: the starting points of the drawn streamlines are literals in `scripts/site_data.py` | Moving them to a file is a change of the script's inputs, not a wording |
| Review 124 S7: the website's page does not yet read the rooms' files | The website's repository, Alex's |
| Review 124 S6, the region label "over the hood bench": it also holds spots beside the wall | The label is in the committed record `probe124/rooms.json`; what it holds is under Corrections to past reports, below |
| Test 125 S2: some sentences of the speed probe restate a table | Phase 8 rewrites them when it opens |
| Test 126 S6, the march's test of a release that has left | Its two sides differ by one step of one reading, and no short test separates them |
| Review 126 S6: REQ-D09 does not mention the later cap | Model feedback, below |

Review 124 S2 and S4 and review 126 S2 were already closed by prompt 126, by Alex on 2026-12-30 and
by test 126.

### Corrections to past reports

A past pass's report is a record and is not rewritten, so what reviews and tests found to correct in
three of them is written here.

| Report | Where | What it says | Correction |
| --- | --- | --- | --- |
| [Failed room](failed_room.md) | Where the spots not shown clean are, the row "over the hood bench (y 0.9 to 2 m)" | 5, 5 and 6 of 42 | The row takes in the spots beside the right wall at those heights too (review 124 S6). |
| [Failed room](failed_room.md) | Checks, the default room's usable places | 2,068, as in prompt 122's record | 2,068 stands. Prompt 124's text gave 2,072, which was not reproduced, and the report does not say so (review 124 S6). |
| [Planned failures](planned_failures.md) | Checks | 94 and 18 tests, and 36 planted defects | These are that pass's counts. Tests have been added since, and the count to read is a run's own (review 126 S5). |
| [Speed probe](phase8_speed_probe.md) | The largest stable steps, "Each limit is only as fine as the numbers tried" | The precision is in the table before it, not in the sentence | All but one were climbed in single precision. In double, only the two-step scheme at 5 cm was (test 125 S1). |
| [Speed probe](phase8_speed_probe.md) | The picture's description | "Most of the room away from the boxes is quiet." | It moves at about the supply's speed (test 125 S3). |

### Model feedback

For the strategy chat. The reports' own lists stay the record; these are the ones still open.

1. REQ-D06 and REQ-U03 use the page's old words for a room not shown clean.
2. REQ-S01 and its obligations state the stopping rule without version 6's additions.
3. `ReleaseRecord` lacks two datasets the file holds, `clean_sizes` and `room_clean_since`; its drawing
   is at the renderer's limit.
4. REQ-D09 does not mention the later iteration cap, or pairs of failures.
5. A requirement on coverage could name the held-out score, so that an in-sample figure cannot stand
   alone again.
6. The model has no status for a requirement that waits on a later phase, as REQ-D08 does.

### Moved from the status page

Decisions and limits that `docs/STATUS.md` alone recorded, or recorded most plainly, each with its
date. Everything else it held is in the phase reports, the ADRs and the change requests.

- **What sets the number of outer iterations** (open since 2026-10-01). Neither inner solve governs it.
  Since 2026-10-07 the estimated iteration error sets the stop on the validation channels and
  cavities. No probe has asked why it takes the count it does. The candidate for a later pass, an
  iteration that adapts, is in the plan's deferred table.
- **Session handoff documents held outside the repository are superseded** (2026-10). At least one
  holds a validation figure since shown to be false. Prefer the reports and `benchmarks/results.jsonl`.
- **A measured value belongs in the file its instrument wrote** (a convention, 2026-10). A document may
  say what a measurement showed and should not restate it.
- **Old GitHub issues.** Issue 42 (Alex, 2026-10-07) took its first option,
  the cavity's score keeps dropping the row beside the wall, which changes the 20x20 score alone;
  issue 58 was closed on 2026-10-12. Issue 53's last two items, recommended closed on 2026-10-16, and issue 69, an
  outlet that covers no face of the mesh, are open on GitHub.
- The retired review action's repository secret is gone (checked
  2026-12-31). The Claude GitHub App stays, since other Claude features
  share it.

## Phase Gate Criteria

The plan's five for this phase, then CLAUDE.md's six for every phase.

| Criterion | Holds | Evidence |
| --- | --- | --- |
| Visual outputs reviewed for physical plausibility | Yes | Frames of each video looked at and described ([visualize](phase7_visualize.md), The frames looked at), after the arrowhead defect was removed; the redrawn set in [site assets](phase7_site_assets.md) |
| Portfolio page published to alexyms.github.io | **No** | The site is Alex's draft until he has read all of it |
| All phase completion reports committed | Yes, with this one | `docs/reports/` |
| All validation tests pass | Yes, with one row noted | Validation Tests, above: every test passes, and no harness row that passed before fails. VAL-022 at Re 40 passes under its two-stage protocol and fails in one stage, as since 2026-10-18 |
| README complete with setup and results | Yes | Its setup was followed in fresh clones on Windows and under WSL2 |
| All planned validation tests for the phase pass | Yes | The phase planned none of its own; prompt 121 added VAL-025 |
| All unit and integration tests pass | Yes | Test Results, above |
| No ruff errors | Yes | `ruff format --check .` and `ruff check .` at this report's commit |
| Coverage does not decrease | Yes, 100% of statements and branches | Coverage, above |
| The system model validates, its views are current, its reconciliation passes | Yes | `scripts/sysml_tool.py`, at this report's commit |
| The report is filled out and committed | Yes | This file |

One requirement of the phase is unverified: REQ-D08, the comparison of two rooms, which waits for 3D.

## Deviations from Architecture

- **Modules.** The plan named `scripts/visualize.py`. The phase added `src/release_batch.py`,
  `src/decision_reference.py`, `src/quick_estimate.py` and the page in `site/decision_tools/`, with
  their scripts. Each is a part of the system model.
- **Interfaces.** The wall's friction now passes from the flow to the dust's deposition, and the
  release records hold clean times by size. Both were asked for as model feedback in
  [round 2](audit_round2.md); the second is still open above.
- **Configuration.** The decision tools read `configs/decision/`, one file for each batch, for the page
  and for the planned states.

## Lessons Learned

- **Ask whether the answer could be built.** The arithmetic behind 59.2% was right and the layout was
  useless. A search needs its limits stated before its result is read.
- **Score a choice on what it has not seen.** The gap was small here, 46.9% to 45.7%, and across the
  room it was nearly everything.
- **An outsider finds what the builders agree on.** The builder, review and test caught errors against the
  prompt. The audit caught errors in the prompt.
- **A list typed by hand is a measurement nobody made.** What a record holds, a script should read.
- **Looking at a picture is not checking it.** Two passes looked at frames with the air of both flow
  states and saw nothing wrong. The tests now count what each frame draws and compare its pixels.
- **A failure can raise coverage.** Coverage measures what the sensors see, not how good the room is.

## The proposed verdict

**CONDITIONAL PASS**. The tool does what the phase asked of it, the tests and the
validation pass on all three implementations, and the coverage is whole. Two things are not met, and
no further work on this branch would meet them:

1. **The portfolio page is not published.** It is one of the plan's five criteria. The pages are
   drafts until Alex has read all of them.
2. **REQ-D08 is unverified.** Comparing two rooms needs a second room whose flow settles, and Alex has
   parked that until 3D. It is not one of the plan's criteria, and it is carried to Phase 8.

The first condition closes when the site is published. The second closes in Phase 8.

## The decision

Alex, 2026-12-31: CONDITIONAL PASS, with the two conditions above:

1. The website is published.
2. REQ-D08, the comparison of two rooms, is verified. It waits for 3D.

The four additions to the system model are approved. The model feedback stays open for the next
prompt.
