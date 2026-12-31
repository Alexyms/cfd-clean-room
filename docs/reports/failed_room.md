# The room after two failures: its records beside the room as designed

Prompt 124, branch `feature/failed-room` off main at `22a6eee`. The website compared a room with
vented machines as it was designed and after two failures on estimates; this replaces the
estimates with release records. No solver, no scenario's physics and no existing record changes.

The two failures, both in `configs/clean_room_vents_failed.yaml`: the ceiling filters over x 3.4
to 4.8 m are missing, and the floor returns at x 2.4 to 2.95 m and 4.6 to 4.9 m are blocked. Every
table below is written by `docs/reports/probe124/tables124.py` from the batch files, by way of
`probe124/rooms.json`; `--check` regenerates both. Everything is at one unit of release (the dust
scenario's own), at the default noise floor, every spot weighted alike, and every time is from the
release's start.

What the records say, each number in the tables below:

- **The failed room clears more slowly.** Its median clean time is nearly twice the designed
  room's, and close to a quarter of its release spots are not shown clean within the runs'
  600 s. Most of the added spots are in the two aisles whose returns are blocked, and nearly all
  the rest are just above those aisles and the litho tool between them.
- **The configured four and each room's best four see more after the failures. That is a sign of a
  worse room, not of a better layout.** Dust that is no longer carried straight down spreads and
  passes more places.
- **The designed room's best four keeps its share and gains almost nothing**, while four chosen
  for the failed room would see about nineteen points more.
- **The vents alone change little.** The room as designed is close to the default room in every
  table; the differences are a few points of coverage and a few seconds, except in the lowest and
  highest held-out folds, which move more.
- All eight predictions hold; one of the mechanisms given for them is only half right.

## The flows (the gate)

Both rooms' product flow on 320x120 on the `cuda` backend. Each had to stop by the stopping rule,
version 6, within the cap.

<!-- table flows -->
|  | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| Outer iterations | 5,716 | 6,873 | 12,012 |
| Cap | 15,000 | 15,000 | 15,000 |
| Stop | `error_estimate_and_continuity` | `error_estimate_and_continuity` | `error_estimate_and_continuity` |
| Stopping rule's version | 6 | 6 | 6 |
| Air changes an hour | 472.5 | 472.5 | 378.0 |
| Speed into the floor returns | 1.23 m/s | 1.18 m/s | 1.46 m/s |
| Batch's commit | `85b9024` | `2a32865` | `2a32865` |
<!-- end flows -->

The returns that are left carry the machines' room air faster, and less air comes in. The air
change rate counts supply and leaves out the rack's returned air, which is the room's own.

What the two blocked returns do to the gaps above them, from the same two stored flows. The air
entering is the downward part of the flow through the gap's top, per metre of depth; the speed is
the mean over the gap from the floor to 1.0 m.

<!-- table gaps -->
| Gap between machines | With vents, as designed | After two failures |
| --- | --- | --- |
| Server rack to litho tool: air entering from above, at y 2.0 m | 0.650 m^2/s | 0.028 m^2/s |
| Server rack to litho tool: mean speed in the lower metre | 0.7518 m/s | 0.0007 m/s |
| Litho tool to etch chamber: air entering from above, at y 2.0 m | 0.355 m^2/s | 0.005 m^2/s |
| Litho tool to etch chamber: mean speed in the lower metre | 0.7154 m/s | 0.0137 m/s |
<!-- end gaps -->

As designed all the air at a gap's top goes down, and it is what the return below takes. With the
return blocked, what enters goes out again through the same top, and the air near the floor is
almost still. Most of the spots not shown clean are in these two gaps (the table of places below).

## The batches

The three batch specifications differ in the base room and in two release spots: (1.6, 2.0) and
(2.1, 2.0) m lie on the server rack's fan discharge in the venting rooms, where the batch refuses a
release. The failed room has five lattice spots and 106 candidate points the designed one lacks,
where the blocked returns' standoff was. Both venting rooms are judged with the places usable in
the room as designed: a sensor was placed before the failures.

Both ran on the `cuda` backend from the committed state `2a32865` with no tracked file changed,
and each record names the flow it marched on, stopped by version 6 of the rule.

| | With vents, as designed | After two failures |
| --- | --- | --- |
| Spots run | 407 of 407 | 412 of 412 |
| Started and ended (host's clock, PST) | 2026-12-29 07:06 to 15:35 | 2026-12-29 15:37 to 2026-12-30 06:38 |
| Runs at the 600 s cap | 33 | 115 |
| Runs that needed a second attempt after a device error | 0 | 0 |

The failed room's batch was interrupted once. At 18:21 another project's test used up WSL's
memory and the system stopped every process in it; two resumes were stopped the same way about
90 s after they began. Alex approved a restart, and the batch went on from its finished spots at
18:41. The one spot in progress was run again from its start, and finished spots were kept as
they were. Alex had also agreed the batch could pass 16 hours; it did not need to.

Each room's two trial spots ran before its batch, just before 07:00 and just after, and are counted
in it.

The batch's own timer reads high for this room (WSL's clock ran a few percent fast and the host
set it back), so the times above are the host's. No simulated time depends on either clock.

## Coverage

A layout detects a spot when one of its sensors reaches the noise floor. The held-out rows are
table T4b's method (`docs/reports/probe122/tables122.md`): five folds, twenty repeats, the layout
chosen on four folds and scored on the fifth.

<!-- table coverage -->
| Share of the spots detected | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| Release spots | 422 | 407 | 412 |
| Usable places | 2,068 | 1,901 | 1,901 |
| Configured four | 20.4% | 20.1% | 38.1% |
| Best four, in sample | 46.9% | 45.9% | 65.5% |
| Best eight, in sample | 65.9% | 66.1% | 75.7% |
| Best four, held out: mean | 45.7% | 43.3% | 63.7% |
| Best four, held out: standard deviation | 4.7% | 5.1% | 4.5% |
| Best four, held out: lowest to highest fold | 34.5% to 61.2% | 26.8% to 55.6% | 52.4% to 73.5% |
<!-- end coverage -->

The best four's gain after the failures is the same held out as in sample. The configured four's
gain is not shared among its sensors:

<!-- table alone -->
| Configured sensor, alone | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| (0.99, 1.49) m | 13.5% | 13.0% | 24.5% |
| (2.69, 2.49) m | 1.2% | 1.2% | 1.2% |
| (4.79, 2.49) m | 1.2% | 1.0% | 7.8% |
| (6.19, 1.19) m | 4.7% | 4.9% | 5.8% |
<!-- end alone -->

The sensor by the door gains most, and the one near the ceiling over the aisle between the litho
tool and the etch chamber gains some. The one near the ceiling over the aisle between the rack and
the litho tool gains nothing.

Best-four coverage held out from the choice is on spots of the same room and the same flow. It
says nothing of a third state of the room.

The best eight, in the order they are chosen, metres along and up:

<!-- table positions -->
| Sensor | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| 1 | (1.49, 0.51) m | (2.34, 0.51) m | (5.64, 0.51) m |
| 2 | (3.19, 0.51) m | (3.19, 0.51) m | (2.26, 2.01) m |
| 3 | (5.69, 0.51) m | (5.69, 0.51) m | (6.39, 0.51) m |
| 4 | (6.39, 0.51) m | (6.39, 0.51) m | (7.61, 0.91) m |
| 5 | (4.59, 0.51) m | (4.54, 0.51) m | (7.96, 1.84) m |
| 6 | (2.39, 0.51) m | (7.61, 0.91) m | (0.01, 2.11) m |
| 7 | (7.61, 0.91) m | (7.96, 1.84) m | (6.31, 1.16) m |
| 8 | (7.96, 1.84) m | (0.01, 2.11) m | (1.29, 0.51) m |
<!-- end positions -->

The rooms' lattices differ by a few spots, so the same measures on the spots all three have:

<!-- table shared -->
| On the 407 spots all three share | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| Configured four | 18.2% | 20.1% | 38.6% |
| Best four | 45.0% | 45.9% | 65.1% |
| Median clean time | 41.8 s | 41.6 s | 73.6 s |
| Not shown clean | 16 | 16 | 88 |
<!-- end shared -->

## Clean time

<!-- table clean -->
| Clean time from the release's start, one unit | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| Median | 42.7 s | 41.6 s | 75.6 s |
| 90th percentile | 224.4 s | 222.0 s | not shown clean |
| Not shown clean | 16 of 422 | 16 of 407 | 93 of 412 |
<!-- end clean -->

Where the spots not shown clean are:

<!-- table where -->
| Spots not shown clean, of the spots there | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| above the machines (y 2 m and up) | 1 of 204 | 1 of 199 | 22 of 199 |
| aisle, etch chamber to hood bench (x 5.6 to 6.4 m) | 0 of 36 | 0 of 33 | 0 of 33 |
| aisle, litho tool to etch chamber (x 4.5 to 5.0 m) | 0 of 18 | 0 of 18 | 20 of 20 |
| aisle, server rack to litho tool (x 2.3 to 3.2 m) | 0 of 37 | 0 of 37 | 35 of 40 |
| beside the door (x under 1.5 m) | 0 of 75 | 0 of 68 | 0 of 68 |
| gap behind the hood bench (x over 7.6 m, y under 0.9 m) | 10 of 10 | 10 of 10 | 10 of 10 |
| over the hood bench (y 0.9 to 2 m) | 5 of 42 | 5 of 42 | 6 of 42 |
<!-- end where -->

"Over the hood bench" takes in the spots beside the right wall at those heights too. The runs
stop at 600 s, so "not shown clean" means the run did not show the room clean and
staying clean for 60 s by then, not that it never clears. In the aisle by the rack the five spots
that do clear are all in its upper left part.

## What limits coverage

The most any set of sensors can detect, however many, with every rule, with each rule dropped
alone, and with none. "Places" are the recorded points the rules leave; in the failed room only
those the designed room has.

<!-- table limits -->
| The most any set of sensors detects | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| Under every rule | 73.0% (2,068 places) | 71.5% (1,901 places) | 76.5% (1,901 places) |
| Without "at least half a metre up" | 75.6% (2,764 places) | 74.2% (2,570 places) | 78.2% (2,570 places) |
| Without "no stand on a floor return" | 75.4% (3,972 places) | 77.9% (3,805 places) | 77.7% (3,805 places) |
| Without "nothing on the door" | 76.3% (2,196 places) | 76.4% (2,029 places) | 81.1% (2,029 places) |
| Without "out of gaps under half a metre" | 77.5% (2,486 places) | 76.2% (2,319 places) | 80.6% (2,319 places) |
| Without "no stand within a metre of the door" | 84.1% (2,572 places) | 82.6% (2,405 places) | 88.6% (2,405 places) |
| Without "nothing on a machine's vent" | 73.0% (2,068 places) | 71.5% (1,901 places) | 76.5% (1,901 places) |
| Under no rule | 97.2% (8,286 places) | 97.1% (8,092 places) | 97.3% (8,092 places) |
<!-- end limits -->

Sensors chosen one at a time with no rule applied:

<!-- table free -->
| Sensors chosen one at a time under no rule | Default room | With vents, as designed | After two failures |
| --- | --- | --- | --- |
| 1 | 17.5% | 17.7% | 29.9% |
| 2 | 32.5% | 31.4% | 56.6% |
| 4 | 59.2% | 56.3% | 78.9% |
| 8 | 87.9% | 88.5% | 96.6% |
| 12 | 96.4% | 96.6% | 97.3% |
| 16 | 97.2% | 97.1% | 97.3% |
<!-- end free -->

In every room the rule about standing near the door costs the most on its own, and no single rule
accounts for the gap between all the rules and none. Dropping the vent rule changes nothing: the
recorded points already keep the standoff from every opening in a machine's face, so the rule
guards against a change in the placement and removes no point today.

## The designed room's best four after the failures

<!-- table moved -->
| Layout, scored in the room after two failures | Share detected |
| --- | --- |
| Best four of the room as designed | 46.8% |
| Best four of the failed room | 65.5% |
| Configured four | 38.1% |
<!-- end moved -->

The layout keeps the share it had in the room as designed. Its two sensors in the aisle between the
rack and the litho tool, where the return is now blocked, are not in the failed room's own four:
those keep the two in the aisle by the hood bench and put the others at the rack's top edge and at
the bench's right edge.

## The predictions, scored

`probe124/predictions.md` was committed alone (`2a32865`) before the trials.

<!-- table predictions -->
| # | Quantity | Predicted, and its range | Measured | Verdict |
| --- | --- | --- | --- | --- |
| P1 | Best four's in-sample coverage, with vents, as designed | 44.0%, 40.0% to 49.0% | 45.9% | holds |
| P2 | Configured four's coverage, with vents, as designed | 20.0%, 16.0% to 25.0% | 20.1% | holds |
| P3 | Median clean time, with vents, as designed | 40.5 s, 38.0 s to 43.5 s | 41.6 s | holds |
| P4 | Spots not shown clean, with vents, as designed | 16, 12 to 24 | 16 | holds |
| P5 | Best four's in-sample coverage, after two failures | 66.0%, 58.0% to 73.0% | 65.5% | holds |
| P6 | Configured four's coverage, after two failures | 42.0%, 33.0% to 52.0% | 38.1% | holds |
| P7 | Median clean time, after two failures | 72.0 s, 55.0 s to 90.0 s | 75.6 s | holds |
| P8 | Spots not shown clean, after two failures | 90, 75 to 110 | 93 | holds |
<!-- end predictions -->

The mechanisms, against the records:

- P1 to P4 (as designed): as described. The spots not shown clean are the default room's, in the
  corner behind the bench and over it.
- P5 and P6 (coverage after the failures): half right. The dust does spread, but the text gave
  the configured four's gain to the sensors near the ceiling. One of the two gains and the other
  does not, and the largest gain is the sensor by the door, which the text did not name.
- P7 and P8 (clean time after the failures): the two aisles are the pockets described, though 55
  of their 60 spots and not all of about 70 are not shown clean. Beyond those
  and the default room's spots, the count is spots just above the litho tool and above the two
  aisles, which the text did not name.

The ranges were wide, and the strategy chat's estimates had been read before they were set, so
eight of eight is weak evidence for the estimate behind them.

## The site's data files

`python scripts/site_data.py` writes one script file a room to `results/site_data/`, in the fields
and packing the site's pages read; `--check` regenerates and compares. The files are not in git.

| File | Room | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `cr-data.js` | Default room | 1,183,690 | `301460b46a0f6195b6b81b1524c1451b9aec9905d9a2662368624e2f14e09ac8` |
| `crv-data.js` | With vents, as designed | 1,179,960 | `35db6cb0cee9aadd1116b8e315d9a88d864242a95a617477ee98d5f3ed3d0a81` |
| `crb-data.js` | After two failures | 1,216,595 | `5c6cc0ec958b7b05db95332de07d14467a2a5084edf7b4a5bc742e3163820b3f` |

The site's own `room.js` reads all three and computes the configured four's, the best four's and
the best eight's coverage in this report's tables, choosing the same eight positions. The default
room's file equals the site's present one in its spots, configured sensors, best positions, clean
times and first readings. It differs in four cells of `ok` (the four configured sensors,
which are not candidates), in the plume's 64 frames in place of 73, and in the absent `seen`.

One field of the site's present files is not written: `seen`, an all-cells estimate of how many
releases a position detects, which the page shows only where no point is recorded. No record holds
it. The page falls back to the recorded points without it.

## REQ-D04's candidate rule

Alex approved this sentence on 2026-12-30, and REQ-D04 now holds it:

> No layout is proposed with a sensor on a machine's vent: a point within the placement's standoff
> of an opening in a machine's face is not a candidate.

The rule is `on_machine_vents` in `src/decision_reference.py`. "The placement's standoff" is the
0.05 m the placement keeps from every opening; the site's estimate used 0.12 m. The default
room has no vent in a machine, and its usable places are the 2,068 they were.

## Checks

| Check | Result |
| --- | --- |
| Both flows stop by version 6 of the rule | yes, the flows table |
| The two rooms' configurations compared field by field | `tests/test_config.py`, `test_the_failed_room_is_the_vents_file_after_two_failures`, passes |
| The vent rule finds a point planted on a vent, and one exactly a standoff away | `tests/test_release_batch.py`, passes |
| The default room's usable places unchanged by the rule | 2,068 in the coverage table, as in prompt 122's record; the 2,072 of prompt 124's text was not reproduced |
| Predictions committed alone before the trials | `2a32865` |
| Tables and numbers regenerate | `tables124.py --check`, current |
| Site files regenerate, and read back to the records' values | `site_data.py --check`, current; `tests/test_site_data.py`, all three rooms |
| The earlier tables this branch's code reaches | `tables122.py --check` and `site_figures.py --check`, current |
| Tests collected, Windows | 4,307 on main, 4,356 here |
| Tests collected, Linux | 12,295 on main, 12,344 here |
| Suite on Windows (at `567f97a`) | 4,000 passed, 71 skipped, 1 failed; the failure (`test_the_headline_record`) was fixed in `c95b661` and its module rerun, all passed |
| Suite on Linux without the device's modules (at `1d18e2d`) | 10,296 passed, 169 skipped, 1 failed; the failure (the model's part list) was fixed in `91f560b` and its class rerun, all passed |
| The device's parity modules on Linux, `CFD_REQUIRE_CUDA=1` | 1,863 passed, 4 skipped (prompt 92's captures are not in the clone) |
| The model | 0 errors, 0 warnings; views and 26 diagrams current; the reconciliation passes |

`core/` is untouched. The full suites were not run again after the commits they name; the tests of
what the later commits touch were.

One earlier script does not run: `docs/reports/probe120/tables120.py --check` stops with a
`TypeError`, because `candidate_exclusions` has taken the door's clearance since prompt 121
(`62c89a7`) and the script does not pass it. It is so on main, and I left it.

## Decisions I made

1. The release spots (1.6, 2.0) and (2.1, 2.0) m are left out of both venting rooms' batches: they
   lie on the rack's fan discharge, where the batch refuses a release.
2. The vent rule keeps the placement's own 0.05 m, not the 0.12 m of the site's estimate.
3. The failed room is judged on the points both venting rooms record. The points it gains at the
   blocked returns are not offered.
4. Both batches ran on one day, the second overnight, and not one a night.
5. The headline script of prompt 122 states the rules as they stood then, so its record stays as
   it was.
6. The plume is packed on one scale in all three files, so the site can draw the rooms side by
   side.
7. `site_data.py` is not added to the model; it is listed below.

## Model feedback

Changed in the model on this branch, approved by Alex on 2026-12-30:

- REQ-D04's sentence on machines' vents, above. `VC-D04` already names the vent rule's tests.
- The part `site_figures` (`scripts/site_figures.py`), with its views.
- The visitor tests and the site figures' tests, named in the verification cases `VC-U01-T`,
  `VC-U01-P`, `VC-U02-T` and `VC-U03-T`.

For the strategy chat:

1. `scripts/site_data.py` is a new part that reads the release records, a run file and the
   placement. Its tests, `tests/test_site_data.py`, are named by no verification case.
2. Named by no verification case either: `tests/test_failed_room.py`, the shared reader's tests in
   `tests/test_site_figures.py`, the comparison of the two rooms' configurations in
   `tests/test_config.py`, and the batch specifications' test in `tests/test_release_batch.py`.
3. The page's data has two new fields: `meta.room.obstacles[].label` and `page.labels`.
4. The air change rate now leaves out air a machine returns to the room. The default room has none,
   so its rate is as it was.
5. The page's text on airflow says "the four floor returns", which is true of the default room only.
6. REQ-D08 stays open (Alex, 2026-12-30): it was written for a converted room, which waits for
   3D. The comparison here does not close it.
