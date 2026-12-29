# Phase 7: the site's assets, and the decision page for a first-time visitor

Prompt 123, 2026-12-28, branch `feature/site-assets` off main at `481496e`. No solver, scenario,
record or computed answer changes: nothing under `core/` or `src/` is touched, and `decision.js`
and `decision_reference.py` compute what they did.

## What was built

| Commit | What |
|---|---|
| `d315412` | The wording: "simulated releases" in the requirements, the page and round 3's tables |
| `8a29e05` | The decision page laid out for someone who has never seen the project |
| `ef998b1` | The renderer: the best four beside the original four, plain words on every frame |
| `e7f2c54` | `scripts/site_figures.py` and `probe123/site_figures.json` |
| `bd48cbc` | The page tests' identifier check, tightened after a planted defect passed it |

## The page

The order is the prompt's: title, one sentence and the link back; the two placement answers, their
map, and beside it the buttons, the sensor count, every setting's value now and default, and three
short limits; tracing; clean time; the settings with their sources; the scope and limits in full;
and one closed block of technical details, the only place that names a file, a check, a record or
a spot by its configured name. The link's address is `page.back_link` in
`configs/decision/page.yaml`.

- **REQ-U02 and the order do not conflict.** The strip beside the map gives every setting's value
  and default; the table lower down gives each one's source. Both are open at load.
- **Light and dark** follow the reader's setting, with the website's two themes' colours. The maps
  redraw when the setting changes.
- **At the defaults** the page gives round 3's numbers: 46.9% and 20.4%, 336 of 422 unseen, 42.7 s
  and 224.4 s for half and nine in ten of the spots, 16 not shown clean.

Pictures from the installed Microsoft Edge, run from the command line on the file's path
(`probe123/shots123.py`), and what it measured (`probe123/page_layout.json`):

| Window | Light | Dark | Answers and map end at (px) | Page wider than the window |
|---|---|---|---|---|
| 1280 x 900 | [picture](probe123/page_1280x900_light.png) | [picture](probe123/page_1280x900_dark.png) | 222 and 564 | no |
| 390 x 844 | [picture](probe123/page_390x844_light.png) | [picture](probe123/page_390x844_dark.png) | 382 and 551 | no |

The strip and the short limits are above the fold too at 1280 x 900 (they end at 645 and 789 px).

## The videos

Drawn from the five 320x120 runs in `results/builder121/runs/`. Each file was checked first: made
at `a88d47a`, every flow stopped by rule version 6, every frame, class field, budget and arrival
map present.

What each layout does, at the class limit on the 0.5 um channel
(`python scripts/visualize.py table --check docs/reports/phase7_site_assets.md`, under WSL2):

<!-- visualize table begin -->
| Scenario | Layout | First sensor lit | Stored frames each sensor is lit | Of | Last lit frame (s) |
|---|---|---|---|---|---|
| door | Original four | never | 0, 0, 0, 0 | 167 | none |
| door | Best four | never | 0, 0, 0, 0 | 167 | none |
| dust | Original four | never | 0, 0, 0, 0 | 333 | none |
| dust | Best four | 4.04 s after onset, the sensor at x = 3.19 m | 0, 164, 0, 0 | 333 | 73.19 |
| breach | Original four | never | 0, 0, 0, 0 | 333 | none |
| breach | Best four | 4.46 s after onset, the sensor at x = 3.19 m | 0, 263, 0, 0 | 333 | 109.43 |
| seal | Original four | never | 0, 0, 0, 0 | 336 | none |
| seal | Best four | never | 0, 0, 0, 0 | 336 | none |
| clean | Original four | lit at the start | 84, 4, 5, 10 | 664 | 30.08 |
| clean | Best four | lit at the start | 163, 110, 62, 48 | 664 | 58.70 |

| Scenario | Deposited share, 0.1 um | Deposited share, 5 um |
|---|---|---|
| door | 2.474e-5 | 3.404e-3 |
| dust | 2.133e-4 | 2.784e-2 |
| breach | 8.189e-5 | 4.247e-3 |
| seal | 1.246e-4 | 1.666e-2 |
| clean | 7.881e-5 | 4.096e-3 |
<!-- visualize table end -->

- The dust release is as the prompt expected: no original sensor lights, and the best four's
  second lights 4.04 s after the onset.
- **Neither layout sees the open door or the leaking seal** at the class limit: both plumes end
  at the first floor return. The original four miss the breached panel as well.
- In the clean-out the best four stay lit longer because they stand low against the equipment,
  where the air clears last. Neither layout sees the last pockets: the air at the hood bench's far
  side is still above the limit at 240 s (2.1% of the room's air), with every sensor dark.
- The best four were chosen for small releases in normal operation at the noise floor, not for
  these events at the class limit, and every frame says so.

The files are in `results/site_assets/`, not committed. A still is the video's poster.

| File | Length | Bytes | SHA-256 |
|---|---|---|---|
| `videos/door.mp4` | 1041 frames, 17.4 s | 1,963,596 | `b104ad9639acf104f089e120a9eaebd4891625bd57c280d3f5b77c5dfa3f88d7` |
| `stills/door.png` | - | 197,158 | `08a96d010917ae12c7b9afe3a3628b6d739d19be03cd972de9c37598dc80ccae` |
| `videos/dust.mp4` | 1121 frames, 18.7 s | 2,787,426 | `223663788096a7ca7ecfdccd55d3ad5d8377e101e8c54d1a8cfa4b1ca96f3c80` |
| `stills/dust.png` | - | 216,686 | `27191f9eb45018f29ec759f678752828d4dde1ed5a810923be5129645667d3f4` |
| `videos/breach.mp4` | 1121 frames, 18.7 s | 2,881,341 | `569b32694a666d15b77b2db6806d3f4b9db98f23351bffc32cf4992540bf24e4` |
| `stills/breach.png` | - | 225,585 | `533aed69126edd4bbadf62c50bb9bafe86dc16da600338c960427c604be9fb33` |
| `videos/seal.mp4` | 1121 frames, 18.7 s | 2,734,411 | `87de5acf35cdf4f7870c1a3fcdb4423191b9414a9629e75b36cd5aeba84b9cf5` |
| `stills/seal.png` | - | 210,859 | `af084eb97122d24b05b9c6b6fd5bac1022dbc87b01e8cd707d42c8808c9b1fe3` |
| `videos/clean.mp4` | 1201 frames, 20.0 s | 3,247,237 | `988766fa418da99b2533d4028591ff2a83731811f0237315851c21011de9b6f9` |
| `stills/clean.png` | - | 199,856 | `89bd816ddb97ab81a1104229b912f6a7bb5ae66a4b8d258501b33f9322cfe420` |

**What I saw.** I decoded six frames of every video, from the first to the last, with the pinned
ffmpeg: H.264, yuv420p, 1280 x 720.

- *Door*: a dark wedge from the door's lower half, gone below the limit by 60 s; no sensor lights.
- *Dust*: the plume runs over the lithography tool's left edge and down its side, across the best
  four's second square, which turns blue; it is hollow again by 92 s.
- *Breach*: the plume falls from the panel and splits round the lithography tool between the two
  upper original sensors, which stay hollow; the second square is blue until 109 s.
- *Seal*: a thin layer along the floor by the door; no sensor lights.
- *Clean-out*: every sensor blue at the start; pockets last at the door wall and past the hood
  bench.
- In all five the labels are whole, no two overlap at the top or the bottom, and none of the frames I
  looked at shows an underscore, a file or a unit's code; a test holds every word drawn to that.

## The figures

`docs/reports/probe123/site_figures.json`, from `results/decision/release_records_122.h5` and the
dust run's product flow. Against the values the strategy chat computed apart:

| Quantity | Expected | Here |
|---|---|---|
| Share detected in sample, 4, 8, 12 sensors | 46.9, 65.9, 73.0% | 46.9, 65.9, 73.0% |
| Gain after 12 sensors | none | none, to 16; 73.0% is the most any permitted set reaches |
| Detections by one sensor alone | 197 of 197, 249 of 276, 243 of 307 | the same |
| Median matching spots | 59, 47, 22 | the same |
| The example (3.05 m, 1.65 m) | 59 spots, 2.97 m | the same |

New here, and worth a figure:

| Sensors | In sample | Held out: mean (sd; range) | Median spread of the matching spots |
|---|---|---|---|
| 4 | 46.9% | 45.7% (4.7%; 34.5% to 61.2%) | 2.97 m |
| 8 | 65.9% | 62.7% (4.7%; 50.0% to 72.9%) | 2.63 m |
| 12 | 73.0% | 71.6% (5.0%; 58.3% to 82.4%) | 2.43 m |

The 4-sensor row is table T4b's. The convergence data are the residual at 5,716 outer iterations
and the five values the rule read at its stop, each beside its limit; the eddy viscosity's error
(9.7e-7 against 1e-6) was the closest to its limit.

## Checks

| Check | Result |
|---|---|
| Windows, the whole suite, round 3's records in place | 4,230 passed, 89 skipped, none failed |
| Linux, as CI's test job runs (no compiled core, no records, no SysML environment) | 4,216 passed, 103 skipped, none failed |
| Linux, CI's core job (parity on the CPU core; the device's tests skip) | 6,101 passed, 28 skipped, none failed |
| Node parity of the page's arithmetic with the reference | in both suites, green |
| Model `validate` | 9 files, 0 errors, 0 warnings |
| `views --check` | current |
| `reconcile` against the five result files above | passes; REQ-D08 stays unverified, waiting on a second room, as before |
| `ruff format --check`, `ruff check`, `tests/test_ci_workflow.py` | clean, clean, 7 passed |
| `site_figures.py --check`; `visualize.py table --check` on this file | current; matches |

Both platforms' suites started before one amendment to the figures' commit: the default records
file of `site_figures.py`, and the test of it. `tests/test_site_figures.py` ran again at the head:
12 passed on Windows; 11 passed on Linux, one skipped for want of the records.

| Tests collected | At `481496e` | At `e7f2c54` |
|---|---|---|
| Windows | 4,262 | 4,307 |
| Linux, compiled core present | 10,383 | 10,428 |

Every new test was shown failing on a defect planted in a copy of the tree, and passing without
it. The defects, by the test that caught them:

| Test | Planted defects it caught |
|---|---|
| `TestAVisitorsPage`, the order | the technical block before the settings; the strip after tracing |
| the link back | its address written in the script |
| the link refused | any text taken as a link; a missing link let through |
| the strip and the limits at load | the limits hidden; the scope list collapsed; one limit dropped |
| the strip follows a change | the default shown for the value; the default dropped |
| the technical details | the flow's hash cut short; the sensors' names left out |
| every kind of identifier | units not looked for; the records' names not looked for |
| the check of every shown text (`drive`) | the technical block open; a check named in the limits; a spot's configured name in the clean time |
| the dark colours | the reader's setting read once |
| the fingertip | a finger's reach as a mouse's; a mouse's as a finger's |
| `TestTheWording` and the weighted sentence | "likely" in the page; "likely" in the model; the weights unsaid |
| `test_visualize.py`, frames against arrival maps | the comparison removed |
| a name with no words | the refusal removed |
| the first sensor lit | always the layout's first |
| the table's rows | one layout's counts in both rows |
| words round the room | the axis label back under the note |
| every word on a frame | a layout's key; an obstacle's configured name; "um" on the scale |
| the limit, the status and the settings | the limit a literal; the old status; a sensor 25 mm off |
| `test_site_figures.py`, held-out share | scored on the training spots; the search shown every spot |
| tracing, example, stop | any detection counted as one alone; the nearest spot however far; an imbalance not over the flow |
| the check | a file that differs passed |
| the committed values | a count, a held-out share, a spot of a list, a clean time and a residual each changed |
| the defaults | the older batch as the default |
| the same bytes | eleven sensors listed for twelve |

Two tests missed their defect at first and were tightened: the overlap test, because the axis
label moves only when the figure is drawn (it draws it now), and the control on the identifiers,
because a spot's name also reads as a configuration key (it asks for the right kind now, in a
commit of its own; the page's 19 affected tests ran again and pass).

## Decisions I made

1. The page follows the reader's system setting for light and dark, not the website's own toggle:
   a page opened by double-click cannot read the site's stored choice.
2. Each answer is one sentence, above its map; the second copy round 1 of the page kept at the top
   is gone.
3. A touch within 16 px of a placed sensor removes it (6 px for a mouse), so a finger can take one
   away without adding its neighbour.
4. The settings table says "fixed" and why, in words, where it named a configuration file; the
   file names moved to the technical details.
5. The scope list names no authors: "a published model"; the technical details name Lai and
   Nazaroff.
6. A frame's words come from a `labels` section in `configs/display/visualize.yaml`. A run naming
   something with no label is refused, so no identifier can reach a frame.
7. The renderer refuses a stored frame that lights a sensor before the arrival map does. Three
   existing tests' made-up runs did just that; I gave their maps times that agree.
8. The scenario table dropped "worst first alarm over every event and channel", the criterion the
   old searched layout was chosen by. The report of prompt 109 keeps its own table, and its
   `--check` no longer applies: the renderer reads other runs now.
9. The videos' note about the best four replaces the two notes about the searched layout.

## Model feedback

1. REQ-V03's layouts are "configured" and "searched" in the model, "Original four" and "Best four"
   on the frame. `VC-V01` to `VC-V03` cite `phase7_visualize.md`; the site's videos are this
   report's.
2. The new test classes are named by no verification case: `TestAVisitorsPage` and `TestTheWording`
   (`tests/test_decision_page.py`), and `tests/test_site_figures.py`. REQ-U01 to REQ-U03 are their
   natural parents.
3. No requirement says what a first-time visitor must find without scrolling, that the page fits a
   phone, or that no identifier shows outside the technical details. A test holds the last; the
   first two rest on the measurement in Edge above, which CI does not make.
4. `scripts/site_figures.py` is not in the model: a module that reads the release record and a run
   file's convergence record (REQ-V04's first reader).
5. The page data's `meta.page.back_link` is a new field of the page's data contract.
