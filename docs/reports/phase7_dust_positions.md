# Phase 7, step 2: the searched layout against releases it has not seen

**Date:** 2026-12-10 (the predictions, committed before any run); 2026-12-11 (the runs,
tables and figure)
**Prompt:** `docs/prompts/cc-prompt-110-dust-positions.md`
**Status:** measured. Every prediction holds. One plume leaves its tool by both sides, a
measured exception to the path table that changes no prediction. No layout is adopted here.

## The question

The searched layout (the product layout of `docs/reports/cumulative_build.md`, table L1,
as `configs/display/visualize.yaml` states it) detects all four release events. It was
chosen on those same four events, and one of them is a dust release at a single point on
the litho tool. Its score says how well the search fits the events it was given, not how
well the layout catches a release nobody told it about.

This pass runs the dust release at the nine positions Alex approved on 2026-11-15
(`docs/PROJECT_PLAN.md`, the deferred row "The dust release scored over several positions
per tool top") and scores the configured and the searched layouts on them, with the door,
the breach and the seal beside them.

- If the searched layout detects most of the new positions, it generalises.
- If it does not, the search places sensors well for the events it is given, and a layout
  is only as good as its list of events. The number of sensors needed to cover every plume
  is then the result worth showing.

## Predictions (orchestrator, 2026-12-10)

Recorded as given, before any run. They are made from the flow state already stored, not
from any new run: each release followed along the flow from the corners of its box, and
the distance at which a sensor still alarms read off the release already run at 3.8 (about
0.13 m from the plume's centre in the 0.1 um channel, about 0.2 m in the 5 um).

The mechanism: the air sweeps each tool top to the nearer edge and down the gap beside it,
so a release alarms only sensors standing in its own gap or upstream on its own sweep.

| Release | Path | Nearest searched sensor to the path | Nearest configured sensor to the path |
|---|---|---|---|
| 1.6, 2.1 (rack) | left over the rack, down at x 0.9 to 1.2 | 0.9 m | under 0.07 m (near_door) |
| 3.3 (litho) | left, down at x 2.8 to 3.0 | under 0.04 m | 0.6 m |
| 4.3 (litho) | right, down at x 4.5 to 4.7 | 0.6 m | 0.5 m |
| 5.1, 5.4 (etch) | right, down at x 5.6 to 5.9 | 1.4 m or more | 0.33 to 0.39 m (hood_entry) |
| 6.5 (bench) | left, down at x 6.2 to 6.3 | 2.8 m | 0.33 m or more (hood_entry) |
| 7.4 (bench) | right, into the hood's exhaust | 3.8 m | 1.2 m |

- (a) The searched layout detects the releases at 3.3 and 3.8, in all five channels, and
  none of the other seven in any channel: five of the twelve events with the door, the
  breach and the seal.
- (b) The configured layout detects both rack releases, 1.6 and 2.1, in all five channels,
  through near_door, and no other event in any channel: two of the twelve.
- (c) The best four sensors the greedy finds detect nine of the twelve events.
- (d) Seven is the fewest sensors at which the greedy detects all twelve, one for each
  separate plume region: the doorway's foot, the rack's left, the litho tool's left, its
  right, the etch chamber's right, the bench's left, the bench's right.
- (e) The orchestrator's backward maps (`results/orchestrator/phase7_survey/fp.c` and
  `fp.py`, their output `fp.npz`): from each sensor, walkers run backwards through the
  stored flow with the turbulent spreading, and the time they spend in each cell is that
  sensor's reading per unit of release there. Checked once on the release at 3.8, the only
  one run: 447 times the limit at the litho tool's east sensor where the run gives 426, and
  54 at its west sensor where it gives 46. Predicted, the 0.5 um channel over its limit
  while each release is on (0 means below 0.01):

  | Release | near_door | above_gap_1 | above_gap_2 | hood_entry | P1 | P2 | P3 | P4 |
  |---|---|---|---|---|---|---|---|---|
  | 1.6 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
  | 2.1 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
  | 3.3 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 |
  | 3.8 | 0 | 0 | 0 | 0 | 0 | 0 | 54 | 450 |
  | 4.3 to 7.4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

  Scored by T5: each run's highest reading per sensor while the release is on, against this
  table. It holds where every cell above 1 is within a factor of two of the run's and every
  0 stays below the limit. A cell that fails names where.

P1 to P4 are the searched layout's sensors in the order `configs/display/visualize.yaml`
lists them: door_low, door_high, litho_west, litho_east.

If (a) holds and (b) fails, the alarm distance was read too generously; if (a) fails by
detecting more, the plumes are wider than the one at 3.8 and the mechanism above is
incomplete.

## The answer

The searched layout does not generalise. Of the nine release positions it detects the two
on the litho tool's left half, the one it was chosen on and its neighbour, and none of the
other seven in any channel. The configured layout detects the two on the server rack and
nothing else. Each layout catches the plumes that pass its own sensors, and the plumes of
these releases are narrow and separate (figure below): a release alarms the sensors in its
own gap or on its own sweep across the tool top, and no others.

So the page should say what is true: the search places sensors well for the events it is
given, and a layout is only as good as its list of events. The result worth showing is the
count. The mean rule's greedy search needs seven sensors to detect all twelve events, one
for each separate plume region (T3); with four it detects nine. Seven is what the greedy
found, so the fewest that would do could be smaller, not larger.

## The predictions, scored

All five hold: table S of `docs/reports/probe110/tables110.md`, scored from T1, T3 and T5.
Since (a) and (b) both hold, neither failure the prompt anticipated occurred: the alarm
distance read off the release at 3.8 was not too generous, and the plumes are no wider than
the one at 3.8. Prediction (e), the orchestrator's backward maps, holds at every one of the
72 sensor and release cells; the largest miss inside its factor of two is the release at
2.1 m at near_door, named in table S. The maps are the method a later build rests on
(`docs/PROJECT_PLAN.md`, "The decision tools in 2D"), and this is their first test on
releases they were not checked on.

## The runs

Nine copies of `configs/scenario_equipment_dust.yaml`, written by
`docs/reports/probe110/configs110.py` to `results/builder110/configs/`, each with the
source's box, the event's name (`dust_x<cm>_y<cm>`) and the base path changed, and
`solver.backend: cuda`, which the runner reads from the file as prompt 108's run of record
did. Each box is 0.1 by 0.1 m on cell faces of 320x120, checked by the script. They were run
by `docs/reports/probe110/runs110.py` through `scripts/run_scenario.py` on the device, one
at a time and alone on it (Alex ended a local model server that held it first), each with
`--flows-from results/builder108/runs/cuda/dust_320x120.h5`. Every run ended with status 0
on its first attempt; none died with error 719. Each run's record is
`results/builder110/runs/<name>.json`.

**The control.** The release at 3.8 m ran first. Its file equals the file of record in
every field, budget, sensor reading and arrival map (table C1). Four items differ, all
because the event was renamed: the stored scenario file, its two hashes, and the event's
name in the arrival record.

**The run script stopped after the control.** Its first list of the differences allowed
named the stored scenario file and the event's name but not the scenario file's two hashes
(`config@sha256`, `config@restart_sha256`), which change with any change to the file. So
the comparison reported the hashes as unexpected and the script stopped before the other
eight runs, as it was written to. Every dataset was equal. The hashes were added to the list
(commit `fix: allow the control's config hashes in prompt 110's run script`), the
comparison passed, and the other eight ran.

## The tables

Generated from the run files by `docs/reports/probe110/tables110.py`, in
`docs/reports/probe110/tables110.md`; `--check` regenerates them and fails on any change.
Every score and search is `src/placement.py`'s.

- **C1.** The control against the file of record, byte for byte.
- **T1.** Per event and layout, each channel's first alarm, and each layout's score over
  the 60 units (12 events, 5 channels).
- **T2.** The candidates as the product file's placement section sets them, over all twelve
  scenarios' configurations (each source's box excluded). Every unit is reached by some
  candidate.
- **T3.** `search` under the mean rule for 1 to 8 sensors: the cells, the events detected,
  the worst and the mean first alarm.
- **T4.** The distance from each layout's nearest sensor to each event's plume, the cells
  whose 0.5 um channel ever reaches its limit.
- **T5.** Per release and sensor, the run's highest 0.5 um reading over its limit while the
  release is on, beside prediction (e)'s, each cell's verdict. The readings are the stored
  frames' at each sensor's cell, for the configured and the searched sensors alike.
- **T6.** Each release's path at half its tool's height, beside the prompt's path table.
- **T7.** The release at 5.1 m: where the air divides on the etch chamber's top, the
  spreading over the box, and the branch down the chamber's left side.
- **S.** The predictions scored.

**The check shown to fail.** `docs/reports/probe110/plants110.py` runs `--check` three
times: on the files as they are (passes), with the searched layout's litho_east sensor
moved ten cells in a copy of the settings (fails), and with the release at 1.6 m's file
handed in under the name of the release at 2.1 m (fails: the script refuses a file whose
stored scenario is not the one its name says). The outcome is in
`results/builder110/plants/plants.txt`.

## A measured exception to the path table: the release at 5.1 m

The path table has the release at 5.1 m leaving the etch chamber's top to the right and
coming down at x 5.6 to 5.9. Most of it does. A thin branch also comes down the chamber's
left side, in the gap toward the litho tool, from the top to the floor (T6, T7). It is weak
beside the right-hand branch and no sensor of either layout reads it, so no prediction and
no detection changes. The release at 5.4 m has no such branch.

The mechanism (Alex, 2026-12-11), checked on the stored flow (T7): the air divides on the
etch chamber's top at the release box's left edge: in the two rows just above the top the
stored `u_faces` change sign between the faces at x 5.075 and 5.100 m, across the cell just
left of the edge, and in the next two rows one cell further left. The mean flow carries the whole release to the
right of that line. Turbulent spreading, with the eddy diffusivity over the box T7 gives
(about 4 cm in a second), carries a small share across it, and that share follows the air
down the left side. The path table followed the mean flow alone, so it could not show the
branch. Prediction (e)'s backward maps include the spreading, and they held.

## The figure

![The room, each release's 0.5 um plume and the two layouts](phase7_dust_positions.png)

`docs/reports/phase7_dust_positions.png`, drawn by `tables110.py --write`: the room, the
outline of each release's plume in the 0.5 um channel (the cells whose channel ever reaches
its limit), a hue per tool and a line style per position on it, and the two layouts'
markers in `scripts/visualize.py`'s style (circles the configured, squares the searched).
Looked at: each plume leaves its own source (every source cell is in its own plume, T4) and
passes through no solid; the outlines that run along a tool's face are the plume's edge
against the solid, which no plume enters.

## What this does and does not say

- The flow is a 2D slice. A release in a slice is a line source across the room's depth,
  and the air cannot pass around a tool, only over it. The plumes' narrowness and
  separation may not survive in 3D, which is where this question is better asked
  (`docs/PROJECT_PLAN.md`, "The decision tools in 3D").
- Each release is an assumed equal emission for 30 s at one point: the same rate for every
  size class, from a 0.1 m square just above a tool top. No tool's emission was measured.
  Nine positions sample where a release could be; they do not cover the tools' tops.
- The counts of T3 are what the mean rule's greedy search found over these twelve events,
  not a proof of the fewest. They depend on the events listed: a list of other releases
  would give other cells and possibly another count.
- No layout is adopted here. The layout and the count are Alex's.

## Checks

- The predictions committed before any run: `git log` shows them committed alone
  (`docs: commit prompt 110's predictions before the runs`) before the run scripts.
- Nothing under `src/`, `core/`, `configs/` or `scripts/` changed: `git diff --stat
  origin/main` lists only `docs/` files.
- The suite's collected count is unchanged from `origin/main`: 3,573 on Windows, with no
  file under `tests/`, `src/` or `pyproject.toml` changed. `ruff format --check .` and `ruff
  check .` are clean.
