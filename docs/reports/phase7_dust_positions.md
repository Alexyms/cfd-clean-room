# Phase 7, step 2: the searched layout against releases it has not seen

**Date:** 2026-12-10
**Prompt:** `docs/prompts/cc-prompt-110-dust-positions.md`
**Status:** predictions committed before any run; the runs, tables and scoring follow.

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
