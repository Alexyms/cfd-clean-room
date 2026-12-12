# Phase 7, step 3: the decision tools in 2D, part 1: the release batch and its reference

**Date:** 2026-12-11
**Prompt:** `docs/prompts/cc-prompt-112-decision-batch.md`, branch `phase7/decision-batch`
**Status:** built; the predictions committed before the gate's product runs. The product
batch is Alex's to run overnight; prompt 113 builds the page against the record this step
puts in the model.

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
