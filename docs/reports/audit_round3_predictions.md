# Audit round 3: predictions, before any run of record

**Date:** 2026-12-20
**Prompt:** `docs/prompts/cc-prompt-122-audit-decisions.md`, section 1
**Committed alone,** before the two-spot trial and the batch. Frozen from this commit on.

## The baseline

Round 1's interim figures (`docs/reports/audit_round1.md`, T5) are the baseline the prompt names:
the best four 46.9% against the configured four's 20.4%, on prompt 113's records (the batch of
`ee6f8e8`: rule version 5's flow, the 1 mm deposition film, a frame every 500 steps, about
1.81 s). The same records under this round's candidate rules (rounds 1 and 2, the door's
clearance included) and this round's script (`docs/reports/probe122/headline122.py`) give the
rest of the baseline, `docs/reports/probe122/records/headline_base.json`:

| Quantity, default floor, one unit, 0.5 um channel | Baseline |
|---|---|
| Usable candidates | 2,068 |
| Best four, in sample | 46.9%, four stands at 0.51 m |
| Configured four | 20.4% |
| Best four, 5-fold cross-validation, 20 repeats | 45.7% (sd 4.7% over the 100 folds) |
| Clean time at one unit: median, 90th percentile | 43.7 s, 229.4 s |
| Spots not shown clean at one unit | 19 of 422 |
| Backtracking on the best four: matching spots, median (range) | 59 (47 to 69) |
| Detections made by one sensor alone | 195 of 195 |

## What changes between the baseline and this round's batch

Two things, each with a direction of its own:

1. **The physics of round 2** (`docs/reports/audit_round2.md`): the wall cells at the virtual
   distance and their quadratic production, the held cell's linearised k sink, Lai and
   Nazaroff's deposition, buoyancy and settling through the openings, rule version 6. Round 2
   measured the product room's bulk speeds moving by 0.15% at most, the configured sensors'
   detections unchanged, the room's clean times 0.5 to 2.6% shorter and wall deposition 4 to
   19 times larger, still a small share of the particles (the 0.5 um class leaves through the
   openings at 99.96%).
2. **A frame every 100 steps,** about 0.36 s instead of 1.81 s. The new frames are a superset
   of the old ones (500 is a multiple of 100, and each run starts at the same step), so on the
   same physics a point's peak can only rise and its first reach of a level only come sooner.
   A clean time is the first frame after the last one dirty: with frames 1.81 s apart it lies
   0 to 1.81 s after the true last crossing, with frames 0.36 s apart 0 to 0.36 s after, so a
   clean time shortens by about 0.7 s on average from the frames alone.

## The predictions

Each with its range, its mechanism, and what each outcome would mean. A miss beyond the range
on any of P1 to P7 is a stop of the prompt.

**P1. The best four, in sample: 44 to 50%, again four stands at about 0.5 m above the floor's
streams between the tools.** Mechanism: placement rests on which streams carry a release past a
point. Round 2 moved the bulk speeds by 0.15% at most, so the streams are where they were; the
finer frames can only add detections, and only at points whose peak passes the floor between two
old frames, which for a stand in a steady stream during the 30 s release is rare. Below 44% the
round-2 flow moves the streams more than its bulk speeds say; above 50% the old frames missed
many short passages, and the batch's earlier records understated coverage.

**P2. The configured four: 18 to 23%.** Same mechanism; the configured sensors sit in four
streams (two above the gaps beside the litho tool, the door, the hood's entry). A value outside
says the same as P1's.

**P3. The best four, cross-validated: 43 to 48%, between 0.5 and 2.5 points below its in-sample
share, and above the configured four's on the same folds in every fold.** Mechanism: the
baseline's optimism is 1.2 points, small because the candidates along a stream are many and
interchangeable, so a layout chosen on four fifths of the spots finds the same streams. The new
records change neither. A gap above 2.5 points says the layout fits individual spots, not
streams; a cross-validated share at or below the configured four's is a stop of the prompt.

**P4. The median clean time at one unit: 40.5 to 43.5 s.** Mechanism: 0.7 s on average from the
frames, and 0.5 to 2.6% shorter from round 2's physics (0.2 to 1.1 s at the baseline's 43.7 s),
so 41.9 to 42.8 s at the centre of the two. Outside the range, the physics moved the median clean
time more than it moved the five scenarios' room clean times in round 2.

**P5. The 90th percentile clean time at one unit: 195 to 235 s.** Mechanism: the tail is the
releases that reach the pocket above the hood bench by the right wall (prompt 112's (c); the
baseline's spots not shown clean lie at x 6.6 to 7.9 m), which empties by turbulent mixing with
the main flow. Round 2 raised k and nu_t in the wall cells below y*_0 by 1.26 and 1.61 times, and
the pocket's air is bounded by walls on two sides and the bench below, so it mixes out somewhat
faster: the tail shortens by up to 15%, the frames' 0.7 s being nothing here. Above 235 s the
round-2 wall terms slowed the pocket; below 195 s they changed its exchange more than the rise in
wall nu_t suggests.

**P6. Spots not shown clean at one unit: 14 to 22 of 422.** Mechanism: P5's, at the cap: a spot
is censored when its run does not hold clean for 60 s before 600 s, which only the pocket's
releases fail to do; a faster pocket clears a few of them. A count outside the range says the
pocket's exchange changed more than P5 allows.

**P7. Backtracking on the best four: a median of 50 to 68 matching spots, with one sensor alone
in at least 95% of detections.** Mechanism: with greedy coverage each sensor watches its own
stream, so a release is seen by one sensor, and then every spot whose plume reaches that sensor
within the 60 s tolerance, and that the silent three would not have seen sooner than 60 s after
it, fits. Neither mechanism of the change moves that set: the frames resolve times far finer
than 60 s, and round 2 left the streams in place. A median outside the range, or more than one
sensor in over 5% of detections, says the best four now overlap in the streams they watch.

**P8. The time-step study (section 3): on the chosen release, each detecting sensor's first reach
of the floor within 0.36 s (one frame at CFL 0.4) between CFL 0.4, 0.2 and 0.1; the peak times
within 0.36 s; the room's clean time within 0.36 s.** Mechanism: round 2's study at the same three
Courant numbers moved the dust release's peak times by 0.11 s at most and the room's clean time
by 0.18 s, under a frame of 0.36 s; the transport is first order in time by its splitting, and
halving the step twice moves a front that crosses a sensor at about the bulk speed by less than a
frame. A spread above one frame at CFL 0.4 against 0.1 is a stop of the prompt: the step, not the
frame, would then set the times' resolution.

**P9 (not a headline). The batch's wall time: 7 to 11 hours on the Windows clock for 422 spots.**
Mechanism: prompt 112's batch took about 7.7 hours at a frame every 500 steps; five times the
frames write five times the fields (about 1.5 MB each on 320x120) and read them back after each
segment, a few seconds a spot; round 2's flow stops at 5,716 outer iterations, not solved again in
the batch. Above 11 hours the frames cost more than their bytes, the device's downloads perhaps;
below 7 the batch's earlier hours went to something this round removed.
