# What fixes the hood bench's pocket

Prompt 128, branch `feature/bench-fix` off main at `66ef120`. As designed, a gap of 0.4 m between the
hood bench and the wall holds nearly still air: what falls in at its top has no way out, and dust
released in or near it can stay for minutes. This asks which change to the room clears the pocket, by
the quick estimate, and tests the cheapest by full simulation. It also scores the layout chosen for
planned failures on releases kept out of its choice. No solver, no scenario's physics, no
configuration and no existing record changes.

Every table is written by `docs/reports/probe128/tables128.py` from `probe128/bench_fix.json` and
`probe128/held_out.json`; `--check` regenerates the first from the local results. Times are from the
release's start, for one unit of release. "Never clean" and "not shown clean" mean that the run or the
estimate ended, at about 600 s, before the room was clean and had stayed clean for 60 s.

What the records say:

- **Raising the bench 20 cm clears the pocket, in this 2D slice.** By full simulation, none of the 13
  spots that were never shown clean and that the bench does not cover is left. The slowest spot near
  the bench, below 2 m, clears in 73 s.
- **It moves no comparable problem elsewhere, on what was run.** The air over the bench now turns down
  into the gap, so spots above and beside it clear up to 38 s later than before, all of them within
  70 s. The slow spots under the ceiling by the two side walls and on the left side of the room are
  still slow: the bench does not cause them, and raising it does little for them.
- **Every change tried clears the pocket by the estimate**, so the choice can rest on what each costs.
  A floor vent leaves about half as many spots over 120 s as the other fixes do, but the wider one
  slows the corner by the left wall.
- **The estimate's word on the raised bench held**: 45 of its 52 calls were right, and it missed no late
  spot among the 83.
- **The layout chosen for planned failures keeps its lead on releases it was not chosen on.** After the
  two failures four sensors detect 59.2% of them, against 41.8% for four chosen for normal running. In
  normal running the two are about level, 41.6% and 40.8%.
- All seven predictions of the full runs hold, and 13 of the 16 of the held-out shares.

## Six changes, by the quick estimate

Each room is `configs/clean_room_vents.yaml` with one change (`probe128/changes.yaml`), its flow
solved on 320x120 and stopped by the stopping rule. The estimate is the one `planned_failures.md`
holds to the full batches: it reads the designed room's 16 spots not shown clean as 18. Counts are
over the designed room's 407 release spots, less those a moved bench covers, and each row gives the
designed room on the same spots first, so that a fix gains nothing by losing its worst spots.

<!-- table changes -->
| Room (every figure but the iterations an estimate) | Iterations to the stop | Spots | Never clean | Over 120 s | Median clean time | Spots over 20 s slower | Planned four, scored on the releases it was chosen on | Normal four, scored on the releases it was chosen on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| As designed |  | 407 | 18 | 69 | 42.0 s |  | 41.5% | 44.0% |
| Bench raised 20 cm | 6,860 | 399 | 15 to 0 | 64 to 41 | 41.0 to 44.5 s | 11 | 41.1% to 43.9% | 43.6% to 46.4% |
| Bench raised 10 cm | 6,864 | 405 | 17 to 0 | 68 to 41 | 42.0 to 44.5 s | 9 | 41.5% to 44.0% | 44.0% to 46.4% |
| Bench opened 20 cm underneath, its top where it was | 6,864 | 407 | 18 to 0 | 69 to 41 | 42.0 to 45.5 s | 7 | 41.5% to 39.6% | 44.0% to 42.0% |
| Bench against the wall | 6,868 | 397 | 8 to 0 | 59 to 41 | 40.5 to 39.5 s | 0 | 40.1% to 39.0% | 42.6% to 41.6% |
| Floor vent of 10 cm in the gap | 5,556 | 407 | 18 to 0 | 69 to 23 | 42.0 to 44.5 s | 6 | 41.5% to 38.8% | 44.0% to 42.3% |
| Floor vent of 30 cm in the gap | 4,103 | 407 | 18 to 0 | 69 to 25 | 42.0 to 44.5 s | 7 | 41.5% to 40.0% | 44.0% to 41.5% |
<!-- end changes -->

The counts are the ones the strategy chat's pilot gave, all six. Each layout's share is read on the
spots it was chosen on, by the estimate, which reads a share about two points low; it is here to show
that a fix does not blind the layout, not as coverage to quote. The shares on releases kept out of the
choice are in the last section.

A fix can move a problem. These are the spots each change makes more than 20 s slower:

<!-- table slower -->
| Change | Spot, m | Estimate as designed | Estimate with the change |
| --- | --- | --- | --- |
| Bench raised 20 cm | (7.6, 1) | 33.5 s | 76.0 s |
| Bench raised 20 cm | (7.8, 1) | 32.0 s | 61.5 s |
| Bench raised 20 cm | (6.6, 1.2) | 46.0 s | 72.0 s |
| Bench raised 20 cm | (7.2, 1.2) | 35.5 s | 65.5 s |
| Bench raised 20 cm | (7.4, 1.2) | 34.5 s | 61.0 s |
| Bench raised 20 cm | (6.6, 1.4) | 46.0 s | 72.0 s |
| Bench raised 20 cm | (7, 1.4) | 37.5 s | 58.5 s |
| Bench raised 20 cm | (6.6, 1.6) | 47.0 s | 74.0 s |
| Bench raised 20 cm | (6.4, 2.2) | 46.0 s | 72.0 s |
| Bench raised 20 cm | (6.2, 2.6) | 43.5 s | 64.0 s |
| Bench raised 20 cm | (6.2, 2.8) | 45.5 s | 69.0 s |
| Bench raised 10 cm | (6.6, 1) | 46.5 s | 70.0 s |
| Bench raised 10 cm | (7.6, 1) | 33.5 s | 86.0 s |
| Bench raised 10 cm | (6.6, 1.2) | 46.0 s | 72.0 s |
| Bench raised 10 cm | (7.2, 1.2) | 35.5 s | 66.5 s |
| Bench raised 10 cm | (6.6, 1.4) | 46.0 s | 78.0 s |
| Bench raised 10 cm | (7, 1.4) | 37.5 s | 60.0 s |
| Bench raised 10 cm | (6.6, 1.6) | 47.0 s | 88.0 s |
| Bench raised 10 cm | (6.4, 2.2) | 46.0 s | 78.0 s |
| Bench raised 10 cm | (6.2, 2.8) | 45.5 s | 69.0 s |
| Bench opened 20 cm underneath, its top where it was | (7.6, 1) | 33.5 s | 54.5 s |
| Bench opened 20 cm underneath, its top where it was | (6.6, 1.2) | 46.0 s | 66.5 s |
| Bench opened 20 cm underneath, its top where it was | (6.6, 1.4) | 46.0 s | 67.5 s |
| Bench opened 20 cm underneath, its top where it was | (6.4, 2) | 43.0 s | 64.5 s |
| Bench opened 20 cm underneath, its top where it was | (6.4, 2.2) | 46.0 s | 68.0 s |
| Bench opened 20 cm underneath, its top where it was | (6.2, 2.6) | 43.5 s | 66.0 s |
| Bench opened 20 cm underneath, its top where it was | (6.2, 2.8) | 45.5 s | 68.0 s |
| Floor vent of 10 cm in the gap | (6.6, 1.2) | 46.0 s | 67.0 s |
| Floor vent of 10 cm in the gap | (6.6, 1.4) | 46.0 s | 72.0 s |
| Floor vent of 10 cm in the gap | (6.6, 1.6) | 47.0 s | 78.0 s |
| Floor vent of 10 cm in the gap | (6.4, 2.2) | 46.0 s | 76.0 s |
| Floor vent of 10 cm in the gap | (6.2, 2.6) | 43.5 s | 69.0 s |
| Floor vent of 10 cm in the gap | (6.2, 2.8) | 45.5 s | 74.0 s |
| Floor vent of 30 cm in the gap | (4.6, 0.8) | 37.5 s | 60.0 s |
| Floor vent of 30 cm in the gap | (4.6, 1) | 39.5 s | 63.0 s |
| Floor vent of 30 cm in the gap | (0.2, 1.4) | 35.5 s | 57.5 s |
| Floor vent of 30 cm in the gap | (0, 1.8) | 84.0 s | 178.0 s |
| Floor vent of 30 cm in the gap | (0.2, 2) | 78.0 s | 150.0 s |
| Floor vent of 30 cm in the gap | (0.2, 2.2) | 212.0 s | 234.0 s |
| Floor vent of 30 cm in the gap | (0.4, 2.4) | 126.0 s | 160.0 s |
<!-- end slower -->

With the bench raised, opened, or given a vent of 10 cm, they are over and beside the bench, where air
now turns down into the gap, and all of them still clear in under 90 s. The 30 cm vent is different:
it takes air from the other returns, and four of the spots it slows are by the left wall, where they
clear in 150 to 234 s; two of the four were under 120 s before. Against the wall there is no gap left
and no spot of the designed room gets more than 20 s slower: 64 of them do get slower, by up to 15 s.
The spots the move uncovers clear in 33 to 106 s.

### What each fix costs

No prices were looked up. What each asks for, in kind:

| Fix | What it needs | What it gives up |
| --- | --- | --- |
| Raised 10 or 20 cm | Legs or a stand; no ductwork | A worktop at 1.0 or 1.1 m instead of 0.9 m |
| Opened 20 cm underneath | An open base; no ductwork | The bottom 20 cm of the bench's own space; the worktop stays at 0.9 m |
| Against the wall | Moving the bench 0.4 m | Access from behind, and wherever its services run |
| Floor vent in the gap | An opening in the floor and its duct | Air from the other returns, more of it the wider the vent |

Raising it was the one tested. Opening it underneath at the same height comes out the same by the
estimate and keeps the worktop where it is; it has not been tested in full.

## The bench raised 20 cm, by full simulation

The raised bench's flow was solved on the graphics card and is the same, bit for bit, as the one the
estimate used. The release batch then ran 83 chosen spots on it from a committed state. **They are the
worst spots and the ones most likely to have got worse, not a sample, so no share of the room can be
read from them.** They were listed by script, with reasons, before the first run
(`probe128/spots.json`): (a) the 58 spots that were late, over 120 s, or not shown clean in the
designed room's full batch and that the raised bench does not cover (it covers 4 more, 3 of them not
shown clean); (b) the 52 the estimate puts late, or more than 20 s slower; (c) the 6 under the bench;
(d) two on its top. A spot can be in two groups.

<!-- table groups -->
| Group | Spots | Full, as designed: not shown clean; median; slowest | Full, bench raised | Estimate, bench raised |
| --- | --- | --- | --- | --- |
| (a) Late or not shown clean before, not covered by the bench | 58 | 13; 245.8 s; not shown clean | 0; 123.2 s; 252.0 s | 0; 132.0 s; 276.0 s |
| (b) Put late or slower by the estimate | 52 | 0; 124.6 s; 256.0 s | 0; 124.6 s; 252.0 s | 0; 134.0 s; 276.0 s |
| (c) Under the raised bench | 6 | no such spot | 0; 35.8 s; 39.2 s | 0; 37.2 s; 41.0 s |
| (d) On the raised bench's top | 2 | no such spot | 0; 57.4 s; 65.6 s | 0; 61.0 s; 70.0 s |
<!-- end groups -->

The gap's own ten spots, none of them shown clean before, clear in 40 to 73 s. The late spots that
remain are those far from the bench, and on the left side of the room their times are the same to a
tenth of a second in both rooms. By the right wall, above y 2 m, they are a little faster than before.

Seven of the estimate's 52 calls were wrong, all by a narrow margin and all on the safe side: six spots
it put just over 120 s clear in 112 to 119 s, as they did before, and one it put 20.5 s slower is
19.6 s slower.

The spots that were not run rest on the estimate, so this is what it says of them, and how far it was
ever too early on the spots that were:

<!-- table unrun -->
| The raised bench's room |  |
| --- | --- |
| Spots not run in full | 324 |
| The slowest of them, by the estimate | 120.0 s |
| The largest loss among them, by the estimate | 19.5 s |
| The most a full run was later than the estimate, of the 83 run | 2.0 s, at (6.6, 2.8) |
<!-- end unrun -->

The estimate has missed by more than that elsewhere. In the designed room it reads the spot at
(6.8, 2), above the bench, as clean at 39.5 s, and that room's full batch says 109.2 s, 70 s later; it
is the estimate's largest miss there. With the bench raised the estimate gives the spot 43.5 s, so it
was not on the list and is one of the 324. The tester of this prompt ran it afterwards by the full
simulation on the processor, with the bench raised, and it clears in 45.2 s.

Predicted before the runs (`probe128/predictions_full_runs.md`, with the reasons):

<!-- table predictions full -->
| # | Quantity | Predicted | Range | Measured | Verdict |
| --- | --- | --- | --- | --- | --- |
| F1 | Of the 13 spots never shown clean before and not covered by the bench, how many are still not shown clean | 0 | 0 to 1 | 0 of 13 | holds |
| F2 | The slowest spot near the bench | 75 s, in the gap behind it | 60 to 100 s | 73.2 s, at (7.6, 0.4) | holds |
| F3 | Of the 52 spots the estimate puts late or more than 20 s slower, how many it called right | 43 | 37 to 49 | 45 of 52 | holds |
| F4 | Of the 83 spots, how many are late in the full run though the estimate puts them at 120 s or less | 0 | 0 to 2 | 0 | holds |
| F5 | The slowest of the 6 spots under the raised bench | 38 s | 28 to 55 s | 39.2 s, at (7.4, 0) | holds |
| F6 | The largest loss of a spot that was under 120 s before | 38 s | 22 to 60 s | 37.6 s, at (7.6, 1) | holds |
| F7 | The slowest of all 83 spots | 255 s, under the ceiling by a side wall | 225 to 290 s | 252.0 s, at (7.8, 2.4) | holds |
<!-- end predictions full -->

By the meaning I gave the outcomes beforehand, the claim stands for the spots run: raising the bench
clears the pocket, and moves no comparable problem elsewhere.

## The layout for planned failures, on releases kept out of its choice

`planned_failures.md` scored its layouts on the spots they were chosen from. Here each layout is chosen
again on four fifths of the spots, by the same rule from the same estimates, and scored on the other
fifth in the three full batches: five parts, 20 times over, the draw `scripts/site_figures.py` uses.

<!-- table held out -->
| Room | Sensors | Planned layout, releases kept out: mean (sd; range) | Normal layout, releases kept out | Planned less normal, points | Parts where the planned one leads | Planned, normal: scored on the releases they were chosen on |
| --- | --- | --- | --- | --- | --- | --- |
| Every machine vent off (the default room) | 4 | 41.2% (5.0; 25.6% to 54.9%) | 31.9% (4.9; 22.0% to 44.4%) | +9.3 (5.4; +0.0 to +24.4) | 99 of 100 | 42.0%, 36.1% |
| Normal running (the room as designed) | 4 | 41.6% (4.8; 23.2% to 53.1%) | 40.8% (4.6; 26.8% to 51.9%) | +0.8 (3.9; -6.2 to +12.2) | 36 of 100 | 42.5%, 44.0% |
| Returns 2 and 3 blocked, filters missing over x 3.4 to 4.8 m | 4 | 59.2% (4.3; 45.7% to 70.4%) | 41.8% (5.9; 27.2% to 53.1%) | +17.4 (4.8; +4.9 to +30.5) | 100 of 100 | 59.7%, 43.7% |
| Every machine vent off (the default room) | 8 | 60.2% (4.8; 49.4% to 71.6%) | 53.6% (5.1; 41.5% to 69.1%) | +6.6 (4.3; -2.5 to +18.5) | 90 of 100 | 62.4%, 54.8% |
| Normal running (the room as designed) | 8 | 61.4% (4.7; 50.6% to 70.7%) | 63.0% (4.5; 50.6% to 72.8%) | -1.6 (3.1; -11.0 to +6.2) | 20 of 100 | 63.1%, 63.9% |
| Returns 2 and 3 blocked, filters missing over x 3.4 to 4.8 m | 8 | 68.2% (4.4; 57.3% to 79.3%) | 56.0% (4.2; 46.9% to 66.7%) | +12.3 (4.1; +1.2 to +22.0) | 100 of 100 | 69.0%, 55.8% |
<!-- end held out -->

After the two failures, the planned layout of four leads in every one of the 100 parts. In the default
room it leads in nearly all. In normal running the two layouts of four are level on average, where
`planned_failures.md`, on the spots they were chosen on, had the planned one behind: part of the normal
layout's lead was fitted to those spots. With eight sensors the normal layout keeps a small lead in
normal running.

Predicted before the scoring (`probe128/predictions_held_out.md`); a value is held to its range before
it is rounded:

<!-- table predictions held out -->
| # | Quantity | Predicted | Range | Measured | Verdict |
| --- | --- | --- | --- | --- | --- |
| H1 | planned, 4 sensors, default | 41.2% | 39.5 to 42.5% | 41.20% | holds |
| H2 | normal, 4 sensors, default | 36.5% | 33.5 to 40.0% | 31.95% | MISSES |
| H3 | planned, 4 sensors, designed | 41.7% | 40.0 to 43.0% | 41.60% | holds |
| H4 | normal, 4 sensors, designed | 42.3% | 40.5 to 43.5% | 40.77% | holds |
| H5 | planned, 4 sensors, failed | 57.5% | 54.0 to 60.0% | 59.19% | holds |
| H6 | normal, 4 sensors, failed | 43.0% | 39.0 to 48.0% | 41.83% | holds |
| H7 | planned, 8 sensors, default | 60.3% | 58.0 to 62.0% | 60.19% | holds |
| H8 | normal, 8 sensors, default | 55.0% | 51.5 to 58.5% | 53.62% | holds |
| H9 | planned, 8 sensors, designed | 61.0% | 59.0 to 63.0% | 61.38% | holds |
| H10 | normal, 8 sensors, designed | 61.0% | 59.0 to 63.0% | 63.02% | MISSES |
| H11 | planned, 8 sensors, failed | 67.8% | 65.5 to 70.0% | 68.23% | holds |
| H12 | normal, 8 sensors, failed | 56.5% | 52.5 to 60.5% | 55.97% | holds |
| D1 | planned less normal, 4 sensors, failed, points | +14.5 | +10.0 to +18.0 | +17.36 | holds |
| D2 | planned less normal, 4 sensors, designed, points | -0.6 | -2.0 to +1.0 | +0.83 | holds |
| D3 | planned less normal, 8 sensors, failed, points | +11.3 | +7.0 to +15.0 | +12.26 | holds |
| D4 | planned less normal, 8 sensors, designed, points | 0.0 | -1.5 to +1.5 | -1.64 | MISSES |
<!-- end predictions held out -->

Thirteen of the sixteen hold. The normal layout falls further in the default room than predicted, with
four sensors, and the eight-sensor lead in normal running is larger than predicted by a tenth of a
point; H10 misses by less than that.

## Limits

- **The room is a 2D slice.** Air that in a real room would leave past the bench's ends is missing
  here, so the real pocket may be milder than the one this fixes, and a fix may matter less.
- The bench's legs are not in the model, and nobody and nothing stands at the bench.
- The full simulation tested one fix of six, and 83 spots of it. Every other spot of the raised bench's
  room, and every other fix, is the estimate's word.
- One release size, one particle class's limit and steady air, as in the batches it is compared with.

## Every spot that was run

"The estimate's call" is right when the full runs show what the estimate gave as the spot's reason in
(b); it is empty for a spot listed for another reason alone.

<!-- table spots -->
| Spot, m | Groups | Full, as designed | Full, bench raised | Estimate, as designed | Estimate, bench raised | The estimate's call |
| --- | --- | --- | --- | --- | --- | --- |
| (7.6, 0) | a | not shown clean | 39.6 s | not shown clean | 41.5 s |  |
| (7.8, 0) | a | not shown clean | 48.0 s | not shown clean | 50.5 s |  |
| (7.6, 0.2) | a | not shown clean | 72.8 s | not shown clean | 80.0 s |  |
| (7.8, 0.2) | a | not shown clean | 62.4 s | not shown clean | 67.0 s |  |
| (7.6, 0.4) | a | not shown clean | 73.2 s | not shown clean | 80.0 s |  |
| (7.8, 0.4) | a | not shown clean | 70.0 s | not shown clean | 76.0 s |  |
| (1.2, 0.6) | a, b | 120.8 s | 120.8 s | 130.0 s | 130.0 s | right |
| (7.6, 0.6) | a | not shown clean | 72.8 s | not shown clean | 80.0 s |  |
| (7.8, 0.6) | a | not shown clean | 70.8 s | not shown clean | 76.0 s |  |
| (1, 0.8) | b | 117.6 s | 117.6 s | 128.0 s | 128.0 s | wrong |
| (1.2, 0.8) | a, b | 122.0 s | 122.0 s | 132.0 s | 132.0 s | right |
| (7.6, 0.8) | a | not shown clean | 71.6 s | not shown clean | 78.0 s |  |
| (7.8, 0.8) | a | not shown clean | 70.0 s | not shown clean | 76.0 s |  |
| (1, 1) | a, b | 121.2 s | 121.2 s | 132.0 s | 132.0 s | right |
| (1.2, 1) | a, b | 123.2 s | 123.2 s | 132.0 s | 132.0 s | right |
| (7.6, 1) | b | 31.2 s | 68.8 s | 33.5 s | 76.0 s | right |
| (7.8, 1) | b | 30.8 s | 58.8 s | 32.0 s | 61.5 s | right |
| (1, 1.2) | a, b | 122.0 s | 122.0 s | 132.0 s | 132.0 s | right |
| (1.2, 1.2) | a, b | 124.0 s | 124.0 s | 134.0 s | 134.0 s | right |
| (6.6, 1.2) | b | 43.6 s | 65.2 s | 46.0 s | 72.0 s | right |
| (6.8, 1.2) | a | not shown clean | 67.2 s | not shown clean | 72.0 s |  |
| (7, 1.2) | a | 274.8 s | 64.8 s | 300.0 s | 69.0 s |  |
| (7.2, 1.2) | b | 32.8 s | 62.4 s | 35.5 s | 65.5 s | right |
| (7.4, 1.2) | b | 32.0 s | 58.8 s | 34.5 s | 61.0 s | right |
| (1, 1.4) | a, b | 122.0 s | 122.0 s | 132.0 s | 132.0 s | right |
| (1.2, 1.4) | a, b | 125.2 s | 125.2 s | 134.0 s | 134.0 s | right |
| (6.6, 1.4) | b | 43.6 s | 66.8 s | 46.0 s | 72.0 s | right |
| (6.8, 1.4) | a | not shown clean | 64.8 s | not shown clean | 68.5 s |  |
| (7, 1.4) | b | 34.4 s | 57.2 s | 37.5 s | 58.5 s | right |
| (1, 1.6) | b | 119.2 s | 119.2 s | 130.0 s | 130.0 s | wrong |
| (1.2, 1.6) | a, b | 125.2 s | 125.2 s | 136.0 s | 136.0 s | right |
| (1.4, 1.6) | a, b | 126.8 s | 126.8 s | 136.0 s | 136.0 s | right |
| (6.6, 1.6) | b | 44.4 s | 68.4 s | 47.0 s | 74.0 s | right |
| (6.8, 1.6) | a | 510.8 s | 60.4 s | not shown clean | 62.5 s |  |
| (1.2, 1.8) | a, b | 123.6 s | 123.6 s | 134.0 s | 134.0 s | right |
| (1.4, 1.8) | a, b | 126.0 s | 126.0 s | 136.0 s | 136.0 s | right |
| (6.6, 1.8) | a | 295.2 s | 67.6 s | 282.0 s | 74.0 s |  |
| (6.8, 1.8) | a | 358.4 s | 54.0 s | 374.0 s | 54.5 s |  |
| (0, 2) | a, b | 212.0 s | 212.0 s | 238.0 s | 238.0 s | right |
| (1.2, 2) | b | 112.8 s | 112.8 s | 122.0 s | 122.0 s | wrong |
| (1.4, 2) | a, b | 123.2 s | 123.2 s | 132.0 s | 132.0 s | right |
| (6.6, 2) | a | 487.2 s | 64.8 s | 498.0 s | 68.0 s |  |
| (7.8, 2) | a, b | 229.6 s | 183.2 s | 250.0 s | 200.0 s | right |
| (0, 2.2) | a, b | 227.6 s | 227.6 s | 254.0 s | 254.0 s | right |
| (0.2, 2.2) | a, b | 190.0 s | 190.0 s | 212.0 s | 212.0 s | right |
| (1.6, 2.2) | b | 113.2 s | 113.2 s | 122.0 s | 122.0 s | wrong |
| (1.8, 2.2) | b | 113.6 s | 113.6 s | 124.0 s | 124.0 s | wrong |
| (6.4, 2.2) | b | 43.6 s | 67.2 s | 46.0 s | 72.0 s | right |
| (6.6, 2.2) | a | not shown clean | 60.4 s | not shown clean | 62.5 s |  |
| (7.6, 2.2) | a, b | 212.8 s | 175.6 s | 230.0 s | 186.0 s | right |
| (7.8, 2.2) | a, b | 256.0 s | 250.0 s | 278.0 s | 274.0 s | right |
| (0, 2.4) | a, b | 226.8 s | 226.8 s | 254.0 s | 254.0 s | right |
| (0.2, 2.4) | a, b | 222.0 s | 222.0 s | 250.0 s | 250.0 s | right |
| (0.4, 2.4) | b | 118.8 s | 118.8 s | 126.0 s | 126.0 s | wrong |
| (6.6, 2.4) | a | 497.6 s | 55.2 s | not shown clean | 55.5 s |  |
| (7.6, 2.4) | a, b | 246.0 s | 237.2 s | 268.0 s | 260.0 s | right |
| (7.8, 2.4) | a, b | 256.0 s | 252.0 s | 278.0 s | 276.0 s | right |
| (0, 2.6) | a, b | 224.4 s | 224.4 s | 252.0 s | 252.0 s | right |
| (0.2, 2.6) | a, b | 226.8 s | 226.8 s | 254.0 s | 254.0 s | right |
| (0.4, 2.6) | a, b | 191.6 s | 191.6 s | 212.0 s | 212.0 s | right |
| (6.2, 2.6) | b | 42.0 s | 61.6 s | 43.5 s | 64.0 s | wrong |
| (6.4, 2.6) | a | 354.0 s | 67.2 s | 338.0 s | 72.0 s |  |
| (6.6, 2.6) | a | 422.8 s | 50.8 s | 482.0 s | 49.5 s |  |
| (7.4, 2.6) | a, b | 174.8 s | 160.8 s | 184.0 s | 170.0 s | right |
| (7.6, 2.6) | a, b | 251.2 s | 247.2 s | 272.0 s | 272.0 s | right |
| (7.8, 2.6) | a, b | 254.0 s | 250.8 s | 276.0 s | 274.0 s | right |
| (0, 2.8) | a, b | 220.8 s | 220.8 s | 248.0 s | 248.0 s | right |
| (0.2, 2.8) | a, b | 222.0 s | 222.0 s | 248.0 s | 248.0 s | right |
| (0.4, 2.8) | a, b | 208.0 s | 208.0 s | 234.0 s | 234.0 s | right |
| (6.2, 2.8) | b | 43.6 s | 65.6 s | 45.5 s | 69.0 s | right |
| (6.4, 2.8) | a | 431.2 s | 66.4 s | 424.0 s | 70.0 s |  |
| (6.6, 2.8) | a | 365.2 s | 48.0 s | 404.0 s | 46.0 s |  |
| (7.4, 2.8) | a, b | 198.4 s | 192.4 s | 212.0 s | 206.0 s | right |
| (7.6, 2.8) | a, b | 245.6 s | 242.4 s | 268.0 s | 266.0 s | right |
| (7.8, 2.8) | a, b | 247.2 s | 244.0 s | 268.0 s | 268.0 s | right |
| (6.4, 0) | c | - | 30.8 s | - | 32.0 s |  |
| (6.6, 0) | c | - | 32.8 s | - | 33.0 s |  |
| (6.8, 0) | c | - | 34.8 s | - | 36.0 s |  |
| (7, 0) | c | - | 36.8 s | - | 38.5 s |  |
| (7.2, 0) | c | - | 38.0 s | - | 40.0 s |  |
| (7.4, 0) | c | - | 39.2 s | - | 41.0 s |  |
| (6.5, 1.1) | d | - | 49.2 s | - | 52.0 s |  |
| (7.4, 1.1) | d | - | 65.6 s | - | 70.0 s |  |
<!-- end spots -->

## Decisions I made

- **The bench against the wall keeps its size**, and the vents state no velocity, like the room's other
  returns, so the five returns share the supply.
- **The flows for the estimate were solved on the processor**, which gives the card's answer bit for
  bit, so the card was needed for section 2 alone.
- **On the page, a layout taken from the tool stays labelled** as chosen on the releases it is scored
  on until the reader changes it, also after a setting moves.
- **The page takes the share on unseen releases from `probe123/site_figures.json`**, for the records
  file it was measured on and at the settings it was measured at (four, eight and twelve sensors). Everywhere else it shows the label. What the page computes is unchanged.
- **`deferredTo` is in the register, the traceability matrix and the reconciliation view**, in a table
  of its own.
- **REQ-U05 is in `docs/model_migration/logical_layer.md`'s table**, with its date, as REQ-D09 is: a
  test holds every requirement to that table.
- REQ-U05 has three cases: the page on the trial's runs in CI, the page on the product's records on the
  machine of record, and an inspection of the README and of the reports written since.

## Model feedback

- **The quick estimate accepts the flow of a room with its equipment elsewhere.** A stored flow's key
  reads the boundary's segments and not the obstacles. A simulation refuses such a file, because it
  also compares the two configurations; `quick_estimate.settled_flow` looks at the key alone, and took
  the flow of the bench raised 20 cm for the room with it raised 10 cm when I tried it. Nothing here
  or in `planned_failures.md` is affected: each flow here was read from its own change's file, and the
  states there move no equipment. An obligation on the estimate to make the simulation's comparison
  would close it.
- REQ-U05 speaks of "the page or a report". The website's pages quote shares too and are neither.
- The measurements' scripts in `probe128/` are in no part of the model, by the prompt's own wish.
