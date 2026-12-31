# One sensor layout for the failures the user plans for

Prompt 126, branch `feature/planned-failures` off main at `d722dfc`. A layout chosen for normal
running can lose much of its coverage when something fails. This chooses one layout over a list of
room states instead (REQ-D09), with a quick estimate of each state in place of an overnight batch.
No solver, no scenario's physics and no existing record changes, and no full batch was run.

**Only the shares in the table under "On the full batches" are measured on release records and may
be quoted. Every other share here is an estimate.** Every table is written by
`docs/reports/probe126/tables126.py` from the estimates and the three rooms' batch files, by way of
`probe126/states.json`; `--check` regenerates both. A share is the part of the release spots that
at least one sensor of the layout detects, every spot counted alike, at the default noise floor and
one unit of release.

What the records say:

- **The estimate passes its gate in all three rooms that have a full batch**, and the same estimate
  on cells twice as wide fails it.
- **The layout of four chosen over the twelve planned states costs little in normal running and
  gains much after a failure.** On the full batches it is a point or two below the normal layout in
  the room as designed, and well above it in the default room and after the two failures. The
  layout of eight costs less than a point.
- **It protects against the failures listed and promises nothing about others.** Leave the blocked
  return by the door out of the list, and the layout chosen without it sees about half of what the
  normal layout does when that return is blocked. One of the four held-back states, that return and
  the one by the hood bench blocked together, is also worse under the chosen four than under the
  normal four, although each of its failures is planned for on its own.
- **Counting normal running ten times moves nothing at four sensors**, and two positions of eight.
- **Two states have no answer**: filters missing over x 3.4 to 4.8 m, and over x 4.8 to 6.2 m. Their
  flow does not settle, so the tool gives them no share.
- Seven of the eight predictions for the held-back states hold.

## The estimate and its gate

`src/quick_estimate.py` takes a state's settled flow, builds the dust's transport as one sparse
matrix, and marches every release of the batch through it in blocks: half-second steps to 70 s,
two-second steps after, to 590 s. The solver's own dust transport is limited and explicit and
depends on the field it carries; the estimate is implicit, and its face value is 0.95 of the central
one and 0.05 of the upwind one, the pilot's figure, not tuned here. It takes the release, the spots,
the places, the noise floor and the class limit from the release batch.

The gate, over 400 random good layouts of four in each room:

<!-- table gate -->
| Quantity | Limit | Default room | As designed | After two failures | As designed, 160x60 (planted defect) |
| --- | --- | --- | --- | --- | --- |
| Place and release pairs that agree | at least 98.0% | 99.22% | 99.15% | 99.32% | 97.37% FAILS |
| Layout share, estimate less full, mean over 400 layouts, points | within 3 | -2.3 | -2.4 | -1.0 | +3.4 FAILS |
| The same, standard deviation, points | at most 1.5 | 0.7 | 0.9 | 0.5 | 1.7 FAILS |
| Median clean time, estimate for full | within 5% | 42.0 for 41.8 s | 42.0 for 41.6 s | 76.0 for 73.6 s | 42.5 for 41.6 s |
| Spots not shown clean, estimate for full | within 5 | 18 for 16 | 18 for 16 | 89 for 88 | 21 for 16 |
| Configured four, estimate for full (no limit) |  | 18.2% for 18.2% | 19.9% for 20.1% | 38.1% for 38.6% | 38.1% for 20.1% |
<!-- end gate -->

The estimate reads a layout's share about two points low in the two unfailed rooms and one point low
in the failed one, steadily from layout to layout, so it ranks layouts better than it measures them.
The coarse grid is wrong the other way and by more, and the layouts give it away.

## The states

`configs/decision/room_states.yaml` lists them. A failure removes a part; nothing is moved or
resized. Two assumptions stand in for fans that are not modelled:

- when a return is blocked, the others carry its air at the supply's unchanged flow;
- a missing filter's air is missing from the supply, and the filters left keep their face velocity.

Each state is steady. A machine that switches on or off during a release is not covered.

**The iteration rule** (Alex, 2026-12-30), the same for every state, the held-back ones included: a
flow at the room's own cap of 15,000 iterations goes on to 20,000 only if its residual fell at least
tenfold over the last 3,000. Otherwise the state has no answer. The room's own cap is unchanged.
Three states met the cap. Filters missing over x 6.2 to 7.5 m went on and settled. The other two
did not:

<!-- table unanswered -->
| State | Outer iterations | Fall of the residual over the last of them, times | Share |
| --- | --- | --- | --- |
| Filters missing over x 3.4 to 4.8 m | 15,000 | 0.9 | no answer |
| Filters missing over x 4.8 to 6.2 m | 15,000 | 1.0 | no answer |
<!-- end unanswered -->

The prompt had these the other way round for two of them: x 4.8 to 6.2 m planned for and x 6.2 to
7.5 m unanswered, both from the pilot. The flow at x 4.8 to 6.2 m did not settle here on the device or
on the processor, whose residuals agreed at every iteration compared, and the work stopped there for
Alex. The pilot's correction (`results/orchestrator/robust/ERRATUM.txt`) found that it had not
settled in the pilot either, its name missing from a list typed by hand, and that x 6.2 to 7.5 m was
only slow. Alex put x 6.2 to 7.5 m in its place, so twelve states are planned for. The iterations at
which it settles are the pilot's.

## The layouts

The layout with the largest mean share over the planned states, each counted alike: greedy, then
single swaps until none helps, among the places usable in the room as designed. For two sensors a
search of every pair finds the same share.

<!-- table layouts -->
| Layout | Positions, metres along and up |
| --- | --- |
| 4 sensors, over the planned states | (1.39, 0.71); (5.69, 0.54); (2.96, 0.51); (7.64, 0.91) |
| 4 sensors, for normal running | (2.36, 0.51); (5.69, 0.54); (3.16, 0.51); (7.64, 0.91) |
| 4 sensors, normal running counted 10 times | (1.39, 0.71); (5.69, 0.54); (2.96, 0.51); (7.64, 0.91) |
| 8 sensors, over the planned states | (1.26, 0.51); (5.69, 0.54); (2.96, 0.51); (7.64, 0.91); (4.59, 0.51); (7.96, 1.84); (6.31, 0.99); (2.39, 0.51) |
| 8 sensors, for normal running | (2.36, 0.51); (5.69, 0.54); (3.16, 0.51); (7.64, 0.91); (4.54, 0.51); (6.34, 1.19); (7.96, 1.84); (0.01, 2.11) |
| 8 sensors, normal running counted 10 times | (1.49, 1.99); (5.69, 0.54); (2.96, 0.51); (7.64, 0.91); (4.59, 0.51); (6.34, 1.19); (7.96, 1.84); (2.39, 0.51) |
<!-- end layouts -->

The four over the planned states are, position for position, those of the pilot's corrected results
(`results_v3.txt`). The two layouts of four share two positions. The one for normal running puts two
sensors in the gap between the rack and the litho tool; the other keeps one there, near x 3 m, and puts
one in the aisle by the door.

### On the full batches

The numbers to quote. The layouts were chosen on the estimates, and scored here on the release
records. The third room was not planned for.

<!-- table full -->
| Full batch | Sensors | Chosen over the planned states | Chosen for normal running | Difference, points | Best on that batch |
| --- | --- | --- | --- | --- | --- |
| Every machine vent off (the default room) | 4 | 42.0% | 36.1% | +5.9 | 44.7% |
| Normal running (the room as designed) | 4 | 42.5% | 44.0% | -1.5 | 45.9% |
| Returns 2 and 3 blocked, filters missing over x 3.4 to 4.8 m | 4 | 59.7% | 43.7% | +16.0 | 65.6% |
| Every machine vent off (the default room) | 8 | 62.4% | 54.8% | +7.6 | 64.4% |
| Normal running (the room as designed) | 8 | 63.1% | 63.9% | -0.7 | 66.1% |
| Returns 2 and 3 blocked, filters missing over x 3.4 to 4.8 m | 8 | 69.0% | 55.8% | +13.3 | 75.4% |
<!-- end full -->

The cost of the chosen four in normal running is inside the 4 points at which the prompt says to
stop.

### Over the planned states

Four sensors:

<!-- table planned 4 -->
| State (shares are estimates) | Chosen over the planned states | Chosen for normal running | Difference, points | Best for that state alone |
| --- | --- | --- | --- | --- |
| Normal running | 41.5% | 44.0% | -2.5 | 44.0% |
| Every machine vent off | 41.3% | 35.1% | +6.1 | 43.0% |
| The rack's fan off | 40.8% | 34.2% | +6.6 | 41.3% |
| The etch chamber's exhaust off | 41.8% | 44.0% | -2.2 | 44.7% |
| Floor return 1 (by the door) blocked | 57.5% | 61.2% | -3.7 | 71.0% |
| Floor return 2 (rack to litho tool) blocked | 48.2% | 31.0% | +17.2 | 60.7% |
| Floor return 3 (litho tool to etch chamber) blocked | 52.3% | 45.0% | +7.4 | 53.6% |
| Floor return 4 (etch chamber to hood bench) blocked | 45.5% | 36.6% | +8.8 | 55.8% |
| The hood's exhaust off | 49.4% | 41.3% | +8.1 | 57.5% |
| Filters missing over x 0.5 to 1.9 m | 57.7% | 36.9% | +20.9 | 58.2% |
| Filters missing over x 1.9 to 3.4 m | 47.2% | 41.3% | +5.9 | 48.9% |
| Filters missing over x 6.2 to 7.5 m | 42.8% | 45.2% | -2.5 | 57.7% |
| **Mean** | 47.2% | 41.3% | +5.9 | 53.0% |
| **Worst state** | 40.8% | 31.0% | +9.8 | 41.3% |
<!-- end planned 4 -->

Eight sensors:

<!-- table planned 8 -->
| State (shares are estimates) | Chosen over the planned states | Chosen for normal running | Difference, points | Best for that state alone |
| --- | --- | --- | --- | --- |
| Normal running | 62.9% | 64.9% | -2.0 | 64.9% |
| Every machine vent off | 61.9% | 54.3% | +7.6 | 63.6% |
| The rack's fan off | 62.2% | 55.5% | +6.6 | 62.9% |
| The etch chamber's exhaust off | 62.7% | 62.7% | +0.0 | 64.6% |
| Floor return 1 (by the door) blocked | 87.0% | 82.1% | +4.9 | 89.9% |
| Floor return 2 (rack to litho tool) blocked | 69.8% | 55.8% | +14.0 | 76.2% |
| Floor return 3 (litho tool to etch chamber) blocked | 68.1% | 58.7% | +9.3 | 72.0% |
| Floor return 4 (etch chamber to hood bench) blocked | 61.9% | 48.4% | +13.5 | 74.9% |
| The hood's exhaust off | 66.8% | 54.5% | +12.3 | 75.7% |
| Filters missing over x 0.5 to 1.9 m | 72.2% | 58.5% | +13.8 | 77.6% |
| Filters missing over x 1.9 to 3.4 m | 63.6% | 58.2% | +5.4 | 66.6% |
| Filters missing over x 6.2 to 7.5 m | 74.2% | 73.2% | +1.0 | 78.1% |
| **Mean** | 67.8% | 60.6% | +7.2 | 72.3% |
| **Worst state** | 61.9% | 48.4% | +13.5 | 62.9% |
<!-- end planned 8 -->

The chosen layout is not the better one in every state. At four sensors it is behind in normal
running, with the etch chamber's exhaust off, with the return by the door blocked and with filters
missing over x 6.2 to 7.5 m; it buys its mean and its worst state with those.

### On the held-back states

Two or three failures at once, never used to choose. Four sensors:

<!-- table held back 4 -->
| State (shares are estimates) | Chosen over the planned states | Chosen for normal running | Difference, points | Best for that state alone |
| --- | --- | --- | --- | --- |
| Floor returns 1 and 4 blocked | 49.1% | 55.0% | -5.9 | 66.8% |
| The hood's exhaust off, filters missing over x 1.9 to 3.4 m | 58.2% | 43.2% | +15.0 | 66.3% |
| Floor return 4 blocked, the rack's fan off | 43.0% | 36.4% | +6.6 | 53.3% |
| Floor returns 2 and 3 blocked, the hood's exhaust off | 62.9% | 44.0% | +18.9 | 76.2% |
| **Mean** | 53.3% | 44.7% | +8.7 | 65.7% |
| **Worst state** | 43.0% | 36.4% | +6.6 | 53.3% |
<!-- end held back 4 -->

Eight sensors:

<!-- table held back 8 -->
| State (shares are estimates) | Chosen over the planned states | Chosen for normal running | Difference, points | Best for that state alone |
| --- | --- | --- | --- | --- |
| Floor returns 1 and 4 blocked | 69.0% | 65.8% | +3.2 | 83.3% |
| The hood's exhaust off, filters missing over x 1.9 to 3.4 m | 72.0% | 57.5% | +14.5 | 83.0% |
| Floor return 4 blocked, the rack's fan off | 59.5% | 48.4% | +11.1 | 72.5% |
| Floor returns 2 and 3 blocked, the hood's exhaust off | 70.8% | 55.0% | +15.7 | 81.8% |
| **Mean** | 67.8% | 56.7% | +11.1 | 80.2% |
| **Worst state** | 59.5% | 48.4% | +11.1 | 72.5% |
<!-- end held back 8 -->

The predictions, committed alone (`e564515`) before any of the four was solved:

<!-- table predictions -->
| # | State held back | Layout of 4 | Predicted, and its range | Estimated | Verdict |
| --- | --- | --- | --- | --- | --- |
| P1 | Floor returns 1 and 4 blocked | Chosen over the planned states | 60.0%, 53.0% to 67.0% | 49.1% | MISSES |
| P2 | Floor returns 1 and 4 blocked | Chosen for normal running | 54.0%, 45.0% to 63.0% | 55.0% | holds |
| P3 | The hood's exhaust off, filters missing over x 1.9 to 3.4 m | Chosen over the planned states | 54.0%, 48.0% to 60.0% | 58.2% | holds |
| P4 | The hood's exhaust off, filters missing over x 1.9 to 3.4 m | Chosen for normal running | 41.0%, 34.0% to 48.0% | 43.2% | holds |
| P5 | Floor return 4 blocked, the rack's fan off | Chosen over the planned states | 43.0%, 38.0% to 48.0% | 43.0% | holds |
| P6 | Floor return 4 blocked, the rack's fan off | Chosen for normal running | 33.0%, 26.0% to 40.0% | 36.4% | holds |
| P7 | Floor returns 2 and 3 blocked, the hood's exhaust off | Chosen over the planned states | 64.0%, 56.0% to 72.0% | 62.9% | holds |
| P8 | Floor returns 2 and 3 blocked, the hood's exhaust off | Chosen for normal running | 43.0%, 35.0% to 51.0% | 44.0% | holds |
<!-- end predictions -->

P1 misses, and with it the statement below the predictions that the chosen layout leads in each
state; the other statement, that all four flows stop before the cap, holds. P1's method was wrong. I
added the gain each failure makes alone, but both work through the same sensor. With the return by
the hood bench blocked alone, the chosen four gain through their sensor at x 1.39 m. With the
return by the door also blocked, dust in the left half of the room goes as it does with that return
alone blocked, where the normal layout's sensor at x 2.36 m sees more than the one at x 1.39 m. The
gain is not there to add. A list of single failures does not cover their pairs, so a pair that
matters should be put on the list.

### Each planned failure left out in turn

The layout of four chosen without one failure, scored on it:

<!-- table left out -->
| Failure left out, 4 sensors (shares are estimates) | Chosen without it | Chosen with it | Chosen for normal running | Without it less normal, points |
| --- | --- | --- | --- | --- |
| Every machine vent off | 41.3% | 41.3% | 35.1% | +6.1 |
| The rack's fan off | 40.8% | 40.8% | 34.2% | +6.6 |
| The etch chamber's exhaust off | 41.8% | 41.8% | 44.0% | -2.2 |
| Floor return 1 (by the door) blocked | 30.0% | 57.5% | 61.2% | -31.2 |
| Floor return 2 (rack to litho tool) blocked | 48.2% | 48.2% | 31.0% | +17.2 |
| Floor return 3 (litho tool to etch chamber) blocked | 52.3% | 52.3% | 45.0% | +7.4 |
| Floor return 4 (etch chamber to hood bench) blocked | 41.8% | 45.5% | 36.6% | +5.2 |
| The hood's exhaust off | 49.4% | 49.4% | 41.3% | +8.1 |
| Filters missing over x 0.5 to 1.9 m | 57.7% | 57.7% | 36.9% | +20.9 |
| Filters missing over x 1.9 to 3.4 m | 47.2% | 47.2% | 41.3% | +5.9 |
| Filters missing over x 6.2 to 7.5 m | 39.1% | 42.8% | 45.2% | -6.1 |
<!-- end left out -->

**The tool protects against the failures listed and promises nothing about others.** For most of
them the layout does not change when they are left out, because the other states ask for the same
places. The return by the door is the exception: the layout chosen without it moves, and then sees
less of it than a layout that never considered a failure. An unlisted failure may be another like it,
and nothing here can tell.

### Normal running counted ten times

<!-- table weights -->
| State (shares are estimates) | 4 sensors, every state alike | 4 sensors, normal x10 | 8 sensors, every state alike | 8 sensors, normal x10 |
| --- | --- | --- | --- | --- |
| Normal running | 41.5% | 41.5% | 62.9% | 63.4% |
| Every machine vent off | 41.3% | 41.3% | 61.9% | 61.7% |
| The rack's fan off | 40.8% | 40.8% | 62.2% | 62.7% |
| The etch chamber's exhaust off | 41.8% | 41.8% | 62.7% | 62.4% |
| Floor return 1 (by the door) blocked | 57.5% | 57.5% | 87.0% | 86.2% |
| Floor return 2 (rack to litho tool) blocked | 48.2% | 48.2% | 69.8% | 69.8% |
| Floor return 3 (litho tool to etch chamber) blocked | 52.3% | 52.3% | 68.1% | 68.6% |
| Floor return 4 (etch chamber to hood bench) blocked | 45.5% | 45.5% | 61.9% | 62.4% |
| The hood's exhaust off | 49.4% | 49.4% | 66.8% | 66.3% |
| Filters missing over x 0.5 to 1.9 m | 57.7% | 57.7% | 72.2% | 73.0% |
| Filters missing over x 1.9 to 3.4 m | 47.2% | 47.2% | 63.6% | 63.6% |
| Filters missing over x 6.2 to 7.5 m | 42.8% | 42.8% | 74.2% | 71.5% |
<!-- end weights -->

## Wall time

<!-- table times -->
| State | Outer iterations | Flow, s | Estimate, s | Median clean time (estimate) | Spots not shown clean (estimate) |
| --- | --- | --- | --- | --- | --- |
| Normal running | 6,873 | 37 | 73 | 42.0 s | 18 of 407 |
| Every machine vent off | 5,716 | 33 | 72 | 42.0 s | 18 of 407 |
| The rack's fan off | 5,657 | 32 | 107 | 41.5 s | 18 of 407 |
| The etch chamber's exhaust off | 6,974 | 40 | 88 | 42.0 s | 18 of 407 |
| Floor return 1 (by the door) blocked | 6,977 | 40 | 108 | 45.0 s | 41 of 407 |
| Floor return 2 (rack to litho tool) blocked | 4,770 | 28 | 128 | 47.0 s | 58 of 407 |
| Floor return 3 (litho tool to etch chamber) blocked | 4,907 | 28 | 99 | 48.5 s | 42 of 407 |
| Floor return 4 (etch chamber to hood bench) blocked | 6,362 | 36 | 106 | 54.0 s | 42 of 407 |
| The hood's exhaust off | 5,145 | 28 | 118 | 43.5 s | 48 of 407 |
| Filters missing over x 0.5 to 1.9 m | 13,777 | 76 | 104 | 63.5 s | 18 of 407 |
| Filters missing over x 1.9 to 3.4 m | 6,676 | 39 | 106 | 50.0 s | 19 of 407 |
| Filters missing over x 6.2 to 7.5 m | 15,671 | 95 | 87 | 56.5 s | 57 of 407 |
| Floor returns 1 and 4 blocked | 7,013 | 37 | 99 | 40.0 s | 68 of 407 |
| The hood's exhaust off, filters missing over x 1.9 to 3.4 m | 6,116 | 33 | 84 | 62.0 s | 51 of 407 |
| Floor return 4 blocked, the rack's fan off | 7,314 | 40 | 79 | 52.5 s | 42 of 407 |
| Floor returns 2 and 3 blocked, the hood's exhaust off | 10,767 | 62 | 96 | 53.5 s | 114 of 407 |
<!-- end times -->

The flows are solved on the laptop's GPU, the estimates on its processor with four threads. The
estimate of filters missing over x 6.2 to 7.5 m ran alone; the others ran two or more at once, and
several flows ran beside other work, so the times are what a list of states costs in practice, not
the least a state can cost. A state takes about two to three minutes, against a night for a full batch.

## Checks

- `tests/test_quick_estimate.py` (94 tests) covers the estimate, the choice and the script on small
  rooms: the dust released is in the air or gone by an outlet, to 1e-10 at three times; a fan returns
  what it draws; the march equals its equations solved directly; an unsettled flow is refused; a
  capped flow goes on only by the rule; and the choice of two equals the best of every pair.
- 36 planted defects, each in a copy of the tree, seven of them in the iteration rule. The first
  round missed four (the central weights reversed, a source spread by cells instead of volume, a place
  at the floor not counted, a spot dirty at the end called clean). Three tests were added, and all 36
  are caught. Every line and branch of `src/quick_estimate.py` is covered.
- `tests/test_planned_failures.py` (18 tests) holds the report's tables to the numbers, the gate in
  the three rooms and the coarse grid's failure of it, every estimate to its label, and the held-back
  predictions to the committed file; on the machine of record, the numbers to the records.

## Decisions I made

- The numbers the estimate shares with the batches are read from the batch's file; its own steps, its
  face value and the gate's limits are in `room_states.yaml`.
- The eddy viscosity at a face is the distance-weighted harmonic mean of its two cells', as in
  `solver_transport.py`.
- Settling, deposition and Brownian diffusion are left out, as in the pilot: at the counter's size
  (0.5 um and up) they are small beside the ventilation and the eddies. The gate is what shows that
  the estimate does without them.
- A clean time is the first step after the last one above the class limit. The march ends at 590 s,
  and a spot not clean by 530 s counts as not shown clean, so that a room just above the limit at the
  end is not called clean.
- A room whose rack discharge is filtered is refused: the estimate returns all the dust the fan draws.
- Normal running and every vent off reuse the flows of the release batches.
- A flow taken to the cap before the iteration rule existed is judged from its own stored residuals,
  not solved again. Filters missing over x 6.2 to 7.5 m was solved again from the start, so that its
  time is whole.
- `test_blas_pool_is_limited_inside_the_solve_and_restored_after` now reads the BLAS that the pressure
  solve limits. SciPy brings a second one, which the solver never calls; with the estimate's tests in
  the same process the old test read that one too, and failed.

## Model feedback

- `scripts/room_states.py`, which solves and estimates the states, has no part in the model. The
  prompt names `quick_estimate` alone.
- REQ-D09 is not in the logical layer's table (`docs/model_migration/logical_layer.md`), which the
  strategy chat keeps; the test states it under `AFTER_THE_LOGICAL_LAYER`.
- The iteration rule is in the states file and the script. REQ-D09 says a state whose flow does not
  stop by the stopping rule has no share, which it keeps; the requirement does not mention the later
  cap.
- A list of single failures can leave a layout worse than the normal one in a pair of them. If pairs
  matter to the user, REQ-D09 could ask that the list say which pairs it holds.
