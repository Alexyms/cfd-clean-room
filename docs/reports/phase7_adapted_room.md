# Phase 7, step 5: an adapted room beside the purpose-built one

**Date:** 2026-12-15
**Prompt:** `docs/prompts/cc-prompt-114-adapted-room.md`, branch `phase7/adapted-room`
**Status:** STOPPED at the flow solve. The adapted room's flow did not meet its stopping rule on
320x120 (the prompt's first stop condition), nor on 160x60 (Alex's grid check); the gate was not run. Built and tested: the preamble,
the room's configuration, the page's two rooms and comparison (on an 80x30 trial of the adapted
room), REQ-D08 in the model. Alex's decision is needed before the gate.

## What this step is for

Every simulation so far has been one purpose-built room: a full HEPA ceiling sweeping the air
down to floor returns at about 470 air changes an hour. Most clean rooms are ordinary rooms
converted, with a few ceiling diffusers that mix the air and a return low on a wall (Alex,
2026-12-15). This step adds such a room (`configs/clean_room_adapted.yaml`: two 0.6 m ceiling
diffusers at 40 air changes an hour, one return at the foot of the left wall, two benches and a
storage cabinet, ISO 7), solves its flow, runs the gate of its release batch, and gives the
page a room switcher and a comparison of the two rooms on measures that mean the same in both.

## Predictions (builder, 2026-12-15, before the flow solve)

Made before any run of the adapted room on any grid, from the room as configured and from the
purpose-built room's records: prompt 110's runs (27 to 39 s of wall time for 120 s of room time
on 320x120 under `cuda`, a transport step of 3.6 ms at Courant 0.4) and prompt 112's product
batch (`results/decision/release_records.h5`). The purpose-built numbers quoted below were
computed from that batch with `src/decision_reference.py` at the default floor (707 per cubic
metre) and one unit, every candidate allowed: the best four detect 59.2% of the spots, and the
median clean time against ISO 5 is 41.9 s, 19 of 422 spots capped. (a) and (b) are scored in
this report; (c) to (e) when Alex's overnight batch lands.

**(a) The jets and the circulation.** Each diffuser blows a plane jet of 0.6 m at 0.22 m/s
(Reynolds number about 9,000 on its width). A plane jet keeps its core velocity for about five
to six widths, 3 to 3.6 m, so neither jet decays before it lands. Jet 1 lands on bench A's top
(2.1 m below) and splits along it; jet 2 lands on the floor between bench B's right end and the
cabinet (x 5.8 to 7.0 m) and splits there, one part along the floor to the cabinet's left face
and up it, the other up bench B's right face. Each jet entrains air from both sides, and the
streams the two jets throw toward each other along the bench tops meet over the gap between the
benches (x 2.6 to 4.0 m) and rise there. **The room holds two large counter-rotating cells
between the jets, not one room-wide circulation**: the left cell turns counter-clockwise (down
at jet 1, right along bench A, up over the gap, back left under the ceiling), the right one
clockwise. The air leaves past bench A's left end, from jet 1's left branch and the air drawn
down the left wall, to the return at the wall's foot. The slow pockets, where the air turns in
eddies and trades with the main flow only by turbulent mixing: the top left corner above the
return (x below 1.2 m, above 2 m), the top right corner beyond jet 2 (x above 6.6 m, above
2 m), the gap between the cabinet and the right wall (x 7.6 to 8.0 m, below 2 m), and the floor
of the gap between the benches. If the room holds one large circulation instead, the
outlet's draw on the left or one jet bending toward a wall dominates the jets' own momentum,
and a release anywhere is carried round the whole room, which would make where it starts
matter less to which sensor sees it and to how long the room takes to clean.

**(b) One spot's wall time on 320x120 under `cuda`: 80 to 210 s for each of the gate's two
spots (bench A's top, and the spot against the cabinet's left face at 1.5 m), each in four to
six segments of 120 s (clean over the largest size, held for 60 s, by 480 to 720 s of room
time).** Mechanism, the step: the transport step is set by the Courant number on the fastest
faces, 3.6 ms in the purpose-built room, whose floor returns draw 1.2 m/s on average; the
adapted room's one return draws 0.67 m/s and its jets 0.22 m/s, so its step is about 1.8 times
as long and a 120 s segment takes about 18,000 steps, 16 to 25 s at the purpose-built room's
cost per step, plus about 4 s to start each segment; a mixing room's larger eddy viscosity may
need more diffusion sweeps per step, which is why the range runs to 35 s a segment. The
segments: a unit release puts 9e5 particles per metre of depth into the 0.5 um channel, 37,500
per cubic metre spread over the room's 24 square metres; the batch runs until the room's
highest reading times the largest size (100) stays below the class limit, 3,520 per cubic metre
per unit release, ten times below the mixed level. Once mixed (about a minute after the
release), the room's air decays with its 90 s turnover, and the highest cell, in a pocket of
(a), decays more slowly than the mean, so the level is met some 300 to 450 s after the release
begins and held 60 s more. If a spot needs more segments, the pockets hold a release longer
than one turnover in three and the projection's cap column is the one that matters; if a
segment takes longer than 35 s, the step or the sweeps cost more than this says, and the
spacing the gate chooses is too fine.

**(c) At the default floor and one unit, the best four sensors of the adapted room detect
more of its spots than the best four of the purpose-built room detect of its own, 95% or
more against the purpose-built room's share (59.2% with every candidate allowed, lower once
the stands below 0.5 m are left out), and later.** Mechanism: in the purpose-built room the
air sweeps a release down to the nearest floor return in a narrow plume within seconds, and
only a sensor on that plume's path sees it; in the adapted room the jets mix a release through
the room within about a minute, while less than half of it has left by the return, so the
whole room's air holds some 10,000 to 20,000 per cubic metre per unit release, 15 to 30 times
the floor, and almost any sensor sees almost any release. Only releases at the return's mouth,
drawn straight out, escape. The slower air delays the detection: the median detection time of
the best four is several times the purpose-built room's. If the adapted room's coverage is
lower, the return short-circuits a large part of the room's releases before they mix, which is
what a mixing room's design must avoid.

**(d) The median clean time at one unit against ISO 7 is 30 to 60 s, about the purpose-built
room's 41.9 s against ISO 5.** Mechanism: at one unit the clean time in both rooms is set by
the release's own plume, which is above the class limit only while the source emits and for a
few seconds after. In the purpose-built room the plume is above ISO 5's 3,520 per cubic metre
down to the return and is swept out within seconds of the release's end. In the adapted room
the room's mixed level, 37,500 per cubic metre at most, is a tenth of ISO 7's 352,000, so only
the source's own neighbourhood is ever above the limit, and it clears within seconds of the
release's end at 30 s: the hundredfold looser limit offsets the fifty times slower air change.
If the median is much longer, a release lingers above 352,000 in the pockets of (a); if it is
under 30 s at most spots, the room never exceeds the limit there, and (e) fails too.

**(e) Fewer than 5% of the spots never exceed the ISO 7 limit at one unit.** Mechanism: the
source puts 30,000 particles per second per metre of depth into the 0.5 um channel over its
0.1 m square; a stream through the square below 0.85 m/s (30,000 / (0.1 x 352,000)) leaves the
square above the limit while it emits, and the adapted room's air is everywhere slower than
that but at the return's mouth. Only turbulent mixing at the source faster than the stream
could keep a square below it. If more than 5% never exceed, the eddy diffusion at the source
dilutes the release faster than the stream carries it, and the share of releases that never
break the class, shown beside the clean time, is a large part of this room's answer.

## The flow solve: stopped (prompt 114, "Stop and report")

Alex confirmed the device free (2026-12-15, 19:18 PST). The adapted room's normal operation on
320x120 under `cuda` (`flow114.py run`, the scenario of bench A's release with the backend set,
nothing else changed) ran alone on the device and **stopped at the 15,000-iteration cap without
meeting the error-estimate rule** (T1): 160 s, exit 1, "the march needs a converged state". Nothing
was changed in the solver, the turbulence model or the stopping rule, and the gate was not run: its
runs need the converged flow state.

What it did (T1, `flow_residuals.png`): the residual falls from 7.8e-2 to its least, 1.2e-4, by
iteration 2,854, and then cycles between about 1.5e-4 and 6.9e-4 with a period of 273 iterations
to the cap, the same cycle repeated some 45 times. The velocity step the rule reads is 1.8e-3 to
7.3e-3 over the last 100 iterations, three to four decades above the rule's 1e-6. It is a settled
oscillation, not a slow convergence: a higher cap would repeat the cycle.

![The residual history and the rule's steps](probe114/flow_residuals.png)

The last two states (`flow_two_states.png`): the cap's iterate and one half a cycle earlier, from
the same solve stopped at 14,863 (`flow114.py earlier`; its residual history equals the capped
run's to the last bit). The right half of the room is the same in both; what moves is jet 1 and
the stream it meets at the return: the velocity changes by up to 0.14 m/s there, against 0.002 m/s
at the median cell (T1).

![The last two states and their difference](probe114/flow_two_states.png)

What the last iterate shows (`flow_velocity.png`, `flow_eddy_viscosity.png`, T2), as a picture
of a state that is not converged: **neither jet goes straight down**. Both bend toward the left
wall within a metre of the ceiling: jet 1 runs diagonally down over bench A to the return at the
left wall's foot, and jet 2 turns at about 1.2 m and runs left along the tops of bench B and
bench A, at 0.15 to 0.25 m/s, into the same corner. The room's through-flow is that one stream
from right to left along the benches. Above it the air turns in large slow eddies: one between
the jets (centred near 3.4 m, 2.1 m), one in the top left corner over the return, one in the top
right corner over the cabinet, and closed pockets in the gap between the benches, between bench
B and the cabinet, and behind the cabinet at the right wall. Half the room's air moves slower than
5 cm/s, a fifth slower than 2 cm/s (T2). Prediction (a) is not scored, since the prompt scores it
on a converged flow, but this iterate does not look like it: no cells rise over the gap between
the benches, and one stream, not two cells, carries the air.

![The last iterate: speed and streamlines](probe114/flow_velocity.png)

![The last iterate: eddy viscosity](probe114/flow_eddy_viscosity.png)

For comparison: the same solve on 80x30 on the CPU (the trials of the tests and of the page)
meets the rule in 4,664 iterations, and the purpose-built room's on 320x120 in 4,389.

### The choice for Alex

The page's tests and its demonstration run on the 80x30 trial, which converges; everything the
product batch needs waits on a flow state for 320x120. The ways on, each a physics or solver
choice that is Alex's (charter, section 5):

1. **Treat the flow as unsteady**: solve it time-accurately (tier 2, as the cylinder case does)
   and see whether the oscillation is the room's or only SIMPLE's. If the room's, the release
   batch would need a moving flow, which it does not support today. Recommended as the first
   step: it decides what the oscillation is before anything is built on it.
2. **Check the grid**: the same steady solve on 160x60. If it too cycles, the cycle is not a
   fine-grid artefact; if it converges, the 320x120 solve may need other solver settings.
3. **Change a solver setting** (the velocity under-relaxation, for one) to damp the cycle. A
   state reached that way is a steady answer to a question the flow may not have one for.
4. **Change the room**: diffusers that spread the air (a four-way ceiling diffuser) rather than
   0.6 m plane jets, or the return moved. A design choice, and the room's statement is Alex's.

Predictions (b) to (e) are not scored: (b) needs the gate, and (c) to (e) the product batch.

### Alex's choice, and a second stop

Alex chose option 1 (2026-12-16, 03:43 UTC): a time-accurate solve of the adapted room on 320x120
under `cuda`, from the steady solve's last state, for five cycles or 600 s of room time, with a
prediction committed first. It cannot run without changing a solver, the prompt's fourth stop
condition, so no prediction was committed and nothing ran. The one time-accurate solver, tier 2
(`StaggeredSolver.solve_transient`, ADR-014 G), is laminar: the configuration refuses a transient
section beside the turbulence section ("a transient run is laminar (ADR-014 decision 1)",
`src/config.py`, `_parse_transient`); it is refused under `core` and `cuda` (ADR-017 F,
`check_backend`); and its starting state is laminar faces and pressure, not a k-epsilon state.
Run laminar on the CPU it would change the turbulence model. The ways on, sent to Alex: a
time-accurate k-epsilon march as a prompt of its own (new numerics, the strategy chat's to size);
the steady solve on 160x60 under `cuda` as a grid check (existing tools, minutes on the device;
recommended first); or the question back to the strategy chat as it stands.

### The grid check (Alex's option 2, 2026-12-16) and the third stop

Alex chose the grid check and confirmed the device free (04:26 UTC). The same steady solve on
160x60 under `cuda` (`grid114.py run 160x60`): only the grid changed, with the continuity
tolerance at the configuration's own rule for that grid (`L rho V_min / t_end`, 5e-9 on 5 cm
cells), as every coarser trial takes it. **It does not converge either** (T10): 15,000 outer
iterations in 140 s, the residual cycling between 4.8e-4 and 1.4e-3 with a period of 114
iterations from about iteration 1,300 on. Each grid's solve was then stopped at three earlier
points across one cycle (four phases each; every stopped run's residual history equals the full
run's to the last bit). At both points the swing is of the same size on both grids: at jet 1's
left edge (2.0 m, 2.0 m) the speed runs between 0.08 and 0.19 m/s on 160x60 and between 0.09 and
0.22 m/s on 320x120, an amplitude of 0.05 and 0.06 m/s; at the return stream (0.25 m, 0.30 m)
it moves by under 0.01 m/s on both. The pictures (`grid_phases.png`, two phases of each grid half
a cycle apart) show the same flow on both grids: both jets bending toward the return, jet 2's
stream along the bench tops, the same eddies, and the same part moving, jet 1 swinging over
bench A. **The cycle is not a fine-grid artefact**: it is there at twice the cell size, with the
same shape and amplitude. Its length in iterations differs (114 against 273), which says nothing
of a period in time, since a steady solve's iterations are not time. The 80x30 solve, which
converges, has cells four times the product's.

![Two phases of each grid's cycle](probe114/grid_phases.png)

Stopped here, as Alex asked; the decision on the room comes back from the strategy chat.

### The diagnosis (Alex, 2026-12-16): predictions, before the runs

Alex held the redesign and asked for three diagnostic runs on 160x60 under `cuda`, each changing
one thing from the cycling adapted room, none a product change, each beside the baseline cycle
(the 160x60 run of T10): its residual history and jet 1's velocity over the iterations. Committed
before any of them runs. The question behind all three: is the cycle the solver's (the iteration
of a steady solve that has a steady answer but cannot reach it) or the flow's (a room whose air
has no steady state at this turbulence level, which a steady solve can only circle)?

**(D1) The eddy viscosity frozen at its average over one baseline cycle, the flow alone solved:
it still cycles, with jet 1 swinging by at least half the baseline's 0.05 m/s at (2.0 m, 2.0 m).**
Mechanism: the cycle lives in jet 1 and the stream it meets above bench A, where jet 1 can run
down bench A's left end to the return or be carried left along the bench tops by jet 2's stream.
Two paths of nearly equal pull, at an effective Reynolds number of a few hundred on the jet's
width with the eddy viscosity's median of about 36 times air's, is the setting of a jet that
flaps between them; that is a property of the momentum equations at that viscosity, which
freezing the viscosity keeps. If it converges instead, the cycle is the coupling of the k-epsilon
step and the momentum: the eddy viscosity answering the jet's swing and feeding it, which an
unsteady solver would not see the same way. (The frozen solve has no turbulence section, so its
walls are no-slip without the wall functions' viscosity; a difference at the walls, not in the
jet.)

**(D2) The relaxation factors for velocity, pressure and eddy viscosity halved (0.25, 0.15,
0.35): it still cycles, two to three times as many iterations a cycle as the baseline's 114,
with jet 1's swing within 30% of the baseline's.** Mechanism: a steady iteration under
relaxation is a march in pseudo-time whose step shrinks with the factor, about as a/(1 - a):
from 0.5 to 0.25 the step falls to a third, so a cycle of the flow's own takes more iterations
but keeps its shape and amplitude. If it converges, the cycle was the iteration's instability,
which a smaller step damps, and a steady state of the room exists. If it cycles with a much
smaller amplitude, the amplitude was partly the iteration's.

**(D3) A diagnostic copy of the room with jet 1 landing in the open (diffuser 1 at x 3.1 to
3.7 m, between the benches): it converges.** Mechanism: jet 1 then falls 3 m into the 1.4 m pit
between bench A and bench B, whose faces hold its split; its air leaves the pit over bench A
together with jet 2's stream, and nothing is left with two paths of equal pull. If it cycles,
the cycle is not jet 1's choice of path over bench A but the meeting of the two jets' streams,
or the return's draw, and moving one jet does not remove it.

### The diagnosis: what the runs did (the fourth stop)

Alex confirmed the device free (05:01 UTC). Each run is the 160x60 solve called through the
solver's own factory (`diag114.py`), sampled every 2 outer iterations through the solve's own
checkpoint hand-over: the sampled baseline's residual history equals the grid check's to the last
bit, so the sampling changes nothing. D3 was run twice, the second time to read the moved jet's
velocity under its own diffuser; the two runs' residual histories are equal. T11 holds the numbers,
`diag_history.png` each run's residual and jet 1's speed over its last 1,000 iterations.

![The diagnosis: residuals and jet 1's speed](probe114/diag_history.png)

- **D1, the eddy viscosity frozen at the baseline cycle's mean: still oscillating at the cap, but
  a small and slowly dying oscillation.** Its cycle is the baseline's length (115 iterations), but
  jet 1's swing is a thirteenth of it (0.0045 m/s in v against 0.061), and unlike the baseline's it
  shrinks: the range of jet 1's speed over a cycle falls from 0.022 m/s at iteration 5,000 to
  0.013 at 10,000 and 0.009 at 14,000, and the residual falls with it, from 2e-4 to 3e-4 at
  iteration 2,000 to 4e-5 to 6e-5 at the cap. It did not meet the rule by 15,000; whether it would
  later is not shown. **Prediction D1 fails**: it predicted a sustained swing of at least half the
  baseline's. What it says: almost all of the cycle's amplitude, and its persistence, come from the
  k-epsilon step's coupling with the momentum, the eddy viscosity answering the jet's swing and
  feeding it, not from the momentum equations at a fixed viscosity. (D1's walls take no wall
  functions, the prescribed-viscosity path's own rule.)
- **D2, the relaxation factors halved: still cycling, 309 iterations a cycle (2.7 times the
  baseline's), jet 1's swing 0.035 m/s in v (58% of the baseline's)**, the residual level and
  slowly rising at the cap. **Prediction D2 holds in part**: the length is in its two to three
  times; the amplitude is not within 30%. The cycle follows the pseudo-time step and survives a
  third of it with most of its amplitude: not an iteration that a smaller step settles.
- **D3, jet 1 moved into the open between the benches: still cycling, 111 iterations a cycle**,
  the residual higher than the baseline's (1.1e-3 to 2.5e-3), and the moved jet swinging by 0.084
  m/s in v at (3.4 m, 2.0 m), more than jet 1 did over bench A. **Prediction D3 fails**: the cycle
  is not jet 1's choice of path over bench A. It persists with both jets in other places, which
  points at the k-epsilon coupling D1 isolates rather than at the geometry of one jet.

Together: the cycle is the coupled k-epsilon and momentum iteration's, on both grids, with either
jet's position, and under a third of the pseudo-time step; with the eddy viscosity held fixed it
nearly vanishes and decays. Nothing here says whether the room's true flow is steady: that needs
the time-accurate k-epsilon solve the project does not have. Stopped here, as Alex asked.



## What was built

Every number below is in `docs/reports/probe114/tables114.md` (T1 to T9), generated by
`tables114.py` from the records in `docs/reports/probe114/records/`.

### The preamble: the page's fixes from prompt 113

One commit each; each test shown failing on its plant in T8.

- **(a) A run's confirmed bound** (`12f2775`). A run of length T with a hold H shows a room
  clean only up to T less H after the release's start. Past that the page says "not shown clean
  within the run, at least N minutes", N the spot's run end, read from the record, less the
  hold, never rounded up (whole seconds below two minutes, tenths of a minute above): 8.8
  minutes on the purpose-built room's product records. The sentence, the detail line, the
  assumptions' cap row and the clean map's legend all say it; "longer than" is gone.
- **(b) A fired sensor with no time** (`0118eeb`). An empty or unreadable time stays unknown,
  never 0 s, and the tracing refuses ("1 sensor marked as fired has no time; give each a time it
  fired to trace the release.") until each has one.
- **(c) The floor control** (`df54e3a`). Below the records' lowest floor (1 per cubic metre,
  the batch's `ladder.lowest_floor`) the box refuses, naming the bound. Since every size the
  records cover then reads a level on the ladder, the level rule's refusals are reached only by
  asking `answer` directly; the tests of prompt 113c that typed such floors do that now.
- **(d) The sensor count capped at 50** (`eed53bc`), `page.max_count` in
  `configs/decision/page.yaml`.
- **(e) No stand below 0.5 m** (`e563f9d`). `page.candidates.lowest_stand: 0.5` in
  `configs/decision/page.yaml` is the one value; the converter (`scripts/page_data.py`) and the
  reference (`decision_reference.lowest_stand` and `usable_candidates`) both read it. A point
  only a stand can hold (`release_batch.stand_only`: a stand candidate and no wall's, ceiling's
  or furniture's) is left out below it; the records keep every point and no batch was rerun.
  T5: 2,304 of the purpose-built room's 8,286 candidates go, and its best four move from stands
  at 0.11 m beside the floor returns (59.2%) to stands at 0.51 m (50.2%).
- **(f) Prompt 113's survivors** (`44573dc`). `TestTheEdgesOfTheRules`: a level equal to the
  lowest rung is answered; a traced range holding one ladder size is traced; with no detection
  entered and no size searched the page gives the no-search words; the level rule read at
  sizes 0.1 and 4, where floor and level lie on opposite sides of the lowest rung. And the
  record checker's standoff clause has a test of its own whose spot meets every other clause
  (`test_a_spot_within_the_standoff_fails_on_the_standoff_alone`), failing when the clause is
  removed.

### The adapted room (`a94d171`)

`configs/clean_room_adapted.yaml`, the default's schema and every section but the room's own
copied from it: 8.0 m by 3.0 m on 320x120; two ceiling HEPA diffusers, 0.6 m, at 1.7 to 2.3 m
and 5.7 to 6.3 m, 0.2222 m/s each (40 air changes an hour, 0.2667 m^2/s), the default's inlet
turbulence; one fixed-flow return on the left wall, 0.1 to 0.5 m, taking the whole supply;
bench A, bench B and the storage cabinet; no sensors; `thresholds: {iso_class: 7}` (352,000
at 0.5 um). The release, `configs/scenario_equipment_dust_adapted.yaml`: the reference
scenario's square, spectrum, onset and duration, on bench A's top. The batch,
`configs/decision/release_batch_adapted.yaml`: the purpose-built room's but for the room, the
two gate spots as its extra spots and the 1800 s cap. `tests/test_adapted_room.py` checks every
dimension and velocity against the prompt's numbers, written again in the test, and the class
against the ISO formula worked in the test; T8 shows two plants caught.

### The page: two rooms (`9ebcde6`, `ebfafe4`)

- **Data per room.** `page.rooms` in `configs/decision/page.yaml` names each room, its title,
  its batch, its flow in words and who set its cap. `scripts/page_data.py --room NAME` writes
  `data/room_<name>.js`, which adds the room to `globalThis.DECISION_ROOMS`; the room's ISO
  class is found from its limit by the standard's formula. T7: 5.09 MB for the purpose-built
  room's product records, 0.50 MB for the adapted room's trial; both within 20 MB.
- **The switcher.** One radio a room, its class beside its name. Each room keeps its own state
  and its boxes' text; every answer, map, assumption and default is the room shown's, and its
  class is named above the answers ("Answers for the adapted room, judged against ISO 14644-1
  class 7: 352,000 particles of 0.5 um and larger per m3."). A room with no sensor installed
  starts with the best layout of its placement count.
- **The comparison** (REQ-D08). The best layout's share for one to eight sensors; each room's
  clean times against its own class limit: the share never above it, clean within 60 s, 2 and
  5 minutes, the median, and the share not shown clean with its bound; a chart of the share
  clean against time, a line a room, each ending where its runs stop confirming; one sentence
  above. Every spot counts the same (regions differ between rooms), the noise floor is the
  counter's, and no concentration is compared. `decision.roomMeasures` computes it and
  `decision_reference.room_measures` is its reference.
- **Parity** runs on each room's 80x30 trial with every plant of prompt 113 and the
  comparison's own (the hold ignored in its clean times) failing on each, and the converter's
  plant on each. The page's tests run on three data sets: the purpose-built trial, its product
  records, and the adapted trial with the page switched to it; `TestTheRooms` checks the
  switch and the comparison against the reference on both rooms.
- **Chrome** (T7, `rooms_*.png`): double-clicked with networking refused, the page made six
  requests, all its own files, threw nothing, and answered within 78 ms at the slowest
  (the best 50 on the product records).

![The comparison](probe114/rooms_comparison.png)

### The model (`56c99a9`)

REQ-D08 verbatim from the draft (sha256 checked as the prompt gives it), accepted, "Added
2026-12-15 (Alex)", satisfied by the page and by the reference. VC-D08 (test, machine of
record: `TestTheRooms`, `TestParity`, `tests/test_adapted_room.py`, records this report) and
VC-D08-I (inspection: the three screenshots). Bookkeeping: VC-D07 states the seventh plant and
both rooms; VC-U03 names the new test classes and the words of preamble a. `sysml_tool.py
all` validates with no error, and `views --check` passes.

## Decisions made along the way

Each is a detail under the charter's section 5, listed so the level above can see where
judgment was used.

1. **The branch was cut from `origin/main` without switching to main**: main is checked out in
   the strategy chat's worktree (`cfd_model`), so `git switch main` refuses.
2. **The commits' order.** The room's configuration and the predictions came before the
   preamble, so the device could be asked for early; the page and the model came before the
   flow solve while the device waited. The predictions were committed before any run of the
   adapted room on any grid.
3. **The adapted room has no door segment and no sensors.** A closed door is wall, which an
   edge with no segment already is; no sensor is installed in a converted room until the
   tools place one. The page starts such a room with the best layout of its placement count.
4. **The release's named spot** is the square centred on bench A's top, as the reference's is
   on the litho tool's; **the cabinet's spot** is the box against its left face with its lower
   edge at 1.5 m (lower-left corner 6.9, 1.5).
5. **ISO 7 by `iso_class: 7`**, the configuration's own form of the formula, so the limits
   are the standard's, not numbers typed in.
6. **"At least N"** rounds down, to whole seconds below two minutes and tenths of a minute
   above, so the bound is never later than the run shows.
7. **The stand rule's reach**: only a point no surface but a stand can hold is left out; a
   wall or furniture point below 0.5 m stays.
8. **The comparison's times** (60, 120, 300 s) and counts (1 to 8) are in `page.yaml`; every
   spot weighs the same.
9. **The adapted trial in CI runs to 15 s**: at 6 s no layout of the parity's cases sees two
   of its spots, so the budget plants could not bite.
10. **The page's demonstration data** for the adapted room is an 80x30 trial on a 0.5 m lattice
    with 30 s runs (`trial114.py`); the comparison's adapted column is that trial's until the
    product batch runs.
11. **Floors below the records** are refused by the box, so the tests of the level rule at
    such floors ask `answer` directly (`assert_answers`), checking the sentences, not the maps.

## Model feedback

For the strategy chat; nothing here was changed in the model's design elements.

1. **REQ-U03's example words** are "longer than 10 minutes"; the page now says "not shown clean
   within the run, at least N minutes" (preamble a), and **REQ-D06**'s statement says a spot not
   clean "shall be reported as longer than the run allows". Both read as the old words.
2. **REQ-U02** lists "the 10 minute cap" among the inputs shown; the adapted room's cap is
   30 minutes.
3. **`DecisionPage` and `ReleaseRecordPort`** describe one release record; the page now reads
   one record per configured room (REQ-D08). The part's documentation and the port's
   multiplicity say one.
4. **The candidate rule of preamble e** (no stand below 0.5 m in the decision tools) is in
   `page.yaml` and the code but in no requirement: REQ-D03 and REQ-D04 speak of "the mountable
   set", which the placement section's stand band (0.1 to 1.2 m) still defines as starting at
   0.1 m.
5. **REQ-D08's measures** do not say which spots count or how they weigh; the page weighs
   every spot the same because the rooms' regions differ. A sentence in the requirement would
   pin it.

## The definition of done

| Item | Method | Where it is shown |
|---|---|---|
| 1. Preamble a to f, each with its test or plant | test | T8: each of the preamble's plants caught by the tests it names, the controls clean |
| 2. The room's configuration against section 1 | test | `tests/test_adapted_room.py`; T8's two room plants |
| 3. The flow solve met its stopping rule, with pictures and description | demonstration; inspection | **Not met**: "The flow solve: stopped", T1, T2, T10 and the pictures |
| 4. The gate's table and the spacing; the projection committed alone | demonstration | **Not run** (stopped before it; `gate114.py` is ready) |
| 5. The page: switcher and comparison on both rooms, parity on both with each plant failing | test | `TestTheRooms`, `TestParity` (both rooms, eight page plants and the converter's each), T6, T7 |
| 6. REQ-D08 in the model; traceability green | test | `System-model/generated/REQUIREMENTS.md`, `RTM.md`, `RECONCILIATION.md`; `views --check` |
| 7. Predictions (a) and (b) scored | analysis | **Not scored**: (a) needs a converged flow, (b) the gate |
| 8. Counts on both platforms, Node tests, ruff, map, model | test | T9; below |
| 9. The batch command | | Not given: the batch needs a converged flow state |

## Checks run

- The whole Windows suite at `2de974b` with `CFD_REQUIRE_NODE=1`: 3,967 passed, 85 skipped, none
  failed (46 min). T9: 4,039 collected against main's 3,947; 100 ids added and 8 removed, the 8
  being `TestParity`'s ids renamed by their room parameter.
- Under WSL2 at `2de974b` with `CFD_REQUIRE_SYSML=1`: `tests/test_sysml_tool.py` (the kernel's
  tests among them), `tests/test_adapted_room.py` and `tests/test_decision_reference.py`, 257
  passed. Node is not installed under WSL2, so the page's Node tests run on Windows and in CI
  (`CFD_REQUIRE_NODE=1`); their Linux run is CI's, not run here.
- `ruff format --check .` and `ruff check .` clean; `gen_system_map.py --check` reports SYSTEM.md
  current; `sysml_tool.py all` and `views --check` pass; `tables114.py --check` clean.

## For Alex

1. **The adapted room's flow** does not settle on either grid; the decision on the room is the
   strategy chat's (above).
2. **The best four of the purpose-built room** now stand at 0.51 m, just above the new 0.5 m
   bound, beside the floor returns (T5): the bound moved them up, not away. If a counter at half a
   metre by a return is also impractical, the bound is the setting that moves this answer.
3. **The page's comparison** shows the adapted room from an 80x30 trial with 30 s runs: its
   column says what the trial shows, not the room's answer.

## Commands

The push and the pull request, when Alex chooses:

```bash
git push -u origin phase7/adapted-room
gh pr create --base main --head phase7/adapted-room --title "feat: add an adapted room and compare two rooms on the page" --body-file docs/prompts/pr-body-114.md
```

The page's data, both rooms (not committed): `python docs/reports/probe114/trial114.py data`.
The records of this report: `flow114.py`, `grid114.py`, `gate114.py`, `trial114.py`,
`page114.py`, `plants114.py`, `counts114.py` and `browser114.mjs` in `docs/reports/probe114/`,
each with its command in its docstring; `tables114.py` writes the tables.
