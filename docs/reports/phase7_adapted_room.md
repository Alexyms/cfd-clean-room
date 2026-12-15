# Phase 7, step 5: an adapted room beside the purpose-built one

**Date:** 2026-12-15
**Prompt:** `docs/prompts/cc-prompt-114-adapted-room.md`, branch `phase7/adapted-room`
**Status:** predictions committed before the flow solve.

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
