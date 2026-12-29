# Prompt 124: predictions for the two venting rooms' batches

Written 2026-12-29, after the gate's two flows and before any spot of either batch was run.
Not edited afterwards; the scores are in `docs/reports/failed_room.md`.

## What is scored

Each room's batch at one unit of release, every spot weighted alike, at the default noise floor
(706.7 particles per m3 of the 0.5 um channel). A layout covers a spot when one of its sensors
reads the floor. The best four are the greedy choice, in sample, from the points usable in the
room as designed. Clean times are from the release's start, a spot not shown clean counting as
longer than any that is.

| # | Quantity | As designed (407 spots) | After two failures (412 spots) |
|---|---|---|---|
| P1, P5 | Best four's in-sample coverage | 44%, range 40 to 49% | 66%, range 58 to 73% |
| P2, P6 | Configured four's coverage | 20%, range 16 to 25% | 42%, range 33 to 52% |
| P3, P7 | Median clean time | 40.5 s, range 38.0 to 43.5 s | 72 s, range 55 to 90 s |
| P4, P8 | Spots not shown clean | 16, range 12 to 24 | 90, range 75 to 110 |

## Where the numbers come from

A cheap estimate on the gate's flows: every spot's release marched at once on 160x60 with
first-order upwind faces and backward Euler steps, on the stored velocities and eddy viscosity
(the script is in the builder's scratch folder and no number of the report rests on it). The same
estimate on the default room, whose records exist, gives its bias. The strategy chat's own
estimates for the website had been read before these were written, so agreement with them is no
independent support.

| | Default, estimate | Default, records | As designed, estimate | Failed, estimate |
|---|---|---|---|---|
| Best four | 66% | 47% | 61% | 80% |
| Configured four | 35% | 20% | 35% | 57% |
| Median clean time | 48.5 s | 42.7 s | 44.5 s | 55.8 s |
| Not shown clean | 23 of 422 | 16 of 422 | 23 of 407 | 100 of 412 |

The estimate's added smearing widens every plume, so it sees too much: by 19 and 14 points of
coverage in the default room. The predictions take about that off.

## The mechanisms

- As designed, coverage (P1, P2): the filters' downflow still carries each release down a narrow
  column to the nearest return, so a sensor sees only what is released above it. The rack's fan
  stirs the air over the rack and draws from the aisle beside the door, and changes little
  elsewhere.
- As designed, clean time (P3, P4): the release lasts 30 s and the downflow needs about 10 s more
  to carry the last of it out. The spots not shown clean are those of the default room, in the
  still corner between the bench and the right wall and the eddy over the bench, which no vent
  reaches.
- After the failures, coverage (P5, P6): with no filter over x 3.4 to 4.8 m the air under the gap
  rises and turns over, and the aisles beside the litho tool have no return, so what is released
  there leaves only over the tools and through the two returns that are left. Dust spreads across
  the room, and a sensor on its way out sees more of the spots. The configured four hang near the
  ceiling, where dust now rises to them.
- After the failures, clean time (P7, P8): the aisles at x 2.3 to 3.2 m and 4.5 to 5.0 m become
  pockets that exchange air with the room only at their tops. Every release in them, about 70
  spots, drains slowly and is not shown clean, with the default room's corner beside them. The
  cheap estimate's smearing speeds that draining, so its median is taken as too short here, though
  it was too long in the default room.
