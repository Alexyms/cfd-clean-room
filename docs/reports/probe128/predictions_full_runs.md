# Predictions: the bench raised 20 cm, by full simulation (prompt 128, section 2)

Written before the raised bench's flow was solved on the device and before any of its releases was
run, and not edited after. What I had seen: the designed room's full batch, the quick estimate of
both rooms (`spots.json`) and the estimate's flow. I had opened no full run of any changed room.

Clean times are seconds from the release's start, for a release of one unit. "Late" is over 120 s.
"Near the bench" is x from 6.2 m to the right wall, below y 2.0 m.

| # | Quantity | Predicted | Range |
|---|---|---|---|
| F1 | Of the 13 spots never shown clean before and not covered by the bench, how many are still not shown clean | 0 | 0 to 1 |
| F2 | The slowest spot near the bench | 75 s, in the gap behind it | 60 to 100 s |
| F3 | Of the 52 spots the estimate puts late or more than 20 s slower, how many it called right | 43 | 37 to 49 |
| F4 | Of the 83 spots, how many are late in the full run though the estimate puts them at 120 s or less | 0 | 0 to 2 |
| F5 | The slowest of the 6 spots under the raised bench | 38 s | 28 to 55 s |
| F6 | The largest loss of a spot that was under 120 s before | 38 s | 22 to 60 s |
| F7 | The slowest of all 83 spots | 255 s, under the ceiling by a side wall | 225 to 290 s |

A call of the estimate is right when the full runs show the same: a spot it puts late is late in the
full run, and a spot it puts more than 20 s slower is more than 20 s slower between the two full
runs. A spot with both reasons needs both.

## Why

- **F1, F2.** As designed, the gap behind the bench is a pocket with no way through. In the solved
  flow about 0.006 m^2/s goes in at its top and the same comes out, so dust leaves it only by
  spreading. With the bench raised, about 0.108 m^2/s goes down the gap and out under the bench to
  the floor return at x 5.7 to 6.3 m. That changes the gap's air every three seconds or so. What
  stays slow there is a turning eddy beside the jet, which the estimate clears in 80 s. The full
  batches cleared about 7% sooner than the estimate near 80 to 130 s.
- **F3.** The estimate's late spots away from the bench did not move between the two rooms, and six
  of the 41 were 113 to 119 s in the designed room's full batch. Those six are the likely wrong
  calls. Of the 11 slower spots, two or three are only just past 20 s.
- **F4.** The estimate has run late, not early, in all three rooms.
- **F5.** The dust released under the bench is in the jet that leaves by the return beside it.
- **F6.** The air over the bench now turns down into the gap, and dust that used to leave by the
  hood is carried through it first. That costs the spots above and beside the bench 20 to 45 s.
- **F7.** The slow spots under the ceiling beside the two side walls are outside the filters' span.
  The bench does not reach them.

## What each outcome would mean for the claim

The claim: raising the bench clears the pocket, and moves no comparable problem elsewhere.

- F1 at 0, F2 and F6 inside their ranges: the claim stands for the spots run, in this 2D slice.
- F1 at 1 or more near the bench: the bench does not clear the whole pocket. The spot is reported
  and the claim is not made.
- F2 over 120 s: the pocket is faster but still among the room's slow places, and "clears" is too
  strong.
- F4 above 2, or F6 over 60 s: the estimate misses losses the full runs show. The spots that were
  not run can then not be taken from it, and the second half of the claim falls.
- F3 under 37: the estimate sorts changes but should not be quoted for single spots.
