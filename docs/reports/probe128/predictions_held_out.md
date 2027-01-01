# Predictions: the planned layout on releases kept out of the choice (prompt 128, section 3)

Written before the script that computes them, and not edited after.

What I had seen when I wrote this: the shares in `probe126/states.json`, where both layouts are
scored on the releases they were chosen on, and the site's held-out shares for the default room
(`probe123/site_figures.json`: four sensors 46.9% in sample and 45.7% held out, eight 65.9% and
62.7%). I had not computed a held-out share of either layout compared here.

The draw: seed 122, the 407 shared release spots in five parts, 20 times over. Each layout is
chosen from the quick estimates on four parts and scored on the fifth in a room's full batch. The
planned layout is chosen over the 12 planned states, the normal layout on normal running alone.
A share is the mean over the 100 parts.

| # | Room | Sensors | Layout | In sample | Predicted held out | Range |
|---|---|---|---|---|---|---|
| H1 | default | 4 | planned | 42.0% | 41.2% | 39.5 to 42.5% |
| H2 | default | 4 | normal | 36.1% | 36.5% | 33.5 to 40.0% |
| H3 | designed | 4 | planned | 42.5% | 41.7% | 40.0 to 43.0% |
| H4 | designed | 4 | normal | 44.0% | 42.3% | 40.5 to 43.5% |
| H5 | failed | 4 | planned | 59.7% | 57.5% | 54.0 to 60.0% |
| H6 | failed | 4 | normal | 43.7% | 43.0% | 39.0 to 48.0% |
| H7 | default | 8 | planned | 62.4% | 60.3% | 58.0 to 62.0% |
| H8 | default | 8 | normal | 54.8% | 55.0% | 51.5 to 58.5% |
| H9 | designed | 8 | planned | 63.1% | 61.0% | 59.0 to 63.0% |
| H10 | designed | 8 | normal | 63.9% | 61.0% | 59.0 to 63.0% |
| H11 | failed | 8 | planned | 69.0% | 67.8% | 65.5 to 70.0% |
| H12 | failed | 8 | normal | 55.8% | 56.5% | 52.5 to 60.5% |

The differences, planned less normal, in points, each the mean over the same 100 parts:

| # | Room | Sensors | In sample | Predicted held out | Range |
|---|---|---|---|---|---|
| D1 | failed | 4 | +16.0 | +14.5 | +10.0 to +18.0 |
| D2 | designed | 4 | -1.5 | -0.6 | -2.0 to +1.0 |
| D3 | failed | 8 | +13.3 | +11.3 | +7.0 to +15.0 |
| D4 | designed | 8 | -0.7 | 0.0 | -1.5 to +1.5 |

Standard deviation over the 100 parts: 4 to 6.5 points for every share (D0). A part holds 81 or 82
spots, and a share near a half drawn from 81 has a standard deviation of 5.5 points.

## Why

- **A share falls when it is scored on releases the choice has not seen**, because the choice also
  fits the accidents of the spots it was made on. The default room's fall was 1.3 points with four
  sensors and 3.2 with eight.
- **The planned layout should fall less.** It is an average over 12 airflows, so one spot's
  accident counts for less. Its choice should also move less between parts.
- **The normal layout in a room it was not chosen for** has little of that advantage to lose. Its
  held-out share there depends more on which layout each part picks, so its range is wider and its
  centre close to, or a little above, the one layout's share in sample.
- **The gain after two failures should mostly survive.** It comes from a place the normal layout
  does not use, which serves many spots at once, and not from a few spots.

## What each outcome would mean

- D1 inside its range: the README's claim stands with a smaller number, and the held-out number
  goes first.
- D1 from 3 to 10: planning for failures still helps, and the published gain was mostly chosen on
  its own releases. The README has to say so.
- D1 below 3, or a gain in fewer than three quarters of the parts: the claim does not stand on
  unseen releases, and the README must stop making it.
- D2 above +1: planning costs nothing in normal running on unseen releases.
