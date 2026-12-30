# How fast can this laptop follow the air in a 3D room (prompt 125)

Branch `phase8/speed-probe` off main at `5aaa855`. The predictions below are prompt 125's
section 5, committed alone before any run. "4d" in them is that prompt's section 4d: the hours for
ten simulated minutes.

## Predictions (the strategy chat's, 2026-12-28)

| | Prediction | Why |
|---|---|---|
| P1 | 2.5 cm, single precision, flow alone: 0.05 to 0.25 s for a step with one pressure solve | About 2 KB moved per cell per step, against about 230 GB/s of memory |
| P2 | The pressure solve is more than half of it | It passes over the field tens of times; everything else a few times |
| P3 | Single precision is 2 to 4 times faster than double at 2.5 cm | The fields no longer fit the device's cache, so memory sets the pace, and half the bytes is a factor of two; double precision arithmetic adds the rest |
| P4 | Ten simulated minutes at 2.5 cm, best form, flow alone: 1 to 3 hours | P1 over about 40,000 steps, at a Courant number near 1. A scheme held to 0.5 doubles it |
| P5 | Cubes of 40 cost under 30 percent more than one grid; cubes of 16 cost more than that | A border of two cells is a small share of a large cube and a large share of a small one |

What the answer means, read from 4d with three carried quantities at 2.5 cm:

- **Three hours or less:** the first 3D room uses one cell size.
- **Three to ten hours:** the same, and refinement follows once the room is validated.
- **Over ten hours:** refinement is designed before the room is built.

P5 decides separately whether the 3D core stores its fields in cubes from its first line of code.
