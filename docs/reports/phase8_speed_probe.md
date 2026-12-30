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

## How it is scored (the builder, before any run of record)

Written after trial runs that tuned the program and before the runs whose records the tables
read. The trials were seen: at 5 and 2.5 cm in single precision a step needed three multigrid
cycles at 1e-4, and cubes of 40 already cost more than P5 allows.

**The gate.**

- *a and b, double precision:* the root-mean-square error of the velocity over all faces falls at an
  order of at least 1.8 at each halving of the cell, over 32, 64 and 128 cells a side, in every
  orientation and for both time schemes.
- *a and b, single precision:* the same from 32 to 64 cells, with both errors within 10 percent of
  double precision's. From there rounding may hold the error up, and the grid where it does is
  reported from runs at 256 and 512 cells.
- *c:* the residual of the answer the solver returns, formed again in double precision on the host,
  is at most the tolerance asked for: 1e-4 in both precisions and 1e-6 in double. In single
  precision at 1e-6 it is reported and not scored: a pressure held in single precision is itself
  rounded, by an amount whose residual grows as one over the cell size squared.
- *d:* the air each cell gains or loses in a step, summed in size over the room, is at most 1e-4 of
  the supply (REQ-T05's limit on lost particles, asked here of the air that carries them). The
  worst cell's is at most a thousandth of what one ceiling cell supplies. Supply and returns
  differ by at most 1e-4 of the supply; both are given velocities, so this checks their rounding
  and the room's openings, not the solve.

**The tolerance.** The loosest of the three at which the summed imbalance is at most a tenth of its
limit at every size and in both precisions: the margin of ten the transport solve's own leftover
is given (`leftover_share`, ADR-016).

**How the Courant limit is read.** The Courant number is dt / h times the largest, over the fluid
cells, of |u| + |v| + |w|, each the larger of the cell's two face speeds. A run holds its time step
fixed for 2,000 steps. The flow has grown if it blows up, or if over the last 500 steps the mean
kinetic energy is over 1.10 times the start's or the mean of that largest speed over 1.25 times the
start's. The limit is the largest Courant number tried below every one at which it grew.

**The carried quantity.** The core's limited scheme is stable to a Courant number of one half
(ADR-011 B). A flow step longer than that carries in as many passes as it takes to stay under it,
and the hours count them.
