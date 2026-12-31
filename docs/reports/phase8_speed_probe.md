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

## Results

The gate holds in both precisions and each planted fault is caught. In single precision the 2.5 cm
room, with three carried quantities, falls under the three hours below which the first 3D room uses
one cell size ("The answer" and "The decision these numbers point to"). In double precision it does
not. Two of the five predictions held.

<!-- table predictions -->
|  | Predicted | Measured | Score |
| --- | --- | --- | --- |
| P1 | 0.05 to 0.25 s a step | 0.024 s | **missed** |
| P2 | Pressure over half | 81% | held |
| P3 | Single 2 to 4 times faster | 3.05 times | held |
| P4 | 1 to 3 hours | 0.77 hours | **missed** |
| P5 | Cubes of 40 under 30%, cubes of 16 more | 40: 60% and 42%; 16: 129% and 97% | **missed** |
<!-- end predictions -->

Why three missed:

- **P1**, too slow a guess. It took the bytes a step moves from a pressure solve that passes over the
  field tens of times. The solve needs three cycles, so a step moves a fraction of that. At the
  memory rate P1 assumed, the measured times allow:

<!-- table moved -->
| 2.5 cm, single, two-step | ms | Bytes per cell |
| --- | --- | --- |
| The step | 23.8 | 594 |
| Its pressure | 19.6 | 489 |
<!-- end moved -->

- **P4**, too slow a guess, by less. Its step was too slow for P1's reason, and its count of steps
  was too low for the two-step scheme: the Courant number here adds the three directions, so it is
  set by the largest sum of speeds in the room, several times the speed at a return. The two
  errors partly cancel. The best form is the three-stage scheme: three solves a step, but a step long
  enough to pay for them.
- **P5**, too cheap a guess. It counted the values in a cube's border. The copies cost more than
  their share of values (4f).

### The program

`docs/reports/probe125/` holds it, linked to nothing in `core/`: `device125.cuh` (a launch over an
index range, a reduction, the date clock), `momentum125.cuh` (the arithmetic of one velocity face),
`pressure125.cuh` (multigrid), `flow125.cuh` (the step), `room125.cuh` and `room125.txt` (the room),
and three programs: `gate125.cu`, `room125.cu` and `blocks125.cu`. `queue125.sh` makes every run and
`tables125.py` every table here.

- **The step.** The last pressure's gradient is part of the predicted velocity, and the solve finds
  the change of pressure alone, starting from zero. A tolerance is therefore relative to the
  divergence that change must remove, which is a stricter reading than one relative to the whole
  pressure's right side.
- **The multigrid.** One V-cycle with two red-black sweeps before and after each coarser level.
  Coarser levels hold the open share of each face, so the boxes are part of every level. A side
  whose cell count is odd but divisible by three is coarsened by three, which the room's 15 cells
  of height need. The coarsest level, at most 1,500 cells, is solved by a dense inverse.
- **The walls.** Air sticks to walls, boxes and the ceiling. Nothing models the thin layer at a
  wall, which these cells do not resolve. Over a return the air keeps its sideways velocity as it
  leaves. The first trial held it at zero there, as a wall does, and sideways momentum piled up at
  the returns to many times any real speed; the gate's boxes have no returns, so only the room
  could show it.
- **The eddy viscosity** is the Smagorinsky model's with a constant of 0.1, formed once a step.

### The room

8 x 6 x 3 m, 0.45 m/s down over the whole ceiling. Five return strips cross the floor's whole
depth: x 0.30 to 1.30, 2.40 to 3.10, 4.60 to 4.95, 5.70 to 6.30 and 7.70 to 8.00 m, 2.95 m wide
together, so that they draw at 1.220 m/s against the default room's 1.227 m/s. The boxes have the
default room's lengths and heights and depths chosen here (`room125.txt`):

| Box | x, m | y (depth), m | z (height), m |
|---|---|---|---|
| Server rack | 1.5 to 2.3 | 1.0 to 2.2 | 0 to 2.0 |
| Litho tool | 3.2 to 4.5 | 1.5 to 4.0 | 0 to 2.0 |
| Etch chamber | 5.0 to 5.6 | 3.0 to 4.0 | 0 to 2.0 |
| Hood bench | 6.4 to 7.6 | 2.5 to 4.5 | 0 to 0.9 |

The default room's exhaust hood and the vents in its machines are left out.

<!-- table memory -->
| Cell | Precision | Grid | Cells | Bytes per cell | Held, GiB | Free at the start, GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | 160 x 120 x 60 | 1,152,000 | 89 | 0.10 | 6.89 |
| 5 cm | double | 160 x 120 x 60 | 1,152,000 | 172 | 0.18 | 6.89 |
| 2.5 cm | single | 320 x 240 x 120 | 9,216,000 | 82 | 0.71 | 6.89 |
| 2.5 cm | double | 320 x 240 x 120 | 9,216,000 | 158 | 1.36 | 6.89 |
| 1.67 cm | single | 480 x 360 x 180 | 31,104,000 | 81 | 2.35 | 6.89 |
| 1.67 cm | double | 480 x 360 x 180 | 31,104,000 | 156 | 4.52 | 6.89 |
<!-- end memory -->

### 0. The gate

Checks a and b, the error at the end of each run over the exact flow's size:

<!-- table gate_flow -->
| Check | Scheme | Precision | 32 cells | 64 | 128 | Orders | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a, orientation 0 | Two-step | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| a, orientation 1 | Two-step | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| a, orientation 2 | Two-step | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| b | Two-step | double | 1.6e-03 | 4.0e-04 | 1.0e-04 | 2.00, 2.00 | holds |
| a, orientation 0 | Three-stage | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| a, orientation 1 | Three-stage | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| a, orientation 2 | Three-stage | double | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| b | Three-stage | double | 1.6e-03 | 4.0e-04 | 1.0e-04 | 2.00, 2.00 | holds |
| a, orientation 0 | Two-step | single | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.01 | holds |
| a, orientation 1 | Two-step | single | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| a, orientation 2 | Two-step | single | 8.0e-05 | 2.0e-05 | 5.0e-06 | 2.00, 2.00 | holds |
| b | Two-step | single | 1.6e-03 | 4.0e-04 | 1.0e-04 | 2.00, 2.00 | holds |
| a, orientation 0 | Three-stage | single | 8.0e-05 | 2.0e-05 | 5.5e-06 | 1.99, 1.87 | holds |
| a, orientation 1 | Three-stage | single | 8.0e-05 | 2.0e-05 | 5.5e-06 | 2.00, 1.87 | holds |
| a, orientation 2 | Three-stage | single | 8.0e-05 | 2.0e-05 | 5.5e-06 | 1.99, 1.87 | holds |
| b | Three-stage | single | 1.6e-03 | 4.0e-04 | 1.0e-04 | 2.00, 2.00 | holds |
<!-- end gate_flow -->

Where rounding stops the fall in single precision (check a, orientation 0, two-step):

<!-- table gate_floor -->
| Cells a side | Error | Order |
| --- | --- | --- |
| 32 | 8.0e-05 |  |
| 64 | 2.0e-05 | 2.00 |
| 128 | 5.0e-06 | 2.01 |
| 256 | 2.5e-06 | 0.98 |
| 512 | 3.2e-06 | -0.32 |
<!-- end gate_floor -->

Rounding holds the error up from 256 cells a side. The error it leaves there is far below what the
2.5 cm room's own cells leave out, so it does not decide the precision.

Check c, on the room's box without its machines, x = cos(pi x) cos(pi y) cos(pi z):

<!-- table gate_pressure -->
| Solver | Cell | Precision | Asked | Cycles | Residual, in the solve | Residual, of the answer | Error | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Conjugate gradients | 5 cm | single | 1e-4 | 4 | 1.6e-05 | 1.7e-05 | 2.1e-03 | holds |
| Conjugate gradients | 5 cm | single | 1e-6 | 5 | 8.0e-07 | 6.1e-06 | 2.1e-03 | not scored |
| Conjugate gradients | 5 cm | double | 1e-4 | 4 | 1.6e-05 | 1.6e-05 | 2.1e-03 | holds |
| Conjugate gradients | 5 cm | double | 1e-6 | 5 | 8.0e-07 | 8.0e-07 | 2.1e-03 | holds |
| Conjugate gradients | 2.5 cm | single | 1e-4 | 4 | 1.9e-05 | 3.0e-05 | 5.1e-04 | holds |
| Conjugate gradients | 2.5 cm | single | 1e-6 | 6 | 5.4e-08 | 2.5e-05 | 5.1e-04 | not scored |
| Conjugate gradients | 2.5 cm | double | 1e-4 | 4 | 1.9e-05 | 1.9e-05 | 5.1e-04 | holds |
| Conjugate gradients | 2.5 cm | double | 1e-6 | 6 | 5.4e-08 | 5.4e-08 | 5.1e-04 | holds |
| Conjugate gradients | 1.67 cm | single | 1e-4 | 5 | 1.3e-05 | 5.7e-05 | 2.3e-04 | holds |
| Conjugate gradients | 1.67 cm | single | 1e-6 | 7 | 8.7e-07 | 6.0e-05 | 2.3e-04 | not scored |
| Conjugate gradients | 1.67 cm | double | 1e-4 | 5 | 1.3e-05 | 1.3e-05 | 2.3e-04 | holds |
| Conjugate gradients | 1.67 cm | double | 1e-6 | 7 | 8.7e-07 | 8.7e-07 | 2.3e-04 | holds |
| Multigrid alone | 5 cm | single | 1e-4 | 6 | 6.6e-05 | 6.6e-05 | 2.0e-03 | holds |
| Multigrid alone | 5 cm | single | 1e-6 | 9 | 4.7e-07 | 6.7e-06 | 2.1e-03 | not scored |
| Multigrid alone | 5 cm | double | 1e-4 | 6 | 6.6e-05 | 6.6e-05 | 2.0e-03 | holds |
| Multigrid alone | 5 cm | double | 1e-6 | 9 | 4.7e-07 | 4.7e-07 | 2.1e-03 | holds |
| Multigrid alone | 2.5 cm | single | 1e-4 | 6 | 7.2e-05 | 7.5e-05 | 4.7e-04 | holds |
| Multigrid alone | 2.5 cm | single | 1e-6 | 9 | 5.3e-07 | 2.7e-05 | 5.1e-04 | not scored |
| Multigrid alone | 2.5 cm | double | 1e-4 | 6 | 7.2e-05 | 7.2e-05 | 4.7e-04 | holds |
| Multigrid alone | 2.5 cm | double | 1e-6 | 9 | 5.3e-07 | 5.3e-07 | 5.1e-04 | holds |
| Multigrid alone | 1.67 cm | single | 1e-4 | 8 | 3.5e-05 | 6.7e-05 | 2.1e-04 | holds |
| Multigrid alone | 1.67 cm | single | 1e-6 | 11 | 8.7e-07 | 6.5e-05 | 2.3e-04 | not scored |
| Multigrid alone | 1.67 cm | double | 1e-4 | 8 | 3.5e-05 | 3.5e-05 | 2.1e-04 | holds |
| Multigrid alone | 1.67 cm | double | 1e-6 | 11 | 8.6e-07 | 8.6e-07 | 2.3e-04 | holds |
<!-- end gate_pressure -->

In single precision the residual of the answer stops falling well above 1e-6 on every grid, whatever
is asked. That is the rounding of the stored pressure, as the scoring says. The step avoids it by
solving for the change of pressure and by reading the residual it carries through the solve.

Check d, after the timing runs of section 4, at the timed Courant numbers and the chosen tolerance:

<!-- table gate_mass -->
| Cell | Precision | Scheme | Worst cell, of the supply | Worst cell, of one ceiling cell's supply | Summed, of the supply | Supplied less leaving, of the supply | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | Two-step | 1.3e-09 | 2.5e-05 | 6.8e-06 | 8.3e-09 | holds |
| 5 cm | double | Two-step | 1.4e-09 | 2.7e-05 | 5.9e-06 | -2.1e-13 | holds |
| 5 cm | single | Three-stage | 3.3e-09 | 6.3e-05 | 1.7e-05 | 8.3e-09 | holds |
| 5 cm | double | Three-stage | 4.5e-09 | 8.6e-05 | 1.7e-05 | -2.1e-13 | holds |
| 2.5 cm | single | Two-step | 2.4e-10 | 1.8e-05 | 7.4e-06 | 8.3e-09 | holds |
| 2.5 cm | double | Two-step | 2.6e-10 | 2.0e-05 | 4.4e-06 | 1.0e-12 | holds |
| 2.5 cm | single | Three-stage | 9.8e-10 | 7.6e-05 | 1.8e-05 | 8.3e-09 | holds |
| 2.5 cm | double | Three-stage | 9.4e-10 | 7.2e-05 | 1.5e-05 | 1.0e-12 | holds |
| 1.67 cm | single | Two-step | 1.1e-10 | 1.9e-05 | 8.9e-06 | 8.3e-09 | holds |
| 1.67 cm | double | Two-step | 1.2e-10 | 2.1e-05 | 4.3e-06 | -4.5e-12 | holds |
| 1.67 cm | single | Three-stage | 4.4e-10 | 7.7e-05 | 1.9e-05 | 8.3e-09 | holds |
| 1.67 cm | double | Three-stage | 4.4e-10 | 7.6e-05 | 1.5e-05 | -4.5e-12 | holds |
<!-- end gate_mass -->

The planted faults, in double precision with the two-step scheme; "d" is the 5 cm room:

<!-- table faults -->
| Planted fault | a (least order) | b (least order) | c | d |
| --- | --- | --- | --- | --- |
| Advection times 0.9 | holds (2.00) | **fails** (0.01) | holds | holds |
| Viscosity times 0.9 | **fails** (0.00) | **fails** (0.05) | holds | holds |
| No pressure gradient in direction 1 | **fails** (-0.01) | holds (1.97) | holds | **fails** |
<!-- end faults -->

Each fault fails at least one check, and no single check catches all three. The vortex of (a) does
not see a scaled advection term, because there that term is balanced by the pressure alone and the
flow is unchanged; (b) is what catches it. (b) does not see the missing pressure gradient by its
order, and (a) and (d) do. (c) catches none: it tests the solver, which no fault touches.

Two checks the prompt did not ask for. The time schemes' order, on check b's flow with its force
left out, so that it changes:

<!-- table gate_time -->
| Scheme | Step against half | Half against quarter | Order |
| --- | --- | --- | --- |
| Two-step | 2.0e-04 | 4.9e-05 | 2.00 |
| Three-stage | 1.0e-06 | 1.3e-07 | 3.00 |
<!-- end gate_time -->

The carried quantity, on the vortex held still and carrying a function of its stream function, whose
exact answer is its start (between 0 and 1):

<!-- table gate_carried -->
| Precision | 32 cells | 64 | 128 | Orders | Change of the total | Range |
| --- | --- | --- | --- | --- | --- | --- |
| single | 8.0e-03 | 2.8e-03 | 9.8e-04 | 1.51, 1.51 | 1.5e-07 | 0.0004 to 0.9997 |
| double | 8.0e-03 | 2.8e-03 | 9.8e-04 | 1.51, 1.51 | 4.5e-14 | 0.0004 to 0.9997 |
<!-- end gate_carried -->

Its limiter is the core's formula multiplied through so that it divides by nothing. On a million
random triples the two agree to rounding (`limiter_difference` in the records).

### 4a. The time of a step

Milliseconds, medians of five stretches. The parts are from stretches of their own, in which the
device is waited for after each part. "Spread" is the slowest stretch less the fastest, over the
median.

<!-- table steps -->
| Cell | Precision | Scheme | Step, ms | Spread | Advection and viscosity | Eddy viscosity | Pressure | Correction | Pressure's share | Cycles | Carried quantity, one pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | Two-step | 3.01 | 3% | 0.316 | 0.139 | 2.76 | 0.25 | 80% | 3 | 0.0877 |
| 5 cm | double | Two-step | 9.3 | 9% | 1.78 | 0.684 | 6.44 | 0.426 | 69% | 3 | 1.43 |
| 5 cm | single | Three-stage | 8.4 | 9% | 0.89 | 0.0963 | 6.77 | 0.648 | 81% | 9 | 0.0844 |
| 5 cm | double | Three-stage | 25.9 | 4% | 5.37 | 0.698 | 19.6 | 1.31 | 73% | 9 | 1.42 |
| 2.5 cm | single | Two-step | 23.8 | 2% | 2.17 | 0.82 | 19.6 | 1.54 | 81% | 3 | 0.837 |
| 2.5 cm | double | Two-step | 72.5 | 1% | 12.9 | 4.44 | 52.6 | 2.95 | 72% | 3 | 9.66 |
| 2.5 cm | single | Three-stage | 70.8 | 3% | 6.59 | 0.838 | 58.9 | 4.64 | 83% | 9 | 0.834 |
| 2.5 cm | double | Three-stage | 209 | 0% | 38.7 | 4.48 | 158 | 8.71 | 75% | 9 | 9.65 |
| 1.67 cm | single | Two-step | 86.4 | 1% | 7.06 | 2.36 | 72 | 4.9 | 83% | 3 | 2.69 |
| 1.67 cm | double | Two-step | 242 | 1% | 42.2 | 14.3 | 176 | 9.34 | 73% | 3 | 28.5 |
| 1.67 cm | single | Three-stage | 254 | 0% | 21.3 | 2.31 | 216 | 14.7 | 85% | 9 | 2.69 |
| 1.67 cm | double | Three-stage | 697 | 0% | 127 | 14.3 | 528 | 28.1 | 76% | 9 | 28.5 |
<!-- end steps -->

Pressure is most of every step. Double precision slows the parts unequally: the pressure, which
mostly moves memory, the least, then the advection, and the carried quantity, which does the most
arithmetic for each value, by far the most. This device does double precision arithmetic at a small
fraction of its single precision rate, so in double the arithmetic sets the pace and not the
memory. P3 held because pressure is most of the step.

### 4b. The pressure solve

Which solver, at 1e-4 in single precision; cycles a step, then the pressure's milliseconds a step:

<!-- table solver -->
| Cell | Solver | 1 sweep: cycles, ms | 2 sweeps | 3 sweeps |
| --- | --- | --- | --- | --- |
| 5 cm | Conjugate gradients | 5.0, 4.24 | 3.0, 3.41 | 3.0, 4.11 |
| 5 cm | Multigrid alone | 8.0, 4.29 | 4.0, 3.32 | 3.0, 4.32 |
| 2.5 cm | Conjugate gradients | 5.0, 31.5 | 3.0, 24.5 | 3.0, 32.1 |
| 2.5 cm | Multigrid alone | 9.0, 38.4 | 4.0, 27.4 | 3.0, 26.8 |
| 1.67 cm | Conjugate gradients | 6.0, 124 | 4.0, 115 | 3.0, 112 |
| 1.67 cm | Multigrid alone | 9.0, 139 | 4.0, 95.5 | 3.0, 96.2 |
<!-- end solver -->

Two sweeps are the program's fixed choice, made in the trials. At two sweeps multigrid alone is the
faster by the product of the three sizes' times, which is how `tables125.py` picks it, and
everything in 4a, 4d and 4e runs it. The order is not the same at every size: conjugate gradients
are the faster at 2.5 cm in this table. At the tolerance chosen below multigrid needs one cycle
fewer than here, and then its time at 2.5 cm (4a) is under both. The tolerance and Courant runs
used conjugate gradients.

This table is the second run of the comparison. During the first, other programs on the laptop were
using several processor cores, though not the device, and the same work took longer:

<!-- table busy -->
| Cell | Solver | Busy, ms | Quiet, ms | Ratio |
| --- | --- | --- | --- | --- |
| 5 cm | Conjugate gradients | 5.47 | 3.41 | 1.61 |
| 5 cm | Multigrid alone | 5.42 | 3.32 | 1.63 |
| 2.5 cm | Conjugate gradients | 33.4 | 24.5 | 1.36 |
| 2.5 cm | Multigrid alone | 33.2 | 27.4 | 1.21 |
| 1.67 cm | Conjugate gradients | 122 | 115 | 1.07 |
| 1.67 cm | Multigrid alone | 99.3 | 95.5 | 1.04 |
<!-- end busy -->

The device waits for the processor between launches, so small grids suffer most. A night's run on
this laptop is only as fast as these tables if the laptop is left alone.

The tolerance:

<!-- table tolerance -->
| Cell | Precision | Tolerance | Cycles a step | Most in a solve | Worst cell, of the supply | Worst cell, of one ceiling cell's supply | Summed, of the supply |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | 1e-3 | 3.0 | 3 | 4.4e-11 | 8.5e-07 | 1.9e-06 |
| 5 cm | single | 1e-4 | 3.0 | 3 | 4.4e-11 | 8.5e-07 | 1.9e-06 |
| 5 cm | single | 1e-6 | 5.0 | 5 | 2.8e-11 | 5.3e-07 | 1.9e-06 |
| 5 cm | double | 1e-3 | 3.0 | 3 | 3.7e-11 | 7.2e-07 | 2.2e-07 |
| 5 cm | double | 1e-4 | 3.0 | 3 | 3.7e-11 | 7.2e-07 | 2.2e-07 |
| 5 cm | double | 1e-6 | 5.0 | 5 | 1.8e-13 | 3.4e-09 | 1.4e-09 |
| 2.5 cm | single | 1e-3 | 3.0 | 3 | 1.7e-11 | 1.3e-06 | 3.6e-06 |
| 2.5 cm | single | 1e-4 | 3.0 | 3 | 1.7e-11 | 1.3e-06 | 3.6e-06 |
| 2.5 cm | single | 1e-6 | 5.0 | 5 | 7.5e-12 | 5.8e-07 | 3.6e-06 |
| 2.5 cm | double | 1e-3 | 3.0 | 3 | 1.4e-11 | 1.1e-06 | 2.2e-07 |
| 2.5 cm | double | 1e-4 | 3.0 | 3 | 1.4e-11 | 1.1e-06 | 2.2e-07 |
| 2.5 cm | double | 1e-6 | 5.0 | 5 | 3.8e-14 | 2.9e-09 | 6.6e-10 |
| 1.67 cm | single | 1e-3 | 3.0 | 3 | 1.3e-11 | 2.3e-06 | 5.3e-06 |
| 1.67 cm | single | 1e-4 | 4.0 | 4 | 4.4e-12 | 7.6e-07 | 5.2e-06 |
| 1.67 cm | single | 1e-6 | 6.0 | 6 | 3.7e-12 | 6.4e-07 | 5.2e-06 |
| 1.67 cm | double | 1e-3 | 3.0 | 3 | 1.2e-11 | 2.1e-06 | 3.6e-07 |
| 1.67 cm | double | 1e-4 | 4.0 | 4 | 1.9e-12 | 3.3e-07 | 6.6e-08 |
| 1.67 cm | double | 1e-6 | 6.0 | 6 | 3.4e-14 | 5.9e-09 | 1.6e-09 |
<!-- end tolerance -->

The rule set beforehand picks 1e-3. At the two larger cell sizes it changes nothing: the solve
passes 1e-3 and 1e-4 in the same cycle. In single precision a tighter tolerance buys no better
balance, because the rounding of the velocities sets what is left.

The rule was read at a small time step, and what a step leaves grows with its length. At the timed
Courant numbers the three-stage scheme leaves more than the tenth of the limit the rule asked
for, though the limit itself holds with room to spare (check d). So the timed form was run again at
1e-4, which restores the margin at the cost of one more cycle a solve:

<!-- table tight -->
| Cell | Scheme | Tolerance | Cycles a step | Summed, of the supply | Step, ms | Hours, with three carried quantities |
| --- | --- | --- | --- | --- | --- | --- |
| 5 cm | Two-step | 1e-3 | 3 | 6.8e-06 | 3.01 | 0.05 |
| 5 cm | Two-step | 1e-4 | 4 | 2.3e-06 | 3.5 | 0.06 |
| 5 cm | Three-stage | 1e-3 | 9 | 1.7e-05 | 8.4 | 0.04 |
| 5 cm | Three-stage | 1e-4 | 12 | 3.6e-06 | 10.1 | 0.05 |
| 2.5 cm | Two-step | 1e-3 | 3 | 7.4e-06 | 23.8 | 1.10 |
| 2.5 cm | Two-step | 1e-4 | 4 | 3.9e-06 | 29.8 | 1.33 |
| 2.5 cm | Three-stage | 1e-3 | 9 | 1.8e-05 | 70.8 | 0.94 |
| 2.5 cm | Three-stage | 1e-4 | 12 | 5.2e-06 | 88.8 | 1.13 |
| 1.67 cm | Two-step | 1e-3 | 3 | 8.9e-06 | 86.4 | 6.24 |
| 1.67 cm | Two-step | 1e-4 | 4 | 5.6e-06 | 110 | 7.65 |
| 1.67 cm | Three-stage | 1e-3 | 9 | 1.9e-05 | 254 | 5.26 |
| 1.67 cm | Three-stage | 1e-4 | 12 | 7.0e-06 | 323 | 6.46 |
<!-- end tight -->

The answer below keeps 1e-3, as the rule says. At 1e-4 its conclusion is the same.

### 4c. The largest Courant number

<!-- table courant -->
| Cell | Precision | Scheme | Courant number asked | Steps | Energy, end over start | Largest speed, end over start | Courant number, mean of the run | The flow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | Two-step | 0.6 | 2,000 | 0.997 | 1.01 | 0.60 | steady |
| 5 cm | single | Two-step | 0.8 | 2,000 | 0.997 | 1.00 | 0.80 | steady |
| 5 cm | single | Two-step | 1.0 | 2,000 | 0.998 | 1.00 | 1.00 | steady |
| 5 cm | single | Two-step | 1.1 | 2,000 | 0.998 | 1.02 | 1.12 | steady |
| 5 cm | single | Two-step | 1.2 | 2,000 | 0.998 | 1.12 | 1.38 | steady |
| 5 cm | single | Two-step | 1.3 | 150 |  |  |  | blew up |
| 5 cm | single | Three-stage | 2.0 | 2,000 | 0.997 | 1.00 | 2.00 | steady |
| 5 cm | single | Three-stage | 2.5 | 2,000 | 0.997 | 1.00 | 2.49 | steady |
| 5 cm | single | Three-stage | 3.0 | 2,000 | 0.996 | 1.00 | 3.00 | steady |
| 5 cm | single | Three-stage | 3.5 | 2,000 | 0.997 | 1.00 | 3.49 | steady |
| 5 cm | single | Three-stage | 4.0 | 2,000 | 0.996 | 1.00 | 4.01 | steady |
| 5 cm | single | Three-stage | 4.5 | 30 |  |  |  | blew up |
| 5 cm | double | Two-step | 1.0 | 2,000 | 0.998 | 1.01 | 1.01 | steady |
| 5 cm | double | Two-step | 1.1 | 2,000 | 0.998 | 1.02 | 1.12 | steady |
| 5 cm | double | Two-step | 1.2 | 2,000 | 0.998 | 1.11 | 1.35 | steady |
| 5 cm | double | Two-step | 1.3 | 150 |  |  |  | blew up |
| 2.5 cm | single | Two-step | 0.8 | 2,000 | 1.001 | 1.00 | 0.81 | steady |
| 2.5 cm | single | Two-step | 1.0 | 2,000 | 1.001 | 1.03 | 1.03 | steady |
| 2.5 cm | single | Two-step | 1.1 | 890 |  |  |  | blew up |
| 2.5 cm | single | Three-stage | 2.5 | 2,000 | 1.001 | 1.01 | 2.52 | steady |
| 2.5 cm | single | Three-stage | 3.0 | 2,000 | 1.001 | 1.00 | 3.02 | steady |
| 2.5 cm | single | Three-stage | 3.5 | 2,000 | 1.001 | 1.00 | 3.52 | steady |
| 2.5 cm | single | Three-stage | 4.0 | 30 |  |  |  | blew up |
| 1.67 cm | single | Two-step | 0.8 | 2,000 | 1.000 | 1.01 | 0.81 | steady |
| 1.67 cm | single | Three-stage | 2.8 | 2,000 | 1.000 | 1.01 | 2.82 | steady |
<!-- end courant -->

<!-- table limits -->
| Cell | Scheme | Largest without growth | Grew at | Timed at |
| --- | --- | --- | --- | --- |
| 5 cm | Two-step | 1.2 | 1.3 | 0.96 |
| 5 cm | Three-stage | 4 | 4.5 | 3.20 |
| 2.5 cm | Two-step | 1 | 1.1 | 0.80 |
| 2.5 cm | Three-stage | 3.5 | 4 | 2.80 |
<!-- end limits -->

Each limit is only as fine as the numbers tried, and all but one were climbed in single precision:
in double, only the two-step scheme at 5 cm was. At 5 cm the two-step scheme's largest speed had
already begun to rise at its limit, without crossing the growth threshold. The 1.67 cm grid was not
climbed: it was run for 2,000 steps at the Courant numbers it is timed at, 80 percent of the lower
of the other two grids' limits, and was steady at both.

**The three-stage limit is higher than theory gives for a uniform flow**, the square root of three.
The largest speeds in this room are in a few cells at the edges of the returns, and my reading is
that the rest of the room, far slower, stays stable while air leaves those cells before anything
grows there. That was not tested. A room with fast air over a wide region would have to run closer
to the theoretical limit, and "The decision" gives the hours if it did.

### 4d. The answer

Hours of this laptop's time for ten simulated minutes, at 80 percent of the largest Courant number.
Particles are not in these hours, and neither is anything written to disk.

<!-- table answer -->
| Cell | Precision | Scheme | Courant number | Time step, ms | Steps | Passes a step for each carried quantity | Hours, flow alone | Hours, with three carried quantities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 cm | single | Two-step | 0.96 | 11.34 | 52,923 | 2 | 0.04 | 0.05 |
| 5 cm | double | Two-step | 0.96 | 11.34 | 52,923 | 2 | 0.14 | 0.26 |
| 5 cm | single | Three-stage | 3.20 | 37.79 | 15,877 | 7 | 0.04 | 0.04 |
| 5 cm | double | Three-stage | 3.20 | 37.79 | 15,877 | 7 | 0.11 | 0.25 |
| 2.5 cm | single | Two-step | 0.80 | 4.37 | 137,454 | 2 | 0.91 | 1.10 |
| 2.5 cm | double | Two-step | 0.80 | 4.37 | 137,454 | 2 | 2.77 | 4.98 |
| 2.5 cm | single | Three-stage | 2.80 | 15.28 | 39,273 | 6 | 0.77 | 0.94 |
| 2.5 cm | double | Three-stage | 2.80 | 15.28 | 39,273 | 6 | 2.28 | 4.17 |
| 1.67 cm | single | Two-step | 0.80 | 2.74 | 218,970 | 2 | 5.26 | 6.24 |
| 1.67 cm | double | Two-step | 0.80 | 2.74 | 218,970 | 2 | 14.71 | 25.11 |
| 1.67 cm | single | Three-stage | 2.80 | 9.59 | 62,563 | 6 | 4.41 | 5.26 |
| 1.67 cm | double | Three-stage | 2.80 | 9.59 | 62,563 | 6 | 12.11 | 21.04 |
<!-- end answer -->

The three-stage scheme is the best form at every size and precision. It takes three solves a step
and gains more than that in the length of the step. Its carried quantities need several passes a
step to stay within their own limit, and the hours count them. Those passes are cheap beside the
pressure in single precision and dear in double.

### 4e. Twenty minutes at 2.5 cm

<!-- table long_whole -->
| Minutes | Steps | Simulated, s | Step, ms, over the run | Slowest window over fastest | Hours for ten simulated minutes at this rate |
| --- | --- | --- | --- | --- | --- |
| 20.1 | 16,446 | 251 | 73.2 | 130% | 0.80 |
<!-- end long_whole -->

<!-- table long -->
| Minutes | Step, ms, median | Slowest 15 s | Clock, MHz, median | Clock, lowest | Power, W, median | Power, lowest | Hottest, C | Largest speed, m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 to 2 | 72.4 | 160 | 2550 | 2550 | 86 | 46 | 74 | 4.68 |
| 2 to 4 | 76.2 | 157 | 2550 | 2550 | 86 | 46 | 76 | 4.55 |
| 4 to 6 | 71.4 | 73.1 | 2550 | 2550 | 87 | 45 | 75 | 4.60 |
| 6 to 8 | 70.8 | 71.9 | 2550 | 2550 | 88 | 80 | 76 | 4.56 |
| 8 to 10 | 71.1 | 71.5 | 2550 | 2550 | 87 | 82 | 76 | 4.65 |
| 10 to 12 | 70.4 | 81.8 | 2550 | 2550 | 87 | 45 | 74 | 4.59 |
| 12 to 14 | 70.7 | 70.9 | 2550 | 2520 | 88 | 79 | 76 | 4.51 |
| 14 to 16 | 70.9 | 71 | 2550 | 2550 | 86 | 84 | 73 | 4.50 |
| 16 to 18 | 70.2 | 70.8 | 2550 | 2550 | 87 | 86 | 73 | 4.66 |
| 18 to 20 | 70.1 | 70.5 | 2550 | 2550 | 88 | 87 | 75 | 4.55 |
<!-- end long -->

The laptop kept its speed. The device's clock hardly moved, its temperature settled, and the last
minutes ran as fast as the first. The exception is a stretch of about a minute early on in which
steps took far longer. The device's clock stayed up while its power fell, so it stood idle part of
the time and was not slowed by heat. The likely cause is that another program held the processor;
which one was not recorded.
The run's own hours, that minute included, are in the first table.

![The room's flow at the end of the long run](probe125/flow125.png)

The upright plane cuts the litho tool, the etch chamber and the hood bench; the level plane is at
1 m, just above the bench.

Air comes down evenly from the ceiling and speeds up toward the returns, whose five strips show as
dark bands along the floor. Over each box it slows and turns aside, and it leaves the top edges as
fast sheets that run down beside the box. Between sheet and box is slow, uneven air that turns back
on itself, widest on the litho tool's left. The level plane shows those pockets around the three
tall boxes, irregular along the depth, which a 2D model cannot show. Most of the room away from the
boxes moves at about the supply's speed.

**There are ripples one cell wide**: faint stripes along the thin sheets above the edges of the
returns, and grain around the boxes. Central differences make them where a layer is
thinner than the cells can carry, and this eddy viscosity does not remove them. They do not grow
over the long run. They do mean the picture shows what the program does with these cells, not how a
real room's air moves, and the 3D core's scheme will have to deal with them. The advection pass is a
small part of a step (4a), so a dearer one would change the hours little.

### 4f. The cost of cubes

320 x 240 x 160 cells in single precision. A border of one cell is what both passes read; two is
what the carried quantity's scheme would read.

<!-- table blocks -->
| Cube | Border | Pass | One grid, ms | Cubes, ms | Of it copies alone | Cost of cubes | Values held per cell | Largest difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 1 | Advection and viscosity | 2.84 | 4.54 | 1.26 | 60% | 1.16 | 0 |
| 40 | 1 | Pressure sweep | 1.28 | 1.82 | 0.5 | 42% | 1.16 | 0 |
| 40 | 2 | Advection and viscosity | 2.84 | 4.99 | 1.52 | 76% | 1.33 | 0 |
| 40 | 2 | Pressure sweep | 1.28 | 2.15 | 0.749 | 69% | 1.33 | 0 |
| 16 | 1 | Advection and viscosity | 2.84 | 6.49 | 2.61 | 129% | 1.42 | 0 |
| 16 | 1 | Pressure sweep | 1.28 | 2.53 | 1.04 | 97% | 1.42 | 0 |
| 16 | 2 | Advection and viscosity | 2.83 | 8.12 | 3.7 | 187% | 1.95 | 0 |
| 16 | 2 | Pressure sweep | 1.28 | 3.26 | 1.6 | 155% | 1.95 | 0 |
<!-- end blocks -->

Both forms give the same values to the last bit, at every cell, so they do the same work.

Cubes cost more than P5's 30 percent, at both sizes and for both passes. Copies are only part of it.
With them left out, the pass over cubes is still slower than over one grid. The likely reasons, not
tested apart: the pass must step over the border values each cube holds, and a border face across
the direction of storage takes one value from each line of memory while the device moves the whole
line. This is a first version of the copies and was not tuned.

These are two passes, not a whole step. The coarser levels of multigrid were not cut into cubes,
where borders are a larger share. The cost of a whole step in cubes was not measured.

### The device's time

<!-- table device -->
| Part | Minutes |
| --- | --- |
| gate | 21.1 |
| develop | 7.3 |
| faults | 3.7 |
| solver | 2.1 |
| tolerance | 3.1 |
| courant | 28.6 |
| alone | 0.7 |
| solver | 2.2 |
| time | 4.6 |
| blocks | 2.1 |
| long | 20.2 |
| tight | 2.2 |
| all | 98 |
<!-- end device -->

The parts are those of `queue125.sh`; "solver" is there twice (4b). Trial runs before the scoring
was committed are not in it. They fell between 1:11 PM, when the device was confirmed free, and
1:52 PM, when the gate began, so the whole stays under the prompt's three hours.

The machine: MATLAB was open and using about one core during the gate, and was paused before any
timing. A test suite of another project ran on the processor through the faults, the first solver
part and at least the start of the tolerance part, and had ended when the Courant runs began. From
there on two or three programs that were not part of this work each held about one core. No other
program was computing on the device.

## The decision these numbers point to

Read by the prompt's rule, from 4d with three carried quantities at 2.5 cm: **in single precision,
the first 3D room uses one cell size.** The three-stage and the two-step scheme both fall in that
band. In double precision both fall in the next one, three to ten hours: still one cell size, with
refinement to follow once the room is validated. No measured form at 2.5 cm falls in the third band.

How far the first reading can be pushed, for the three-stage scheme:

<!-- table margin -->
| 2.5 cm, three-stage, three carried quantities: hours | single | double |
| --- | --- | --- |
| As measured | 0.94 | 4.17 |
| At 80 percent of a uniform flow's Courant limit | 1.73 | 6.52 |
| That, slowed 1.63 times, the busy machine's worst | 2.82 | 10.64 |
<!-- end margin -->

Single precision stays under three hours even with both of the worst cases at once, though not by
much. Double precision passes ten hours in that case.

So the reading depends on the 3D core holding its fields in single precision. The gate shows single
precision is accurate enough for this flow. It says nothing about particles, turbulence quantities
near a wall, or what builds up over a run of many minutes.

P5's separate question, whether the 3D core stores its fields in cubes from its first line of code:
P5 missed, so cubes are not the cheap choice it expected. **The numbers point to one plain grid for
the first room**, with cubes to be paid for when refinement is needed. Cubes of 40 cost less than
cubes of 16 and are the size to start from then.

Both decisions are Alex's.

## What these numbers do not say

- **Particles are not in any of these hours**, and neither is writing results.
- The three carried quantities are priced as three copies of one plain scalar. Turbulence quantities
  have source terms and wall treatment, and temperature drives the air; none of that is here.
- 2.5 cm cells do not resolve the thin layers at walls and boxes, and the picture shows it. That
  this cell size is fine enough for the room was not tested; only its speed was.
- The room is quiet: no people, no heat, nothing moving. Fast air over a wide region would lower
  the Courant limit (4c), and a moving box would change the pressure solve.
- The checks of (a) and (b) ran with conjugate gradients, in boxes that repeat. Walls and boxes are
  checked by (c), (d) and the picture, not against an exact flow.
- The kernels are plain. The 3D core's could be faster, or slower once they carry more.
- `queue125.sh` was edited while its last part was ending, after the long run's record and picture
  were written. The shell then stopped with a syntax error. No record was touched.
