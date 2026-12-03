# Phase 6 Step 7, Sixth Pass: the Pressure Correction on the Device (prompt 103)

**Date:** 2026-12-02
**Prompt:** 103 (`docs/prompts/cc-prompt-103-device-pressure.md`)
**Branch:** `phase6/device-pressure`
**Status:** done. (a) to (c) hold; (d) fails (T0). Round 1 (prompt 103b) is below.

This is ADR-018 K's sixth item, the first part of the flow solve on the device: the CPU core's
`pressure`, `multigrid` and `dense` modules on the device, bit for bit (ADR-018 C, Alex's answer
1), and the correction run there inside the CPU core's outer iteration under
`solver.backend: cuda`.

## The predictions

Set by the orchestrator in prompt 103, and committed alone before any run.

- (a) Every block equals the CPU core's bit for bit on every planted input, the pseudo-inverse of
  every planted coarsest system included.
- (b) All 50 captured corrections equal the CPU core's bit for bit: the CG count, the cap flag and
  every field.
- (c) Every scenario run under `cuda` equals its `core` run bit for bit in every dataset but the
  backend's name, the stage list and the configuration's hashes, every flow state's outer count
  included.
- (d) A correction on 320x120, the crossings included, is at least twice as fast on the device as
  on the CPU core, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, every run with one BLAS thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, at most
three solver processes at once and at most two on 320x120. Run files are written on the Linux file
system and copied into `results/builder103/` when they end (ADR-017 A). The tables are generated
from the records by `docs/reports/probe103/tables103.py`, whose `--check` regenerates them and
compares. "Bit for bit" compares the 64 bits of every value (the sign of a zero and a NaN's bits
among them), every count and every flag; for a run file, a dataset's dtype, shape and bytes and an
attribute's value.

- **(a).** The device's blocks against the CPU core's on the same inputs, in the `cuda` GoogleTest
  file of this pass and in its parity module (`tests/test_core_cuda_pressure.py`): the p'
  equation's coefficients and d (outlets on each edge, a closed domain, SOLID cells, vents), the
  right-hand side (open and closed), `apply_operator`, the hierarchy's levels (each level's five
  coefficient arrays and smoother, an odd side so that a group is one cell wide, coarsening stopped
  by the cell count and by a side of one cell), the V-cycle, the coarsest level's dense matrix and
  pseudo-inverse (planted coarsest systems, singular ones among them, and a matrix with a value
  that is not finite), the Jacobi preconditioner, the conjugate gradients (at the cap, stopped at
  equality, with a zero right-hand side, under both preconditioners), the closed domain's projection
  and pin, the corrected u, v and p, and the refusals. Holds when every output of every planted
  case equals the CPU core's bit for bit and every count, flag and status is the same.
- **(b).** Prompt 93's 50 captured corrections (`results/builder93/captures/`, ten from each of
  its five cases: the product room and the vents room on 80x30, the closed cavity on 40x40, the
  Annex 20 room and the backward-facing step) handed to the CPU core's corrector and to the
  device's, built from the same arguments, in one process. Holds when, in all 50, the CG count,
  the cap flag, the products and the residual's norm are the same and u, v, p and p' are equal bit
  for bit. A difference is recorded at its first place (the block, the level, the CG iteration,
  the cell) and stops the pass.
- **(c).** The five product scenarios (the clean-out, the door leak, the dust release, the breach,
  the seal leak), each on 80x30 and on 320x120, run from rest through `scripts/run_scenario.py`
  once under `core` and once under `cuda` (the march and the correction on the device), the
  configuration files the same but for `solver.backend`. Each pair's files are compared dataset by
  dataset and attribute by attribute, as prompt 102's probe compared its pairs. Holds when, in all
  ten pairs, both files hold the same datasets, the only dataset that differs is `config/yaml` (the
  stored configuration, whose one difference is `solver.backend`), and the only attributes that
  differ are `config@device_stages` (the stage list), `config@restart_sha256` and `config@sha256`
  (the configuration's hashes), beside the attributes a run measures and does not compute
  (`config@commit`, `config@started`, `config@machine`, `config@concurrent`, and each flow state's
  `wall_seconds` and `stage_seconds`), which are listed apart and not read. A flow state's outer
  count is a dataset of the file and is read with the rest. The door leak on 80x30 under `cuda`
  with checkpoints is run uninterrupted, then stopped by an exception from the march after a step
  past a checkpoint that is not the run's last and restarted from it through
  `scripts/run_scenario.py --restart`; (c) also needs the restarted file to equal the uninterrupted
  one, read the same way with no dataset or attribute differing beyond the measured ones.
- **(d).** One correction's arguments from a 320x120 state (the first outer iteration of a solve
  warm-started from a stored 320x120 dust release run, as prompt 93 timed its correction), handed
  to the CPU core's `PressureCorrector2.correct` and to the device's `correct` in one process, the
  device's time including every crossing (the arguments' copy to the device and the corrected u, v
  and p's copy back, with the host's copies into and out of the pinned buffers), the device held
  busy for at least a second before each timed call, the ways in rounds with their order rotated,
  in three processes each started after twenty seconds of idle, on mains power with the game and
  any local model server closed, the machine's state recorded before and after. Holds when the
  median of the CPU core's time is at least twice the median of the device's in every process.
  Beside it, not scored: the same on 80x30 and 160x60, the device's time with the crossings apart,
  the V-cycle's time by level and the share of the fixed-order dot products.

A failed prediction is a finding, recorded and scored as such. A block, a captured correction or a
run that differs from the CPU core's by a bit stops the pass: the first difference (the block, the
level, the CG iteration, the cell) is recorded and goes to Alex.

## Results

Every number is in `docs/reports/probe103/tables103.md` (T0 to T16), which
`docs/reports/probe103/tables103.py` generates from the records in `results/builder103/`; its
`--check` regenerates the tables, compares them, and refuses a record made at another commit
than its group's. The code, its wiring and its tests are ecf691a's, where CTest ran
(`ctest.xml`). The replay and the runs were made at 6ae96fc, which adds the probe alone. One
plant of the first plants' record did not build (its edit left a constant unused, which
`-Werror` refuses); 32dd71c corrects the plant's text, and the plants, the comparison of the
runs, the timing, the V-cycle's levels and the trace were made there. The first plants' record
is kept in `results/builder103/plants_first/` and the tables do not read it. The suites were
first run at 32dd71c, and the Windows suite failed one test there: `test_ci_workflow.py` asks
that CI's core job name every parity module, and the new one was not named. a3ab174 names it,
both suites were stopped and run again there, and T1 reads those; the stopped runs' partial
records are kept in `results/builder103/suites_stopped/`.

### The predictions scored (T0)

- **(a) HOLDS.** Every block of the device equals the CPU core's bit for bit on every planted
  input the `cuda` CTests and the parity modules hand it, the pseudo-inverse of every planted
  coarsest system among them, singular ones included, with every count, flag and status the same
  (T1). Every planted defect fails at least one of those tests (T9).
- **(b) HOLDS.** All 50 of prompt 93's captured corrections equal the CPU core's in the CG count,
  the cap flag, the products, the residual's norm and every bit of u, v, p and p', in the default
  form and under the option (T2).
- **(c) HOLDS.** In all ten pairs every dataset is the `core` run's but the stored configuration,
  whose one difference is `solver.backend`, and every attribute but the stage list and the
  configuration's two hashes, beside the attributes a run measures; every flow state's outer
  count is the `core` run's; and the door leak restarted from its checkpoint equals the
  uninterrupted run (T3). No difference beyond those was found, so the stop the prompt names did
  not arise.
- **(d) FAILS.** A correction on 320x120 takes the device nearly three times as long as the CPU
  core in each of the three processes, not half as long (T4). Nearly all of the
  device's time is the coarsest pseudo-inverse's kernel (T5, T8): the CPU core's eigensolver,
  whose few thousand rotations are each a chain of dependent double precision operations that the
  device runs far slower than the CPU core (T7). The option, that pseudo-inverse formed by the CPU
  core between two launches with the same bits, is faster than the CPU core on 320x120 but not
  twice as fast (T4), and slower than the CPU core on the two smaller grids. The finding goes to
  Alex (below).

### 1. The kernels, the hierarchy and the graph of a correction

`cuda::pressure::solver` and `cuda::pressure::corrector`
(`core/cuda/include/cfdcore/cuda/pressure.hpp`, `core/cuda/src/pressure.cu`,
`core/cuda/src/pressure_internal.cuh`) are the CPU core's `pressure::solver<2>`,
`multigrid::hierarchy<2>`, `dense::semidefinite` and `pressure::corrector<2>` on the device. The
solver holds a run object (prompt 100's `device_run<2>`) whose arena holds every level's system,
smoother, residual and two iterates, the coarsest level's dense arrays, the conjugate gradients'
vectors, the cells with an equation and the slots of their mean's tree; the corrector carves its
own arrays (the arguments, d on both directions' faces, the areas, the outlets' and the SOLID
masks, the corrected fields) from the same arena, and allocates its pinned buffers at set-up. Its
refusals are the CPU core's: it builds the CPU core's corrector from the same input, which checks
it and gives the pin.

Each element's arithmetic is the CPU core's expression on the same operands, transcribed for two
directions (ADR-018 G, option 2; see "Deviations"):

- **The equation.** One kernel over both directions' faces forms d = A / a_P where the face has a
  diagonal, the edge faces of an outlet borrowing the diagonal of the face inward of them; one
  kernel over the cells forms the couplings rho d A, east and west, then north and south, and the
  diagonal from them, zero in SOLID cells, a face of the domain's edge kept in the diagonal with
  no neighbour. On a closed domain one block lists the cells with an equation in ascending order
  (a warp's cells by their ballot), and the right-hand side, minus the imbalance, has their mean
  removed.
- **The means.** The closed domain's mean is NumPy's pairwise sum of the cells with an equation,
  in ascending order, added to 0.0, over their count; the count is the device's, known only once
  the equation is formed. A kernel finds the pairwise tree of that count as a complete binary tree
  of fixed depth, a thread a slot: each thread walks the splits from the root to its node, sums its
  node where the node is a leaf, and the last block to finish adds the nodes depth by depth. The
  first form, the whole sum in one thread, took milliseconds a mean in a scratch trace (not
  recorded); it ran once a V-cycle on the product rooms, which are closed, and was replaced
  before any record.
- **The hierarchy.** The finest level's dominance test and smoother in one kernel; a kernel a
  coarse level for the Galerkin sums of the 2x2 groups (each coupling the fine ones across its
  face, the diagonal the group's less twice the couplings inside it, a cell the group does not
  have read as zero) and the coarse level's smoother; the levels the V-cycle's block holds are
  built inside one kernel of one block, which then forms the coarsest operator as a dense matrix.
- **The coarsest pseudo-inverse.** The CPU core's own eigensolver in one kernel of one block:
  Cholesky's method with the largest remaining diagonal as each pivot (the pivot chosen by one
  thread in the CPU core's scan, the eliminations by every thread), then the factor's rows rotated
  in pairs in the CPU core's cyclic order by the first warp, each pair's dot product formed in the
  CPU core's eight running sums (one lane each) and combined in its order, the rotation's scalars
  formed in every lane, then NumPy's cutoff against the largest eigenvalue. A matrix with a value
  that is not finite gives NaNs, by the CPU core's rule.
- **The V-cycle.** On a level finer than the block, a kernel a pass: the first sweep from zero,
  the further sweeps, the restriction (each coarse cell's sum of r - A x over its group in the CPU
  core's order), and on the way up the prolongation and the first sweep in one kernel, the
  prolonged iterate formed where it is read (the bits the CPU core stores before its sweep reads
  them). The levels of at most `block_cells` cells, down to the coarsest and back, and the
  coarsest's product with its pseudo-inverse (each value one block of `reduce`'s dot product),
  run in one kernel of one block, the same passes with a barrier between them.
- **The conjugate gradients.** Each dot product is a kernel of one block a row of cells: the row's
  values and terms (the product q = A p, the update of x and r, the true residual, or the Jacobi
  scaling or the projection's shift of z), the row's pairwise sum from shared memory by the row's
  plan, then the rows' sums added to 0.0 in order by the last block to finish, which reads the dot
  product as the CPU core's solve reads it: alpha, the stop on the recursion's residual, the true
  residual's confirmation and the restart where it misses, beta, the refusals of a zero
  denominator, the cap.
- **The correction.** One kernel over the faces and the cells: p' less the pin's value on a closed
  domain (the pin's value and its own update read by one thread first), the corrected velocities
  and p plus the relaxed p'.

A correction is one graph (ADR-018 F, as built): the arguments' copy, the equation, the
hierarchy, a start (x = 0, r = f, the stop from f's norm, the first preconditioning and its
direction), one while node whose body is an iteration (ten to sixteen nodes on the three grids,
by their levels, T11), the cap's true residual, the correction and the fields' copy back; the host waits once. The
stop, the cap and the refusals are words the iteration's kernels read and return at once on, the
direction's kernel sets the node's condition, and no conditional node follows another.

**The coarse levels in one block** (T6). The V-cycle on the 320x120 system was timed by level in
seven shapes, from the coarsest's solve alone in the block to every level in it. Running the
finest levels in one block costs most; running the small levels in one block saves their
launches. The default, 600 cells (the levels from 40x15 down), is the least total measured,
level with 2,400 cells.

**The option: the coarsest pseudo-inverse on the host** (`shape::coarsest_on_host`). The
pseudo-inverse in one block is the correction's largest part by far (T5, T8): on 320x120 the
coarsest level has 40 cells, and the eigensolver tests a few thousand pairs and rotates most of
them (T7). Each rotation is a chain of dependent double precision operations, a dot product of
eight running sums, two square roots and three divisions, which the device's few double precision
units run one after another; it takes the device a microsecond or two, and the CPU core a small
fraction of one. Nothing in the order may change without changing the bits. The option, built
after the first measurement and measured beside the default, ends the first graph at the
coarsest dense matrix, which crosses to the host; the CPU core's `dense::semidefinite` forms the
pseudo-inverse there, and a second graph takes it back with the solve's status and runs the
rest. Its bits are the default form's by construction, and the tests run both forms.

### 2. The backend

Under `solver.backend: cuda` the stages on the device are the march and the pressure correction
(`DEVICE_STAGES`). `core_backend.flow_modules` builds a `_cfdcore.DevicePressureCorrector2` beside
the CPU core's corrector from the same arguments (`device_pressure_corrector`), and `Flow2`
(given it as `device`) calls it in the corrector's place each outer iteration through the CPU
core's new interface `pressure::correction<D>` (`flow::modules::correction`). The CPU core's
corrector still forms the mass imbalance the error-estimate rule reads. p' does not cross back,
since nothing after the correction reads it. A CUDA error ends the chunk with the solve status
`device_error`, which `Flow2` raises as `_cfdcore.DeviceError` with the corrector's status. The
run file's stage list and the restart hash hold both stages.

### 3. The tests (T1, T9)

`core/cuda/tests/test_pressure.cpp` (CTest, label `cuda`): the CPU core's blocks and the device's
on the same inputs, every value compared by its bits. The equation, d, the right-hand side and the
correction by a given p' on twelve planted rooms (an outlet on each edge alone and on every edge,
two closed rooms with SOLID and edge cells, a closed room of 97x53 whose mean's tree is several
leaves deep, faces without a diagonal as a vent's, a row and a column of one cell, an odd room of
many levels), under both preconditioners and one and two sweeps; the whole correction on each,
again on the same graph without p', at the cap, in five shapes of the V-cycle and both forms of
the pseudo-inverse, the shape changed on one corrector; `apply_operator`, every level's five
arrays and smoother, the coarsest matrix and pseudo-inverse and a V-cycle on ten planted systems
(odd sides, a group one cell wide, coarsening stopped by the count and by a side of one) at three
coarsest sizes, three sweep counts and four shapes; the pseudo-inverse of planted coarsest
systems (closed and singular, open, SOLID rows, cutoffs of 0, 1e-15 and 1e-6), of NumPy's cutoff
on either side, of the factor's stop near the smallest pivot the cutoff keeps, of paths with a
small corner, with the upper triangle ignored, of 120 cells, and with a value that is not
finite; the conjugate gradients under both preconditioners with and without the projection, at
every cap from one to eight, at a floor met at equality (the floor set to the true residual a cap left,
met at that iteration), and with a zero right-hand side; the preconditioner's one application;
the statuses (not dominant, p . A p of zero, r . z of zero at the second iteration) with their
counts; and the refusals (the CPU core's for the input, the keys and the lengths, and the
option without a coarsest level).

`tests/test_core_cuda_pressure.py` (the parity module, marked `cuda`): the same against the CPU
core's bindings on prompt 87's meshes, the cavity's and small rooms of every shape, closed and
with planted outlets, on `tests/test_core_pressure.py`'s planted inputs (faces without a
correction, zeros, negative values and NaNs among the diagonals); the refusals of
`DevicePressureCorrector2` against `PressureCorrector2`'s, by type and words; a steady solve under
`cuda` against one under `core` on the room and the cavity, every field and record; `Flow2`'s
refusal of a device corrector on another grid or of another kind.

Seventeen planted defects, each applied to a scratch copy of `core/`, built under `-Werror` and
the pressure correction's `cuda` tests run, after a control that passes (T9): the prompt's ten,
and seven of the builder's.

### 4. The replays, the runs and the restart (T2, T3)

Prompt 93's 50 captured corrections, ten from each of its cases (the product and vents rooms on
80x30, the closed cavity, the Annex 20 room, the backward-facing step), each handed to the CPU
core's corrector and to the device's in both forms (T2).

The five product scenarios on 80x30 and 320x120, each run from rest under `core` and under `cuda`
through `scripts/run_scenario.py`, and the door leak under `cuda` stopped after step 1,500 and
restarted from its checkpoint at step 1,000 (T3). The product rooms are closed to the pressure
correction (no pressure outlet), so every correction of these runs projects and pins.

### 5. The timings (T4 to T8, T10, T11)

**Where the default form's time goes** (T5, T8). The coarsest pseudo-inverse's kernel is nine
tenths of the device's kernel time on 320x120 and about the same time on every grid, since the
coarsest level has 40 cells on all three (T7). The rest of the correction, the equation, the
hierarchy's other kernels, the solve and the correction, is under a millisecond of device time
on 320x120 (T5's `solve`, `equation`, `apply` and `build` less `pseudo_inverse`); the crossings,
the arguments up and the corrected fields down, are a few tenths of a millisecond on the device's
clock (T5's `upload` and `download`), and the host's own share (its copies into and out of the
pinned buffers, the binding, the launch and the wait) is T5's `host`.

**The option's time** (T4, T8). Without the eigensolver's kernel the device's kernels take under
a millisecond a correction on 320x120 (T8), of which the fixed-order sums, the dot products' row
kernels and the closed domain's means, are close to half: each dot product ends in one thread
adding the rows' sums in order, and each mean in the tree's nodes combined depth by depth by one
block. The rest of the option's time is the CPU core's eigensolver, the copies and the second
wait.

**The V-cycle by level** (T6). The finest two levels take the longest passes; each coarse level
run a kernel a pass costs a launch's worth whatever its size, and run in the one block its passes
cost in proportion to its cells. Putting the levels from 40x15 down in the block (600 cells, the
default) is the least total measured, level with 80x30 down (2,400 cells); every level in the
block is the slowest by far.

**The graph** (T11). The correction's graph has a few tens of nodes outside its while node and
ten to sixteen in an iteration, by the number of levels run a kernel a pass; the option's two
graphs have three more between them.

**The machine** (T10). On mains power, no game, no model server. A Windows `python` process, not
the probe's, took about one core during the second and third processes; the three processes'
ratios agree (T4), and the verdict is far from its threshold either way.

## Deviations and limits

- **The kernels are transcriptions, not shared expressions** (ADR-018 G, option 2). The CPU
  core's pressure, multigrid and dense blocks are templates on the direction count whose operands
  come through row walkers; sharing their expressions means rewriting those blocks around
  per-element helpers, a change to the CPU core's vectorised loops that this pass did not make or
  measure. Every expression is tested bit for bit against the CPU core's block on the planted
  inputs, the captured corrections and the runs, so a change to one side fails the tests; it does
  not keep the two sides one expression, as prompt 101's shared headers do. Put to Alex.
- **The option of the coarsest pseudo-inverse on the host** was built after the first
  measurement, beside the default the prompt specifies, and measured. Every test runs both. It
  adds a second wait each correction and the host's eigensolver; it is not the default.
- **The device's correction runs on two directions only.** The CPU core's is a template also built
  for one and three directions in its own tests; the device's is built for two, the project's
  dimension.
- **A row of cells longer than 4,096** (`solver::max_row`, a row's terms in shared memory) is
  refused at set-up with `std::invalid_argument`; the widest row of the project's cases is the
  backward-facing step's 656 cells.
- **The hierarchy has at most sixteen levels**, enough for a side of 2^15 cells.
- **`flow.cpp` gains a branch** (the correction in the corrector's place where one is given), and
  `pressure::solve_status` gains `device_error`, which the CPU core's own solve never returns. The
  CPU-only build under `-Werror` and its CTests pass (ecf691a); the CPU core's object code was not
  compared and its timing not remeasured.
- **The planted defects ran beside the scenario runs**, at the lowest priority; their builds and
  tests are not solver processes, and the runs' wall times (T3b) are not scored. The timing ran
  alone.
- **The first plants' record** (6ae96fc) had a plant that did not build; it is kept apart, and T9
  reads the record made at 32dd71c.
- **No step needed `sudo`.**

## Round 1 (prompt 103b)

Review 103 (REQUEST_CHANGES: one Bug, four Suggestions) and test 103 (19 PASS, 2 FAIL, 1 UNKNOWN;
three Bugs, four Suggestions) found no wrong computed result: no difference between the device's
correction and the CPU core's by any route but a NaN's sign bit. The Bugs were two load-bearing
paths that no test failed for and the basis of a decision. Round 1 carries out
`docs/prompts/cc-prompt-103b-round1-fixes.md` in the commits below; the records are in
`results/builder103b/`, and T12 to T16 of `docs/reports/probe103/tables103.md` are made from them.

| Commit | What |
|---|---|
| 497e000 | the option's second graph recorded again where it is missing; the mean's tree depth by its bound |
| 8870441 | the tests of B1, B2, S1, S2 and S3 below |
| 8b005a3 | the prose that named the march as the only stage on the device |
| a079902 | the probe's idle measurement (`idle-capture`, `idle`, `idle-solve`); T13 and T14's records |
| 60abf7a | the probe's `idle-settle`; T13b's records |
| 2c2e26e | the NaN's sign test |
| 9e1c0a8 | SYSTEM.md's generated map, after the prose commit; the suites, the plants and the pairs of T12, T15 and T16 were run here |
| this commit | this report, the tables, ADR-018, CLAUDE.md and the plan |

The commits run past the prompt's three (`test:`, `perf:` and `docs:`): the two code changes of
review S3 and S4 come first, the second probe commit is the settling measurement that the first
one's result called for, the NaN test was added when the suites had just been started (they were
stopped and started again), and the generated map follows the suites' first complete run (below).

**Decisions (2026-12-02), recorded in ADR-018.**

1. *The coarsest pseudo-inverse's form, reopened (Alex).* He first chose the CPU core's form on
   T4, one late correction on a busy device. Test B3 showed that T4 does not describe a correction
   inside a solve. Both forms stay, the device form the default as built, and the choice is made at
   ADR-018 K's seventh item, measured inside resident solves, where the device does not idle between
   corrections. The forms give the same bits, so the choice is of speed alone and reversible (F).
2. *Transcribed device arithmetic (left to the orchestrator).* The expressions stay transcribed
   (G, option 2), and the CPU core's loops are as they were. Because CI has no device, CLAUDE.md
   gains the rule that any change under `core/` runs the CUDA build, CTest's `cuda` label and the
   device's parity modules under `CFD_REQUIRE_CUDA=1` before its pull request merges, and its report
   gives the counts. They are in the last section of this one.
3. *A NaN's sign (orchestrator).* The CPU core writes the NaN of an invalid operation with its sign
   bit set and the device without. ADR-018 C records it as a difference of the hardware, and
   `test_a_nan_in_a_velocity_is_a_nan_in_the_same_places_as_the_cores` compares whether a value is a
   NaN, not a NaN's bits.

### 1. The idle device, measured (test B3)

T13 replays the first 60 corrections of a solve from rest on each grid, in each form, busy (a hold of
a second, then back to back, as T4 takes its calls), after 15 ms of host work before each
correction (an outer iteration's momentum and turbulence work on 320x120), and cold (the device left
idle for 2 s). T13b carries the second condition on for twenty seconds from a cold device, and T14
times whole solves from rest in each form, the tester's measurement again, with the host's work
between corrections (T14's column) beside it.

**Does the idle explain B3's figures? Yes for the option, and not by the 15 ms.** T4's call
differs from a correction in a solve in two ways, and the two forms answer them differently.

- *The iterations.* T4's call has 5 conjugate gradient iterations and a solve's corrections average
  about 20. This is the default form's difference: its time is a fixed eigensolver cost plus an
  iteration's, and at a solve's iterations it is level with the CPU core (T13's lines, T14), as the
  tester found. The option's own T13 line, at the same iterations, is a third of the CPU core's.
- *The idle.* A correction after 15 ms of host work costs a little more than a busy one (T13's
  ratio column), so a gap of that length does not slow it by itself. What the device does is to
  take longer over the seconds in which it is given short bursts of work, which is what the device's
  clocks settling would do (ADR-018 F's idle state; the clocks themselves were not read). The option
  keeps the device busy for a small share of each outer iteration, and T13b shows its corrections'
  time rising with the seconds of such gaps until it is the default form's or above it, where the
  default form's does not move. On 320x120 the whole solve's option time is the settled replay's
  (T14). On 80x30 and 160x60 the host's work between corrections is under three milliseconds
  (T14), not the replay's 15, and the solves keep the device warm.
- *Cold.* A correction made after the device has idled for two seconds is several times slower than
  a warm one in both device forms (T13's cold column). It is not what a solve's corrections meet,
  but it is what a correction meets after the host has been away from the device, between two
  chunks of a run or after a checkpoint.

No form changed in this measurement. The conclusion for decision 1: T4's ratios
belong to a warm device and a short call; inside a 320x120 solve the CPU core, the default form
and the option are within about one part in five of one another (T14), and a resident flow solve,
which keeps the device busy for the whole iteration, is where the forms are to be measured again.

### 2. Tests

Each test is named for what it pins; T15 lists the plants each fails for.

- **B1 (both reports): the restart after a missed confirmation.** Relative tolerances of 1e-14,
  1e-15 and 1e-16 with no floor, at the cap of 400 and of 12, on planted rooms (closed and open,
  eight shapes), under both preconditioners: `pressure_cg` against `device_pressure_cg`
  (`test_the_solve_restarts_after_a_missed_confirmation_as_the_core_does`), and the corrector in
  its three forms (Jacobi, multigrid and multigrid with the pseudo-inverse on the host:
  `test_a_correction_restarts_after_a_missed_confirmation_as_the_core_does`), with a guard that the
  sweeps end at a stop and at the cap after a missed confirmation. The same in CTest
  (`TheRestartAfterAMissedConfirmation...`, the solve and the corrector in both forms). The tester's
  three plants and this round's three more (the restart never spent, the restart's direction, the
  restart flag not copied) are caught (T15).
- **B2 (test): the outlets and the cap where they bind.** `test_a_steady_solve_with_an_outlet_on_one_edge_is_the_cores`:
  the flow tests' small room with a pressure outlet on each edge alone, to the stop and at a cap of
  two, under `core` and `cuda`, every field and record the same and the cap hit where the core's is;
  `test_a_capped_steady_solve_under_cuda_is_the_cores`: the product room and the cavity at a cap of
  three. The tester's outlets-swapped and cap-plus-one plants and two of this round's (the bottom
  and top swapped, the four reversed) are caught.
- **S1 (test): the device's corrector was called.** Each `cuda` solve of the module asserts that the
  corrector recorded its graph once, which a solve whose corrections ran on the CPU core does not
  (`_assert_solved_on_the_device`). The tester's three plants are caught.
- **S2 (review): the failure paths.** A CUDA error in a correction reaches `_cfdcore.DeviceError`:
  `test_a_cuda_error_in_a_correction_is_a_device_error` faults the context from outside the module (a
  kernel of hand-written PTX that stores through a null pointer, launched by the driver's API in a
  process of its own, since the fault is sticky) on a recording, a replay and a flow solve, and reads
  the error's kind, number, call and message. The eigensolver's `not_converged` is reachable for
  finite input: a matrix whose two eigenvalues are so far apart that the square of their
  difference overflows, with a coupling that keeps the pair from being taken as orthogonal, rotates
  by zero until the sweeps run out. The tests take such matrices as a pseudo-inverse (Python and
  CTest) and as a correction in both forms, and the correction after the failure is the CPU core's.
- **S3 (test): the four corners.** A right-hand side of zero velocities, of either sign of zero (the
  mean's sum starts from 0.0); a pin cell with no diagonal on any of its faces, through `apply`; a
  NaN or an infinity above the diagonal of a matrix, which the CPU core does not read; and a
  hierarchy of one level where outlet flags sit at the edges of SOLID cells (two of the tester's fuzz
  cases, as fixtures). All four are caught by the plants the tester named for them.
- **S4 (review): the second graph.** `ASecondGraphThatWasNotRecordedIsRecordedAgain` (CTest) makes the
  state a failed second recording leaves, by the seam `corrector::forget_second_recording`, and
  requires that the next correction record both graphs and equal the CPU core's. The old check
  (replay whenever the first graph is current) is a plant, and fails it.

### 3. Text, and the mean's tree

Review S1: the stale prose is changed in the eight places the review named (`scripts/benchmark.py`
three, `src/io_manager.py` two, `src/config.py`, and the docstrings of `tests/test_benchmark.py` and
`tests/test_core_backend.py`). Review S3: the tree's depth took n / 2^d + 14 as the largest node of
the pairwise tree at depth d, which the split rule does not give; a node of 16k + r terms has a
larger child of 8k + r, so the bound is n / 2^d + 15. The loop and its comment use 15. The depth
differs from the old one only for counts whose n >> d is 114 at the depth the old loop stopped
at, and then by one level, which costs a few slots and changes no sum, since the mean's kernel
finds no node under a leaf; the ten scenario rooms' counts of cells with an equation give the
same depth under both and under the tree's own (`results/builder103b/mean_counts.py`). The
`cuda` pairs below ran at the head all the same. Test S4 (text): the one table line that
called an outer count a dataset is corrected, and T1's commit labels are noted as written by hand,
not read from the files.

### 4. Reruns at the head

CTest with CUDA on, `CFD_REQUIRE_CUDA=1`: 377 tests, 0 failed (the
`cuda` label alone: 106). The device's three parity modules: 651 tests, 0 failed. The whole
suite on WSL2 with the core and the device required: 10126 tests, 0 failed, 17 skipped; on Windows:
3401 tests, 0 failed, 42 skipped (T12). `ruff format --check`, `ruff check` and
`gen_system_map.py --check` pass, and `tables103.py --check` passes. The ten scenario pairs and the
restart were run again at the head, because the device's code changed (T16); their `core` sides are
the earlier run's files, the CPU core's code being unchanged. The plants: prompt 103's 17, the
tester's 45 and this round's 14, rebuilt at the head under `-Werror`: 74 of
76 caught (T15). The two not caught are the tester's, as they were at d4361c2:
`cutoff_keeps_equal` (an eigenvalue exactly at the cutoff kept, which no input of these tests or of the
tester's fuzz reaches) and `binding_other_grid_accepted` (the binding's own refusal of a corrector on
another grid dropped, which `flow.cpp`'s check refuses with words the test's pattern matches: a second
guard of one rule). The tester's list has 45 entries, not 44: `rhs_unmasked`, whose edit left a
variable unused and did not build, stands beside `rhs_unmasked_builds`, and is caught by the build alone.

**The suites' first run.** Both suites were first run at 2c2e26e, and each failed one test,
`test_system_map.py::...::test_check_mode_agrees`: the prose commit changed the line counts of
`src/config.py` and `src/io_manager.py`, which SYSTEM.md's generated map carries. 9e1c0a8
regenerated the map, `gen_system_map.py --check` passes, and the suites were run again there; T12
reads those, with no failure. The first run's records are in
`results/builder103b/suites_at_2c2e26e/`.

**Not repeated.** T5 to T8 and T10 (the device's clock by part, the V-cycle by level, the rotations'
count, the trace) were not measured again (test 103, the UNKNOWN): no prediction rests on them,
and the default block size rests on T6, where the sizes in question read the same.

## For Alex

Both questions this pass put to Alex are answered (round 1, decisions 1 and 2). The two forms of the
coarsest pseudo-inverse stay, the device form the default, and the choice between them is made on
resident solves (ADR-018 K, item 7); the kernels stay transcribed, with the rule for changes under
`core/` in CLAUDE.md. Nothing from this pass is open for Alex.

## Files

- `core/cuda/include/cfdcore/cuda/pressure.hpp`, `core/cuda/src/pressure.cu`,
  `core/cuda/src/pressure_internal.cuh`, `core/cuda/tests/test_pressure.cpp`; `core/CMakeLists.txt`.
- `core/include/cfdcore/pressure.hpp` (`pressure::correction<D>`, `solve_status::device_error`),
  `core/include/cfdcore/flow.hpp` and `core/src/flow.cpp` (`modules::correction`).
- `core/python/bindings.cpp`: `DevicePressureCorrector2`, `DeviceMultigrid2`,
  `device_apply_operator`, `device_pressure_cg`, `device_pressure_precondition`,
  `device_pseudo_inverse`, `Flow2`'s `device`, the corrector's reading shared by both correctors.
- `src/core_backend.py` (`DEVICE_STAGES`, `PRESSURE_STAGE`, `device_pressure_corrector`,
  `FlowModules.device`), `src/time_integration.py` (a docstring); `tests/test_core_cuda_pressure.py`;
  the stage list in `tests/test_benchmark.py`, `tests/test_core_backend.py`,
  `tests/test_time_integration.py`.
- `docs/reports/probe103/`: `probe103.py`, `plants103.py`, `tables103.py`, `tables103.md`.
- `results/builder103/` (untracked): the records, the run files and their logs, the scripts.
- Round 1: `core/cuda/src/pressure.cu`, `core/cuda/include/cfdcore/cuda/pressure.hpp`,
  `core/cuda/tests/test_pressure.cpp`, `tests/test_core_cuda_pressure.py`, the prose of
  `scripts/benchmark.py`, `src/config.py`, `src/io_manager.py` and two test files, the probe's
  `idle` commands, `tables103.py`; `results/builder103b/` (untracked): the records, the plants'
  runner and the scripts that made them.
