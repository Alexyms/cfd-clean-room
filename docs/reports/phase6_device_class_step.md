# Phase 6 Step 7, Fourth Pass: the Class Step on the Device (prompt 101)

**Date:** 2026-11-30
**Prompt:** 101 (`docs/prompts/cc-prompt-101-device-class-step.md`)
**Branch:** `phase6/device-class-step`
**Status:** done. (a) to (d) hold; (e) fails: on 320x120 the device's class step is about
three times the CPU core's speed, not five (T0, T7).

This is ADR-018 K's fourth item: `transport`'s class step on the device, bit for bit the CPU
core's (ADR-018 C, Alex's answer 1), the first stage of the solver to leave the host.

Round 1 (prompt 101b, section 8) answered the review and the test of the pass: three behaviours
no test failed for are pinned, the account of where the device's time goes is restated from
measurements (T11 to T13; the first account was wrong in what it said of the nodes), and Alex's
decision on the shared expressions is recorded.

## The predictions

Set by the orchestrator in prompt 101, and committed alone before any run.

- (a) Every block of the class step on the device equals the CPU core's bit for bit on every planted
  input.
- (b) All 200 captured steps equal the CPU core's bit for bit: field, sweeps, cap flag, leftover,
  every budget term and the breach verdict.
- (c) Every step of every chain equals the CPU core's bit for bit.
- (d) The fused form takes fewer graph nodes per Jacobi iteration than the unfused one, and less
  time per iteration.
- (e) On 320x120 the device's class step, fused, is at least five times faster than the CPU core's,
  same session, the device busy.

## How they are scored (the builder, before any run)

Every measurement is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the Windows
driver), with the CUDA toolkit 13.3 called by its full path and the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before any run, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, on mains power, the game and any local model server closed, the machine's
state recorded before and after each session. The records go under `results/builder101/` (not
committed); the tables are generated from them by `docs/reports/probe101/tables101.py`, whose
`--check` regenerates them and compares. "Bit for bit" compares 64-bit patterns: the sign of a
zero counts, and an integer (a sweep count, a flag) compares exactly.

- **(a).** The blocks: the copy and its checks (the field not finite, the step above the class's
  stable step); the interval's quantities (the advecting velocities, their volume fluxes, the
  deposition per face and per cell, the face eddy viscosity, the conductances, the stable step,
  the source's total and its step, the recirculating intakes' drawn flux); the recirculated
  inflow values; the advective fluxes with the limiter and the vents; the explicit update with the
  source; the implicit solve's set-up (the diagonal, the right-hand side, the stop) and its Jacobi
  solve with ADR-016's acceptance (the iterate, the residual, the sweeps, the cap flag, the
  leftover and the count of leftovers formed); the booking of every budget term; the breach test.
  Each is compared with the CPU core's on the same inputs: the CPU core's public functions where
  the block is one (`scalar::advective_flux`, `scalar::implicit_system`, `scalar::implicit_step`),
  the CPU solver's interval quantities and its step's intermediate arrays otherwise, and the budget
  term by term. The planted inputs are the prompt's: the vents with a discharge and an exhaust,
  recirculation in every orientation and fraction (0, a fraction between, 1), SOLID cells, zero and
  subnormal concentrations, a field at rest (no velocity); with them a stop at equality, a stop met
  on the cap's last sweep, a breach and a refused input of every kind the step refuses. Holds when
  every comparison is equal in every bit, in the CTest test (label `cuda`) and in the binding's
  parity module run against the CPU core on prompt 90's meshes.
- **(b).** Prompt 90's 200 captured calls (`results/builder90/captures/`), each replayed on the
  device from its captured inputs and the budget before it, and through the CPU core the same way.
  Holds when, for every call, the device's field, sweeps, cap flag (`converged`), leftover, bound,
  ten budget terms and breach verdict (raised or not, and its four values) equal the CPU core's in
  every bit. The capture's own outputs are compared beside, as prompt 90 compared them.
- **(c).** The chains: each class of the 320x120 dust release from its first step for 1,000 steps,
  the release included, and each class of the 80x30 vents room for 1,000 steps, the field resident
  on the device from the first step to the last and every interval set on the device as the march
  sets it. The inputs of every step (the interval's conditions, faces, eddy viscosity, sources and
  step) are taken from the reference's own march of those runs; the CPU core steps the same chain
  from the same first field. Holds when every step's field (downloaded after the step), sweeps,
  cap flag, leftover, ten budget terms and breach verdict equal the CPU core's in every bit.
- **(d).** The nodes: counted from the recorded graphs of each form, those a Jacobi iteration runs
  (the while node's body, and the nodes of a conditional body in it when its condition holds),
  and those a class step runs outside the solve. The time: the device's seconds per Jacobi
  iteration of the class step on each of 80x30, 160x60 and 320x120, by CUDA events on the device
  held busy for at least a second first, as the difference between steps whose solve is held to
  two numbers of sweeps by the cap (the stop set out of reach), divided by the difference of the
  sweeps; the median of repeated rounds, the forms in rotated order. Holds when the fused form's
  nodes per iteration are fewer than the unfused form's, and its median time per iteration is
  less than the unfused form's on every grid.
- **(e).** On 320x120, a class step of each of the five classes from the last frame of the stored
  dust release (its last interval's conditions, faces and eddy viscosity), the field resident on
  the device: the device's fused step as the host sees it (the step launched, the host's wait for
  it and the read of its record and status, the wall clock) against the CPU core's step through
  its binding, in one process, the device held busy for at least a second first, the ways in
  rounds with their order rotated. Holds when the median over the five classes' steps of the
  device's time is at most a fifth of the CPU core's median. A chunk of steps launched with one
  wait at its end is reported beside, not scored.

A failed prediction is a finding, recorded and scored as such. A block, a captured step or a chain
step that differs from the CPU core's by a bit stops the pass: the first difference (step, class,
block, cell) is recorded and goes to Alex.

## Results

Every number is in `docs/reports/probe101/tables101.md` (T0 to T16), which
`docs/reports/probe101/tables101.py` generates from the records in `results/builder101/` and
`results/builder101b/`; its `--check` regenerates the tables and compares them, and refuses
records made at another commit than their group's. The class step's code and its tests were
commit 7c98106, the probe 67123ae, the CI job's list d220a46; round 1 (section 8) changed the
code and the tests at c55a2d0 and 959a21d. The CTest, parity, replay, chain, Windows and
CPU-only records were remade at 959a21d, the plant records at 2f09e48 (the plants' own commit),
round 1's node measurements (T11 to T13) at 959a21d, and the timings of T4 to T7 and T10 stay at
7c98106: they are the device's seconds for a step and for its parts, which round 1's host-side
change (a step's buffers kept in the solver) and its unrolled form (a third form beside the
other two) leave as they were.

### The predictions scored (T0)

- **(a) HOLDS.** Every block of the class step on the device equals the CPU core's in every bit
  on every planted input: the `DeviceTransport.*` CTests and the binding's parity module pass
  (T1).
- **(b) HOLDS.** All 200 of prompt 90's captured steps equal the CPU core's in every bit: the
  field, the record, the ten budget terms and the breach verdict (T2). None of them is capped
  or breaches; the CTests carry those.
- **(c) HOLDS.** Every step of three chains of 1,000 steps of five classes equals the CPU core's
  (T3). The prompt's 320x120 chain from the run's first step ends before the release (see
  "Deviations"), so a third chain of 1,000 steps from two steps before the release was added.
- **(d) HOLDS.** The fused form takes one node per Jacobi iteration where the unfused takes six,
  nine when the max-norm stop holds (T4), and less time per iteration on all three grids (T6).
- **(e) FAILS.** On 320x120 the device's fused class step, as the host sees it, is about three
  times faster than the CPU core's, not five (T7). On 160x60 the two are close, and on 80x30 the
  CPU core is faster.

### 1. The kernels and the graph of a class step

`cuda::transport::solver` (`core/cuda/include/cfdcore/cuda/transport.hpp`,
`core/cuda/src/transport.cu`) steps one class on the device, its class fields resident there
between steps. The work divides by what fixes it:

- **What the grid fixes** is set up on the host by a CPU core `transport::solver<2>` the device
  solver holds, and copied once: the volumes, the face areas, the conductances per unit
  diffusivity, the reaches of the face eddy viscosity, the masks of the faces that carry a flux,
  of the interior faces and of their SOLID sides, the QUICK weights, the lines' faces and the
  non-SOLID cells in order. The CPU solver gains accessors for them and nothing else.
- **What an interval fixes** is computed on the device, once per interval as on the host: the
  face eddy viscosity, each class's advecting velocities, volume fluxes, deposition per face,
  conductances, deposition per cell and stable step (the largest rate kept by its bits), the
  source's total and each recirculating intake's drawn flux. The inputs are checked first on the
  host by the CPU core's own checks (`transport::solver::check`, set_interval's checks in its
  order, made public), so a refusal is the CPU core's by construction. The host plans what the
  conditions fix as structure: which faces each sum of the booking reads, in which order, and
  the pairwise plans of those sums.
- **What a step does** is on the device, as one CUDA graph per class and form, recorded on the
  fields it reads and writes and recorded again when they move or an interval is set (21 nodes
  outside the loop, T4):
  1. `copy_check_kernel`: the start field with the SOLID cells at zero, the field's finiteness
     (read before the zeroing, as the reference reads it) and the step against the class's
     stable step, decided by the last block to finish; a conditional IF node holds the rest of
     the step, so a refused step books nothing.
  2. Batch A (the initial content and each intake's terms), `recirculate_kernel` (the initial
     content booked once, each discharge's value written air by air), `flux_kernel` (every face
     of both directions: the boundary faces, the limited QUICK or upwind interior faces, a vent
     face's value in place of the scheme's), `update_kernel` (the explicit update and the
     source), batch B (the domain faces' and the vents' fluxes) and `book_kernel` (the source,
     the inflow and the outflow booked in the reference's order, the supply S_n and the step's
     bound; a bound negative or NaN refused after the booking, as the reference refuses it). A
     second IF node holds the solve.
  3. `setup_kernel`: the diagonal, the right-hand side, whether any cell diffuses and the stop
     (the tolerance times the largest |b|), the last block setting the solve's state and the
     while node's flag.
  4. The Jacobi loop, a conditional while node, in one of the two forms of section 2.
  5. `final_kernel` (the last residual's leftover when the solve formed none from it, ADR-016's
     `final`), `finish_kernel` (the returned iterate into the output where it is not already
     there), batch C (the deposition through the interior faces and the domain faces by slot,
     and the current content) and `close_kernel` (the leftover, the deposition and the current
     content booked in the reference's order, the record, and the breach test against S_n).

  The iterate alternates between the output field and a scratch field by the sweep count read
  on the device, with C* as the first iterate, so no sweep copies a field and a solve makes at
  most one copy, at its end (ADR-018 F's note on the planted solve). The refusals and the record
  are left in a report on the device that the host reads after one wait; a chunk of steps of a
  class is launched with no wait between them, a step after a refusal in the chunk doing
  nothing. A CUDA error is a `cuda::status`; a refusal is the CPU core's `transport::refusal`,
  and the binding raises both as the CPU core's binding raises them, a CUDA error as
  `_cfdcore.DeviceError`, an exception of the core's own (ADR-017 B).
- **The sums.** Each sum the booking, the bound or the stop reads is a pairwise plan
  (`core/cuda/src/pairwise_plan.hpp`, prompt 100's plan moved to a header, now planning several
  sums together), each sum NumPy's `np.sum` or its buffered sum over a strided slice bit for bit.
  The booking's thirty or so sums go through three batches a step (`sums.hpp`, `sums.cu`): a
  terms kernel writes every sum's terms, one kernel makes every leaf and one block every inner
  node and every sum's total, two kernels a batch rather than two a sum. The leaf's sum is one
  device function (`pairwise.cuh`) that the reduction plans now call too.
- **The shared expressions.** Each element's arithmetic is one function marked
  `CFDCORE_INLINE CFDCORE_SHARED` (ADR-018 G (1)), which the CPU core's blocks call on a block's
  elements and the kernels one element per thread: `scalar_cells.hpp` (the boundary nodes, the
  upwind, QUICK and vent face fluxes, the stencil's neighbour terms, residual and Jacobi update,
  the system's diagonal and right-hand side) and `transport_cells.hpp` (finiteness, the start
  value, the harmonic mean, the advecting velocity, the conductance, the divergence, the
  explicit update, the source and the deposition term).
- **The interval's arrays** change size with the conditions (the recirculations, the faces each
  slot books), so the run object gains an interval arena (`device_resources::
  reset_interval_arena`): made anew when an interval is set up, the graphs cleared with it since
  they hold its addresses, freed with the run. CLAUDE.md allows an allocation when an interval is
  set up; a step allocates nothing.

### 2. The fusion and what it saved (T4, T6, T11, T13)

The **unfused** form composes prompt 100's components: a sweep kernel (the residual and the
next iterate), the maximum plan's two kernels, a test kernel (the residual counted, the
max-norm stop read, a conditional IF node entered when it holds), in that IF node the
leftover's pairwise plan and a kernel that forms the leftover and tests it against its bound,
then a decision kernel that ends the loop or counts the sweep: six nodes an iteration, nine when
the stop holds. The **fused** form is one kernel an iteration: each block sweeps its cells and
keeps its largest |r| (a NaN kept), the last block to finish combines the blocks' values, counts
the residual, forms the leftover itself by the pairwise plan when the max-norm stop holds (ADR-016's
order: the max-norm test first, then the leftover from that residual in NumPy's order), decides,
and sets the loop's flag. Every bit is the unfused form's and the CPU core's.

The fused form's time per iteration is below the unfused form's on every grid, and the share it
saves falls as the grid grows and the sweep's own work grows (T6).

What the nodes cost (T5, T11, T13). Round 1 corrected the account this section first gave. T5's
chain and while graphs made their conditional handle with the default-assign flag, which the step
graph's handles do not use and which costs time at every launch (T11's `_assign` rows beside the
others); T5's finding that a graph with a while node costs a hundred microseconds more than a
chain of kernels was mostly the flag's, and the sentence that the while node's own cost per iteration is
most of a small iteration's is withdrawn. Made as the step graph makes them, a conditional node
that follows another in a graph costs tens of microseconds whether it is an if or a while node,
run or skipped, and one nested in another costs a microsecond or two, so the step graph's three
(nested one in another) cost little; a kernel that reads a flag on the device and returns costs a
third of a microsecond; a while node's iteration costs about three microseconds beside its kernel
(T11). In the step itself, the iteration's time less the fused kernel's own, which is what the
while node adds, is less than a fifth of it on every grid (T13).

### 3. The tests (T1)

`core/cuda/tests/test_transport.cpp`, the class step's CTests labelled `cuda`. A planted room (a SOLID block on
the floor and a SOLID shelf clear of the floor and the ceiling, so that every orientation of a
face beside a SOLID cell exists; face velocities of both signs with zeros; inflow values,
deposition, surface codes and settling planted per class) is stepped by the CPU core and the
device, three steps of three classes in both forms, and every block compared by its bits: the
interval's quantities, the start field, the recirculated inflow values, the advective fluxes,
the explicit update, the field, the record (with the leftovers formed) and every class's ten
budget terms. The rooms: the vents on the shelf's four sides with three recirculations per class
(fractions 0, 0.37 and 1; intakes and discharges on x and y faces with the SOLID cell on either
side, one face both intake and discharge, the fractions rotated by class); upwind and laminar
without vents; a field at rest; the product grid 320x120; zero and subnormal fields. Beside them:
the implicit system's diagonal, right-hand side and stop against `scalar::implicit_system`; the
stop at equality (a tolerance whose product with the largest |b| is the largest residual after k
sweeps exactly), met on the cap's last sweep (converged, not capped) and the cap one sweep short;
a breach; the breach tested at its limit against the total supplied (a limit whose product with
S_n equals the leftover breaches, the next above it does not); a step equal to the stable step;
the refusals with their numbers (a field not finite, in a SOLID cell too; a step above the
stable step; a negative bound; a step not finite or not positive; an interval's input); a chunk
of steps; a step after a refusal in its chunk; a graph recorded again when its fields move or its
interval changes; the nodes of each form; the device's memory returned; the programming errors.

`tests/test_core_cuda_transport.py`: `_cfdcore.DeviceTransportSolver2` against
`_cfdcore.TransportSolver2` on prompt 90's meshes and cases (`tests/test_core_parity.py`'s): the
64 class-step cases in both forms, their interval quantities, the recirculation on every kind of
face, one solver through a source that starts and stops, a flow switch and other vents, a
breach, the refusals, the resident field advanced in chunks. It skips where the module was built
without CUDA or finds no device, and fails instead under `CFD_REQUIRE_CUDA=1`.

Round 1's tests (section 8) are in both files.

The CPU core's suites pass on the rebuilt module: its CTest and every parity module (T1), with
CUDA on and with CUDA off as CI builds it (T1). The Windows suite found one failure, which is
the branch's: CI's core job names every parity module and a test checks the list, and the new
module was not on it. The job now names it (d220a46; in CI, built without CUDA, it skips), and
that test passes again (T1).

### 4. The replays and the chains (T2, T3)

Prompt 90's 200 captured calls replay on the device equal to the CPU core in every bit, and the
CPU core equals the capture in every call (T2). The chains take their inputs from the
reference's own march (`probe101.py capture`): each interval's conditions per class and keys once,
each input once by its digest, each step's size and inputs' digests and the digest of the field
the reference returned, and each class's first field. The CPU core steps the chain on the host
and the device on its resident fields, every interval set on both as the march sets it; after
each step the device's field is read back and compared with the CPU core's, with the record and
the class's budget. All 15,000 class steps equal, and the CPU core's field equals the reference's
digest in every one of them (T3).

### 5. The timings (T6, T7, T10, T12, T13)

Each timing reads the device after it has been held busy (ADR-018 F), the ways in rounds with
their order rotated, in three processes each started after twenty seconds of idle, on mains
power with no local model server or game running; the editor was busy as the second process
started (T10), and the device's own times agree across the three processes (T6). The class step as the host sees it
(T7): on 320x120 the device's fused step is about three times the CPU core's speed, which fails
(e); on 160x60 they are close; on 80x30 the CPU core is the faster. Round 1 split the device's
time (T12, T13). Outside the Jacobi loop, nearly all of the time is the 18 kernels' own
durations; the nodes and the gaps between kernels are a few microseconds. The largest are the
three batches of sums (a terms kernel, a leaves kernel and a combine kernel each), the final
leftover (one block), and on the two larger grids the flux; the set-up of the implicit system
and the explicit update follow. In the loop, an iteration is mostly the fused kernel. The host's launch, wait and
read each step are the difference between T7's per-step times and its chunk column. The CPU
core's step grows with the cells and the device's much less, so the ratio improves with the
grid; on the product grid it is three, not five.

### 6. The CPU core's object code (T8)

Sharing the expressions moved 19 of the CPU core's 813 functions' object code (the QUICK and
upwind runs, the conjugate gradients' residual, the vents' pass, `step`, `set_interval`,
`book_deposition`, the constructor, and `march` through the record's new field; the Jacobi sweep
and the set-up are main's). The vectorisation report counts the same loops in both builds. The
class step, timed by main's module and the checkout's in six alternated rounds, differs by less
than the rounds' spread; direction 0's limited QUICK flux, the kernel whose code moved most,
reads a few per cent slower by the medians, its rounds overlapping main's, and direction 1's the
same (T8). Every run returns the same fields, and the parity modules pass unchanged.

### 7. The planted defects (T9, T15)

The prompt's seven and nine of the builder's (round 1's are in section 8), each an exact-text
edit of `transport.cu`, each caught by the `DeviceTransport.*` tests: the leftover formed before the max-norm test passes
(the count of leftovers formed); a slot's deposition summed out of order; a recirculation's
fraction applied to the next discharge; the source added after the solve; the breach tested
against the step's own supply (the test at the limit); the fused kernel's last block reading
partials not yet written; the cap's last sweep not flagged (a capped solve recorded converged);
and the cap read before the stop, the stop strict, the final leftover skipped, the vent override
dropped, the stable step strict, the initial content booked every step, a high domain face read
at its line's first cell, the graph key ignored and a far SOLID node read as a cell.

### 8. Round 1 (prompt 101b)

Review 101 (APPROVE, six Suggestions) and test 101 (one Bug in three instances, three
Suggestions, one UNKNOWN) were answered on the same branch.

- **Three untested behaviours (test B1).** CTests and plants for a room with nothing supplied (the
  acceptance at equality, the breach test's zero leftover, in both forms), a capped solve after a
  converged one on one solver (the reset of the residual id the leftover was formed from), and a
  breach at a later step of a chunk (the steps after it not taken, the breach attached to its
  own record, the field and budget the CPU core's after that step). Each has a plant that fails
  it (T9).
- **The tester's other eight rules (test S1).** A NaN bound, a SOLID cell's rate out of the
  stable step, a discharge named by two recirculations, a field not finite beside a step above
  the stable step, a system that does not diffuse (review S3), a step after a new interval, and
  an empty sum's zero are tested, each with a plant (T9). The `diffuses` ternaries of the
  close, finish and final kernels read the same either way once the set-up has zeroed the words
  they test, so a plant of each survives (`equivalent_*` in T9); they are kept as the guards of
  a path no run meets. The same holds for the loop entered on a system that does not
  diffuse and for the unrolled prefix's nodes returning at every call (results equal, only the
  time differs).
- **A fault the new tests found.** A failed `cudaMalloc` leaves its error as the runtime's last
  error, and the next launch's check (`cudaGetLastError`) reported it as its own: a solver made
  after an out-of-memory refusal failed at its first kernel. `status_of` now clears it once it
  has reported it; the CTest and the binding's `DeviceError` test make a solver after the
  refusal and step it, and the plant `error_left_pending` fails them.
- **Host buffers (review S2).** A step's host side kept its report buffer and outcomes in
  vectors made on each call; they are in the solver's state, sized when the solver is created
  (after the device has agreed to the chunk), so a step allocates nothing on either side. A caller's
  vector given to `steps` grows only if its capacity is short.
- **`advance` (review S4).** A refusal that ends a chunk is raised as `step` raises it and the
  records before it are not returned; the resident field and the budgets hold those steps, and
  the breaching step, and no step after it. The docstring and the comment say so, and the
  binding's Python paths (`step_resident`, `timed_steps`, `nodes`, `recordings`, the refusals of
  a count and of a class, `advance`'s refusal, `DeviceError`, a chunk of none) are tested.
- **The two fused-form plants in the unfused form (review S6)** are in T9
  (`leftover_before_test_unfused`, `stop_strict_unfused`).
- **The plants (T9, T15).** The builder's list is now 39 plants; every one is caught but the five
  `equivalent_*`, which change nothing the results show (above). The tester's own, run again with
  its harness against this head (T15), are all caught, the thirteen that survived included.
- **The first round's timings and the code since (T14).** The device's object code at the head
  and at 34da87d (the first round's code for the core) was compared kernel by kernel: every
  kernel of the first two forms is the same, so T4 to T7 and T10 stay at 7c98106.
- **The tables (test S2).** `tables101.py` counts T3's rows and those that differ, and `COMMITS`
  names the timings' group.
- **The shared expressions (review S5), Alex's decision, 2026-11-30.** The shared marks stay on
  the expressions both sides call, though they moved the CPU core's object code in 19 of 813
  functions (T8): one expression cannot drift between the CPU core and the device, and the one
  kernel that read slower (direction 0's flux, about 4% by the medians) lies inside main's
  range. ADR-018 G records it as built, and the pull request says so.
- **Where the time goes (review S1), T11 to T13.** Measured on mains power with no game or
  model server running and the device held busy first (the state is T16: Windows was busier
  around the third process, which T11 shows beside the other two, and the tables take the
  median of the three). The conditional nodes: T11. The 18 kernels' own times and what is left for the nodes: T13. The
  unrolled stop, the fused iteration as plain kernel nodes that return at once once the stop has
  held, with a while node past them (`jacobi_form::unrolled`, the binding's `form = 'unrolled'`
  and `unroll`; bit for bit the fused form's, run at three prefixes in CTest and the parity
  module): T12. It gains a few microseconds to some per cent of a step at four sweeps and more, and
  loses a few microseconds on a solve of none or one when its prefix is long, by the prefix and
  the sweeps, so fused stays the default. What the nodes cost is small
  beside the kernels' own work, so the class step's time is cut by its kernels (the sum
  batches, the one-block final leftover, the flux), not by fewer nodes.


## Deviations and limits

- **The 320x120 chain and the release.** At the 320x120 run's step, its first 1,000 steps end at
  about 3.6 s, before the release at 10 s; every field of that chain is zero and no solve sweeps
  (T3's first row). The prompt asks for the release included, so a third chain of 1,000 steps
  starting two steps before the release was captured from the same run and stepped the same way
  (T3's last row: the source switched on at its second interval, up to ten sweeps). Both are
  recorded; neither differs.
- **The vents chain's run** is prompt 90's vents scenario with `t_end` 20 s in place of 3 s, so
  that 1,000 steps fall inside it (`docs/reports/probe101/scenario_vents80_chain.yaml`); its
  flow is solved from rest by the reference as prompt 90's was, its `mass_imbalance_tol` kept.
- **The 160x60 frame's interval.** Prompt 90 captured no 160x60 run, so this probe captured the
  last step of prompt 97's stored 160x60 dust release from the reference's own march on that
  run's stored flow states (`capture late160`), as prompt 90 captured the other two grids'.
- **What runs on the host.** The grid's arrays come from a CPU core solver the device solver
  holds, an interval's inputs are checked by the CPU core's checks, and the structure the
  conditions fix (which faces each booking sum reads, and the sums' plans) is planned on the
  host; every value is computed on the device. The interval's quantities are compared with the
  CPU core's in the tests (T1).
- **The CPU core's changes.** `transport::step_record` gains `leftover_sums` (the leftovers the
  solve formed, which a test of the order of ADR-016's acceptance needs), `transport::solver`
  gains `check` and read-only accessors; `TransportStep2` exposes the record's other fields. The
  CPU core's results are unchanged (the parity modules), its object code moved in 19 functions,
  and its timing is inside the spread (T8).
- **The unfused form** shares everything outside the loop with the fused one, the final
  leftover's one-block kernel among it; the two differ in the loop's body alone.
- **The timing of (e)** is through the bindings on both sides, Python's call included on both;
  the device's step reads its record and status back each step, as the rule says, and the
  chunk beside it shows what one wait per chunk leaves (T7's last column).
- **The whole suites.** The first round ran no whole Linux suite (CTest with CUDA on and off,
  every parity module and the Windows suite were; the Windows suite at 7c98106). Round 1 ran
  both whole suites at 2f09e48, the Windows one and the one under WSL2 with the core and the
  device required (T1).

## For Alex

- **(e) fails.** The device's class step on 320x120 is about three times the CPU core's, not
  five; on 80x30 the CPU core is faster (T7). Round 1's measurement of where the time goes
  (T11 to T13) corrects the first account: it is the 18 kernels' own durations outside the
  loop and the fused kernel inside it, with a few microseconds for the nodes and the gaps; the
  host's launch and wait each step (T7) is beside it. The march's loop on the device (ADR-018
  K, 5) removes the per-step wait (a chunk of steps, one wait, T7's last column). What cuts
  the device's time is in the kernels: the three batches of sums (nine small kernels in
  sequence), the final leftover's single block and the flux on the larger grids;
  joining the three batches' kernels would save part of the sums' time, each change a
  measurement before and after (the nodes it removes are not what it saves).
- **The CPU core's code moved** in 19 functions for the shared expressions, with the same loops
  vectorised; the class step's timing differs by less than the spread, and direction 0's flux
  reads a few per cent slower by the medians (T8). Sharing an expression that the
  CPU core's block already wrote inline is a change of object code each time. Alex decided on
  2026-11-30 that the marks stay (section 8): one expression cannot drift between the CPU core
  and the device.
