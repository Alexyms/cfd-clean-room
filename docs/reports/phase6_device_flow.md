# Phase 6 Step 7, Seventh Pass (second half): the Flow Solve Resident on the Device (prompt 105)

**Date:** 2026-12-03
**Prompt:** 105 (`docs/prompts/cc-prompt-105-device-flow.md`)
**Branch:** `phase6/device-flow`
**Status:** built; (a) to (d) hold. Round 1 (prompt 105b, 2026-12-04): the tests and
departures of review 105 and test 105, S6 diagnosed, the host form the default. Every number
below is a cell of the tables in `docs/reports/probe105/tables105.md` (T0 to T12 from
`results/builder105/`, T13 to T18 from `results/builder105b/`).

This is the second half of ADR-018 K's seventh item: the rest of the flow solve on the device, bit
for bit the CPU core's (ADR-018 C). The turbulence model (the eddy viscosity, the strain, the
production and decay of both variants, the pseudo-time step, the advection of k and eps, the
implicit solves by conjugate gradients with the Jacobi fallback, the positivity test), the wall
functions and the turbulence model's boundary (the wall viscosity, the conditions, the inlet
values, the vents) with prompt 104's elementary functions, the eddy viscosity's relaxation, the
outlets' extrapolation, the stopping rule (conditions (a) to (e), the window, the rate fit, the
median over the FLUID cells, the imbalance sums) and the outer iteration: a chunk of outer
iterations a graph, the stop read on the device, the warm start, the resume and the checkpoints at
the CPU core's iterations. The flow state stays resident and is handed to the march on the device
without crossing to the host. Under `solver.backend: cuda` the stage list names the whole run.

The form of the coarsest pseudo-inverse (ADR-018 F, reopened by Alex in round 1 of prompt 103) is
measured here inside resident solves from rest, and the measurement goes to Alex to choose.

## The predictions

Set by the orchestrator in prompt 105 (2026-12-03), and committed alone before any run.

- (a) Every block of the turbulence model, the walls, the stopping rule and the outer iteration on
  the device equals the CPU core's bit for bit on every planted and captured input.
- (b) Every run under `cuda` equals its `core` run bit for bit in every dataset but the backend's
  name, the stage list and the configuration's hashes, every flow state's outer count included.
- (c) Both restarts equal the uninterrupted `cuda` run bit for bit.
- (d) The steady flow solve from rest on 320x120 is at least twice as fast under `cuda` as under
  `core` in the faster of the two pseudo-inverse forms, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, and every compared run with `NPY_DISABLE_CPU_FEATURES=X86_V4` and one BLAS
thread. At most three solver processes run at once, and at most two on 320x120. The tables are
generated from the records by `docs/reports/probe105/tables105.py`, whose `--check` regenerates
them and compares.

"Bit for bit" compares the 64 bits of every value, the sign of a zero among them, and every count,
flag and status. The one exception is ADR-018 C's rule of round 1 of prompt 103: where both values
are NaNs they are equal whatever their sign and payload bits. The tables count such pairs apart.

- **(a).** Each block of the device's flow solve against the CPU core's on the same inputs, in the
  `cuda` GoogleTest files of this pass and in their parity modules
  (`tests/test_core_cuda_turbulence.py`, `tests/test_core_cuda_flow.py`): the eddy viscosity, the
  corner gradients and the strain, the terms of both variants (RNG's R of both signs), the
  pseudo-time step, the advected and the explicit fields by upwind and by UMIST, the
  conductances, each implicit solve (converged by the conjugate gradients, at their cap, and with
  a value left at or below zero, the last two falling back to Jacobi), the positivity test passing
  and failing, the step whole; the wall viscosity, the conditions (walls moving and resting,
  obstacles and corners, vents, exhausts), the outlets' extrapolation, the effective viscosity and
  its refusals, the relaxation, the cell centres and the largest change; the stopping rule's
  conditions one at a time, (e) on and off, the window filling and full, a non-finite step, the
  median over the FLUID cells (odd and even counts), the imbalance summary; and the outer
  iteration's chunk on planted rooms, its records and failures. Then the captured inputs: prompt
  94's 50 captured turbulence and wall calls (`results/builder94/captures/`, ten from each of five
  rooms) handed to the CPU core's `KEpsilon2` and `TurbulenceBoundary2` and to the device's, built
  from the same arguments; and prompt 95's captured solves (`results/builder95/captures/`: the
  80x30 and 160x60 product rooms, the 40x40 cavity and the 80x30 door leak's states) solved on the
  CPU core's `Flow2` and on the device's flow solve side by side, one outer iteration a chunk, every
  resident field and every record compared after each outer iteration, with each captured window's
  steps handed to both rules. Holds when every output of every planted and captured case, and of
  every outer iteration of every replayed solve, is equal. A difference is recorded at its first
  place (the outer iteration, the stage, the block, the cell) and stops the pass (the prompt's
  rule).
- **(b).** Prompt 102's runs (`docs/reports/probe102/probe102.py`): the five product scenarios on
  80x30 and 320x120 and the 40x40 cavity's steady solve, each under `core` and under `cuda` from
  the same configuration but its backend, compared dataset by dataset and attribute by attribute
  by prompt 102's comparator. Holds when, in every pair, the only differing datasets and
  attributes are the backend's name, the stage list and the configuration's two hashes, and every
  flow state's outer count is equal.
- **(c).** The door leak on 80x30 under `cuda`, interrupted twice and restarted: once at a steady
  checkpoint inside its first flow solve, once at a march checkpoint, each restarted run compared
  with the uninterrupted `cuda` run. Holds when both restarted files equal the uninterrupted one in
  every dataset and attribute.
- **(d).** The steady flow solve from rest of the 320x120 dust release's first flow state, through
  the product's solver (`core_backend.steady_solver(...).solve_steady()`), its wall time: under
  `core`, under `cuda` with the coarsest pseudo-inverse formed on the device (the default), and
  under `cuda` with it formed by the CPU core between two launches (the option), in one process,
  in rounds with their order rotated, the device held busy for at least a second before each
  device solve, the device's clocks sampled by `nvidia-smi` through every timed solve and the
  machine's state (mains power, the processes running) recorded. The 80x30 and 160x60 solves are
  timed the same way and recorded, not scored. Holds when the `core` solve's time is at least
  twice the faster form's in every round. The two forms' times on all three grids go to Alex.

## Results

Every number is in `docs/reports/probe105/tables105.md` (T0 to T12), which
`docs/reports/probe105/tables105.py` generates from the records in `results/builder105/`; its
`--check` regenerates the tables, compares them, and refuses a record made at another commit than
its group's. The code of every run is c6e045a's, built and installed by the build of record
(`CFD_CORE_CUDA=ON bash scripts/build_core.sh` under `CFD_REQUIRE_CUDA=1`, CTest whole passing).
The replays and the runs were made while three commits that change nothing a run executes
followed one another (ebfc790, the probe; 3f03d8c, a comment in `flow.hpp`; c524f3d, the probe's
replay of the laminar cavity's window, rerun after it), and each record names the one it finished
at. The comparison and the suites were made at fcb8fd2, which adds the probe's warm replays and
end-to-end run, this pass's documentation and the correction of prompt 103's stale device tests
(section 7). The timing of record was made at eb52553, and the `dust320` run alone at dcdacae;
both change the probe alone (section 6).

### The predictions scored (T0)

- **(a) HOLDS.** All 50 of prompt 94's captured turbulence and wall calls equal the CPU core's in
  every output, the step's k, eps and nu_t, its solves' iterations and fallbacks, the wall
  viscosity and every condition (T2). Every flow state of prompt 95's four captured cases equals
  the CPU core's at every outer iteration, every resident field by its hash after each, the
  residuals, the rule's readings and the outer count, and each captured window handed to both
  rules gives the same estimates (T3). This pass's GoogleTests and the device's six parity
  modules pass at the commit of record (T10). No difference was found, so the prompt's stop did
  not arise.
- **(b) HOLDS.** In each of the ten scenario pairs the `cuda` file differs from the `core` file in
  the stored configuration's text, the stage list and the configuration's two hashes and nowhere
  else, and every flow state's outer count is equal (T4); the cavity's steady solve is equal in
  u, v, p, the residuals and the rule's readings at the same outer count (T5).
- **(c) HOLDS.** The door leak restarted from its steady checkpoint at outer iteration 1,000 of its
  first flow solve, and from its march checkpoint, each equals the uninterrupted `cuda` run in
  every dataset and attribute (T6).
- **(d) HOLDS.** In both rounds of the timing of record the CPU core's steady solve from rest on
  320x120 takes more than four times the faster form's, the host form, and more than twice the
  device form's (T0, T7, T8). The timing of record is one process, its rounds rotated, as the
  scoring rule asks; an attempt at a second was disturbed (section 6).

### 1. The turbulence model and the walls on the device

`cuda::turbulence::model` (`core/cuda/include/cfdcore/cuda/turbulence.hpp`) is made from the CPU
core's `turbulence::model<2>` and copies its fixed arrays (the widths, the far shares, the areas,
the vents, the pairs' spans and their defined flags, the variant and the scheme) through read
accessors the CPU core's class gains for it; nothing else of the CPU core's library changes. Its
kernels transcribe the CPU core's blocks one element a thread: the eddy viscosity, the corner
gradients (u's and v's, at the stored value where a pair is not defined and at the distance to
the wall beside an obstacle), the strain, the terms of both variants (RNG's R split by its sign
as the CPU core splits it, one part in eps's growth and the other in its decay), the pseudo-time
step, the
advected fields by upwind and by UMIST, the explicit fields, the conductances, and the step: two
implicit solves by conjugate gradients in the CPU core's blocked order, each falling back to
Jacobi from C* at the cap or where the iterate holds a value at or below zero, then the positivity
test. `cuda::walls::boundary` is made from the CPU core's `walls::boundary<2>` the same way: the
wall viscosity (the wall cells' stand-in maxima, the log law with prompt 104's `log`, the
tangential velocity at each wall face) and the conditions (the walls moving and resting, the
obstacles and corners, the inlets' k and eps with `pow`, the vents, the outflow copies). Each is
reached from Python as `DeviceKEpsilon2` and `DeviceTurbulenceBoundary2`, with the CPU core's
`KEpsilon2` and `TurbulenceBoundary2` interfaces; the parity module and the replay of prompt 94's
calls use them.

### 2. The stopping rule and the outer iteration

`cuda::flow::solver` (`core/cuda/include/cfdcore/cuda/flow.hpp`) is the CPU core's
`flow::solver<2>` on the device. Its modules are the device's predictor (prompt 104) and corrector
(prompt 103), the turbulence model and walls above, and the CPU core's outlets, whose face lists
it copies. An outer iteration is the CPU core's, in its order: the outlets' extrapolation, the
effective viscosity and its refusals, the stencil's and the walls' viscosities, the prediction, the
correction, the checks of the faces and the conditions, the k-epsilon step, the relaxation of the
eddy viscosity and its largest change, condition (e)'s scale (nu plus the median of nu_t over the
FLUID cells), the cell centres and the velocity step, and the stopping rule: the window, pushed
oldest first, the rate fit by the device's `log` and `exp` with its dot product in `reduce`'s
order, the imbalance's summary by the reduction plans, conditions (a) to (e). The median is a
radix selection over the value's bytes, the one middle rank for an odd count and the two for an
even count, their mean NumPy's pairwise sum of the two.

A chunk of outer iterations is one graph (ADR-018 F as built): an entry kernel, then a while node
whose body is an outer iteration, the prediction and the correction recorded into it on the
stream the three share. The stop is read on the device and the host waits once a chunk, then
reads the chunk's records. A failure ends the chunk where the CPU core's ends. What a failure
names that the device does not form (the bad cells of k or eps, which condition failed) is formed
after the chunk by the CPU core's own checks on the device's arrays. The warm start, the resume
from a checkpoint's window (`restore`, checked by the CPU core's rule) and the checkpoints fall at
the CPU core's iterations, since the scenario runner asks for chunks that end at a checkpoint.
Under the corrector's option `coarsest_on_host` an outer iteration is two graphs with the CPU
core's eigensolver between them.

### 3. The whole run on the device

Under `solver.backend: cuda`, `core_backend.flow_modules` builds the device's four modules from
the CPU core's, and `flow_solver` returns `_cfdcore.DeviceFlow2`, `Flow2`'s interface on the
device; the scenario runner, the warm start, the resume and the checkpoints are the
orchestration's own code, unchanged. `DEVICE_STAGES` is `("march", "flow")`, which the run file
records and the restart hash covers (ADR-018 J, ADR-017 E). The solver keeps its device flow solve
after a solve, and the time integration hands it to the march's interval: `DeviceMarch2.interval`
then copies the faces and the eddy viscosity from the flow solve's arrays into its own on the
device (`flow_source`) and counts the hand-over (`handovers`), so the flow state does not cross to
the host between the solve and the march. The march's checks of an interval's inputs are still
the CPU core's, on the host copy the scenario runner writes to the run file, which holds the same
bits. The parity module's `test_a_cuda_run_hands_its_flow_states_to_the_march_on_the_device` runs
a scenario under `cuda` and counts one hand-over a flow state.

### 4. The tests

The `cuda` GoogleTests of this pass (`core/cuda/tests/test_turbulence.cpp`, `test_flow.cpp`)
compare every block of the model and the walls on planted rooms (both variants, RNG's R of both
signs, upwind and UMIST, walls moving and resting, obstacles and corners, vents), a solve at its
cap and one leaving a value at or below zero, each falling back, a positivity failure, and the
flow solve chunk by chunk in six combinations of the modules and the rule, under a fixed
viscosity, with a capped correction, resumed from a restored window, and its refusals. The parity
modules (`tests/test_core_cuda_turbulence.py`, `tests/test_core_cuda_flow.py`) compare the same
blocks on the reference's rooms through the bindings, outer iterations of every case, whole solves
in both forms of the pseudo-inverse, every failure the device can reach, a solve stopped at a
checkpoint and resumed, the rule's conditions one at a time with (e) on and off, the window
filling and full and a non-finite step, the median on odd and even FLUID counts, the imbalance
summary, the hand-over and the refusals. Prompt 94's and 95's captured calls are the probe's (T2,
T3). The counts are T10.

### 5. The replays, the runs and the restarts (T2 to T6)

Prompt 94's 50 calls (ten from each of five rooms, all of the standard variant, upwind and UMIST
among them; RNG is the GoogleTests' and the parity module's planted rooms') and
prompt 95's captured solves (the 80x30 and 160x60 product rooms, the 40x40 cavity and the door
leak's two flow states), solved one outer iteration a chunk with every resident field compared
after each, are T2 and T3. The ten scenario pairs are T4, the cavity T5 and the two restarts T6;
the scenarios on 320x120 reach 4,389 outer iterations in their first flow solve, and the door leak
and the seal break have a second flow state, each equal in its outer count (T4).

### 6. The time, and the two forms of the coarsest pseudo-inverse (T7, T7b, T8, T11)

The steady flow solve from rest of the dust release's first flow state on each grid, through
`core_backend.steady_solver`, in three ways: `core`, `cuda` with the coarsest pseudo-inverse formed
on the device (the default), and `cuda` with it formed by the CPU core between two launches (the
option), in rounds with their order rotated, the device held busy for a second before each device
solve, the SM clock, the utilisation, the power and the temperature sampled every 100 ms by
`nvidia-smi` through every solve (T7). Then check 103b's warm replays: each grid's first 50 outer
iterations from rest, run five times over in each way, the device held busy first and fed
continuously (T7b). T8 puts the two forms side by side.

Every way gives the same fields on every grid (T7's hash, T8), at the CPU core's outer counts. On
320x120 the device form takes about half the CPU core's time and the host form under a quarter;
on 160x60 the device form is slower than the CPU core and the host form faster; on 80x30 the CPU
core is the fastest of the three (T8). The warm replays order the three ways the same on every
grid (T7b, T8's last column). The SM clock stays at its boost through every device solve and
replay of the record (T7, T7b), so neither form's time is an idle device's.

This settles the question round 1 of prompt 103 left open. There the option's advantage fell away
as the device settled over seconds of short bursts, with 15 ms of host work between corrections.
In a resident solve the host's only work between two corrections is the option's own eigensolver,
and the device stays at its boost clock throughout, so that settling does not arise: the host form
is the faster on all three grids, in every round. The device form's extra time is, by prompt 103's
measurements (T5 to T8 of `phase6_device_pressure.md`), the one-block eigensolver; this pass did
not time it apart.

The 320x120 scenarios end to end through the script are T11: the queue's five pairs, run two at a
time, whose files (b) compares (T4), and the dust release alone, each backend in turn. The device
runs each of them faster than the CPU core, by more alone than beside another run.

Three timing records are kept beside the record. The first (T8b, `timing_first/`, at fcb8fd2) read
the times but not the clocks: its sampler wrote into a pipe read only at the end, which filled
after about two minutes and stopped the sampling (eb52553 writes to a file instead); its times
agree with the record's. The first attempt at the second process (T8c, `timing_disturbed/`)
slowed partway, at the same SM clock: another of the machine owner's programs began a calibration
on the device under Windows at 21:42, which `nvidia-smi` listed as a compute process beside the
probe, and Windows' Disk Cleanup ran from 21:47. A second attempt, begun while the calibration
still ran, was stopped at its first rounds, which ran as slowly (its log is in
`timing_disturbed/second/`). The second process was not made again: another GPU job of the
owner's began as the calibration ended, and the machine stayed busy. The timing of record is
therefore process 1's alone, which the scoring rule (one process, its rounds rotated) asks for;
process 1 finished at 21:38, before the calibration began (T1), and its times agree with the
first record's (T8b). The `dust320` run alone in T11 was made at dcdacae, before the sampler was
fixed: its `cuda` run has no clock samples, and Windows listed a Python process at about one core
before and after it. The queue's runs beside it ran two at a time. The run alone with the clocks
sampled is left for a quiet machine (`python docs/reports/probe105/probe105.py end-to-end` under
WSL2, as `results/builder105/`'s `probe.sh` runs it).

### 7. The suites (T10, T10b)

CLAUDE.md's rule for a change under `core/`: the build with CUDA on and `-Werror`, CTest whole and
its `cuda` label under `CFD_REQUIRE_CUDA=1`, this pass's GoogleTests, the device's six parity
modules under `CFD_REQUIRE_CUDA=1`, then the whole suite on WSL2 and on Windows, at fcb8fd2 (T10).
No test fails; the skips are the suites' own.

The first record of the suites, at 6e41ca5 (T10b), found 13 failing tests, all in prompt 103's
`tests/test_core_cuda_pressure.py`: its steady solves under `cuda` read the device corrector's
own graph recordings, and one test handed `FlowModules.device` to `Flow2` as its corrector. The
backend's wiring (c6e045a) made `FlowModules.device` the device's four modules and records the
corrections into the flow solve's graph, so those tests no longer read what they meant to. The
code was right and the tests stale; fcb8fd2 has them check the solver's `DeviceFlow2` instead and
hand `Flow2` the corrector. The module skips in CI, which has no device, and the builder had not
run it after the wiring; the suites caught it, which is what CLAUDE.md's rule is for.

### 8. Section 0, carried from prompt 104 (T12)

The tester's sets are CTests of `core/cuda/tests/test_elementary.cpp`: `log`'s band about one
dense at both edges (2^24 arguments), `exp`'s and `pow`'s ties at the shift, `pow`'s early return
for huge exponents, bases near one, and 22 constructed arguments where the outer fusion of `log`'s
polynomial decides the last bit. Two CTests count fused multiply-adds: the installed C library's
`log`, `exp` and `pow` (followed through the PLT to the variants, read by `objdump`) against 23, 9
and 21, naming the function whose count moved, and the device form's compiled SASS (read by
`cuobjdump` from the test binary) against the library's. The plants in T12 are edits of the device
form; each fails a test, the outer fusion of `log`'s polynomial by the count alone in the first
record and by the constructed arguments too in the second. Review 104 S1's three sentences of
`phase6_device_elementary.md` now say what its tables give, and `momentum.hpp` documents each
parameter's units and shape and that `launch` needs `upload` first (S3).

### 9. The planted defects (T9)

`plants105.py` builds each of the prompt's eleven defects in a copy of the checkout, configured
with CUDA on and `-Werror`, and runs this pass's GoogleTests and both parity modules against it; a
control with no edit runs first in each stream and fails nothing. Every plant fails at least one
net (T9). Three are caught by the parity module of the flow solve alone: condition (d) without its
absolute value, the relaxation's weights swapped and the median over every live cell. The
GoogleTests' flow solves are a lid-driven box, laminar and under a fixed eddy viscosity (the
coupled solve is the parity module's, as `test_flow.cpp`'s header says), so the relaxation and the
median, which only the coupled solve runs, are not reached there; that the box's error-estimate
solves never decide condition (d) by the imbalance's sign is what T9 shows, and the builder did
not trace it further. The flow state crossed to the host is caught by the hand-over's count, the
one test that tells a copy on the device from one through the host, since the bits are the same.

## Deviations and limits

- **The turbulence model's implicit solves form no leftover.** The CPU core's solves form one that
  the model does not read; the device's do not, and its header says so. No output differs.
- **The details of a failure are formed on the host** by the CPU core's own checks on the device's
  arrays after the chunk, where the device has stopped; the status, the outer iteration and the
  fields are the device's.
- **The form of the coarsest pseudo-inverse is a module switch** (`core_backend.COARSEST_ON_HOST`),
  not a configuration key: both forms give the same bits, so it changes no result and no run file.
- **The probe's records span several commits** that change nothing a run executes (Results'
  first paragraph), and the probe was corrected five times during the pass, each a commit
  before the records it bears on: the timing called `CoreSolver` directly where prediction (d)
  names `steady_solver`, the factory that returns it (ebfc790); the replay of the laminar
  cavity's window read a viscosity step its rows do not hold (c524f3d); the clocks were
  summarised inside the sampler's block, before `nvidia-smi`'s output was read (3751c19); the
  end-to-end run was compared where prompt 102's comparator cannot name it (dcdacae); and the
  sampler's pipe filled after about two minutes and stopped the sampling (eb52553).
- **The timing of record is one process** and the 320x120 run alone has no device clocks
  (section 6).
- **The 13 stale device tests of prompt 103** (section 7).
- **No step needed `sudo`.**

## Round 1 (prompt 105b)

### S6's diagnosis: the plan, committed before the runs

Test S6: three or more processes running this branch's flow solve draw `nvlddmkm` event 13
("Graphics FECS Exception") in the Windows System log, and once a context died with CUDA error
719; one process alone draws none, and the base's pressure module three at once draws none. This
plan is committed before any of its runs.

**The measure.** For every condition: the count of event 13 in the Windows System log (provider
`nvlddmkm`, read with `Get-WinEvent` over the condition's own window, read only), the count of
event 153 beside it (the driver's "Error occurred on GPUID", which the log holds on days before
this branch too), the count of error 719 or `unspecified launch failure` in the processes' logs,
and whether every test passed (each parity test compares the device's bits with the CPU core's).
A condition runs at least 5 minutes, its processes repeating their command until then, and is
repeated so that a context's death is counted, not met once. Before each condition the processes
on the device are listed (`nvidia-smi.exe`) and recorded; another program's work on the device
means waiting. Plants run one stream at a time until this is settled.

**The steps and what each outcome would show.**

1. *The baseline.* The head's `tests/test_core_cuda_flow.py`, three processes at once, three
   times; the base (`origin/main`, built in its own tree) the same with its device modules. Events
   at the head and none at the base reproduce test S6 and make it the branch's. Events at both
   say the cause is older than this branch. None at either says the condition is not
   reproducible on demand, and the steps below then measure nothing; that is reported as it is.
2. *The sanitizer.* `compute-sanitizer` with `memcheck`, `racecheck`, `synccheck` and `initcheck`
   on the `cuda` GoogleTests of the turbulence model and the flow solve, one process. A report from
   any tool is an error of ours, to be fixed whatever the events do. A tool that does not run
   under WSL2 has its message recorded, and its absence of findings is no evidence.
3. *The audit and the fix.* Every kernel under `core/cuda/` read for three patterns: a
   `__syncthreads()` after an exit that can differ across a block's threads; a shuffle or vote over
   a mask that is not the whole warp after a divergent branch; a word written by one block of a
   kernel and read by another block of the same kernel. Each instance rewritten to a form the
   programming model guarantees, the parity unchanged bit for bit.
4. *Both directions.* The fixed head three at once, three times; then a copy of the fixed head
   with only review S7's two idioms restored, three at once, three times. The hypothesis (S7's
   idioms, opened by preemption between contexts) holds when the events go with the idioms and only
   with them: none at the fixed head, the head's rate with them restored. Events at the fixed head
   at the head's rate refute it. Events at the fixed head at a lower rate say the idioms are a part
   and something else another, and step 5 runs.
5. *If the events stay.* Divide by part, three at once each: the GoogleTests' laminar flow solves
   (no IF node), the turbulence module alone, the pressure module, the march's hand-over, the device
   form of the coarsest pseudo-inverse against the host form. The events following one feature of
   the graph with no error of ours shown sends that feature to a small standalone program that uses
   it and nothing of the project, three at once: events there say the driver alone draws them.
   Then the line stops and is reported; no kernel changes beyond step 3's.

If S6 is not settled, CLAUDE.md gains, until it is: a `cuda` run whose record matters runs alone on
the device; an error 719 in a test log is a rerun, not a catch.

### S6's diagnosis: the runs (T13, T14)

Every condition below is a row of T13, made by `docs/reports/probe105/share105.py` from
`results/builder105b/share.jsonl`; no other process was on the device before any of them (T13's
last column). Every run of every condition that did not die passed, and each parity test it ran
compares the device's bits with the CPU core's, so no wrong result was met anywhere.

1. **The baseline reproduces S6, and it is the branch's.** The head's flow module, three at once,
   drew event 13 at about 400 a minute in each of three repetitions; the base's four device modules
   at under one a minute. No context died in either.
2. **The sanitizer does not run here** (T14). Under WSL2 every tool stops at "Failed to initialize
   WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator" and "Device
   not supported", and the tests then run uninstrumented. Running that batch file changes the
   driver's settings, which the security rules of prompt 86 forbid, so this step is no evidence
   either way.
3. **The audit and the fix** (465d7de). The three patterns were found in `turbulence.cu` and
   `flow.cu` only: review S7's two idioms, the same warp helpers in `flow.cu`, and a failure word
   that `flow.cu`'s `corrected_kernel` wrote from block 0 while its other blocks read it. The
   earlier modules (the pressure correction, the class step, the march, the momentum predictor,
   the reductions) vote and shuffle over the whole warp, leave uniformly before their barriers,
   and read another block's words only through the fenced last-block pattern. Each instance is
   rewritten (the commit's message lists them); the parity is unchanged bit for bit (CTest's
   `cuda` label, the turbulence module, and the flow module in each repetition below).
4. **Both directions refute review S7 as the cause.** The fixed head draws the head's rate, and
   the fixed head with only S7's two idioms put back draws the same. The events do not go with
   the idioms.
5. **Divided by part, the events follow a while node nested inside another conditional node on a
   shared device, and the driver alone draws them.** A standalone program
   (`docs/reports/probe105/graphs105.cu`, nothing of the project) does the same trivial work an
   iteration in each mode, three processes at once: a plain graph, a while node, and an IF node
   inside a while node draw none; a while node inside an IF node inside a while node (the form of
   a coupled chunk's outer iteration around its solves) draws them at about half the head's rate,
   and a while node directly inside a while node at about a twelfth of it, every sum right; the
   nested form as one process alone draws none. The project's parts: the laminar and
   fixed-viscosity chunks of the GoogleTests (the pressure solve's while node inside the chunk's)
   draw them at a rate of the same order as the standalone while-in-while; the short `cuda` run of
   the hand-over test and the flow module's whole solves in the device form at the head's; the
   flow module's whole solves in the host form none at all, since that form launches each outer
   iteration from the host, so no while node is nested in another; the turbulence module (whose
   step graphs nest no while node) and the march (which nests each step's solve in its steps'
   while node) at about the base's. So a nested while node is what every high rate has in common,
   and the standalone program shows it is enough for the driver to draw them with nothing of
   ours; it is not the whole of the rate, since the march nests and draws few, and a low rate is
   met without it. (`graphs105.cu` gained its `while_while` mode after the first four modes ran;
   their code is unchanged.)

**What is settled, and what is not.** The flood of event 13 ("Graphics FECS Exception: Logging
error 0x2") is the driver's: it comes with a while node nested inside another conditional node when
contexts are time-sliced, with or without anything of the project, and it changes no result. Under
the host form of the coarsest pseudo-inverse, the default since decision 1, the product's flow
solve nests no while node in its chunk and draws none. A context's death is another matter. One run
died in this round, in the turbulence module three at once at the fixed head (T13), and its record
in the log is not the flood's: at 12:42:17 event 13 "Graphics Exception:
SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed" with an ESR register dump, then event 153, in a window
where the flood itself was three events. Test S6's death this morning left only an event 153 (event
153 also marks the planted device errors of the base's and the pressure module's tests). Deaths are
rare (T13's total over the shared conditions), they meet the turbulence
module as well as the flow module, and their cause is not found. So S6 is settled for the events and
not for the deaths, and CLAUDE.md gains the rule the plan names: a `cuda` run whose record matters
runs alone on the device, and an error 719 in a test log is a rerun, not a catch. The plants of this
round ran one stream at a time and score a device error as a rerun (T15).

### Decisions (2026-12-04), recorded

1. **The coarsest pseudo-inverse's form (Alex; ADR-018 F closed).** The host form is the default
   (`core_backend.COARSEST_ON_HOST = True`, 6b4f4d6): it was the faster on every grid in every round
   with the device's clock at its boost (T7, T7b, T8). The device form stays in the code until the
   gate's cleanup. Carried to Phase 8's design pass (`docs/PROJECT_PLAN.md`): the coarsening stops at
   64 cells or when a side has one cell, so a thin 3D room needs it to continue along the long
   directions.
2. **Small grids (Alex).** No work goes into the device's speed on small grids, and no backend is
   chosen by grid size.

### The commits

| Commit | What |
|---|---|
| 6345304 | section 1's plan, alone, before any run |
| 465d7de | the barriers and shuffles of section 1's audit |
| f895418 | the tests of section 2 and the plants' new scoring |
| 69d5dd5 | review S6 and S8's departures |
| 6b4f4d6 | decision 1: the host form the default |
| c2efb06 | review S3 and S5's text, SYSTEM.md's map |
| 88d21a1 | the probes of this round (`share105.py`, `graphs105.cu`, `rerun105.py`) |
| 46b4dd5 | the default form handed to the corrector only under the multigrid; the refusal test's end time |
| ae404a8 | `rerun105.py`'s path to the checkout (its first run failed at once); the reruns and the end-to-end run are made here |
| this commit | this report, the tables, ADR-018, CLAUDE.md, the plan, and the plants' re-formed `coarsest_form_not_passed` |

The commits run past the prompt's five: the default form is a change of behaviour of its own
(`perf:`), the text of section 3 is a commit before the suites so that they run at a commit whose
`src/` is final, and the probes are committed before their last runs. The first run of the suites,
at 88d21a1, found that 6b4f4d6 handed the host form to correctors under the Jacobi preconditioner,
which have no coarsest level and refuse it: the 18 planted failures of the flow module, which solve
under Jacobi, were refused before they ran. 46b4dd5 hands the form only under the multigrid, and
the suites of T16 are the second run, at that commit. The same run found that the hand-over's
refusal test ended its run before the scenario's event ends.

### Section 2: the tests

Each test is named for what it pins. T15 lists what each plant fails.

- **Test B1, the hand-over of two flow states.** `test_a_cuda_run_with_two_flow_states_is_the_core_run`
  (`tests/test_core_backend.py`) runs the door leak on 80x30, short (closed, open from 2 s to 4 s,
  closed again to 6 s), under `core` and `cuda`: the files are equal but for the configuration's
  text, hashes and stages, and the three intervals are handed two solves on the device, the first
  one again for the third. The tester's plant (every interval handed the first state's solve) is
  T15's `handover_first_state`.
- **Test S1, review S1, the checkpoints.** `plants105.py` now records each net's exit, its report
  and each failure as an assertion or a device error, and scores a net that left no report as
  crashed and a device error as a rerun; T9's round 0 row for `checkpoint_one_late` is scored again
  by that rule (crashed, not caught). The plant is now the tester's form that overruns no buffer
  (every checkpoint under `cuda` one outer iteration late, its count and fields consistent), and
  T15 shows what fails it. The device's resume test asserts where its checkpoints fall, as the CPU
  core's does, and `test_a_device_solves_checkpoints_are_the_cpu_cores_by_value` compares every
  periodic checkpoint of a `cuda` solve with the `core` solve's: count, fields, window, history and
  cap hits.
- **Test S2, a chunk over several launches.** `DeviceFlow2.chunk_capacity` (for the tests; 2,048
  when built, 1 to 2,048) lowers what one launch holds, and
  `test_a_chunk_over_several_launches_is_the_cpu_cores` solves the cavity and the small room at 1 and
  7 outer iterations a launch, whole and to each checkpoint, against the `core` solve.
- **Test S3, a second start.** `test_a_second_start_on_one_device_solver_is_a_fresh_cpu_solve`
  gives the device solver that has just converged its converged fields and solves again, against a
  fresh CPU core's solver given the same fields: every record and field.
- **Test S4, the window with a NaN.** The planted-calls test compares the device's window with the
  rule's after every call, a NaN step among them, and ADR-018 C's "exact in any order" for a
  maximum is qualified: it holds where no value is a NaN.
- **Test S5, the form reaches the corrector.** The whole-solve test asserts the corrector's
  `coarsest_on_host` is the switch's value in each form.
- **Review S2, the hand-over's refusals.** `test_the_hand_over_refuses_a_flow_it_cannot_copy`
  refuses a flow that is no `DeviceFlow2`, a `DeviceFlow2` on another grid and a laminar one on the
  run's grid for a turbulent march (no eddy viscosity); the GoogleTest
  `DeviceTransport.AFlowSourceOfAnotherShapeIsRefused` refuses faces of another length, which no
  flow on the run's grid can have, and the missing eddy viscosity, and takes a source of the grid's
  shape.
- **Review S4, the fallback columns.**
  `test_a_turbulence_solve_that_falls_back_without_failing_is_the_cpu_cores` caps the implicit
  solves at two conjugate gradient iterations, so k and eps fall back to Jacobi in outer iterations
  that do not fail, and compares each outer iteration's fallback counts and convergence flag with
  the `core` solve's.
- **Review S6, the model step's restarts: reported.** `DeviceKEpsilon2.step` reports each solve's
  conjugate gradient restarts from the count the device already kept, and the GoogleTests compare
  them; the header's one departure is the leftover and its sums, which the model's solves do not
  form and nothing reads. Reporting cost one field, where stating a second departure would have left
  a number that differs from the CPU core's for no reason.
- **Review S8.** (a) The corrector refuses a change of its shape once a `DeviceFlow2` shares its
  stream (`test_the_corrector_refuses_another_form_once_a_flow_solve_is_built_on_it`), and both
  headers say so. (b) The imbalance is formed with the corrector's density, as the CPU core's is (a
  read accessor on the CPU core's corrector). (c) The host's copies of the chunk's words and records
  are allocated when the solver is created. (d) The entry kernel resets the failure's component and
  pressure words.

### Section 3: the text, and the run left open

Review S3 (`CoreSolver`'s docstring and `device_flow`) and S5 (`probe103.py`'s `idle-solve`, now
refused at a later commit as a record of its pass) are c2efb06. Review S9 and the report's open
item, the 320x120 dust release end to end, `core` then `cuda`, alone on a quiet device with the
clocks sampled into a file, is T18, made after section 1 at round 1's head with the host form the
default.

### Reruns at the head

- **The suites** (T16): CTest whole and its `cuda` label under `CFD_REQUIRE_CUDA=1`, this pass's
  GoogleTests, the six device parity modules, and the whole suite on Linux and on Windows.
- **The ten scenario pairs and both restarts** (T17). Round 1 changed code that a `cuda` run
  executes (465d7de, 69d5dd5, and the default form, 6b4f4d6 and 46b4dd5) and none that a `core`
  run executes (the CPU core gained a read accessor only), so each `cuda` run was made again and
  compared with round 0's `core` file, and both restarts with their uninterrupted runs. Each new
  `cuda` file is round 0's `core` file but for the configuration's text, its hashes and its
  stages, and round 0's `cuda` file in every dataset, so the host form and round 1's kernels give
  the same bits; both restarts are their uninterrupted runs.
- **The end-to-end run alone** (T18): its two files agree as the queue's pairs do, and its `core`
  file is round 0's in every dataset; the device's clock was sampled through the `cuda` run.
- **The plants** (T15), this pass's and test 105's own, one stream at a time, scored by the new rule.
  Test 105's `coarsest_form_not_passed` edits a line round 1 rewrote, so it is made again on the
  new line among this pass's plants. Two readings change with the default form: a defect in the
  device form's while loop (test 105's `late_state_ahead`) is no longer caught by the pressure and
  backend modules, which now go through the host form, only by the GoogleTests and the flow
  module, whose whole solves run both forms; and test 105's `capacity_five`, a check and not a
  defect, now fails the tests of the capacity itself, which assume the built 2,048.
- `tables105.py --check`, ruff and `gen_system_map.py --check` pass at this commit.

## For Alex

Round 0's items 1 and 3 are closed: the host form is the default on your decision (6b4f4d6), and
the run alone with the clocks is T18. Round 1's:

1. **Test S6: shared use of the device.** The flood of the driver's event 13 is the driver's own,
   drawn by a while node nested inside another conditional node when contexts share the device;
   a standalone program with nothing of ours draws it, and no result is wrong under it. The host
   form, now the default, nests no while node in the flow chunk and draws none. A context's death
   (error 719) is not explained: one in this round's shared runs, in the turbulence module, logged
   as "SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed". CLAUDE.md now says a `cuda` run whose record
   matters runs alone and a 719 is a rerun.
2. **Review S7's idioms were not the cause**, and are rewritten anyway to forms the programming
   model guarantees (465d7de), with CLAUDE.md's rule for device code.
3. **`compute-sanitizer` does not run under WSL2 on this machine** without
   `EnableDebuggerInterface.bat` run as an administrator, a change to the driver's settings that is
   yours to make or not (T14).
4. **On 80x30 the CPU core is faster than the device in either form** (T8), as round 0 found; per
   decision 2, nothing is done about it.
5. **CLAUDE.md's rule for changes under `core/`** is followed again: T16's counts.

## Files

- `core/cuda/include/cfdcore/cuda/turbulence.hpp`, `core/cuda/src/turbulence.cu`,
  `core/cuda/src/turbulence_internal.cuh`, `core/cuda/tests/test_turbulence.cpp`.
- `core/cuda/include/cfdcore/cuda/flow.hpp`, `core/cuda/src/flow.cu`,
  `core/cuda/tests/test_flow.cpp`.
- `core/cuda/include/cfdcore/cuda/run.hpp`, `core/cuda/src/run.cu`, `run_internal.cuh`
  (`share_stream`, `flow_source`, `graph_builder::stream`); `momentum.hpp`/`.cu` and
  `pressure.hpp`/`.cu` (the hooks the flow solve records); `transport.hpp`/`.cu`, `march.hpp`/`.cu`
  (the hand-over).
- `core/include/cfdcore/turbulence.hpp`, `walls.hpp`: read accessors.
- `core/cuda/tests/test_elementary.cpp`, `test_kernels.cu`, `core/CMakeLists.txt` (section 0).
- `core/python/bindings.cpp`: `DeviceKEpsilon2`, `DeviceTurbulenceBoundary2`, `DeviceFlow2`,
  `DeviceMarch2.interval`'s `flow`; `src/core_backend.py`, `src/time_integration.py`;
  `tests/test_core_cuda_turbulence.py`, `tests/test_core_cuda_flow.py`,
  `tests/test_core_cuda_pressure.py`; `.github/workflows/ci.yml`.
- `docs/reports/probe105/`: `probe105.py`, `plants105.py`, `tables105.py`, `tables105.md`.
- `results/builder105/` (untracked): the records, the run files' copies, the plants' logs and the
  scripts that made them.
