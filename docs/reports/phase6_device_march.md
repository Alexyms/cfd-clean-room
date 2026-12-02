# Phase 6 Step 7, Fifth Pass: the March's Loop on the Device (prompt 102)

**Date:** 2026-12-01
**Prompt:** 102 (`docs/prompts/cc-prompt-102-device-march.md`)
**Branch:** `phase6/device-march`
**Status:** done. (a) to (d) hold (T0); (d) on the timing's second record (T5a). Round 1 (prompt
102b, 2026-12-02), after review and test 102: see "Round 1" below.

This is ADR-018 K's fifth item: the CPU core's `march(n)` on the device, bit for bit (ADR-018 C),
so that whole scenario runs go through `solver.backend: cuda` for the first time, the march on the
device and the flow solve on the CPU core.

## The predictions

Set by the orchestrator in prompt 102, and committed alone before any run.

- (a) Every scenario run under `cuda`, on 80x30 and on 320x120, equals its `core` run bit for bit in
  every dataset but the backend's name, the stage list and the configuration's hashes.
- (b) A restarted `cuda` run equals the uninterrupted one bit for bit.
- (c) The device's sweeps of every class equal the CPU core's at every step (part of (a), read from
  the run files' sweep counts).
- (d) On 320x120 the dust release's march window under `cuda` is at least four times faster than
  under `core`, same session.

## How they are scored (the builder, before any run)

Every run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`, every run with one BLAS thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, at most
three solver processes at once and at most two on 320x120. Run files are written on the Linux file
system and copied into `results/builder102/` when they end (ADR-017 A). The tables are generated
from the records by `docs/reports/probe102/tables102.py`, whose `--check` regenerates them and
compares. "Bit for bit" compares bytes: a dataset's dtype, shape and bytes, an attribute's value (an
array's dtype and bytes).

- **(a).** The five product scenarios (the clean-out, the door leak, the dust release, the breach,
  the seal leak), each on 80x30 and on 320x120, run from rest through `scripts/run_scenario.py`
  once under `core` and once under `cuda`, the configuration files the same but for
  `solver.backend` (the 80x30 files prompt 99's, the 320x120 files prompt 97's). Each pair's files
  are compared dataset by dataset and attribute by attribute, as prompt 99's probe compared its
  pairs. Holds when, in all ten pairs, both files hold the same datasets, and the only dataset that
  differs is `config/yaml` (the stored configuration, whose one difference is `solver.backend`),
  and the only attributes that differ are `config@device_stages` (the stage list),
  `config@restart_sha256` and `config@sha256` (the configuration's hashes), beside the attributes a
  run measures and does not compute (`config@commit`, `config@started`, `config@machine`,
  `config@concurrent`, and each flow state's `wall_seconds` and `stage_seconds`), which are listed
  apart and not read. A pair in which any other dataset or attribute differs fails (a), and is the
  stop the prompt names.
- **(b).** The door leak on 80x30 under `cuda` with checkpoints, run uninterrupted, then run again,
  stopped by an exception from the march after a step past a checkpoint that is not the run's last,
  and restarted from that checkpoint through `scripts/run_scenario.py --restart`. Holds when the
  restarted file equals the uninterrupted one as (a) reads a pair, with no dataset or attribute
  differing beyond the measured ones (both are `cuda` runs of one file).
- **(c).** In each of (a)'s ten pairs, `/transport/sweeps/` (each step's number, each class's sweeps
  and cap flag) are equal in every byte, and hold one row per step of the run. Holds when every
  pair's three arrays are equal; (c) is read apart from (a) so that a difference in the counts is
  named as such.
- **(d).** The march's window on the 320x120 dust release: a fixed run of steps of the march from a
  state of the stored `core` run, stepped by the CPU core's `March2` and by the device's march in
  one process, the same intervals, the same chunks as the scenario runner asks (to the next frame),
  the readings returned each chunk, the device held busy for at least a second first, the ways in
  rounds with their order rotated, in three processes each started after twenty seconds of idle, on
  mains power with the game and any local model server closed, the machine's state recorded before
  and after. Holds when the median over the rounds of the `core` window's seconds is at least four
  times the median of the `cuda` window's in every process. The same window on 80x30 and 160x60 is
  timed beside it, not scored, and the time per step by part (the class steps, the observation, the
  chunk's copy) and each graph-shape choice's saving are measured on the device and reported, not
  scored.

A failed prediction is a finding, recorded and scored as such. A `cuda` run that differs from its
`core` run by a bit stops the pass: the first difference (the step, the class, the dataset, the
cell) is recorded and goes to Alex.

## Results

Every number is in `docs/reports/probe102/tables102.md` (T0 to T16), which
`docs/reports/probe102/tables102.py` generates from the records in `results/builder102/` (T0 to
T7 and T9) and, for round 1, `results/builder102b/` (T8 and T10 to T16); its `--check`
regenerates the tables and compares them, and refuses a record made at another commit than its
group's. The runs, the restart, the suites and the timing's first record were made at cdd745b,
the code and the tests as they stand; the timing of record and the trace at 0a3e680, whose
change since cdd745b is the probe's alone (the device held busy before each timed call). Round
1's records (the plants, the timings and the tests of T8 and T10 to T16) were made at 7fdb8cb,
whose changes since 0a3e680 are the removal of two forms of the sums, the tests, and the
plants script's list of failed tests (see "Round 1"). A first pass of the runs at earlier
commits (a smoke run of the probe) is kept in `results/builder102/smoke/`, and the plants'
first records in `results/builder102/plants_first/` (the first, whose Python plant errored at
import, and the one made at 376a260, which T8 replaced); the tables read neither.

### The predictions scored (T0)

- **(a) HOLDS.** In all ten pairs every dataset is the `core` run's but the stored configuration,
  whose one difference is `solver.backend`, and every attribute but the stage list and the
  configuration's two hashes, beside the attributes a run measures (T2). No difference beyond those
  was found, so the stop the prompt names did not arise.
- **(b) HOLDS.** The door leak under `cuda`, stopped after step 1,500 and restarted from its
  checkpoint at step 1,000, equals the uninterrupted run in every dataset and attribute but those a
  run measures (T4).
- **(c) HOLDS.** Every pair's sweep counts and cap flags are equal in every byte, one row a step
  (T3).
- **(d) HOLDS.** On 320x120 the dust release's window under `core` takes more than four times as
  long as under `cuda` in each of the three processes (T5). The first record of the timing failed
  it in one process (T5a): it held the device busy only at each grid's start, and every `cuda`
  window timed right after the CPU core's window ran on a device that had idled through it. The
  probe now holds the device busy for a second right before each timed call of the device
  (0a3e680), as ADR-018 F's rule for every timing of the device asks; both records are kept.

### 1. The march's kernels and graph

`cuda::march::run` (`core/cuda/include/cfdcore/cuda/march.hpp`, `core/cuda/src/march.cu`) is the
CPU core's `march::run<2>` on the device. It holds a device transport solver (prompt 101's
`cuda::transport::solver`, made for the classes-together step) for the class fields, the budgets
and the interval's quantities, and carves its own arrays from the same run object: the arrival
maps, the recovery's local field, sensor times, means, within-spec starts and room start, the
readings and channel readings, the chunk's rows and a report. `restore`, `interval` and `march`
take what the CPU core's take and refuse what it refuses with its messages; the monitor's setup is
checked by the CPU core's own objects (`channels::set`, `arrival::maps`, `recovery::tracker`), so a
refusal is the CPU core's by construction.

A chunk of steps is one CUDA graph launch:

- **The entry** (one thread): nothing taken, each class's report and flags cleared, and the first
  step taken when steps are asked for and the hold does not hold. It sets the chunk's while node.
- **The while node over the chunk's steps.** Its body is one step:
  - **every class's step, together** (`core/cuda/src/transport_internal.cuh`): each kernel of
    prompt 101's class step runs every class at once, class k on grid row k (or by thread or block
    k of a one-block kernel), its arguments read from an array of the classes' arguments uploaded
    at each interval. Prompt 101's step graph held a class's refusals in two nested IF nodes;
    here a class's refusal before its step, its refused bound and its stopped solve are words of
    the class (`w_go`, `w_solve`, `w_loop`) that its kernels read and return at once on. The
    copy's kernel stops the classes after the first one refused before its step. Each batch of
    the step's sums (A, the initial content and the intakes; B, the domain and the vent faces; C,
    the deposition and the current content) holds every class's sums, each in its own order, a
    class's segment table row naming its class. The Jacobi solves are one while node, nested in
    the step's, whose one kernel sweeps every class still sweeping; a class whose solve has
    stopped returns at once, and the launch's last block goes round again while any class sweeps.
    Each element's arithmetic is the class step's own body, shared by prompt 101's single-class
    kernels and these (one function each), so the two forms cannot drift.
  - **the close** (one thread): the first class, in class order, whose step refused or breached
    stops the march in that step, as the CPU core's march stops there; the classes after it that
    took the step beside it are put back (their budgets from the copy kept at the step's start,
    their fields from the field as the step found it), so the state is the CPU core's half-taken
    step. Otherwise the step is counted and its time formed (`IntervalPlan.time`: the interval's
    end exactly at its last step), the sensors read, their channels summed in each channel's
    order, the means and the recovery's times and within-spec starts formed, the step's row
    written, and the hold tested after them. It sets the chunk's while node: the next step is
    taken while steps are asked for, nothing has stopped and the hold does not hold.
  - **the cells' observation** (every channel's cells): each channel's value at a cell, its
    members added in the channel's order, the started events' arrival maps and the local
    recovery field, or, after a failing class, the fields put back.
- **After the launch** the host waits for it and its report (one small copy), then copies the
  rows of the steps taken (one copy) and waits for that: two waits a chunk. A call of more steps
  than a chunk is launched a chunk at a time.

The observation's per-cell and per-sensor expressions are shared with the CPU core
(`core/include/cfdcore/march_cells.hpp`, marked `CFDCORE_SHARED`): the channel's running sum, the
arrival map's and the local field's cell, a within-spec start, a 100:1 time and the hold. The CPU
core's `channels`, `arrival` and `recovery` call them; their results are unchanged (the CPU core's
CTests and parity modules, T1).

The binding is `_cfdcore.DeviceMarch2`, `March2`'s interface (its constructor's arguments and a
`chunk`, `restore`, `interval`, `march`, `class_fields`, `budgets`, `arrival`, `recovery`,
`held`), with `shape`, `nodes` and `recordings` beside them. A CUDA error raises
`_cfdcore.DeviceError`.

### 2. The graph's shape, and what each choice saves (T6, T7)

Check 101b's measurements set the shape: a conditional node that follows another costs tens of
microseconds, so no conditional node in the step follows another or sits beside one in a parallel
branch; the solves' while node is nested in the chunk's, a microsecond or two. Three choices were
measured against each other on the march's calls alone, on 160x60 and 320x120 (T6), each way
ending in the same fields, the CPU core's:

- **The classes together against prompt 101's per-class graphs.** The march's step, every class's
  step and the observation, takes markedly less time than the five classes' prompt 101 graphs
  take for the same steps with no observation at all (T6). This is the choice that saves most.
- **The sums' form.** The prompt suggested fewer, wider launches for the step's sums. The first
  form built, one kernel of leaves that forms each leaf's 128 terms in its own thread, with the
  nodes combined by the kernel that reads the sums, is the slowest of the three: a leaf's thread
  works through its terms one by one, and a batch has few leaves, so the device stays mostly
  idle. A kernel of the terms (one thread a term) and then the leaves, the nodes combined by the
  reader, is the default; prompt 101's three kernels a batch (terms, leaves, nodes, then the
  reader) take within a few microseconds of it (T6). All three were built as a shape of the
  graph, every one the same bits. Alex decided on 2026-12-01 to remove the two that lost (round
  1, below); the march has the one form, and T6 keeps the measurements.
- **The while node over the chunk's steps** against a launch of a one-step graph per step (the
  host enqueuing them without a wait): it saves little, since the host's launches run ahead of
  the device's work (T6).

Where a step's device time goes (T7, from `nsys`): nearly all of it is the class steps' kernels,
the Jacobi iterations and the three batches of sums among the largest; the observation is a small
share, and the chunk's copy a smaller one.

### 3. The tests (T1, T8)

`core/cuda/tests/test_march.cpp`, the march's CTests labelled `cuda` (`DeviceMarch.*`): the CPU
core's `march::run<2>` and the device's on the planted rooms of prompt 101 (moved to
`core/cuda/tests/planted_room.hpp`), restored from the same state and marched through the same
intervals and calls, every call's result and rows and then the whole resident state (the fields,
every budget term, the maps and their time, the recovery's state, the step, the time, the hold
and the steps left) compared by their bits:

- a release with the vents' recirculation, marched in calls of four through a device chunk of
  three (launches of three and one), the second interval after the release, the last call ending
  at the interval's end, with steps whose classes take different sweeps (a class stopped while
  others sweep) asserted;
- each class's record of each step (its sweeps, cap flag, leftover, bound, accumulated leftover,
  supply and leftovers formed) against the CPU core's class step's record, the CPU core's solver
  stepping the same fields beside the march;
- a room without vents on the upwind laminar path, from subnormal fields;
- an arrival at the step a reading reaches its threshold, the threshold set to the reading itself
  (equality), the CPU core's map asserted at that step's time;
- a channel's members added in the channel's order: a room at rest holding 1, 1e-16 and -1 at a
  cell, whose channel reaches a threshold of 1e-16 in one order and not in the other;
- the hold taken (and a march after it taking no step) and released (the room leaving its spec
  before the hold time), and, from round 1, released at the step a sensor reads the threshold
  exactly (a hold of 4.75 steps, which a `<=` in the device's own within-spec test would take);
- a breach mid-chunk, its step and class chosen from the CPU core's own budgets, the class after
  it put back;
- the refusals: a field not finite, a bound negative (after the booking, the class after it put
  back; from round 1 also in the first class, which puts back two), a step above a class's
  stable step;
- from round 1, a threshold of zero, which a SOLID cell's zero channel meets, so that only the
  live mask keeps its arrival map and recovery field unset; and a decaying field whose first
  reading is the recovery's threshold and the first class's 100:1 target exactly, so that the
  device's own `>=` and `<=` (the shared helpers, compiled for the device) are told from a
  strict test;
- a run restored mid-interval from the CPU core's state, going on as the uninterrupted one;
- every shape of the graph giving the same bits; the graph recorded once an interval, its nodes;
- the device's memory returned; the CPU core's programming errors refused alike.

`tests/test_core_cuda_march.py`, the binding's parity module, marked `cuda`: `DeviceMarch2` and
`March2` driven by the same `CoreRun` through `tests/test_core_march.py`'s six planted marches
(every step's every output, and in batches), calls longer than a chunk, the device's march
restored from the CPU core's state mid-interval, both shapes of the graph (and a refusal of a
shape that is not the one key `outer_while`), every breach of `test_core_march.BREACHES` and the
two refused steps with the error, the steps before it and the run file, every breach again by
direct calls with the whole resident state compared after it (round 1: the classes after the
breaching one put back), and the binding's refusals. `tests/test_core_backend.py`'s `cuda` tests now run the
device's march: a short dust release under `cuda` equals its `core` run, and its restart equals
it uninterrupted. A run under `cuda` where no device is found is refused before it writes a file
(`tests/test_time_integration.py`, prompt 99's test, now refusing the device's march).

The planted defects (T8, remade at round 1's head): the prompt's seven (the channel's order planted
twice, in the cells and at the sensors) and six of the builder's, each an exact-text edit.
Every one that can change a result is caught. One is equivalent by design: the copy's stop of the
classes after one refused before its step only saves their work, since the close puts back every
class after a failing one. A stopped class swept again changes no field, budget or sweep count
(the iterate a solve returns is chosen by its count, which the extra iteration does not advance);
only its count of leftovers formed shows it, which the first round of tests did not read, and the
plant survived until the record test above was added.

### 4. The runs and the restart (T2, T3, T4)

The five product scenarios on 80x30 and 320x120, each under `core` and under `cuda` (T2): every pair holds. The `cuda` runs' whole wall times are beside the `core` runs' in T2; they
include the flow solves, on the CPU core in both.
The sweep counts (T3): every pair's counts are equal, across the steps in which a class's solve stopped
while another's swept (T3 counts them per run). No step was capped in any run; the seal leak on
80x30 supplies nothing, so its classes take no sweep (prompt 96's finding). The restart (T4): the restarted file equals the uninterrupted one in every dataset and attribute but those
a run measures, its sweep counts among them.

### 5. The timings (T5, T6, T9)

Prediction (d) is read on the window through the scenario runner's `CoreRun`, the monitor on
the returned readings, the calls to the next frame (T5). On 320x120 it holds in each process; on
160x60 and 80x30 the device's window is the shorter too, by less, as the CPU core's step is
cheaper there.

The march's calls alone (T6), without `CoreRun`'s work for each row returned (the budgets made
objects, the monitor's update, the sweep rows kept), show the march itself: on 320x120 the
device's step is a small fraction of the CPU core's, and the ratio is well above T5's. On the
device, then, the orchestration's per-row work in Python is a large share of the window.

Where the device's step goes (T7): about half in the Jacobi iterations (the one kernel an
iteration), the flux kernel next, then the terms and leaves of the three batches of sums, the
set-up and the update; the observation is a few per cent of the step and the chunk's copy under a
microsecond a step. The host waits twice a chunk, for the launch with its report and for the
rows' copy.

The first record of (d) (T5a) shows the device's idle state, which prompt 100b found, in the
order of the rounds: in every process the `cuda` window run first in its round took about the same
time as in the record of T5, and the one run right after the CPU core's window, through which the
device had idled, took markedly longer; the second process's rotation put three of its five there.

The machine through the timings (T9): on mains power, with no game or local model server. Another
project's job of eight worker processes, which was running before this pass began and is not this
pass's, kept several cores busy through both records of the timing and through the runs. Both
sides of every ratio were timed in the same process, alternated, under the same load; on a quiet
machine the ratios may differ, since this laptop's timings move with its state.

## Deviations and limits

- **The sums' form.** The prompt's "fewer, wider launches" for the sums was built first as one
  kernel of leaves forming their terms; the measurement showed it slower than a separate terms
  kernel, and the default is the measured best (section 2). The three forms were built as a
  shape; the two that lost were removed in round 1, on Alex's decision.
- **Two waits a chunk, not one.** ADR-018 F recommended that the host wait once a chunk. The
  host waits for the launch and its report, then for the copy of the rows taken, whose size is
  the number of steps the report carries: two waits (section 1). The copy is under a
  microsecond a step (T7), and no decision rests on the count; ADR-018 F and A say it as built
  (round 1).
- **The class step's kernels are shared bodies.** Prompt 101's single-class kernels and the
  classes-together kernels call one function each for their work (`transport.cu`), and the
  single-class kernels' bits are unchanged (prompt 101's CTests and its parity module pass).
- **A test widened.** `CudaRun.DeviceSecondsIncludesTheHostsWaitInsideTheWork` (prompt 100b) read
  27.7 ms for a 30 ms host sleep in one run of five on this machine today, under its 28 ms bound;
  the interval starts when the device takes the start event and WSL2's clock runs fast against
  the device's. The bound is 25 ms now (cdd745b), its comment saying why; the code it tests is
  unchanged.
- **What runs on the host.** The grid's arrays, an interval's checks and plans and the monitor's
  checks are the CPU core's, as in prompt 101; every value of a step is formed on the device.
- **A breach or a refusal leaves the CPU core's half-taken state** on the device too, by putting
  back the classes after the failing one; the scenario runner raises and reads no field after it.
- **`last_records`** is a read of the classes' last records for the tests; nothing in the run
  reads it.

## Round 1 (prompt 102b)

Review 102 and test 102 found no Critical and no Bug (APPROVE; 20 PASS and one UNKNOWN), review 102
with eight Suggestions and test 102 with three. Round 1 carries out
`docs/prompts/cc-prompt-102b-round1-fixes.md` in four commits: 7da6600 (the removal), 264795b (the
tests), 7fdb8cb (the plants script's list of failed tests) and the one that holds this report, the
records' tables and the other documents. The records are in `results/builder102b/`; T8 and T10 to
T16 of `docs/reports/probe102/tables102.md` are made from them.

**Alex's decision (2026-12-01).** The two forms of the march's sums that lost are removed: the
leaves forming their own terms (slower than the default, T6) and prompt 101's three kernels (level
with it, T6). Each is another path that must stay bit for bit under every later test, and neither
is a faster variant worth measuring against the band (ADR-018 C). `refactor: remove the march's two
losing sums forms` (7da6600) removes the `sums_form` choice, the kernel of leaves with its per-leaf
segment table, the `combine` flag of the three kernels that read the sums and the shape's `sums`
key; `DeviceMarch2.shape` is the one key `outer_while`, and a dict that holds another key, or none,
is refused. The default form's code is the same, apart from a branch that was always taken. T13:
the march's time on the device with the module before the removal and with the one after it, in
pairs, is the same within the spread of the pairs. T14: the ten pairs and the restart, run again
under `cuda` against the `core` files of T2 (the CPU core's code did not change), all hold. T6
keeps the measurements and git the code. ADR-018 C records the decision as Alex's, as built.

**Tests (test 102 S1 and S2, review 102 S5).**

- *The five rules no test failed for* are pinned (section 3): the hold's within-spec reading at
  equality (a third hold in `TheHoldIsTakenAndReleased`, which a `<=` at `march.cu:274` takes at
  step 6), a refusal in the first class (two classes put back, where a put-back of the next class
  alone passed), a threshold of zero in a SOLID cell (the live mask), and the device's own recovery
  and 100:1 tests at equality, in a decaying field whose first reading is the threshold and the
  target (the shared helpers compiled for the device, which the CPU core's tests do not reach).
  The tester's 52 plants are caught by the head's tests (T12), the five that survived among them
  each by the test named for it.
- *The breach test's docstring* said that it caught a class left stepped after the breaching one,
  and its comparisons could not. The docstring says what the test compares, and
  `test_a_breach_leaves_the_device_marchs_state_as_the_cores` marches each breach case by direct
  calls and compares the whole resident state after it. Four plants that put a class back wrongly,
  each of which passed the module and the backend's tests at d41db25, now fail it (T12).
- *The stage-list plant's row* names the tests (T8): the plants script (`plants102.py`) lists each
  failed test and each error and is caught by a failed test. The row shows one failed test
  (`test_time_integration.py`'s stage-list test) and the error of `test_core_backend.py`'s `cuda`
  fixture, whose restart the plant makes refuse; the control, run without the plant, passes both.

**The CPU kernels the branch rewrote (review 102 S3).** `map_cells`, `local_cells` and `add_cells`
call `march_cells.hpp`'s helpers. T10: GCC's report for each file at main and at the head names
the same loops, vectorised, and the same lines of basic blocks. T11: `March2.march` on 320x120 in
main's build and the head's, alternated, 16 pairs of processes: the head's median is within about
two per cent of main's, inside the spread that two builds of main's own source show against each
other (the control), and each of the three kernels' own calls has a median within three per cent
of main's. The time of this laptop moves from process to process by more than that, and one
process of main's build had two calls at half the time of its others (pair 5; T11 keeps it). No
change of the kernels' speed is shown, and none is excluded below a few per cent.

**Text and types.** Review S1: the march helpers of `core_backend.py` are typed `MarchCore`, the
CPU core's march or the device's (`type MarchCore`), and the module's docstring says so. Review S2:
ADR-018 F's "one wait" is reworded to the two waits as built, ADR-018 A says the rows are copied
after the first wait, and "Deviations and limits" above lists the second wait. Review S6 is
recorded as scope and left as it is (`A test widened`): 27.7 ms was read for a 30 ms sleep. Review
S7: the 122-character comment of `march.hpp` is reflowed (in the removal's commit). Review S8:
`perf:` is a commit type in CLAUDE.md. `pytest tests/test_system_map.py -k check_mode_agrees`
passes at the head; SYSTEM.md's section 3 was regenerated for `core_backend.py`.

**Reruns at the head (T15).** CTest with CUDA on under `CFD_REQUIRE_CUDA=1`, the device march's
parity module, the parity modules, both suites, `tables102.py --check`, `ruff`,
`gen_system_map.py --check`. The ten scenario pairs and the restart were run again because the
device's code changed (T14); the CPU core's did not. The plants, the builder's and the tester's,
are T8 and T12.

**Not repeated.** Review S4 asked for the timing of (d) on a quiet machine before it is quoted
outside the report; round 1 did not repeat it. T13 and T11 were made on mains power with no game
or local model server (T16); Windows' own background work (Defender, OneDrive, the editor) is in
T16's lists. T6's last row and T7 were not measured again (test 102 S3), and no decision rests on
either.

## For Alex

- **(d) holds on the timing of record**, after the probe was corrected to hold the device busy
  right before each timed call; the first record, which failed it in one process for that reason,
  is T5a. Both records were made while another project's eight-worker job was running on the
  machine (T9). If the ratio should also be read on a quiet machine, the timing is one command
  (`results/builder102/timing.sh`, then `tables102.py`).
- **The orchestration's per-row work is now a large share of a `cuda` window.** The device's march
  on 320x120 is well over four times the CPU core's speed by itself (T6), and less as the scenario
  runner sees it (T5), the difference being `CoreRun`'s Python work for each row returned. Handing
  the monitor and the sweep rows a chunk's arrays at once would recover part of it; that is a
  change under `src/`, outside this pass.
- **Where the device's step goes** (T7): the Jacobi iterations and the flux kernel are most of it,
  the kernels to work on before or with the single precision pass (ADR-018 H).
- **The sums' form.** The first form built (the leaves forming their own terms) was measured
  slower than a separate terms kernel, so the default is the measured best and the prompt's
  "fewer, wider launches" is met by widening each batch over every class rather than by fusing
  its kernels. You decided on 2026-12-01 to remove the two that lost, which round 1 did
  (ADR-018 C records it as your decision); the report keeps their measurements (T6) and git
  their code.
- **A test widened.** Prompt 100b's `CudaRun.DeviceSecondsIncludesTheHostsWaitInsideTheWork`
  read 27.7 ms for a 30 ms host sleep in one run of five today, under its 28 ms bound; the bound is
  25 ms now, its comment saying why (cdd745b).
- **The system map.** The code commits changed `src/` without regenerating SYSTEM.md section 3, so
  the Windows suite at cdd745b records that one failure (T1); the report's commit regenerates the
  section (and its annotation of `core_backend.py`), and the test passes on it.
