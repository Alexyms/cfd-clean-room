# Phase 6 Step 7, Eighth Item (opening): the Device's Code Checked and Single Precision's Ceiling (prompt 106)

**Date:** 2026-12-04 to 2026-12-05
**Prompt:** 106 (`docs/prompts/cc-prompt-106-fp32-ceiling.md`)
**Branch:** `phase6/fp32-ceiling`
**Status:** done. (a) fails on its first clause (the tools attach but cannot run the program
whole), with no error of ours found; (b), (c) and (d) hold. No candidate of ADR-018 H can pass
Alex's quarter alone, and the flux fails the band whatever its speed. Bound 2 is open (the
counters are refused to `ncu`). Nothing under `src/` or `core/` changed. Every number below is a
cell of `docs/reports/probe106/tables106.md`, which `tables106.py` generates from
`results/builder106/`.

This pass opens ADR-018 K's eighth item. No stage moves to single precision. Two questions are
answered first, so that the next step builds only what can pay: whether the device's code is clean
under `compute-sanitizer`, now that Alex has enabled the driver's debugger interface (2026-12-04),
and how much of the 320x120 dust release's wall time under `cuda` each single precision candidate
of ADR-018 H could save at most, against Alex's margin of a quarter.

## The predictions

Set by the orchestrator in prompt 106 (2026-12-04), and committed alone before any run.

- (a) The four tools attach and report no error of ours on the `cuda` GoogleTests.
- (b) The flux's bound 1 is under a quarter of the 320x120 dust release's wall time under `cuda`.
- (c) The three candidates' bound 1 together is at least a quarter.
- (d) The flux in single precision on the CPU core moves some class field beyond its band limit on
  at least one of the five 320x120 scenarios.

## How they are scored (the builder, before any run)

Every tool, test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU
through the Windows driver, the debugger interface on), with `compute-sanitizer`, `nsys` and `ncu`
called by their full paths, the module rebuilt with `CFD_CORE_CUDA=ON bash scripts/build_core.sh`
before the runs, the `cuda` tests run with `CFD_REQUIRE_CUDA=1`, and every compared run with
`NPY_DISABLE_CPU_FEATURES=X86_V4` and one BLAS thread. The tables are generated from the records by
`docs/reports/probe106/tables106.py`, whose `--check` regenerates them and compares.

- **(a).** `compute-sanitizer` with each of `memcheck`, `racecheck`, `synccheck` and `initcheck` on
  the `cuda` GoogleTest program whole (every test of CTest's `cuda` label), one process, nothing
  else on the device. Every report a tool gives is read and sorted into one of three: an error of
  ours (the kernel, the line and what it would do), the tool's own limit (an access it cannot
  model, a padding copy), or not understood. Holds when all four tools attach and run the program
  to its end and no report is an error of ours. A report not understood counts against (a) until it
  is understood. A tool that does not attach fails (a) for that tool, and section 1 stops there
  (the prompt's rule).
- **(b).** The time account: the 320x120 dust release (`results/builder105/configs/cuda/dust320.yaml`,
  the scenario of prompt 105b's T18) end to end through `scripts/run_scenario.py` under `cuda`,
  alone on the device, profiled by `nsys` with every kernel of every graph traced
  (`--cuda-graph-trace=node`), then run again unprofiled, the device's clocks sampled into a file
  through both. Each kernel is assigned to one stage by its name (the assignment is a table of the
  probe, listed in the report). The flux candidate is the class step's advective flux and its
  limiter, the kernels that form the class fields' face fluxes; the turbulence model's own
  advection of k and eps is a part of the turbulence stage, reported beside it. Bound 1 of a
  candidate is the sum of its kernels' durations over the whole run divided by the unprofiled
  run's wall time: the fraction of the run that would be saved if the stage took no device time
  at all and every microsecond of it lay on the run's critical path. Holds when the flux's bound 1
  is below 0.25.
- **(c).** The same bound for the three candidates of H's order together: the flux and its
  limiter, the class step's implicit (Jacobi) sweeps, and the pressure correction's V-cycle (its
  smoothing, restriction, prolongation and coarse-level kernels; the conjugate gradients' own
  kernels and the correction's set-up are "the rest of the pressure correction", not the
  V-cycle). Holds when the three kernels' durations together, over the unprofiled wall time, are
  at least 0.25.
- **(d).** A copy of the checkout whose CPU core forms the class step's flux and limiter in
  `float` (the patch under `docs/reports/probe106/`), runs the five 320x120 product scenarios
  (prompt 105's scenario files under `core`: `dust320`, `door320`, `breach320`, `clean320`,
  `seal320`) and the dust release on 80x30 and 160x60 (the band probe's grids, ADR-017 H, read
  here as "the dust release's band runs"). Each is compared by `scripts/compare_runs.py` with the
  double `core` run of the same scenario file, the sweep counts counting the flipped stops. The
  patch is inert unless its switch is set, so the same build with the switch off makes any double
  run missing from prompt 105's records and shows the patch changes nothing when off. Holds when,
  in at least one of the five 320x120 pairs, a class field (the concentration over the stored
  frames, its pointwise reading, or the leftover's change) reads above its band limit.

The bounds are ceilings, not predictions of a speed-up: a stage's device time can be removed from
the wall time only where the host is waiting for it, so the true saving is at most bound 1, and
bound 2 (the arithmetic alone removed, from `ncu`'s measured memory traffic and throughputs) is at
most bound 1.

## Results

The build of record is `CFD_CORE_CUDA=ON bash scripts/build_core.sh` at 9b79853 (this branch's
first commit; its `core/` is main's), CTest whole passing (438 tests) under `CFD_REQUIRE_CUDA=1`.
Section 1's records were made with that build's test program and module, section 2's at a3fe7e7
and section 3's at 9b79853; each probe was committed after its section's runs and before the
next section's, with the code the runs used. Nothing under `src/` or `core/` changed, so CLAUDE.md's
three device counts are not owed; the poison test (T7) ran CTest's `cuda` label and the six device
parity modules on a patched copy. The Windows suite at 1136bd8 with this commit's documents: 3,359
passed, 45 skipped, none failed; `tables106.py --check` passes on Windows and under WSL2;
`ruff` and `gen_system_map.py --check` pass.

### The predictions scored (T0)

| Prediction | Verdict |
|---|---|
| (a) the four tools attach and report no error of ours on the `cuda` GoogleTests | FAILS: all four attach and no report is an error of ours, but no tool runs the program whole (T1, T1b) |
| (b) the flux's bound 1 under a quarter | HOLDS (T9) |
| (c) the three candidates' bound 1 together at least a quarter | HOLDS (T9) |
| (d) the flux in float moves a class field beyond its limit on a 320x120 scenario | HOLDS on four of the five (T11) |

### 1. The device's code under compute-sanitizer (T1 to T7b)

**The tools attach.** With the driver's debugger interface on (Alex, 2026-12-04), every tool
attaches under WSL2 and runs the tests that make no graph with a conditional node (the device,
the elementary functions, the faces, the momentum predictor, the pressure equation, the
multigrid, the pseudo-inverse, the walls) to their end, with no report from memcheck, racecheck
or synccheck; initcheck's reports on them are of the unwritten kind sorted below.

**The tools cannot run the program whole.** The first run of each tool over the whole program
lost its context at the first test whose graph has a while node whose condition the device sets
(the flow solve's), with CUDA error 999 and the driver logging "Graphics SM Warp Exception: MMU
Fault" (T1b's events), and ended there or one suite later (`results/builder106/sanitizer/`).
Run a suite a process (T1), every tool loses the context or its process ends early in some suite
of the graph-driven modules, and which suites fail moves from run to run
(the flow solve's suite passed memcheck once and lost its context once). Leaving the twenty kernels
that set a graph's condition uninstrumented (`--kernel-name-exclude`, `sanitize106.SETTERS`) lets
most of those suites run to their end with no report; racecheck's process still ends with a
segfault or `free(): invalid pointer` in some of them, and the turbulence model's solves still
lose the context.

**This is the tools', not ours, as far as a standalone program can show.** `conditional106.cu`
uses nothing of the project: a while node over trivial work whose condition the device sets, in
eleven forms (T5). Every form is right every time uninstrumented; under memcheck, synccheck and
initcheck the context is lost in some runs of some forms, as in our tests. Racecheck lost no
context in the standalone program; what it does in our tests is end its process (a segfault or
`free(): invalid pointer`, T1), which the standalone program does not reproduce and
AddressSanitizer does not explain (below), so racecheck's crashes are not understood. It reported
no hazard in any run. A bisection on the conjugate gradients' first
test (`results/builder106/sanitizer/cg_reps.txt`) shows memcheck loses the context on every run
with `pressure::direction_kernel` instrumented and on none with it left out; the standalone forms
that copy that kernel's shape (a grid of many blocks, block 0 setting the condition, a parameter
of 1.9 KB with the handle last, the condition first set in the parent graph, one kernel setting it
from both graphs) do not reproduce it deterministically. Why our kernel meets it every time is not
understood; that it can be met with no code of ours is shown.

**Every report, sorted (T2).** No report is an error of ours:

- *The context lost (error 999 and the sticky errors after it)*: the tool's failure above.
- *Planted by the test*: the refused 4,096-thread launch and the arena too large for the device,
  which the tests plant and assert on.
- *synccheck's "Barrier error detected. Divergent thread(s) in warp"* (six kernels): every run that
  gave one lost its context, and every run that kept its context gave none (T2b); the same kernels
  run clean in other runs (`max_partials_kernel` in its own suite, `row_kernel` with the condition's
  setter left out). Each named kernel was read: its barriers are reached by every thread of the
  block (`last_block` answers for the block, the early returns read a word no block of the launch
  writes), and its shuffles name the whole warp, as CLAUDE.md's rule asks.
- *memcheck's invalid read in `planted::sweep_kernel`* (one address, every thread, in the 300 runs'
  test): only in runs that then lost their context; the same test with the planted solve's setter
  left out and its sweep instrumented passes with no report (T3).
- *initcheck's unwritten reads and copies*: reads of memory nothing has written
  (`direction_kernel`'s `p` on a restart, where the select takes `z`; the imbalance's sums on an
  iteration whose estimate is not due, which nothing reads) and copies whose source holds bytes
  nothing has written. These do not reach a result: with every arena and pinned
  buffer filled at allocation with a byte that makes every double a NaN, or another, CTest's
  `cuda` label and the six parity modules pass whole (T7), and a downloaded field nothing wrote
  reads the poison, so the fill took effect.

**The host side.** racecheck's crashes end the host process, so the `cuda` GoogleTests were
built with AddressSanitizer on every host function and run whole (T7b): no AddressSanitizer
error, so no host memory error of ours that the tests reach; the two leaks are the WSL driver's
own (`libcuda.so`), and they alone fail the death test, which passes with leak detection off.

**What is not covered.** The death test (a forked child that plants a fault) does not end under
any tool (T6). initcheck could not finish the march's, the transport's and the flow's suites within
its limits (T1). The parity modules under memcheck and racecheck ran one case each (T4): one case
of every test function took longer than 600 s under memcheck. Under memcheck every case passed
with no report but the march's, which lost its context and passed with the setters left out;
under racecheck three cases passed with no hazard and three ended the process.

**The shared device, the interface on (T6b).** The turbulence module three at once for 30
minutes, as 105b's T13 counts it: one context died in 218 module runs, with the record 105b's one
death left (the driver's "SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed", then event 153, then error
719 at the turbulence module's step), and every other run passed. The flood of event 13 that
nested while nodes draw (105b) is absent here: the turbulence module nests none. The debugger
interface on does not change what 105b found; the deaths stay unexplained, and CLAUDE.md's rule
(a `cuda` run whose record matters runs alone, a 719 is a rerun) stands.

### 2. Where the time goes, and single precision's ceiling (T8a to T9)

**The runs (T8a).** The 320x120 dust release under `cuda` through the script, alone on the
device, four times in one session: plain, `nsys` tracing every node, `nsys` tracing each graph
whole, plain. Every run file is 105b's T18 `cuda` file in every dataset. The clocks stayed at
the boost. Windows' screen saver was running through the session (T8a's last line).

**A whole node trace loses the march.** CUPTI's trace on this system is the software one (the
hardware trace is not supported), its buffers are fixed, and the node-traced run dropped every
record of the march's kernels (T8c's note); a flush interval did not help. The account therefore
reads the run's division from the graph-traced run, whose records are whole, the flow solve's
kernels from the node-traced run (whole for the flow solve), and the march's kernels from four
node-traced windows of the march, each interval's kernel time a step times its steps (T8c). The
estimate fills each interval's graph time within a few per cent, which checks it.

**The account (T8, T8b).** The run is serial: the host and the device overlap for a few per cent
of it, the host waits for nearly all the device's work, and the device is idle for about a third
of the run while the host works (start-up, the flow solve's host form of the coarsest
pseudo-inverse between its two launches, the march's per-chunk observation and frames). The march
is about three fifths of the run and the flow solve about a third. In the march the kernels fill
the graphs' time; the Jacobi sweeps are about three fifths of the march's kernel time and the flux
about a sixth. In the flow solve the kernels take under a quarter of its graphs' time on
the device: most of the flow solve's device time is the graphs' own time between their small
nodes, not arithmetic.

**Bound 1 (T9).** With the stage's device time at zero and all of it on the run's path:

- the flux saves at most about a fifteenth of the run;
- the Jacobi sweeps at most just under a quarter (just over it if the march's graph time is
  divided instead of its kernel time);
- the V-cycle at most about a hundredth: it is a small part of the flow solve, whose time is in
  the graphs' overhead;
- the three together at most about a third.

**Bound 2 is open.** `ncu` is refused the performance counters (ERR_NVGPUCTRPERM, T9's note); the
setting is Alex's (the NVIDIA control panel's "allow access to the GPU performance counters to all
users", or the driver's registry key). Bound 2 is at most bound 1 for every candidate.

### 3. The flux in float on the CPU core (T10, T11)

The patch (`docs/reports/probe106/float_flux.patch`) forms the class step's face flux and its
limiter in `float`, each face's inputs rounded to float and its flux widened back to double; every
sum, residual, stop and the budget stay double. It is inert unless its switch is set: with the
switch unset the patched build's 80x30 dust release is prompt 105's `core` run in every dataset
(T11's note), and on prompt 87's captured calls every bit is the reference's (T10). With the switch
at `all`, every face with a flux differs from the double one, by up to about a ten-millionth of the
call's largest flux (T10): single precision's size, so the runs below ran the float form.

Against their double runs (T11), every pair fails the band, and **no Jacobi stop flips** in any of
them: the sweep counts are equal step for step, so the float flux's rounding alone moves the class
fields. Four of the five 320x120 scenarios read a class field beyond its limit (the concentration
over the frames or pointwise, up to about four times the limit of 1e-6), the fifth sits in the middle
tier unexplained (no flips to explain it), and the filter breach moves one arrival time by a step.
The dust release on 80x30 and 160x60 reads the same way. The leftover's change stays inside its
spread and every budget closes: the float flux conserves as the double one does, and differs in
where the particles are by more than the band allows. The middle tier cannot explain any of it:
ADR-017 H explains a class field by flipped stops, and there are none.

So the flux fails H's band reading whatever its speed, as (d) predicted.

## For Alex

1. **No candidate of ADR-018 H can pass the quarter alone on this run.** The flux's ceiling is
   about a fifteenth of the run (T9) and it fails the band besides (T11): it is out. The V-cycle's
   ceiling is about a hundredth: out. The Jacobi sweeps' ceiling sits just under a quarter by
   kernel time and just over it by graph time (T9); a ceiling is the stage at zero time, which no
   precision reaches (the sweep still reads and writes its fields, still launches and still
   synchronises across blocks), so the sweeps cannot pass a quarter in practice. Together the three
   could reach a third at zero time, but H judges a stage by itself, and the flux is excluded by the
   band. Read as "a quarter faster" in speed (the run's time divided by 1.25, a saving of a fifth),
   the sweeps' ceiling would clear it; the prompt reads the margin as a quarter of the run's time,
   and this report scores it so. Which reading H means is yours to say, and it decides whether the
   sweeps are worth building.
2. **What building the sweeps would cost**, if you keep them in: the fused Jacobi kernel written
   once on its value type, its residual and stop double (H's rule), a CPU form for the band reading
   before the kernel (a patch in a copy, as this pass's section 3 made for the flux), the band
   reading on the five scenarios (this pass's float runs took about an hour, two at a time), and
   bound 2 first, which needs the counters. The sweeps' band reading may fail as
   the flux's did: a sweep's update in float rounds the iterate itself every sweep.
3. **The device's time is not mostly arithmetic.** The run is serial host and device (T8); the
   flow solve's device time is mostly its graphs' overhead between nodes (T8b's note), and at
   almost every moment of the run either the host waits or the device is idle. What would shorten the run is in the
   flow solve's graph shape and in the host's per-chunk work, not in single precision.
4. **compute-sanitizer under WSL2 cannot run our graphs whole.** memcheck, synccheck and
   initcheck lose the context on graphs whose condition the device sets, and do so on a standalone
   program with nothing of ours (T5); racecheck ends its process in some of our tests for a reason
   not understood. No error of ours was found anywhere the tools ran (T2), the poison test shows no
   compared result rests on unwritten memory (T7), and AddressSanitizer finds nothing on the host
   (T7b). A native
   Linux machine (not WSL2) would be the next place to run the tools whole; ADR-018 F keeps WSL2 the
   platform of record, so that is yours to decide.
5. **`ncu` needs the counters** for bound 2 (T9).
6. **CLAUDE.md** could gain the poison test as a check of the device's code beside the parity
   tests (`poison106.py`), since the tools cannot run whole here. Not added in this pass.

## Deviations and limits

- **The time account is assembled, not one trace.** A whole node trace drops the march (T8c), so
  the march's division by kernel comes from four windows (about half of the march's steps traced)
  scaled by steps. The windows' shares agree with one another within a few per cent in the release
  and after it (T8c), and their estimate fills the graph trace's time per interval.
- **The bounds' numerators are profiled kernel times; the denominator is the plain run's wall
  time.** Node tracing adds host time (T8a) and not, as far as the graph trace shows, device time.
- **The first account** (`results/builder106/account_first/`) traced the whole run once without a
  flush interval and once with one, both dropping the march; its windows were placed on the traced
  run's timeline and landed one interval late. Neither is a record of this report.
- **Section 1's queues were stopped and re-run with tighter limits** (`sanitize106.py`'s docstring):
  initcheck ran 20 minutes on the flow solve's suite with its log still and was ended by hand; the
  parity modules under memcheck took over 600 s for a handful of cases.
- **The float runs' wall times are not timings**: the float form is a scalar loop on the CPU with a
  branch per face, and three solver processes shared the machine.
- **"The dust release's band runs"** is read as the dust release on 80x30 and 160x60, the band
  probe's grids (ADR-017 H); the 160x60 double run was made here with the patch's switch unset.

## Files

- `docs/reports/probe106/`: `sanitize106.py` (section 1's runs), `conditional106.cu` (the
  standalone program), `poison106.py` (the poison patch's maker), `share106.py` (the shared runs),
  `account106.py` (the time account and the bounds), `float106.py` and `float_flux.patch` (the flux
  in float), `tables106.py` and `tables106.md`.
- `results/builder106/` (untracked): every record, log and run file; the build, poison, ASan and
  float scripts.

## Round 1 (prompt 106b)

### The predictions

Set by the orchestrator in prompt 106b (2026-12-05), and committed alone before any run.

- (a) On the restarted, quiet machine the sweeps' bound 1 is at least a quarter of the median wall.
- (b) The sweeps in single precision move some class field beyond its limit on at least one of the
  five 320x120 scenarios.
- (c) With `--destroy-on-device-error kernel`, synccheck and memcheck each run at least one suite
  with a while node to its end with every kernel instrumented, and report no error of ours.

### How they are scored (the builder, before any run)

Every run is made under WSL2 on this machine as round 0's were, the module rebuilt first with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` at this branch's head (`core/` is main's), the `cuda`
tests with `CFD_REQUIRE_CUDA=1`, every compared run with `NPY_DISABLE_CPU_FEATURES=X86_V4` and one
BLAS thread. Before each timed run the probe records the uptime, every Windows process using more
than a tenth of a core over a sampled second (the screen saver among them when it runs, which stays
as Alex has it), and the device's users (`nvidia-smi.exe`); it waits while another program is on
the device. A sanitizer run of a planted defect runs alone on the machine, with a timeout of at
most 60 s.

- **(a).** The 320x120 dust release under `cuda` (`results/builder105/configs/cuda/dust320.yaml`,
  105b's T18 scenario) through `scripts/run_scenario.py`, unprofiled, five times one after another,
  the device held busy a second before each, each run file compared with T18's by dataset. Each
  wall is read three ways: Windows' clock (`[DateTime]::UtcNow.Ticks` through `powershell.exe`
  before and after), `time.perf_counter` and `time.time`; WSL2's real-time clock is sampled against
  the monotonic one every 100 ms through each run and every step of it recorded. The wall of record
  is Windows' clock; the median of the five is the denominator. Bound 1 of each candidate and of
  the three together is its kernel seconds of round 0's account (T8b, the numerators of record)
  over that median, with the range over the five walls. Beside it, not scored: the march's four
  node-traced windows (`account106.py windows`) made again in the same session, and the march's
  stages from them over the same walls, to show whether the numerator moved with the machine.
  Both readings of the margin are reported: the run's time cut by a quarter (bound 1 at least
  0.25) and a speed of 1.25 (bound 1 at least 0.20). (a) holds when the sweeps' bound 1 on the
  median wall is at least 0.25.
- **(b).** A copy of the checkout (the probe's patch, committed beside `float_flux.patch`) whose
  CPU core makes the class step's Jacobi sweep in `float`: at each cell the iterate, its
  neighbours, the conductances, the diagonal and the right-hand side are rounded to `float`, the
  neighbour sum, the residual and the update `x + r / a_P` are formed in `float` in the
  reference's order, and the residual and the next iterate are widened to `double` and stored
  double. The stopping test reads the stored residual in double against the double stop, the
  leftover is the double pairwise sum of the stored residual, and the budget, the set-up (the
  diagonal, the right-hand side, the stop) and the field outside the sweep stay double. The switch
  is inert unless set. The five 320x120 scenarios and the dust release on 80x30 and 160x60 under
  the float form, each against its double `core` run by `scripts/compare_runs.py`, the flipped
  stops counted from the run files' sweep counts. The check that the float form ran, by a measure
  that can fail: the copy's `implicit_step` on fixed inputs, with the switch at `all` (every
  stored iterate value of a solve that swept is a `float` value exactly, and the result differs
  from the double one), unset (bit for bit the build of record's) and at `transport` (the free
  function untouched); and in the runs, the share of the stored concentration frames' values that
  are `float` values exactly, against the double runs'. (b) holds when, in at least one of the five
  320x120 pairs, a class field of the committed rule (the concentration over the stored frames,
  its pointwise reading, or the leftover's change; review S7) reads above its limit. Only if no
  such field is beyond its limit on any of the seven pairs is the fused sweep kernel built in
  `float` in a copy and timed against the double kernel on the developed 320x120 frame in one
  session; otherwise it is not timed.
- **(c).** `compute-sanitizer --tool T --destroy-on-device-error kernel`, every kernel
  instrumented, on each `cuda` GoogleTest suite a process, under each of the four tools, from a
  build of this branch's head that differs from the build of record only by `-lineinfo` (so that a
  report names its line), a limit of 600 s a suite. A suite runs to its end when GoogleTest's
  summary is printed, the process exits 0 or 1 and no CUDA error 999 appears; its tests passed and
  failed are counted beside. The suites with a while node are those whose graphs have a
  conditional node: the flow solve, the march, the planted solve, the pressure correction and its
  conjugate gradients, the run, the transport, the turbulence's solves and the two parameterised
  flow and turbulence suites. A report is sorted by its evidence: a barrier report by its lanes
  (all 32 of a warp present is not a divergence, the tool's; part of a warp is ours until read),
  an invalid read by where it lies (inside its nearest allocation, the tool's; outside every
  allocation, ours until read), an unwritten read by its kernel and line, each read in the source;
  a race by its kernel and line, ours until read. The form is shown able to fail first: in a copy,
  one true error a tool in the planted solve's while body (a barrier only the even threads reach,
  in `sweep_kernel`; a read 1 GiB beyond the iterate, in `sweep_kernel`; a read of the next
  iterate before any sweep has written it, in `sweep_kernel`; `block_largest` without its barrier,
  which the maximum of the loop's body calls), each run under its tool in this form on the planted
  solve's tests and reported in the true form at the planted kernel. A plant not reported is
  recorded as such, and the tool's coverage of loop bodies is then not claimed. (c) holds when
  synccheck and memcheck each run at least one suite with a while node to its end and no report
  of either in those runs sorts as an error of ours.
