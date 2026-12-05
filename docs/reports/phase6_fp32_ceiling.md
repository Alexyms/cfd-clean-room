# Phase 6 Step 7, Eighth Item (opening): the Device's Code Checked and Single Precision's Ceiling (prompt 106)

**Date:** 2026-12-04 to 2026-12-05
**Prompt:** 106 (`docs/prompts/cc-prompt-106-fp32-ceiling.md`); round 1, 106b
(`docs/prompts/cc-prompt-106b-round1-fixes.md`), 2026-12-05
**Branch:** `phase6/fp32-ceiling`
**Status:** done, round 1 included. Round 0: (a) fails on its first clause (the tools attach but
cannot run the program whole), with no error of ours found; (b), (c) and (d) hold. Round 1: its
(a), (b) and (c) hold. On the wall of record, taken on a restarted machine, the Jacobi sweeps'
bound 1 is over a quarter on both readings of Alex's margin, where round 0's slower wall put it
under; the sweeps in float on the CPU core fail the band far beyond the flux's failure, so the
sweeps are out on the band, as the flux is, whatever their speed. No stage of ADR-018 H can move
to single precision. With the context kept, the tools check the loop bodies' kernels and report
a true error planted there; no report of theirs is an error of ours, sorted by its evidence.
Bound 2 is open (the counters are refused to `ncu`). Nothing under `src/` or `core/` changed.
Every number below is a cell of `docs/reports/probe106/tables106.md`, which `tables106.py`
generates from `results/builder106/` (round 0) and `results/builder106b/` (round 1).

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

**The tools cannot run the program whole.** The first run of memcheck, synccheck and initcheck
over the whole program lost its context in the flow solve's suite, the first whose graphs have a
while node whose condition the device sets, with CUDA error 999 and the driver logging "Graphics
SM Warp Exception: MMU Fault" (T1b's events), and ended in the march's first test; racecheck's
process ended in the flow solve's suite with no error 999 (T1c). Run a suite a process (T1),
every tool loses the context or its process ends early in some suite of the graph-driven modules,
and which suites fail moves from run to run: the flow solve's suite passed memcheck in its own
process (T1) and lost its context in the whole program's run (T1c). Leaving the twenty kernels
that set a graph's condition uninstrumented (`--kernel-name-exclude`, `sanitize106.SETTERS`) lets
most of those suites run to their end with no report; racecheck's process still ends with a
segfault or `free(): invalid pointer` in some of them, and the turbulence model's solves still
lose the context. That form does not check the loop bodies' kernels: test 106 planted a true
barrier divergence and a true read beyond an allocation in the planted solve's `sweep_kernel`, a
kernel of a while body that sets no condition, and that form reported neither (B2). Its quiet runs
show the tests passing, not those kernels checked; round 1 (below) ran the tools in a form that
keeps the context and showed that form report such plants.

**This is the tools', not ours, as far as a standalone program can show.** `conditional106.cu`
uses nothing of the project: a while node over trivial work whose condition the device sets, in
eleven forms (T5). Every form is right every time uninstrumented; under memcheck, synccheck and
initcheck the context is lost in some runs of some forms, as in our tests. Racecheck lost no
context in the standalone program; what it does in our tests is end its process (a segfault or
`free(): invalid pointer`, T1), which the standalone program does not reproduce and
AddressSanitizer does not explain (below), so racecheck's crashes are not understood. It reported
no hazard in any run. A bisection on the conjugate gradients' first
test (T3b) shows memcheck loses the context on every run
with `pressure::direction_kernel` instrumented and on none with it left out; the standalone forms
that copy that kernel's shape (a grid of many blocks, block 0 setting the condition, a parameter
of 1.9 KB with the handle last, the condition first set in the parent graph, one kernel setting it
from both graphs) do not reproduce it deterministically. Why our kernel meets it every time is not
understood; that it can be met with no code of ours is shown.

**Every report, sorted (T2).** No report is an error of ours. Round 0 sorted the reports by their
kind; round 1 sorts each by its evidence, read from the runs' logs (`sort_report`, T16b), and
`tables106.py --check` refuses the tables when a condition that sorting rests on fails:

- *The context lost (error 999 and the sticky errors after it)*: the tool's failure above.
- *Planted by the test*: the refused 4,096-thread launch and the arena too large for the device,
  which the tests plant and assert on.
- *synccheck's "Barrier error detected. Divergent thread(s) in warp"* (six kernels): read by the
  lanes of each warp reported. A divergence reports the lanes that reached the barrier and only
  those (round 1's plant of a barrier only the even lanes reach gives warps of exactly the even
  lanes, T17); here every warp reported has all 32 lanes at the barrier, which is no divergence
  (T16b's second table), but for lanes whose report lost its `by thread` line to the test's
  interleaved output. Round 0's T2b, which went with the context's loss, is no evidence: under the
  tool's default a true error ends the context too once it is reported (test 106, B2). Each named
  kernel was read: its barriers are reached by every thread of the block (`last_block` answers for
  the block, the early returns read a word no block of the launch writes), and its shuffles name
  the whole warp, as CLAUDE.md's rule asks.
- *memcheck's invalid read in `planted::sweep_kernel`* (one address, every thread, in the 300 runs'
  test): every one lies inside its nearest allocation (T16b), the form the standalone program with
  nothing of ours gives too (test 106, check 10); a true read beyond an allocation is reported as
  lying a stated distance after it (T17). Round 0's run with the setters left out reported none,
  but that form also missed a true read planted in that kernel (B2), so it is no evidence.
- *initcheck's unwritten reads and copies*: reads of memory nothing has written, each named by
  its kernel and line in round 1's runs and read in the source (T16b and `UNWRITTEN` in
  `tables106.py`), and copies whose source holds bytes nothing has written. These do not reach a
  result: with every arena and pinned buffer filled at allocation with a byte that makes every
  double a NaN, or another, CTest's `cuda` label and the six parity modules pass whole (T7), and
  a downloaded field nothing wrote reads the poison, so the fill took effect.

**The host side.** racecheck's crashes end the host process, so the `cuda` GoogleTests were
built with AddressSanitizer on every host function and run whole (T7b): no AddressSanitizer
error, so no host memory error of ours that the tests reach; the two leaks are the WSL driver's
own (`libcuda.so`), and they alone fail the death test, which passes with leak detection off.

**What is not covered.** T16c names, for each suite and each tool over both rounds, whether a run
with every kernel instrumented ran to its end, only a run with the twenty setters left out (whose
kernels, listed under it, were then not checked, and which form does not report a true error in a
loop body's kernel, B2), or none. Every suite and tool marked `none` or `setters out` there is not
covered under that tool, and T16c lists, from each suite's kernels, every kernel no finished run
instrumented under each tool. With round 1's runs the classes-together kernels the march runs
(the fused sweep `fused_together` among them) are covered under memcheck, synccheck and
initcheck; the single-class transport kernels (`fused_kernel` and its setters) are covered under
none of the four, the turbulence model's kernels not under synccheck, its Jacobi fallback under no
tool but racecheck, and under racecheck the transport's and the march's kernels not at all.
memcheck cannot see a read beyond one field
into the next: every field of a run is carved from one arena, so the address lies inside an
allocation (test 106, S1). The death test (a forked child that plants a fault) does not end under
any tool (T6). The parity modules under memcheck and racecheck ran one case each (T4): one case
of every test function took longer than 600 s under memcheck. Under memcheck every case passed
with no report but the march's, which lost its context and passed with the setters left out;
under racecheck three cases passed with no hazard and three ended the process. The coverage of
what no tool checks is the poison test (T7), the parity tests and AddressSanitizer on the host
(T7b).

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
whole, plain. Every run file is 105b's T18 `cuda` file in every dataset. The SM clock's median
stayed at the boost in every run; the record keeps each run's least sample (T8a), not when it
fell. Windows' screen saver was running through the session (T8a's last line), and WSL2's clocks
ran apart that night: each run's `perf_counter` wall exceeds its own `time.time` window by several
seconds (test 106, B1). The plain runs' walls are therefore not the wall of record; round 1 took
it again on a restarted machine on three clocks (T12), and its bounds are T13.

**A whole node trace loses the march.** CUPTI's trace on this system is the software one (the
hardware trace is not supported), its buffers are fixed, and the node-traced run dropped every
record of the march's kernels (T8c's note); a flush interval did not help. The account therefore
reads the run's division from the graph-traced run, whose records are whole, the flow solve's
kernels from the node-traced run (whole for the flow solve), and the march's kernels from four
node-traced windows of the march, each interval's kernel time a step times its steps (T8c). The
estimate fills each interval's graph time within a few per cent, which checks it.

**The account (T8, T8b; each kernel's stage in T8d).** The run is serial: the host and the device overlap for a few per cent
of it, the host waits for nearly all the device's work, and the device is idle for about a third
of the run while the host works (start-up, the flow solve's host form of the coarsest
pseudo-inverse between its two launches, the march's per-chunk observation and frames). The march
is about three fifths of the run and the flow solve about a third. In the march the kernels fill
the graphs' time; the Jacobi sweeps are about three fifths of the march's kernel time and the flux
about a sixth. In the flow solve the kernels take under a quarter of its graphs' time on
the device: most of the flow solve's device time is the graphs' own time between their small
nodes, not arithmetic.

**Bound 1 (T9, on round 0's wall).** With the stage's device time at zero and all of it on the
run's path:

- the flux saves at most about a fifteenth of the run;
- the Jacobi sweeps at most just under a quarter (just over it if the march's graph time is
  divided instead of its kernel time); on round 1's wall of record, over a quarter (T13);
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

So the flux fails H's band reading whatever its speed, as (d) predicted. That is a statement
about this form, a limit of the accuracy reading (test 106, S6): it rounds each concentration to
float before the limiter's differences, as the prompt asked, and a form that took the differences
in double was not tried. The flux stays out on speed alone in any case: its bound 1 is under a
quarter on every measurement (T9, T13).

## For Alex

1. **No stage of ADR-018 H can move to single precision; the margin's reading need not be
   settled.** The flux and the sweeps each fail the band in float on the CPU core (T11, T15), so
   neither can stay in single precision whatever its speed, and the V-cycle's ceiling is about a
   hundredth of the run (T9, T13), with H's order sending it after the other two. On round 1's
   wall of record the sweeps' ceiling is over a quarter on both readings of "a quarter faster"
   (T13: the run's time cut by a quarter, or a speed of 1.25, which is the time cut by a fifth),
   where round 0's slower wall put it under; the figure moved with the machine's state (round 1,
   section 1). A ceiling is the stage at zero time, which no precision reaches; on the speed
   reading the sweeps would have had to lose most of their device time, on the time reading
   nearly all of it (T13's last two columns). Since no stage passes the band, which reading the
   margin means decides nothing here.
2. **The sweeps' band reading in float fails by its stopping rule.** The Jacobi solve's stop is
   relative to the right-hand side's largest at 1e-8 (`diffusion_tol`), under float's rounding of
   about 6e-8: a residual formed in float cannot meet it at the largest cells, so most solves run
   to the cap (T15's cap columns), the leftover is the sum of float residuals and the
   budget does not close. Any float sweep that kept this stop would meet the same wall; one that
   moved it would move the band's own reference. Building the sweeps in single precision is not
   worth a kernel.
3. **The device's time is not mostly arithmetic.** The run is serial host and device (T8); the
   flow solve's device time is mostly its graphs' overhead between nodes (T8b's note), and at
   almost every moment of the run either the host waits or the device is idle. What would shorten the run is in the
   flow solve's graph shape and in the host's per-chunk work, not in single precision.
4. **compute-sanitizer under WSL2 runs our graphs only in part.** With the tool's default the
   context is lost on graphs whose condition the device sets, as on a standalone program with
   nothing of ours (T5). With `--destroy-on-device-error kernel` (round 1) the march's and the
   planted solve's suites run to their end under memcheck and synccheck, and each of the four
   tools reports a true error planted in a loop body's kernel (T17); other graph-driven suites
   still lose the context or end the process (T16), and racecheck's process ends in some suites for
   a reason not understood. No report is an error of ours, sorted by its evidence (T16b); T16c
   names what no finished run instrumented. The poison test shows no compared result rests on
   unwritten memory (T7), and AddressSanitizer finds nothing on the host (T7b). A native Linux
   machine (not WSL2) would be the next place to run the tools whole; ADR-018 F keeps WSL2 the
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
  float scripts, committed in round 1 beside the probes: `float_tree.sh` and `make_patch.py`,
  `poison_build.sh`, `poison_check.sh`, `poison_check.cpp` and `poison_run.sh`, `asan_build.sh`,
  `asan_run.sh` and `asan_death.sh`.
- Round 1: `wall106b.py` (the wall of record and its bounds), `make_sweep_patch.py`,
  `sweep_tree.sh`, `float_sweep.patch` and `sweep106b.py` (the sweeps in float),
  `sanitize_tree.sh` and `sanitize106b.py` (the tools with the context kept, the plants and their
  controls, the evidence and each suite's kernels), `altered106b.py` (the check on altered
  records); its records are in `results/builder106b/` (untracked).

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

### The machine

Windows stopped during test 106 (bugcheck 0x154, UNEXPECTED_STORE_EXCEPTION: Windows' memory
compression read a null pointer; no driver on the stack, no hardware or disk error logged; uptime
14 days). The tester was running planted defects under compute-sanitizer: a deadlocked barrier had
hung twice and been ended by a timeout, and an out-of-bounds read was under initcheck. The same
step finished after the restart. The link is suggested by the timing, not shown. Windows restarted
at 08:28 on 2026-12-05; every run of this round was made on that boot, three to seven hours into
it (T12's uptime). CLAUDE.md now carries the rule this round followed: a sanitizer run of a planted
defect runs alone on the machine with a timeout of at most 60 s, and a plant that would deadlock
the device is avoided (each plant here leaves the loop's barrier reachable). The float runs, which
use the CPU only and are not timed, were paused (`SIGSTOP`) while each plant ran
(`results/builder106b/plants.sh`). Before each timed run the probe recorded the uptime, the Windows
processes over a tenth of a core and the device's users (T12); no other program was on the device,
and the screen saver, which stays as Alex has it, was not among the processes before any run.

### Results

The build of record: `CFD_CORE_CUDA=ON bash scripts/build_core.sh` at 35253b3 (this round's
predictions; `core/` is main's), CTest whole passing (438 tests) under `CFD_REQUIRE_CUDA=1`. The
round's runs were made at that commit, and `tables106.py` refuses a record that names another.

#### The predictions scored (T0b)

| Prediction | Verdict |
|---|---|
| (a) on the restarted, quiet machine the sweeps' bound 1 is at least a quarter of the median wall | HOLDS (T13) |
| (b) the sweeps in single precision move some class field beyond its limit on a 320x120 scenario | HOLDS (T15) |
| (c) with the context kept, synccheck and memcheck each run a suite with a while node to its end, no error of ours | HOLDS (T16, T16b) |

#### 1. The wall of record (test B1, review S3, test S5; T12, T13)

The 320x120 dust release under `cuda`, five times, alone on the device, each wall read on
Windows' clock, on `time.perf_counter` and on `time.time`, with every step of WSL2's real-time
clock recorded (T12). Every run file equals 105b's T18 file in every dataset. The five walls on
Windows' clock lie within about one per cent of one another; `perf_counter` reads within about a
per cent of Windows' clock, faster in four runs of five, and WSL2's real-time clock stepped back
by about half a second at a time, up to twice a run (T12's steps). The wall of record is Windows'
clock.

On it, the Jacobi sweeps' bound 1 is over a quarter, on the median wall and on each of the five
(T13), so it reaches the margin on both readings of "a quarter faster": the run's time cut by a
quarter, and a speed of 1.25. The flux's and the V-cycle's stay far under a fifth; the three
together are over a third. The march's stages measured again in the same session, by four
node-traced windows (T13's "this session" columns), give the sweeps a few per cent less kernel
time than round 0's account and the same verdict on both readings. The share of the sweeps' device
time that would have to go for the run to reach the margin is most of it on the speed reading and
nearly all of it on the time reading (T13).

How the figure moved with the machine's state: round 0's plain runs took about a seventh longer
(T12's last note against T8a): that session had the screen saver at one and a half cores and
Defender at two thirds of one, and WSL2's clocks several per cent apart (test 106, B1); 105b's T18
on a machine without the screen saver took about the wall of record. The numerators moved by a few
per cent at most between the sessions (T13); the denominator carries the change. Round 0's
"under a quarter" was a reading of that night's machine, and round 0's sentences resting on it are
restated (section 4).

#### 2. The class step's sweeps in single precision on the CPU core (T14, T15)

The form (`make_sweep_patch.py`, `float_sweep.patch`): at each cell of a Jacobi sweep the iterate,
its four neighbours, the four face conductances, the diagonal a_P and the right-hand side b are
rounded to float; the neighbour sum (east, west, north, south), the residual (b + sum) - a_P x and
the update x + r / a_P are formed in float in the reference's order; the residual and the next
iterate are widened to double and stored double. A cell that is not an unknown keeps the
reference's values. The stopping test reads the stored residual in double against the double
stop, the leftover is the double pairwise sum of the stored residual, and the set-up (the diagonal,
the right-hand side, the stop), the budget and the field outside the sweep stay double. The switch
is inert unless set.

The check that it ran, by measures that can fail (T14): on the parity test's planted systems,
with the switch at `all`, every stored value of a solve that swept is a float value exactly and
every field differs from the double one; with it at `transport` (the class step's alone) and unset,
the free function's every bit is the build of record's. In the runs, every nonzero stored
concentration value of a float run is a float value exactly, against at most a few in a
thousand in the double runs (T15's last two columns); the 80x30 dust release with the switch unset is prompt 105's
`core` run in every dataset (T15's note).

Against their double runs (T15), the class fields read beyond their limits, the leftover's change
is beyond its limit and the budgets do not close. Most class-steps' solves run to the 200-sweep cap
in float where none does in double, which is the flipped stops' count: the stop is the right-hand
side's largest times `diffusion_tol` (1e-8), under float's rounding (about 6e-8), so a residual
formed in float cannot meet it at the largest cells; the leftover is then the sum of float
residuals, which do not vanish. ADR-017 H's middle tier cannot explain a field beyond its limit,
and here the flips are the float form's own. The sweeps fail H's band reading far beyond the
flux's failure, so they are out on the band whatever their speed.

The fused sweep kernel in float was not built or timed: the prompt's rule times it only if no class
field leaves its limit. Bound 2 for the sweeps, from `ncu`, is not needed for a decision.

The flux stays out on speed alone (its bound 1 under a fifth on every measurement, T9, T13); test
106 S6's note on its form is in round 0's section 3.

#### 3. What the sanitizer checked (test B2, review S1 and S2, test S1 to S4; T16 to T17)

**The form.** `--destroy-on-device-error kernel` ends a kernel that meets an error and keeps the
context, where the default ends the context. Every `cuda` GoogleTest suite ran a process under each
of the four tools in this form, every kernel instrumented, on a build of the head with `-lineinfo`
so that a report names its line (T16). memcheck runs the flow solve's, the march's, the planted
solve's, the conjugate gradients', the run's and the parameterised turbulence suites to their end;
synccheck the march's and the planted solve's; racecheck the turbulence's two suites; initcheck the
flow solve's, the march's, the planted solve's and the run's. Every other suite with a while node
still loses the context (error 999 after a kernel's fault) or ends the process, or runs past
600 s (T16).
synccheck's first queue in this form printed each report's host backtrace and was stopped in the
march's suite after its log reached 300 MB; every later run omits the backtrace (its records are
set aside in `runs_first_synccheck.jsonl`).

**The form can fail (T17).** One true error a tool, in the planted solve's while body, each run
alone with a limit of 60 s: a barrier only the even threads reach in `sweep_kernel`, reported at
its line with warps of exactly the even lanes; a read 1 GiB beyond the iterate, reported as lying
that far after its allocation; a read of the next iterate before any sweep wrote it, reported as
unwritten at its line; `block_largest` without its barrier, which the loop's maximum calls,
reported by racecheck as a race between the write and the read at its lines. Each run of the same
test on the unplanted tree under the same tool gives no report of that form (T17's controls),
though two controls did not run to their end: memcheck lost the context, as these graphs make it
do in some runs, and racecheck's process ended, as in its run of the planted solve's whole suite
(T16). That racecheck ran the planted test to its end with the plant in and not without it is not
understood.

**Every report sorted by its evidence (T16b).** A barrier report by the lanes of its warp; where
the tool warned that its error buffer overflowed and dropped records (it has no option to size the
buffer), a warp's missing lanes may be dropped records, and the barrier is then read by its line
in the source, reported elsewhere in the run with every lane at it (`BARRIER_LINES`). An invalid
read by where its address lies: memcheck's reports in the planted solve, the conjugate gradients
and the run all lie inside their nearest allocation, the form the standalone program with
nothing of ours gives too (test 106, check 10), where a true read beyond an allocation is reported a stated distance after it (T17). An unwritten
read by its kernel and line, each line read in the source (`UNWRITTEN`). No report of a head run
sorts as an error of ours or as not understood, and `tables106.py --check` refuses the tables if
one does, or if a plant is not reported in its true form or a control gives a plant's form; on
copies of the evidence record each altered in one such fact it fails, and on the unaltered copy
it passes (T16d, `altered106b.py`).

**What is not covered (T16c).** For each suite and tool over both rounds, whether a run with every
kernel instrumented ran to its end, only round 0's run with the setters left out, or none; and,
from each suite's kernels as an `nsys` run of it lists them, the kernels no finished run
instrumented under each tool. memcheck cannot see a read beyond one field into the next: every
field of a run is carved from one arena, so the address lies inside an allocation (test 106, S1).

**Round 0's sentences corrected.** T3's note and section 1's two sentences on the setters now say
that the form with the setters left out missed a true error in a loop body's kernel; T2b's note
says that a true error ends the context too under the default; the sort is by evidence; T0's
reading of (a) names its open items beside its count (test S4); ADR-018 K item 8 says what the
records show of the standalone program (review S2): it loses the context in some runs of some
forms, where `direction_kernel` loses it every time (T3b, T5).

#### 4. Text and records (review S4, S5, S6)

ADR-018 H's paragraph names its tables by their file and states the two readings apart (S4). The
report's sentences without a cell now have one or are gone (S5): T1c (each tool's first run over
the whole program), T3b (the bisection), T8d (each kernel's stage, which round 0's scoring rule
promised), and the flow solve's suite under memcheck read from T1 and T1c. Round 0's run scripts
are committed beside the probes (S6): `float_tree.sh` and `make_patch.py`, `poison_build.sh`,
`poison_check.sh`, `poison_check.cpp` and `poison_run.sh`, `asan_build.sh`, `asan_run.sh` and
`asan_death.sh`, each with a line saying it ran from `results/builder106/`; the probes' docstrings
name them. `beyond_limit` reads only the three fields of the committed rule (review S7); the sensor
channels stay in T11 and T15 as a column.
