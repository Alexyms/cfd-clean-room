# Phase 6 Step 7: the Host's Work per Step and the Shared Device's Safeguards (prompt 107)

**Date:** 2026-12-05
**Prompt:** 107 (`docs/prompts/cc-prompt-107-host-work.md`)
**Branch:** `phase6/host-work`
**Status:** done. (a) and (d) hold; (b) and (c) fail (tables107 T0; round 1, prompt 107b, corrected (b)'s verdict, see "Round 1" at the end).

This pass does the work ADR-018 K's ninth item waits on. A third of the 320x120 dust release
under `cuda` is the host's own work, and the device is idle through nearly all of it (prompt 106,
tables106 T8: the host's own work 27.7 s of the graph-traced run, the device idle through 26.1 s of
it). The pass makes that work smaller, or lets it run while the device works, without changing a
bit of any run file; and it adds two safeguards for the shared device that Alex asked for on
2026-12-05: an exclusive lock a `cuda` run takes before it opens the device, and a resume from the
last checkpoint after the device's error 719.

## The predictions

Set by the orchestrator in prompt 107 (2026-12-05), and committed alone before any run.

- (a) Every run file of the ten scenario pairs and both restarts equals its file at `origin/main`
  bit for bit.
- (b) The host's own work in the 320x120 dust release under `cuda` falls by at least half, same
  session.
- (c) The 320x120 dust release under `cuda` runs end to end at least 15 per cent faster than at
  `origin/main`, same session.
- (d) A run resumed after an injected 719 equals the uninterrupted run bit for bit but for the
  resume record.

## How they are scored (the builder, before any run)

Every run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with `_cfdcore` built by `CFD_CORE_CUDA=ON bash scripts/build_core.sh`, every run
with one BLAS thread and `NPY_DISABLE_CPU_FEATURES=X86_V4`, at most three solver processes at once
and at most two on 320x120, and every `cuda` run whose record matters alone on the device. Run
files are written on the Linux file system and copied into `results/builder107/` when they end
(ADR-017 A). "Before" is a worktree of `origin/main` (5e3a592) checked out on its own, "after" is
the branch's head; both import the same installed `_cfdcore` where nothing under `core/` changes
(and each its own build where something does). The tables are generated from the records by
`docs/reports/probe107/tables107.py`, whose `--check` regenerates them and compares. "Bit for bit"
compares bytes, as prompt 102's probe compares a pair (`docs/reports/probe102/probe102.py`,
`difference`): a dataset's dtype, shape and bytes, an attribute's value.

- **(a).** The five product scenarios (the clean-out, the door leak, the dust release, the breach,
  the seal leak) on 80x30 and on 320x120 (prompt 105's scenario files,
  `results/builder105/configs/`), each from rest through `scripts/run_scenario.py` under `core` and
  under `cuda`: twenty run files. Then the door leak on 80x30 under `cuda` with a checkpoint every
  1,000 steps, uninterrupted, stopped after step 1,500 and restarted from its checkpoint (the march
  restart, prompt 102's), and stopped at its first steady checkpoint and restarted from it (the
  steady restart, prompt 105's): three more files. Each is made once from the "before" tree and
  once from the "after" tree, and each "after" file is compared with its "before" file. Holds when,
  in all twenty-three, both files hold the same datasets, none differs in a byte, and no attribute
  differs but those a run measures and does not compute (`config@commit`, `config@started`,
  `config@machine`, `config@concurrent`, each flow state's `wall_seconds` and `stage_seconds`),
  which are listed apart and not read. A file that differs in anything else fails (a) and is the
  prompt's stop: its first difference (the dataset, the step) is recorded and goes to Alex.
- **(b).** The 320x120 dust release (prompt 105's `cuda` file, the run of tables106 T8) through the
  script under `nsys` with each graph traced whole (`--cuda-graph-trace=graph`, the trace whose
  records tables106 T8 found whole), once from the "before" tree and once from the "after" tree, in
  one session, alone on the device. The host's own work is read as tables106 T8 reads it
  (`docs/reports/probe106/account106.py`, `_graph_account`): the report's span less the union of
  the host's time inside the CUDA calls that wait (`cudaStreamSynchronize`, `cudaEventSynchronize`,
  `cudaDeviceSynchronize`, `cudaMemcpy`, `cudaStreamWaitEvent`). Holds when the "after" run's host
  work is at most half the "before" run's. Under the lock (section 2) the scenario runner runs a
  `cuda` scenario in a child process; the trace follows the child (nsys traces a process's
  children), and the host's own work is read in the process that opens the device.
- **(c).** The same scenario through the script, unprofiled, three times from each tree, the trees
  alternated (before, after, before, ...) in one session, alone on the device, the device held busy
  for a second before each run, the clocks sampled into a file throughout, the wall read on
  Windows' clock (`powershell.exe`'s `[DateTime]::UtcNow` before and after) beside
  `time.perf_counter`. Holds when the median "after" wall on Windows' clock is at most 0.85 of the
  median "before" wall (the time cut by 15 per cent). The other reading of "15 per cent faster", a
  speed of 1.15 (a ratio at most 1 / 1.15 = 0.870), is recorded beside it. The 160x60 and 80x30
  dust releases are run the same way once from each tree and reported, not scored. Where a timing
  meets a session that is not quiet (a model server, a game, the device shared), it is scored
  UNKNOWN and said so.
- **(d).** The door leak on 80x30 under `cuda` with a checkpoint every 1,000 steps, through the
  script, with the device's error 719 injected by the test-only switch in the march's chunk that
  holds step 1,500. The runner resumes it from its last checkpoint (1,000). Holds when the resumed
  file equals the uninterrupted file of (a)'s march restart as (a) reads a pair, with one attribute
  more and no other difference: the resume record (`config@device_resumes`), which names the one
  resume. The same reading is made by the test suite on a shorter run (section 2's tests), which is
  not this prediction's record.

## Stop rules (the prompt's)

A run file that differs from `origin/main`'s by a bit: the first difference (the dataset, the step)
is recorded, the pass stops and it goes to Alex. A step that needs `sudo`. A failed prediction is a
finding, not a stop.

## What was found

The tables are generated by `docs/reports/probe107/tables107.py` from the records in
`results/builder107/` (its `--check` regenerates them and compares) into
`docs/reports/probe107/tables107.md`; "T" numbers below are that file's. The predictions scored
are its T0.

### 1. The host's work per step

**The profile before any change (T1).** Under `cuda` most of the 320x120 dust release is spent
inside the core's two calls, the march's and the flow solve's; how that time divides between the
device's work, the host's waits and the host's own C++ (the graph launches, the host form of the
coarsest pseudo-inverse) is T3's. Of the host's own Python, the largest part is the writes made at
every output step (the frame, then the rows: the sensor readings, the alert table, the sweep
counts), then the start-up (the imports, the device opened and the march built), and only then the
per-step work proper, the budgets formed for every row and the monitor's update a step at a time.
Under `core` the same Python is a few per cent of a run that the CPU core's arithmetic fills. So
the per-step work the prompt named is real but small, and the writes beside it are the larger
part; both run while the device is idle, since the host waits for each chunk before it takes the
chunk's rows.

**What moved, in the prompt's order of preference.**

1. *The per-step work done per chunk on arrays.* A march call's rows are taken at once
   (`CoreMarch._take_chunk`): the monitor's update over the call's rows
   (`AlertMonitor.update_from_chunk`: a sensor's channel that stays on one side of its threshold
   through the call is read in one pass, an open alert's peak the call's largest reading at the
   first step that reaches it if that is above the peak so far; a channel that crosses is stepped
   row by row; the row-by-row update's alerts, state and refusals bit for bit), the readings and
   the sweep counts held as slabs and written by `CoreMarch.flush` (the bytes `_Run.flush` writes
   from the same rows one by one), and the budgets formed for the last row alone, the one row whose
   step can need them. `_Run.flush` and the reference's march are untouched.
2. *Work that must stay per step moved into the core's march.* None. What stays per step after
   item 1 is the monitor's alert rule for a channel that crosses its threshold inside a call,
   the reference's rule stepped row by row and rare, and the writes, which CLAUDE.md keeps out of the
   core. Moving the alerts into C++ would add a second implementation of the reference's state
   machine to keep equal, for a part T1 shows to be small.
3. *The host's work on one chunk while the device runs the next.* The binding's
   `DeviceMarch2.march` releases the GIL while it waits for the device (a change under `core/`,
   the binding only, no kernel), and under `cuda` the call's rows, the monitor, the trackers'
   restores, the frame, the rows and the checkpoint go to a writer's thread
   (`core_backend._Writer`, one task at a time in order, at most two waiting) while the march's
   thread launches the next call. The dependency the march keeps: what a frame or a checkpoint
   needs of the device (the class fields, the arrival maps and the recovery state) is read in the
   march's thread before the next call; the hold, the breach and the interval's end are the
   device's own decisions, read from the call's return before the next call is asked; the
   monitor's alerts decide nothing the march reads, and the clean-out's hold is the device's
   recovery state, not the host tracker's. A failed write stops the writes after it and is raised
   in the march's thread when it next hands a call over, or at the march's end; an error in the march's thread
   lets the queued writes finish first, so a run that dies leaves the file the in-line path would
   have left. With `on_step` (a step at a time), and under `core`, whose march holds the GIL, the
   writes run in line.

**After (T2 to T4).** In the session's profiles (T2) the writes and the per-row work are on the
writer's thread or gone, and the march's thread spends its time in the core's call; the host's
own work falls by less than half over the whole report, tables106 T8's reading and the one the prompt names, which also counts the runner's own process and both processes' imports (T3, 0.602), so (b) fails; in the device's process from its first CUDA call to its last, a window chosen after the runs, it falls by more than half (T3, 0.439), which says where the time went and does not score the prediction. The dust release end to end
runs faster, by less than 15 per cent on either reading of it, so (c) fails; the 160x60 run gains about what (c) asked of 320x120 and the 80x30 run less (T4). What is left of the host's own work in that process is the start-up (the
imports and the device opened) and the flow solve's host side (its graph launches and the host
form of the coarsest pseudo-inverse between its two launches, ADR-018 F), neither of which this
pass changed.

**The contract (T5).** Every run file of the ten scenario pairs and of both restarts, made from
rest through each tree's runner, equals origin/main's byte for byte in every dataset and every
attribute but the measured ones: twenty-three files, (a) holds. The reference's code paths are
unchanged (no line the reference's march or its writes execute changed: the new methods are
`AlertMonitor.update_from_chunk`, `_Run.write_alert_table`, `RunFile.write_device_resumes` and
`read_device_resumes`, and `CoreMarch`'s own), so prompt 91's reference runs were not remade.

### 2. The shared device's safeguards (Alex, 2026-12-05)

**The lock.** `src/device_lock.py`: an exclusive lock on `~/.cfd_clean_room/device.lock`, the
operating system's lock on the open file (`fcntl.flock` on Linux, `msvcrt.locking` on Windows,
where no device runs), so it ends with the last process holding the file open, however it ends;
no server, no socket. The holder writes its process id and the time into the file, and a waiting
run names them in its log ("device lock: ... is held (by pid ...); waiting for the device"), then
"taken after waiting". The scenario runner takes it before its child starts, and the harness
(`scripts/benchmark.py --backend cuda`) before its first case; the test suites take none
(CLAUDE.md's rule covers them, and the module's docstring says so). `CFD_DEVICE_LOCK` points a
test at a lock file of its own.

**The resume.** The runner runs a `cuda` scenario in a child process that inherits the lock's open
file (`pass_fds`, named in `CFD_DEVICE_LOCK_FD`), so the lock is held across the child's restarts
and by the child if the runner is killed. A `_cfdcore.DeviceError` out of the march or a flow solve
carries `place`, where the run stood (`march step N`, the last step taken, or `flow outer N`), and
a child that dies of error 719 writes its error, place and message for the runner and exits with
status 3. The runner then starts a fresh child with `--restart` on the run file, which continues
from its last checkpoint (the march's, else the steady one, else the march's start on the flow
states the file holds; restarts are bit for bit, prompt 105), or, where the child died before the
file held its configuration, starts the run again. At most two resumes: a second death at the
place of an earlier one, or a third death, ends the run with status 3 and says why. A death in a
run given `--flows-from` ends it too, since a restart does not read the kept file. Every resume is
said in the log and recorded in `/config`'s `device_resumes` (JSON: the resume's number, the
error, the place, the message, where it resumed from and the step), which ADR-017 E now names and
`scripts/compare_runs.py`'s byte-for-byte comparison (`file_differences`, `RUN_RECORD_ATTRS`)
allows beside the stage list. No other error is resumed. The test-only switch
`CFD_TEST_DEVICE_FAULT` (a step and an error per attempt) makes the child's device march raise the
device's error in the call that would take the step (`core_backend.inject_device_fault`).

**The tests** (`tests/test_device_safeguards.py`). Two processes contending for the lock: the
second waits, says so, and takes it after the first lets go. A holder killed while holding it: the
next takes it at once. The child holds the lock through the inherited file. The runner's child and
the harness hold the lock when the run first reaches the device (`core_backend.require_core`), and
the runner hands the lock to its child. On the device (marked `cuda`): a 719 injected at a chosen
step, resumed from the last checkpoint, the file the uninterrupted run's but for the record; a 719
at every attempt, two resumes and then the end; a second death at one step, one resume and then
the end; another error (700), no resume. The same rules without a device, against a stand-in child
that leaves the files a dying child leaves (`tests/test_run_scenario_resume.py`, added in round 1, so
that CI runs them). The resume record's round trip. **(d)**: the cadenced
door leak with a 719 injected at step 1,450, in the march's call of steps 1,401 to 1,500, is
resumed from step 1,000 and equals the uninterrupted runs of both trees but for the record (T6).

### 3. The planted defects (T7, T9)

The first pass planted thirteen, each applied alone to a copy of HEAD's tree and its tests run: the six the prompt names
(a chunk's update reading one step's readings twice, a slab written one row short, a lock taken
after the device is opened, a resume from the checkpoint before the last, the resume record left
out of the comparator's allowed list, a second death at one step resumed again) and seven more (a
sweep slab one row short, the peak taken at the last largest reading, a writer's failure lost, the
frame's fields read on the writer's thread after the device moved on, the harness's lock taken
after its cases, a third resume, an error other than 719 resumed). Every one is caught, each by a
failing assertion of the kind it plants. The resume from the checkpoint before the last is planted
as the runner restoring the checkpoint file the failed attempt started from; its file is still
the uninterrupted run's (a restart is bit for bit from any checkpoint), so only the record and the
log, which the test reads, show it. Round 1 plants a defect for each rule it added a test for (T7
lists every plant with the assertion that caught it), and runs the forty-seven of test 107 against
the branch's tests (T9).

### 4. CLAUDE.md's rule for a change under `core/` (T8)

The binding changed, so the module was built with `CFD_CORE_CUDA=ON` under `-Werror`
(`scripts/build_core.sh`), CTest's `cuda` label and the device's parity modules ran under
`CFD_REQUIRE_CUDA=1`, alone on the device: T8 gives the three counts, every test passing. No kernel
changed, so there is no vectorisation report or kernel timing to read. The suites ran again in
round 1 (T8, the commit column): the core was rebuilt first, since the installed `_cfdcore` is the
last build's, and every suite passes.

## For Alex

1. **(c) fails, and what is left of the host's own time is not the march's.** After the change the march's writes run while the device works (T2), and the device's process works on its own for little more than its start-up (the imports, the device opened) and the flow solve's host side: two graph launches an outer iteration with the host form of the coarsest pseudo-inverse between them (ADR-018 F; `cudaGraphLaunch` is the largest CUDA call outside the waits, T3). The runner's child adds a second start-up. Going further means fewer launches in the flow solve (one a chunk, as the device form of the pseudo-inverse has, at the cost F measured) or a shorter start-up; both are for ADR-018 K's ninth item to weigh. (b) fails on tables106 T8's whole-report reading (0.602, T3), the one the prompt names, which counts the runner's own process and both processes' imports; the device's process from its first CUDA call to its last falls to 0.439 (T3), a window chosen after the runs.
2. **The lock is the scenario runner's and the harness's.** A probe or a test that calls
   `time_integration.run` or `_cfdcore` directly takes none, so CLAUDE.md's rule (a `cuda` run whose
   record matters runs alone) still governs the suites and the probes; the lock only makes the
   runner and the harness wait for each other. CLAUDE.md is not changed by this pass.
3. **A place is coarse in the flow solve.** A death there is placed at the outer iteration its
   chunk started from, without the flow state's name, so two deaths at one outer count of two
   different states end the run; the rule errs towards stopping.
4. **The runner's child costs a second start-up.** The runner imports the module to read the
   scenario and then starts the child, which imports it again (T2's start-up rows).

## Deviations and limits

- **Prompt 91's reference runs were not remade.** The prompt asks for them where code the
  reference shares changes; nothing the reference's run executes changed (section 1, the
  contract), so there was nothing for them to show.
- **The comparisons read the copies in the checkout.** Each run file was written on the Linux file
  system and copied into `results/builder107/` when it ended (ADR-017 A); T5 reads the copies.
- **Each tree ran its own `_cfdcore`,** built from its own `core/` into `~/build/<tree>107` by
  `results/builder107/build_tree.sh` and put first on `PYTHONPATH` (`probe107.tree_env`). A run
  record's `cfdcore` field names the probe process's module, the installed one; the run's own is
  `run_pythonpath`, which the records written before it was added (the first few 80x30 runs) lack,
  their runs having had the same path.
- **The first profile (T1) kept one stack per process,** made before the writer's thread existed;
  the session's (T2) keeps each thread's apart.
- **The profiles' start-up row holds both processes' imports** after the change (the runner's and
  its child's).
- **The 320x120 dust release was not timed end to end under `core` in this pass (review S2).** The
  prompt asked for it under `cuda` and `core`; T4 times `cuda` alone (`probe107.walls` runs the
  `cuda` files), and the omission was not recorded when it was made. The only `core` wall is T2's
  one profiled pair (py-spy's process, 375.16 s before and 384.01 s after, the later run 2.4 per
  cent slower), one run a tree under a profiler, which cannot tell a change of that size from the
  spread between two runs and is not a timing of the change. No prediction names `core`: (c) is
  `cuda`'s. The
  change under `core` is the chunk path in line, with no writer thread and no release of the
  GIL, so its effect on a `core` wall is the per-row work it removes; a run takes about six
  minutes under `core`, so three alternated pairs would have taken about forty. It is not made
  up in this pass.
- **The injection step of (d) is stated once (review S3).** The switch is given step 1,450, which
  the march's call of steps 1,401 to 1,500 takes (a call ends at each output step, every 100 in
  the door leak, `configs/scenario_door_leak.yaml`), so the call that fails is the one the
  committed prediction names as the chunk that holds step 1,500, and its place is the step
  before it, `march step 1400` (T6). The review read the calls as 50 steps long and so a
  difference between the three statements; there is none. The probe's comment and the sentences
  above now say the same.
- **Defender scanned the checkout through the session** (about half a core, the run files copied
  into it); every timed run's state before it is in T4, and the timings are same-session ratios.

## Round 1 (prompt 107b)

Review 107 and test 107 (2026-12-05) found one wrong basis for a verdict and several rules and
safeguards that no test pinned. This section records what the fix pass changed; each item names
the finding it answers.

**Prediction (b)'s verdict (review B1, test B1).** The first version of this report scored (b)
HOLDS on a window chosen after the runs. The prompt names tables106 T8's reading, the whole
report's span less the host's time in the CUDA calls that wait, and the scoring text committed
before the runs (above) fixes no other window. On that reading the host's own work falls from
19.6 s to 11.8 s, a ratio of 0.602 (T3), which is not at least half, so (b) FAILS. Two other
readings are recorded beside it, both chosen after the runs: the device's process from its first
CUDA call to its last, 16.5 s to 7.2 s, 0.439 (T3), and the child's process alone, which the
committed sentence "read in the process that opens the device" gives most literally and which
the tester put at about 0.56 from stamps of the runner's own time outside the child (test 107,
B1). The third is not in a table: no trace holds a process's start or end. T0, the status line,
the "For Alex" item, ADR-018 K, `docs/PROJECT_PLAN.md` and `docs/STATUS.md` say so. No run was
repeated.

**The tests added (review S1, S4, S5; test B2 to B4, S1, S2, S4).** Each is shown to fail on the
plant that names it: T7 holds the builder's plants and the assertion each fails, T9 the tester's.

- The clean-out's hold, under `core` and `cuda`: a run that holds off the output interval writes
  its frame, its sensor and sweep rows and its checkpoint at the hold's step, equal by bytes to
  the row-by-row march's (`tests/test_core_backend.py`; plant `c_frame_not_at_hold`).
- `compare_runs.file_differences` lists each kind of change in its place: a dataset's bytes, dtype
  and shape, a dataset added or removed, an attribute of a dataset, a group or the root, the
  measured ones, the allowed ones and the same names on another group
  (`tests/test_compare_runs.py`; the tester's eight plants of the comparator).
- The chunk update reads a reading at its threshold as above it, in the one-pass and the stepped
  branches, and refuses a time that is infinite or not a number with the row-by-row update's
  message (`tests/test_monitor.py`).
- The checkpoint at the run's last step off the cadence and the alerts the chunk path logs are the
  row-by-row path's (`tests/test_core_backend.py`).
- The lock's tests wait a stated time (15 s) and fail on a lock that outlives its holder and on a
  wait that is not said; they hung before. `inherited_fd` refuses a descriptor that is not the
  lock's file, which any open file passed before (`tests/test_device_safeguards.py`).
- The runner's resume rules without a device, against a stand-in child that leaves the files a
  dying child leaves (`tests/test_run_scenario_resume.py`, which CI runs): which error is
  resumed, the limit of two, a second death at one place, a death in the flow solve, before the
  run file holds its configuration and in a run given `--flows-from`, the record written after a
  child ends and a later restart's added to it, and the rejection paths of the record and of the
  test-only fault.

**Changes to the code (test S1 and S3, review S7).** `device_lock.inherited_fd` compares the
descriptor with the lock's file by device and inode before it asks the file's lock. The runner's
`resume_point` no longer names the steady checkpoint of a flow state the file already holds, which a
restart does not continue from: the record's `from` says the march's start. A restart of a file
that records resumes starts the record from them, so that a later death adds to it. `main`'s
docstring names `EXIT_DEVICE_LOST`. Nothing under `core/`, in the march, the monitor or the run
file's writers changes.

**The reruns at the head.** The suites ran at a38016c (T8): the Windows and the Linux suites, CTest
under the CUDA build with `-Werror`, its `cuda` label and the device's parity modules under
`CFD_REQUIRE_CUDA=1` alone on the device. The head's `src/`, `scripts/` and `core/` are
a38016c's; its `tests/` differ in `test_run_scenario_resume.py` alone (five assertions of a record's
length and one docstring), which was run again with the plants it serves. The twenty-three run
files were made again from rest at the head by the runner, each in the tree's own code and
`_cfdcore`, and compared with origin/main's files of the first pass (T5), and the injected 719 of (d) was made
again (T6). The code that makes
them and changed in this round is the runner's (the resume's record, and for a restart a read of the
file's earlier records) and `inherited_fd`, which every `cuda` run takes; neither computes a value. The first pass's files are
kept beside them in `results/builder107/runs_after_round0`.

**For Alex.** Test 107's S5 observation is not acted on: an interrupt now ends the runner's child
a quarter of a second after it (`subprocess.run` kills it), where origin/main's one process ends
when its current core call returns. No run was lost in sixteen trials and every restart equalled
the whole run. If the old behaviour is wanted, the runner can wait for its child after an
interrupt.
