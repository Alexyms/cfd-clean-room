# Phase 6 Step 7: the Host's Work per Step and the Shared Device's Safeguards (prompt 107)

**Date:** 2026-12-05
**Prompt:** 107 (`docs/prompts/cc-prompt-107-host-work.md`)
**Branch:** `phase6/host-work`
**Status:** predictions committed; no run made yet.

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
