"""Prompt 107's probe: the host's work per step, measured, and its runs compared with origin/main's.

    python docs/reports/probe107/probe107.py state
    python docs/reports/probe107/probe107.py profile <tree> <backend> [--grid G]
    python docs/reports/probe107/probe107.py profile-table
    python docs/reports/probe107/probe107.py configs
    python docs/reports/probe107/probe107.py run <tree> <side> <name>
    python docs/reports/probe107/probe107.py restart <tree>
    python docs/reports/probe107/probe107.py restart-steady <tree>
    python docs/reports/probe107/probe107.py queue <tree> [--processes N]
    python docs/reports/probe107/probe107.py compare
    python docs/reports/probe107/probe107.py walls
    python docs/reports/probe107/probe107.py traces
    python docs/reports/probe107/probe107.py injected

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off (``results/builder107/py.sh``), with
``_cfdcore`` built by ``CFD_CORE_CUDA=ON bash scripts/build_core.sh`` and
installed in that environment. Two trees run the same scenario files: "before",
a worktree of ``origin/main`` (5e3a592) at ``../cfd_before107``, and "after",
this checkout. Nothing under ``core/`` changes in this pass, so both import the
one installed ``_cfdcore``. Records go to ``results/builder107/``; run files are
written on the Linux file system (``~/scratch107/``) and copied there when they
end (ADR-017 A).

- ``state``: the machine's state as a timing records it (prompt 106b's
  ``wall106b.machine_state``, with the debugger interface's registry value).
- ``profile``: the dust release through the tree's ``scripts/run_scenario.py``
  under ``py-spy record`` (sampling at PROFILE_RATE per second, idle samples
  kept, the process not paused to sample it, its children followed), the stacks
  written as collapsed text into ``results/builder107/profile/``.
- ``profile-table``: each profile's samples sorted into the parts of the run
  (``PARTS``, the first rule whose frame the stack holds, read from the leaf
  up), into ``results/builder107/profile/parts.json``.
- ``configs``: prompt 105's scenario files (``results/builder105/configs/``)
  copied to ``results/builder107/configs/``, where prompt 102's probe reads them.
- ``run``, ``restart``, ``restart-steady``, ``queue``: prompt 102's and 105's
  runs (the ten product scenarios under ``core`` and ``cuda``, the march's
  restart and the steady restart of the cadenced door leak) from one tree, into
  ``results/builder107/runs/<tree>/``.
- ``compare``: prediction (a): every "after" file against its "before" file,
  dataset by dataset (``probe102.difference``), into ``compare.json``.
- ``walls``: prediction (c): the dust release under ``cuda`` on 320x120 three
  times from each tree, alternated, then on 160x60 and 80x30 once from each,
  unprofiled, alone, the device held busy a second before each run and its
  clocks sampled throughout, the wall on Windows' clock beside
  ``time.perf_counter``; into ``walls.json``.
- ``traces``: prediction (b): the 320x120 dust release under ``cuda`` from each
  tree under ``nsys`` with each graph traced whole, read as tables106 T8 reads a
  trace (``account106._graph_account``); into ``traces.json``.
- ``injected``: prediction (d): the cadenced door leak under ``cuda`` through
  the "after" tree's script with the device's error 719 injected at step
  INJECT_STEP, in the march's call that takes it, resumed by the runner, against
  the uninterrupted run of the queue; into ``injected.json``.
"""

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder107"
LINUX = Path.home() / "scratch107"
TREES = {"before": ROOT.parent / "cfd_before107", "after": ROOT}
# Prompt 102's probe reads its scenario files from RESULTS/configs and writes
# under RESULTS/runs; its paths are pointed per tree below.
os.environ.setdefault("PROBE102_RESULTS", str(RESULTS))
os.environ.setdefault("PROBE102_RUNS", str(LINUX / "runs"))

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _probe in ("probe90", "probe102", "probe105", "probe106"):
    sys.path.insert(0, str(ROOT / "docs" / "reports" / _probe))

import probe102  # noqa: E402 -- follows sys.path.insert

PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
PYSPY = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "py-spy"
NSYS = "/usr/local/cuda-13.3/bin/nsys"
PROFILE_RATE = 200
# The dust release on each grid: prompt 105's scenario files (the 160x60 one
# prompt 102's window file, made from prompt 97's).
CONFIGS = RESULTS / "configs"
DUST = {"320x120": "dust320", "160x60": "dust160", "80x30": "dust80"}
WALL_ROUNDS = {"320x120": 3, "160x60": 1, "80x30": 1}
# The step the test-only switch is given for (d): 1,450, inside the march's call
# of steps 1,401 to 1,500 (a call ends at each output step, every 100 in the door
# leak), which is the chunk that holds step 1,500 of the committed prediction,
# after the checkpoint at 1,000. The call fails and the error's place is the step
# before it, 1,400.
INJECT_STEP = 1450


# Each tree's _cfdcore, built from the tree's own core/ by results/builder107/
# build_tree.sh (the project's CMake and flags, CUDA on, -Werror) and imported
# through PYTHONPATH, so that "before" runs origin/main's module and "after" this
# branch's (whose binding releases the GIL in the device's march).
BUILDS = {tree: Path.home() / "build" / f"{tree}107" for tree in TREES}


def tree_script(tree: str) -> Path:
    """The tree's scenario runner."""
    return TREES[tree] / "scripts" / "run_scenario.py"


def tree_env(tree: str) -> dict:
    """The environment of a run from TREE: its own _cfdcore first on the path."""
    env = os.environ.copy()
    if (BUILDS[tree] / "CMakeCache.txt").exists():
        env["PYTHONPATH"] = str(BUILDS[tree])
    return env


def run_script(tree: str, args: list[str], log: Path) -> dict:
    """The tree's ``scripts/run_scenario.py`` in its own process, its output to LOG."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            [str(PYTHON), "-u", str(tree_script(tree)), *args],
            cwd=TREES[tree],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=tree_env(tree),
            check=False,
        )
    return {"exit": done.returncode, "wall_seconds": time.perf_counter() - started}


# ---------------------------------------------------------------------------
# The machine's state


def debugger_interface() -> str:
    """The driver's debugger interface, as its registry value reads (1 is on)."""
    import wall106b

    return wall106b.powershell(
        "try { (Get-ItemProperty -Path 'HKLM:\\SOFTWARE\\NVIDIA Corporation\\GPUDebugger'"
        " -ErrorAction Stop).EnableInterface } catch { 'absent' }"
    )


def machine_state() -> dict:
    """The uptime, Windows' processes over a tenth of a core, the device's users."""
    import wall106b

    state = wall106b.machine_state()
    state["debugger_interface"] = debugger_interface()
    return state


def state() -> None:
    """Print the machine's state."""
    print(json.dumps(machine_state(), indent=1))


# ---------------------------------------------------------------------------
# The profile (section 1, measured first)


def profile(tree: str, backend: str, grid: str, label: str) -> None:
    """The dust release under py-spy, its collapsed stacks into the records.

    LABEL names the set: ``first``, made before any change of this pass (the
    profile before), and ``session``, the probe's, before and after in one
    session. Every thread's stacks are kept apart (``--threads``) where the
    label is ``session``; the first set predates the writer's thread.
    """
    name = DUST[grid]
    out_dir = RESULTS / "profile" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    run_file = LINUX / "profile" / label / tree / backend / f"{name}.h5"
    probe102.fresh(run_file)
    stem = f"{tree}_{backend}_{name}"
    stacks = out_dir / f"{stem}.txt"
    record: dict = {"tree": tree, "backend": backend, "grid": grid, "label": label}
    record["state_before"] = machine_state()
    command = [
        str(PYSPY),
        "record",
        "--rate",
        str(PROFILE_RATE),
        "--idle",
        "--nonblocking",
        "--subprocesses",
        *(["--threads"] if label != "first" else []),
        "--format",
        "raw",
        "--output",
        str(stacks),
        "--",
        str(PYTHON),
        "-u",
        str(tree_script(tree)),
        str(CONFIGS / backend / f"{name}.yaml"),
        "--out",
        str(run_file),
    ]
    log = out_dir / f"{stem}.log"
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            command,
            cwd=TREES[tree],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=tree_env(tree),
            check=False,
        )
    record["exit"] = done.returncode
    record["wall_seconds"] = time.perf_counter() - started
    record["command"] = command
    record["environment"] = probe102.environment()
    record["cfdcore"] = tree_env(tree).get("PYTHONPATH", "installed")
    (out_dir / f"{stem}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(
        tree, backend, name, "exit", done.returncode, f"{record['wall_seconds']:.1f} s"
    )


# The parts of a sampled stack, by the frames it holds. The march's parts are
# looked for from the leaf up: the first frame of a rule names the part. A
# march frame at the leaf is the call into the core itself (the device's work
# waited for, or the CPU core's arithmetic, with the binding's own host work).
MARCH_PARTS: list[tuple[str, tuple[str, ...]]] = [
    ("frames written", ("RunFile.write_frame",)),
    (
        "rows written (readings, alerts, sweep counts)",
        ("_Run.flush", "CoreMarch.flush", "RunFile.write_sensor_readings"),
    ),
    ("checkpoints written", ("RunFile.checkpoint", "RunFile.write_arrival")),
    (
        "trackers set from the core",
        ("sync_trackers", "tracker_states", "restore_trackers"),
    ),
    (
        "monitor",
        (
            "AlertMonitor.update_from_readings",
            "AlertMonitor.update_from_chunk",
            "CoreMarch._observe_row",
            "_Run.noted",
        ),
    ),
    ("budgets of the rows", ("budgets_of_row",)),
    ("class fields read", ("unstacked",)),
    ("interval set-up", ("set_interval", "restore_march")),
]
MARCH_FRAMES = ("CoreMarch.march", "CoreMarch._march_plans", "CoreMarch._core_march")
# A stack of the writer's thread waiting for a task is idle, not the host's work.
WRITER = "_Writer._work"
IDLE_LEAVES = ("Queue.get", "Condition.wait", "Thread.join", "Event.wait")


def _frames(stack: str) -> list[str]:
    """A collapsed stack's function names, root first."""
    return [frame.split(" (")[0].strip() for frame in stack.split(";")]


def part_of(stack: str) -> str:
    """The part of the run a sampled stack belongs to."""
    names = _frames(stack)
    leaf = names[-1]
    if "supervise" in names or "_attempts" in names:
        # The runner's own process (prompt 107): its lock, then its wait for the
        # child that runs the scenario.
        if "Popen.wait" in names or "Popen._wait" in names or "_try_wait" in leaf:
            return "runner process: waiting for its child"
        return "runner process: its own work"
    if WRITER in names:
        if leaf in IDLE_LEAVES or leaf == WRITER:
            return "writer thread: idle"
        for part, frames in MARCH_PARTS:
            if any(f in names for f in frames):
                return f"writer thread: {part}"
        return "writer thread: other"
    if "CoreSolver.solve_steady" in names:
        if leaf == "CoreSolver.solve_steady":
            return "flow solve: in the core"
        return "flow solve: the host's Python around it"
    if any(f in names for f in MARCH_FRAMES):
        if leaf in MARCH_FRAMES:
            return "march: in the core's march call"
        if leaf in ("Thread.join", "_Writer.close") or "_Writer.close" in names:
            return "march: waiting for the writer"
        if "_Writer.submit" in names:
            return "march: waiting for the writer"
        for part, frames in MARCH_PARTS:
            if any(f in names for f in frames):
                return f"march: {part}"
        return "march: per row, other"
    if "_Run.flow_states" in names:
        return "flow solve: set-up and its record"
    if "_run_state" in names:
        return "start-up: the device and the march built"
    if "_Run.plans" in names:
        return "start-up: the plans"
    if "summary" in names or "transient_summary" in names:
        return "end: the summary"
    if "run" in names and "main" in names:
        return "run: other (the first frame, the end records)"
    return "start-up: imports and loading"


def profile_parts(path: Path) -> dict:
    """A profile's samples by part, as seconds of its wall (samples over the rate)."""
    counts: collections.Counter[str] = collections.Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        stack, _, n = line.rpartition(" ")
        if stack:
            counts[part_of(stack)] += int(n)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {
        "wall_seconds": meta["wall_seconds"],
        "exit": meta["exit"],
        "samples": sum(counts.values()),
        "parts": {k: v / PROFILE_RATE for k, v in sorted(counts.items())},
    }


# ---------------------------------------------------------------------------
# Prediction (a): the runs from each tree


SIDES = ("core", "cuda")
SCENARIOS = tuple(probe102.SCENARIOS)
RESTART = probe102.RESTART
MARCH_STOP = probe102.MARCH_STOP
# A run in the tree's own code, stopped: after step MARCH_STOP, or at the first
# steady checkpoint (prompt 102's and 105's restarts), in a process of its own
# whose ``src`` is the tree's.
STOPPED = HERE / "stopped107.py"


def config_path(side: str, name: str) -> Path:
    """A run's scenario file."""
    return CONFIGS / side / f"{name}.yaml"


def runs_dir(tree: str, side: str) -> tuple[Path, Path]:
    """Where a tree's runs are written (Linux) and copied (the checkout)."""
    return LINUX / "runs" / tree / side, RESULTS / "runs" / tree / side


def finish(path: Path, copy_to: Path, name: str, record: dict) -> None:
    """Copy the run file and its checkpoint into the records, with the run's record."""
    copy_to.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            shutil.copy2(p, copy_to / p.name)
    tree = record.get("tree")
    if tree in TREES:
        # The run's own _cfdcore (``environment`` names the probe's process's).
        record = {**record, "run_pythonpath": tree_env(tree).get("PYTHONPATH")}
    (copy_to / f"{name}.json").write_text(
        json.dumps({**record, **probe102.environment()}, indent=1) + "\n",
        encoding="utf-8",
    )


def run_side(tree: str, side: str, name: str) -> None:
    """One scenario from rest through the tree's script, on one side."""
    linux, copy_to = runs_dir(tree, side)
    path = linux / f"{name}.h5"
    probe102.fresh(path)
    record = run_script(
        tree,
        [str(config_path(side, name)), "--out", str(path)],
        copy_to / f"{name}.log",
    )
    finish(path, copy_to, name, {"tree": tree, "side": side, "name": name, **record})
    print(tree, side, name, "exit", record["exit"], f"{record['wall_seconds']:.1f} s")


def stopped(tree: str, mode: str, path: Path, log: Path) -> dict:
    """The cadenced door leak in TREE's code, stopped as MODE says (``stopped107.py``)."""
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            [
                str(PYTHON),
                "-u",
                str(STOPPED),
                str(TREES[tree]),
                mode,
                str(config_path("cuda", RESTART)),
                str(path),
                str(MARCH_STOP),
            ],
            cwd=TREES[tree],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=tree_env(tree),
            check=False,
        )
    text = log.read_text(encoding="utf-8")
    return {"exit": done.returncode, "stopped": text.strip().splitlines()[-1:]}


def restart(tree: str) -> None:
    """The cadenced door leak under cuda: whole, stopped and restarted in the march."""
    linux, copy_to = runs_dir(tree, "restart")
    whole = linux / f"{RESTART}.h5"
    probe102.fresh(whole)
    record = run_script(
        tree,
        [str(config_path("cuda", RESTART)), "--out", str(whole)],
        copy_to / f"{RESTART}.log",
    )
    finish(whole, copy_to, RESTART, {"tree": tree, **record})
    cut = linux / f"{RESTART}_restart.h5"
    probe102.fresh(cut)
    copy_to.mkdir(parents=True, exist_ok=True)
    stop = stopped(tree, "march", cut, copy_to / f"{RESTART}_stop.log")
    from src.io_manager import RunFile

    checkpoint = int(RunFile(cut).read_checkpoint().step)
    again = run_script(
        tree,
        [str(config_path("cuda", RESTART)), "--restart", str(cut)],
        copy_to / f"{RESTART}_restart.log",
    )
    finish(
        cut,
        copy_to,
        f"{RESTART}_restart",
        {"tree": tree, "stop": stop, "checkpoint_step": checkpoint, **again},
    )
    print(tree, "restart exit", again["exit"], "from step", checkpoint)


def restart_steady(tree: str) -> None:
    """The cadenced door leak under cuda stopped at its first steady checkpoint, restarted."""
    linux, copy_to = runs_dir(tree, "restart_steady")
    cut = linux / f"{RESTART}_steady.h5"
    probe102.fresh(cut)
    copy_to.mkdir(parents=True, exist_ok=True)
    stop = stopped(tree, "steady", cut, copy_to / f"{RESTART}_steady_stop.log")
    again = run_script(
        tree,
        [str(config_path("cuda", RESTART)), "--restart", str(cut)],
        copy_to / f"{RESTART}_steady.log",
    )
    finish(cut, copy_to, f"{RESTART}_steady", {"tree": tree, "stop": stop, **again})
    print(tree, "steady restart exit", again["exit"])


def jobs(tree: str) -> list[tuple[list[str], Path, str]]:
    """A tree's runs as (probe arguments, the record that marks it done, its lane).

    The lane is ``device`` for a cuda run (one at a time, alone on the device:
    CLAUDE.md's rule for a run whose record matters), ``large`` for a core run on
    320x120 (at most two at once) and ``small`` for the rest.
    """
    out: list[tuple[list[str], Path, str]] = []
    for name in SCENARIOS:
        for side in SIDES:
            lane = (
                "device" if side == "cuda" else ("large" if "320" in name else "small")
            )
            out.append(
                (
                    ["run", tree, side, name],
                    runs_dir(tree, side)[1] / f"{name}.json",
                    lane,
                )
            )
    out.append(
        (
            ["restart", tree],
            runs_dir(tree, "restart")[1] / f"{RESTART}_restart.json",
            "device",
        )
    )
    out.append(
        (
            ["restart-steady", tree],
            runs_dir(tree, "restart_steady")[1] / f"{RESTART}_steady.json",
            "device",
        )
    )
    out.sort(key=lambda job: job[2] != "large")
    return out


def queue(trees: list[str], processes: int) -> int:
    """Every run not done: at most PROCESSES at once, two core runs on 320x120, one cuda."""
    processes = min(processes, probe102.MAX_PROCESSES)
    waiting = [job for tree in trees for job in jobs(tree) if not job[1].exists()]
    running: dict[str, tuple[subprocess.Popen, str]] = {}
    failed: list[str] = []
    limits = {"device": 1, "large": probe102.MAX_LARGE}
    log_line(f"queue: {len(waiting)} runs to do")
    while waiting or running:
        for job in list(waiting):
            if len(running) >= processes:
                break
            args, _, lane = job
            if (
                lane in limits
                and sum(1 for _, held in running.values() if held == lane)
                >= limits[lane]
            ):
                continue
            waiting.remove(job)
            name = "_".join(args)
            logs = RESULTS / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{name}.out").open("w") as out:
                proc = subprocess.Popen(
                    [str(PYTHON), "-u", str(Path(__file__)), *args],
                    cwd=ROOT,
                    env=os.environ.copy(),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            running[name] = (proc, lane)
            log_line(f"start {name} pid {proc.pid}")
        time.sleep(probe102.POLL_SECONDS)
        for name, (proc, _) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[name]
            if code != 0:
                failed.append(name)
            log_line(f"{'done' if code == 0 else 'failed'} {name} exit {code}")
    log_line(f"queue empty; failed: {failed if failed else 'none'}")
    return 1 if failed else 0


def log_line(text: str) -> None:
    """One dated line to the queue's log and to stdout."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "queue.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def compared_files() -> list[tuple[str, Path, Path]]:
    """Every (label, after's file, before's file) prediction (a) compares."""
    out = []
    for side in SIDES:
        for name in SCENARIOS:
            out.append(
                (
                    f"{side}/{name}",
                    runs_dir("after", side)[1] / f"{name}.h5",
                    runs_dir("before", side)[1] / f"{name}.h5",
                )
            )
    for folder, stem in (
        ("restart", RESTART),
        ("restart", f"{RESTART}_restart"),
        ("restart_steady", f"{RESTART}_steady"),
    ):
        out.append(
            (
                f"{folder}/{stem}",
                runs_dir("after", folder)[1] / f"{stem}.h5",
                runs_dir("before", folder)[1] / f"{stem}.h5",
            )
        )
    return out


def compare() -> None:
    """Prediction (a): every after file against its before file, byte for byte."""
    import compare_runs

    rows = []
    for label, after, before in compared_files():
        d = compare_runs.file_differences(after, before)
        row = {
            "file": label,
            "datasets": len(compare_runs._file_records(after)[0]),
            "only after": list(d.only_first),
            "only before": list(d.only_second),
            "differing datasets": list(d.datasets),
            "differing attributes": list(d.attributes),
            "allowed attributes": list(d.allowed),
            "measured attributes differing": d.measured,
            "holds": bool(d.equal and not d.allowed),
        }
        row["first differences"] = [
            probe102.first_difference(after, before, name) for name in d.datasets
        ]
        rows.append(row)
        print(label, "holds" if row["holds"] else "DIFFERS", d.datasets, d.attributes)
    (RESULTS / "compare.json").write_text(
        json.dumps({"commit": probe102.commit(), "files": rows}, indent=1) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Prediction (c): the walls, and (b): the traces


def _windows_clock_run(tree: str, args: list[str], log: Path) -> dict:
    """A run through TREE's script timed on Windows' clock and on perf_counter."""
    import wall106b

    log.parent.mkdir(parents=True, exist_ok=True)
    with wall106b.ClockSteps() as steps, log.open("w", encoding="utf-8") as sink:
        before = wall106b.windows_ticks()
        start = time.time()
        started = time.perf_counter()
        done = subprocess.run(
            [str(PYTHON), "-u", str(tree_script(tree)), *args],
            cwd=TREES[tree],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=tree_env(tree),
            check=False,
        )
        wall = time.perf_counter() - started
        end = time.time()
        after = wall106b.windows_ticks()
    return {
        "exit": done.returncode,
        "windows_wall_seconds": (after["ticks"] - before["ticks"]) / 1e7,
        "windows_bracket_seconds": (before["call"][1] - before["call"][0])
        + (after["call"][1] - after["call"][0]),
        "perf_counter_wall_seconds": wall,
        "time_wall_seconds": end - start,
        "clock_steps": steps.steps,
        "window": [start, end],
    }


def _alone() -> dict:
    """The machine's state, waiting while another program is on the device."""
    state = machine_state()
    while state["device_users"]:
        print("waiting: the device has users", state["device_users"], flush=True)
        time.sleep(30.0)
        state = machine_state()
    return state


def walls() -> None:
    """Prediction (c): the dust releases from each tree, alternated, alone, clocked."""
    import probe90
    import probe105

    probe105.LINUX = LINUX
    order = []
    for grid, rounds in WALL_ROUNDS.items():
        for k in range(rounds):
            order += [(grid, "before", k + 1), (grid, "after", k + 1)]
    record: dict = {"windows_before": probe90.windows_load(), "runs": []}
    samples: list[dict] = []
    with probe105.sampled_clocks(samples):
        for grid, tree, k in order:
            name = DUST[grid]
            state = _alone()
            out = LINUX / "walls" / tree / f"{name}_{k}.h5"
            probe102.fresh(out)
            held = probe105.hold_busy()
            row = _windows_clock_run(
                tree,
                [str(config_path("cuda", name)), "--out", str(out)],
                RESULTS / "walls" / f"{tree}_{name}_{k}.log",
            )
            row.update({"grid": grid, "tree": tree, "round": k, "held_seconds": held})
            row["state_before"] = state
            copy_to = RESULTS / "walls" / "files" / tree
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, copy_to / out.name)
            record["runs"].append(row)
            print(
                grid,
                tree,
                k,
                row["exit"],
                f"windows {row['windows_wall_seconds']:.2f}",
                f"perf {row['perf_counter_wall_seconds']:.2f}",
                flush=True,
            )
    record["windows_after"] = probe90.windows_load()
    probe105.attach_clocks(record, samples)
    record["environment"] = probe102.environment()
    record["builds"] = {tree: str(BUILDS[tree]) for tree in TREES}
    (RESULTS / "walls.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", RESULTS / "walls.json")


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Overlapping spans merged, in order."""
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _clip(spans: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    return [(max(a, lo), min(b, hi)) for a, b in spans if b > lo and a < hi]


def _length(spans: list[tuple[int, int]]) -> int:
    return sum(b - a for a, b in spans)


def _intersect(x: list[tuple[int, int]], y: list[tuple[int, int]]) -> int:
    total, i, j = 0, 0, 0
    while i < len(x) and j < len(y):
        lo, hi = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        total += max(0, hi - lo)
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total


def process_account(path: Path) -> dict:
    """The division of the device's process, from its first CUDA call to its last.

    A reading of prediction (b) chosen after the runs, not the committed one
    (that is tables106 T8's, over the whole report): the host's own work in the
    process that opens the device (after the change the runner's child; before
    it the one process). The window starts at the process's first CUDA runtime
    call and ends at its last, so the imports before the first call and the
    summary after the last are outside it in both trees alike. Inside it: the device busy (its
    graphs, its kernels outside graphs, its copies), the process's waits (the
    calls of ``account106.WAITS`` on any of its threads), and the rest of the
    window, the host's own work.
    """
    import sqlite3

    import account106

    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
    calls = db.execute(
        "SELECT globalTid, nameId, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ).fetchall()
    by_pid: dict[int, list[tuple[int, int, int]]] = {}
    for tid, name, a, b in calls:
        by_pid.setdefault((tid >> 24) & 0xFFFFFF, []).append((name, a, b))
    tables = {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    device: list[tuple[int, int]] = []
    for table in (
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        if table in tables:
            device += db.execute(f"SELECT start, end FROM {table}").fetchall()
    device = _union(device)
    out = {}
    for pid, rows in by_pid.items():
        lo, hi = min(a for _, a, _ in rows), max(b for _, _, b in rows)
        waits = _union(
            [(a, b) for n, a, b in rows if names[n].split("_v")[0] in account106.WAITS]
        )
        busy = _clip(device, lo, hi)
        not_waiting = []
        cursor = lo
        for a, b in waits:
            if a > cursor:
                not_waiting.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < hi:
            not_waiting.append((cursor, hi))
        out[str(pid)] = {
            "calls": len(rows),
            "window_seconds": (hi - lo) / 1e9,
            "device_busy_seconds": _length(busy) / 1e9,
            "host_waiting_seconds": _length(waits) / 1e9,
            "host_own_seconds": (hi - lo - _length(waits)) / 1e9,
            "device_idle_while_host_works_seconds": (
                _length(not_waiting) - _intersect(busy, not_waiting)
            )
            / 1e9,
        }
    return out


def traces() -> None:
    """Prediction (b): the 320x120 dust release from each tree under nsys, graphs whole."""
    import account106
    import probe90
    import probe105

    probe105.LINUX = LINUX
    record: dict = {"windows_before": probe90.windows_load(), "runs": {}}
    samples: list[dict] = []
    out_dir = LINUX / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    with probe105.sampled_clocks(samples):
        for tree in ("before", "after"):
            state = _alone()
            out = out_dir / tree / "dust320.h5"
            probe102.fresh(out)
            held = probe105.hold_busy()
            report = out_dir / f"{tree}_graph"
            command = [
                NSYS,
                "profile",
                "--trace=cuda",
                "--cuda-graph-trace=graph",
                "--sample=none",
                "--cpuctxsw=none",
                "--cuda-flush-interval=1000",
                "--force-overwrite=true",
                "-o",
                str(report),
                str(PYTHON),
                "-u",
                str(tree_script(tree)),
                str(config_path("cuda", "dust320")),
                "--out",
                str(out),
            ]
            log = RESULTS / "traces" / f"{tree}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            start = time.time()
            started = time.perf_counter()
            with log.open("w", encoding="utf-8") as sink:
                done = subprocess.run(
                    command,
                    cwd=TREES[tree],
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env=tree_env(tree),
                    check=False,
                )
            record["runs"][tree] = {
                "exit": done.returncode,
                "wall_seconds": time.perf_counter() - started,
                "window": [start, time.time()],
                "held_seconds": held,
                "state_before": state,
            }
            copy_to = RESULTS / "traces" / "files" / tree
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, copy_to / out.name)
            print(tree, done.returncode, flush=True)
    record["windows_after"] = probe90.windows_load()
    probe105.attach_clocks(record, samples)
    for tree in ("before", "after"):
        rep = out_dir / f"{tree}_graph.nsys-rep"
        db = rep.with_suffix(".sqlite")
        subprocess.run(
            [
                NSYS,
                "export",
                "--type=sqlite",
                "--force-overwrite=true",
                "-o",
                str(db),
                str(rep),
            ],
            check=True,
        )
        record["runs"][tree]["account"] = account106._graph_account(db)
        record["runs"][tree]["process_account"] = process_account(db)
    record["environment"] = probe102.environment()
    (RESULTS / "traces.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", RESULTS / "traces.json")


# ---------------------------------------------------------------------------
# Prediction (d): the injected 719


def injected() -> None:
    """The cadenced door leak under cuda, the device's error injected, resumed (d)."""
    import compare_runs

    out_dir = LINUX / "injected"
    out = out_dir / f"{RESTART}_resumed.h5"
    probe102.fresh(out)
    env = tree_env("after")
    env["CFD_TEST_DEVICE_FAULT"] = str(INJECT_STEP)
    log = RESULTS / "injected" / f"{RESTART}_resumed.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            [
                str(PYTHON),
                "-u",
                str(tree_script("after")),
                str(config_path("cuda", RESTART)),
                "--out",
                str(out),
            ],
            cwd=TREES["after"],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    wall = time.perf_counter() - started
    copy_to = RESULTS / "injected"
    shutil.copy2(out, copy_to / out.name)
    from src.io_manager import RunFile

    record: dict = {
        "exit": done.returncode,
        "wall_seconds": wall,
        "inject_step": INJECT_STEP,
        "resumes": RunFile(out).read_device_resumes(),
        "log_lines": [
            line
            for line in log.read_text(encoding="utf-8").splitlines()
            if "device" in line or "restarted from" in line or "FAULT" in line
        ],
    }
    for tree in ("after", "before"):
        whole = runs_dir(tree, "restart")[1] / f"{RESTART}.h5"
        d = compare_runs.file_differences(whole, out)
        record[f"against {tree}'s uninterrupted"] = {
            "only whole": list(d.only_first),
            "only resumed": list(d.only_second),
            "differing datasets": list(d.datasets),
            "differing attributes": list(d.attributes),
            "allowed attributes": list(d.allowed),
            "holds": bool(d.equal and d.allowed == ("config@device_resumes",)),
        }
    record["environment"] = probe102.environment()
    (RESULTS / "injected.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("injected exit", done.returncode, record["resumes"])


# ---------------------------------------------------------------------------
# The suites


# The JUnit records the suites wrote, by the name T8 gives them.
SUITES = {
    "CTest, the CUDA build (every label)": "ctest.xml",
    "CTest, label cuda": "ctest_cuda.xml",
    "the device's parity modules (tests/test_core_cuda_*.py)": "cuda_parity.xml",
    "the Linux suite (tests/, the core built)": "linux.xml",
    "the Windows suite (tests/)": "windows.xml",
}


def suites() -> None:
    """Each suite's counts from its JUnit record in ``results/builder107/suites/``."""
    import xml.etree.ElementTree as ET

    out = {}
    for label, name in SUITES.items():
        path = RESULTS / "suites" / name
        if not path.exists():
            continue
        root = ET.parse(path).getroot()
        found = [root] if root.tag == "testsuite" else root.findall("testsuite")
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        for suite in found:
            for key in counts:
                counts[key] += int(suite.get(key, 0) or 0)
        commit_file = path.with_suffix(".commit")
        counts["commit"] = (
            commit_file.read_text(encoding="utf-8").strip()
            if commit_file.exists()
            else "?"
        )
        out[label] = counts
    (RESULTS / "suites.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> int:
    """Dispatch the subcommands of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("state")
    p = sub.add_parser("profile")
    p.add_argument("tree", choices=sorted(TREES))
    p.add_argument("backend", choices=SIDES)
    p.add_argument("--grid", default="320x120", choices=sorted(DUST))
    p.add_argument("--label", default="session", choices=("first", "session"))
    p = sub.add_parser("run")
    p.add_argument("tree", choices=sorted(TREES))
    p.add_argument("side", choices=SIDES)
    p.add_argument("name", choices=SCENARIOS)
    for name in ("restart", "restart-steady"):
        sub.add_parser(name).add_argument("tree", choices=sorted(TREES))
    p = sub.add_parser("queue")
    p.add_argument("trees", nargs="+", choices=sorted(TREES))
    p.add_argument("--processes", type=int, default=probe102.MAX_PROCESSES)
    for name in ("compare", "walls", "traces", "injected", "suites"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    if args.command == "state":
        state()
    elif args.command == "profile":
        profile(args.tree, args.backend, args.grid, args.label)
    elif args.command == "run":
        run_side(args.tree, args.side, args.name)
    elif args.command == "restart":
        restart(args.tree)
    elif args.command == "restart-steady":
        restart_steady(args.tree)
    elif args.command == "queue":
        return queue(args.trees, args.processes)
    else:
        {
            "compare": compare,
            "walls": walls,
            "traces": traces,
            "injected": injected,
            "suites": suites,
        }[args.command]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
