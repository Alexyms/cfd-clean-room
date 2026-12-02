"""Prompt 102's probe: whole scenario runs with the march on the device, and its time.

    python docs/reports/probe102/probe102.py configs
    python docs/reports/probe102/probe102.py run <side> <name>
    python docs/reports/probe102/probe102.py restart
    python docs/reports/probe102/probe102.py queue [--processes N]
    python docs/reports/probe102/probe102.py compare
    python docs/reports/probe102/probe102.py timing <process>
    python docs/reports/probe102/probe102.py parts

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off (``results/builder102/py.sh``), with
``_cfdcore`` built by ``CFD_CORE_CUDA=ON bash scripts/build_core.sh`` and
installed in that environment. Every run file is written on the Linux file
system (``~/scratch102/runs/``) and copied into ``results/builder102/runs/<side>/``
when it ends (ADR-017 A), with the script's output and a record of the run.

- ``configs``: each run's scenario file under ``results/builder102/configs/<side>/``:
  the five product scenarios on 80x30 (prompt 99's ``core`` files) and on
  320x120 (prompt 97's ``core`` files), each under ``core`` and, the same but for
  ``solver.backend``, under ``cuda``; and the door leak on 80x30 under ``cuda``
  checkpointing every 1,000 steps, for the restart.
- ``run``: one scenario from rest through ``scripts/run_scenario.py``.
- ``restart``: the cadenced door leak under ``cuda`` uninterrupted through the
  script; then again in this process, stopped by an exception from ``on_step``
  after step 1,500, and restarted from its checkpoint (step 1,000) through the
  script (prediction b).
- ``queue``: every run not yet made, at most three processes at once and at most
  two of them on 320x120 (the prompt's limits).
- ``compare``: predictions (a) to (c) read from the run files, into
  ``results/builder102/compare.json``.
- ``timing``: prediction (d): the march's window, ``core`` against ``cuda`` in
  one process, the device held busy first, the ways in rounds with their order
  rotated, on 80x30, 160x60 and 320x120's dust release; and on 160x60 and 320x120
  the march's calls alone (``direct``): the CPU core's, the device's in each shape
  of its graph and the classes stepped by prompt 101's per-class graphs (the
  shapes' savings). One process a call; ``results/builder102/timing.sh`` runs
  three, each after twenty seconds of idle.
- ``parts``: the window on 320x120 under ``nsys``, the device's time by part (the
  class steps, the observation, the chunk's copy), into ``parts.json``.
"""

import argparse
import dataclasses
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import h5py  # noqa: E402 -- the thread variables are set first
import numpy as np  # noqa: E402 -- the thread variables are set first
import yaml  # noqa: E402 -- the thread variables are set first

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe90"))

import probe90  # noqa: E402 -- follows sys.path.insert

from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path.insert

# PROBE102_RESULTS and PROBE102_RUNS name another directory of records and of run
# files (round 1 of prompt 102 reruns the `cuda` runs into its own); the
# defaults are prompt 102's.
RESULTS = Path(os.environ.get("PROBE102_RESULTS", ROOT / "results" / "builder102"))
CONFIGS = RESULTS / "configs"
RUNS = RESULTS / "runs"
LINUX_RUNS = Path(os.environ.get("PROBE102_RUNS", Path.home() / "scratch102" / "runs"))
B97 = ROOT / "results" / "builder97"
B99 = ROOT / "results" / "builder99"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
SCRIPT = ROOT / "scripts" / "run_scenario.py"
SIDES = ("core", "cuda")
# The five product scenarios on each grid: the run's name and its source file.
SCENARIOS = {
    "clean80": B99 / "configs" / "core" / "clean80.yaml",
    "door80": B99 / "configs" / "core" / "door80.yaml",
    "dust80": B99 / "configs" / "core" / "dust80.yaml",
    "breach80": B99 / "configs" / "core" / "breach80.yaml",
    "seal80": B99 / "configs" / "core" / "seal80.yaml",
    "clean320": B97 / "configs" / "core" / "clean_320x120.yaml",
    "door320": B97 / "configs" / "core" / "door_320x120.yaml",
    "dust320": B97 / "configs" / "core" / "dust_320x120.yaml",
    "breach320": B97 / "configs" / "core" / "breach_320x120.yaml",
    "seal320": B97 / "configs" / "core" / "seal_320x120.yaml",
}
# The restart: the door leak under cuda, checkpointing every CADENCE steps,
# stopped after MARCH_STOP and restarted from the checkpoint before it.
RESTART = "door80_c1000"
CADENCE = 1000
MARCH_STOP = 1500
MAX_PROCESSES = 3
MAX_LARGE = 2
POLL_SECONDS = 5.0
# What a run measures and does not compute, left out of every comparison:
# /config's provenance and a flow state's timings.
PROVENANCE_ATTRS = ("commit", "started", "machine", "concurrent")
TIMING_ATTRS = ("wall_seconds",)
# What a cuda run's file may hold apart from its core run's (prediction a): the
# stored configuration (its solver.backend), the stage list and the hashes.
ALLOWED_DATASETS = ["config/yaml"]
ALLOWED_ATTRIBUTES = ["config@device_stages", "config@restart_sha256", "config@sha256"]
# The march's window (prediction d): from the frame at or before WINDOW_FROM_T
# (just before the release at 10 s), WINDOW_STEPS steps across the onset.
WINDOW_FROM_T = 9.8
WINDOW_STEPS = {"80x30": 600, "160x60": 400, "320x120": 300}
# The stored runs the windows start from: this probe's core runs, read from the
# Linux file system where the queue wrote them, and prompt 97's 160x60 run.
WINDOW_RUNS = {
    "80x30": ("dust80", LINUX_RUNS / "core" / "dust80.h5"),
    "160x60": ("dust160", B97 / "runs" / "core" / "dust_160x60.h5"),
    "320x120": ("dust320", LINUX_RUNS / "core" / "dust320.h5"),
}
# Each grid's stored frames, read once a process.
_FRAMES: dict[str, object] = {}
ROUNDS = 5
# The device held busy at least this long before a timing (ADR-018 F).
BUSY_SECONDS = 2.0
# And at least this long right before each timed call of the device: the first
# record (results/builder102/timing_first/, the report's T5a) held it busy only
# at each grid's start, and a device window timed right after the CPU core's
# window, through which the device idled, ran markedly slower.
HOLD_SECONDS = 1.0


# ---------------------------------------------------------------------------
# The files


def config_path(side: str, name: str) -> Path:
    """A run's scenario file."""
    return CONFIGS / side / f"{name}.yaml"


def _write(path: Path, raw: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def write_configs() -> None:
    """Every run's scenario file, each loaded once to refuse an invalid one now."""
    for name, source in SCENARIOS.items():
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        assert raw["solver"]["backend"] == "core", source
        _write(config_path("core", name), raw)
        raw["solver"]["backend"] = "cuda"
        _write(config_path("cuda", name), raw)
    raw = yaml.safe_load(SCENARIOS["door80"].read_text(encoding="utf-8"))
    raw["solver"]["backend"] = "cuda"
    raw["solver"]["checkpoint_interval"] = CADENCE
    _write(config_path("cuda", RESTART), raw)
    # The 160x60 window's file: prompt 97's, whose stored run gives the frame.
    for side in SIDES:
        raw = yaml.safe_load(
            (B97 / "configs" / "core" / "dust_160x60.yaml").read_text(encoding="utf-8")
        )
        raw["solver"]["backend"] = side
        _write(config_path(side, "dust160"), raw)
    for path in sorted(CONFIGS.rglob("*.yaml")):
        SimConfig(path)
        print("checked", path.relative_to(ROOT))


def commit() -> str:
    """HEAD's hash read from the checkout's files (git runs on Windows only)."""
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = ROOT / ".git" / head[5:]
    if ref.exists():
        return ref.read_text().strip()
    for line in (ROOT / ".git" / "packed-refs").read_text().splitlines():
        if line.endswith(head[5:]):
            return line.split()[0]
    return "unknown"


def environment() -> dict:
    """What a record says of its environment, the device included."""
    import _cfdcore
    from threadpoolctl import threadpool_info

    return {
        "commit": commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "blas": [
            {k: d.get(k) for k in ("internal_api", "num_threads", "version")}
            for d in threadpool_info()
        ],
        "cfdcore": _cfdcore.__file__,
        "device": dict(_cfdcore.cuda_device()),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }


def paths(side: str, name: str) -> tuple[Path, Path]:
    """The run file on the Linux file system and its copy's directory."""
    return LINUX_RUNS / side / f"{name}.h5", RUNS / side


def fresh(path: Path) -> None:
    """Remove a run file and its checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            p.unlink()


def finish(path: Path, copy_to: Path, name: str, record: dict) -> None:
    """Copy the run file and its checkpoint into the checkout, with the run's record."""
    copy_to.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            shutil.copy2(p, copy_to / p.name)
    (copy_to / f"{name}.json").write_text(
        json.dumps({**record, **environment()}, indent=1) + "\n", encoding="utf-8"
    )


def script(args: list[str], log: Path) -> tuple[int, float]:
    """``scripts/run_scenario.py`` in its own process, its output to LOG."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            [str(PYTHON), "-u", str(SCRIPT), *args],
            cwd=ROOT,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            check=False,
        )
    return done.returncode, time.perf_counter() - started


# ---------------------------------------------------------------------------
# The runs


def run_side(side: str, name: str) -> None:
    """One scenario from rest through the script, on one side."""
    path, copy_to = paths(side, name)
    fresh(path)
    log = copy_to / f"{name}.log"
    code, wall = script([str(config_path(side, name)), "--out", str(path)], log)
    finish(
        path,
        copy_to,
        name,
        {"name": name, "side": side, "exit": code, "wall_seconds": wall},
    )
    print(name, side, "exit", code, f"{wall:.1f} s")


class StopError(RuntimeError):
    """The crash the march's restart continues from."""


def restart() -> None:
    """The cadenced door leak under cuda uninterrupted, then stopped and restarted (b)."""
    from src.time_integration import Provenance, run

    folder = "restart"
    config = config_path("cuda", RESTART)
    whole, copy_to = paths(folder, RESTART)
    fresh(whole)
    code, wall = script([str(config), "--out", str(whole)], copy_to / f"{RESTART}.log")
    finish(whole, copy_to, RESTART, {"exit": code, "wall_seconds": wall})
    cut, _ = paths(folder, f"{RESTART}_restart")
    fresh(cut)

    def stop(step: object) -> None:
        if step.step == MARCH_STOP:
            raise StopError(f"stopped after step {MARCH_STOP}")

    try:
        run(SimConfig(config), cut, on_step=stop, provenance=Provenance.here(commit()))
    except StopError as stopped:
        print(stopped)
    else:
        raise SystemExit("the run was not stopped")
    checkpoint = int(RunFile(cut).read_checkpoint().step)
    log = copy_to / f"{RESTART}_restart.log"
    code, wall = script([str(config), "--restart", str(cut)], log)
    record = {
        "exit": code,
        "wall_seconds": wall,
        "stopped_after": MARCH_STOP,
        "checkpoint_step": checkpoint,
    }
    finish(cut, copy_to, f"{RESTART}_restart", record)
    print("restart exit", code, "from step", checkpoint)


def jobs() -> list[tuple[list[str], Path, bool]]:
    """Every run as (probe arguments, the record that marks it done, whether 320x120)."""
    out: list[tuple[list[str], Path, bool]] = []
    for name in SCENARIOS:
        for side in SIDES:
            out.append(
                (["run", side, name], RUNS / side / f"{name}.json", "320" in name)
            )
    out.append((["restart"], RUNS / "restart" / f"{RESTART}_restart.json", False))
    # The 320x120 runs first, so that the two lanes of them run beside the rest.
    out.sort(key=lambda job: not job[2])
    return out


def log_line(text: str) -> None:
    """One dated line to the queue's log and to stdout."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "queue.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def queue(processes: int = MAX_PROCESSES) -> int:
    """Every run not done: at most PROCESSES at once and at most MAX_LARGE on 320x120."""
    processes = min(processes, MAX_PROCESSES)
    waiting = [job for job in jobs() if not job[1].exists()]
    running: dict[str, tuple[subprocess.Popen, bool]] = {}
    failed: list[str] = []
    log_line(f"queue at {commit()[:12]}: {len(waiting)} runs to do")
    while waiting or running:
        for job in list(waiting):
            if len(running) >= processes:
                break
            args, _, large = job
            if large and sum(1 for _, big in running.values() if big) >= MAX_LARGE:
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
            running[name] = (proc, large)
            log_line(f"start {name} pid {proc.pid}")
        time.sleep(POLL_SECONDS)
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


# ---------------------------------------------------------------------------
# The comparison


def records(path: Path) -> tuple[dict[str, tuple], dict[str, dict]]:
    """Every dataset's (dtype, shape, bytes) and every object's attributes, by path."""
    datasets: dict[str, tuple] = {}
    attrs: dict[str, dict] = {}

    def plain(value: object) -> object:
        if isinstance(value, np.ndarray) and value.dtype.kind in "OSU":
            return ("text", value.shape, tuple(str(x) for x in value.ravel()))
        if isinstance(value, np.ndarray):
            return (value.dtype.str, value.shape, value.tobytes())
        if isinstance(value, np.generic):
            return (value.dtype.str, value.tobytes())
        return value

    def visit(name: str, node: object) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            raw = value if isinstance(value, bytes) else np.asarray(value).tobytes()
            datasets[name] = (node.dtype.str, node.shape, raw)
        attrs[name] = {k: plain(v) for k, v in node.attrs.items()}

    with h5py.File(path, "r") as handle:
        attrs["/"] = {k: plain(v) for k, v in handle.attrs.items()}
        handle.visititems(visit)
    return datasets, attrs


def _measured(name: str, key: str) -> bool:
    """Whether attribute KEY of object NAME is one a run measures (left out)."""
    if name == "config" and key in PROVENANCE_ATTRS:
        return True
    return bool(
        name.startswith("flow/")
        and (key in TIMING_ATTRS or name.endswith("/stage_seconds"))
    )


def difference(new: Path, old: Path) -> dict:
    """What NEW holds that OLD does not, what OLD holds that NEW does not, and what differs."""
    (nd, na), (od, oa) = records(new), records(old)
    datasets = sorted(k for k in set(nd) & set(od) if nd[k] != od[k])
    attributes: list[str] = []
    measured: list[str] = []
    for name in sorted(set(na) | set(oa)):
        x, y = na.get(name, {}), oa.get(name, {})
        for key in sorted(set(x) | set(y)):
            if x.get(key, "<absent>") == y.get(key, "<absent>"):
                continue
            (measured if _measured(name, key) else attributes).append(f"{name}@{key}")
    return {
        "new": str(new.relative_to(ROOT)),
        "old": str(old.relative_to(ROOT)),
        "datasets": len(nd),
        "only new": sorted(set(nd) - set(od)),
        "only old": sorted(set(od) - set(nd)),
        "differing datasets": datasets,
        "differing attributes": attributes,
        "measured attributes differing": len(measured),
    }


def first_difference(new: Path, old: Path, name: str) -> dict:
    """Where two run files' dataset NAME first differ: the row and the cell."""
    with h5py.File(new, "r") as a, h5py.File(old, "r") as b:
        x, y = np.asarray(a[name][()]), np.asarray(b[name][()])
    if x.shape != y.shape or x.dtype != y.dtype:
        return {"dataset": name, "shapes": [list(x.shape), list(y.shape)]}
    # Each element's bytes, so that the sign of a zero and a NaN's payload count.
    raw_x = np.ascontiguousarray(x).reshape(x.size, 1).view(np.uint8)
    raw_y = np.ascontiguousarray(y).reshape(y.size, 1).view(np.uint8)
    rows = np.flatnonzero((raw_x != raw_y).any(axis=1))
    if rows.size == 0:
        return {"dataset": name, "differ": 0}
    at = np.unravel_index(int(rows[0]), x.shape)
    return {
        "dataset": name,
        "differ": int(rows.size),
        "first index": [int(i) for i in at],
        "values": [repr(x[at]), repr(y[at])],
    }


def sweeps_equal(a: Path, b: Path) -> dict:
    """Whether two run files' sweep counts and cap flags are equal bit for bit (c)."""
    x, y = RunFile(a).read_sweep_counts(), RunFile(b).read_sweep_counts()
    if x is None or y is None:
        return {"equal": False, "held": [x is not None, y is not None]}
    return {
        "equal": bool(
            x.steps.tobytes() == y.steps.tobytes()
            and x.sweeps.tobytes() == y.sweeps.tobytes()
            and x.capped.tobytes() == y.capped.tobytes()
        ),
        "steps": int(x.steps.size),
        "one row a step": bool(
            np.array_equal(x.steps, np.arange(1, x.steps.size + 1, dtype=x.steps.dtype))
        ),
        "classes": int(x.sweeps.shape[1]),
        "sweeps": int(x.sweeps.sum()),
        "capped": int(x.capped.sum()),
        "smallest": int(x.sweeps.min()),
        "largest": int(x.sweeps.max()),
        "steps whose classes' sweeps differ": int(
            (x.sweeps != x.sweeps[:, :1]).any(axis=1).sum()
        ),
    }


def yaml_difference(a: Path, b: Path) -> list[str]:
    """The keys whose values differ between two run files' stored configurations."""
    x = RunFile(a).read_config().mapping
    y = RunFile(b).read_config().mapping
    out: list[str] = []

    def walk(p: object, q: object, where: str) -> None:
        if isinstance(p, dict) and isinstance(q, dict):
            for key in sorted(set(p) | set(q), key=str):
                walk(p.get(key, "<absent>"), q.get(key, "<absent>"), f"{where}.{key}")
        elif p != q:
            out.append(f"{where.lstrip('.')}: {p!r} / {q!r}")

    walk(x, y, "")
    return out


def compare_all() -> None:
    """Predictions (a) to (c) from the run files, into compare.json."""
    out: dict = {
        "commit": commit(),
        "made": datetime.now().isoformat(timespec="seconds"),
    }
    pairs = []
    for name in SCENARIOS:
        cuda, core = RUNS / "cuda" / f"{name}.h5", RUNS / "core" / f"{name}.h5"
        d = difference(cuda, core)
        d["name"] = name
        d["configuration"] = yaml_difference(cuda, core)
        d["stages"] = [
            None if s is None else list(s)
            for s in (
                RunFile(cuda).read_config().device_stages,
                RunFile(core).read_config().device_stages,
            )
        ]
        d["sweeps"] = sweeps_equal(cuda, core)
        d["holds"] = bool(
            not d["only new"]
            and not d["only old"]
            and d["differing datasets"] == ALLOWED_DATASETS
            and d["differing attributes"] == ALLOWED_ATTRIBUTES
            and d["configuration"] == ["solver.backend: 'cuda' / 'core'"]
            and d["stages"] == [["march"], None]
        )
        d["first differences"] = [
            first_difference(cuda, core, name)
            for name in d["differing datasets"]
            if name not in ALLOWED_DATASETS
        ]
        pairs.append(d)
    out["a"] = pairs
    whole = RUNS / "restart" / f"{RESTART}.h5"
    cut = RUNS / "restart" / f"{RESTART}_restart.h5"
    b = difference(cut, whole)
    b["sweeps"] = sweeps_equal(cut, whole)
    b["checkpoint step"] = json.loads(
        (RUNS / "restart" / f"{RESTART}_restart.json").read_text()
    )["checkpoint_step"]
    b["holds"] = bool(
        not b["only new"]
        and not b["only old"]
        and not b["differing datasets"]
        and not b["differing attributes"]
        and b["sweeps"]["equal"]
    )
    out["b"] = b
    out["c"] = {p["name"]: p["sweeps"] for p in pairs}
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for p in pairs:
        print(p["name"], "holds" if p["holds"] else "FAILS", p["sweeps"]["equal"])
    print("restart", "holds" if b["holds"] else "FAILS")


# ---------------------------------------------------------------------------
# The timing (prediction d)


def window_state(grid: str, side: str, path: Path) -> tuple:
    """A CoreRun of the dust release on GRID under SIDE, its plans cut to the window.

    The flow states are the stored run's; the start is the stored run's last frame
    at or before WINDOW_FROM_T, with its fields and budgets, the trackers fresh.
    """
    from src import time_integration
    from src.time_integration import Provenance

    name, stored_path = WINDOW_RUNS[grid]
    config = SimConfig(config_path(side, name))
    fresh(path)
    run_file = RunFile(path)
    given = Provenance.here(commit(), 0)
    run_file.write_config(
        config.merged_mapping(),
        commit=given.commit,
        started=given.started,
        machine=given.machine,
        concurrent=given.concurrent,
        device_stages=time_integration.device_stages(config),
    )
    kind = type(
        "Readings", (time_integration.CoreRun,), {"monitor_reads_fields": False}
    )
    state = kind(config, run_file, None)
    stored = RunFile(stored_path)
    state.flow_states(stored, False)
    if grid not in _FRAMES:
        _FRAMES[grid] = stored.read_frames()
    frames = _FRAMES[grid]
    f = int(np.flatnonzero(frames.times <= WINDOW_FROM_T)[-1])
    t = float(frames.times[f])
    step = int(frames.steps[f])
    fields = {k: np.array(frames.fields[k][f]) for k in sorted(frames.fields)}
    for c in fields.values():
        c.flags.writeable = False
    budgets = list(frames.budgets[f])
    out, start, left = [], None, WINDOW_STEPS[grid]
    for plan in state.plans():
        if start is None:
            if not plan.t_start <= t < plan.t_end:
                continue
            i = round((t - plan.t_start) / plan.dt)
            if plan.time(i) != t:
                raise SystemExit("the window's frame is not on its plan's step")
            start = (0, i)
            take = min(plan.steps - i, left)
            out.append(
                dataclasses.replace(plan, steps=i + take, t_end=plan.time(i + take))
            )
        else:
            take = min(plan.steps, left)
            out.append(dataclasses.replace(plan, steps=take, t_end=plan.time(take)))
        left -= take
        if left == 0:
            break
    assert start is not None
    state.arrival.update(t, fields)
    return state, out, start, fields, budgets, step, t


def fresh_march(run: tuple, plan: object) -> object:
    """A window run's march restored to its start and handed PLAN's interval from step 0."""
    from src import core_backend

    state, _, _, fields, budgets, step, t = run
    core_backend.restore_march(
        state.core, fields, budgets, step, t, state.arrival, state.tracker
    )
    interval = state.intervals[plan.index]
    rates = state.manager.sources_at(interval.t_start)
    core_backend.set_interval(
        state.core,
        state.manager.conditions_for(interval),
        state.faces(plan.fingerprint),
        state.states[plan.fingerprint].nu_t,
        [rates[k] if rates[k].any() else None for k in range(state.n_classes)],
        plan,
        0,
    )
    return state.core


# Each grid's run that holds the device busy, made once a process.
_HOLD: dict[str, tuple] = {}


def hold_busy(grid: str) -> float:
    """The device held busy for HOLD_SECONDS by the window's last interval, marched again and again."""
    if grid not in _HOLD:
        _HOLD[grid] = window_state(
            grid, "cuda", LINUX_RUNS / "timing" / f"{grid}_hold.h5"
        )
    plan = _HOLD[grid][1][-1]
    started = time.perf_counter()
    while time.perf_counter() - started < HOLD_SECONDS:
        fresh_march(_HOLD[grid], plan).march(plan.steps)
    return time.perf_counter() - started


def timed_window(grid: str, side: str, shape: dict | None = None) -> dict:
    """One march of the window, its wall time and its end's digest.

    A device window is timed right after the device has been held busy (hold_busy).
    """
    state, plans, start, fields, budgets, step, t = window_state(
        grid, side, LINUX_RUNS / "timing" / f"{grid}_{side}.h5"
    )
    if shape is not None:
        state.core.shape = shape
    held = hold_busy(grid) if side == "cuda" else 0.0
    started = time.perf_counter()
    out = state.march(plans, start, fields, budgets, step, t)
    wall = time.perf_counter() - started
    end = np.stack([out[0][k] for k in sorted(out[0])])
    return {
        "grid": grid,
        "side": side,
        "shape": shape,
        "steps": out[2] - step,
        "calls": state.core_calls,
        "wall_s": wall,
        "end": probe90.digest(end),
        "nodes": state.core.nodes() if side == "cuda" else None,
        "recordings": state.core.recordings() if side == "cuda" else None,
        "held_s": held,
    }


def keep_busy(grid: str) -> float:
    """The device held busy by windows of the march for at least BUSY_SECONDS."""
    started = time.perf_counter()
    while time.perf_counter() - started < BUSY_SECONDS:
        timed_window(grid, "cuda")
    return time.perf_counter() - started


def direct(grid: str, process: int) -> dict:
    """The march's calls alone on GRID, each way measured alike (T6).

    The window's last interval, from the window's first frame, marched by direct
    calls of ``march(n)`` for its steps (no CoreRun, no row handed to the
    monitor), the host's wall clock around each call: the CPU core's
    ``March2``; the device's ``DeviceMarch2`` in each shape of its graph; and the
    same steps of each class stepped as prompt 101 steps a class, each class's
    graph its own chunk with one wait (``DeviceTransportSolver2.advance``), the
    classes one after another and no observation. ROUNDS rounds, the ways'
    order rotated, each device call timed right after the device has been held
    busy (hold_busy).

    The shapes include the two forms of the sums that lost (the leaves forming
    their terms, prompt 101's three kernels), which the module no longer has
    (removed after these records, ADR-018 C), so this function runs only at the
    commits before the removal. T6 keeps the measurements it made.
    """
    import _cfdcore

    from src import core_backend

    shapes = [
        {"outer_while": outer, "sums": sums}
        for outer in (True, False)
        for sums in ("terms_kernel", "in_leaves", "separate")
    ]
    runs = {}
    for side in SIDES:
        runs[side] = window_state(
            grid, side, LINUX_RUNS / "timing" / f"{grid}_{side}_d.h5"
        )
    plan = runs["cuda"][1][-1]
    n = plan.steps

    def fresh(side: str) -> object:
        return fresh_march(runs[side], plan)

    state, _, _, fields, budgets, _, _ = runs["cuda"]
    arguments = core_backend.march_arguments(
        state.config, state.mesh, state.cells, [0.0], None
    )
    keep = [
        "scheme",
        "dx_cell",
        "dy_cell",
        "dx_face",
        "dy_face",
        "cfl",
        "upwind",
        "max_sweeps",
        "tol",
        "limit",
        "share",
        "horizon",
        "schmidt",
        "settling",
        "diffusion",
        "surface_codes",
    ]
    solver = _cfdcore.DeviceTransportSolver2(**{k: arguments[k] for k in keep}, chunk=n)
    interval = state.intervals[plan.index]
    rates = state.manager.sources_at(interval.t_start)
    faces = state.faces(plan.fingerprint)
    solver.set_interval(
        [
            state.manager.conditions_for(interval).faces_for(k)
            for k in range(state.n_classes)
        ],
        faces.u,
        faces.v,
        None,
        state.states[plan.fingerprint].nu_t,
        [rates[k] if rates[k].any() else None for k in range(state.n_classes)],
    )
    solver.set_step(plan.dt)

    def apart() -> float:
        solver.restore_budgets([core_backend.terms_of(b) for b in budgets])
        for k in range(state.n_classes):
            solver.load(k, np.ascontiguousarray(fields[k]))
        started = time.perf_counter()
        for k in range(state.n_classes):
            solver.advance(k, n)
        return time.perf_counter() - started

    ways = ["core", *[json.dumps(s, sort_keys=True) for s in shapes], "apart"]
    rows = []
    for r in range(ROUNDS):
        for w in range(len(ways)):
            way = ways[(w + r + process) % len(ways)]
            held = hold_busy(grid) if way != "core" else 0.0
            if way == "apart":
                wall = apart()
                ends = None
            else:
                side = "core" if way == "core" else "cuda"
                core = fresh(side)
                if side == "cuda":
                    core.shape = json.loads(way)
                    # The interval's upload left the device idle: hold it again.
                    held += hold_busy(grid)
                started = time.perf_counter()
                result = core.march(n)
                wall = time.perf_counter() - started
                assert len(result["step"]) == n, (way, len(result["step"]))
                ends = probe90.digest(core.class_fields())
            rows.append(
                {"way": way, "round": r, "wall_s": wall, "end": ends, "held_s": held}
            )
        print(grid, "direct round", r, flush=True)
    nodes = {}
    core = fresh("cuda")
    for s in shapes:
        core.shape = s
        core.march(1)
        nodes[json.dumps(s, sort_keys=True)] = core.nodes()
    return {"grid": grid, "steps": n, "rows": rows, "nodes": nodes}


def timing(process: int) -> None:
    """The windows, core against cuda, and the direct calls, in one process (prediction d)."""
    import _cfdcore

    record: dict = {
        "process": process,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "windows_before": probe90.windows_load(),
        "calibration_before": probe90.calibration(),
        "busy": {},
        "rounds": [],
        "direct": [],
    }
    for grid in WINDOW_STEPS:
        record["busy"][grid] = keep_busy(grid)
        for r in range(ROUNDS):
            order = SIDES if (r + process) % 2 == 0 else tuple(reversed(SIDES))
            for side in order:
                row = timed_window(grid, side)
                row["round"] = r
                record["rounds"].append(row)
                print(grid, side, r, f"{row['wall_s']:.3f} s", flush=True)
    for grid in ("160x60", "320x120"):
        keep_busy(grid)
        record["direct"].append(direct(grid, process))
    record["windows_after"] = probe90.windows_load()
    record["calibration_after"] = probe90.calibration()
    record["environment"] = environment()
    record["device"] = dict(_cfdcore.cuda_device())
    (RESULTS / "timing").mkdir(parents=True, exist_ok=True)
    (RESULTS / "timing" / f"timing_{process}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# The parts (nsys)


def parts_window() -> None:
    """One cuda window on 320x120 after the device is held busy, for nsys to trace."""
    keep_busy("320x120")
    row = timed_window("320x120", "cuda")
    print(json.dumps(row))


def parts() -> None:
    """The window under nsys, the device's time by part, into parts.json."""
    out_dir = RESULTS / "parts"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = LINUX_RUNS / "parts" / "march320"
    report.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".nsys-rep", ".sqlite"):
        p = report.with_suffix(suffix)
        if p.exists():
            p.unlink()
    subprocess.run(
        [
            "nsys",
            "profile",
            "--trace=cuda",
            "--cuda-graph-trace=node",
            "--force-overwrite=true",
            "-o",
            str(report),
            str(PYTHON),
            "-u",
            str(Path(__file__)),
            "parts-window",
        ],
        cwd=ROOT,
        check=True,
        env=os.environ.copy(),
    )
    subprocess.run(
        [
            "nsys",
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(report.with_suffix(".sqlite")),
            str(report.with_suffix(".nsys-rep")),
        ],
        check=True,
    )
    import sqlite3

    db = sqlite3.connect(report.with_suffix(".sqlite"))
    kernels = db.execute(
        "SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.shortName = s.id ORDER BY k.start"
    ).fetchall()
    copies = db.execute(
        "SELECT copyKind, bytes, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
    ).fetchall()
    by_name: dict[str, list[float]] = {}
    for name, start, end in kernels:
        by_name.setdefault(name, []).append((end - start) * 1e-9)
    groups = {
        "observation": ("close_step_kernel", "observe_cells_kernel", "entry_kernel"),
    }
    total = {
        name: {
            "count": len(v),
            "seconds": sum(v),
            "median_us": 1e6 * statistics.median(v),
        }
        for name, v in by_name.items()
    }
    observation = sum(total[n]["seconds"] for n in groups["observation"] if n in total)
    class_steps = sum(
        v["seconds"] for n, v in total.items() if n not in groups["observation"]
    )
    d2h = [c for c in copies if c[0] == 2]
    record = {
        "kernels": total,
        "class steps s": class_steps,
        "observation s": observation,
        "copies device to host": {
            "count": len(d2h),
            "bytes": int(sum(c[1] for c in d2h)),
            "seconds": sum((c[3] - c[2]) * 1e-9 for c in d2h),
        },
        "note": "every window of the process: the busy spell's and the timed one",
        "environment": environment(),
    }
    (out_dir / "parts.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in record.items() if k != "kernels"}, indent=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("configs")
    run_p = sub.add_parser("run")
    run_p.add_argument("side", choices=SIDES)
    run_p.add_argument("name", choices=list(SCENARIOS))
    sub.add_parser("restart")
    queue_p = sub.add_parser("queue")
    queue_p.add_argument("--processes", type=int, default=MAX_PROCESSES)
    sub.add_parser("compare")
    timing_p = sub.add_parser("timing")
    timing_p.add_argument("process", type=int)
    sub.add_parser("parts")
    sub.add_parser("parts-window")
    args = parser.parse_args(argv)
    if args.command == "configs":
        write_configs()
    elif args.command == "run":
        run_side(args.side, args.name)
    elif args.command == "restart":
        restart()
    elif args.command == "queue":
        return queue(args.processes)
    elif args.command == "compare":
        compare_all()
    elif args.command == "timing":
        timing(args.process)
    elif args.command == "parts":
        parts()
    elif args.command == "parts-window":
        parts_window()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
