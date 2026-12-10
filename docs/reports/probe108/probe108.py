"""Prompt 108's probe: the gate's cleanup compared, the benchmark, and the lists for Alex.

    python docs/reports/probe108/probe108.py s1-run <tree> <side> <name>
    python docs/reports/probe108/probe108.py s1-restart <tree>
    python docs/reports/probe108/probe108.py s1-restart-steady <tree>
    python docs/reports/probe108/probe108.py s1-compare
    python docs/reports/probe108/probe108.py configs
    python docs/reports/probe108/probe108.py run <side> <name>
    python docs/reports/probe108/probe108.py compare <name>
    python docs/reports/probe108/probe108.py placement
    python docs/reports/probe108/probe108.py row <case> <method>
    python docs/reports/probe108/probe108.py timing <grid> <session>
    python docs/reports/probe108/probe108.py queue <stage> [--processes N]
    python docs/reports/probe108/probe108.py status
    python docs/reports/probe108/probe108.py lists            (on Windows)

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off (``results/builder108/py.sh``), but
``lists``, which reads git and runs on Windows. Records go to
``results/builder108/``; run files are written on the Linux file system
(``~/scratch108/``) and copied there when they end (ADR-017 A).

Section 1, prediction (a): prompt 107's 23 run files (``probe107``'s runs, its
scenario files in ``results/builder107/configs/``) made by two trees, "before"
(a worktree of ``origin/main`` at ``../cfd_before108``, its ``_cfdcore`` built
into ``~/build/before108``) and "after" (this checkout, built into
``~/build/after108``), each run importing its tree's module through PYTHONPATH.
``s1-*`` call ``probe107``'s functions with its paths pointed here
(``_probe107``); ``queue s1`` makes every run not made; ``s1-compare`` writes
``s1/compare.json``.

Section 2, the benchmark:

- ``configs``: each run's scenario file under ``configs/<side>/<name>.yaml``,
  prompt 97's (``probe97.mapping_of``: main's scenario files, on 160x60 and
  80x30 the grid and the base file's rule for ``mass_imbalance_tol``), with
  ``solver.backend`` the side's.
- ``run``: one scenario through ``scripts/run_scenario.py`` in its own process.
  The clean-out, the filter breach and the seal leak on 320x120 and the breach
  on 160x60 and 80x30 take the same side's dust release's flow states
  (``--flows-from``), as prompt 97's runs did.
- ``compare``: one scenario's pairs: ``cuda`` against ``core`` byte for byte
  (prediction (b): ``compare_runs.file_differences``, the allowed items of
  prompt 102), and by ``compare_runs.compare``; ``cuda`` and ``core`` each
  against the reference by ``compare_runs.compare``, a 320x120 pair read as
  prompt 97 read it (``band_320``). A ``cuda`` pair beyond the allowed items
  writes ``HALT`` with its first difference.
- ``placement``: ``compare_runs.compare_placement`` over the four contaminating
  320x120 scenarios, for each pair of sides.
- ``row``: a validation row of record through ``scripts/benchmark.py
  --backend cuda``, with the reference's and the core's rows of record beside.
- ``timing``: one session of the dust release on one grid: each backend once,
  in an order rotated by session, alone, the wall on Windows' clock beside
  ``time.perf_counter``, the machine's state before each run, the device held
  busy a second before each ``cuda`` run, and the device's clocks sampled into
  the session's ``clocks.csv`` throughout.
- ``queue``: the detached runner of a stage (``s1``, ``runs``, ``rows`` or
  ``timing``): every job whose record is absent, at most three solver
  processes at once, at most two of them on 320x120, one ``cuda`` process at a
  time; a timing session alone. It refuses to start while ``HALT`` exists.
- ``lists``: the folders under ``results/`` that no tracked file cites, with
  their sizes; the local branches merged into ``main``; the git worktrees.
"""

import argparse
import json
import os
import re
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
RESULTS = ROOT / "results" / "builder108"
S1 = RESULTS / "s1"
HALT = RESULTS / "HALT"
LINUX = Path.home() / "scratch108"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
SCRIPT = ROOT / "scripts" / "run_scenario.py"
BEFORE_TREE = ROOT.parent / "cfd_before108"
BUILDS = {
    "before": Path.home() / "build" / "before108",
    "after": Path.home() / "build" / "after108",
}
HARNESS = ROOT / "benchmarks" / "results.jsonl"
BAND_320 = ROOT / "results" / "builder97" / "compare" / "band320.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _probe in ("probe85", "probe90", "probe97", "probe102", "probe106"):
    sys.path.insert(0, str(ROOT / "docs" / "reports" / _probe))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe107"))

REF, CORE, CUDA = "reference", "core", "cuda"
SIDES = (REF, CORE, CUDA)
PRODUCT, MIDDLE, COARSE = "320x120", "160x60", "80x30"
# The runs of REQ-N03 level 2: the five product scenarios on 320x120 and the
# probe's runs (prompt 85: the dust release and the filter breach on 160x60,
# and with the door leak on 80x30).
GRID_SCENARIOS = {
    PRODUCT: ("clean", "door", "dust", "breach", "seal"),
    MIDDLE: ("dust", "breach"),
    COARSE: ("dust", "door", "breach"),
}
# A run that takes another's flow states: the same side's dust release.
TAKES_DUST = {"clean", "breach", "seal"}
PLACEMENT = ("door", "dust", "breach", "seal")
# What a cuda run's file may hold apart from its core run's (prediction b):
# prompt 102's items (the stored configuration, the hashes) and the stage list.
ALLOWED_DATASETS = ("config/yaml",)
ALLOWED_ATTRIBUTES = ("config@sha256", "config@restart_sha256")
ALLOWED_RECORDS = ("config@device_stages",)
# The timing: sessions per grid, the order of the backends rotated by session.
TIMING_SESSIONS = {PRODUCT: 3, MIDDLE: 2, COARSE: 2}
MAX_PROCESSES, MAX_LARGE = 3, 2
POLL_SECONDS = 10.0
SAMPLE_MS = 200
TRANSIENT_PREFIX = "val022_"


def run_name(scenario: str, grid: str) -> str:
    """A run's name: the scenario and the grid."""
    return f"{scenario}_{grid}"


def all_runs() -> list[tuple[str, str]]:
    """Every (side, name) of section 2's level-2 runs."""
    return [
        (side, run_name(s, grid))
        for grid, scenarios in GRID_SCENARIOS.items()
        for s in scenarios
        for side in SIDES
    ]


def source_of(name: str) -> str | None:
    """The run whose flow states NAME takes (on its own side), or None."""
    scenario, grid = name.split("_", 1)
    return run_name("dust", grid) if scenario in TAKES_DUST else None


def log_line(text: str) -> None:
    """One dated line to the queue's log and to stdout."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "queue.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def environment() -> dict:
    """What a record says of its environment (prompt 102's), the device included."""
    import probe102

    return probe102.environment()


def write_json(path: Path, record: object) -> None:
    """A record, written whole."""
    import compare_runs

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(compare_runs._plain(record), indent=1) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Section 1: prediction (a), through prompt 107's probe on new paths


def _probe107() -> object:
    """``probe107`` with its records, its run files, its trees and builds pointed here."""
    os.environ.setdefault("PROBE102_RUNS", str(LINUX / "s1" / "p102"))
    import probe107

    probe107.RESULTS = S1
    probe107.LINUX = LINUX / "s1"
    probe107.TREES = {"before": BEFORE_TREE, "after": ROOT}
    probe107.BUILDS = dict(BUILDS)
    probe107.CONFIGS = ROOT / "results" / "builder107" / "configs"
    return probe107


def s1_jobs() -> list[tuple[list[str], Path, str]]:
    """Section 1's runs as (probe arguments, the record that marks one done, its lane)."""
    p = _probe107()
    out = []
    for tree in ("before", "after"):
        for args, record, lane in p.jobs(tree):
            out.append((["s1-" + args[0], *args[1:]], record, lane))
    return out


def s1_compare() -> None:
    """Prediction (a): every after file against its before file, byte for byte."""
    p = _probe107()
    p.compare()
    record = json.loads((S1 / "compare.json").read_text(encoding="utf-8"))
    record["builds"] = {k: str(v) for k, v in BUILDS.items()}
    record["before_tree"] = str(BEFORE_TREE)
    (S1 / "compare.json").write_text(json.dumps(record, indent=1) + "\n")


# ---------------------------------------------------------------------------
# Section 2: the scenario files and the runs


def config_path(side: str, name: str) -> Path:
    """A run's scenario file."""
    return RESULTS / "configs" / side / f"{name}.yaml"


def write_configs() -> None:
    """Every run's scenario file, prompt 97's with the side's backend; each loaded once."""
    import probe97
    import yaml

    from src.config import SimConfig

    names = {(side, name) for side, name in all_runs()}
    for side, name in sorted(names):
        scenario, grid = name.split("_", 1)
        raw, changed = probe97.mapping_of(scenario, grid, REF)
        if side != REF:
            raw.setdefault("solver", {})["backend"] = side
            changed = [*changed, ("solver.backend", REF, side)]
        path = config_path(side, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        path.with_suffix(".changed.json").write_text(json.dumps(changed) + "\n")
        SimConfig(path)
        print("wrote", path)


def linux_path(side: str, name: str, folder: str = "runs") -> Path:
    """A run's file on the Linux file system."""
    return LINUX / folder / side / f"{name}.h5"


def kept_path(side: str, name: str, folder: str = "runs") -> Path:
    """A run's copy in the records."""
    return RESULTS / folder / side / f"{name}.h5"


def record_path(side: str, name: str, folder: str = "runs") -> Path:
    """A run's record."""
    return RESULTS / folder / side / f"{name}.json"


def fresh(path: Path) -> None:
    """Remove a run file and its checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            p.unlink()


def script_env() -> dict:
    """The environment of a run: the installed ``_cfdcore``, no tree's build."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return env


def run_one(side: str, name: str) -> int:
    """One scenario through the runner in its own process; its file copied, its record."""
    path = linux_path(side, name)
    fresh(path)
    source = source_of(name)
    args = [str(config_path(side, name)), "--out", str(path)]
    if source is not None:
        args += ["--flows-from", str(linux_path(side, source))]
    log = record_path(side, name).with_suffix(".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            [str(PYTHON), "-u", str(SCRIPT), *args],
            cwd=ROOT,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=script_env(),
            check=False,
        )
    wall = time.perf_counter() - started
    copy_to = kept_path(side, name).parent
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            shutil.copy2(p, copy_to / p.name)
    record = {
        "side": side,
        "name": name,
        "exit": done.returncode,
        "wall_seconds": wall,
        "flows_from": source,
        "changed": json.loads(
            config_path(side, name).with_suffix(".changed.json").read_text()
        ),
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(),
    }
    write_json(record_path(side, name), record)
    print(side, name, "exit", done.returncode, f"{wall:.1f} s", flush=True)
    return done.returncode


# ---------------------------------------------------------------------------
# Section 2: the comparisons


def band_of(name: str) -> dict | None:
    """The band a 320x120 pair is read against (prompt 97's ``band_320``), else None."""
    if not name.endswith(PRODUCT):
        return None
    import compare_runs

    measured = json.loads(BAND_320.read_text(encoding="utf-8"))["band"]
    on_probe = (
        compare_runs.CONCENTRATION,
        compare_runs.POINTWISE,
        compare_runs.LEFTOVER,
    )
    return {
        key: (spread if key in on_probe else float(measured[key]), limit)
        for key, (spread, limit) in compare_runs.BAND.items()
    }


def band_comparison(first: Path, second: Path, band: dict | None) -> dict:
    """``compare_runs.compare`` of two files, under BAND where given; its record."""
    import compare_runs

    saved = dict(compare_runs.BAND)
    if band is not None:
        compare_runs.check_band(band)
        compare_runs.BAND.update(band)
    try:
        started = time.perf_counter()
        comparison = compare_runs.compare(first, second)
        seconds = time.perf_counter() - started
    finally:
        compare_runs.BAND.clear()
        compare_runs.BAND.update(saved)
    record = comparison.as_dict()
    record["seconds"] = seconds
    record["band"] = None if band is None else {k: v[0] for k, v in band.items()}
    return record


def byte_comparison(cuda: Path, core: Path) -> dict:
    """Prediction (b) on one pair: what the cuda file holds apart from its core file."""
    import compare_runs
    import probe102

    d = compare_runs.file_differences(cuda, core)
    beyond_datasets = [x for x in d.datasets if x not in ALLOWED_DATASETS]
    beyond_attributes = [x for x in d.attributes if x not in ALLOWED_ATTRIBUTES]
    beyond_records = [x for x in d.allowed if x not in ALLOWED_RECORDS]
    holds = not (
        d.only_first
        or d.only_second
        or beyond_datasets
        or beyond_attributes
        or beyond_records
    )
    return {
        "holds": holds,
        "datasets": len(compare_runs._file_records(cuda)[0]),
        "only cuda": list(d.only_first),
        "only core": list(d.only_second),
        "differing datasets": list(d.datasets),
        "differing attributes": list(d.attributes),
        "run records differing": list(d.allowed),
        "measured attributes differing": d.measured,
        "beyond the allowed": beyond_datasets + beyond_attributes + beyond_records,
        "first differences": [
            probe102.first_difference(cuda, core, x) for x in beyond_datasets
        ],
    }


def compare_path(name: str, folder: str = "compare") -> Path:
    """A scenario's comparisons' record."""
    return RESULTS / folder / f"{name}.json"


def compare_one(name: str) -> int:
    """One scenario's pairs: cuda against core byte for byte and by the band; each against the reference."""
    files = {side: linux_path(side, name) for side in SIDES}
    band = band_of(name)
    record = {
        "name": name,
        "files": {side: str(kept_path(side, name).relative_to(ROOT)) for side in SIDES},
        "bytes cuda core": byte_comparison(files[CUDA], files[CORE]),
        "cuda core": band_comparison(files[CORE], files[CUDA], band),
        "cuda reference": band_comparison(files[REF], files[CUDA], band),
        "core reference": band_comparison(files[REF], files[CORE], band),
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(),
    }
    write_json(compare_path(name), record)
    holds = record["bytes cuda core"]["holds"]
    if not holds:
        HALT.write_text(
            json.dumps(
                {
                    "rule": "a cuda run differs from its core run beyond the allowed items",
                    "name": name,
                    "beyond": record["bytes cuda core"]["beyond the allowed"],
                    "first differences": record["bytes cuda core"]["first differences"],
                },
                indent=1,
            )
            + "\n"
        )
    print(
        name,
        "bytes",
        "hold" if holds else "DIFFER",
        {
            k: record[k]["verdict"]
            for k in ("cuda core", "cuda reference", "core reference")
        },
        flush=True,
    )
    return 0 if holds else 1


def placement() -> int:
    """``compare_placement`` over the four contaminating 320x120 scenarios, each pair of sides."""
    import compare_runs

    record: dict = {"pairs": {}}
    for first, second in ((REF, CUDA), (CORE, CUDA), (REF, CORE)):
        runs = {
            s: (
                linux_path(first, run_name(s, PRODUCT)),
                linux_path(second, run_name(s, PRODUCT)),
            )
            for s in PLACEMENT
        }
        started = time.perf_counter()
        items = compare_runs.compare_placement(runs)
        record["pairs"][f"{second} {first}"] = {
            "passed": all(i.passed for i in items),
            "items": [
                {
                    "name": i.name,
                    "passed": i.passed,
                    "detail": compare_runs._plain(i.detail),
                }
                for i in items
            ],
            "seconds": time.perf_counter() - started,
        }
    record["finished"] = datetime.now().isoformat(timespec="seconds")
    record.update(environment())
    write_json(RESULTS / "compare" / "placement.json", record)
    print("placement", {k: v["passed"] for k, v in record["pairs"].items()}, flush=True)
    return 0


# ---------------------------------------------------------------------------
# Section 2: the validation rows under cuda


def rows_of_record(backend: str) -> dict[tuple[str, str], dict]:
    """(case, method) to the latest row BACKEND made, steady cases and methods run today."""
    import benchmark

    latest: dict[tuple[str, str], dict] = {}
    for line in HARNESS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if benchmark.row_backend(row) != backend:
            continue
        if row["method"] not in benchmark.METHODS:
            continue
        if row["case"].startswith(TRANSIENT_PREFIX):
            continue
        latest[(row["case"], row["method"])] = row
    return latest


def row_path(case: str, method: str) -> Path:
    """A cuda row's file."""
    return RESULTS / "rows" / f"{case}__{method}.jsonl"


def row_one(case: str, method: str) -> int:
    """One row of record through ``benchmark.py --backend cuda`` in its own process."""
    import probe97

    out = row_path(case, method)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    log = out.with_suffix(".log")
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            [
                str(PYTHON),
                "-u",
                str(ROOT / "scripts" / "benchmark.py"),
                "--cases",
                case,
                "--method",
                method,
                "--backend",
                CUDA,
                "--repeats",
                "1",
                "--results",
                str(out),
            ],
            cwd=ROOT,
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=script_env(),
            check=False,
        )
    wall = time.perf_counter() - started
    cuda = None
    if out.exists() and out.read_text(encoding="utf-8").strip():
        cuda = probe97.summary_of_row(
            json.loads(out.read_text(encoding="utf-8").splitlines()[-1])
        )
    ref = rows_of_record(REF)[(case, method)]
    core = rows_of_record(CORE).get((case, method))
    tail = log.read_text(encoding="utf-8").strip().splitlines()[-5:]
    record = {
        "case": case,
        "method": method,
        "exit": done.returncode,
        "wall_seconds": wall,
        "reference_run_id": ref["run_id"],
        "reference": probe97.summary_of_row(ref),
        "core_run_id": None if core is None else core["run_id"],
        "core": None if core is None else probe97.summary_of_row(core),
        "cuda": cuda,
        "log_tail": tail,
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(),
    }
    write_json(out.with_suffix(".json"), record)
    print(case, method, "exit", done.returncode, f"{wall:.1f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Section 2: the timing


def machine_state() -> dict:
    """The uptime, mains power, processes over a tenth of a core, the device's users,
    and the debugger interface's state (prompt 107's)."""
    import probe107

    return probe107.machine_state()


def session_order(session: int) -> tuple[str, ...]:
    """The backends' order in SESSION: rotated by one each session."""
    k = (session - 1) % len(SIDES)
    return SIDES[k:] + SIDES[:k]


def timing_dir(grid: str, session: int) -> Path:
    """A session's folder."""
    return RESULTS / "timing" / f"{grid}_session_{session}"


class Clocks:
    """nvidia-smi's samples of the device's clocks, into a file kept with the session."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> "Clocks":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._sink = self.path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,"
                "power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
                f"-lms={SAMPLE_MS}",
            ],
            stdout=self._sink,
            stderr=subprocess.DEVNULL,
        )
        return self

    def __exit__(self, *exc: object) -> None:
        self._proc.terminate()
        self._proc.wait(timeout=10)
        self._sink.close()

    def summary(self, start: float, end: float) -> dict:
        """The samples inside [start, end] (``time.time``), summarised."""
        samples: list[dict] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 6:
                continue
            try:
                stamp = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                samples.append(
                    {
                        "t": stamp,
                        "sm": float(parts[1]),
                        "mem": float(parts[2]),
                        "util": float(parts[3]),
                        "power": float(parts[4]),
                        "temp": float(parts[5]),
                    }
                )
            except ValueError:
                continue
        return clock_summary(samples, start, end)


# prompt 105's helpers, copied: probe105 reads core_backend.COARSEST_ON_HOST at its
# import, which section 1 removed, so it is not imported here.
HOLD_SECONDS = 1.0
_HOLD: list[object] = []


def clock_summary(samples: list[dict], start: float, end: float) -> dict:
    """The clock samples inside [start, end], summarised (probe105's ``_summary``)."""
    import numpy as np

    inside = [x for x in samples if start <= x["t"] <= end]
    if not inside:
        return {"samples": 0}
    sm = [x["sm"] for x in inside]
    util = [x["util"] for x in inside]
    return {
        "samples": len(inside),
        "sm_median": float(np.median(sm)),
        "sm_min": min(sm),
        "sm_max": max(sm),
        "util_median": float(np.median(util)),
        "power_median": float(np.median([x["power"] for x in inside])),
        "temp_max": max(x["temp"] for x in inside),
    }


def hold_busy() -> float:
    """The device held busy by a small resident solve's chunks for HOLD_SECONDS (probe105's)."""
    import numpy as np
    import yaml

    from src import core_backend
    from src.boundary_staggered import StaggeredBoundary
    from src.config import SimConfig
    from src.mesh import Mesh

    if not _HOLD:
        raw = yaml.safe_load(
            (ROOT / "configs" / "validation_cavity.yaml").read_text(encoding="utf-8")
        )
        raw.setdefault("solver", {})["backend"] = "cuda"
        config = SimConfig.from_dict(raw, ROOT / "configs")
        mesh = Mesh(config)
        solver = core_backend.CoreSolver(mesh, config, StaggeredBoundary(mesh, config))
        flow = core_backend.flow_solver(
            solver._modules,
            config,
            solver._boundary,
            solver.reference_velocity,
            solver.flux_scale,
        )
        ny, nx = mesh.cell_type.shape
        _HOLD.extend(
            [flow, (np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx)), np.zeros((ny, nx)))]
        )
    flow, fields = _HOLD
    started = time.perf_counter()
    while time.perf_counter() - started < HOLD_SECONDS:
        flow.flow_state(*fields)
        flow.solve_steady(20, 0)
    return time.perf_counter() - started


def run_times(path: Path, text: str) -> dict:
    """The run's own times: each flow state's solve (its file) and the run's wall (its summary).

    The flow states' ``wall_seconds`` are the steady solves' (``time_integration``'s
    ``perf_counter`` around each), the run's wall ``time_integration.run``'s,
    printed to a tenth of a second; the march and the rest of the run are the
    run's wall less the flow solves.
    """
    from src.io_manager import RunFile

    stored = RunFile(path)
    flows = [
        stored.read_flow_state(fp).wall_seconds for fp in stored.flow_fingerprints()
    ]
    wall = re.search(r"^wall time: ([0-9.]+) s$", text, re.M)
    run_wall = None if wall is None else float(wall.group(1))
    return {
        "flow_seconds": float(sum(flows)),
        "flow_states": len(flows),
        "run_wall_seconds": run_wall,
        "march_seconds": None if run_wall is None else run_wall - float(sum(flows)),
    }


def timing(grid: str, session: int) -> int:
    """One session on GRID: each backend once, alone, in the session's order."""
    import wall106b

    folder = timing_dir(grid, session)
    folder.mkdir(parents=True, exist_ok=True)
    order = session_order(session)
    record: dict = {
        "grid": grid,
        "session": session,
        "order": list(order),
        "started": datetime.now().isoformat(timespec="seconds"),
        "runs": [],
    }
    clocks = Clocks(folder / "clocks.csv")
    with clocks:
        for side in order:
            name = run_name("dust", grid)
            out = linux_path(side, f"{name}_s{session}", "timing")
            fresh(out)
            state = machine_state()
            while state["device_users"]:
                print(
                    "waiting: the device has users", state["device_users"], flush=True
                )
                time.sleep(30.0)
                state = machine_state()
            held = hold_busy() if side == CUDA else 0.0
            log = folder / f"{side}.log"
            with (
                wall106b.ClockSteps() as steps,
                log.open("w", encoding="utf-8") as sink,
            ):
                before = wall106b.windows_ticks()
                start = time.time()
                started = time.perf_counter()
                done = subprocess.run(
                    [
                        str(PYTHON),
                        "-u",
                        str(SCRIPT),
                        str(config_path(side, name)),
                        "--out",
                        str(out),
                    ],
                    cwd=ROOT,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env=script_env(),
                    check=False,
                )
                wall = time.perf_counter() - started
                end = time.time()
                after = wall106b.windows_ticks()
            row = {
                "side": side,
                "exit": done.returncode,
                "windows_wall_seconds": (after["ticks"] - before["ticks"]) / 1e7,
                "windows_bracket_seconds": (before["call"][1] - before["call"][0])
                + (after["call"][1] - after["call"][0]),
                "perf_counter_wall_seconds": wall,
                "time_wall_seconds": end - start,
                "clock_steps": steps.steps,
                "window": [start, end],
                "held_seconds": held,
                "state_before": state,
                **run_times(out, log.read_text(encoding="utf-8")),
            }
            copy_to = RESULTS / "timing" / "files" / side
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, copy_to / out.name)
            record["runs"].append(row)
            print(
                grid,
                session,
                side,
                done.returncode,
                f"windows {row['windows_wall_seconds']:.2f}",
                f"perf {wall:.2f}",
                flush=True,
            )
    for row in record["runs"]:
        row["clocks"] = clocks.summary(*row["window"])
    record["state_after"] = machine_state()
    record["finished"] = datetime.now().isoformat(timespec="seconds")
    record.update(environment())
    write_json(folder / "session.json", record)
    return 0 if all(r["exit"] == 0 for r in record["runs"]) else 1


def timing_compare() -> int:
    """Prediction (b) on the timing runs: each session's cuda file against its core file."""
    rows = []
    for grid, sessions in TIMING_SESSIONS.items():
        for session in range(1, sessions + 1):
            name = f"{run_name('dust', grid)}_s{session}"
            rows.append(
                {
                    "name": name,
                    **byte_comparison(
                        linux_path(CUDA, name, "timing"),
                        linux_path(CORE, name, "timing"),
                    ),
                }
            )
    write_json(
        RESULTS / "compare" / "timing_files.json",
        {
            "files": rows,
            "finished": datetime.now().isoformat(timespec="seconds"),
            **environment(),
        },
    )
    held = all(r["holds"] for r in rows)
    print("timing files", "hold" if held else "DIFFER", flush=True)
    return 0 if held else 1


# ---------------------------------------------------------------------------
# The runner


def jobs(stage: str) -> list[tuple[list[str], Path, str, list[Path]]]:
    """A stage's jobs as (arguments, the record that marks it done, its lane, its inputs).

    Lanes: ``device`` (a cuda process, one at a time), ``large`` (a CPU solver
    on 320x120, at most two), ``small``, ``compare`` (no solver; one at a time),
    ``alone`` (a timing session, nothing beside it).
    """
    out: list[tuple[list[str], Path, str, list[Path]]] = []
    if stage == "s1":
        return [(a, r, lane, []) for a, r, lane in s1_jobs()]
    if stage == "all":
        out = jobs("s1") + jobs("runs") + jobs("rows")
        out.sort(key=lambda job: (job[2] != "large", job[2] == "compare"))
        return out
    if stage == "runs":
        for side, name in all_runs():
            lane = (
                "device" if side == CUDA else ("large" if PRODUCT in name else "small")
            )
            source = source_of(name)
            needs = [] if source is None else [record_path(side, source)]
            out.append((["run", side, name], record_path(side, name), lane, needs))
        for grid, scenarios in GRID_SCENARIOS.items():
            for s in scenarios:
                name = run_name(s, grid)
                needs = [record_path(side, name) for side in SIDES]
                out.append((["compare", name], compare_path(name), "compare", needs))
        needs = [
            record_path(side, run_name(s, PRODUCT)) for s in PLACEMENT for side in SIDES
        ]
        out.append(
            (["placement"], RESULTS / "compare" / "placement.json", "compare", needs)
        )
        # The 320x120 runs first, so that the long ones start early.
        out.sort(key=lambda job: (job[2] != "large", job[2] == "compare"))
        return out
    if stage == "rows":
        for case, method in sorted(rows_of_record(REF)):
            out.append(
                (
                    ["row", case, method],
                    row_path(case, method).with_suffix(".json"),
                    "device",
                    [],
                )
            )
        return out
    if stage == "timing":
        for grid in (PRODUCT, MIDDLE, COARSE):
            for session in range(1, TIMING_SESSIONS[grid] + 1):
                out.append(
                    (
                        ["timing", grid, str(session)],
                        timing_dir(grid, session) / "session.json",
                        "alone",
                        [],
                    )
                )
        out.append(
            (
                ["timing-compare"],
                RESULTS / "compare" / "timing_files.json",
                "compare",
                [
                    timing_dir(g, s) / "session.json"
                    for g, n in TIMING_SESSIONS.items()
                    for s in range(1, n + 1)
                ],
            )
        )
        return out
    raise ValueError(f"no stage {stage!r}")


def halted() -> bool:
    """Whether a stop rule's HALT exists; a HALT that starts "pause" pauses a queue
    made before this rule (prompt 108's first queue) and no other."""
    return HALT.exists() and not HALT.read_text(encoding="utf-8").startswith("pause")


def running_jobs() -> dict[str, int]:
    """This probe's job processes already running (not a queue): job name to process id.

    A queue started while another's jobs run adopts them, so that the caps hold
    across both; it reads each process's command line from /proc.
    """
    out: dict[str, int] = {}
    me = str(Path(__file__))
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if me not in argv:
            continue
        args = argv[argv.index(me) + 1 :]
        if args and args[0] not in ("queue", "status"):
            out["_".join(args)] = int(entry.name)
    return out


def queue(
    stage: str, processes: int, no_device: bool = False, tree: str | None = None
) -> int:
    """Every job of STAGE not done, within the caps; stops starting jobs at HALT.

    NO_DEVICE leaves the device's jobs (for a time when another uses it); TREE
    keeps section 1's jobs of that tree alone.
    """
    if halted():
        print(f"{HALT} exists; nothing started", flush=True)
        return 1
    processes = min(processes, MAX_PROCESSES)
    waiting = [
        job
        for job in jobs(stage)
        if not job[1].exists()
        and not (no_device and job[2] == "device")
        and (tree is None or job[0][1] == tree)
    ]
    running: dict[str, tuple[object, str]] = {}
    failed: list[str] = []
    limits = {"device": 1, "large": MAX_LARGE, "compare": 1}
    adopted = running_jobs()
    for job in list(waiting):
        name = "_".join(job[0])
        if name in adopted:
            waiting.remove(job)
            running[name] = (_Adopted(adopted[name]), job[2])
            log_line(f"adopted {name} pid {adopted[name]}")
    log_line(f"queue {stage}: {len(waiting)} jobs to do")
    while waiting or running:
        if not halted():
            for job in list(waiting):
                args, _, lane, needs = job
                if not all(p.exists() for p in needs):
                    continue
                solvers = sum(1 for _, held in running.values() if held != "compare")
                if lane == "alone":
                    if running:
                        break
                elif lane != "compare" and solvers >= processes:
                    continue
                if any(held == "alone" for _, held in running.values()):
                    break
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
                if lane == "alone":
                    break
        elif not running:
            log_line(f"HALT: {HALT.read_text().strip()[:400]}")
            break
        time.sleep(POLL_SECONDS)
        for name, (proc, _) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[name]
            if code != 0:
                failed.append(name)
            log_line(f"{'done' if code == 0 else 'failed'} {name} exit {code}")
        if (
            not running
            and waiting
            and not any(all(p.exists() for p in job[3]) for job in waiting)
        ):
            log_line(f"waiting jobs whose inputs never came: {[j[0] for j in waiting]}")
            break
    log_line(f"queue {stage} ends; failed: {failed if failed else 'none'}")
    return 1 if failed else 0


class _Adopted:
    """A job process this queue did not start, polled by its process id."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        """None while the process lives; 0 once it is gone (its record says the rest)."""
        try:
            state = (
                Path(f"/proc/{self.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            )
        except OSError:
            return 0
        return 0 if state == "Z" else None


def status() -> int:
    """Each stage's jobs, done or not."""
    for stage in ("s1", "runs", "rows", "timing"):
        done = [j for j in jobs(stage) if j[1].exists()]
        print(stage, f"{len(done)} of {len(jobs(stage))} done")
    if HALT.exists():
        print("HALT:", HALT.read_text().strip())
    return 0


# ---------------------------------------------------------------------------
# The lists for Alex (on Windows)


def _git(*args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return done.stdout


def _size(path: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                continue
    return total


def lists() -> int:
    """The uncited results folders with their sizes, the merged branches, the worktrees."""
    folders = sorted(p for p in (ROOT / "results").iterdir() if p.is_dir())
    tracked_text = _git("grep", "-I", "-o", "-h", "-E", r"results/[A-Za-z0-9_.\-]+")
    cited = {
        line.strip().split("/", 1)[1]
        for line in tracked_text.splitlines()
        if "/" in line
    }
    named = set()
    for folder in folders:
        found = subprocess.run(
            ["git", "grep", "-q", "-w", "-F", folder.name],
            cwd=ROOT,
            check=False,
        )
        if found.returncode == 0:
            named.add(folder.name)
    rows = []
    for folder in folders:
        rows.append(
            {
                "folder": folder.name,
                "bytes": _size(folder),
                "cited as results/<folder>": folder.name in cited,
                "named anywhere tracked": folder.name in named,
            }
        )
    # A branch checked out in a worktree is listed with "+ ", the current one "* ".
    merged = [
        b.strip().lstrip("*+ ").strip()
        for b in _git("branch", "--merged", "main").splitlines()
        if b.strip().lstrip("*+ ").strip() not in ("main",)
    ]
    # The rest, with their pull requests' states: a branch rebased onto main
    # when it merged is not an ancestor of main.
    unmerged = []
    for b in _git("branch", "--no-merged", "main", "--format=%(refname:short)").split():
        found = subprocess.run(
            [
                "gh",
                "pr",
                "list",
                "--head",
                b,
                "--state",
                "all",
                "--json",
                "number,state",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        prs = (
            json.loads(found.stdout) if found.returncode == 0 and found.stdout else None
        )
        unmerged.append({"branch": b, "pull_requests": prs})
    worktrees = []
    block: dict = {}
    for line in [*_git("worktree", "list", "--porcelain").splitlines(), ""]:
        if not line:
            if block:
                worktrees.append(block)
            block = {}
            continue
        key, _, value = line.partition(" ")
        block[key] = value or True
    for w in worktrees:
        head = w.get("HEAD")
        if isinstance(head, str):
            inside = subprocess.run(
                ["git", "merge-base", "--is-ancestor", head, "main"],
                cwd=ROOT,
                check=False,
            )
            w["head in main"] = inside.returncode == 0
    record = {
        "results": rows,
        "merged_branches": merged,
        "unmerged_branches": unmerged,
        "worktrees": worktrees,
        "head": _git("rev-parse", "HEAD").strip(),
        "main": _git("rev-parse", "main").strip(),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(RESULTS / "lists.json", record)
    uncited = [r for r in rows if not r["named anywhere tracked"]]
    print(
        f"{len(rows)} folders, {len(uncited)} named by no tracked file "
        f"({sum(r['bytes'] for r in uncited) / 1e9:.2f} GB); "
        f"{len(merged)} merged branches; {len(worktrees)} worktrees"
    )
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Dispatch the commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("s1-run")
    p.add_argument("tree")
    p.add_argument("side")
    p.add_argument("name")
    sub.add_parser("s1-restart").add_argument("tree")
    sub.add_parser("s1-restart-steady").add_argument("tree")
    sub.add_parser("s1-compare")
    sub.add_parser("configs")
    p = sub.add_parser("run")
    p.add_argument("side")
    p.add_argument("name")
    sub.add_parser("compare").add_argument("name")
    sub.add_parser("placement")
    p = sub.add_parser("row")
    p.add_argument("case")
    p.add_argument("method")
    p = sub.add_parser("timing")
    p.add_argument("grid")
    p.add_argument("session", type=int)
    sub.add_parser("timing-compare")
    p = sub.add_parser("queue")
    p.add_argument("stage", choices=("s1", "runs", "rows", "timing", "all"))
    p.add_argument("--processes", type=int, default=MAX_PROCESSES)
    p.add_argument("--no-device", action="store_true")
    p.add_argument("--tree", choices=("before", "after"))
    sub.add_parser("status")
    sub.add_parser("lists")
    args = parser.parse_args(argv)
    if args.command == "s1-run":
        _probe107().run_side(args.tree, args.side, args.name)
        return 0
    if args.command == "s1-restart":
        _probe107().restart(args.tree)
        return 0
    if args.command == "s1-restart-steady":
        _probe107().restart_steady(args.tree)
        return 0
    if args.command == "s1-compare":
        s1_compare()
        return 0
    if args.command == "configs":
        write_configs()
        return 0
    if args.command == "run":
        return run_one(args.side, args.name)
    if args.command == "compare":
        return compare_one(args.name)
    if args.command == "placement":
        return placement()
    if args.command == "row":
        return row_one(args.case, args.method)
    if args.command == "timing":
        return timing(args.grid, args.session)
    if args.command == "timing-compare":
        return timing_compare()
    if args.command == "queue":
        return queue(args.stage, args.processes, args.no_device, args.tree)
    if args.command == "status":
        return status()
    return lists()


if __name__ == "__main__":
    sys.exit(main())
