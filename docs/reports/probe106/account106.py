"""Prompt 106's time account of the 320x120 dust release under cuda, and single precision's bounds.

    python docs/reports/probe106/account106.py runs
    python docs/reports/probe106/account106.py windows
    python docs/reports/probe106/account106.py account

Run under WSL2 with the Linux environment and the installed ``_cfdcore`` (the
build of record), from the checkout, alone on the device.

- ``runs``: the 320x120 dust release (prompt 105's ``cuda`` scenario file, the
  run of 105b's T18) end to end through ``scripts/run_scenario.py``, four times
  in one session with the device's clocks sampled into a file throughout and the
  device held busy for a second before each: unprofiled; under ``nsys`` with
  every node of every graph traced (``--cuda-graph-trace=node``); under ``nsys``
  with each graph traced whole (``--cuda-graph-trace=graph``), to show what the
  node tracing adds; unprofiled again. Run files on the Linux file system, the
  reports exported to SQLite there, the records into
  ``results/builder106/account/runs.json``.
- ``windows``: four more node-traced runs of the same scenario, each recording only a
  window of the march (``WINDOWS``), since a whole node-traced run drops the march's
  kernel records on this system; into ``results/builder106/account/windows.json``.
- ``account``: from the node-traced report, every kernel's time assigned to a
  stage by its namespace and name (``STAGES``), the device's busy time, the
  host's time inside the CUDA calls that wait (``WAITS``) and outside them, and
  what overlaps; the flow solve's stages from the whole node trace (its records
  are whole), the march's from each interval's device time in the graph-traced run
  divided as its window divides; then bound 1 of each single precision candidate of ADR-018 H,
  alone and together: the candidate's kernels' summed time over the unprofiled
  run's wall time (the median of the two), and beside it the part of that time
  that falls while the host waits, the part that can lie on the run's critical
  path. Into ``results/builder106/account/account.json``.
"""

import json
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106" / "account"
LINUX = Path.home() / "scratch106" / "account"
NSYS = "/usr/local/cuda-13.3/bin/nsys"
CONFIG = ROOT / "results" / "builder105" / "configs" / "cuda" / "dust320.yaml"
# Prompt 105b's cuda run of the same file (T18), which this pass's runs must equal.
T18_RUN = ROOT / "results" / "builder105b" / "end_to_end" / "cuda" / "dust320.h5"
NAME = "dust320"
WAYS = ("plain_1", "nsys_node", "nsys_graph", "plain_2")
# The node-traced windows of the march (nsys --delay, --duration, seconds from the
# process's launch). A whole run node-traced drops the march's kernel records
# (CUPTI's legacy trace keeps 50 buffers on this system, and a flush interval does
# not add any), so the march's division by stage is read in windows and applied to
# each interval's device time from the graph-traced run. Before its delay nsys
# traces nothing and the run goes at about the plain run's speed: the flow solve
# ends near 34 s, and the windows cover the march's first interval with the end of
# the flow solve (the flow's kernels are set apart by their graph), its second, and
# its third twice. A window's kernels are assigned to an interval by their graph:
# the march records one graph an interval, and the graphs' ids rise in the order
# they are recorded.
WINDOWS = {
    "w33": (33.0, 5.0),
    "w40": (40.0, 6.0),
    "w52": (52.0, 8.0),
    "w66": (66.0, 8.0),
}
INTERVALS = 3
MARCH_STAGES = (
    "flux",
    "sweeps",
    "implicit set-up and close",
    "class step, other",
    "march's loop",
)

# The CUDA runtime calls in which the host waits for the device.
WAITS = (
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cudaDeviceSynchronize",
    "cudaMemcpy",
    "cudaStreamWaitEvent",
)

# Each kernel's stage: the first (namespace fragment, kernel names) that matches
# its demangled name; names None take every kernel of the namespace. The three
# candidates of ADR-018 H are "flux", "sweeps" and "vcycle".
STAGES: list[tuple[str, str, tuple[str, ...] | None]] = [
    ("flux", "cuda::transport::", ("flux_together", "flux_kernel")),
    ("sweeps", "cuda::transport::", ("fused_together", "fused_kernel", "sweep_kernel")),
    (
        "implicit set-up and close",
        "cuda::transport::",
        (
            "setup_together",
            "setup_kernel",
            "final_together",
            "final_kernel",
            "finish_together",
            "finish_kernel",
        ),
    ),
    ("class step, other", "cuda::transport::", None),
    ("march's loop", "cuda::march::", None),
    (
        "vcycle",
        "cuda::pressure::",
        ("first_kernel", "sweep_kernel", "restrict_kernel", "block_cycle_kernel"),
    ),
    (
        "hierarchy build",
        "cuda::pressure::",
        (
            "level0_kernel",
            "coarsen_kernel",
            "block_build_kernel",
            "eigen_kernel",
            "inverse_kernel",
        ),
    ),
    ("pressure, rest", "cuda::pressure::", None),
    ("momentum", "cuda::momentum::", None),
    ("turbulence and walls", "cuda::turbulence::", None),
    (
        "stopping rule",
        "cuda::flow::",
        (
            "median_kernel",
            "rule_kernel",
            "imbalance_kernel",
            "stepped_kernel",
            "centres_kernel",
        ),
    ),
    ("outer iteration, rest", "cuda::flow::", None),
    (
        "reductions",
        "cuda::",
        (
            "leaves_kernel",
            "combine_kernel",
            "max_partials_kernel",
            "max_final_kernel",
            "zero_kernel",
            "batch_leaves_kernel",
            "batch_combine_kernel",
        ),
    ),
    ("other", "", None),
]
CANDIDATES = ("flux", "sweeps", "vcycle")
MARGIN = 0.25

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe105"))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe90"))


def _probes() -> tuple[object, object, object]:
    import probe90
    import probe102
    import probe105

    probe105.RESULTS = RESULTS
    probe105.LINUX = LINUX
    return probe90, probe102, probe105


def device_users() -> list[str]:
    """The compute processes on the device, as nvidia-smi.exe lists them (Windows' too)."""
    done = subprocess.run(
        [
            "nvidia-smi.exe",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    return [x.strip() for x in done.stdout.replace("\r", "").splitlines() if x.strip()]


def _window_command(name: str, out: Path) -> list[str]:
    """A node-traced run that records only its window of the march."""
    delay, duration = WINDOWS[name]
    whole = _command("nsys_node", out)
    at = whole.index("profile") + 1
    return [
        *whole[:at],
        f"--delay={delay}",
        f"--duration={duration}",
        *[
            x if not x.endswith("nsys_node") else str(LINUX / f"window_{name}")
            for x in whole[at:]
        ],
    ]


def windows() -> None:
    """The march's node-traced windows, one run each, alone, clocked; exported."""
    probe90, probe102, probe105 = _probes()
    record: dict = {"windows_before": probe90.windows_load(), "windows": {}}
    samples: list[dict] = []
    with probe105.sampled_clocks(samples):
        for name in WINDOWS:
            users = device_users()
            out = LINUX / f"window_{name}" / f"{NAME}.h5"
            probe102.fresh(out)
            held = probe105.hold_busy()
            log = RESULTS / f"window_{name}.log"
            start = time.time()
            started = time.perf_counter()
            with log.open("w", encoding="utf-8") as sink:
                done = subprocess.run(
                    _window_command(name, out),
                    cwd=ROOT,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                    check=False,
                )
            record["windows"][name] = {
                "exit": done.returncode,
                "wall_seconds": time.perf_counter() - started,
                "held_seconds": held,
                "delay_duration": list(WINDOWS[name]),
                "window": [start, time.time()],
                "device_users_before": users,
            }
            print(name, done.returncode, flush=True)
    record["windows_after"] = probe90.windows_load()
    probe105.attach_clocks(record, samples)
    for name in WINDOWS:
        rep = LINUX / f"window_{name}.nsys-rep"
        subprocess.run(
            [
                NSYS,
                "export",
                "--type=sqlite",
                "--force-overwrite=true",
                "-o",
                str(rep.with_suffix(".sqlite")),
                str(rep),
            ],
            check=True,
        )
    record["environment"] = probe102.environment()
    (RESULTS / "windows.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", RESULTS / "windows.json")


def _command(way: str, out: Path) -> list[str]:
    python = str(Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python")
    script = [
        python,
        "-u",
        str(ROOT / "scripts" / "run_scenario.py"),
        str(CONFIG),
        "--out",
        str(out),
    ]
    if way.startswith("plain"):
        return script
    mode = way.split("_")[1]
    return [
        NSYS,
        "profile",
        "--trace=cuda",
        f"--cuda-graph-trace={mode}",
        "--sample=none",
        "--cpuctxsw=none",
        # A flush interval lets the profiler add buffers instead of dropping records:
        # without it the first node-traced run dropped 1,121,584, the march's kernels.
        "--cuda-flush-interval=1000",
        "--force-overwrite=true",
        "-o",
        str(LINUX / f"{way}"),
        *script,
    ]


def runs() -> None:
    """The four runs in one session, alone, clocked; the reports exported."""
    probe90, probe102, probe105 = _probes()
    record: dict = {"windows_before": probe90.windows_load(), "runs": {}}
    samples: list[dict] = []
    LINUX.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with probe105.sampled_clocks(samples):
        for way in WAYS:
            users = device_users()
            out = LINUX / way / f"{NAME}.h5"
            probe102.fresh(out)
            held = probe105.hold_busy()
            log = RESULTS / f"{way}.log"
            start = time.time()
            started = time.perf_counter()
            with log.open("w", encoding="utf-8") as sink:
                done = subprocess.run(
                    _command(way, out),
                    cwd=ROOT,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                    check=False,
                )
            wall = time.perf_counter() - started
            record["runs"][way] = {
                "exit": done.returncode,
                "wall_seconds": wall,
                "held_seconds": held,
                "window": [start, time.time()],
                "device_users_before": users,
            }
            print(way, done.returncode, round(wall, 1), flush=True)
            copy_to = RESULTS / "files" / way
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, copy_to / out.name)
            scenario = (
                json.loads((out.with_suffix(".json")).read_text(encoding="utf-8"))
                if out.with_suffix(".json").exists()
                else None
            )
            record["runs"][way]["script_record"] = scenario
    record["windows_after"] = probe90.windows_load()
    record["clock_samples"] = len(samples)
    probe105.attach_clocks(record, samples)
    for way in WAYS:
        if way.startswith("nsys"):
            rep = LINUX / f"{way}.nsys-rep"
            subprocess.run(
                [
                    NSYS,
                    "export",
                    "--type=sqlite",
                    "--force-overwrite=true",
                    "-o",
                    str(rep.with_suffix(".sqlite")),
                    str(rep),
                ],
                check=True,
            )
        d = probe102.difference(RESULTS / "files" / way / f"{NAME}.h5", T18_RUN)
        record["runs"][way]["against T18's cuda run"] = {
            k: d[k]
            for k in (
                "datasets",
                "only new",
                "only old",
                "differing datasets",
                "differing attributes",
            )
        }
    record["environment"] = probe102.environment()
    (RESULTS / "runs.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", RESULTS / "runs.json")


def stage_of(name: str) -> str:
    """The stage a kernel's demangled name belongs to (``STAGES``)."""
    base = name.split("(")[0]
    short = base.split("::")[-1].split("<")[0].strip()
    for stage, space, names in STAGES:
        if space and space not in base:
            continue
        if names is None or short in names:
            return stage
    return "other"


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _length(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals)


def _intersect(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """The total length of the intersection of two sorted disjoint interval lists."""
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s < e:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _tables(db: sqlite3.Connection) -> set[str]:
    return {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _dropped(db: sqlite3.Connection, names: dict[int, str]) -> int:
    """The records CUPTI dropped, from the report's diagnostics (0 when none is said)."""
    if "DIAGNOSTIC_EVENT" not in _tables(db):
        return 0
    total = 0
    for (text,) in db.execute("SELECT text FROM DIAGNOSTIC_EVENT"):
        found = re.search(r"dropped (\d+) records", str(names.get(text, text)))
        if found:
            total += int(found.group(1))
    return total


def _node_account(path: Path) -> dict:
    """The node-traced report: kernels by stage, the host's waits, the overlaps."""
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
    kernels = []
    graph_of = []
    for i, s, e, g in db.execute(
        "SELECT demangledName, start, end, graphId FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        kernels.append((names[i], s, e))
        graph_of.append(g)
    copies = []
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in _tables(db):
            copies += db.execute(f"SELECT start, end FROM {table}").fetchall()
    api = [
        (names[i], s, e)
        for i, s, e in db.execute(
            "SELECT nameId, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    ]
    span_ns = db.execute("SELECT duration FROM ANALYSIS_DETAILS").fetchone()[0]

    by_kernel: dict[str, dict] = {}
    by_stage: dict[str, list[tuple[int, int]]] = {}
    by_graph_stage: dict[str, dict[str, float]] = {}
    by_graph_steps: dict[str, int] = {}
    stage_cache: dict[str, str] = {}
    for (name, s, e), g in zip(kernels, graph_of, strict=True):
        stage = stage_cache.get(name)
        if stage is None:
            stage = stage_cache[name] = stage_of(name)
        cell = by_graph_stage.setdefault(str(g), {})
        cell[stage] = cell.get(stage, 0.0) + (e - s) / 1e9
        if name.split("(")[0].endswith("close_step_kernel"):
            by_graph_steps[str(g)] = by_graph_steps.get(str(g), 0) + 1
        short = name.split("(")[0]
        row = by_kernel.setdefault(
            short, {"stage": stage, "count": 0, "ns": 0, "each": []}
        )
        row["count"] += 1
        row["ns"] += e - s
        row["each"].append(e - s)
        by_stage.setdefault(stage, []).append((s, e))
    for row in by_kernel.values():
        row["median_us"] = statistics.median(row.pop("each")) / 1e3

    api_by_name: dict[str, dict] = {}
    waits: list[tuple[int, int]] = []
    calls: list[tuple[int, int]] = []
    for name, s, e in api:
        short = name.split("_v")[0]
        row = api_by_name.setdefault(short, {"count": 0, "ns": 0})
        row["count"] += 1
        row["ns"] += e - s
        calls.append((s, e))
        if short in WAITS:
            waits.append((s, e))
    device = _union([(s, e) for _, s, e in kernels] + copies)
    kernels_only = _union([(s, e) for _, s, e in kernels])
    waits_u = _union(waits)
    calls_u = _union(calls)
    first = min(s for s, _ in calls_u) if calls_u else 0
    last = max(e for _, e in calls_u) if calls_u else span_ns
    span = [(0, span_ns)]
    not_waiting = []
    cursor = 0
    for s, e in waits_u:
        if s > cursor:
            not_waiting.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < span_ns:
        not_waiting.append((cursor, span_ns))

    stages = {}
    for stage, intervals in by_stage.items():
        u = _union(intervals)
        stages[stage] = {
            "kernel_seconds": sum(e - s for s, e in intervals) / 1e9,
            "busy_seconds": _length(u) / 1e9,
            "while_host_waits_seconds": _intersect(u, waits_u) / 1e9,
            "kernels": sum(1 for _ in intervals),
        }
    return {
        "report": str(path),
        "dropped_records": _dropped(db, names),
        "span_seconds": span_ns / 1e9,
        "cuda_calls_first_to_last_seconds": (last - first) / 1e9,
        "kernels": len(kernels),
        "kernel_seconds": sum(e - s for _, s, e in kernels) / 1e9,
        "device_busy_seconds": _length(device) / 1e9,
        "kernels_busy_seconds": _length(kernels_only) / 1e9,
        "copies": len(copies),
        "host_waiting_seconds": _length(waits_u) / 1e9,
        "host_in_cuda_calls_seconds": _length(calls_u) / 1e9,
        "host_own_seconds": (span_ns - _length(waits_u)) / 1e9,
        "device_busy_while_host_waits_seconds": _intersect(device, waits_u) / 1e9,
        "device_busy_while_host_works_seconds": _intersect(device, not_waiting) / 1e9,
        "device_idle_while_host_works_seconds": (
            _length(not_waiting) - _intersect(device, not_waiting)
        )
        / 1e9,
        "host_waits_device_idle_seconds": (
            _length(waits_u) - _intersect(device, waits_u)
        )
        / 1e9,
        "span_check": _length(span) / 1e9,
        "stages": stages,
        "by_graph_stage": by_graph_stage,
        "by_graph_steps": by_graph_steps,
        "by_kernel": {
            k: {**v, "seconds": v.pop("ns") / 1e9} for k, v in by_kernel.items()
        },
        "api": {
            k: {"count": v["count"], "seconds": v["ns"] / 1e9}
            for k, v in api_by_name.items()
        },
    }


def _graph_account(path: Path) -> dict:
    """The graph-traced report: the graphs' time on the device, the node tracing's measure."""
    db = sqlite3.connect(path)
    tables = _tables(db)
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
    out: dict = {
        "report": str(path),
        "tables": sorted(t for t in tables if "GRAPH" in t),
        "dropped_records": _dropped(db, names),
    }
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
        rows = db.execute(
            "SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
        ).fetchall()
        out["graph_launches"] = len(rows)
        out["graph_seconds"] = sum(e - s for s, e in rows) / 1e9
        out["graph_busy_seconds"] = _length(_union(rows)) / 1e9
        out["by_graph"] = [
            {
                "graph": g,
                "launches": n,
                "seconds": s / 1e9,
                "first": a / 1e9,
                "last": b / 1e9,
            }
            for g, n, s, a, b in db.execute(
                "SELECT graphId, count(*), sum(end - start), min(start), max(end) "
                "FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE GROUP BY graphId ORDER BY min(start)"
            )
        ]
    kernels = (
        db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables
        else []
    )
    out["kernels_outside_graphs"] = len(kernels)
    out["kernel_seconds_outside_graphs"] = sum(e - s for s, e in kernels) / 1e9
    span_ns = db.execute("SELECT duration FROM ANALYSIS_DETAILS").fetchone()[0]
    out["span_seconds"] = span_ns / 1e9
    # The run divided as the node account divides it, on records that are whole:
    # the device busy in a graph, a kernel outside one or a copy; the host in the
    # CUDA calls that wait, and outside them.
    graphs = (
        db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchall()
        if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables
        else []
    )
    copies = []
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            copies += db.execute(f"SELECT start, end FROM {table}").fetchall()
    device = _union(graphs + kernels + copies)
    api_by_name: dict[str, dict] = {}
    waits: list[tuple[int, int]] = []
    for i, s, e in db.execute(
        "SELECT nameId, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        short = names[i].split("_v")[0]
        row = api_by_name.setdefault(short, {"count": 0, "seconds": 0.0})
        row["count"] += 1
        row["seconds"] += (e - s) / 1e9
        if short in WAITS:
            waits.append((s, e))
    waits_u = _union(waits)
    not_waiting = []
    cursor = 0
    for s, e in waits_u:
        if s > cursor:
            not_waiting.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < span_ns:
        not_waiting.append((cursor, span_ns))
    out["division"] = {
        "device_busy_seconds": _length(device) / 1e9,
        "host_waiting_seconds": _length(waits_u) / 1e9,
        "host_own_seconds": (span_ns - _length(waits_u)) / 1e9,
        "device_busy_while_host_waits_seconds": _intersect(device, waits_u) / 1e9,
        "device_busy_while_host_works_seconds": _intersect(device, not_waiting) / 1e9,
        "device_idle_while_host_works_seconds": (
            _length(not_waiting) - _intersect(device, not_waiting)
        )
        / 1e9,
        "host_waits_device_idle_seconds": (
            _length(waits_u) - _intersect(device, waits_u)
        )
        / 1e9,
    }
    out["api"] = api_by_name
    return out


def _phases(graph: dict, flow: list[dict], march: list[dict]) -> list[dict]:
    """The graph-traced run's timeline in phases, each its span and its device time."""
    start = min(g["first"] for g in flow)
    flow_end = max(g["last"] for g in flow)
    rows = [
        {
            "phase": "start-up, to the flow solve's first launch",
            "from": 0.0,
            "to": start,
            "device_seconds": 0.0,
        },
        {
            "phase": "the flow solve",
            "from": start,
            "to": flow_end,
            "device_seconds": sum(g["seconds"] for g in flow),
        },
    ]
    previous = flow_end
    for k, g in enumerate(march):
        rows.append(
            {
                "phase": f"the march's interval {k + 1}",
                "from": previous,
                "to": g["last"],
                "device_seconds": g["seconds"],
            }
        )
        previous = g["last"]
    rows.append(
        {
            "phase": "the end: the last frame, the run file",
            "from": previous,
            "to": graph["span_seconds"],
            "device_seconds": 0.0,
        }
    )
    for r in rows:
        r["seconds"] = r["to"] - r["from"]
        r["host_seconds"] = r["seconds"] - r["device_seconds"]
    return rows


def interval_steps() -> list[int]:
    """The march's steps in each interval: each step's time in the plain run's file,
    the intervals split at the release's start and end (the scenario's event)."""
    import h5py
    import yaml

    event = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["scenario"]["events"][0]
    edges = (event["start"], event["start"] + event["duration"])
    with h5py.File(RESULTS / "files" / "plain_1" / f"{NAME}.h5", "r") as f:
        times = f["transport/sensors/times"][1:]
    return [
        int((times <= edges[0]).sum()),
        int(((times > edges[0]) & (times <= edges[1])).sum()),
        int((times > edges[1]).sum()),
    ]


def account() -> None:
    """The account and the bounds, from the runs' records and the two reports."""
    runs_record = json.loads((RESULTS / "runs.json").read_text(encoding="utf-8"))
    plain = [
        runs_record["runs"][w]["wall_seconds"] for w in WAYS if w.startswith("plain")
    ]
    wall = statistics.median(plain)
    node = _node_account(LINUX / "nsys_node.sqlite")
    graph = _graph_account(LINUX / "nsys_graph.sqlite")
    # The flow solve's graphs are launched once an outer iteration; the outer count
    # is the stopping rule's median kernel's count in the node trace, which is
    # whole for the flow solve (its records precede the march's, which are dropped).
    outer = sum(
        v["count"] for k, v in node["by_kernel"].items() if k.endswith("median_kernel")
    )
    flow_graphs = [g for g in graph["by_graph"] if g["launches"] == outer]
    march_graphs = sorted(
        (g for g in graph["by_graph"] if g["launches"] != outer),
        key=lambda g: g["first"],
    )
    window_accounts = {
        name: _node_account(LINUX / f"window_{name}.sqlite") for name in WINDOWS
    }
    stages = {k: dict(v) for k, v in node["stages"].items() if k not in MARCH_STAGES}
    # The march's graphs in the windows: those whose kernels include a march stage,
    # pooled over the windows, in the order of their ids, one an interval.
    pooled: dict[int, dict[str, float]] = {}
    pooled_steps: dict[int, int] = {}
    for w in window_accounts.values():
        for g, row in w["by_graph_stage"].items():
            if g == "None" or not any(stage in MARCH_STAGES for stage in row):
                continue
            cell = pooled.setdefault(int(g), {})
            for stage, sec in row.items():
                cell[stage] = cell.get(stage, 0.0) + sec
            pooled_steps[int(g)] = pooled_steps.get(int(g), 0) + w[
                "by_graph_steps"
            ].get(g, 0)
    steps = interval_steps()
    window_graphs = sorted(pooled)
    if len(window_graphs) != INTERVALS or len(march_graphs) != INTERVALS:
        raise SystemExit(
            f"the windows hold the march's graphs {window_graphs} and the graph trace "
            f"{[g['graph'] for g in march_graphs]}: {INTERVALS} each are needed"
        )
    march: list[dict] = []
    # Beside it, the march's stages read as shares of each interval's graph time,
    # which counts the graphs' own time between nodes with the kernels.
    by_graph_time: dict[str, float] = {}
    for interval, (g, wg) in enumerate(zip(march_graphs, window_graphs, strict=True)):
        total = sum(pooled[wg].values())
        per_step = {stage: sec / pooled_steps[wg] for stage, sec in pooled[wg].items()}
        for stage, sec in pooled[wg].items():
            by_graph_time[stage] = (
                by_graph_time.get(stage, 0.0) + sec / total * g["seconds"]
            )
        estimate = {stage: sec * steps[interval] for stage, sec in per_step.items()}
        march.append(
            {
                "interval": interval,
                "graph": g,
                "window_graph": wg,
                "window_kernel_seconds": total,
                "window_steps": pooled_steps[wg],
                "steps": steps[interval],
                "shares": {stage: sec / total for stage, sec in pooled[wg].items()},
                "kernel_seconds": sum(estimate.values()),
            }
        )
        for stage, sec in estimate.items():
            row = stages.setdefault(
                stage,
                {"kernel_seconds": 0.0, "while_host_waits_seconds": 0.0, "kernels": 0},
            )
            row["kernel_seconds"] += sec
            # A march chunk is one launch the host waits for whole: its device time
            # is time the host waits.
            row["while_host_waits_seconds"] += sec
    bounds = {}
    bounds_by_graph_time = {}
    for group in (*[(c,) for c in CANDIDATES], CANDIDATES):
        key = "+".join(group)
        sec = sum(
            by_graph_time[c]
            if c in MARCH_STAGES
            else stages.get(c, {}).get("kernel_seconds", 0.0)
            for c in group
        )
        bounds_by_graph_time[key] = {"seconds": sec, "bound1": sec / wall}
    for group in (*[(c,) for c in CANDIDATES], CANDIDATES):
        key = "+".join(group)
        kernel = sum(stages.get(c, {}).get("kernel_seconds", 0.0) for c in group)
        waiting = sum(
            stages.get(c, {}).get("while_host_waits_seconds", 0.0) for c in group
        )
        bounds[key] = {
            "kernel_seconds": kernel,
            "bound1": kernel / wall,
            "while_host_waits_seconds": waiting,
            "bound1_critical": waiting / wall,
            "reaches_margin": kernel / wall >= MARGIN,
        }
    record = {
        "unprofiled_wall_seconds": plain,
        "wall_seconds": wall,
        "margin": MARGIN,
        "outer": outer,
        "flow_graphs": flow_graphs,
        "phases": _phases(graph, flow_graphs, march_graphs),
        "march": march,
        "stages": stages,
        "windows": {
            name: {k: v for k, v in w.items() if k not in ("by_kernel", "api")}
            | {"by_kernel": w["by_kernel"]}
            for name, w in window_accounts.items()
        },
        "node": node,
        "graph": graph,
        "bounds": bounds,
        "bounds_by_graph_time": bounds_by_graph_time,
        "stage_rules": [[s, ns, list(n) if n else None] for s, ns, n in STAGES],
    }
    (RESULTS / "account.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    for key, b in bounds.items():
        print(
            f"{key}: {b['kernel_seconds']:.2f} s, bound 1 {b['bound1']:.3f}, "
            f"critical {b['bound1_critical']:.3f}"
        )
    print("stages:", {k: round(v["kernel_seconds"], 2) for k, v in stages.items()})


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the subcommand."""
    argv = sys.argv[1:] if argv is None else argv
    commands = {"runs": runs, "windows": windows, "account": account}
    if len(argv) != 1 or argv[0] not in commands:
        raise SystemExit(f"usage: account106.py {'|'.join(commands)}")
    commands[argv[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
