"""Prompt 106b's wall of record: the 320x120 dust release under cuda, five times, three clocks.

    python docs/reports/probe106/wall106b.py walls
    python docs/reports/probe106/wall106b.py windows
    python docs/reports/probe106/wall106b.py bounds

Run under WSL2 with the Linux environment and the installed ``_cfdcore`` (the
build of record), from the checkout, alone on the device.

- ``walls``: the scenario of round 0's account (105b's T18) through
  ``scripts/run_scenario.py``, unprofiled, five times one after another, the
  device held busy a second before each and its clocks sampled throughout. Before
  each run: the uptime, every Windows process using more than a tenth of a core
  over a sampled second, the device's users (``nvidia-smi.exe``); while another
  program is on the device the probe waits. Each wall is read on Windows' clock
  (``[DateTime]::UtcNow.Ticks`` through ``powershell.exe`` just before the launch
  and just after the exit; the calls' own spans bracket the reading), on
  ``time.perf_counter`` and on ``time.time``; a thread samples ``time.time()`` against
  ``time.perf_counter()`` every 100 ms and every step of WSL2's real-time clock of
  more than 50 ms is recorded. Each run file is compared with T18's by dataset.
  Into ``results/builder106b/wall/walls.json``.
- ``windows``: round 0's four node-traced windows of the march
  (``account106.WINDOWS``), their delays scaled by this session's median wall over
  round 0's, made again in the same session; into ``results/builder106b/wall/``.
- ``bounds``: bound 1 of each candidate and of the three together, round 0's
  kernel seconds (T8b, ``results/builder106/account/account.json``) over each wall
  and over the median of Windows' clock; beside it the march's stages from this
  session's windows by round 0's method (each interval's kernel time a step times
  its steps). Into ``results/builder106b/wall/bounds.json``.
"""

import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106b" / "wall"
LINUX = Path.home() / "scratch106b" / "wall"
ROUND0 = ROOT / "results" / "builder106" / "account"
RUNS = 5
MARGINS = {"a quarter of the run's time": 0.25, "a speed of 1.25": 0.20}
STEP_SECONDS = 0.05

sys.path.insert(0, str(HERE))
import account106  # noqa: E402 -- the probe beside this one, on the path just above

account106.RESULTS = RESULTS
account106.LINUX = LINUX


def powershell(script: str) -> str:
    """Run a PowerShell script on the Windows side and return its output."""
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.replace("\r", "").strip()


def windows_ticks() -> dict:
    """Windows' clock in 100 ns ticks, with the perf_counter span of the call around it."""
    before = time.perf_counter()
    ticks = int(powershell("[DateTime]::UtcNow.Ticks"))
    return {"ticks": ticks, "call": [before, time.perf_counter()]}


def machine_state() -> dict:
    """The uptime, the Windows processes over a tenth of a core, the device's users."""
    script = (
        "$b = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime;"
        " 'boot ' + $b.ToString('o');"
        " 'uptime_hours ' + [math]::Round(((Get-Date) - $b).TotalHours, 2);"
        " $s = Get-Counter '\\Process(*)\\% Processor Time' -SampleInterval 1 -MaxSamples 1"
        " -ErrorAction SilentlyContinue;"
        " $s.CounterSamples | Where-Object { $_.InstanceName -notin '_total','idle'"
        " -and $_.CookedValue -gt 10 } | Sort-Object CookedValue -Descending"
        " | ForEach-Object { 'process {0} {1:N0}' -f $_.InstanceName, $_.CookedValue };"
        " 'on_mains ' + ((Get-CimInstance Win32_Battery).BatteryStatus -eq 2)"
    )
    lines = powershell(script).splitlines()
    state: dict = {"processes": []}
    for line in lines:
        key, _, value = line.partition(" ")
        if key == "process":
            state["processes"].append(value)
        elif key:
            state[key] = value
    state["device_users"] = account106.device_users()
    state["wsl_uptime_seconds"] = float(
        Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
    )
    return state


class ClockSteps:
    """Samples time.time() against time.perf_counter() and records the steps between."""

    def __init__(self) -> None:
        self.samples = 0
        self.steps: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        last = time.time() - time.perf_counter()
        while not self._stop.wait(0.1):
            offset = time.time() - time.perf_counter()
            self.samples += 1
            if abs(offset - last) > STEP_SECONDS:
                self.steps.append(
                    {"at_perf": time.perf_counter(), "step_seconds": offset - last}
                )
            last = offset

    def __enter__(self) -> "ClockSteps":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def walls() -> None:
    """The five unprofiled runs, alone, clocked on three clocks."""
    probe90, probe102, probe105 = account106._probes()
    LINUX.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    record: dict = {"windows_before": probe90.windows_load(), "runs": {}}
    samples: list[dict] = []
    with probe105.sampled_clocks(samples):
        for k in range(1, RUNS + 1):
            way = f"plain_{k}"
            state = machine_state()
            while state["device_users"]:
                print(
                    "waiting: the device has users", state["device_users"], flush=True
                )
                time.sleep(30.0)
                state = machine_state()
            out = LINUX / way / f"{account106.NAME}.h5"
            probe102.fresh(out)
            held = probe105.hold_busy()
            log = RESULTS / f"{way}.log"
            with ClockSteps() as steps, log.open("w", encoding="utf-8") as sink:
                before = windows_ticks()
                start = time.time()
                started = time.perf_counter()
                done = subprocess.run(
                    account106._command("plain", out),
                    cwd=ROOT,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                    check=False,
                )
                wall = time.perf_counter() - started
                end = time.time()
                after = windows_ticks()
            windows_wall = (after["ticks"] - before["ticks"]) / 1e7
            # The Windows readings lie inside their calls: the run's wall on
            # Windows' clock is bracketed by the calls' spans.
            slack = (before["call"][1] - before["call"][0]) + (
                after["call"][1] - after["call"][0]
            )
            record["runs"][way] = {
                "exit": done.returncode,
                "windows_wall_seconds": windows_wall,
                "windows_bracket_seconds": slack,
                "perf_counter_wall_seconds": wall,
                "time_wall_seconds": end - start,
                "launch_to_first_tick_seconds": started - before["call"][1],
                "exit_to_second_tick_seconds": after["call"][0] - (started + wall),
                "clock_steps": steps.steps,
                "clock_step_samples": steps.samples,
                "held_seconds": held,
                "window": [start, end],
                "state_before": state,
            }
            print(
                way,
                done.returncode,
                f"windows {windows_wall:.2f} perf {wall:.2f} time {end - start:.2f}",
                f"steps {len(steps.steps)}",
                flush=True,
            )
            copy_to = RESULTS / "files" / way
            copy_to.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-p", str(out), str(copy_to / out.name)], check=True)
    record["windows_after"] = probe90.windows_load()
    probe105.attach_clocks(record, samples)
    for way in record["runs"]:
        d = probe102.difference(
            RESULTS / "files" / way / f"{account106.NAME}.h5", account106.T18_RUN
        )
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
    (RESULTS / "walls.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", RESULTS / "walls.json")


def windows() -> None:
    """Round 0's windows again in this session, their delays scaled by the median wall."""
    walls_record = json.loads((RESULTS / "walls.json").read_text(encoding="utf-8"))
    median = statistics.median(
        r["windows_wall_seconds"] for r in walls_record["runs"].values()
    )
    round0 = json.loads((ROUND0 / "account.json").read_text(encoding="utf-8"))
    scale = median / round0["wall_seconds"]
    account106.WINDOWS = {
        name: (round(delay * scale, 1), duration)
        for name, (delay, duration) in account106.WINDOWS.items()
    }
    print("windows", account106.WINDOWS, flush=True)
    account106.windows()
    record = json.loads((RESULTS / "windows.json").read_text(encoding="utf-8"))
    record["scale"] = scale
    (RESULTS / "windows.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


def march_from_windows() -> dict | None:
    """The march's stages from this session's windows, by round 0's method."""
    windows_path = RESULTS / "windows.json"
    if not windows_path.exists():
        return None
    record = json.loads(windows_path.read_text(encoding="utf-8"))
    pooled: dict[int, dict[str, float]] = {}
    pooled_steps: dict[int, int] = {}
    for name in record["windows"]:
        w = account106._node_account(LINUX / f"window_{name}.sqlite")
        for g, row in w["by_graph_stage"].items():
            if g == "None" or not any(s in account106.MARCH_STAGES for s in row):
                continue
            cell = pooled.setdefault(int(g), {})
            for stage, sec in row.items():
                cell[stage] = cell.get(stage, 0.0) + sec
            pooled_steps[int(g)] = pooled_steps.get(int(g), 0) + w[
                "by_graph_steps"
            ].get(g, 0)
    graphs = sorted(pooled)
    # interval_steps reads the plain run's file under RESULTS/files/plain_1.
    steps = account106.interval_steps()
    out: dict = {"graphs": graphs, "steps": steps, "window_steps": [], "stages": {}}
    if len(graphs) != account106.INTERVALS:
        out["error"] = f"the windows hold {len(graphs)} of the march's graphs, not 3"
        return out
    for interval, g in enumerate(graphs):
        out["window_steps"].append(pooled_steps[g])
        for stage, sec in pooled[g].items():
            out["stages"][stage] = (
                out["stages"].get(stage, 0.0) + sec / pooled_steps[g] * steps[interval]
            )
    out["scale"] = record.get("scale")
    out["delays"] = {k: v["delay_duration"] for k, v in record["windows"].items()}
    out["dropped_records"] = {
        name: account106._node_account(LINUX / f"window_{name}.sqlite")[
            "dropped_records"
        ]
        for name in record["windows"]
    }
    return out


def bounds() -> None:
    """Bound 1 on each wall and on the median of Windows' clock, both readings."""
    walls_record = json.loads((RESULTS / "walls.json").read_text(encoding="utf-8"))
    round0 = json.loads((ROUND0 / "account.json").read_text(encoding="utf-8"))
    numerators = {key: row["kernel_seconds"] for key, row in round0["bounds"].items()}
    by_clock = {
        clock: [r[f"{clock}_wall_seconds"] for r in walls_record["runs"].values()]
        for clock in ("windows", "perf_counter", "time")
    }
    median = statistics.median(by_clock["windows"])
    out: dict = {
        "numerators_round0": numerators,
        "walls": by_clock,
        "median_windows_wall": median,
        "bounds": {},
    }
    for key, sec in numerators.items():
        each = [sec / w for w in by_clock["windows"]]
        out["bounds"][key] = {
            "kernel_seconds": sec,
            "bound1_median": sec / median,
            "bound1_range": [min(each), max(each)],
            "reaches": {name: sec / median >= m for name, m in MARGINS.items()},
            "removed_needed": {name: m / (sec / median) for name, m in MARGINS.items()},
        }
    march = march_from_windows()
    out["march_from_windows"] = march
    if march and march.get("stages"):
        flux = march["stages"].get("flux", 0.0)
        sweeps = march["stages"].get("sweeps", 0.0)
        vcycle = numerators["vcycle"]
        out["bounds_this_session"] = {
            "flux": flux / median,
            "sweeps": sweeps / median,
            "vcycle": vcycle / median,
            "flux+sweeps+vcycle": (flux + sweeps + vcycle) / median,
        }
    (RESULTS / "bounds.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for key, b in out["bounds"].items():
        print(
            f"{key}: {b['kernel_seconds']:.2f} s, bound 1 {b['bound1_median']:.3f} "
            f"({b['bound1_range'][0]:.3f} to {b['bound1_range'][1]:.3f})"
        )
    print("this session:", out.get("bounds_this_session"))


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the subcommand."""
    argv = sys.argv[1:] if argv is None else argv
    commands = {"walls": walls, "windows": windows, "bounds": bounds}
    if len(argv) != 1 or argv[0] not in commands:
        raise SystemExit(f"usage: wall106b.py {'|'.join(commands)}")
    commands[argv[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
