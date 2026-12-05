"""Prompt 105's tables, generated from the records in results/builder105/.

    python docs/reports/probe105/tables105.py           # writes tables105.md
    python docs/reports/probe105/tables105.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_device_flow.md``'s results is a cell of these
tables. The predictions are scored here by the rules committed before the runs
(the report's "How they are scored"). A record made at another commit than its
group's commit of record (``RUN_COMMITS``, ``SUITES_COMMIT``, ``TIMING_COMMIT``) is refused.
"""

import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder105"
OUT = HERE / "tables105.md"
CASES94 = ("product80", "vents80", "annex216", "backstep", "product80_umist")
CASES95 = ("product80", "product160", "cavity40", "door80")
SIDES = ("core", "cuda")
SCENARIOS = (
    "clean80",
    "door80",
    "dust80",
    "breach80",
    "seal80",
    "clean320",
    "door320",
    "dust320",
    "breach320",
    "seal320",
)
GRIDS = ("80x30", "160x60", "320x120")
WAYS = ("core", "cuda", "cuda_host")
WAY_NAMES = {
    "core": "`core`",
    "cuda": "`cuda`, the pseudo-inverse on the device",
    "cuda_host": "`cuda`, the pseudo-inverse on the host",
}
# The timing of record is process 1's alone: the second process was disturbed
# twice and could not be made again on a quiet machine (T8c).
PROCESSES = (1,)
STREAMS = (0, 1)
# The commits the records were made at. A record names the head when it finished.
# The runs and the replays were made while three commits followed one another, none
# of which changes what a run executes: ebfc790 (the probe, and a docstring of the
# product's factory), 3f03d8c (a comment in flow.hpp) and c524f3d (the probe's
# replay of the laminar cavity's window, rerun after it). The module of every run is
# the build of record's, made from c6e045a's core, which those commits do not touch
# but for that comment. The comparison (compare.json) and the suites were made at
# SUITES_COMMIT, whose changes after c524f3d are the
# probe's warm replays and end-to-end run (3751c19), documentation (6e41ca5: the
# ADRs, SYSTEM.md and three modules' docstrings) and prompt 103's stale device tests
# (fcb8fd2). The first record of the suites, at 6e41ca5, which found those tests, is
# in results/builder105/suites_first/ (T10b). The plants' records name no commit:
# each stream copied the working tree when it began (between c524f3d and 6e41ca5),
# whose code under core/ and src/ was c6e045a's but for comments and docstrings.
RUN_COMMITS = ("ebfc790", "3f03d8c", "c524f3d")
SUITES_COMMIT = "fcb8fd2"
# The timing of record (T7, T7b, T8) was made at
# eb52553, whose changes after fcb8fd2 are the probe's alone: dcdacae copies the
# end-to-end run's files into the checkout for prompt 102's comparator, and eb52553
# sends nvidia-smi's samples to a file. The first timing record, at fcb8fd2, is in
# results/builder105/timing_first/ (T8b): its times are read, its clocks are not,
# since its sampler stopped after about two minutes when its pipe filled.
TIMING_COMMIT = "eb52553"
# The end-to-end run alone (T11), at dcdacae, before the sampler was fixed.
E2E_COMMIT = "dcdacae"
FIRST = RESULTS / "timing_first"
# The first attempt at process 2, at TIMING_COMMIT, disturbed by another program's
# work on the device and by Windows' Disk Cleanup (T8c).
DISTURBED = RESULTS / "timing_disturbed"
# Prediction (d)'s threshold: the CPU core's time at least this many times the faster form's.
D_RATIO = 2.0


def read_json(name: str) -> dict:
    """A record."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def record_commit(record: dict) -> str:
    """The commit a record names, in its environment or at its top."""
    environment = record.get("environment", record)
    return str(environment.get("commit", ""))


def run_records() -> list[str]:
    """Every record of the runs and replays, whose commit is one of RUN_COMMITS."""
    names = ["replay94.json", "cavity.json"]
    names += [f"replay95_{c}.json" for c in CASES95]
    names += [f"runs/{s}/{n}.json" for s in SIDES for n in SCENARIOS]
    names += [
        "runs/restart/door80_c1000.json",
        "runs/restart/door80_c1000_restart.json",
    ]
    names += ["runs/restart_steady/door80_c1000_steady.json"]
    return names


def check_commits() -> list[str]:
    """The records made at another commit than their group's."""
    wrong = []
    for name in run_records():
        made = record_commit(read_json(name))
        if not made.startswith(RUN_COMMITS):
            wrong.append(f"{name}: {made}")
    made = record_commit(read_json("compare.json"))
    if not made.startswith(SUITES_COMMIT):
        wrong.append(f"compare.json: {made}")
    for name in (f"timing_{p}.json" for p in PROCESSES):
        made = record_commit(read_json(name))
        if not made.startswith(TIMING_COMMIT):
            wrong.append(f"{name}: {made}")
    made = record_commit(read_json("end_to_end.json"))
    if not made.startswith(E2E_COMMIT):
        wrong.append(f"end_to_end.json: {made}")
    made = record_commit(json.loads((DISTURBED / "timing_2.json").read_text("utf-8")))
    if not made.startswith(TIMING_COMMIT):
        wrong.append(f"timing_disturbed/timing_2.json: {made}")
    for p in PROCESSES:
        made = record_commit(
            json.loads((FIRST / f"timing_{p}.json").read_text("utf-8"))
        )
        if not made.startswith(SUITES_COMMIT):
            wrong.append(f"timing_first/timing_{p}.json: {made}")
    suites = (RESULTS / "suites" / "suites.log").read_text(encoding="utf-8").split()
    if not suites or not suites[0].startswith(SUITES_COMMIT):
        wrong.append(f"suites/suites.log: {suites[:1]}")
    # Round 1: the suites at ROUND1_COMMIT, the reruns and the end-to-end run at
    # ROUND1_RUNS_COMMIT.
    suites = (ROUND1 / "suites" / "suites.log").read_text(encoding="utf-8").split()
    if not suites or not suites[0].startswith(ROUND1_COMMIT):
        wrong.append(f"builder105b/suites/suites.log: {suites[:1]}")
    for name in ("rerun.json", "end_to_end.json"):
        made = record_commit(json.loads((ROUND1 / name).read_text(encoding="utf-8")))
        if not made.startswith(ROUND1_RUNS_COMMIT):
            wrong.append(f"builder105b/{name}: {made}")
    return wrong


def verdict(holds: bool) -> str:
    """A prediction's verdict."""
    return "HOLDS" if holds else "FAILS"


def seconds(s: float) -> str:
    """Seconds to two places."""
    return f"{s:.2f}"


# ---------------------------------------------------------------------------
# The records read once


def replay94_cases() -> list[dict]:
    """Prompt 94's captured calls, case by case."""
    return read_json("replay94.json")["cases"]


def replay95_cases() -> list[dict]:
    """Prompt 95's captured solves, case by case."""
    return [read_json(f"replay95_{c}.json") for c in CASES95]


def timing_rows(where: Path = RESULTS) -> list[tuple[int, str, int, dict[str, dict]]]:
    """(process, grid, round, rows by way) for every timed round."""
    out = []
    for p in PROCESSES:
        record = json.loads((where / f"timing_{p}.json").read_text(encoding="utf-8"))
        for grid in GRIDS:
            for r, round_ in enumerate(record["grids"][grid]):
                out.append((p, grid, r, {row["way"]: row for row in round_["rows"]}))
    return out


def replay_rows(where: Path = RESULTS) -> list[tuple[int, str, int, dict[str, dict]]]:
    """(process, grid, round, rows by way) for every warm replay."""
    out = []
    for p in PROCESSES:
        record = json.loads((where / f"timing_{p}.json").read_text(encoding="utf-8"))
        for grid in GRIDS:
            for r, reps in enumerate(record["replays"][grid]):
                out.append((p, grid, r, {row["way"]: row for row in reps}))
    return out


def plants() -> list[dict]:
    """Every plant's record, the streams' controls first."""
    out = []
    for s in STREAMS:
        out += read_json(f"plants_{s}.json")["plants"]
    return out


def junit_counts(path: Path) -> dict[str, int]:
    """A JUnit report's counts, its suites summed."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for s in suites:
        for key in out:
            out[key] += int(s.get(key, 0))
    return out


# ---------------------------------------------------------------------------
# The tables


def predictions() -> list[str]:
    """T0: the predictions, scored."""
    r94 = replay94_cases()
    r95 = replay95_cases()
    states = [s for c in r95 for s in c["states"]]
    gtest = junit_counts(RESULTS / "suites" / "gtest_105.xml")
    parity = junit_counts(RESULTS / "suites" / "parity_cuda.xml")
    a_holds = bool(
        all(c["equal"] == c["calls"] for c in r94)
        and all(s["equal"] for s in states)
        and gtest["failures"] + gtest["errors"] == 0
        and parity["failures"] + parity["errors"] == 0
    )
    compare = read_json("compare.json")
    cavity = read_json("cavity.json")
    b_pairs = compare["b"]
    b_holds = bool(all(p["holds"] for p in b_pairs) and cavity["equal"])
    restarts = compare["c"]
    c_holds = bool(all(r["holds"] for r in restarts.values()))
    ratios = []
    for _p, grid, _r, rows in timing_rows():
        if grid == "320x120":
            faster = min(rows["cuda"]["seconds"], rows["cuda_host"]["seconds"])
            ratios.append(rows["core"]["seconds"] / faster)
    d_holds = bool(ratios and all(x >= D_RATIO for x in ratios))
    return [
        "### T0. The predictions, scored by the rules committed with them",
        "",
        "| | Result | Verdict |",
        "|---|---|---|",
        f"| a | prompt 94's calls: {sum(c['equal'] for c in r94)} of "
        f"{sum(c['calls'] for c in r94)} equal in every output (T2); prompt 95's solves: "
        f"{sum(s['equal'] for s in states)} of {len(states)} flow states equal at every outer "
        f"iteration (T3); this pass's GoogleTests {gtest['failures'] + gtest['errors']} of "
        f"{gtest['tests']} failing, the device's parity modules "
        f"{parity['failures'] + parity['errors']} of {parity['tests']} failing (T10) "
        f"| {verdict(a_holds)} |",
        f"| b | {sum(p['holds'] for p in b_pairs)} of {len(b_pairs)} scenario pairs and the "
        f"cavity ({'equal' if cavity['equal'] else 'differs'}) as the rule allows (T4, T5) "
        f"| {verdict(b_holds)} |",
        f"| c | {sum(r['holds'] for r in restarts.values())} of {len(restarts)} restarts equal "
        f"the uninterrupted run (T6) | {verdict(c_holds)} |",
        f"| d | the CPU core's time over the faster form's on 320x120, by round: "
        f"{', '.join(f'{x:.2f}' for x in ratios)} (T7) | {verdict(d_holds)} |",
        "",
    ]


def machine() -> list[str]:
    """T1: the machine's state through the timings."""
    lines = [
        "### T1. The machine through the timings",
        "",
        "| Process | Device | Compute capability | BLAS threads | Finished | Clock samples "
        "| Windows before | Windows after |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in PROCESSES:
        record = read_json(f"timing_{p}.json")
        env = record["environment"]
        device = env["device"]
        threads = ", ".join(str(b["num_threads"]) for b in env["blas"])
        lines.append(
            f"| {p} | {device['name']} | {device['major']}.{device['minor']} | {threads} "
            f"| {env['finished']} | {record['clock_samples']} "
            f"| {'; '.join(record['windows_before'])} "
            f"| {'; '.join(record['windows_after'])} |"
        )
    lines.append("")
    return lines


def replay94_table() -> list[str]:
    """T2: prompt 94's captured turbulence and wall calls."""
    lines = [
        "### T2. Prompt 94's captured turbulence and wall calls, the CPU core against the device",
        "",
        "| Room | Cells | Variant | Scheme | Calls | Equal | Values differing | NaN pairs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in replay94_cases():
        differ = sum(
            sum(max(v, 0) for v in row[part].values())
            for row in c["rows"]
            for part in ("fields", "wall", "conditions")
        )
        nan_pairs = sum(row["nan_pairs"] for row in c["rows"])
        lines.append(
            f"| {c['case']} | {c['cells']:,} | {c['variant']} | {c['scheme']} | {c['calls']} "
            f"| {c['equal']} | {differ} | {nan_pairs} |"
        )
    lines.append("")
    return lines


def replay95_table() -> list[str]:
    """T3: prompt 95's captured solves, outer iteration by outer iteration."""
    lines = [
        "### T3. Prompt 95's captured solves, `core` against `cuda` at every outer iteration",
        "",
        "| Case | Flow states | Equal | Outer iterations compared | Stops | Window rows "
        "| Full windows | Estimates differing | First difference |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in replay95_cases():
        states = c["states"]
        stops = sorted({s["stop"][1] for s in states})
        first = next(
            (
                f"state {s['state']}, {s['first_difference']}"
                for s in states
                if s["first_difference"]
            ),
            "none",
        )
        lines.append(
            f"| {c['case']} | {len(states)} | {sum(s['equal'] for s in states)} "
            f"| {sum(s['iterations_compared'] for s in states):,} | {', '.join(stops)} "
            f"| {sum(s['window']['rows'] for s in states):,} "
            f"| {sum(s['window']['full_windows'] for s in states):,} "
            f"| {sum(s['window']['estimates_differing'] for s in states)} | {first} |"
        )
    lines.append("")
    return lines


def runs_table() -> list[str]:
    """T4: the scenario pairs, cuda against core."""
    compare = read_json("compare.json")
    lines = [
        "### T4. The five product scenarios on 80x30 and 320x120, `cuda` against `core`",
        "",
        "| Scenario | Datasets | Differing datasets | Differing attributes | Stage lists "
        "| Flow states | Outer counts equal | Sweeps equal | Holds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in compare["b"]:
        flows = p["flow states"]
        lines.append(
            f"| {p['name']} | {p['datasets']} | {', '.join(p['differing datasets']) or 'none'} "
            f"| {', '.join(p['differing attributes']) or 'none'} "
            f"| {' / '.join(str(s) for s in p['stages'])} | {len(flows[0])} "
            f"| {flows[0] == flows[1]} | {p['sweeps']['equal']} | {verdict(p['holds'])} |"
        )
    lines.append("")
    return lines


def cavity_table() -> list[str]:
    """T5: the cavity's steady solve."""
    c = read_json("cavity.json")
    differ = sum(max(v, 0) for v in c["differing"].values())
    return [
        "### T5. The 40x40 cavity's steady solve from rest, `cuda` against `core`",
        "",
        "| Cells | Outer (core) | Outer (cuda) | Stop | Values differing (u, v, p, "
        "residuals, rule's readings) | Seconds (core) | Seconds (cuda) | Equal |",
        "|---|---|---|---|---|---|---|---|",
        f"| {c['core']['cells']:,} | {c['core']['outer']} | {c['cuda']['outer']} "
        f"| {c['cuda']['stop']} | {differ} | {seconds(c['core']['seconds'])} "
        f"| {seconds(c['cuda']['seconds'])} | {c['equal']} |",
        "",
    ]


def restarts_table() -> list[str]:
    """T6: the two restarts against the uninterrupted cuda run."""
    compare = read_json("compare.json")
    lines = [
        "### T6. The door leak under `cuda`, restarted, against the uninterrupted run",
        "",
        "| Restarted from | Where | Exit | Datasets | Differing datasets | Differing attributes "
        "| Sweeps equal | Flow states (restarted / whole) | Holds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, r in compare["c"].items():
        record = r["record"]
        where = (
            f"outer iteration {record['steady_checkpoint_outer']} of the first flow solve"
            if "steady_checkpoint_outer" in record
            else f"step {record.get('checkpoint_step')}"
        )
        flows = r["flow states"]
        lines.append(
            f"| a {label} checkpoint | {where} | {record.get('exit')} | {r['datasets']} "
            f"| {', '.join(r['differing datasets']) or 'none'} "
            f"| {', '.join(r['differing attributes']) or 'none'} | {r['sweeps']['equal']} "
            f"| {len(flows[0])} / {len(flows[1])} | {verdict(r['holds'])} |"
        )
    lines.append("")
    return lines


def clocks_text(c: dict) -> str:
    """A solve's clocks: the SM clock's median and range, the utilisation's median."""
    if not c.get("samples"):
        return "no sample"
    return (
        f"{c['sm_median']:.0f} MHz ({c['sm_min']:.0f}-{c['sm_max']:.0f}), "
        f"{c['util_median']:.0f}%, {c['samples']} samples"
    )


def timing_table() -> list[str]:
    """T7 and T8: the steady solve from rest, each way, and the forms side by side."""
    rows = timing_rows()
    lines = [
        "### T7. The steady flow solve from rest of the dust release's first flow state, "
        "wall seconds",
        "",
        "| Grid | Process | Round | Way | Seconds | Outer | Stop | Fields' hash "
        "| Device's clocks (SM median, range; utilisation) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p, grid, r, by_way in rows:
        for way in WAYS:
            row = by_way[way]
            clocks = "" if way == "core" else clocks_text(row["clocks"])
            lines.append(
                f"| {grid} | {p} | {r} | {WAY_NAMES[way]} | {seconds(row['seconds'])} "
                f"| {row['outer']} | {row['stop']} | `{row['fields_sha256']}` | {clocks} |"
            )
    replays = replay_rows()
    lines += [
        "",
        "### T7b. Warm replays (check 103b): a solve's first 50 outer iterations from rest, "
        "five times over, milliseconds per outer iteration",
        "",
        "| Grid | Process | Round | Way | Median ms | Each repeat, s "
        "| Device's clocks (SM median, range; utilisation) |",
        "|---|---|---|---|---|---|---|",
    ]
    for p, grid, r, by_way in replays:
        for way in WAYS:
            row = by_way[way]
            clocks = "" if way == "core" else clocks_text(row["clocks"])
            lines.append(
                f"| {grid} | {p} | {r} | {WAY_NAMES[way]} | {row['per_outer'] * 1e3:.2f} "
                f"| {', '.join(seconds(t) for t in row['times'])} | {clocks} |"
            )
    lines += [
        "",
        "### T8. The two forms of the coarsest pseudo-inverse side by side (medians over "
        "every round of the timing of record)",
        "",
        "| Grid | `core` s | device form s | host form s | host over device "
        "| `core` over the faster | Same fields in every way | Replay ms an outer "
        "iteration: `core`, device form, host form |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for grid in GRIDS:
        mine = [by_way for _p, g, _r, by_way in rows if g == grid]
        med = {w: statistics.median(m[w]["seconds"] for m in mine) for w in WAYS}
        hashes = {m[w]["fields_sha256"] for m in mine for w in WAYS}
        warm = [by_way for _p, g, _r, by_way in replays if g == grid]
        per = {
            w: statistics.median(m[w]["per_outer"] for m in warm) * 1e3 for w in WAYS
        }
        lines.append(
            f"| {grid} | {seconds(med['core'])} | {seconds(med['cuda'])} "
            f"| {seconds(med['cuda_host'])} | {med['cuda_host'] / med['cuda']:.2f} "
            f"| {med['core'] / min(med['cuda'], med['cuda_host']):.2f} | {len(hashes) == 1} "
            f"| {per['core']:.2f}, {per['cuda']:.2f}, {per['cuda_host']:.2f} |"
        )
    lines += [
        "",
        "### T8b. The first timing record (results/builder105/timing_first/, at "
        "fcb8fd2), medians in seconds, beside the record's",
        "",
        "| Grid | Way | First record | Record | Replay ms, first record | Replay ms, record |",
        "|---|---|---|---|---|---|",
    ]
    first_rows = timing_rows(FIRST)
    first_replays = replay_rows(FIRST)
    for grid in GRIDS:
        for way in WAYS:
            a = statistics.median(
                m[way]["seconds"] for _p, g, _r, m in first_rows if g == grid
            )
            b = statistics.median(
                m[way]["seconds"] for _p, g, _r, m in rows if g == grid
            )
            ra = statistics.median(
                m[way]["per_outer"] for _p, g, _r, m in first_replays if g == grid
            )
            rb = statistics.median(
                m[way]["per_outer"] for _p, g, _r, m in replays if g == grid
            )
            lines.append(
                f"| {grid} | {WAY_NAMES[way]} | {seconds(a)} | {seconds(b)} "
                f"| {ra * 1e3:.2f} | {rb * 1e3:.2f} |"
            )
    disturbed = json.loads((DISTURBED / "timing_2.json").read_text(encoding="utf-8"))
    lines += [
        "",
        "### T8c. The first attempt at process 2 (results/builder105/timing_disturbed/), "
        "disturbed by another program's work on the device and by Windows' Disk Cleanup, "
        "seconds and ms an outer iteration",
        "",
        "| Grid | Round | `core` | device form | host form | Device form's SM clock, median "
        "and least |",
        "|---|---|---|---|---|---|",
    ]
    for grid in GRIDS:
        for r, round_ in enumerate(disturbed["grids"][grid]):
            by = {row["way"]: row for row in round_["rows"]}
            c = by["cuda"]["clocks"]
            lines.append(
                f"| {grid} | {r} | {seconds(by['core']['seconds'])} "
                f"| {seconds(by['cuda']['seconds'])} | {seconds(by['cuda_host']['seconds'])} "
                f"| {c['sm_median']:.0f}, {c['sm_min']:.0f} MHz |"
            )
        for r, reps in enumerate(disturbed["replays"][grid]):
            by = {row["way"]: row for row in reps}
            c = by["cuda"]["clocks"]
            lines.append(
                f"| {grid}, replay | {r} | {by['core']['per_outer'] * 1e3:.2f} "
                f"| {by['cuda']['per_outer'] * 1e3:.2f} | {by['cuda_host']['per_outer'] * 1e3:.2f} "
                f"| {c['sm_median']:.0f}, {c['sm_min']:.0f} MHz |"
            )
    lines += [
        "",
        f"Windows before: {'; '.join(disturbed['windows_before'])}. After: "
        f"{'; '.join(disturbed['windows_after'])}.",
        "",
    ]
    return lines


def end_to_end_table() -> list[str]:
    """T11: the 320x120 scenarios end to end through the script, wall seconds."""
    lines = [
        "### T11. The 320x120 scenarios end to end through the script, wall seconds",
        "",
        "| Scenario | How run | `core` | `cuda` | `core` over `cuda` |",
        "|---|---|---|---|---|",
    ]
    for name in SCENARIOS:
        if "320" not in name:
            continue
        core = read_json(f"runs/core/{name}.json")["wall_seconds"]
        cuda = read_json(f"runs/cuda/{name}.json")["wall_seconds"]
        lines.append(
            f"| {name} | the queue, two lanes at once, no clocks (T4 compares the files) "
            f"| {seconds(core)} | {seconds(cuda)} | {core / cuda:.2f} |"
        )
    e = read_json("end_to_end.json")
    core = e["runs"]["core"]["wall_seconds"]
    cuda = e["runs"]["cuda"]["wall_seconds"]
    lines += [
        f"| dust320 | alone, one after the other (`end_to_end.json`, at {E2E_COMMIT}) "
        f"| {seconds(core)} | {seconds(cuda)} | {core / cuda:.2f} |",
        "",
        "The run alone was written before its files were compared, and the comparison was "
        "stopped; its `cuda` run has "
        f"{e['runs']['cuda']['clocks']['samples']} clock samples, since its sampler wrote into "
        "a pipe that filled during the `core` run (T8b). Windows before: "
        f"{'; '.join(e['windows_before'])}. After: {'; '.join(e['windows_after'])}.",
        "",
    ]
    return lines


def plants_table() -> list[str]:
    """T9: the planted defects."""
    lines = [
        "### T9. The planted defects, each built in a copy of the checkout",
        "",
        "| Plant | What | Files | Caught | By | Failing tests |",
        "|---|---|---|---|---|---|",
    ]
    for p in plants():
        failing = []
        for key in (
            "gtest",
            "tests/test_core_cuda_turbulence.py",
            "tests/test_core_cuda_flow.py",
        ):
            failing += p.get(key, [])
        shown = ", ".join(f"`{f}`" for f in failing[:3])
        if len(failing) > 3:
            shown += f" and {len(failing) - 3} more"
        caught = (
            "the control, nothing failing" if p["name"] == "control" else p["caught"]
        )
        # Round 1's rule: a net that left no report crashed; it is no catch.
        if failing and all(f == "<no report>" for f in failing):
            caught = "False: crashed, no net left a report (round 1's rule; T15)"
        lines.append(
            f"| {p['name']} | {p['what']} | {', '.join(f'`{f}`' for f in p['files']) or 'none'} "
            f"| {caught} | {'; '.join(p['by']) or 'nothing'} | {shown or 'none'} |"
        )
    lines.append("")
    return lines


def suites_table() -> list[str]:
    """T10: the suites at the commit of record."""
    files = {
        "CTest, whole (CFD_CORE_CUDA=ON, -Werror, CFD_REQUIRE_CUDA=1)": "ctest.xml",
        "CTest, label cuda": "ctest_cuda.xml",
        "this pass's GoogleTests and the elementary functions'": "gtest_105.xml",
        "the device's parity modules (six)": "parity_cuda.xml",
        "pytest, Linux (WSL2), whole": "linux.xml",
        "pytest, Windows, whole": "windows.xml",
    }
    lines = [
        "### T10. The suites at the commit of record (CLAUDE.md's rule for changes under `core/`)",
        "",
        "| Suite | Tests | Failures | Errors | Skipped |",
        "|---|---|---|---|---|",
    ]
    for name, file in files.items():
        c = junit_counts(RESULTS / "suites" / file)
        lines.append(
            f"| {name} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    lines += ["", f"At commit {SUITES_COMMIT}.", ""]
    lines += [
        "### T10b. The first record of the suites, at 6e41ca5 (before prompt 103's stale "
        "device tests were corrected)",
        "",
        "| Suite | Tests | Failures | Errors | Skipped |",
        "|---|---|---|---|---|",
    ]
    for name, file in files.items():
        c = junit_counts(RESULTS / "suites_first" / file)
        lines.append(
            f"| {name} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    failing = []
    for case in (
        ET.parse(RESULTS / "suites_first" / "linux.xml").getroot().iter("testcase")
    ):
        if case.find("failure") is not None or case.find("error") is not None:
            failing.append(case.get("name"))
    lines += [
        "",
        f"The failing tests, all in `tests/test_core_cuda_pressure.py`: "
        f"{', '.join(f'`{n}`' for n in failing)}.",
        "",
    ]
    return lines


def section0_table() -> list[str]:
    """T12: section 0's plants in the device's elementary functions."""
    lines = [
        "### T12. Section 0's plants: the CTests of `test_elementary` against edits of the "
        "device form",
        "",
        "| Record | Plant | Edit | Caught | Failing tests |",
        "|---|---|---|---|---|",
    ]
    for record in ("plants_s0.json", "plants_s0_306.json"):
        for plant in read_json(record)["plants"]:
            edit = "; ".join(f"`{old}` to `{new}`" for _f, old, new in plant["edits"])
            lines.append(
                f"| {record} | {plant['name']} | {edit or 'none'} | {plant['caught']} "
                f"| {', '.join(f'`{f}`' for f in plant['failed']) or 'none'} |"
            )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Round 1 (prompt 105b): the records in results/builder105b/.

ROUND1 = ROOT / "results" / "builder105b"
# The suites, the reruns and the end-to-end run of round 1 were made at this commit;
# the commits after it change documents and the probes' plants alone. S6's runs
# name their trees (the head, the base, the fixed and restored copies) in T13.
ROUND1_COMMIT = "46b4dd5"
# The reruns and the end-to-end run were made at ae404a8, which corrects the path
# of the probe that makes them (rerun105.py) and changes nothing a run executes.
ROUND1_RUNS_COMMIT = "ae404a8"
# The conditions of S6's diagnosis, in the order of the plan, and what each ran.
SHARE_CONDITIONS = {
    "head_flow3": "1. the head (7585ed1), `test_core_cuda_flow.py`",
    "base_device3": "1. the base (`origin/main`, 4e19699), its four device modules",
    "fixed_flow3": "4. the fixed head (465d7de and the departures), the head's "
    "`test_core_cuda_flow.py`",
    "restored_flow3": "4. the fixed head with review S7's two idioms restored, the same module",
    "graphs_plain": "5. `graphs105 plain`: a graph of kernels, no conditional node",
    "graphs_while": "5. `graphs105 while`: a while node",
    "graphs_while_if": "5. `graphs105 while_if`: an IF node inside a while node",
    "graphs_nested": "5. `graphs105 nested`: a while node inside an IF node inside a while node",
    "graphs_nested_alone": "5. `graphs105 nested`, one process alone",
    "graphs_while_while": "5. `graphs105 while_while`: a while node inside a while node",
    "part_gtest_flow": "5. the `DeviceFlow` GoogleTests (the laminar and fixed chunks, no IF node)",
    "part_turbulence": "5. `test_core_cuda_turbulence.py` (the model's step graphs)",
    "part_pressure": "5. `test_core_cuda_pressure.py` (its steady solves through the flow solve)",
    "part_march": "5. `test_core_cuda_march.py` (the march alone)",
    "part_handover": "5. the hand-over test of `test_core_cuda_flow.py` (a short `cuda` run)",
    "part_device_form": "5. the flow module's whole solves, the pseudo-inverse on the device",
    "part_host_form": "5. the flow module's whole solves, the pseudo-inverse on the host",
}
SANITIZER_TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")


DEVICE_ERROR_MARKS = ("returned 719", "unspecified launch failure")


def share_records() -> list[dict]:
    """Every repetition of S6's conditions, in the order run, with its deaths.

    A death is a run of a process (its command once) whose output holds CUDA's
    error 719; the count is read from the processes' logs, which the record names.
    """
    lines = (ROUND1 / "share.jsonl").read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        deaths = 0
        for p in r["processes"]:
            text = (ROOT / p["log"]).read_text(encoding="utf-8", errors="replace")
            runs = text.split("=== run ")[1:]
            deaths += sum(any(m in run for m in DEVICE_ERROR_MARKS) for run in runs)
        r["deaths"] = deaths
        r["runs"] = sum(p["runs"] for p in r["processes"])
        out.append(r)
    return out


def share_table() -> list[str]:
    """T13: the driver's events with processes sharing the device."""
    lines = [
        "### T13. Test S6: three processes on the device at once, the driver's events "
        "(round 1)",
        "",
        "Each repetition is three processes started together, each repeating its command "
        "until at least 300 s have passed; the window is Windows' clock at its start and "
        "end; the events are the System log's `nvlddmkm` events in the window (13: "
        '"Graphics FECS Exception"; 153: "Error occurred on GPUID").',
        "",
        "| Condition | Rep | Window | Seconds | Runs a process | Event 13 | Event 153 "
        "| Runs that died (719) | Every run passed | Other processes on the device |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    totals: dict[str, list[int]] = {}
    for r in share_records():
        name = SHARE_CONDITIONS.get(r["tag"], r["tag"])
        runs = ", ".join(str(p["runs"]) for p in r["processes"])
        lines.append(
            f"| {name} | {r['rep']} | {r['start'][11:19]} to {r['end'][11:19]} "
            f"| {r['seconds']:.0f} | {runs} | {r['event13']} | {r['event153']} "
            f"| {r['deaths']} | {r['all_passed']} "
            f"| {', '.join(r['device_users_before']) or 'none'} |"
        )
        t = totals.setdefault(r["tag"], [0, 0, 0, 0, 0])
        t[0] += r["event13"]
        t[1] += round(r["seconds"])
        t[2] += r["deaths"]
        t[3] += 1
        t[4] += r["runs"]
    lines += [
        "",
        "| Condition | Repetitions | Seconds | Event 13 | Event 13 a minute | Runs "
        "| Runs that died (719) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, (events, secs, deaths, reps, runs) in totals.items():
        lines.append(
            f"| {SHARE_CONDITIONS.get(tag, tag)} | {reps} | {secs} | {events} "
            f"| {60.0 * events / secs:.1f} | {runs} | {deaths} |"
        )
    shared = [r for r in share_records() if r["n"] > 1]
    lines += [
        "",
        f"Over every condition of more than one process: {sum(r['runs'] for r in shared)} runs "
        f"in {sum(round(r['seconds']) for r in shared)} s, "
        f"{sum(r['deaths'] for r in shared)} of them died.",
        "",
    ]
    return lines


def sanitizer_table() -> list[str]:
    """T14: compute-sanitizer on the cuda GoogleTests of the model and the flow solve."""
    lines = [
        "### T14. compute-sanitizer on this pass's `cuda` GoogleTests, one process (round 1)",
        "",
        "| Build | Tool | Exit | Tests | The tool's summary |",
        "|---|---|---|---|---|",
    ]
    for log in sorted((ROUND1 / "sanitizer").glob("*.log")):
        build, tool = log.stem.rsplit("_", 1)
        text = log.read_text(encoding="utf-8", errors="replace")
        exit_line = [x for x in text.splitlines() if x.startswith("exit ")]
        code = exit_line[-1].split()[1] if exit_line else "none"
        summary = [x for x in text.splitlines() if "ERROR SUMMARY" in x]
        passed = [x for x in text.splitlines() if x.startswith("[  PASSED  ]")]
        failed = [
            x
            for x in text.splitlines()
            if x.startswith("[  FAILED  ]") and "," not in x
        ]
        tests = (passed[-1].replace("[  PASSED  ]", "").strip() if passed else "") + (
            f"; {failed[0].replace('[  FAILED  ]', '').strip()} failed"
            if failed
            else ""
        )
        said = summary[-1].replace("========= ", "") if summary else "no summary"
        lines.append(f"| {build} | {tool} | {code} | {tests or 'none'} | {said} |")
    lines.append("")
    return lines


def round1_plants() -> list[dict]:
    """Round 1's plants, the builder's set then the tester's, each stream's in order."""
    out = []
    for which in ("builder", "tester"):
        for path in sorted(ROUND1.glob(f"plants_{which}_*.json")):
            for p in json.loads(path.read_text(encoding="utf-8"))["plants"]:
                out.append({**p, "set": which})
    return out


def round1_plants_table() -> list[str]:
    """T15: round 1's plants, scored by the round's rule."""
    lines = [
        "### T15. The plants of round 1, the builder's and test 105's, scored by the new rule",
        "",
        "Caught: the build fails or a net fails an assertion. Crashed: a net left no report "
        "and none failed an assertion. Rerun: the only failures are device errors.",
        "",
        "| Set | Plant | What | Outcome | Caught by | Crashed nets | Device errors in "
        "| First failing tests |",
        "|---|---|---|---|---|---|---|---|",
    ]
    counts: dict[str, dict[str, int]] = {}
    for p in round1_plants():
        failing: list[str] = []
        for net in p.get("nets", {}).values():
            failing += net["assertions"]
        shown = ", ".join(f"`{f.split('::')[-1]}`" for f in failing[:2])
        if len(failing) > 2:
            shown += f" and {len(failing) - 2} more"
        outcome = (
            "the control, nothing failing" if p["name"] == "control" else p["outcome"]
        )
        lines.append(
            f"| {p['set']} | {p['name']} | {p['what']} | {outcome} "
            f"| {'; '.join(p['by']) or 'nothing'} | {', '.join(p.get('crashed_nets', [])) or 'none'} "
            f"| {', '.join(p.get('device_error_nets', [])) or 'none'} | {shown or 'none'} |"
        )
        if p["name"] != "control":
            c = counts.setdefault(p["set"], {})
            c[p["outcome"]] = c.get(p["outcome"], 0) + 1
    lines += ["", "| Set | Outcomes |", "|---|---|"]
    for which, c in counts.items():
        lines.append(
            f"| {which} | {', '.join(f'{k} {v}' for k, v in sorted(c.items()))} |"
        )
    lines.append("")
    return lines


def round1_suites_table() -> list[str]:
    """T16: the suites at round 1's head."""
    files = {
        "CTest, whole (CFD_CORE_CUDA=ON, -Werror, CFD_REQUIRE_CUDA=1)": "ctest.xml",
        "CTest, label cuda": "ctest_cuda.xml",
        "this pass's GoogleTests, the elementary functions' and the hand-over's": "gtest_105.xml",
        "the device's parity modules (six)": "parity_cuda.xml",
        "pytest, Linux (WSL2), whole": "linux.xml",
        "pytest, Windows, whole": "windows.xml",
    }
    where = ROUND1 / "suites"
    commit = (where / "suites.log").read_text(encoding="utf-8").split()[0]
    lines = [
        "### T16. The suites at round 1's head (CLAUDE.md's rule for changes under `core/`)",
        "",
        "| Suite | Tests | Failures | Errors | Skipped |",
        "|---|---|---|---|---|",
    ]
    for name, file in files.items():
        c = junit_counts(where / file)
        lines.append(
            f"| {name} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    lines += ["", f"At commit {commit}.", ""]
    return lines


def round1_reruns_table() -> list[str]:
    """T17: round 0's cuda runs made again at round 1's head."""
    r = json.loads((ROUND1 / "rerun.json").read_text(encoding="utf-8"))
    lines = [
        "### T17. The ten scenarios under `cuda` made again at round 1's head, against round "
        "0's files",
        "",
        "| Scenario | Wall seconds | Datasets | Differing from round 0's `core` | Attributes "
        "differing from it | Datasets differing from round 0's `cuda` |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in r["scenarios"].items():
        core = s["against round 0's core"]
        cuda = s["against round 0's cuda"]
        lines.append(
            f"| {name} | {s['wall_seconds']:.1f} | {core['datasets']} "
            f"| {', '.join(f'`{d}`' for d in core['differing datasets']) or 'none'} "
            f"| {', '.join(f'`{a}`' for a in core['differing attributes']) or 'none'} "
            f"| {', '.join(f'`{d}`' for d in cuda['differing datasets']) or 'none'} |"
        )
    lines += [
        "",
        "| Restart | Datasets | Differing from the uninterrupted run | The uninterrupted run's "
        "datasets differing from round 0's |",
        "|---|---|---|---|",
    ]
    for kind, s in r["restarts"].items():
        a = s["against the uninterrupted run"]
        b = s["the uninterrupted run against round 0's"]
        lines.append(
            f"| {kind} | {a['datasets']} "
            f"| {', '.join(f'`{d}`' for d in a['differing datasets']) or 'none'} "
            f"| {', '.join(f'`{d}`' for d in b['differing datasets']) or 'none'} |"
        )
    lines += ["", f"Made at {record_commit(r)[:7]}.", ""]
    return lines


def round1_end_to_end_table() -> list[str]:
    """T18: the 320x120 dust release end to end, alone, the clocks sampled."""
    e = json.loads((ROUND1 / "end_to_end.json").read_text(encoding="utf-8"))
    core = e["runs"]["core"]
    cuda = e["runs"]["cuda"]
    c = cuda["clocks"]
    d = e["cuda against core"]
    lines = [
        "### T18. The 320x120 dust release end to end through the script, alone, the clocks "
        "sampled (round 1)",
        "",
        "| `core` s | `cuda` s | `core` over `cuda` | Clock samples in the `cuda` run | SM "
        "clock median (min to max), MHz | Utilisation median | Datasets | Differing |",
        "|---|---|---|---|---|---|---|---|",
        f"| {seconds(core['wall_seconds'])} | {seconds(cuda['wall_seconds'])} "
        f"| {core['wall_seconds'] / cuda['wall_seconds']:.2f} | {c['samples']} "
        f"| {c.get('sm_median', 0):.0f} ({c.get('sm_min', 0)} to {c.get('sm_max', 0)}) "
        f"| {c.get('util_median', 0):.0f} % | {d['datasets']} "
        f"| {', '.join(f'`{x}`' for x in d['differing datasets']) or 'none'} |",
        "",
        f"Made at {record_commit(e)[:7]}, the host form of the pseudo-inverse the default. "
        f"Windows before: {'; '.join(e['windows_before'])}. After: "
        f"{'; '.join(e['windows_after'])}.",
        "",
    ]
    return lines


def generate() -> str:
    """The whole file."""
    parts = [
        "# Prompt 105's tables",
        "",
        "Generated by `docs/reports/probe105/tables105.py` from `results/builder105/`; "
        "do not edit.",
        "",
    ]
    for section in (
        predictions,
        machine,
        replay94_table,
        replay95_table,
        runs_table,
        cavity_table,
        restarts_table,
        timing_table,
        plants_table,
        suites_table,
        end_to_end_table,
        section0_table,
        share_table,
        sanitizer_table,
        round1_plants_table,
        round1_suites_table,
        round1_reruns_table,
        round1_end_to_end_table,
    ):
        parts += section()
    return "\n".join(parts).rstrip("\n") + "\n"


def main() -> int:
    """Write the tables, or with --check compare them with the file."""
    wrong = check_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables105.md differs from the records")
            return 1
        print("tables105.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
