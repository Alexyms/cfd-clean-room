"""Prompt 108's tables, generated from the records in ``results/builder108/``.

    python docs/reports/probe108/tables108.py           # write tables108.md
    python docs/reports/probe108/tables108.py --check   # regenerate and compare

Run on Windows (it reads git to check the records' commits). A table whose
records are not there yet is left out; ``--check`` fails where the file on disk
is not what the records give, and where a record was made at a commit whose
code differs from the latest record's in anything that computes a record
(``COMPUTED_BY``).
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder108"
OUT = HERE / "tables108.md"
sys.path.insert(0, str(HERE))

import probe108  # noqa: E402 -- the probe beside this one, on the path just above

# What a record is computed by: a record made at a commit is accepted beside the
# latest record's commit when none of these differs between the two.
COMPUTED_BY = (
    "src",
    "scripts",
    "configs",
    "core",
    "docs/reports/probe108/probe108.py",
    "docs/reports/probe107/probe107.py",
    "docs/reports/probe107/stopped107.py",
    "docs/reports/probe102/probe102.py",
    "docs/reports/probe97/probe97.py",
)
SIDE_NAMES = {"reference": "reference", "core": "core", "cuda": "cuda"}


def _load(path: Path) -> dict | None:
    """A JSON record, or None where it is not there."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f}"


# ---------------------------------------------------------------------------
# Section 1


def t1() -> list[str]:
    """T1: prediction (a), the 23 files of the cleanup against origin/main's."""
    record = _load(probe108.S1 / "compare.json")
    if record is None:
        return []
    lines = [
        "## T1. Section 1: every run file against origin/main's (prediction (a))",
        "",
        "Each file made by this branch (`after`, `_cfdcore` built from it) and by a "
        "worktree of `origin/main` (`before`, its own build), compared by "
        "`compare_runs.file_differences`: every dataset's dtype, shape and bytes and "
        "every attribute, /config's provenance and a flow state's times apart. "
        f"Compared at {record['commit'][:12]}.",
        "",
        "| file | datasets | differing datasets | differing attributes | run records differing | holds |",
        "|---|---|---|---|---|---|",
    ]
    for row in record["files"]:
        lines.append(
            f"| {row['file']} | {row['datasets']} | "
            f"{', '.join(row['differing datasets']) or 'none'} | "
            f"{', '.join(row['differing attributes']) or 'none'} | "
            f"{', '.join(row['allowed attributes']) or 'none'} | "
            f"{'yes' if row['holds'] else 'NO'} |"
        )
    held = sum(1 for r in record["files"] if r["holds"])
    lines += ["", f"{held} of {len(record['files'])} hold.", ""]
    return lines


def _junit(path: Path) -> dict | None:
    """A JUnit file's counts (every testsuite summed)."""
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for s in suites:
        for key in out:
            out[key] += int(s.get(key, 0) or 0)
    return out


SUITES = (
    ("CTest, every test (the CUDA build)", "ctest"),
    ("CTest, the `cuda` label", "ctest_cuda"),
    ("the device's parity modules (`tests/test_core_cuda_*.py`)", "cuda_parity"),
    ("the Linux suite (WSL2)", "linux"),
    ("the Windows suite", "windows"),
)


def t2() -> list[str]:
    """T2: the suites at the cleanup's commit (CLAUDE.md's counts for a change under core/)."""
    rows = []
    for label, stem in SUITES:
        counts = _junit(RESULTS / "suites" / f"{stem}.xml")
        if counts is None:
            continue
        commit_file = RESULTS / "suites" / f"{stem}.commit"
        commit = commit_file.read_text().strip()[:12] if commit_file.exists() else "?"
        passed = (
            counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
        )
        rows.append(
            f"| {label} | {counts['tests']} | {passed} | {counts['failures']} | "
            f"{counts['errors']} | {counts['skipped']} | {commit} |"
        )
    if not rows:
        return []
    return [
        "## T2. The suites (CLAUDE.md's rule for a change under `core/`)",
        "",
        "From the JUnit records in `results/builder108/suites/`. The CUDA build's "
        "CTest, its `cuda` label and the device's parity modules ran under "
        "`CFD_REQUIRE_CUDA=1`, alone on the device; the parity modules and the Linux "
        "suite with `NPY_DISABLE_CPU_FEATURES=X86_V4`.",
        "",
        "| suite | tests | passed | failed | errors | skipped | commit |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def t2b() -> list[str]:
    """T2b: the tiers and the coverage of the Linux suite at the gate's code."""
    cov = _load(RESULTS / "suites" / "coverage.json")
    if cov is None:
        return []
    commit_file = RESULTS / "suites" / "linux_cov.commit"
    commit = commit_file.read_text().strip()[:12] if commit_file.exists() else "?"
    lines = [
        "## T2b. The tiers and the coverage (WSL2, the whole suite under coverage)",
        "",
        f"One run at {commit} (`pytest tests/ --cov=src --cov-branch`, the device "
        "required); the tiers by `--collect-only -m <tier>`.",
        "",
        "| tier | collected |",
        "|---|---|",
    ]
    for tier in ("unit", "integration", "validation"):
        log = RESULTS / "suites" / f"collect_{tier}.log"
        if log.exists():
            last = log.read_text(encoding="utf-8").strip().splitlines()[-1]
            lines.append(f"| {tier} | {last.split()[0]} |")
    t = cov["totals"]
    lines += [
        "",
        "| measure | covered | of | per cent |",
        "|---|---|---|---|",
        f"| statements | {t['covered_lines']} | {t['num_statements']} | "
        f"{100.0 * t['covered_lines'] / t['num_statements']:.2f} |",
        f"| branches | {t['covered_branches']} | {t['num_branches']} | "
        f"{100.0 * t['covered_branches'] / t['num_branches']:.2f} |",
        "",
        "| file | statements not run | branch arms not taken |",
        "|---|---|---|",
    ]
    for name, d in sorted(cov["files"].items()):
        missing = d["missing_lines"]
        arms = d.get("missing_branches") or []
        if missing or arms:
            lines.append(
                f"| {name} | {', '.join(str(x) for x in missing) or 'none'} | "
                f"{', '.join(f'{a}->{b}' for a, b in arms) or 'none'} |"
            )
    return [*lines, ""]


def _plant_rows(folder: Path) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    ]


def t3() -> list[str]:
    """T3: the planted defects of sections 0 and 1."""
    rows = [("0", r) for r in _plant_rows(RESULTS / "plants")]
    rows += [("1", r) for r in _plant_rows(RESULTS / "plants_core")]
    if not rows:
        return []
    lines = [
        "## T3. The planted defects",
        "",
        "Each applied alone to a copy of the tree (`plants108.py` for section 0; "
        "section 1's to a copy with its own build), the tests named run; caught "
        "where they fail.",
        "",
        "| section | plant | what | caught | summary |",
        "|---|---|---|---|---|",
    ]
    for section, r in rows:
        if "caught_by_gtest" in r:
            summary = (
                f"GoogleTest {'fails' if r['caught_by_gtest'] else 'passes'}, "
                f"the parity modules {'fail' if r['caught_by_pytest'] else 'pass'}"
            )
        else:
            summary = r.get("summary", "")
        lines.append(
            f"| {section} | {r.get('plant', r.get('name', '?'))} | {r.get('what', '')} | "
            f"{'yes' if r.get('caught') else 'NO'} | {summary} |"
        )
    caught = sum(1 for _, r in rows if r.get("caught"))
    return [*lines, "", f"{caught} of {len(rows)} caught.", ""]


# ---------------------------------------------------------------------------
# Section 2: the level-2 runs


def t4() -> list[str]:
    """T4: section 2's runs."""
    rows = []
    for side, name in probe108.all_runs():
        r = _load(probe108.record_path(side, name))
        if r is None:
            continue
        rows.append(
            f"| {name} | {side} | {r['exit']} | {r['wall_seconds']:.1f} | "
            f"{r['flows_from'] or 'from rest'} | {r['commit'][:12]} |"
        )
    if not rows:
        return []
    return [
        "## T4. The level-2 runs",
        "",
        "Through `scripts/run_scenario.py` in its own process each, under WSL2, the "
        "scenario files `results/builder108/configs/<side>/`. The wall is the probe's "
        "`perf_counter` around the process, with others beside it (not a timing).",
        "",
        "| run | side | exit | wall, s | flow states | commit |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def _bitwise(value: object) -> str:
    """The records two runs hold bit for bit, from the comparator's map of them."""
    if isinstance(value, dict):
        same = [k for k, v in value.items() if v is True]
        return ", ".join(same) if same else "none"
    return str(value)


def _verdict(c: dict) -> str:
    return (
        f"{c['verdict']} ({'first tier' if c['first_tier'] else 'not the first tier'})"
    )


def _worst_field(c: dict) -> str:
    """The largest field difference over its spread, read from the items."""
    worst = None
    for item in c["items"]:
        if item["criterion"] != "field":
            continue
        d = item["detail"]
        diff = d.get("difference")
        spread = d.get("spread")
        if diff is None or not spread:
            continue
        ratio = float(diff) / float(spread)
        if worst is None or ratio > worst[0]:
            worst = (ratio, item["name"], float(diff))
    if worst is None:
        return "none"
    return f"{worst[1]}: {worst[2]:.3g} ({worst[0]:.3g} of its spread)"


def t5() -> list[str]:
    """T5: prediction (b): every cuda file against its core file."""
    rows = []
    names = [
        probe108.run_name(s, g) for g, ss in probe108.GRID_SCENARIOS.items() for s in ss
    ]
    for name in names:
        r = _load(probe108.compare_path(name))
        if r is None:
            continue
        b = r["bytes cuda core"]
        rows.append(
            f"| {name} | {b['datasets']} | {', '.join(b['differing datasets']) or 'none'} | "
            f"{', '.join(b['differing attributes']) or 'none'} | "
            f"{', '.join(b['run records differing']) or 'none'} | "
            f"{'yes' if b['holds'] else 'NO'} |"
        )
    timing = _load(RESULTS / "compare" / "timing_files.json")
    if timing is not None:
        for b in timing["files"]:
            rows.append(
                f"| {b['name']} (timing) | {b['datasets']} | "
                f"{', '.join(b['differing datasets']) or 'none'} | "
                f"{', '.join(b['differing attributes']) or 'none'} | "
                f"{', '.join(b['run records differing']) or 'none'} | "
                f"{'yes' if b['holds'] else 'NO'} |"
            )
    if not rows:
        return []
    return [
        "## T5. Every `cuda` file against its `core` file (prediction (b))",
        "",
        "`compare_runs.file_differences`; allowed: the stored configuration "
        "(`config/yaml`), the hashes (`config@sha256`, `config@restart_sha256`) and "
        "the stage list (`config@device_stages`).",
        "",
        "| run | datasets | differing datasets | differing attributes | run records differing | holds |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def t6() -> list[str]:
    """T6: REQ-N03 level 2: each pair's verdict by the band."""
    rows = []
    for g, ss in probe108.GRID_SCENARIOS.items():
        for s in ss:
            name = probe108.run_name(s, g)
            r = _load(probe108.compare_path(name))
            if r is None:
                continue
            for pair in ("cuda reference", "core reference", "cuda core"):
                c = r[pair]
                failing = [i["name"] for i in c["items"] if i["passed"] is False]
                rows.append(
                    f"| {name} | {pair.replace(' ', ' against ')} | {_verdict(c)} | "
                    f"{_bitwise(c['bitwise'])} | "
                    f"{_worst_field(c)} | {', '.join(failing) or 'none'} |"
                )
    if not rows:
        return []
    return [
        "## T6. REQ-N03 level 2: every pair by the band",
        "",
        "`compare_runs.compare`, the 320x120 pairs read as prompt 97 read them (the flow "
        "fields and the sensor channels against the 320x120 spread of "
        "`results/builder97/compare/band320.json`, the class fields against the "
        "probe's), the others against the comparator's own spreads; the limits "
        "unchanged. The worst field is the largest difference over its spread.",
        "",
        "| run | pair | verdict | bit for bit | worst field | failing items |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def t7() -> list[str]:
    """T7: the placement."""
    r = _load(RESULTS / "compare" / "placement.json")
    if r is None:
        return []
    lines = [
        "## T7. The placement on 320x120",
        "",
        "`compare_runs.compare_placement` over the door leak, the dust release, the "
        "filter breach and the seal leak.",
        "",
        "| pair | items | passed | failing |",
        "|---|---|---|---|",
    ]
    for pair, p in r["pairs"].items():
        failing = [i["name"] for i in p["items"] if not i["passed"]]
        lines.append(
            f"| {pair.replace(' ', ' against ')} | {len(p['items'])} | "
            f"{sum(1 for i in p['items'] if i['passed'])} | {', '.join(failing) or 'none'} |"
        )
    return [*lines, ""]


def _row_text(s: dict | None) -> str:
    if s is None:
        return "no row"
    value = s.get("value")
    value_text = "None" if value is None else f"{float(value):.6g}"
    return f"{s.get('passed')}, {s.get('stop_reason')}, {s.get('outer')} outer, value {value_text}"


def t8() -> list[str]:
    """T8: the validation rows under cuda (prediction (c))."""
    folder = RESULTS / "rows"
    records = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    ]
    if not records:
        return []
    lines = [
        "## T8. The validation rows under `cuda` (prediction (c))",
        "",
        "Each row of record (the latest reference row of each steady case and method "
        "that `scripts/benchmark.py` still runs) through `benchmark.py --backend cuda`, "
        "alone on the device; the reference's and the core's rows of record beside. "
        "Each cell: passed, the stop, the outer count, the value.",
        "",
        "| case | method | reference | core | cuda | verdict kept |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        cuda = r["cuda"]
        ref = r["reference"]
        if cuda is None:
            kept = f"not run (exit {r['exit']})"
        else:
            same = (
                cuda["passed"] == ref["passed"]
                and cuda["stop_reason"] == ref["stop_reason"]
            )
            kept = "yes" if same else "NO"
        lines.append(
            f"| {r['case']} | {r['method']} | {_row_text(ref)} | {_row_text(r['core'])} | "
            f"{_row_text(cuda)} | {kept} |"
        )
    return [*lines, ""]


# ---------------------------------------------------------------------------
# Section 2: the timing


def sessions() -> list[dict]:
    """Every timing session's record, in the grids' order."""
    out = []
    for grid in (probe108.PRODUCT, probe108.MIDDLE, probe108.COARSE):
        for session in range(1, probe108.TIMING_SESSIONS[grid] + 1):
            r = _load(probe108.timing_dir(grid, session) / "session.json")
            if r is not None:
                out.append(r)
    return out


def _clocks(c: dict | None) -> str:
    if not c or not c.get("samples"):
        return "none"
    return f"{c['sm_median']:.0f} ({c['sm_min']:.0f}-{c['sm_max']:.0f})"


def t9() -> list[str]:
    """T9: the walls by run."""
    rows = []
    for s in sessions():
        for r in s["runs"]:
            march = r.get("march_seconds")
            rows.append(
                f"| {s['grid']} | {s['session']} | {r['side']} | {r['exit']} | "
                f"{r['windows_wall_seconds']:.2f} | {r['perf_counter_wall_seconds']:.2f} | "
                f"{r['flow_seconds']:.2f} | {'?' if march is None else f'{march:.2f}'} | "
                f"{_clocks(r.get('clocks'))} | {len(r['clock_steps'])} |"
            )
    if not rows:
        return []
    return [
        "## T9. The dust release's walls, by run",
        "",
        "Each run alone, through `scripts/run_scenario.py`; the wall of record on "
        "Windows' clock, `time.perf_counter` beside it (WSL2); the flow solve from the "
        "run file's flow states, the march (with the run's own set-up) the run's wall "
        "less them; the device's SM clock (median, range, MHz) over the run; "
        "`time.time` steps seen during the run.",
        "",
        "| grid | session | backend | exit | wall (Windows), s | wall (perf_counter), s | flow solve, s | march, s | SM clock | clock steps |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


SET_ASIDE = RESULTS / "timing_set_aside"
_SET_ASIDE_LINE = re.compile(
    r"^(\S+) (\d+) (\S+) (-?\d+) windows ([0-9.]+) perf ([0-9.]+)$", re.M
)


def t9b() -> list[str]:
    """T9b: the runs of a session set aside before it finished, from its runner's output."""
    rows = []
    for out in sorted(SET_ASIDE.glob("*/timing_*.out")):
        for m in _SET_ASIDE_LINE.finditer(out.read_text(encoding="utf-8")):
            grid, session, side, code, windows, perf = m.groups()
            rows.append(
                f"| {grid} | {session} | {side} | {code} | {float(windows):.2f} | "
                f"{float(perf):.2f} | {out.parent.name} |"
            )
    if not rows:
        return []
    return [
        "## T9b. Runs of a session set aside, not scored",
        "",
        "A session stopped before its record was written, its folder moved under "
        "`results/builder108/timing_set_aside/` with a note of why; the walls are its "
        "runner's printed lines. The session was made again whole (T9).",
        "",
        "| grid | session | backend | exit | wall (Windows), s | wall (perf_counter), s | folder |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def ratios() -> dict:
    """Each grid's per-session ratios on the Windows wall, and their medians."""
    out: dict = {}
    for s in sessions():
        walls = {r["side"]: r for r in s["runs"]}
        if set(walls) != set(probe108.SIDES):
            continue
        g = out.setdefault(s["grid"], {"sessions": []})
        g["sessions"].append(
            {
                "session": s["session"],
                "reference/cuda": walls["reference"]["windows_wall_seconds"]
                / walls["cuda"]["windows_wall_seconds"],
                "reference/core": walls["reference"]["windows_wall_seconds"]
                / walls["core"]["windows_wall_seconds"],
                "core/cuda": walls["core"]["windows_wall_seconds"]
                / walls["cuda"]["windows_wall_seconds"],
                "flow reference/cuda": walls["reference"]["flow_seconds"]
                / walls["cuda"]["flow_seconds"],
                "march reference/cuda": walls["reference"]["march_seconds"]
                / walls["cuda"]["march_seconds"],
            }
        )
    for g in out.values():
        g["median"] = {
            key: statistics.median(x[key] for x in g["sessions"])
            for key in g["sessions"][0]
            if key != "session"
        }
    return out


def t10() -> list[str]:
    """T10: the ratios between the backends."""
    r = ratios()
    if not r:
        return []
    lines = [
        "## T10. The ratios between the backends, same session",
        "",
        "On the Windows walls of T9 (the whole run, start-up included); the flow solve "
        "and the march on the run's own times. Prediction (d) reads the 320x120 "
        "median of reference over `cuda`.",
        "",
        "| grid | session | reference / cuda | reference / core | core / cuda | flow solve, reference / cuda | march, reference / cuda |",
        "|---|---|---|---|---|---|---|",
    ]
    for grid, g in r.items():
        for s in g["sessions"]:
            lines.append(
                f"| {grid} | {s['session']} | {s['reference/cuda']:.2f} | "
                f"{s['reference/core']:.2f} | {s['core/cuda']:.2f} | "
                f"{s['flow reference/cuda']:.2f} | {s['march reference/cuda']:.2f} |"
            )
        m = g["median"]
        lines.append(
            f"| {grid} | median | {m['reference/cuda']:.2f} | {m['reference/core']:.2f} | "
            f"{m['core/cuda']:.2f} | {m['flow reference/cuda']:.2f} | "
            f"{m['march reference/cuda']:.2f} |"
        )
    return [*lines, ""]


def t11() -> list[str]:
    """T11: the machine's state before each timed run."""
    rows = []
    for s in sessions():
        for r in s["runs"]:
            st = r["state_before"]
            procs = "; ".join(st.get("processes", [])) or "none"
            rows.append(
                f"| {s['grid']} | {s['session']} | {r['side']} | {st.get('on_mains')} | "
                f"{st.get('uptime_hours')} | {st.get('debugger_interface')} | "
                f"{', '.join(st.get('device_users', [])) or 'none'} | {procs} |"
            )
    if not rows:
        return []
    return [
        "## T11. The machine before each timed run",
        "",
        "Windows' processes over a tenth of a core (per cent of one logical "
        "processor, a one-second sample), on mains power, the uptime in hours, the "
        "driver's debugger interface (1 is on), the device's users.",
        "",
        "| grid | session | backend | on mains | uptime, h | debugger interface | device users | processes over a tenth of a core |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


# ---------------------------------------------------------------------------
# The lists for Alex


def t12() -> list[str]:
    """T12: the results folders no tracked file names, the merged branches, the worktrees."""
    r = _load(RESULTS / "lists.json")
    if r is None:
        return []
    uncited = [x for x in r["results"] if not x["named anywhere tracked"]]
    lines = [
        "## T12. For Alex: results folders, branches and worktrees (nothing deleted)",
        "",
        f"At {r['head'][:12]} ({r['finished'][:10]}). Of {len(r['results'])} folders "
        f"under `results/` ({_gb(sum(x['bytes'] for x in r['results']))} GB), "
        f"{len(uncited)} are named by no tracked file ({_gb(sum(x['bytes'] for x in uncited))} GB): "
        "a folder is named where `git grep -w` finds its name in a tracked file. "
        "Sizes in MB.",
        "",
        "| folder | MB |",
        "|---|---|",
    ]
    for x in uncited:
        lines.append(f"| {x['folder']} | {x['bytes'] / 1e6:.1f} |")
    lines += [
        "",
        f"Local branches merged into `main` (an ancestor of it), {len(r['merged_branches'])}: "
        + ", ".join(f"`{b}`" for b in r["merged_branches"])
        + ".",
        "",
    ]
    unmerged = r.get("unmerged_branches") or []
    if unmerged:
        lines += [
            "Local branches not ancestors of `main`, with their pull requests (a "
            "branch rebased onto `main` when it merged is not an ancestor):",
            "",
            "| branch | pull requests |",
            "|---|---|",
        ]
        for b in unmerged:
            prs = b["pull_requests"]
            text = (
                "unknown"
                if prs is None
                else ", ".join(f"#{p['number']} {p['state']}" for p in prs) or "none"
            )
            lines.append(f"| `{b['branch']}` | {text} |")
        lines.append("")
    lines += [
        "Git worktrees:",
        "",
        "| path | head | branch | head in main |",
        "|---|---|---|---|",
    ]
    for w in r["worktrees"]:
        branch = w.get("branch", "detached")
        lines.append(
            f"| {w.get('worktree')} | {str(w.get('HEAD'))[:12]} | {branch} | "
            f"{w.get('head in main')} |"
        )
    return [*lines, ""]


# ---------------------------------------------------------------------------
# The predictions


def t0() -> list[str]:
    """T0: the predictions scored."""
    lines = [
        "## T0. The predictions scored",
        "",
        "| prediction | reading | verdict |",
        "|---|---|---|",
    ]
    s1 = _load(probe108.S1 / "compare.json")
    if s1 is not None:
        held = sum(1 for r in s1["files"] if r["holds"])
        verdict = "HOLDS" if held == len(s1["files"]) == 23 else "FAILS"
        lines.append(
            f"| (a) | {held} of {len(s1['files'])} files equal origin/main's | {verdict} |"
        )
    names = [
        probe108.run_name(s, g) for g, ss in probe108.GRID_SCENARIOS.items() for s in ss
    ]
    compared = [_load(probe108.compare_path(n)) for n in names]
    timing = _load(RESULTS / "compare" / "timing_files.json")
    placement = _load(RESULTS / "compare" / "placement.json")
    if (
        all(c is not None for c in compared)
        and timing is not None
        and placement is not None
    ):
        files = [c["bytes cuda core"]["holds"] for c in compared] + [
            b["holds"] for b in timing["files"]
        ]
        place = placement["pairs"]["cuda core"]["passed"]
        verdict = "HOLDS" if all(files) and place else "FAILS"
        lines.append(
            f"| (b) | {sum(files)} of {len(files)} cuda files equal their core files but "
            f"for the allowed items; placement cuda against core "
            f"{'passes' if place else 'FAILS'} | {verdict} |"
        )
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((RESULTS / "rows").glob("*.json"))
    ]
    if rows and len(rows) == len(probe108.rows_of_record(probe108.REF)):
        ran = [r for r in rows if r["cuda"] is not None]
        kept = [
            r
            for r in ran
            if r["cuda"]["passed"] == r["reference"]["passed"]
            and r["cuda"]["stop_reason"] == r["reference"]["stop_reason"]
        ]
        verdict = "HOLDS" if len(kept) == len(ran) and ran else "FAILS"
        lines.append(
            f"| (c) | {len(kept)} of {len(ran)} rows the device runs keep the reference's "
            f"verdict and stop; {len(rows) - len(ran)} not run | {verdict} |"
        )
    r = ratios().get(probe108.PRODUCT)
    if (
        r is not None
        and len(r["sessions"]) == probe108.TIMING_SESSIONS[probe108.PRODUCT]
    ):
        median = r["median"]["reference/cuda"]
        each = ", ".join(f"{s['reference/cuda']:.1f}" for s in r["sessions"])
        lines.append(
            f"| (d) | 320x120 reference over cuda, median {median:.2f} (sessions {each}) "
            f"against 30 | {'HOLDS' if median >= 30 else 'FAILS'} |"
        )
    if len(lines) == 4:
        return []
    return [*lines, ""]


# ---------------------------------------------------------------------------


# The probe's definitions that no record's numbers come from: the runner, and the
# timing's own helpers (each timing record is of one commit). A record of an
# earlier commit is accepted where the probe differs in these alone.
PROBE = "docs/reports/probe108/probe108.py"
PROBE_ONLY = {
    "jobs",
    "queue",
    "running_jobs",
    "_Adopted",
    "halted",
    "status",
    "main",
    "lists",
    "_git",
    "_size",
    "timing",
    "run_times",
    "hold_busy",
    "clock_summary",
    "HOLD_SECONDS",
    "_HOLD",
    "Clocks",
    "parse_summary",
    "for _probe in",
}


def record_commits() -> dict[str, list[str]]:
    """Every record's commit, by commit: the records that name it.

    Section 1's runs from the ``before`` tree are left out: they ran that
    tree's code (origin/main, recorded with the run), not the commit the
    probe's checkout stood at.
    """
    out: dict[str, list[str]] = {}
    for path in RESULTS.rglob("*.json"):
        if "plants" in path.parts or path.name == "lists.json":
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(record, dict) or record.get("tree") == "before":
            continue
        commit = record.get("commit")
        if isinstance(commit, str) and len(commit) == 40:
            out.setdefault(commit, []).append(str(path.relative_to(RESULTS)))
    return out


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def _definitions(commit: str) -> dict[str, str]:
    """The probe's top-level statements at COMMIT, by name, as syntax trees."""
    import ast

    tree = ast.parse(_git("show", f"{commit}:{PROBE}"))
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.For):
            name = "for " + ast.unparse(node.target) + " in"
        else:
            name = ast.unparse(node).splitlines()[0]
        out[name] = ast.dump(node)
    return out


def _differences(commit: str, latest: str) -> list[str]:
    """What a record of COMMIT is computed by that differs at LATEST."""
    files = _git("diff", "--name-only", commit, latest, "--", *COMPUTED_BY).split()
    out = [f for f in files if f != PROBE]
    if PROBE in files:
        a, b = _definitions(commit), _definitions(latest)
        changed = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
        out += [f"{PROBE}:{n}" for n in changed if n not in PROBE_ONLY]
    return out


def _ordered() -> tuple[dict[str, list[str]], list[str]]:
    commits = record_commits()
    order = _git("rev-list", "--topo-order", "HEAD").split()
    known = sorted(commits, key=lambda c: order.index(c) if c in order else -1)
    return commits, known


def commits_section() -> list[str]:
    """The records' commits and what differs between them in COMPUTED_BY."""
    commits, known = _ordered()
    if not known:
        return []
    latest = known[0]
    lines = [
        "## The records' commits",
        "",
        f"The latest is {latest[:12]}. A record of another commit is accepted where "
        "nothing it is computed by (" + ", ".join(f"`{c}`" for c in COMPUTED_BY) + ") "
        "differs between the two, but for the probe's definitions that no record's "
        "numbers come from (`PROBE_ONLY`: the runner and the timing's helpers), "
        "compared by their syntax trees. Section 1's runs from the `before` tree ran "
        "that tree's code and are not counted here.",
        "",
        "| commit | records | what differs from the latest's | probe definitions differing (allowed) |",
        "|---|---|---|---|",
    ]
    for c in known:
        files = _git("diff", "--name-only", c, latest, "--", *COMPUTED_BY).split()
        allowed = ""
        if PROBE in files:
            a, b = _definitions(c), _definitions(latest)
            allowed = ", ".join(
                sorted(
                    n
                    for n in set(a) | set(b)
                    if a.get(n) != b.get(n) and n in PROBE_ONLY
                )
            )
        lines.append(
            f"| {c[:12]} | {len(commits[c])} | {', '.join(_differences(c, latest)) or 'none'} | "
            f"{allowed or 'none'} |"
        )
    return [*lines, ""]


def differing_commits() -> list[str]:
    """The records' commits whose code differs from the latest's beyond the allowed."""
    _, known = _ordered()
    if len(known) < 2:
        return []
    latest = known[0]
    bad = []
    for c in known[1:]:
        diff = _differences(c, latest)
        if diff:
            bad.append(f"{c[:12]}: {', '.join(diff)}")
    return bad


TABLES = (
    t0,
    t1,
    t2,
    t2b,
    t3,
    t4,
    t5,
    t6,
    t7,
    t8,
    t9,
    t9b,
    t10,
    t11,
    t12,
    commits_section,
)


def render() -> str:
    """Every table whose records are there, as one Markdown document."""
    lines = [
        "# Prompt 108's tables",
        "",
        "Generated by `docs/reports/probe108/tables108.py` from `results/builder108/`; "
        "do not edit by hand.",
        "",
    ]
    for table in TABLES:
        lines += table()
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the tables, or with --check compare them with the file and check the commits."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        bad = differing_commits()
        if bad:
            print("records of commits whose code differs:", *bad, sep="\n  ")
            return 1
        if OUT.read_text(encoding="utf-8") != text:
            print("tables108.md is not what the records give")
            return 1
        print("tables108.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
