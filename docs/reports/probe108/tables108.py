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
        "## T2b. The tiers and the coverage (WSL2, the pytest process alone)",
        "",
        f"One run at {commit} (`pytest tests/ --cov=src --cov-branch`, the device "
        "required); the tiers by `--collect-only -m <tier>`. Child processes were "
        "not followed and Windows was not combined: round 1 measured again (R1 to R3), "
        "which supersedes this table's coverage.",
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
            kept = f"NO: no cuda record (exit {r['exit']})"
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
        # A session counts only when each of its runs exited 0 (review 108 S5).
        if set(walls) != set(probe108.SIDES) or any(r["exit"] != 0 for r in s["runs"]):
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
        f"Git worktrees: {len(r['worktrees'])} entries of `git worktree list`, the "
        f"first the primary checkout, so {len(r['worktrees']) - 1} worktrees beside it "
        "(review 108 S6):",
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
# Round 1's fixes (prompt 108b): the records in results/builder108b/

ROUND1 = ROOT / "results" / "builder108b"
ROUND1_SUITES = ROUND1 / "suites"
# The coverage of the gate's record (T2b), every process's at the first commit
# of round 1 (child processes followed, both platforms combined) and at round
# 1's head.
COVERAGE_RUNS = (
    (
        "the gate's record: WSL2, the pytest process alone",
        RESULTS / "suites",
        "coverage.json",
    ),
    (
        "round 1's first commit: every process, WSL2 and Windows combined",
        ROUND1_SUITES / "c1",
        "combined.json",
    ),
    (
        "round 1's head: every process, WSL2 and Windows combined",
        ROUND1_SUITES / "head",
        "combined.json",
    ),
)
# What the first commit's measurement left, sorted (review 108 B1): each
# statement or branch arm not run, by file and its line at that commit, as
# "removed" (dead code taken out), "reached" (a test now runs it; the test named)
# or "excluded" (``# pragma: no cover`` or ``no branch`` on its line, the reason
# beside it). Filled from the record; one not sorted here is listed UNSORTED.
SORTED: dict[tuple[str, str], tuple[str, str]] = {
    ("src/core_backend.py", "622"): (
        "reached",
        "tests/test_core_backend.py::test_a_budget_rows_unset_initial_and_current_are_none",
    ),
    ("src/core_backend.py", "621->622"): (
        "reached",
        "tests/test_core_backend.py::test_a_budget_rows_unset_initial_and_current_are_none",
    ),
    ("src/core_backend.py", "1203"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1204"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1205"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1206"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1204->1205"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1204->1206"): (
        "removed",
        "`turbulence_state`, a function with no caller",
    ),
    ("src/core_backend.py", "1440"): (
        "reached",
        "tests/test_core_flow.py::test_flow2_hands_on_a_refusal_other_than_the_viscositys_unchanged",
    ),
    ("src/core_backend.py", "1437->1440"): (
        "reached",
        "tests/test_core_flow.py::test_flow2_hands_on_a_refusal_other_than_the_viscositys_unchanged",
    ),
    ("src/core_backend.py", "1630"): (
        "excluded",
        "an internal guard: the core does not do this, and no test can make it (the breach record and the stop disagree)",
    ),
    ("src/core_backend.py", "1629->1630"): ("excluded", "the arm to the guard above"),
    ("src/core_backend.py", "1649"): (
        "reached",
        "tests/test_core_march.py::test_march_equals_run_march_after_every_step[quiet]",
    ),
    ("src/core_backend.py", "1648->1649"): (
        "reached",
        "tests/test_core_march.py::test_march_equals_run_march_after_every_step[quiet]",
    ),
    ("src/core_backend.py", "1662"): (
        "excluded",
        "an internal guard: the core does not do this, and no test can make it (the core's readings are not the monitor's)",
    ),
    ("src/core_backend.py", "1657->1662"): ("excluded", "the arm to the guard above"),
    ("src/core_backend.py", "1744"): (
        "reached",
        "tests/test_core_march.py::test_march_equals_run_march_after_every_step[held_early]",
    ),
    ("src/core_backend.py", "1743->1744"): (
        "reached",
        "tests/test_core_march.py::test_march_equals_run_march_after_every_step[held_early]",
    ),
    ("src/core_backend.py", "1801"): (
        "excluded",
        "an internal guard: the core does not do this, and no test can make it (a row that needs the fields not the call's last: the row path asks one step a call)",
    ),
    ("src/core_backend.py", "1800->1801"): ("excluded", "the arm to the guard above"),
    ("src/core_backend.py", "1805->1808"): (
        "excluded",
        "`no branch`: the row path runs every step, one row a call, always the call's end",
    ),
    ("src/core_backend.py", "1902"): (
        "excluded",
        "an internal guard: the core does not do this, and no test can make it (a chunk's inner step needs the fields)",
    ),
    ("src/core_backend.py", "1901->1902"): ("excluded", "the arm to the guard above"),
    ("src/core_backend.py", "1960->1968"): (
        "reached",
        "tests/test_core_march.py::test_march_in_batches_equals_run_march[quiet]",
    ),
    ("src/core_backend.py", "2015->2023"): (
        "reached",
        "tests/test_host_work.py::test_a_run_that_records_no_counts_writes_none_in_either_form",
    ),
    ("src/core_backend.py", "2111"): (
        "reached",
        "tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place[no_module]",
    ),
    ("src/core_backend.py", "2112"): (
        "reached",
        "tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place[no_module]",
    ),
    ("src/core_backend.py", "2120"): (
        "reached",
        "tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place",
    ),
    ("src/core_backend.py", "2119->2120"): (
        "reached",
        "tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place",
    ),
    ("src/core_backend.py", "2341"): (
        "reached",
        "tests/test_core_flow.py::test_a_failure_of_a_steady_chunk_is_marked_with_where_the_solve_stood",
    ),
    ("src/core_backend.py", "2343"): (
        "reached",
        "tests/test_core_flow.py::test_a_failure_of_a_steady_chunk_is_marked_with_where_the_solve_stood",
    ),
    ("src/core_backend.py", "2344"): (
        "reached",
        "tests/test_core_flow.py::test_a_failure_of_a_steady_chunk_is_marked_with_where_the_solve_stood",
    ),
    ("src/core_backend.py", "2386->2333"): (
        "reached",
        "tests/test_core_flow.py::test_a_checkpoint_of_fields_that_are_not_finite_is_not_taken",
    ),
    ("src/device_lock.py", "118"): (
        "reached",
        "tests/test_device_safeguards.py::TestTheLock::test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released",
    ),
    ("src/device_lock.py", "117->118"): (
        "reached",
        "tests/test_device_safeguards.py::TestTheLock::test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released",
    ),
    ("src/device_lock.py", "146->-144"): (
        "reached",
        "tests/test_device_safeguards.py::TestTheLock::test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released",
    ),
    ("src/device_lock.py", "201"): (
        "reached",
        "tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_where_the_lock_file_is_gone_is_refused",
    ),
    ("src/device_lock.py", "202"): (
        "reached",
        "tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_where_the_lock_file_is_gone_is_refused",
    ),
    ("src/io_manager.py", "1102"): (
        "reached",
        "tests/test_device_safeguards.py::test_the_resume_record_round_trips_and_is_refused_where_not_json",
    ),
    ("src/io_manager.py", "1101->1102"): (
        "reached",
        "tests/test_device_safeguards.py::test_the_resume_record_round_trips_and_is_refused_where_not_json",
    ),
    ("src/io_manager.py", "1112->-1075"): (
        "reached",
        "tests/test_device_safeguards.py::test_the_resume_record_round_trips_and_is_refused_where_not_json",
    ),
    ("src/monitor.py", "712"): (
        "excluded",
        "an internal guard: the core does not do this, and no test can make it (a row the chunk refused is taken by the row's own update)",
    ),
    ("src/monitor.py", "1091"): (
        "reached",
        "tests/test_monitor.py::TestArrivalTracker::test_its_channels_are_the_classes_it_was_given",
    ),
    ("src/scalar_scheme.py", "564->566"): (
        "reached",
        "tests/test_scalar_scheme.py::TestConjugateGradient::test_jacobi_without_an_acceptance_is_jacobi_with_one_that_takes_all",
    ),
    ("src/scalar_scheme.py", "653->655"): (
        "reached",
        "tests/test_scalar_scheme.py::TestConjugateGradient::test_a_start_that_meets_the_stop_is_returned_without_an_acceptance",
    ),
    ("src/time_integration.py", "537->540"): (
        "excluded",
        "`no branch`: two dicts that differ differ at a key, so the loop over the keys returns",
    ),
}


def _cov_name(path: str) -> str:
    """A coverage record's file as src/<module>.py, whichever platform wrote it."""
    text = path.replace("\\", "/")
    return "src/" + text.split("/src/", 1)[1] if "/src/" in text else text


def _commit_of(folder: Path, name: str) -> str:
    path = folder / name
    return path.read_text(encoding="utf-8").strip()[:12] if path.exists() else "?"


def r1() -> list[str]:
    """R1: coverage measured three ways."""
    rows = []
    for label, folder, name in COVERAGE_RUNS:
        cov = _load(folder / name)
        if cov is None:
            continue
        t = cov["totals"]
        commit = _commit_of(
            folder, "linux_cov.commit" if name == "coverage.json" else "linux.commit"
        )
        rows.append(
            f"| {label} | {commit} | {t['covered_lines']} of {t['num_statements']} | "
            f"{100.0 * t['covered_lines'] / t['num_statements']:.2f} | "
            f"{t['covered_branches']} of {t['num_branches']} | "
            f"{100.0 * t['covered_branches'] / t['num_branches']:.2f} | "
            f"{t['excluded_lines']} |"
        )
    if not rows:
        return []
    return [
        "## R1. Coverage, measured three ways (round 1)",
        "",
        "Phase 5's gate: statements 100.00%, branches 99.96% (Windows, the Phase 5 "
        "report's Cv1). Round 1's measurements follow every process a test starts "
        '(`pyproject.toml`, `[tool.coverage.run] patch = ["subprocess"]`) and combine '
        "the Linux suite's two parts with the Windows suite (`coverage combine` through "
        "`[tool.coverage.paths]`, `results/builder108b/combine.sh`).",
        "",
        "| measurement | commit | statements | per cent | branches | per cent | excluded lines |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def _platform_rows(tag: str) -> list[str]:
    rows = []
    for part, label in (
        ("linux_nocuda", "WSL2, not `cuda`"),
        ("linux_cuda", "WSL2, `cuda`"),
        ("windows", "Windows"),
    ):
        cov = _load(ROUND1_SUITES / tag / f"{part}.json")
        if cov is None:
            continue
        t = cov["totals"]
        rows.append(
            f"| {label} | {t['covered_lines']} of {t['num_statements']} | "
            f"{t['covered_branches']} of {t['num_branches']} |"
        )
    return rows


def _left(cov: dict) -> list[tuple[str, str]]:
    """Every (file, line or arm) a coverage record leaves, in file order."""
    out = []
    for path, d in sorted(cov["files"].items(), key=lambda kv: _cov_name(kv[0])):
        name = _cov_name(path)
        out += [(name, str(x)) for x in d["missing_lines"]]
        out += [(name, f"{a}->{b}") for a, b in d.get("missing_branches") or []]
    return out


def _source_line(commit: str, name: str, line: int) -> str:
    try:
        text = _git("show", f"{commit}:{name}").splitlines()
    except subprocess.CalledProcessError:
        return "?"
    return text[line - 1].strip() if 0 < line <= len(text) else "?"


def r2() -> list[str]:
    """R2: what round 1's first measurement left, each sorted."""
    cov = _load(ROUND1_SUITES / "c1" / "combined.json")
    if cov is None:
        return []
    commit = (ROUND1_SUITES / "c1" / "linux.commit").read_text(encoding="utf-8").strip()
    lines = [
        "## R2. What the first commit's measurement left, sorted",
        "",
        f"At {commit[:12]}, every process, both platforms. Each part alone:",
        "",
        "| part | statements | branches |",
        "|---|---|---|",
        *_platform_rows("c1"),
        "",
        "Each statement or branch arm (`a->b`, an arm from line a to b, a negative b "
        "the function's exit) the combined record leaves, with its source at that "
        "commit and how round 1 sorted it.",
        "",
        "| file | line or arm | source | sorted | why, or the test that reaches it |",
        "|---|---|---|---|---|",
    ]
    unsorted = 0
    for name, where in _left(cov):
        at = int(where.split("->")[0])
        source = _source_line(commit, name, at).replace("|", "\\|")
        kind, why = SORTED.get((name, where), ("UNSORTED", ""))
        unsorted += kind == "UNSORTED"
        lines.append(f"| {name} | {where} | `{source}` | {kind} | {why} |")
    counts: dict[str, int] = {}
    for name, where in _left(cov):
        kind = SORTED.get((name, where), ("UNSORTED", ""))[0]
        counts[kind] = counts.get(kind, 0) + 1
    lines += [
        "",
        ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + ".",
        "",
    ]
    return lines


_PRAGMA = re.compile(r"#\s*pragma:\s*no (cover|branch)\s*--\s*(.*)$")


def r3() -> list[str]:
    """R3: round 1's head: what is excluded, with its reason, and what is left."""
    cov = _load(ROUND1_SUITES / "head" / "combined.json")
    if cov is None:
        return []
    commit = (
        (ROUND1_SUITES / "head" / "linux.commit").read_text(encoding="utf-8").strip()
    )
    lines = [
        "## R3. Round 1's head: the exclusions and what is left",
        "",
        f"At {commit[:12]}, every process, both platforms. Each part alone:",
        "",
        "| part | statements | branches |",
        "|---|---|---|",
        *_platform_rows("head"),
        "",
        "Every `# pragma: no cover` and `# pragma: no branch` under `src/` at that "
        "commit, with the reason on its line:",
        "",
        "| file | line | pragma | reason |",
        "|---|---|---|---|",
    ]
    for name in _git("ls-tree", "-r", "--name-only", commit, "src").split():
        if not name.endswith(".py"):
            continue
        for n, text in enumerate(_git("show", f"{commit}:{name}").splitlines(), 1):
            m = _PRAGMA.search(text)
            if m:
                lines.append(
                    f"| {name} | {n} | no {m.group(1)} | {m.group(2).strip()} |"
                )
    left = _left(cov)
    lines += [
        "",
        "Statements and branch arms the head's record leaves: "
        + (", ".join(f"{n} {w}" for n, w in left) if left else "none")
        + ".",
        "",
    ]
    return lines


R1_SUITES = (
    ("CTest, every test (the CUDA build)", "ctest"),
    ("CTest, the `cuda` label", "ctest_cuda"),
    ("the device's parity modules (`tests/test_core_cuda_*.py`)", "cuda_parity"),
    ("the Linux suite, not `cuda` (WSL2)", "linux_nocuda"),
    ("the Linux suite, `cuda` (WSL2)", "linux_cuda"),
    ("the Windows suite", "windows"),
)


def _outcomes(path: Path) -> dict[str, str]:
    """A JUnit record's test cases by pytest node id: passed, failed or skipped."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for case in ET.parse(path).getroot().iter("testcase"):
        parts = (case.get("classname") or "").split(".")
        if len(parts) < 2:
            continue  # a module skipped whole, recorded as no test of its own
        node = "::".join(
            ["/".join(parts[:2]) + ".py", *parts[2:], case.get("name", "")]
        )
        if case.find("failure") is not None or case.find("error") is not None:
            out[node] = "failed"
        elif case.find("skipped") is not None:
            out[node] = "skipped"
        else:
            out[node] = "passed"
    return out


def _collected(path: Path) -> list[str]:
    """The node ids a ``--collect-only -q`` log lists."""
    if not path.exists():
        return []
    return [
        x.strip()
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.startswith("tests/") and "::" in x
    ]


def _tier_rows(folder: Path) -> list[str]:
    """Per tier on WSL2: collected, and passed, failed and skipped in the two parts' runs."""
    outcomes = {
        **_outcomes(folder / "linux_nocuda.xml"),
        **_outcomes(folder / "linux_cuda.xml"),
    }
    every = _collected(folder / "collect_all.log")
    rows, seen = [], set()
    for tier in ("unit", "integration", "validation"):
        nodes = _collected(folder / f"collect_{tier}.log")
        seen.update(nodes)
        rows.append((tier, nodes))
    rows.append(("no tier marker", [n for n in every if n not in seen]))
    rows.append(("all", every))
    out = []
    for tier, nodes in rows:
        got = [outcomes.get(n, "not in a record") for n in nodes]
        out.append(
            f"| {tier} | {len(nodes)} | {got.count('passed')} | {got.count('failed')} | "
            f"{got.count('skipped')} | {got.count('not in a record')} |"
        )
    return out


def r4() -> list[str]:
    """R4: the suites at round 1's head."""
    folder = ROUND1_SUITES / "head"
    rows = []
    for label, stem in R1_SUITES:
        counts = _junit(folder / f"{stem}.xml")
        if counts is None:
            continue
        passed = (
            counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
        )
        rows.append(
            f"| {label} | {counts['tests']} | {passed} | {counts['failures']} | "
            f"{counts['errors']} | {counts['skipped']} |"
        )
    if not rows:
        return []
    commit = _commit_of(folder, "linux.commit")
    return [
        "## R4. The suites at round 1's head",
        "",
        f"At {commit}: the CUDA build under `-Werror`, CTest and the device's parity "
        "modules under `CFD_REQUIRE_CUDA=1`, alone on the device; the Linux suite in "
        "two parts by the `cuda` marker (the second alone on the device) and the "
        "Windows suite, each under coverage (R1). From the JUnit records in "
        "`results/builder108b/suites/head/`.",
        "",
        "| suite | tests | passed | failed | errors | skipped |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "The tiers on WSL2, where every test runs: each tier's node ids "
        "(`--collect-only -q -m <tier>`) matched to the two parts' JUnit records.",
        "",
        "| tier | collected | passed | failed | skipped | not in a record |",
        "|---|---|---|---|---|---|",
        *_tier_rows(folder),
        "",
    ]


def r5() -> list[str]:
    """R5: section 1's runs remade at round 1's head, against origin/main's files."""
    record = _load(ROUND1 / "s1" / "compare.json")
    if record is None:
        return []
    rows = [
        f"| {f['file']} | {f['datasets']} | {'yes' if f['holds'] else 'NO'} | "
        f"{', '.join(f['differing datasets'] + f['differing attributes']) or 'none'} |"
        for f in record["files"]
    ]
    held = sum(1 for f in record["files"] if f["holds"])
    return [
        "## R5. Section 1's runs remade at round 1's head",
        "",
        f"The ten scenarios under `core` and `cuda` and both restarts, through the "
        f"runner at {record['tree']['commit'][:12]} (its wait for its child changed in "
        "round 1), each against the gate's file of the same run from origin/main's "
        "code (`results/builder108/s1/runs/before`), by `compare_runs.file_differences`.",
        "",
        "| file | datasets | equal | differing |",
        "|---|---|---|---|",
        *rows,
        "",
        f"{held} of {len(rows)} equal.",
        "",
    ]


def r6() -> list[str]:
    """R6: the planted defects at round 1's head."""
    python = _plant_rows(ROUND1 / "plants")
    core = _plant_rows(ROUND1 / "plants_core")
    rows = []
    for r in python:
        if "plant" not in r:
            continue
        failed = (
            ", ".join(sorted({f.split("::")[-1] for f in r.get("failed", [])}))
            or "none"
        )
        rows.append(
            f"| runner | {r['origin']} | {r['plant']} | {r['what']} | "
            f"{'yes' if r.get('caught') else 'NO'} | {failed} |"
        )
    for r in core:
        if r.get("plant", "").startswith("unplanted"):
            continue
        origin = "builder" if r["plant"].startswith("b_") else "tester"
        nets = r.get("caught_by") or []
        rows.append(
            f"| device code | {origin} | {r['plant']} | {r['what']} | "
            f"{'yes' if nets else 'NO'} | {', '.join(nets) or 'none'} |"
        )
    if not rows:
        return []
    caught = sum(1 for x in rows if "| yes |" in x)
    unplanted = []
    for r in python + core:
        if r.get("plant", "unplanted").startswith("unplanted"):
            for n in r.get("nets", []):
                unplanted.append(f"| {n['net']} | {n['exit']} | {n['summary']} |")
    return [
        "## R6. The planted defects at round 1's head",
        "",
        "Each applied alone to a copy of the head's tree: the runner's "
        "(`results/builder108b/plants108b.py`: the builder's thirteen of prompt 108 "
        "and the tester's fourteen, each ported to the runner as round 1 changed it, "
        "and round 1's own), and the device code's "
        "(`results/builder108b/plants_core.py`, the tester's eighteen, the builder's "
        "five among them, each built). Caught where a net fails with a summary; a "
        "net that crashed or timed out is not a catch.",
        "",
        "| code | origin | plant | what | caught | failed |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        f"{caught} of {len(rows)} caught. The unchanged tree, after the plants:",
        "",
        "| net | exit | summary |",
        "|---|---|---|",
        *unplanted,
        "",
    ]


def r8() -> list[str]:
    """R8: the validation rows of record by VAL id, under the three backends."""
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((RESULTS / "rows").glob("*.json"))
    ]
    if not records:
        return []

    def cell(s: dict | None) -> str:
        if s is None:
            return "no record"
        verdict = {True: "PASS", False: "FAIL", None: "reported"}[s["passed"]]
        return f"{verdict}, {s['value']:.6g}"

    lines = [
        "## R8. The validation tests of record under each backend",
        "",
        "CLAUDE.md's Validation Tests table for the rows the harness runs "
        "(`benchmarks/results.jsonl`; T8 gives each row's stop and outer count). A "
        "row whose `passed` is None is reported, not scored, on every backend alike.",
        "",
        "| ID | case | method | criterion | reference | core | cuda |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        val = "VAL-" + r["case"].split("_", 1)[0].removeprefix("val")
        lines.append(
            f"| {val} | {r['case']} | {r['method']} | {r['reference']['metric']} | "
            f"{cell(r['reference'])} | {cell(r['core'])} | {cell(r['cuda'])} |"
        )
    return [*lines, ""]


def r7() -> list[str]:
    """R7: the device interrupt test repeated on the unchanged head (test 108 U1)."""
    runs = _plant_rows(ROUND1 / "u1")
    if not runs:
        return []
    passed = sum(1 for r in runs if r["exit"] == 0)
    return [
        "## R7. The device interrupt test repeated (test 108 U1)",
        "",
        "`test_an_interrupt_mid_march_leaves_a_file_that_restarts_to_the_whole_run`, "
        "which now waits for the march's first checkpoint before it signals, run "
        "again and again on the head's unchanged tree under `CFD_REQUIRE_CUDA=1`, "
        "alone on the device.",
        "",
        f"{passed} of {len(runs)} runs passed.",
        "",
    ]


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
        # Every stage is on the device, so no row has a refusal to give: a row
        # with no cuda record crashed or failed, and fails the prediction
        # (review 108 S5).
        failed = [r for r in rows if r["cuda"] is None or r["exit"] != 0]
        kept = [
            r
            for r in rows
            if r not in failed
            and r["cuda"]["passed"] == r["reference"]["passed"]
            and r["cuda"]["stop_reason"] == r["reference"]["stop_reason"]
        ]
        verdict = "HOLDS" if len(kept) == len(rows) else "FAILS"
        lines.append(
            f"| (c) | {len(kept)} of {len(rows)} rows keep the reference's verdict and "
            f"stop under cuda; {len(failed)} with no cuda record or a non-zero exit | "
            f"{verdict} |"
        )
    r = ratios().get(probe108.PRODUCT)
    made = [s for s in sessions() if s["grid"] == probe108.PRODUCT]
    if len(made) == probe108.TIMING_SESSIONS[probe108.PRODUCT]:
        counted = [] if r is None else r["sessions"]
        if len(counted) == len(made):
            median = r["median"]["reference/cuda"]
            each = ", ".join(f"{s['reference/cuda']:.1f}" for s in counted)
            lines.append(
                f"| (d) | 320x120 reference over cuda, median {median:.2f} (sessions "
                f"{each}) against 30 | {'HOLDS' if median >= 30 else 'FAILS'} |"
            )
        else:
            lines.append(
                f"| (d) | {len(counted)} of {len(made)} 320x120 sessions counted (a "
                "session with a run that did not exit 0 is not) | FAILS |"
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


def _has_probe(commit: str) -> bool:
    """Whether the probe exists at COMMIT (a record older than it was made without it)."""
    return (
        subprocess.run(
            ["git", "cat-file", "-e", f"{commit}:{PROBE}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def _differences(commit: str, latest: str) -> list[str]:
    """What a record of COMMIT is computed by that differs at LATEST."""
    files = _git("diff", "--name-only", commit, latest, "--", *COMPUTED_BY).split()
    out = [f for f in files if f != PROBE]
    if PROBE in files and not (_has_probe(commit) and _has_probe(latest)):
        # Refused by name (review 108 S5): no definitions to compare.
        out.append(f"{PROBE} (absent at one of {commit[:12]} and {latest[:12]})")
    elif PROBE in files:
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
        if PROBE in files and _has_probe(c) and _has_probe(latest):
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
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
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


# The gate report holds copies of three tables (round 1: CLAUDE.md's Test Results
# template asks for them in the report), each between its markers, its heading one
# level down.
REPORT = ROOT / "docs" / "reports" / "phase6_gate_report.md"
EMBEDDED = {"suites": r4, "validation": r8, "coverage": r1}


def embedded(report: str) -> str:
    """REPORT's text with each embedded region holding its table as the records give it."""
    for name, table in EMBEDDED.items():
        begin, end = (
            f"<!-- tables108 {name} begin -->",
            f"<!-- tables108 {name} end -->",
        )
        if begin not in report or end not in report:
            continue
        head, rest = report.split(begin, 1)
        _, tail = rest.split(end, 1)
        lines = table()
        if lines and lines[0].startswith("## "):
            lines = ["#" + lines[0], *lines[1:]]
        body = "\n".join(lines).strip()
        report = f"{head}{begin}\n{body}\n{end}{tail}"
    return report


def main(argv: list[str] | None = None) -> int:
    """Write the tables, or with --check compare them with the file and check the commits."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render()
    report = REPORT.read_text(encoding="utf-8")
    if args.check:
        bad = differing_commits()
        if bad:
            print("records of commits whose code differs:", *bad, sep="\n  ")
            return 1
        if OUT.read_text(encoding="utf-8") != text:
            print("tables108.md is not what the records give")
            return 1
        if embedded(report) != report:
            print(
                "the gate report's copies of the tables are not what the records give"
            )
            return 1
        print("tables108.md and the report's copies match the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    REPORT.write_text(embedded(report), encoding="utf-8", newline="\n")
    print("wrote", OUT, "and the report's copies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
