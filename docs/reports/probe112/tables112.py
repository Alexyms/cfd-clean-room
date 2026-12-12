"""Prompt 112's tables, generated from the records in ``docs/reports/probe112/records/``.

    python docs/reports/probe112/tables112.py --write   # write tables112.md
    python docs/reports/probe112/tables112.py --check   # fail when it would change

Every number in the report's tables comes from a record here; the report
points at the tables and restates none of their numbers.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
OUT = HERE / "tables112.md"


def load(name: str) -> dict | None:
    """A record, or None while it has not been made."""
    path = RECORDS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def trial_table(trial: dict) -> list[str]:
    """T0: the 80x30 trial that informed the predictions (not a product record)."""
    longest = "; ".join(
        f"{row['spot']} {row['clean_seconds']:.0f} s"
        + (" (capped)" if row["capped"] else "")
        for row in trial["longest_clean_at_the_largest_size"]
    )
    runs = ", ".join(f"{k} run(s): {v}" for k, v in trial["runs_per_spot"].items())
    greedy = ", ".join(f"{s:.2f}" for s in trial["greedy_shares"])
    return [
        "## T0. The 80x30 trial, before the predictions",
        "",
        "The product batch's configuration on 80x30 (`trial80_spec.yaml`), the compiled "
        "core on the CPU, a 0.8 m spacing; summarised by `trial112.py`. Coarse, and not "
        "the product's answer.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Spots | {trial['spots']} |",
        f"| Coverage of the configured four, default floor, size 1 | {trial['coverage_configured']:.3f} |",
        f"| Coverage of the searched four (nearest points), default floor, size 1 | {trial['coverage_searched_nearest_points']:.3f} |",
        f"| Greedy coverage at 1 to 8 sensors | {greedy} |",
        f"| Longest clean times at the largest size | {longest} |",
        f"| Share of spots capped | {trial['capped_share']:.3f} |",
        f"| Runs per spot | {runs} |",
        f"| Wall time of the trial | {trial['wall_seconds_total']:.0f} s |",
        "",
    ]


def gate_table(timing: dict) -> list[str]:
    """T1: each timed spot's wall time, its runs and what ran before it."""
    lines = [
        "## T1. The gate's two spots on 320x120 under `cuda`",
        "",
        "Each run as the batch runs it, alone on the device, held busy a second before "
        "it. A spot's wall time runs from its first `scripts/run_scenario.py` call to "
        "its record in place.",
        "",
        "| Spot | Wall (s) | Runs (s each) | Segments' ends (s) | Run end after the release's start (s) | Capped | Frame interval (s) | Device users before |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for spot in timing["spots"]:
        calls = ", ".join(f"{c['seconds']:.1f}" for c in spot["calls"])
        ends = ", ".join(f"{e:g}" for e in spot["segments"])
        users = "; ".join(spot["users_before"]) or "none"
        lines.append(
            f"| {spot['name']} | {spot['wall_seconds']:.1f} | {calls} | {ends} | "
            f"{spot['run_end']:.2f} | {spot['capped']} | {spot['frame_interval']:.3f} | "
            f"{users} |"
        )
    env = timing["environment"]
    lines += ["", f"Commit `{env['commit']}`; `_cfdcore` `{env['cfdcore']}`.", ""]
    return lines


def reproduction_table(record: dict) -> list[str]:
    """T2: each spot's readings against prompt 110's run file."""
    lines = [
        "## T2. The two spots against prompt 110's run files",
        "",
        "Over prompt 110's steps (its run ended at 120 s); the steps after are the "
        "batch's continuation.",
        "",
        "| Spot | Prompt 110's last step | Dataset | Shape | Bit for bit | Steps after |",
        "|---|---|---|---|---|---|",
    ]
    for spot in record["spots"]:
        for key, row in spot["datasets"].items():
            lines.append(
                f"| {spot['name']} | {spot['prompt110_last_step']} | `{key}` | "
                f"{row['shape']} | {row['bitwise_equal']} | {spot['steps_after']} |"
            )
    return [*lines, ""]


def projection_table(record: dict) -> list[str]:
    """T3: the batch per spacing, and the spacing chosen."""
    lines = [
        "## T3. The product batch projected per spacing",
        "",
        f"A spot at the two spots' mean, {record['mean_spot_seconds']:.1f} s; a spot "
        f"run to the cap, {record['segments_to_the_cap']} runs at the mean run's "
        f"{record['mean_segment_seconds']:.1f} s, {record['capped_spot_seconds']:.1f} s. "
        f"A spot's record takes {record['bytes_per_spot'] / 1e6:.2f} MB on disk, the "
        f"levels and points {record['bytes_shared'] / 1e6:.2f} MB once. The budget is "
        f"{record['budget_hours']:g} hours.",
        "",
        "| Spacing (m) | Spots | Hours at the mean | Hours if every spot ran to the cap | Record (MB) |",
        "|---|---|---|---|---|",
    ]
    for row in record["rows"]:
        lines.append(
            f"| {row['spacing']:g} | {row['spots']} | {row['hours_at_the_mean']:.2f} | "
            f"{row['hours_all_capped']:.2f} | {row['record_megabytes']:.0f} |"
        )
    chosen = record["chosen_spacing"]
    lines += [
        "",
        f"Chosen: the finest spacing whose hours at the mean fit the budget, "
        f"**{chosen:g} m**."
        if chosen is not None
        else "No spacing fits the budget.",
        "",
    ]
    return lines


def checks_table(record: dict) -> list[str]:
    """T4: the suite's counts and runs."""
    c, w, k = record["collected"], record["windows_suite"], record["kernel_class"]
    return [
        "## T4. The suite",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Collected on Windows, origin/main then this branch | {c['windows_origin_main']}, {c['windows_branch']} |",
        f"| Collected under WSL2, origin/main then this branch | {c['wsl_origin_main']}, {c['wsl_branch']} |",
        f"| Whole Windows suite at {w['commit']} (JUnit results) | {w['results']}: {w['passed']} passed, {w['skipped']} skipped, {w['failed']} failed, {w['errors']} errors |",
        f"| The tool's kernel class at {k['commit']} | {k['passed']} passed, {k['failed']} failed ({k['failed_test']}); fixed in {k['fixed_in']}, {k['rerun_passed']} rerun and passed |",
        "",
    ]


def plants_table(record: dict) -> list[str]:
    """T5: each plant of round 1, the tests it fails and whether any other test does."""
    lines = [
        "## T5. Round 1's plants (prompt 112b)",
        "",
        "Each plant is one line of a source file changed in a scratch copy of "
        f"`{record['commit']}` (`plants112b.py`), and `{'`, `'.join(record['files'])}` "
        "run there. The new classes are `TestTheReferenceOnTheBatch` and "
        "`TestTheRecordsTimeOrigin`.",
        "",
        "| Plant | Defect | File | Tests run | Failed in the new classes | Failed in any other test |",
        "|---|---|---|---|---|---|",
    ]
    for run in record["runs"]:
        new = "<br>".join(f"`{n}`" for n in run["new_failed"]) or "none"
        others = "<br>".join(f"`{n}`" for n in run["others_failed"]) or "none"
        lines.append(
            f"| {run['id']} | {run['what']} | `{run.get('file', '-')}` | "
            f"{run['tests']} | {new} | {others} |"
        )
    return [*lines, ""]


def round_table(record: dict) -> list[str]:
    """T6: round 1's counts."""
    c, r = record["collected"], record["runs"]
    return [
        "## T6. Round 1's counts",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Collected on Windows, before then after | {c['windows_before']}, {c['windows_after']} (difference {c['windows_after'] - c['windows_before']}) |",
        f"| Collected under WSL2, before then after | {c['wsl_before']}, {c['wsl_after']} (difference {c['wsl_after'] - c['wsl_before']}) |",
        *[f"| {row['check']} | {row['result']} |" for row in r],
        "",
    ]


def round2_plants_table(record: dict) -> list[str]:
    """T7: each plant of round 2, whether the new test fails and on which case."""
    lines = [
        "## T7. Round 2's plants (prompt 112c)",
        "",
        "Each plant is one line of `src/decision_reference.py` changed in a scratch copy "
        f"of `{record['commit']}` (`plants112c.py`), and `{'`, `'.join(record['files'])}` "
        "run there. The new test is `TestCleanTime::test_the_two_ends_of_the_ladder`; its "
        "column gives the first "
        "line of its failure message, which names the case.",
        "",
        "| Plant | Line | Defect | Tests run | The new test | Failed in any other test |",
        "|---|---|---|---|---|---|",
    ]
    for run in record["runs"]:
        new = f"fails: `{run['new_message']}`" if run["new_failed"] else "passes"
        others = "<br>".join(f"`{n}`" for n in run["others_failed"]) or "none"
        lines.append(
            f"| {run['id']} | {run.get('line', '-')} | {run['what']} | {run['tests']} | "
            f"{new} | {others} |"
        )
    return [*lines, ""]


def round2_table(record: dict) -> list[str]:
    """T8: round 2's counts and runs."""
    c, r = record["collected"], record["runs"]
    lines = [
        "## T8. Round 2's counts",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Collected on Windows, before then after | {c['windows_before']}, {c['windows_after']} (difference {c['windows_after'] - c['windows_before']}) |",
        f"| Collected under WSL2, before then after | {c['wsl_before']}, {c['wsl_after']} (difference {c['wsl_after'] - c['wsl_before']}) |",
        *[f"| {row['check']} | {row['result']} |" for row in record["step0"]],
        *[f"| {row['check']} | {row['result']} |" for row in r],
        "",
    ]
    return lines


def _cell(text: str, width: int = 110) -> str:
    """A failure message fit for a table cell: one line, no pipe, shortened."""
    text = text.replace("|", "/").replace("`", "'")
    return text if len(text) <= width else text[: width - 3] + "..."


def round3_plants_table(record: dict) -> list[str]:
    """T9: each plant of round 3, the new tests' cases it fails and with what."""
    lines = [
        "## T9. Round 3's plants (prompt 112d)",
        "",
        "Each plant changes a few lines of `scripts/sysml_tool.py` in a scratch copy of "
        f"`{record['commit']}` (`plants112d.py`), and `{record['file']}` is run there under "
        f"WSL2 ({record['platform']}) with no namespace variable and no toolchain "
        "environment, as CI's test job runs it. A new test's cell lists its failing "
        "cases and the first line of the first case's message.",
        "",
        "| Plant | Defect | Tests run | Failed | New tests' failing cases | Failed in any other test |",
        "|---|---|---|---|---|---|",
    ]
    for run in record["runs"]:
        grouped: dict[str, list[str]] = {}
        first: dict[str, str] = {}
        for name, message in run["new_failed"].items():
            test, _, case = name.partition("[")
            grouped.setdefault(test, []).append(case.rstrip("]") or "-")
            first.setdefault(test, message)
        new = (
            "<br>".join(
                f"`{test.split('::')[1]}` [{', '.join(cases)}]: `{_cell(first[test])}`"
                for test, cases in grouped.items()
            )
            or "none"
        )
        others = "<br>".join(f"`{n}`" for n in run["others_failed"]) or "none"
        lines.append(
            f"| {run['id']} | {run['what']} | {run['tests']} | {run['failed']} | "
            f"{new} | {others} |"
        )
    lines += ["", "CI's failing test with a failing `unshare` first on `PATH`:", ""]
    lines += ["| Tree | Failed | Message |", "|---|---|---|"]
    for run in record["runs"]:
        ci = run.get("ci_test_with_failing_unshare")
        if ci is not None:
            lines.append(
                f"| {run['id']} | {ci['failed']} | `{_cell(ci['message'] or 'passes')}` |"
            )
    return [*lines, ""]


def round3_table(record: dict) -> list[str]:
    """T10: round 3's reproduction, counts and runs."""
    c = record["collected"]
    lines = [
        "## T10. Round 3's checks",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Collected on Windows, before then after | {c['windows_before']}, {c['windows_after']} (difference {c['windows_after'] - c['windows_before']}) |",
        f"| Collected under WSL2, before then after | {c['wsl_before']}, {c['wsl_after']} (difference {c['wsl_after'] - c['wsl_before']}) |",
        f"| New test cases, item 1 then item 2 | {c['new_item1']}, {c['new_item2']} |",
        *[
            f"| {row['check']} | {row['result']} |"
            for key in ("step0", "runs", "commands")
            for row in record[key]
        ],
        "",
    ]
    return lines


def render() -> str:
    """The whole document."""
    lines = [
        "# Prompt 112's tables",
        "",
        "Generated by `docs/reports/probe112/tables112.py` from "
        "`docs/reports/probe112/records/`. Do not edit by hand.",
        "",
    ]
    trial = load("trial80.json")
    if trial:
        lines += trial_table(trial)
    timing = load("gate_times.json")
    if timing:
        lines += gate_table(timing)
    reproduction = load("reproduction.json")
    if reproduction:
        lines += reproduction_table(reproduction)
    projection = load("projection.json")
    if projection:
        lines += projection_table(projection)
    checks = load("checks.json")
    if checks:
        lines += checks_table(checks)
    plants = load("round1_plants.json")
    if plants:
        lines += plants_table(plants)
    counts = load("round1_checks.json")
    if counts:
        lines += round_table(counts)
    plants2 = load("round2_plants.json")
    if plants2:
        lines += round2_plants_table(plants2)
    counts2 = load("round2_checks.json")
    if counts2:
        lines += round2_table(counts2)
    plants3 = load("round3_plants.json")
    if plants3:
        lines += round3_plants_table(plants3)
    counts3 = load("round3_checks.json")
    if counts3:
        lines += round3_table(counts3)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str]) -> int:
    """``--write`` or ``--check``."""
    text = render()
    if argv == ["--write"]:
        OUT.write_text(text, encoding="utf-8", newline="\n")
        return 0
    if argv == ["--check"]:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("tables112.md is stale: run --write", file=sys.stderr)
            return 1
        print("tables112.md matches its records")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
