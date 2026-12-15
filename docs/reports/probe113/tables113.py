"""Tables T1 to T16 of prompt 113's report and its three fix rounds, generated from the records in ``records/``.

python docs/reports/probe113/tables113.py          # write tables113.md
python docs/reports/probe113/tables113.py --check  # exit 1 if it is stale
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
OUT = HERE / "tables113.md"


def load(name: str) -> dict:
    return json.loads((RECORDS / name).read_text(encoding="utf-8"))


def pct(share: float) -> str:
    return f"{100.0 * share:.1f}%"


def t1() -> list[str]:
    loss = load("loss.json")
    full = loss["full"]
    lines = [
        "## T1. What thinning the candidates would lose",
        "",
        f"The reference on the full records and on the records cut to the candidates each spacing keeps, at the default floor ({loss['floor']:.1f} per m3) and the unit release (`loss113.py`). Greedy's largest drop is over 1 to 8 sensors; the limit is {100 * loss['limit_drop']:.0f} points within {loss['limit_mb']:.0f} MB. No spacing (every candidate) is what the page ships.",
        "",
        "| Spacing (m) | Candidates kept | Page data (MB) | Configured four | Greedy, 1 to 8 sensors | Largest drop (points) | Some candidate detects | Within the limits |",
        "|---|---|---|---|---|---|---|---|",
        f"| full records | {loss['rows'][0]['candidates']} | | {pct(full['configured'])} | {', '.join(pct(s) for s in full['greedy_shares'])} | | {pct(full['some_candidate'])} | |",
    ]
    for row in loss["rows"]:
        spacing = "none" if row["spacing"] is None else f"{row['spacing']:g}"
        lines.append(
            f"| {spacing} | {row['candidates_kept']} | {row['size_mb']:.2f} | {pct(row['configured'])} | "
            f"{', '.join(pct(s) for s in row['greedy_shares'])} | {100 * row['largest_drop']:.2f} | "
            f"{pct(row['some_candidate'])} | {'yes' if row['within'] else 'no'} |"
        )
    lines += [
        "",
        "Greedy's layout on the full records, in the order added (point, x m, y m): "
        + "; ".join(
            f"{p} ({x:.3f}, {y:.3f})"
            for p, (x, y) in zip(
                full["greedy_sensors"], full["greedy_positions"], strict=True
            )
        )
        + ".",
        "",
        f"Records `{loss['records']}`, sha256 `{loss['records_sha256']}`.",
    ]
    return lines


def t2() -> list[str]:
    parity = load("parity_product.json")
    return [
        "## T2. The page's data",
        "",
        "`python scripts/page_data.py results/decision/release_records.h5` (configuration `configs/decision/page.yaml`, spacing none), into `site/decision_tools/data/records.js`, which is not committed.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Records' sha256 | `{parity['records_sha256']}` |",
        f"| `records.js` sha256 | `{parity['data_sha256']}` |",
        f"| `records.js` size | {parity['data_bytes'] / 1e6:.2f} MB |",
    ]


def t3() -> list[str]:
    parity = load("parity_product.json")
    lines = [
        "## T3. Parity on the product's data",
        "",
        f"`tests/js/parity.mjs` on the product's page data against the reference's answers from the batch file, the states of `tests/test_decision_page.py::parity_cases` (`parity113.py`; {parity['node']}, {parity['platform']}). Every value is compared; tolerance {parity['runs']['clean']['tolerance']['absolute']:g} absolute plus {parity['runs']['clean']['tolerance']['relative']:g} relative, indices and flags exactly.",
        "",
        "| Run | Cases | Values compared | Differences | Exit |",
        "|---|---|---|---|---|",
    ]
    for name, run in parity["runs"].items():
        lines.append(
            f"| {name} | {run['cases']} | {run['compared']} | {run['differences']} | {run['exit']} |"
        )
    words = parity["runs"]["clean"]["words"]
    lines += ["", "The words of REQ-U03 in the clean run:", ""]
    for w in words:
        text = w.get("text") or " / ".join(w.get("texts", []))
        lines.append(f'- {w["check"]}: {"right" if w["ok"] else "wrong"}: "{text}"')
    return lines


def t4() -> list[str]:
    lines = [
        "## T4. The page in a browser, networking refused",
        "",
        "Chrome headless, every request sent to a closed local port and every host name unresolvable, driven over a pipe (`browser113.mjs`). Each control changed and changed back three times; the time runs from the change to the next frame painted.",
        "",
        "| Opened | Browser | Requests the page made | Slowest control (ms) | Every control's slowest (ms) |",
        "|---|---|---|---|---|",
    ]
    for name in ("browser_file.json", "browser_served.json"):
        r = load(name)
        slowest = max(r["slowest"].items(), key=lambda kv: kv[1])
        lines.append(
            f"| {r['url']} | {r['browser']} | {'<br>'.join(r['requests'])} | {slowest[0]}, {slowest[1]:.0f} | "
            + ", ".join(f"{k} {v:.0f}" for k, v in r["slowest"].items())
            + " |"
        )
    return lines


def t5() -> list[str]:
    ref = load("default_state.json")
    shown = load("browser_file.json")["sentences"]
    return [
        "## T5. The default state: the page's sentences and the reference's values",
        "",
        "The sentences as the browser showed them (`browser_file.json`) beside the reference's values for the same state (`default113.py`). The screenshot is `default_state.png`.",
        "",
        "| Answer | The page's sentence | The reference's values |",
        "|---|---|---|",
        f"| Placement | {shown['placement']} | best 4: {pct(ref['greedy_4'])} |",
        f"| Coverage | {shown['coverage']} | configured four: {pct(ref['coverage_configured'])}; missed {ref['missed_configured']} of {ref['spots']} |",
        f"| Tracing | {shown['backtrack']} | release {ref['release_spot']} at ({ref['release_centre'][0]:.2f}, {ref['release_centre'][1]:.2f}) m, size {ref['demonstration_size']:.3f}, {ref['fired']} sensor(s) fire; consistent {ref['consistent']}; true spot consistent: {ref['true_spot_consistent']} |",
        f"| Clean time | {shown['clean']} | at the release spot {ref['clean_at_release_spot']:.1f} s; median {ref['clean_median']:.1f} s; longer than the run: {ref['clean_longer_than_the_run']}; cap {ref['cap_minutes']:g} minutes |",
    ]


def t6() -> list[str]:
    score = load("score.json")
    b, c, d = score["b"], score["c"], score["d"]
    lines = [
        "## T6. Prompt 112's predictions (b) to (d), scored",
        "",
        f"From the product records with the reference (`score113.py`), against the text of {score['predictions']}.",
        "",
        "| Prediction | Stated | Measured |",
        "|---|---|---|",
        f"| (b) configured four's coverage | 15 to 35% | {pct(b['configured'])} |",
        f"| (b) searched layout's coverage | 8 to 25% | {pct(b['searched'])} |",
        f"| (b) configured more than searched | yes | {'yes' if b['configured'] > b['searched'] else 'no'} |",
        f"| (c) capped spots, by region (size {c['size']:g}) | above the bench, then the upper corners | "
        + ", ".join(f"{k}: {v}" for k, v in sorted(c["capped_by_region"].items()))
        + " |",
        f"| (c) the {len(c['longest_uncapped'])} longest clean times not capped, by region | above the bench, then the upper corners | "
        + ", ".join(
            f"{k}: {v}" for k, v in sorted(c["longest_uncapped_by_region"].items())
        )
        + " |",
        f"| (d) share of spots capped | 3 to 15% | {pct(d['share'])} ({d['capped']} of {d['spots']}) |",
        "",
        "Prompt 110's searched layout at the record's nearest points: "
        + "; ".join(
            f"{s['name']} point {s['point']} ({s['distance'] * 1000:.0f} mm away)"
            for s in b["searched_points"]
        )
        + ".",
        "",
        "The ten longest clean times not capped: "
        + "; ".join(
            f"{r['spot']} {r['clean_seconds']:.0f} s ({r['region']})"
            for r in c["longest_uncapped"][:10]
        )
        + ".",
    ]
    return lines


def t7() -> list[str]:
    lines = [
        "## T7. Counts and preamble plants",
        "",
        "| Platform | Base | Head | Collected before | After | Added |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("counts_windows.json", "counts_wsl.json"):
        if (RECORDS / name).is_file():
            r = load(name)
            lines.append(
                f"| {r['platform']} | {r['base']} | {r['head']} | {r['before']} | {r['after']} | {r['added']} |"
            )
    plants = load("preamble_plants.json")
    lines += [
        "",
        f"Preamble b's plants (`plants113.py`, head {plants['head']}, {plants['platform']}), the guard class run in an archive copy each:",
        "",
        "| Plant | What | Result | Failing tests |",
        "|---|---|---|---|",
    ]
    for p in plants["plants"]:
        failed = "<br>".join(f.split("::", 1)[-1] for f in p["failed"]) or "none"
        lines.append(f"| {p['id']} | {p['what']} | {p['summary']} | {failed} |")
    return lines


def t8() -> list[str]:
    record = load("plants113b.json")
    lines = [
        "## T8. Round 1 (prompt 113b): the new tests against 7850f3d's page, and each plant",
        "",
        f"`plants113b.py` at head {record['head']}: each row a `git archive` copy of HEAD with one change, `tests/test_decision_page.py` run there on the 80x30 trial and the product's records, Node required. `base` is the page's four files as they were at {record['base']}; `head` is no change. A plant is caught on a data set when a test of that data set fails.",
        "",
        "| Run | Finding | What | Tests run | Failed | Caught on the trial | Caught on the product |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in record["rows"]:
        finding = row["finding"] or ""
        lines.append(
            f"| {row['id']} | {finding} | {row['what']} | {row['tests']} | {len(row['failed'])} | "
            f"{'yes' if row['caught_trial'] else 'no'} | {'yes' if row['caught_product'] else 'no'} |"
        )
    base = next(r for r in record["rows"] if r["id"] == "base")
    lines += [
        "",
        f"The tests that fail on {record['base']}'s page ({len(base['failed'])}):",
        "",
    ]
    lines += [f"- `{name}`" for name in base["failed"]]
    return lines


def t9() -> list[str]:
    record = load("capped.json")
    lines = [
        "## T9. Spots called longer than the run, and their runs",
        "",
        f"From the product records (`capped113b.py`; {record['spots']} spots, {record['capped_runs']} runs reached the cap). A spot is called longer than the run where the reference's clean time is infinite; the claim holds only where that spot's run reached the cap. The page refuses a size outside {record['size_range'][0]:g} to {record['size_range'][1]:g} units; 500 is shown for contrast.",
        "",
        "| Release size (units) | Inside the records' range | Called longer than the run | Of which the run stopped before the cap |",
        "|---|---|---|---|",
    ]
    for row in record["rows"]:
        lines.append(
            f"| {row['size']:g} | {'yes' if row['inside'] else 'no'} | {row['longer_than_the_run']} | {row['of_which_the_run_stopped_early']} |"
        )
    return lines


def t10() -> list[str]:
    parity = load("parity_product_113b.json")
    lines = [
        "## T10. Round 1: parity on the product's data, budgets from the records",
        "",
        f"As T3, with the budget cases and the two budget plants of prompt 113b (`parity113.py --out records/parity_product_113b.json`; {parity['node']}).",
        "",
        "| Run | Cases | Values compared | Differences | Exit |",
        "|---|---|---|---|---|",
    ]
    for name, run in parity["runs"].items():
        lines.append(
            f"| {name} | {run['cases']} | {run['compared']} | {run['differences']} | {run['exit']} |"
        )
    return lines


def t11() -> list[str]:
    old = load("browser_file.json")
    new = load("browser_file_113b.json")
    lines = [
        "## T11. Round 1: the page in Chrome, networking refused",
        "",
        "Double-clicked from its folder, as T4 (`browser113b.mjs`); the served case was not run again. The default state's sentences beside 7850f3d's record (`browser_file.json`), then the slowest time of each control.",
        "",
        "| Answer | Same as 7850f3d's record | The sentence now |",
        "|---|---|---|",
    ]
    for key in ("placement", "coverage", "backtrack", "clean"):
        same = old["sentences"][key] == new["sentences"][key]
        lines.append(f"| {key} | {'yes' if same else 'no'} | {new['sentences'][key]} |")
    slowest = max(new["slowest"].items(), key=lambda kv: kv[1])
    lines += [
        "",
        f"Requests: {', '.join(new['requests'])}. Slowest control: {slowest[0]}, {slowest[1]:.0f} ms. Every control's slowest (ms): "
        + ", ".join(f"{k} {v:.0f}" for k, v in new["slowest"].items())
        + ".",
    ]
    for name in ("count_empty", "size_500"):
        probe = new.get("probes", {}).get(name)
        if probe:
            lines += [
                "",
                f'{probe["what"]}: message shown: {"yes" if probe["status_shown"] else "no"}; status text "{probe["status"]}"; sentences:',
                "",
            ]
            lines += [f"- {key}: {text}" for key, text in probe["sentences"].items()]
    return lines


def t12() -> list[str]:
    lines = [
        "## T12. Round 1 counts",
        "",
        "| Platform | Base | Head | Collected before | After | Added |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("counts113b_windows.json", "counts113b_wsl.json"):
        if (RECORDS / name).is_file():
            r = load(name)
            lines.append(
                f"| {r['platform']} | {r['base']} | {r['head']} | {r['before']} | {r['after']} | {r['added']} |"
            )
    return lines


def t13() -> list[str]:
    record = load("plants113c.json")
    lines = [
        "## T13. Round 2 (prompt 113c): the new tests against 8b13e92's page, and each plant",
        "",
        f"`plants113c.py` at head {record['head']}: each row a `git archive` copy with one change, the page tests of `tests/test_decision_page.py` run there on the 80x30 trial and the product's records, Node required. `base` is HEAD with the page's four files as they were at {record['base']}; `head` is no change, the parity tests included. A plant's row is on HEAD; a row ending `@{record['base']}` is the same plant on {record['base']}, with that commit's tests. A plant is caught on a data set when a test of that data set fails.",
        "",
        "| Run | Finding | What | Tests run | Failed | Caught on the trial | Caught on the product |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in record["rows"]:
        finding = row["finding"] or ""
        lines.append(
            f"| {row['id']} | {finding} | {row['what']} | {row['tests']} | {len(row['failed'])} | "
            f"{'yes' if row['caught_trial'] else 'no'} | {'yes' if row['caught_product'] else 'no'} |"
        )
    base = next(r for r in record["rows"] if r["id"] == "base")
    lines += [
        "",
        f"The tests that fail on {record['base']}'s page ({len(base['failed'])}):",
        "",
    ]
    lines += [f"- `{name}`" for name in base["failed"]]
    return lines


def t14() -> list[str]:
    parity = load("parity_product_113c.json")
    old = load("browser_file_113b.json")
    new = load("browser_file_113c.json")
    low = new["floor_low"]
    lines = [
        "## T14. Round 2: parity on the product's data, and the page in Chrome",
        "",
        f"Parity as T10, at round 2's head (`parity113.py --out records/parity_product_113c.json`; {parity['node']}; data sha256 `{parity['data_sha256']}`).",
        "",
        "| Run | Cases | Values compared | Differences | Exit |",
        "|---|---|---|---|---|",
    ]
    for name, run in parity["runs"].items():
        lines.append(
            f"| {name} | {run['cases']} | {run['compared']} | {run['differences']} | {run['exit']} |"
        )
    lines += [
        "",
        "The page double-clicked from its folder in Chrome, networking refused (`browser113c.mjs`); the controls were not timed again and the served case was not run. The default state's sentences beside round 1's record (`browser_file_113b.json`):",
        "",
        "| Answer | Same as round 1's record | The sentence now |",
        "|---|---|---|",
    ]
    for key in ("placement", "coverage", "backtrack", "clean"):
        same = old["sentences"][key] == new["sentences"][key]
        lines.append(f"| {key} | {'yes' if same else 'no'} | {new['sentences'][key]} |")
    lines += [
        "",
        f'Then "Detections I enter" ({low["detections_carried"]} detection carried over) and a noise floor of {low["floor"]:g}:',
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Tracing sentence | {low['sentence']} |",
        f"| Detail line | {low['detail'] or '(empty)'} |",
        f"| Tracing refused | {'yes' if low['refused'] else 'no'} |",
        f"| A tracing computed (spots drawn as fitting or ruled out) | {'yes' if low['traced'] else 'no'} |",
        f"| Requests | {', '.join(new['requests'])} |",
        f"| Errors | {len(new['errors'])} |",
    ]
    return lines


def t15() -> list[str]:
    lines = [
        "## T15. Round 2 counts",
        "",
        "| Platform | Base | Head | Collected before | After | Added |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("counts113c_windows.json", "counts113c_wsl.json"):
        if (RECORDS / name).is_file():
            r = load(name)
            lines.append(
                f"| {r['platform']} | {r['base']} | {r['head']} | {r['before']} | {r['after']} | {r['added']} |"
            )
    return lines


def blank(row: dict, key: str) -> str:
    """A record's value as a cell, empty where the run gave none."""
    value = row.get(key)
    return "" if value is None else str(value)


def t16() -> list[str]:
    pipe = load("pipe113d.json")
    lines = [
        "## T16. Round 3: the harnesses' output through a pipe and into a file",
        "",
        f"At `{pipe['head']}` on {pipe['platform']}, {pipe['node']} (`pipe113d.py`). page.mjs runs the new test's steps, {pipe['snapshots']} snapshots of the default state; parity.mjs runs the test's states. \"exit restored\" is a copy outside the checkout ending with `process.exit` as at `3c98d3b`. Each run was given {pipe['limit_s']:.0f} s; a pipe's first write takes {pipe['pipe_buffer']} bytes on Linux.",
        "",
        "| Harness | Data | Output to | Ended on its own | Seconds | Bytes | Last line parses | Snapshots | Errors | Differences | Exit |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in pipe["runs"]:
        lines.append(
            f"| {r['harness']} | {r['data']} | {r['sink']} | {'yes' if r['ended'] else 'no'} | "
            f"{r['seconds']:.2f} | {blank(r, 'bytes')} | {'yes' if r.get('parses') else 'no'} | "
            f"{blank(r, 'snapshots')} | {blank(r, 'errors')} | {blank(r, 'differences')} | {blank(r, 'exit')} |"
        )
    old = pipe["new_test_with_old_exit"]
    wsl = pipe["wsl_node"]
    lines += [
        "",
        "| Check | Result |",
        "|---|---|",
        f"| The new test on this platform, page.mjs ending with `process.exit(0)` (an archive of the head) | exit {old['exit']}: {old['summary']} |",
        f'| `wsl -e bash -lc "which node"` | exit {wsl["exit"]}, {wsl["found"] or "nothing found"} |',
        "",
        "| Platform | Base | Head | Collected before | After | Added |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("counts113d_windows.json", "counts113d_wsl.json"):
        if (RECORDS / name).is_file():
            r = load(name)
            lines.append(
                f"| {r['platform']} | {r['base']} | {r['head']} | {r['before']} | {r['after']} | {r['added']} |"
            )
    return lines


def render() -> str:
    parts = [
        "<!-- GENERATED by docs/reports/probe113/tables113.py from records/. Do not edit by hand. -->",
        "# Prompt 113's tables",
        "",
    ]
    for table in (
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        t8,
        t9,
        t10,
        t11,
        t12,
        t13,
        t14,
        t15,
        t16,
    ):
        parts += [*table(), ""]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print("tables113.md is stale", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
