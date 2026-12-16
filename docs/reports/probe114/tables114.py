"""Prompt 114's tables, generated from the records in ``records/``.

    python docs/reports/probe114/tables114.py          # writes tables114.md
    python docs/reports/probe114/tables114.py --check  # exits 1 if tables114.md is stale

A table whose record does not exist yet says so in one line.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
OUT = HERE / "tables114.md"


def load(name: str) -> dict | None:
    path = RECORDS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pct(share: float) -> str:
    return f"{100.0 * share:.1f}%"


def seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value == float("inf"):
        return "not shown clean"
    return f"{value:.1f} s"


def flow_table(record: dict | None) -> list[str]:
    lines = ["## T1. The adapted room's flow solve, 320x120 under cuda", ""]
    if record is None:
        return [*lines, "No record yet (`flow114.py run`).", ""]
    flow = record.get("flow") or {}
    lines += [
        "| Exit | Outer iterations | Stop | Solve, s (run file) | Run, s (wall) | Device before | Commit |",
        "|---|---|---|---|---|---|---|",
        f"| {record['exit']} | {flow.get('outer', '-')} | {flow.get('stop_reason', '-')} | "
        f"{flow.get('wall_seconds', float('nan')):.1f} | {record['wall_seconds']:.1f} | "
        f"{'; '.join(record['users_before']) or 'none'} | {record['environment']['commit'][:7]} |",
        "",
    ]
    if "residual" in record:
        r = record["residual"]
        lines += [
            f"The residual: {r['first']:.2e} at the first iteration, its least {r['min']:.2e} at "
            f"iteration {r['argmin']}, between {r['last_1000_min']:.2e} and {r['last_1000_max']:.2e} "
            f"over the last 1,000, {r['last']:.2e} at the last. Over the last 100 iterations the "
            f"velocity step ran from {record['velocity_steps_last_100'][0]:.2e} to "
            f"{record['velocity_steps_last_100'][1]:.2e} and the eddy viscosity step from "
            f"{record['viscosity_steps_last_100'][0]:.2e} to {record['viscosity_steps_last_100'][1]:.2e}, "
            f"against the rule's {record['tolerance']:.0e}.",
            "",
        ]
    if "two_states" in record:
        s = record["two_states"]
        lines += [
            f"The last two states drawn, iterations {s['outer'][0]} and {s['outer'][1]} (half the "
            f"residual's cycle apart): the velocity changes by up to {s['largest_change']:.3f} m/s "
            f"between them, {s['median_change']:.4f} m/s at the median cell.",
            "",
        ]
    return lines


def description_table(record: dict | None) -> list[str]:
    lines = ["## T2. Where the air goes (`flow114.py describe`)", ""]
    if record is None:
        return [*lines, "No record yet.", ""]
    lines += [
        "Each jet's mean vertical velocity under its diffuser, m/s (negative: down).",
        "",
    ]
    heights = [p["y"] for p in record["jets"][0]["profile"]]
    lines.append("| Jet | " + " | ".join(f"y {y:.2f} m" for y in heights) + " |")
    lines.append("|---|" + "---|" * len(heights))
    for jet in record["jets"]:
        cells = [
            "solid" if p["mean_v"] is None else f"{p['mean_v']:.3f}"
            for p in jet["profile"]
        ]
        lines.append(
            f"| {jet['name']} ({jet['span'][0]} to {jet['span'][1]} m) | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "The streamfunction's largest extrema (psi from the floor along each column of x faces, "
        "m^2/s; the supply is 0.267): the circulations, by place and size.",
        "",
        "| x, m | y, m | psi, m^2/s |",
        "|---|---|---|",
    ]
    for c in record["circulations"][:8]:
        lines.append(f"| {c['x']:.2f} | {c['y']:.2f} | {c['psi']:.4f} |")
    lines += ["", "The slow air: the share of the air cells below each speed.", ""]
    lines += ["| Below | Share of the air |", "|---|---|"]
    for limit, row in record["slow"].items():
        lines.append(f"| {limit} m/s | {pct(row['share_of_air'])} |")
    lines += [
        "",
        f"Highest speed {record['speed_max']:.3f} m/s; nu_t / nu median "
        f"{record['nu_ratio']['median']:.1f}, largest {record['nu_ratio']['max']:.1f}.",
        "",
    ]
    return lines


def gate_table(record: dict | None) -> list[str]:
    lines = ["## T3. The gate's two spots, 320x120 under cuda", ""]
    if record is None:
        return [*lines, "No record yet (`gate114.py time`).", ""]
    lines += [
        "| Spot | Wall, s | Segments | Each call, s | Run end, s | Capped | Device before |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in record["spots"]:
        lines.append(
            f"| {s['name']} | {s['wall_seconds']:.1f} | {len(s['segments'])} (to {s['segments'][-1]:.0f} s) | "
            f"{', '.join(f'{c["seconds"]:.1f}' for c in s['calls'])} | {s['run_end']:.1f} | "
            f"{s['capped']} | {'; '.join(s['users_before']) or 'none'} |"
        )
    return [*lines, ""]


def projection_table(record: dict | None) -> list[str]:
    lines = ["## T4. The batch projected per spacing", ""]
    if record is None:
        return [*lines, "No record yet (`gate114.py project`).", ""]
    lines += [
        f"Mean spot {record['mean_spot_seconds']:.1f} s; mean segment {record['mean_segment_seconds']:.1f} s; "
        f"a spot run to the cap, {record['segments_to_the_cap']} segments, {record['capped_spot_seconds']:.0f} s.",
        "",
        "| Spacing, m | Spots | Hours at the mean | Hours if every spot ran to the cap | Record, MB |",
        "|---|---|---|---|---|",
    ]
    for r in record["rows"]:
        lines.append(
            f"| {r['spacing']} | {r['spots']} | {r['hours_at_the_mean']:.1f} | "
            f"{r['hours_all_capped']:.1f} | {r['record_megabytes']:.0f} |"
        )
    lines += [
        "",
        f"Chosen (the finest within {record['budget_hours']:.0f} h at the mean): "
        f"{record['chosen_spacing']} m. The finest within {record['two_nights_hours']:.0f} h: "
        f"{record['two_nights_spacing']} m.",
        "",
    ]
    return lines


def candidates_table(record: dict | None) -> list[str]:
    lines = ["## T5. The stands below 0.5 m left out (preamble e)", ""]
    if record is None:
        return [*lines, "No record yet (`page114.py`).", ""]
    lines += [
        "At the default floor and one unit. Heights are the cell centres of the best four's points.",
        "",
        "| Room (records) | Candidates | Left out | Best 4, every candidate | Their heights, m | Best 4, without | Their heights, m |",
        "|---|---|---|---|---|---|---|",
    ]
    for room, r in record.items():
        a, b = r["best4_every_candidate"], r["best4_without_low_stands"]
        lines.append(
            f"| {room} ({r['source']}) | {r['candidates']} | {r['left_out']} | {pct(a['share'])} | "
            f"{', '.join(f'{h:.2f}' for h in a['heights'])} | {pct(b['share'])} | "
            f"{', '.join(f'{h:.2f}' for h in b['heights'])} |"
        )
    return [*lines, ""]


def comparison_table(record: dict | None) -> list[str]:
    lines = [
        "## T6. The comparison at the page's default (one unit, the default floor)",
        "",
    ]
    if record is None:
        return [*lines, "No record yet (`page114.py`).", ""]
    rooms = record["rooms"]
    names = list(rooms)
    lines += [
        "From the reference on the candidates the page uses. The adapted room's column is its 80x30 "
        "trial until its product batch runs.",
        "",
        "| Measure | "
        + " | ".join(f"{n} ({rooms[n]['source']})" for n in names)
        + " |",
        "|---|" + "---|" * len(names),
    ]
    count = len(rooms[names[0]]["shares"])
    for i in range(count):
        lines.append(
            f"| Best {i + 1} detect | "
            + " | ".join(pct(rooms[n]["shares"][i]) for n in names)
            + " |"
        )
    lines.append(
        "| Never above its own class limit | "
        + " | ".join(pct(rooms[n]["never_share"]) for n in names)
        + " |"
    )
    for t in rooms[names[0]]["within"]:
        lines.append(
            f"| Clean within {float(t):.0f} s | "
            + " | ".join(pct(rooms[n]["within"][t]) for n in names)
            + " |"
        )
    lines.append(
        "| Median clean time | "
        + " | ".join(seconds(rooms[n]["median"]) for n in names)
        + " |"
    )
    lines.append(
        "| Not shown clean (at least, s) | "
        + " | ".join(
            f"{pct(rooms[n]['not_shown_share'])} ({seconds(rooms[n]['not_shown_bound'])})"
            for n in names
        )
        + " |"
    )
    return [*lines, ""]


def data_table(record: dict | None, browser: dict | None) -> list[str]:
    lines = ["## T7. The page's data and the page in Chrome", ""]
    if record is not None:
        lines += [
            "| Room | File | MB | sha256 | Written beside it |",
            "|---|---|---|---|---|",
        ]
        for room, r in record.items():
            lines.append(
                f"| {room} | `{r['file']}` | {r['megabytes']:.2f} | `{r['sha256'][:16]}...` | "
                f"{'equal' if r['sha256'] == r['stated'] else 'DIFFERS'} |"
            )
        lines.append("")
    if browser is not None:
        t = browser["timings_ms"]
        lines += [
            f"{browser['browser']}, double-clicked, {browser['networking']}. Requests: "
            f"{len(browser['requests'])}, every one a file of the page's own folder: "
            f"{all(u.startswith('file:///') and '/site/decision_tools/' in u for u in browser['requests'])}. "
            f"Script errors: {len(browser['errors'])}.",
            "",
            "| Control | Slowest, ms (from the change to the next frame painted) |",
            "|---|---|",
            f"| Switch rooms | {max(t['room_switch']):.0f} |",
            f"| Best layout of 50, purpose-built | {max(t['count_50']['purpose_built']):.0f} |",
            f"| Best layout of 50, adapted | {max(t['count_50']['adapted']):.0f} |",
            f"| Comparison's release size | {max(t['comparison_size']):.0f} |",
            "",
        ]
    return lines


def plants_table(record: dict | None) -> list[str]:
    lines = ["## T8. Each plant against its tests (`plants114.py`)", ""]
    if record is None:
        return [*lines, "No record yet.", ""]
    lines += [
        f"HEAD {record['commit']}, each run a `git archive` copy with one change, Node required, "
        "both rooms' trials and the product's records.",
        "",
        "| Run | Item | What | Tests run | Failed | Outcome |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(record["runs"], key=lambda r: (r["item"] == "control", r["id"])):
        outcome = (
            ("clean" if r["clean"] else "NOT CLEAN")
            if r["caught"] is None
            else ("caught" if r["caught"] else "survives")
        )
        lines.append(
            f"| {r['id']} | {r['item']} | {r['what']} | {r['ran']} | {len(r['failed'])} | {outcome} |"
        )
    return [*lines, ""]


def counts_table(records: list[dict]) -> list[str]:
    lines = ["## T9. Collected tests, before and after (`counts114.py`)", ""]
    if not records:
        return [*lines, "No record yet.", ""]
    lines += [
        "| Platform | Base | Head | Before | After | Added | Removed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['platform']} | {r['base']} | {r['head']} | {r['before']} | {r['after']} | "
            f"{len(r['added'])} | {len(r['removed'])} |"
        )
    return [*lines, ""]


def grid_table(record: dict | None) -> list[str]:
    lines = [
        "## T10. The grid check: the same steady solve on 160x60 (`grid114.py`)",
        "",
    ]
    if record is None:
        return [*lines, "No record yet.", ""]
    lines += [
        "Each grid's solve stopped at four outer iterations across one cycle (the cap and "
        "three earlier stops of the same solve); the velocity at jet 1 "
        f"({record['points']['jet 1'][0]} m, {record['points']['jet 1'][1]} m) and at the "
        f"return stream ({record['points']['return stream'][0]} m, "
        f"{record['points']['return stream'][1]} m). Amplitude: half the range over the four "
        "states, m/s.",
        "",
        "| Grid | Met the rule | Cycle, iterations | Residual, last 1,000 | Same solve | "
        "Speed at jet 1, m/s | Amplitude at jet 1 (u, v, speed) | Speed at the return stream, m/s | "
        "Amplitude at the return stream (u, v, speed) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for grid, r in record["grids"].items():
        cells = []
        for name in ("jet 1", "return stream"):
            speeds = ", ".join(f"{p['speed']:.3f}" for p in r["at_points"][name])
            a = r["amplitude"][name]
            cells += [speeds, f"{a['u']:.4f}, {a['v']:.4f}, {a['speed']:.4f}"]
        low, high = r["residual_last_1000"]
        lines.append(
            f"| {grid} (iterations {', '.join(str(o) for o in r['outers'])}) | "
            f"{'yes' if r['converged'] else 'no'} | {r['cycle_iterations']} | "
            f"{low:.2e} to {high:.2e} | {r['same_solve']} | " + " | ".join(cells) + " |"
        )
    return [*lines, ""]


def diag_table() -> list[str]:
    lines = ["## T11. The diagnosis on 160x60 (`diag114.py`)", ""]
    rows = [(n, load(f"diag_{n}.json")) for n in ("baseline", "d1", "d2", "d3")]
    if not any(r for _, r in rows):
        return [*lines, "No record yet.", ""]
    what = {
        "baseline": "the room as configured",
        "d1": "eddy viscosity frozen at the baseline cycle's mean, the flow alone",
        "d2": "relaxation halved (0.25, 0.15, 0.35)",
        "d3": "jet 1 moved to x 3.1 to 3.7 m",
    }
    lines += [
        "Half the range over the last cycle of each velocity component, m/s, sampled every "
        "2 outer iterations through the solve's own checkpoint hand-over. Jet 1 at (2.0 m, "
        "2.0 m); D3's moved jet at (3.4 m, 2.0 m); the return stream at (0.25 m, 0.30 m).",
        "",
        "| Run | What changed | Stop | Outer | Wall, s | Cycle, iterations | Residual, last 1,000 "
        "| Jet 1 (u, v) | Moved jet 1 (u, v) | Return stream (u, v) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        if r is None:
            continue
        h = r["residual_history"][-1000:]
        half = r.get("half_range_last_cycle") or {}

        def pair(label: str, half: dict = half) -> str:
            if label not in half:
                return "-"
            return f"{half[label]['u']:.4f}, {half[label]['v']:.4f}"

        lines.append(
            f"| {name} | {what[name]} | {r['stop']} | {r['outer']} | {r['wall_seconds']:.0f} | "
            f"{r.get('cycle_iterations')} | {min(h):.2e} to {max(h):.2e} | {pair('jet 1')} | "
            f"{pair('jet 1 moved')} | {pair('return stream')} |"
        )
    return [*lines, ""]


def render() -> str:
    parts = [
        "<!-- GENERATED by docs/reports/probe114/tables114.py from records/. Do not edit by hand. -->",
        "# Prompt 114's tables",
        "",
    ]
    parts += flow_table(load("flow.json"))
    parts += description_table(load("flow_description.json"))
    parts += gate_table(load("gate_times.json"))
    parts += projection_table(load("projection.json"))
    parts += candidates_table(load("candidates.json"))
    parts += comparison_table(load("comparison.json"))
    parts += data_table(load("data.json"), load("browser114.json"))
    parts += plants_table(load("plants114.json"))
    parts += grid_table(load("grid.json"))
    parts += diag_table()
    parts += counts_table(
        [r for r in (load("counts_windows.json"), load("counts_wsl.json")) if r]
    )
    return "\n".join(parts).rstrip("\n") + "\n"


def main(argv: list[str]) -> int:
    text = render()
    if argv == ["--check"]:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current.replace("\r\n", "\n") != text:
            print("tables114.md is stale: run tables114.py")
            return 1
        print("tables114.md is current")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
