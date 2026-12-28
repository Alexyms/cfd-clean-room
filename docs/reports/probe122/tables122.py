"""Prompt 122's tables, generated from its records (docs/reports/audit_round3.md points here).

    python docs/reports/probe122/tables122.py          # writes tables122.md
    python docs/reports/probe122/tables122.py --check  # exit 1 if tables122.md is stale

Reads only committed records in ``records/``: ``headline_base.json`` and
``headline_new.json`` (``headline122.py`` on prompt 113's batch and on this
round's), ``batch.json`` (``batch122.py``), ``cfl122.json`` (``cfl122.py``),
``parity_bound.json`` (``parity_bound.py``), and ``checks.json`` (the plants
and the counts). Each prediction's range is the one committed in
``docs/reports/audit_round3_predictions.md`` (bc9ada7); its verdict is computed
here from the range and the record.
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
OUT = HERE / "tables122.md"
CFLS = ("0.4", "0.2", "0.1")


def _json(name: str) -> dict:
    return json.loads((RECORDS / name).read_text(encoding="utf-8"))


def _num(x: object) -> float:
    if isinstance(x, str):
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}[x]
    return math.nan if x is None else float(x)


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def sec(x: object, digits: int = 1) -> str:
    v = _num(x)
    if math.isnan(v):
        return "none"
    if math.isinf(v):
        return "not shown clean" if v > 0 else "-inf"
    return f"{v:.{digits}f}"


def table(head: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return [*lines, ""]


def where(sensor: dict) -> str:
    return f"({sensor['x']:.3f}, {sensor['y']:.3f}) {'/'.join(sensor['surfaces'])}"


def size_row(clean: dict, size: float) -> dict:
    return next(r for r in clean["rows"] if math.isclose(r["size"], size))


def cfl_spread(cfl: dict) -> dict:
    """The largest spread between the three runs, and at CFL 0.4 against 0.1, of each time.

    ``peak_time`` is P8's scoring rule as committed with the scripts at
    ``85b9024``, before the runs: every point with a positive peak at CFL 0.4.
    It is also split in two for the reader: ``peak_time_detecting``, the points
    that reach the default floor (level "1") in all three runs, and
    ``peak_time_quiet``, the rest, whose largest peak is ``peak_quiet``.
    """
    runs = cfl["runs"]
    out = {
        "first_reach": 0.0,
        "first_reach_04_01": 0.0,
        "peak_time": 0.0,
        "peak_time_detecting": 0.0,
        "peak_time_quiet": 0.0,
        "peak_quiet": 0.0,
        "clean": 0.0,
    }
    for name, point in runs["0.4"]["points"].items():
        for level in point["first_reach"]:
            times = [runs[c]["points"][name]["first_reach"][level] for c in CFLS]
            if any(t is None for t in times):
                if not all(t is None for t in times):
                    out["first_reach"] = math.inf
                continue
            values = [_num(t) for t in times]
            out["first_reach"] = max(out["first_reach"], max(values) - min(values))
            out["first_reach_04_01"] = max(
                out["first_reach_04_01"], abs(values[0] - values[2])
            )
        peaks = [runs[c]["points"][name]["peak_time"] for c in CFLS]
        if runs["0.4"]["points"][name]["peak"] <= 0.0:
            continue
        out["peak_time"] = max(out["peak_time"], max(peaks) - min(peaks))
        detects = all(
            runs[c]["points"][name]["first_reach"]["1"] is not None for c in CFLS
        )
        key = "peak_time_detecting" if detects else "peak_time_quiet"
        out[key] = max(out[key], max(peaks) - min(peaks))
        if not detects:
            quiet = max(runs[c]["points"][name]["peak"] for c in CFLS)
            out["peak_quiet"] = max(out["peak_quiet"], quiet)
    for size in runs["0.4"]["room_clean"]:
        values = [_num(runs[c]["room_clean"][size]) for c in CFLS]
        if all(math.isfinite(v) for v in values):
            out["clean"] = max(out["clean"], max(values) - min(values))
    out["frame_04"] = runs["0.4"]["frame_interval"]
    return out


def predictions(base: dict, new: dict, cfl: dict, batch: dict) -> list[str]:
    ins = new["in_sample"]
    cv = new["cross_validation"]
    clean1 = size_row(new["clean"], 1.0)
    bt = new["backtracking"]
    spread = cfl_spread(cfl)
    hours = batch["batch"]["windows_seconds"] / 3600.0
    gap = 100.0 * (ins["best"]["coverage"] - cv["best_mean"])
    rows = [
        (
            "P1",
            "Best four, in sample",
            "44 to 50%, stands at about 0.5 m",
            f"{pct(ins['best']['coverage'])}; heights "
            + ", ".join(f"{s['y']:.2f}" for s in ins["best"]["sensors"])
            + " m",
            0.44 <= ins["best"]["coverage"] <= 0.50
            and all(0.4 <= s["y"] <= 0.6 for s in ins["best"]["sensors"]),
        ),
        (
            "P2",
            "Configured four",
            "18 to 23%",
            pct(ins["configured"]["coverage"]),
            0.18 <= ins["configured"]["coverage"] <= 0.23,
        ),
        (
            "P3",
            "Best four, cross-validated",
            "43 to 48%, 0.5 to 2.5 points below in sample, above the configured four in every fold",
            f"{pct(cv['best_mean'])}, {gap:.2f} points below, above in "
            f"{cv['folds_best_above_configured']} of {cv['folds'] * cv['repeats']} folds",
            0.43 <= cv["best_mean"] <= 0.48
            and 0.5 <= gap <= 2.5
            and cv["folds_best_above_configured"] == cv["folds"] * cv["repeats"],
        ),
        (
            "P4",
            "Median clean time, one unit",
            "40.5 to 43.5 s",
            f"{sec(clean1['median'])} s",
            40.5 <= _num(clean1["median"]) <= 43.5,
        ),
        (
            "P5",
            "90th percentile clean time, one unit",
            "195 to 235 s",
            f"{sec(clean1['p90'])} s",
            195.0 <= _num(clean1["p90"]) <= 235.0,
        ),
        (
            "P6",
            "Spots not shown clean, one unit",
            "14 to 22 of 422",
            f"{clean1['censored']} of {new['clean']['spots']}",
            14 <= clean1["censored"] <= 22,
        ),
        (
            "P7",
            "Backtracking on the best four",
            "median 50 to 68 spots; one sensor alone in at least 95%",
            f"median {bt['matching_median']:g} ({bt['matching_min']} to {bt['matching_max']}); "
            f"one sensor alone in {bt['one_sensor_alone']} of {bt['detected']}",
            50 <= bt["matching_median"] <= 68
            and bt["one_sensor_alone"] >= 0.95 * bt["detected"],
        ),
        (
            "P8",
            "Time-step study: arrival, peak and clean times",
            f"each within one frame at CFL 0.4 ({spread['frame_04']:.3f} s)",
            f"arrival {spread['first_reach']:.3f} s; peak time {spread['peak_time']:.3f} s "
            f"(the quiet points: {spread['peak_time_quiet']:.3f} s, at peaks of "
            f"{spread['peak_quiet']:.1e} per m3 or less; the detecting sensors: "
            f"{spread['peak_time_detecting']:.3f} s); clean {spread['clean']:.3f} s",
            max(spread["first_reach"], spread["peak_time"], spread["clean"])
            <= spread["frame_04"],
        ),
        (
            "P9",
            "The batch's wall time (Windows' clock)",
            "7 to 11 hours",
            f"{hours:.2f} hours",
            7.0 <= hours <= 11.0,
        ),
    ]
    return [
        *table(
            ["", "Quantity", "Predicted", "Recorded", "Verdict"],
            [[n, q, p, r, "holds" if ok else "MISSES"] for n, q, p, r, ok in rows],
        ),
        "P8 is scored by the rule committed with this script before the runs (`85b9024`: "
        "every point with a positive peak). Commit `1033f15`, labelled `docs`, narrowed that "
        "rule to the detecting sensors after the result; the closing fixes of 2026-12-28 put it back.",
        "",
    ]


def batch_table(batch: dict, new: dict) -> list[str]:
    s = batch["source"]
    rows = [
        ["Commit", s["commit"]],
        [
            "Frames",
            f"every {s['output_interval']} steps, median spacing {batch['frame_interval_median']:.4f} s",
        ],
        [
            "Flow state",
            f"{s['flow_stop_reason']} under rule version {s['flow_rule_version']} at "
            f"{s['flow_outer']} outer iterations, file sha256 {s['flow_sha256'][:12]}",
        ],
        ["Spots", f"{batch['spots']}, {batch['capped']} capped at the run's cap"],
        [
            "Segments per spot",
            ", ".join(f"{n}: {c}" for n, c in batch["segments"].items()),
        ],
        ["Spots restarted after error 719", str(batch["attempts_above_one"])],
        [
            "Flow solve and its release (runs.sh flow)",
            f"{batch['flow']['windows_seconds']:.0f} s on Windows' clock, "
            f"{batch['flow']['wsl_seconds']:.0f} s on WSL2's",
        ],
        [
            "Two-spot trial",
            f"{batch['trial']['windows_seconds']:.0f} s on Windows' clock, "
            f"{batch['trial']['wsl_seconds']:.0f} s on WSL2's",
        ],
        [
            "Whole batch, after the trial",
            f"{batch['batch']['windows_seconds'] / 3600.0:.2f} hours on Windows' clock "
            f"({batch['batch']['from']} to {batch['batch']['to']}), "
            f"{batch['batch']['wsl_seconds'] / 3600.0:.2f} hours on WSL2's",
        ],
        [
            "WSL2's clock against Windows', over the batch",
            f"{batch['batch']['wsl_per_windows']:.4f} s per s",
        ],
        [
            "Spot runs, WSL2's perf_counter (the batch's own)",
            f"median {batch['spot_wall_wsl']['median']:.1f} s, {batch['spot_wall_wsl']['min']:.1f} "
            f"to {batch['spot_wall_wsl']['max']:.1f} s, sum {batch['spot_wall_wsl']['sum'] / 3600.0:.2f} hours",
        ],
    ]
    lines = table(["Item", "Record"], rows)
    clock = batch["spot_clock"]
    ratios = [h["walls_per_date_second"] for h in clock["by_hour"]]
    fast = [h["hour"] for h in clock["by_hour"] if h["walls_per_date_second"] > 1.0]
    lines += [
        "Why the spot runs sum past the whole batch: the sum holds the trial's "
        f"{clock['trial_spots']} spots ({clock['trial_walls']:.0f} s), and the walls are WSL2's "
        "`perf_counter`, where the batch's times above are WSL2's date clock, which kept with "
        f"Windows'. The {clock['batch_spots']} spots of the batch sum {clock['batch_walls']:.0f} s "
        f"of `perf_counter` against {clock['batch_date_span']:.0f} s of the date clock from the "
        "batch's start to the last spot's end. The spots ran one at a time (one loop in one "
        "process), so they did not overlap. Hour by hour, the walls ran "
        f"{min(r for r in ratios if r > 1.0):.3f} to {max(ratios):.3f} s per date second in hours "
        f"{fast[0]} to {fast[-1]} of the batch and {min(ratios):.3f} to "
        f"{max(r for r in ratios if r <= 1.0):.3f} after, short of one by the set-up between "
        "spots. The records show `perf_counter` running fast against the date clock for those "
        "hours; why it did is not in them. The spot walls are therefore not times on Windows' "
        "clock, and no prediction or decision is read from them.",
        "",
    ]
    return lines


def cfl_table(cfl: dict) -> list[str]:
    runs = cfl["runs"]
    out = []
    for c in CFLS:
        d = runs[c]
        out.append(
            [
                c,
                f"{d['dt_median'] * 1e3:.3f}",
                f"{d['frame_interval']:.4f}",
                f"{d['run_end']:.1f}",
            ]
            + [sec(d["room_clean"][k], 3) for k in d["room_clean"]]
        )
    head = ["CFL", "step (ms)", "frame (s)", "run end (s)"] + [
        f"room clean, {k} units (s)" for k in runs["0.4"]["room_clean"]
    ]
    lines = table(head, out)
    rows = []
    for name, point in runs["0.4"]["points"].items():
        for level in point["first_reach"]:
            times = [runs[c]["points"][name]["first_reach"][level] for c in CFLS]
            if all(t is None for t in times):
                continue
            rows.append([name, f"floor / {level}"] + [sec(t, 3) for t in times])
        peaks = [runs[c]["points"][name] for c in CFLS]
        if peaks[0]["peak"] > 0.0:
            rows.append([name, "peak time"] + [f"{p['peak_time']:.3f}" for p in peaks])
            rows.append(
                [name, "peak (per m3, unit release)"]
                + [f"{p['peak']:.4g}" for p in peaks]
            )
    lines += table(
        ["Point", "Time of", "CFL 0.4 (s)", "CFL 0.2 (s)", "CFL 0.1 (s)"], rows
    )
    spread = cfl_spread(cfl)
    lines.append(
        f"Spread between the three: arrival {spread['first_reach']:.3f} s (CFL 0.4 against 0.1: "
        f"{spread['first_reach_04_01']:.3f} s), peak time at the detecting sensors "
        f"{spread['peak_time_detecting']:.3f} s, room clean {spread['clean']:.3f} s; a frame at CFL 0.4 "
        f"is {spread['frame_04']:.4f} s. At the points the release never brings to the floor "
        f"the peak's time spreads by {spread['peak_time_quiet']:.3f} s, at peaks of "
        f"{spread['peak_quiet']:.1e} per m3 or less for a unit release."
    )
    lines.append("")
    return lines


def in_sample_table(base: dict, new: dict) -> list[str]:
    rows = []
    for label, d in (("prompt 113's records", base), ("this round's records", new)):
        ins = d["in_sample"]
        rows.append(
            [
                label,
                f"{ins['usable_candidates']} of {ins['candidates']}",
                pct(ins["best"]["coverage"]),
                "; ".join(where(s) for s in ins["best"]["sensors"]),
                pct(ins["configured"]["coverage"]),
            ]
        )
    lines = table(
        [
            "Records",
            "Usable candidates",
            "Best four",
            "Best four's points (x, y) m, surface",
            "Configured four",
        ],
        rows,
    )
    rules = new["in_sample"]["rules"]
    lines.append(
        "Candidates each rule leaves out (this round's records; a point may fall under more than one): "
        + ", ".join(f"{name} {count}" for name, count in rules.items())
        + "."
    )
    lines.append("")
    return lines


def out_of_sample_table(base: dict, new: dict) -> list[str]:
    rows = []
    for label, d in (("prompt 113's records", base), ("this round's records", new)):
        cv, boot = d["cross_validation"], d["bootstrap"]
        rows.append(
            [
                label,
                pct(d["in_sample"]["best"]["coverage"]),
                f"{pct(cv['best_mean'])} (sd {pct(cv['best_sd'])}; {pct(cv['best_min'])} to {pct(cv['best_max'])})",
                pct(cv["train_mean"]),
                f"{pct(cv['configured_mean'])} (sd {pct(cv['configured_sd'])})",
                f"{cv['folds_best_above_configured']} of {cv['folds'] * cv['repeats']}",
                pct(boot["out_of_bag_mean"]),
            ]
        )
    lines = table(
        [
            "Records",
            "Best four, in sample",
            "Best four, 5-fold CV, 20 repeats: mean (sd over folds; range)",
            "Its training share",
            "Configured four, same folds",
            "Folds the best four beats the configured",
            "Bootstrap out-of-bag",
        ],
        rows,
    )
    boot = new["bootstrap"]
    lines += table(
        [
            "Best-four sensor (this round)",
            "Chosen again, exactly",
            f"Chosen again within {boot['near']} m",
        ],
        [[where(s), pct(s["exact"]), pct(s["near"])] for s in boot["sensors"]],
    )
    blocks = []
    for scheme, d in new["blocks"].items():
        blocks.append(
            [
                scheme,
                len(d["blocks"]),
                pct(d["best_weighted"]),
                pct(d["configured_weighted"]),
                "; ".join(f"{b['block']}: {pct(b['best'])}" for b in d["blocks"]),
            ]
        )
    lines.append(
        "Spatial blocks, a stress test: each block's releases scored on a layout chosen on the "
        "releases outside it, so each tests releases outside the regions the layout was chosen on."
    )
    lines.append("")
    lines += table(
        [
            "Blocks",
            "Count",
            "Best four, held-out block (spot-weighted)",
            "Configured four",
            "Each block",
        ],
        blocks,
    )
    return lines


def floors_table(new: dict) -> list[str]:
    rows = []
    for r in new["floors"]["rows"]:
        rows.append(
            [
                f"{r['floor']:.4g}" + (" (default)" if r["default"] else ""),
                pct(r["best"]),
                "; ".join(where(s) for s in r["sensors"]),
                f"{r['same_as_default']} of 4",
                pct(r["default_four"]),
                pct(r["configured"]),
            ]
        )
    return table(
        [
            "Noise floor (per m3)",
            "Best four re-chosen",
            "Its points",
            "Points shared with the default floor's four",
            "Default floor's four",
            "Configured four",
        ],
        rows,
    )


def clean_table(base: dict, new: dict) -> list[str]:
    lines = []
    for label, d in (
        (
            "This round's records (clean times read from the frames at each recorded size)",
            new,
        ),
    ):
        rows = []
        for r in d["clean"]["rows"]:
            rows.append(
                [
                    f"{r['size']:g}",
                    sec(r["median"]),
                    sec(r["p90"]),
                    sec(r["p95"]),
                    sec(r["longest_shown"]),
                    f"{r['censored']} of {d['clean']['spots']}",
                    "; ".join(
                        f"{g['spots']} at x {g['x'][0]:.2f}-{g['x'][1]:.2f} m, y {g['y'][0]:.2f}-{g['y'][1]:.2f} m"
                        for g in r["where"]
                    )
                    or "none",
                ]
            )
        lines.append(label + ":")
        lines.append("")
        lines += table(
            [
                "Size (units)",
                "Median (s)",
                "90th percentile (s)",
                "95th percentile (s)",
                "Longest shown (s)",
                "Not shown clean",
                "Where the spots not shown clean are",
            ],
            rows,
        )
    b1, n1 = size_row(base["clean"], 1.0), size_row(new["clean"], 1.0)
    lines.append(
        f"At one unit on prompt 113's records (the ladder's reading): median {sec(b1['median'])} s, "
        f"90th percentile {sec(b1['p90'])} s, 95th {sec(b1['p95'])} s, {b1['censored']} not shown "
        f"clean; on this round's: {sec(n1['median'])}, {sec(n1['p90'])}, {sec(n1['p95'])}, {n1['censored']}."
    )
    lines.append("")
    return lines


def backtracking_table(base: dict, new: dict) -> list[str]:
    rows = []
    for label, d in (("prompt 113's records", base), ("this round's records", new)):
        bt = d["backtracking"]
        rows.append(
            [
                label,
                f"{bt['size']:.3g}",
                bt["detected"],
                f"{bt['matching_median']:g} ({bt['matching_min']} to {bt['matching_max']})",
                f"{bt['spread_median']:.2f} ({bt['spread_min']:.2f} to {bt['spread_max']:.2f})",
                f"{bt['interval_median']:.1f}",
                f"{bt['one_sensor_alone']} of {bt['detected']}",
                f"{bt['true_spot_kept']} of {bt['detected']}",
            ]
        )
    return table(
        [
            "Records",
            "Release (units, the ladder size nearest one)",
            "Releases the best four detect",
            "Matching spots: median (range)",
            "Region's spread, m: median (range)",
            "Release-time interval, median (s)",
            "Detections by one sensor alone",
            "True spot among the matches",
        ],
        rows,
    )


def parity_table(parity: dict) -> list[str]:
    rows = []
    for key, run in parity.items():
        if key == "what":
            continue
        worst = {
            f: max(case.get(f, 0.0) for case in run["cases"].values())
            for f in ("u", "v", "p", "k", "eps", "nu_t")
        }
        rows.append(
            [run["env"], run["commit"]]
            + [f"{worst[f]:.4f}" for f in ("u", "v", "p", "k", "eps", "nu_t")]
        )
    return [
        *table(["Arithmetic", "Code", "u", "v", "p", "k", "eps", "nu_t"], rows),
        "Each the largest over the test's cases of max|core - reference| / "
        "(level one x max|reference|); the test's bound is 1 for u, v and p and 2 "
        "for k, eps and nu_t.",
        "",
    ]


def headline_sentence(new: dict) -> list[str]:
    ins, cv = new["in_sample"], new["cross_validation"]
    return [
        "> On this room's simulated releases, at the default noise floor and a release of one unit "
        f"read on the 0.5 um channel, the best four sensors detect {pct(cv['best_mean'])} of "
        f"simulated releases when scored on releases held out from their choice (5-fold "
        f"cross-validation, 20 repeats; sd {pct(cv['best_sd'])} over the folds), "
        f"{pct(ins['best']['coverage'])} when scored on the releases they were chosen on, against "
        f"{pct(ins['configured']['coverage'])} for the room's configured four; under the candidate "
        "rules of `configs/decision/page.yaml` (nothing below 0.5 m, no stand over a floor return, "
        "on a door's leaf or within 1 m of a door, nothing in a gap under 0.5 m) and the scope "
        "and limits the page states.",
        "",
    ]


def checks_table(checks: dict) -> list[str]:
    lines = table(
        ["Check", "Result"],
        [[c["name"], c["result"]] for c in checks["rows"]],
    )
    return lines


def main() -> int:
    base, new = _json("headline_base.json"), _json("headline_new.json")
    batch, cfl, parity = (
        _json("batch.json"),
        _json("cfl122.json"),
        _json("parity_bound.json"),
    )
    checks = _json("checks.json")
    sections = [
        ("T1. The predictions, scored", predictions(base, new, cfl, batch)),
        ("T2. The batch", batch_table(batch, new)),
        (f"T3. The time-step study, spot {cfl['spot']}", cfl_table(cfl)),
        (
            "T4a. In sample: the best four and the configured four",
            in_sample_table(base, new),
        ),
        ("T4b. Out of sample", out_of_sample_table(base, new)),
        ("T4c. Noise floors (this round's records)", floors_table(new)),
        ("T4d. Clean time at each release size", clean_table(base, new)),
        (
            "T4e. Backtracking on the best four (the page's demonstration at every detected release)",
            backtracking_table(base, new),
        ),
        ("The headline sentence", headline_sentence(new)),
        ("T5. Preamble c: the chained parity test's margin", parity_table(parity)),
        ("T6. Checks and counts", checks_table(checks)),
    ]
    lines = [
        "# Prompt 122's tables",
        "",
        "Generated by `docs/reports/probe122/tables122.py` from the records beside it; do not edit by hand.",
        "",
    ]
    for title, body in sections:
        lines += [f"## {title}", "", *body]
    text = "\n".join(lines).rstrip("\n") + "\n"
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is stale", file=sys.stderr)
            return 1
        print(f"{OUT} is current")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
