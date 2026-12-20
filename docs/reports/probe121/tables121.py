"""Prompt 121's tables, generated from its records (docs/reports/audit_round2.md points here).

    python docs/reports/probe121/tables121.py          # writes tables121.md
    python docs/reports/probe121/tables121.py --check  # exit 1 if tables121.md is stale

Reads only committed records: the harness rows in benchmarks/results.jsonl
(prompt 108's of d1d6b39, VAL-022's of 6fe887b, this round's of a88d47a and
3c039f6), records/state_v5.json and state_v121.json (state121.py), cfl.json
(cfl121.py), fig4_digitized.json (digitize_fig4.py), isolate.json (the 320x120
stall's scratch isolations), plants.json, counts.json and cycle.json (cycle121.py). Each prediction's
range is the one committed in docs/reports/audit_round2_predictions.md
(9419142); the verdict is computed here from the range and the record.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
RECORDS = HERE / "records"
OUT = HERE / "tables121.md"
BEFORE, AFTER, VAL022_BEFORE, VAL022_AFTER = "d1d6b39", "a88d47a", "6fe887b", "3c039f6"
SCENARIOS = ("breach", "door", "dust", "seal", "clean")
SIZES = ("0.1", "0.3", "0.5", "1", "5")


def _json(name: str) -> dict:
    return json.loads((RECORDS / name).read_text(encoding="utf-8"))


def _rows() -> dict[tuple[str, str], dict]:
    """The last harness row of each (case, commit prefix) of interest."""
    found: dict[tuple[str, str], dict] = {}
    for line in (
        (ROOT / "benchmarks" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        row = json.loads(line)
        for commit in (BEFORE, AFTER, VAL022_BEFORE, VAL022_AFTER):
            if row["git_commit"].startswith(commit):
                found[(row["case"], commit)] = row
    return found


def _g(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "none"
    return f"{x:.{digits}g}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return [*lines, ""]


def _within(value: float, lo: float, hi: float) -> str:
    return "holds" if lo <= value <= hi else "misses"


def predictions(rows: dict, v5: dict, v6: dict, cfl: dict) -> list[str]:
    w0, w1 = v5["dust"]["wall"], v6["dust"]["wall"]
    b0, b1 = v5["dust"]["bulk"], v6["dust"]["bulk"]

    def comp(case: str, commit: str) -> dict:
        return rows[(case, commit)]["accuracy"].get("components") or {}

    def acc(case: str, commit: str) -> dict:
        return rows[(case, commit)]["accuracy"]

    def outer(case: str, commit: str) -> int:
        return int(rows[(case, commit)]["work"]["outer_iterations"])

    def stop(case: str, commit: str) -> str:
        return rows[(case, commit)]["outcome"]["stop_reason"]

    out = []
    share = w1["sides_below_floor"] / w1["wall_sides"]
    out.append(
        [
            "P1",
            "wall sides below y*_0",
            f"{w0['sides_below_floor']} of {w0['wall_sides']}",
            f"{w1['sides_below_floor']} of {w1['wall_sides']} ({100 * share:.1f}%)",
            "3 to 7%",
            _within(100 * share, 3, 7) + " (no fall)",
        ]
    )
    r = w1["k_median_below"] / w0["k_median_below"]
    out.append(
        [
            "P2",
            "median k below y*_0",
            _g(w0["k_median_below"], 3),
            f"{_g(w1['k_median_below'], 3)} (x{r:.2f})",
            "x1.5 to x4",
            _within(r, 1.5, 4),
        ]
    )
    r = w1["nu_t_median_below"] / w0["nu_t_median_below"]
    out.append(
        [
            "P3",
            "median nu_t below y*_0",
            _g(w0["nu_t_median_below"], 3),
            f"{_g(w1['nu_t_median_below'], 3)} (x{r:.2f})",
            "x2 to x10",
            _within(r, 2, 10),
        ]
    )
    r1 = w1["k_median_wall"] / w0["k_median_wall"]
    r2 = w1["nu_t_median_air"] / w0["nu_t_median_air"]
    out.append(
        [
            "P4",
            "median k, wall cells; median nu_t, air",
            f"{_g(w0['k_median_wall'], 3)}; {_g(w0['nu_t_median_air'], 3)}",
            f"x{r1:.3f}; x{r2:.4f}",
            "each within 20%",
            "holds" if abs(r1 - 1) <= 0.2 and abs(r2 - 1) <= 0.2 else "misses",
        ]
    )
    worst = max(
        abs(a / b - 1)
        for a, b in zip(b1["sensor_speed"], b0["sensor_speed"], strict=True)
    )
    worst = max(worst, abs(b1["median_speed"] / b0["median_speed"] - 1))
    out.append(
        [
            "P5 (load-bearing)",
            "sensor speeds and median speed",
            ", ".join(_g(x) for x in b0["sensor_speed"])
            + f"; {_g(b0['median_speed'])}",
            ", ".join(_g(x) for x in b1["sensor_speed"])
            + f"; {_g(b1['median_speed'])} (largest change {100 * worst:.2f}%)",
            "each within 5%",
            "holds" if worst <= 0.05 else "misses",
        ]
    )
    o = v6["dust"]["flow"]["outer"]
    out.append(
        [
            "P6",
            "product flow 320x120: stop",
            f"{v5['dust']['flow']['stop_reason']} at {v5['dust']['flow']['outer']}",
            f"{v6['dust']['flow']['stop_reason']} at {o}",
            "by the rule, 4,400 to 6,500",
            _within(o, 4400, 6500),
        ]
    )
    c0, c1 = comp("val017_216x72", BEFORE), comp("val017_216x72", AFTER)
    lines = ("x3", "x6", "y2916")
    worst = max(abs(c1[f"rms_{n}"] / c0[f"rms_{n}"] - 1) for n in lines)
    y = c1["rms_y0084"] / c0["rms_y0084"] - 1
    ok = (
        worst <= 0.10
        and abs(y) <= 0.15
        and c1["rms_y0084"] > c1["allowance_y0084"]
        and acc("val017_216x72", AFTER)["passed"]
    )
    out.append(
        [
            "P7",
            "VAL-017 216x72, four lines",
            ", ".join(_g(c0[f"rms_{n}"], 3) for n in (*lines, "y0084")),
            ", ".join(_g(c1[f"rms_{n}"], 3) for n in (*lines, "y0084"))
            + f"; verdict {acc('val017_216x72', AFTER)['passed']}",
            "three within 10%, y0084 within 15% and above its allowance, verdict holds",
            "holds" if ok else "misses",
        ]
    )
    s375 = stop("val017_375x125", AFTER)
    out.append(
        [
            "P8",
            "VAL-017 375x125",
            "did not stop (prompt 108's probe)",
            f"{s375} at {outer('val017_375x125', AFTER)}",
            "does not stop within the cap, or stops near 216x72's lines",
            "holds" if s375 == "max_simple_iter" else "see lines",
        ]
    )
    x0, x1 = (
        comp("val019_656x60", BEFORE)["x_r_over_h"],
        comp("val019_656x60", AFTER)["x_r_over_h"],
    )
    s19 = stop("val019_656x60", AFTER)
    out.append(
        [
            "P9",
            "VAL-019 x_r/H",
            f"{x0:.3f} at the cap",
            f"{x1:.3f}, {s19} at {outer('val019_656x60', AFTER)}",
            "4.4 to 5.3, still at the cap",
            ("holds" if 4.4 <= x1 <= 5.3 else "misses")
            + (
                " in value; misses on the cap (it now stops)"
                if s19 != "max_simple_iter"
                else ""
            ),
        ]
    )
    n0, n1 = (
        comp("val018_320x120", BEFORE)["core_nu_t_over_nu_median"],
        comp("val018_320x120", AFTER)["core_nu_t_over_nu_median"],
    )
    both = (
        stop("val018_160x60", AFTER)
        == stop("val018_320x120", AFTER)
        == "error_estimate_and_continuity"
    )
    out.append(
        [
            "P10",
            "VAL-018 160x60 and 320x120",
            f"320x120 at {outer('val018_320x120', BEFORE)}, nu_t/nu {n0:.2f}",
            f"stop at {outer('val018_160x60', AFTER)} and {outer('val018_320x120', AFTER)}, nu_t/nu {n1:.2f}",
            "both by the rule, nu_t/nu within 25%",
            "holds" if both and abs(n1 / n0 - 1) <= 0.25 else "misses",
        ]
    )
    v0, v1 = acc("val020_272x90", BEFORE)["value"], acc("val020_272x90", AFTER)["value"]
    out.append(
        [
            "P11",
            "VAL-020 centreline RMS v/v0",
            f"{v0:.4f}",
            f"{v1:.4f} ({stop('val020_272x90', AFTER)} at {outer('val020_272x90', AFTER)})",
            "within 15%",
            _within(v1 / v0, 0.85, 1.15),
        ]
    )
    a0, a1 = acc("val001_80x40", BEFORE)["value"], acc("val001_80x40", AFTER)["value"]
    d0, d1 = acc("val002_40x40", BEFORE)["value"], acc("val002_40x40", AFTER)["value"]
    out.append(
        [
            "P12",
            "VAL-001 L2; VAL-002 40x40",
            f"{a0:.4g}; {d0:.4g}",
            f"{a1:.4g}; {d1:.4g}",
            "each within 1%",
            "holds"
            if abs(a1 / a0 - 1) <= 0.01 and abs(d1 / d0 - 1) <= 0.01
            else "misses",
        ]
    )
    st0, st1 = (
        acc("val022_re100", VAL022_BEFORE)["value"],
        acc("val022_re100", VAL022_AFTER)["value"],
    )
    cd0 = _val022_drag(VAL022_BEFORE)
    cd1 = _val022_drag(VAL022_AFTER)
    out.append(
        [
            "P13",
            "VAL-022 Re 100 St; C_D",
            f"{st0:.5f}; {cd0:.4f}",
            f"{st1:.5f}; {cd1:.4f} (pressure_rtol 1e-8)",
            "St within 0.5%, C_D within 1%",
            "holds"
            if abs(st1 / st0 - 1) <= 0.005 and abs(cd1 / cd0 - 1) <= 0.01
            else "misses",
        ]
    )
    e0, e1 = comp("val024_280x50", BEFORE), comp("val024_280x50", AFTER)
    ok = abs(e1["decay_exponent"] - e0["decay_exponent"]) <= 0.01 and all(
        abs(e1[f"width_ratio_{m}"] / e0[f"width_ratio_{m}"] - 1) <= 0.05
        for m in ("20M", "50M")
    )
    out.append(
        [
            "P14",
            "VAL-024 n; widths at 20 and 50 M",
            f"{e0['decay_exponent']:.4f}; {e0['width_ratio_20M']:.4f}, {e0['width_ratio_50M']:.4f}",
            f"{e1['decay_exponent']:.4f}; {e1['width_ratio_20M']:.4f}, {e1['width_ratio_50M']:.4f}",
            "n within 0.01, widths within 5%",
            "holds" if ok else "misses",
        ]
    )
    ratios = _deposition_ratios(v5, v6)
    walls = {k: [ratios[s]["wall"][k] for s in SCENARIOS] for k in range(5)}
    inside = all(4 <= r <= 30 for k in range(1, 5) for r in walls[k])
    out.append(
        [
            "P15",
            "walls' deposition share",
            "film D / 1 mm",
            f"x{min(walls[0]):.1f} to x{max(walls[0]):.1f} at 0.1 um; x{min(walls[1]):.1f} to x{max(walls[4]):.1f} from 0.3 um, rising with size",
            "x4 to x30, more for larger classes",
            ("holds from 0.3 um" if inside else "misses")
            + ("; misses at 0.1 um" if min(walls[0]) < 4 else ""),
        ]
    )
    ceil = [
        ratios[s]["ceiling"][k]
        for s in SCENARIOS
        for k in (2, 3, 4)
        if ratios[s]["ceiling"][k] is not None
    ]
    out.append(
        [
            "P16",
            "ceilings and undersides, 0.5 to 5 um",
            "film",
            f"largest ratio {max(ceil):.2g}",
            "falls by more than 10^3",
            "holds" if max(ceil) < 1e-3 else "misses",
        ]
    )
    floor = [ratios[s]["floor"][k] for s in SCENARIOS for k in (1, 2, 3, 4)]
    obst = [ratios[s]["obstacle"][k] for s in SCENARIOS for k in (1, 2, 3, 4)]
    out.append(
        [
            "P17",
            "floors, 0.3 to 5 um; obstacles",
            "film",
            f"floors x{min(floor):.3f} to x{max(floor):.3f}; obstacles x{min(obst):.3f} to x{max(obst):.1f}",
            "within 5%",
            "misses (floors at 0.3 um in breach and dust, x1.37; the obstacle term holds the sides, which take wall deposition)"
            if max(abs(f - 1) for f in floor) > 0.05
            else "holds",
        ]
    )
    f01 = [ratios[s]["floor"][0] for s in SCENARIOS]
    c01 = [ratios[s]["ceiling"][0] for s in SCENARIOS]
    ok = all(1.5 <= r <= 6 for r in f01 + c01)
    out.append(
        [
            "P18",
            "0.1 um, floors and ceilings",
            "film",
            f"floors x{min(f01):.2f} to x{max(f01):.2f}; ceilings x{min(c01):.2f} to x{max(c01):.1f}",
            "x1.5 to x6",
            "holds" if ok else "misses",
        ]
    )
    same = all(
        v6[s]["detection_05um_floor"] == v5[s]["detection_05um_floor"]
        for s in SCENARIOS
    )
    out.append(
        [
            "P19 (load-bearing)",
            "0.5 um detection at the floor",
            "none in four, 0 in clean",
            "none in four, 0 in clean" if same else "changed",
            "the same",
            "holds" if same else "misses",
        ]
    )
    changes = {
        s: v6[s]["room_clean_05um"] / v5[s]["room_clean_05um"] - 1
        for s in ("breach", "door", "dust", "seal")
    }
    out.append(
        [
            "P20 (load-bearing)",
            "room clean time, 0.5 um",
            ", ".join(f"{s} {v5[s]['room_clean_05um']:.1f}" for s in changes),
            ", ".join(
                f"{s} {v6[s]['room_clean_05um']:.1f} ({100 * c:+.1f}%)"
                for s, c in changes.items()
            ),
            "each within 10%",
            "holds" if max(abs(c) for c in changes.values()) <= 0.10 else "misses",
        ]
    )
    r0, r1 = v5["clean"]["recovery_time"], v6["clean"]["recovery_time"]
    worst = max(abs(b / a - 1) for a, b in zip(r0, r1, strict=True))
    out.append(
        [
            "P21 (load-bearing)",
            "clean-out recovery per class; room",
            ", ".join(f"{x:.1f}" for x in r0)
            + f"; {v5['clean']['room_recovery_time']:.1f}",
            ", ".join(f"{x:.1f}" for x in r1)
            + f"; {v6['clean']['room_recovery_time']:.1f}",
            "each within 10%",
            "holds" if worst <= 0.10 else "misses",
        ]
    )
    n640 = comp("val018_640x240", AFTER)["core_nu_t_over_nu_median"]
    out.append(
        [
            "P22",
            "VAL-018 640x240",
            "not run before",
            f"{stop('val018_640x240', AFTER)} at {outer('val018_640x240', AFTER)}, nu_t/nu {n640:.2f}",
            "stops within 15,000, nu_t/nu within 25% of 320x120's",
            "holds"
            if abs(n640 / n1 - 1) <= 0.25 and outer("val018_640x240", AFTER) < 15000
            else "misses",
        ]
    )
    spread = _cfl_spread(cfl)
    out.append(
        [
            "P23",
            "release at CFL 0.4, 0.2, 0.1",
            "not run before",
            f"no sensor detects; peak times within {spread['peak']:.2f} s, room clean within {spread['room']:.2f} s",
            "within one frame interval (stated 1.8 s; 0.36 s at CFL 0.4)",
            "holds" if max(spread.values()) <= 0.36 else "misses",
        ]
    )
    return _table(["#", "Quantity", "Today", "Result", "Predicted", "Verdict"], out)


def _val022_drag(commit: str) -> float:
    """C_D of the Re 100 row from its series file at that commit."""
    import subprocess

    # The series file of record before this round is the one a88d47a replaced.
    at = "a88d47a^" if commit == VAL022_BEFORE else "a88d47a"
    text = subprocess.run(
        ["git", "show", f"{at}:docs/reports/val022/val022_re100.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(json.loads(text)["row"]["accuracy"]["drag_coefficient"])


def _deposition_ratios(v5: dict, v6: dict) -> dict:
    out: dict = {}
    for s in SCENARIOS:
        out[s] = {}
        for surface in ("floor", "ceiling", "wall", "obstacle", "outflow"):
            row = []
            for k in range(5):
                a, b = (
                    v5[s]["deposition"][str(k)][surface],
                    v6[s]["deposition"][str(k)][surface],
                )
                row.append(None if not a else b / a)
            out[s][surface] = row
    return out


def _cfl_spread(cfl: dict) -> dict:
    peaks = []
    for sensor in cfl["0.4"]["sensors"]:
        for ch in ("0.5 um", "5 um"):
            t = [
                cfl[c]["sensors"][sensor][ch]["peak_time"]
                for c in ("0.4", "0.2", "0.1")
            ]
            peaks.append(max(t) - min(t))
    room = [cfl[c]["room"]["room_clean_05um"] for c in ("0.4", "0.2", "0.1")]
    return {"peak": max(peaks), "room": max(room) - min(room)}


def validation(rows: dict) -> list[str]:
    cases = [
        "val001_80x40",
        "val002_40x40",
        "val017_216x72",
        "val017_375x125",
        "val018_160x60",
        "val018_320x120",
        "val018_640x240",
        "val019_656x60",
        "val020_272x90",
        "val024_280x50",
    ]
    out = []
    for case in cases:
        cells = [case]
        for commit in (BEFORE, AFTER):
            row = rows.get((case, commit))
            if row is None:
                cells.append("not run")
                continue
            a = row["accuracy"]
            cells.append(
                f"{row['outcome']['stop_reason']} at {row['work']['outer_iterations']}; "
                f"{a['metric']} {a['value']:.4g}; passed {a.get('passed')}"
            )
        out.append(cells)
    for case in ("val022_re40", "val022_re60", "val022_re100"):
        cells = [case]
        for commit in (VAL022_BEFORE, VAL022_AFTER):
            a = rows[(case, commit)]["accuracy"]
            cells.append(f"{a['metric']} {a['value']:.5g}; passed {a.get('passed')}")
        out.append(cells)
    return _table(
        [
            "Row",
            f"Before ({BEFORE}; VAL-022 {VAL022_BEFORE}, rtol 1e-4)",
            f"After ({AFTER}; VAL-022 {VAL022_AFTER}, rtol 1e-8)",
        ],
        out,
    )


def product(v5: dict, v6: dict) -> list[str]:
    out = []
    w0, w1 = v5["dust"]["wall"], v6["dust"]["wall"]
    for key in (
        "y_star_min",
        "eps_factor_max",
        "k_median_below",
        "nu_t_median_below",
        "k_median_wall",
        "nu_t_median_air",
        "u_k_median_wall",
        "u_k_max",
    ):
        out.append([key, _g(w0[key]), _g(w1[key])])
    for s in SCENARIOS:
        out.append(
            [
                f"{s}: flow stop",
                f"{v5[s]['flow']['stop_reason']} at {v5[s]['flow']['outer']}",
                f"{v6[s]['flow']['stop_reason']} at {v6[s]['flow']['outer']}",
            ]
        )
        out.append(
            [
                f"{s}: room clean, 0.5 um (s)",
                _g(v5[s]["room_clean_05um"]),
                _g(v6[s]["room_clean_05um"]),
            ]
        )
    return _table(
        ["Quantity", "Before (rule v5, prompt 108's runs)", "After (a88d47a)"], out
    )


def deposition(v5: dict, v6: dict) -> list[str]:
    ratios = _deposition_ratios(v5, v6)
    out = []
    for surface in ("floor", "wall", "ceiling", "obstacle"):
        for s in SCENARIOS:
            shares = [v6[s]["deposition"][str(k)][surface] for k in range(5)]
            out.append(
                [surface, s]
                + [
                    f"{_g(shares[k], 3)} (x{_g(ratios[s][surface][k], 3)})"
                    for k in range(5)
                ]
            )
    return _table(["Surface", "Scenario"] + [f"{z} um" for z in SIZES], out)


def cfl_table(cfl: dict) -> list[str]:
    out = []
    for c in ("0.4", "0.2", "0.1"):
        d = cfl[c]
        peaks = ", ".join(
            f"{n} {d['sensors'][n]['0.5 um']['peak_time']:.2f}" for n in d["sensors"]
        )
        out.append(
            [
                c,
                f"{d['dt_median']:.3g}",
                f"{d['frame_interval']:.3g}",
                peaks,
                _g(d["room"]["room_clean_05um"], 5),
            ]
        )
    return _table(
        [
            "CFL",
            "step (s)",
            "frame (s)",
            "0.5 um peak time at each sensor (s)",
            "room clean, 0.5 um (s)",
        ],
        out,
    )


def figure4() -> list[str]:
    from src.particles import ParticlePhysics
    from tests.test_particles import _STANDARD_CONFIG, FIGURE_4, _make_config

    document = json.loads(FIGURE_4.read_text(encoding="utf-8"))
    sizes = sorted({p["diameter_um"] * 1e-6 for p in document["points"]})
    with tempfile.TemporaryDirectory() as folder:
        config = _make_config(
            Path(folder),
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": sizes,
                    "hepa_reference": {
                        "diameters": [1e-9, 1e-4],
                        "efficiencies": [0.9, 0.9],
                    },
                }
            },
        )
        physics = ParticlePhysics(config)
    by_surface: dict[str, list[float]] = {}
    for p in document["points"]:
        k = physics.particle_sizes.index(p["diameter_um"] * 1e-6)
        surface = {"vertical": "wall", "upward": "floor", "downward": "ceiling"}[
            p["surface"]
        ]
        model = 100.0 * float(
            physics.deposition_velocity(k, surface, np.array([p["u_star_m_s"]]))[0]
        )
        by_surface.setdefault(p["surface"], []).append(p["deposition_cm_s"] / model)
    out = [
        [s, str(len(r)), f"{min(r):.3f}", f"{max(r):.3f}"]
        for s, r in sorted(by_surface.items())
    ]
    return _table(
        ["Surface", "Points", "Figure over model, least", "Figure over model, most"],
        out,
    )


def isolations() -> list[str]:
    d = _json("isolate.json")
    names = {
        "base": "rule v6, new wall terms (as committed before 099f393)",
        "oldwalls": "(b) rule v6, old wall terms",
        "fluidmask": "(c) rule v6, FLUID mask",
        "hold1": "(c) rule v6, hold 1",
        "nocaps": "(c) rule v6, no cap or k/eps checks",
        "v5walls": "(a) rule v5's stop, new wall terms",
        "cflhalf": "turbulence cfl_number halved",
        "relaxhalf": "alpha_turbulence halved (scratch only)",
        "linsink": "held cell's k sink linearised (adopted, 099f393)",
    }
    out = [
        [
            names[m],
            f"{d[m]['stop_reason']} at {d[m]['outer']}",
            f"{d[m]['v_range_last200']:.2g}",
        ]
        for m in names
    ]
    y = d["ystar_stalled_cell"]
    lines = _table(
        [
            "Variant (CPU core, 320x120 from rest)",
            "Stop",
            "v range at cell (33, 304), last 200 (m/s)",
        ],
        out,
    )
    lines += [
        f"Cell (33, 304) over {y['iterations']} iterations of the cycle: y* {y['y_star_min']:.2f} to "
        f"{y['y_star_max']:.2f} (y*_0 {y['floor']:.2f}), k {y['k_min']:.3g} to {y['k_max']:.3g}, "
        f"held eps {y['eps_held_min']:.3g} to {y['eps_held_max']:.3g}.",
        "",
    ]
    return lines


def checks() -> list[str]:
    plants, counts = _json("plants.json"), _json("counts.json")
    py = plants["python"]
    core = plants["core"]
    out = [
        [
            "Python plants caught",
            f"{sum(1 for v in py.values() if v['caught'])} of {len(py)} (control {plants['python_control']})",
        ],
        [
            "Core and device plants caught",
            f"{sum(1 for v in core.values() if v['caught'])} of {len(core)} "
            f"(control {plants['core_control']['checks']} checks, {plants['core_control']['failed']} failed)",
        ],
    ]
    out += [[k.replace("_", " "), str(v)] for k, v in counts["cuda"].items()]
    out += [
        [f"Windows tests collected, {k.replace('_', ' ')}", str(v)]
        for k, v in counts["windows"].items()
    ]
    if "ci_like_pair" in counts:
        out += [
            [f"CI-like {k.replace('_', ' ')}", str(v)]
            for k, v in counts["ci_like_pair"].items()
        ]
    if "wsl" in counts:
        out += [
            [f"WSL2 tests collected, {k.replace('_', ' ')}", str(v)]
            for k, v in counts["wsl"].items()
        ]
    return _table(["Check", "Result"], out)


def cycle() -> list[str]:
    """T9: VAL-024's march held open to 6 s, from records/cycle.json (cycle121.py)."""
    runs = _json("cycle.json")["runs"]
    out = []
    for r in runs:
        cells = r.get("cells_after_cap", [])
        moving = r["amplitude_after_cap"] > 1e-12 and cells
        where = (
            f"row {sorted({c[0] for c in cells})}, columns {min(c[1] for c in cells)}"
            f" to {max(c[1] for c in cells)}"
            if moving
            else ""
        )
        widths = r["width_change_across_window"]
        out.append(
            [
                f"{r['what']} ({r['commit']}, {r['form']})",
                str(r["outer_iterations"]),
                _g(r["steady_at_s"]) if r["steady_at_s"] is not None else "never",
                f"{r['change_at_cap']:.3g}",
                f"{r['amplitude_after_cap']:.3g}",
                where,
                f"{widths['20.0']:.2g}",
                f"{widths['50.0']:.2g}",
                f"{widths['100.0']:.2g}",
            ]
        )
    lines = _table(
        [
            "Run (commit, arithmetic)",
            "Flow outer",
            "Steady at (s)",
            "Change at 3.0 s",
            "Largest change, 3 to 6 s",
            "Its cells",
            "20 M width, 3 to 6 s",
            "50 M width",
            "100 M width",
        ],
        out,
    )
    head = next(r for r in runs if r["stem"] == "in_77e3ff0_base")
    lines += [
        f"Head on the runner's arithmetic: the change repeats every "
        f"{head['near_period_steps']} steps to {head['near_period_miss']:.2g} of itself; "
        f"the moving cell holds {head['value_over_peak_at_cell'][0]:.3f} to "
        f"{head['value_over_peak_at_cell'][1]:.3f} of the peak; the Jacobi solve takes "
        f"{head['sweeps_after_cap']} sweeps every step, its leftover at most "
        f"{head['leftover_over_bound_max']:.2g} of its bound; the field at 3 s and at 6 s "
        f"differ by {head['field_cap_vs_end']:.2g} of the peak. The suite's bound on the "
        "largest change after 3 s is 2.5e-5 (validation/line_source.py CYCLE_BOUND).",
        "",
    ]
    return lines


def render() -> str:
    rows = _rows()
    v5, v6, cfl = _json("state_v5.json"), _json("state_v121.json"), _json("cfl.json")
    parts = [
        "<!-- Generated by docs/reports/probe121/tables121.py; do not edit by hand. -->",
        "",
        "# Prompt 121's tables",
        "",
    ]
    for title, body in (
        ("T1. The predictions, scored", predictions(rows, v5, v6, cfl)),
        ("T2. The validation rows", validation(rows)),
        (
            "T3. The product room (normal operation's flow; the five scenarios at 320x120)",
            product(v5, v6),
        ),
        (
            "T4. Deposition at the last frame, share of the supply (after over before)",
            deposition(v5, v6),
        ),
        ("T5. One release at three CFL numbers (dust, 320x120, cuda)", cfl_table(cfl)),
        (
            "T6. VAL-025: figure 4 of Lai and Nazaroff (2000) against the model",
            figure4(),
        ),
        (
            "T7. The 320x120 stall, one change at a time (scratch builds, not of record)",
            isolations(),
        ),
        ("T8. Plants and counts", checks()),
        (
            "T9. VAL-024's march held open to 6 s: the UMIST outlet cycle (prompt 121b)",
            cycle(),
        ),
    ):
        parts += [f"## {title}", "", *body]
    return "\n".join(parts).rstrip() + "\n"


def main() -> None:
    text = render()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current.replace("\r\n", "\n") != text:
            print("tables121.md is stale")
            raise SystemExit(1)
        print("tables121.md is current")
        return
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT)


if __name__ == "__main__":
    main()
