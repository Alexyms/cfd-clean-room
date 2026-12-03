"""Prompt 104's tables, generated from the records in results/builder104/.

    python docs/reports/probe104/tables104.py           # writes tables104.md
    python docs/reports/probe104/tables104.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_device_elementary.md``'s results is a cell
of these tables. The predictions are scored here by the rules committed before
the runs (the report's "How they are scored"). A record that names the commit it
was made at is refused when that is not its group's commit of record
(``COMMITS``): the probe's records at the probe's commit, the plants at the
plants runner's last correction, which changes the runner alone. The suites'
record names its own commit, which T8 states.
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder104"
OUT = HERE / "tables104.md"
PROBE_COMMIT = "2f3e0c6"
PLANTS_COMMIT = "7138bdb"
COMMITS = {
    "libm.json": PROBE_COMMIT,
    "elementary.json": PROBE_COMMIT,
    "replay.json": PROBE_COMMIT,
    "timing_1.json": PROBE_COMMIT,
    "timing_2.json": PROBE_COMMIT,
    "timing_3.json": PROBE_COMMIT,
    "plants/plants.json": PLANTS_COMMIT,
}
RUNS = (1, 2, 3)
WAYS = ("cpu", "device", "device_crossings")
WAY_NAMES = {
    "cpu": "the CPU core",
    "device": "the device, resident",
    "device_crossings": "the device, with the crossings",
}
D_RATIO = 3.0
FUNCTIONS = ("log", "exp", "pow")
OUTPUTS = ("u_star", "v_star", "a_p_u", "a_p_v")
SET_NAMES = {
    "turbulence_log": "the wall functions' log law (captured)",
    "turbulence_cube": "the wall functions' cubes (captured)",
    "turbulence_c_mu_root": "c_mu^0.25 (captured)",
    "inflow_square": "the inlet's speed squared (captured)",
    "inflow_k_power": "the inlet's k^1.5 (captured)",
    "stopping_log": "the stopping rule's logarithms (captured)",
    "stopping_exp": "the stopping rule's exponentials (captured)",
    "log_all": "every exponent field, sign and mantissa",
    "log_positive": "every exponent field and mantissa, positive",
    "exp_all": "every exponent field, sign and mantissa",
    "exp_finite": "|x| from 2^-60 to 2^10",
    "pow_band": "bases over every exponent field, exponents from 2^-12 to 2^4",
    "pow_all": "both over every exponent field",
    "pow_cube": "bases over every exponent field, the exponent 3",
    "pow_three_halves": "bases over every exponent field, the exponent 1.5",
    "pow_square": "bases over every exponent field, the exponent 2",
    "pow_quarter": "bases over every exponent field, the exponent 0.25",
}


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def record_commit(record: dict) -> str:
    environment = record.get("environment", record)
    return str(environment.get("commit", ""))


def check_commits() -> list[str]:
    """The records made at another commit than their group's."""
    wrong = []
    for name, expected in COMMITS.items():
        made = record_commit(read_json(name))
        if not made.startswith(expected):
            wrong.append(f"{name}: {made}")
    return wrong


def number(n: float) -> str:
    return f"{n:,}" if isinstance(n, int) else f"{n:,.3f}"


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:.3f}"


def verdict(holds: bool) -> str:
    return "HOLDS" if holds else "FAILS"


# ---------------------------------------------------------------------------


def predictions() -> list[str]:
    elementary = read_json("elementary.json")
    rows = elementary["rows"]
    random_rows = [r for r in rows if r["kind"] == "random"]
    differ = sum(r["differ"] for r in rows)
    values = sum(r["values"] for r in rows)
    replay = read_json("replay.json")
    suites = read_json("suites/counts.json")
    timing = [read_json(f"timing_{r}.json") for r in RUNS]
    ratios = [row["ratio"] for t in timing for row in t["rounds"]]
    planted_b = suites["planted_b"]
    lines = [
        "### T0. The predictions, scored by the rule committed with them",
        "",
        "| | Result | Verdict |",
        "|---|---|---|",
        f"| a | {number(differ)} of {number(values)} values differ ({len(rows) - len(random_rows)} captured "
        f"sets, {len(random_rows)} random sets of at least 10^8; the planted sets in CTest, "
        f"{planted_b['elementary_failed']} of {planted_b['elementary_tests']} tests failing) (T4, T9) "
        f"| {verdict(differ == 0 and planted_b['elementary_failed'] == 0)} |",
        f"| b | CTest's device predictor tests: {planted_b['momentum_failed']} of "
        f"{planted_b['momentum_tests']} failing; the parity module: {planted_b['parity_failed']} of "
        f"{planted_b['parity_tests']} failing (T9) "
        f"| {verdict(planted_b['momentum_failed'] == 0 and planted_b['parity_failed'] == 0)} |",
        f"| c | {replay['predict_equal']} of {replay['predict_calls']} captured calls equal in every "
        f"output (T5) | {verdict(replay['holds'])} |",
        f"| d | the CPU core's median over the device's, by round: "
        f"{', '.join(f'{r:.2f}' for r in ratios)} (T6) "
        f"| {verdict(all(r >= D_RATIO for r in ratios))} |",
        "",
    ]
    return lines


def machine() -> list[str]:
    libm = read_json("libm.json")
    env = libm["environment"]
    lines = [
        "### T1. The machine, its C library and the variants its processes call",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| processor | {libm['processor']} |",
        "| its features (fma, avx2, avx512f, fma4) | "
        + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in libm["flags"].items())
        + " |",
        f"| the C library | {libm['library']}, libc6 {libm['libc6']} |",
        f"| its sha256 | `{libm['sha256']}` |",
        f"| the device | {env['device'].get('name')} (compute capability {env['device'].get('major')}."
        f"{env['device'].get('minor')}) |",
        "",
        "| Function | Wrapper | PLT entry | Slot | Variant (the FMA variant) |",
        "|---|---|---|---|---|",
    ]
    for name in FUNCTIONS:
        v = libm["variants"][name]
        lines.append(
            f"| {name} | {v['wrapper']} | {v['plt']} | {v['slot']} | {v['variant']} |"
        )
    lines += [
        "",
        f"The disassembled ranges start at the variants the slots hold: "
        f"{'yes' if libm['ranges_are_the_variants'] else 'no'}.",
        "",
    ]
    return lines


def tables_check() -> list[str]:
    libm = read_json("libm.json")
    lines = [
        "### T2. The device form's tables against the C library's, value by value",
        "",
        "Arm's data files compiled with `HAVE_FAST_FMA` against the tables the variants read in "
        "the loaded libm.so.6 (`tables_from_upstream104.c check`).",
        "",
        "| Table | Values | Differ |",
        "|---|---|---|",
    ]
    for line in libm["tables_check"]["output"]:
        parts = line.split()
        if line.endswith("differ") and "values," in parts:
            at = parts.index("values,")
            lines.append(
                f"| {' '.join(parts[: at - 1])} | {parts[at - 1]} | {parts[at + 1]} |"
            )
    lines += [
        "",
        "The generated header equals `core/cuda/src/elementary_tables.cuh`: "
        f"{'yes' if libm['tables_generated_equal_repository'] else 'no'}.",
        "",
    ]
    return lines


def fused() -> list[str]:
    libm = read_json("libm.json")
    device = libm["fused_on_device"]
    alone = device["alone"]
    lines = [
        "### T3. The fused multiply-adds: the C library's FMA variants against the device form's SASS",
        "",
        "The variants' instructions `vfmadd`, `vfmsub`, `vfnmadd` and `vfnmsub`; the device's `DFMA`. "
        "An IEEE division compiles to "
        f"{alone['division']['DFMA']} `DFMA` and a reciprocal to {alone['reciprocal']['DFMA']} under the "
        "core's flags (`division104.cu`), and are set apart: log holds one division (its invalid "
        "operation), pow one division and one reciprocal (1 / x^2), exp none.",
        "",
        "| Function | Variant's instructions | Fused in the variant | Kernel's instructions | DFMA in the kernel | Divisions, reciprocals | DFMA less theirs | Equal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in FUNCTIONS:
        v = libm["fused_in_libm"][name]
        k = device["kernels"][name]
        held = device["divisions_and_reciprocals_held"][name]
        less = device["fused_less_divisions"][name]
        lines.append(
            f"| {name} | {v['instructions']} | {v['fused']} | {k['instructions']} | {k['DFMA']} | "
            f"{held[0]}, {held[1]} | {less} | {'yes' if less == v['fused'] else 'no'} |"
        )
    lines.append("")
    return lines


def elementary_table() -> list[str]:
    record = read_json("elementary.json")
    lines = [
        "### T4. The device form against the C library, set by set",
        "",
        "Equal: the 64 bits, or both NaNs (counted apart). The C library's results by class.",
        "",
        "| Set | Function | Values | Differ | NaN pairs | Normal | Subnormal | Zero | Infinite | NaN | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in record["rows"]:
        c = r["results"]
        name = SET_NAMES.get(r["set"], r["set"])
        lines.append(
            f"| {r['set']}: {name} | {r['function']} | {number(r['values'])} | {number(r['differ'])} | "
            f"{number(r['nan_pairs'])} | {number(c['normal'])} | {number(c['subnormal'])} | "
            f"{number(c['zero'])} | {number(c['infinite'])} | {number(c['nan'])} | {r['seconds']:.1f} |"
        )
    total = sum(r["values"] for r in record["rows"])
    lines += [
        "",
        f"In all: {number(total)} values, {number(sum(r['differ'] for r in record['rows']))} differ.",
        "",
    ]
    return lines


def replay_table() -> list[str]:
    record = read_json("replay.json")
    lines = [
        "### T5. Prompt 92's captured calls through the CPU core's predictor and the device's",
        "",
        "| Case | Calls | Viscosity | Unknowns a call | u* differ | v* differ | a_P u differ | a_P v differ | Device against the captured reference outputs | stencil_viscosity calls, differ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    cases: dict[str, list[dict]] = {}
    for row in record["rows"]:
        cases.setdefault(row["case"], []).append(row)
    for case, rows in cases.items():
        predicts = [r for r in rows if r["what"] == "predict"]
        stencils = [r for r in rows if r["what"] == "stencil_viscosity"]
        kinds = sorted(
            {
                ("field" if r["field"] else "air") + (" and wall" if r["wall"] else "")
                for r in predicts
            }
        )
        unknowns = sorted({r["unknowns"] for r in predicts})
        differ = {k: sum(r["differ"][k]["count"] for r in predicts) for k in OUTPUTS}
        reference = sum(sum(r["reference_differ"].values()) for r in predicts)
        stencil_differ = sum(
            r["differ"][k]["count"] for r in stencils for k in ("u", "v")
        )
        lines.append(
            f"| {case} | {len(predicts)} | {', '.join(kinds)} | {', '.join(str(u) for u in unknowns)} | "
            + " | ".join(str(differ[k]) for k in OUTPUTS)
            + f" | {reference} differ | {len(stencils)}, {stencil_differ} |"
        )
    lines += [
        "",
        f"{record['predict_equal']} of {record['predict_calls']} calls equal in every output.",
        "",
    ]
    return lines


def clocks_text(c: dict) -> str:
    if not c.get("samples"):
        return "none"
    sm = c["sm_mhz"]
    return (
        f"{sm['median']:.0f} ({sm['min']:.0f} to {sm['max']:.0f}), {c['samples']} samples, "
        f"{c['power_w_median']:.0f} W"
    )


def timing_table() -> list[str]:
    lines = [
        "### T6. A predictor call on 320x120 (field and wall viscosity, ten sweeps), the CPU core against the device, same process",
        "",
        "Medians of each set's calls, ms (quartiles). The device's sets follow a hold of at least a "
        "second; its SM clock (MHz) through each set by `nvidia-smi` every 50 ms, median (range), "
        "and the board's power.",
        "",
        "| Run | Round | Order | CPU core | Device, resident | Device, with the crossings | Ratio (resident) | Ratio (crossings) | SM clock, CPU core's set | SM clock, device's set | SM clock, crossings' set |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    states = []
    for run in RUNS:
        t = read_json(f"timing_{run}.json")
        for k, row in enumerate(t["rounds"]):
            cells = [
                f"{ms(row[w]['median_s'])} ({ms(row[w]['q1_s'])} to {ms(row[w]['q3_s'])})"
                for w in WAYS
            ]
            lines.append(
                f"| {run} | {k + 1} | {', '.join(row['order'])} | "
                + " | ".join(cells)
                + f" | {row['ratio']:.2f} | {row['ratio_crossings']:.2f} | "
                + " | ".join(clocks_text(row[w]["clocks"]) for w in WAYS)
                + " |"
            )
        states.append(
            f"| {run} | {t['started']} | {'; '.join(t['windows_before'])} | "
            f"{'; '.join(t['windows_after'])} | {t['device_event_s_median'] * 1e3:.3f} | {t['nodes']} | "
            f"{'yes' if t['equal'] else 'no'} |"
        )
    lines += [
        "",
        "### T6b. The runs' machine state",
        "",
        "| Run | Started | Windows before | Windows after | Device's own time of a resident call, ms (CUDA events, median of 50) | Graph's nodes | Outputs equal |",
        "|---|---|---|---|---|---|---|",
        *states,
        "",
    ]
    return lines


def plants_table() -> list[str]:
    record = read_json("plants/plants.json")
    lines = [
        "### T7. The planted defects, each built in a copy of `core/`, and the nets that catch them",
        "",
        f"Control (no edit) passes every net: {'yes' if record['control_passes'] else 'no'}. "
        f"Caught: {record['caught']} of {record['plants']}. The deep net runs only where the "
        "quick nets (CTest, the captured sets and a million random arguments a function) see no "
        "difference: the probe's random sets of the plant's function at 10^8 arguments each.",
        "",
        "| Plant | What it plants | CTest's failing tests (Elementary, DeviceMomentum) | elementary104: sets differing | Deep net: sets differing, of 10^8 | Parity module: first failing | Replay: calls equal | Caught |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in record["rows"]:
        ctest = row.get("ctest", {})
        failed = ctest.get("failed", [])
        ctest_text = (
            f"{len(failed)}: {', '.join(failed[:3])}{', ...' if len(failed) > 3 else ''}"
            if failed
            else "0"
        )
        if not row["build"]:
            ctest_text = "the build fails"
        elementary = row.get("elementary")
        elementary_text = (
            "-"
            if elementary is None
            else ", ".join(f"{k} {v}" for k, v in elementary.items() if v) or "none"
        )
        deep = row.get("deep")
        deep_text = (
            "-"
            if deep is None
            else ", ".join(f"{k} {v['differ']}" for k, v in deep.items() if v["differ"])
            or "none"
        )
        predictor = row.get("predictor")
        if predictor is None:
            parity_text = replay_text = "-"
        else:
            parity_text = ", ".join(predictor["parity_first_failed"]) or "none"
            replay_text = f"{predictor['replay_predict_equal']} of {predictor['replay_predict_calls']}"
        lines.append(
            f"| {row['plant']} | {row['what']} | {ctest_text} | {elementary_text} | {deep_text} | "
            f"{parity_text} | "
            f"{replay_text} | {'yes' if row['caught'] is True else 'no' if row['caught'] is False else row['caught']} |"
        )
    lines.append("")
    return lines


def junit_counts(path: Path) -> dict[str, int]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for s in suites:
        for key in out:
            out[key] += int(s.get(key, 0))
    return out


def suites_table() -> list[str]:
    counts = read_json("suites/counts.json")
    lines = [
        "### T8. The suites at the code of record (CLAUDE.md's rule for changes under `core/`)",
        "",
        "| Suite | Tests | Failures | Errors | Skipped |",
        "|---|---|---|---|---|",
    ]
    for name, file in counts["junit"].items():
        c = junit_counts(RESULTS / "suites" / file)
        lines.append(
            f"| {name} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    lines += ["", f"At commit {counts['commit']}.", ""]
    planted = counts["planted_b"]
    lines += [
        "### T9. Predictions (a) and (b)'s planted sets, from the suites",
        "",
        "| Net | Tests | Failing |",
        "|---|---|---|",
        f"| CTest `Elementary*` (planted and random arguments, CUDA's own functions told apart) | {planted['elementary_tests']} | {planted['elementary_failed']} |",
        f"| CTest `DeviceMomentum*` (planted rooms) | {planted['momentum_tests']} | {planted['momentum_failed']} |",
        f"| `tests/test_core_cuda_momentum.py` | {planted['parity_tests']} | {planted['parity_failed']} |",
        "",
    ]
    return lines


def generate() -> str:
    parts = [
        "# Prompt 104's tables",
        "",
        "Generated by `docs/reports/probe104/tables104.py` from `results/builder104/`; do not edit.",
        "",
    ]
    for section in (
        predictions,
        machine,
        tables_check,
        fused,
        elementary_table,
        replay_table,
        timing_table,
        plants_table,
        suites_table,
    ):
        parts += section()
    return "\n".join(parts).rstrip("\n") + "\n"


def main() -> int:
    wrong = check_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables104.md differs from the records")
            return 1
        print("tables104.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
