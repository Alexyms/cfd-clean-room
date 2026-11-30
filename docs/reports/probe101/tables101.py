"""Prompt 101's tables, generated from the records in results/builder101/.

    python docs/reports/probe101/tables101.py           # writes tables101.md
    python docs/reports/probe101/tables101.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_device_class_step.md``'s results is a
cell of these tables. The predictions are scored here by the rules committed
before the runs (the report's "How they are scored"). Records that name the
commit they were made at are refused when it is not the commit of record of
their group (``COMMITS``).
"""

import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder101"
OUT = HERE / "tables101.md"
GRIDS = ("80x30", "160x60", "320x120")
FORMS = ("unfused", "fused")
TIMING_RUNS = (1, 2, 3)
CPU_RUNS = (1, 2, 3, 4, 5, 6)
# The commit each group of records was made at: the class step's code and its
# tests (7c98106), the probe's (the timings, made with the probe's last form).
CODE_COMMIT = "7c98106"
COMMITS = {
    "ctest": CODE_COMMIT,
    "plants": CODE_COMMIT,
    "replay": CODE_COMMIT,
    "chains": CODE_COMMIT,
    "parity": CODE_COMMIT,
    "windows": CODE_COMMIT,
    "ctest_cpu": CODE_COMMIT,
    "windows_ci": "d220a46",
}


def read_json(name: str) -> object:
    """A record of results/builder101/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def commit_of(name: str) -> str:
    """The commit a record group names, from its .commit file."""
    return (RESULTS / f"{name}.commit").read_text(encoding="utf-8").strip()[:7]


def check_commits() -> list[str]:
    """The groups whose records were made at another commit than their commit of record."""
    wrong = []
    for group, wanted in COMMITS.items():
        got = commit_of(group)
        if got != wanted:
            wrong.append(f"{group}: {got} (wanted {wanted})")
    plants = read_json("plants.json")
    if plants["commit"] != COMMITS["plants"]:
        wrong.append(f"plants.json: {plants['commit']}")
    return wrong


def us(seconds: float) -> str:
    """Seconds as microseconds, one decimal."""
    return f"{seconds * 1e6:.1f}"


def ms(seconds: float) -> str:
    """Seconds as milliseconds, three decimals."""
    return f"{seconds * 1e3:.3f}"


# ---------------------------------------------------------------------------


def junit_counts(path: Path, prefix: str | None = None) -> dict[str, int]:
    """A JUnit file's tests, failures, errors and skips (those whose name starts with prefix)."""
    root = ET.parse(path).getroot()
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for case in root.iter("testcase"):
        name = case.get("name", "")
        classname = case.get("classname", "")
        if prefix is not None and not (
            name.startswith(prefix) or classname.startswith(prefix)
        ):
            continue
        counts["tests"] += 1
        for tag, key in (
            ("failure", "failures"),
            ("error", "errors"),
            ("skipped", "skipped"),
        ):
            if case.find(tag) is not None:
                counts[key] += 1
    return counts


def t1() -> tuple[list[str], dict[str, bool]]:
    """T1: the tests."""
    ctest_all = junit_counts(RESULTS / "ctest.xml")
    ctest_device = junit_counts(RESULTS / "ctest.xml", "DeviceTransport.")
    parity_all = junit_counts(RESULTS / "parity.xml")
    parity_device = junit_counts(
        RESULTS / "parity.xml", "tests.test_core_cuda_transport"
    )
    windows = junit_counts(RESULTS / "windows.xml")
    ctest_cpu = junit_counts(RESULTS / "ctest_cpu.xml")
    windows_ci = junit_counts(RESULTS / "windows_ci.xml")
    lines = [
        "## T1. The tests (records at " + CODE_COMMIT + ")",
        "",
        "| Suite | Tests | Failed | Errors | Skipped |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, c in (
        ("CTest, all (CUDA on, `scripts/build_core.sh`)", ctest_all),
        ("CTest, the class step on the device (`DeviceTransport.*`)", ctest_device),
        ("CTest, CUDA off and the Python module on, as CI builds the core", ctest_cpu),
        ("The core's parity modules (WSL2, `CFD_REQUIRE_CUDA=1`)", parity_all),
        ("Of them, `tests/test_core_cuda_transport.py`", parity_device),
        ("The Windows suite (`pytest tests/`, the core not built there)", windows),
        ("`tests/test_ci_workflow.py` again at d220a46, after the fix", windows_ci),
    ):
        lines.append(
            f"| {label} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    passed = {
        "ctest_device": ctest_device["tests"] > 0
        and ctest_device["failures"] + ctest_device["errors"] + ctest_device["skipped"]
        == 0,
        "parity_device": parity_device["tests"] > 0
        and parity_device["failures"]
        + parity_device["errors"]
        + parity_device["skipped"]
        == 0,
        "ctest_all": ctest_all["failures"] + ctest_all["errors"] == 0,
        "parity_all": parity_all["failures"] + parity_all["errors"] == 0,
        "windows": windows["failures"] + windows["errors"] == 0,
    }
    return lines, passed


def t2() -> tuple[list[str], bool]:
    """T2: prompt 90's 200 captured steps on the device."""
    rows = read_json("replay.json")
    lines = [
        "## T2. Prompt 90's captured steps replayed on the device (prediction (b))",
        "",
        "Each call through the CPU core and the device from its captured inputs and budget; "
        "a difference is any bit of the field, of the record (sweeps, cap flag, leftover, "
        "bound, accumulated leftover, supply, leftovers formed), of the ten budget terms, "
        "or of the breach verdict.",
        "",
        "| Capture | Calls | Differ | Fields differ | Records differ | Terms differ | "
        "Breach differs | CPU core = capture | Sweeps | Capped | Breaches |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    all_equal = True
    for name in dict.fromkeys(r["scenario"] for r in rows):
        mine = [r for r in rows if r["scenario"] == name]
        fields = sum(r["field_first_difference"] is not None for r in mine)
        records = sum(bool(r["records_differ"]) for r in mine)
        terms = sum(bool(r["terms_differ"]) for r in mine)
        breach = sum(not r["breach_equal"] for r in mine)
        differ = sum(
            r["field_first_difference"] is not None
            or bool(r["records_differ"])
            or bool(r["terms_differ"])
            or not r["breach_equal"]
            for r in mine
        )
        all_equal = all_equal and differ == 0
        sweeps = [r["sweeps"] for r in mine if r["sweeps"] is not None]
        lines.append(
            f"| {name} | {len(mine)} | {differ} | {fields} | {records} | {terms} | {breach} | "
            f"{sum(r['core_equals_capture'] for r in mine)} | {min(sweeps)} to {max(sweeps)} | "
            f"{sum(r['converged'] is False for r in mine)} | {sum(r['breach'] for r in mine)} |"
        )
    lines.append(
        f"| all | {len(rows)} | "
        + str(
            sum(
                r["field_first_difference"] is not None
                or bool(r["records_differ"])
                or bool(r["terms_differ"])
                or not r["breach_equal"]
                for r in rows
            )
        )
        + " | | | | | "
        + str(sum(r["core_equals_capture"] for r in rows))
        + " | | | |"
    )
    return lines, all_equal and len(rows) == 200


def t3() -> tuple[list[str], bool]:
    """T3: the chains."""
    report = read_json("chains.json")
    lines = [
        "## T3. The chains (prediction (c))",
        "",
        "Every step of each class from the chain's first field, the field resident on the "
        "device throughout; compared after every step: the field read back, the record, the "
        "class's ten budget terms and the breach verdict.",
        "",
        "| Chain | Grid | Steps | Class steps | Intervals | First difference | Sweeps | "
        "Capped | CPU core = reference |",
        "|---|---|---|---:|---:|---|---|---:|---:|",
    ]
    ok = True
    labels = {
        "dust320": "320x120 dust release, its first 1,000 steps",
        "vents80": "80x30 vents room, its first 1,000 steps",
        "dust320r": "320x120 dust release, 1,000 steps from two before the release",
    }
    for name, c in report.items():
        rows = c["rows"]
        steps = [r["step"] for r in rows]
        sweeps = [r["sweeps"] for r in rows if r["sweeps"] is not None]
        first = c["first_difference"]
        ok = ok and first is None and c["calls"] == 5000
        lines.append(
            f"| {labels.get(name, name)} | {c['shape'][1]}x{c['shape'][0]} | "
            f"{min(steps)} to {max(steps)} | {c['calls']} | {c['intervals']} | "
            f"{'none' if first is None else first} | {min(sweeps)} to {max(sweeps)} | "
            f"{sum(r['converged'] is False for r in rows)} | "
            f"{sum(r['core_equals_reference'] for r in rows)} |"
        )
    return lines, ok


def timing_records() -> list[dict]:
    """The three processes' timing records."""
    return [read_json(f"timing_{n}.json") for n in TIMING_RUNS]


def t4(records: list[dict]) -> list[str]:
    """T4: the graphs' nodes."""
    lines = [
        "## T4. The step graph's nodes",
        "",
        "Counted from the recorded graphs as they are built: the nodes a step runs outside "
        "the Jacobi loop (the conditional nodes among them), and the nodes of one Jacobi "
        "iteration, when the max-norm stop fails and when it holds (the unfused form's "
        "leftover in a conditional body).",
        "",
        "| Grid | Form | Outside the loop | Per iteration | Per iteration, stop held |",
        "|---|---|---:|---:|---:|",
    ]
    for grid in GRIDS:
        nodes = records[0]["grids"][grid]["steps"]["nodes"]
        for form in FORMS:
            n = nodes[form]
            lines.append(
                f"| {grid} | {form} | {n['outside']} | {n['per_iteration']} | "
                f"{n['per_iteration_tested']} |"
            )
    return lines


def slope(xs: list[float], ys: list[float]) -> float:
    """The least-squares slope of ys on xs."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )


def t5() -> tuple[list[str], dict[str, float]]:
    """T5: one node's cost."""
    nodes = read_json("nodes.json")
    lines = [
        "## T5. One graph node's cost on the busy device",
        "",
        "`docs/reports/probe101/nodes101.cu`: a graph of N kernel nodes in a chain, each "
        "kernel returning at once, 200 launches with one wait, the median of nine; and a "
        "while node whose body is one such kernel and a one-thread counter, M iterations. "
        "The slopes are a node's cost and an iteration's.",
        "",
        "| Form | Blocks a kernel | N or M | Seconds a graph (us) |",
        "|---|---:|---:|---:|",
    ]
    costs = {}
    for blocks in (1, 151):
        chain = [r for r in nodes["chain"] if r["blocks"] == blocks]
        for r in chain:
            lines.append(f"| chain | {blocks} | {r['nodes']} | {us(r['seconds'])} |")
        costs[f"node_{blocks}"] = slope(
            [r["nodes"] for r in chain], [r["seconds"] for r in chain]
        )
        loop = [r for r in nodes["loop"] if r["blocks"] == blocks]
        for r in loop:
            lines.append(
                f"| while ({r['done']} done) | {blocks} | {r['iterations']} | {us(r['seconds'])} |"
            )
        costs[f"iteration_{blocks}"] = slope(
            [r["iterations"] for r in loop], [r["seconds"] for r in loop]
        )
    lines += [
        "",
        "| Slope | 1 block | 151 blocks |",
        "|---|---:|---:|",
        f"| a kernel node in a chain (us) | {us(costs['node_1'])} | {us(costs['node_151'])} |",
        f"| a while iteration of two kernels (us) | {us(costs['iteration_1'])} | "
        f"{us(costs['iteration_151'])} |",
    ]
    return lines, costs


def t6(records: list[dict]) -> tuple[list[str], bool]:
    """T6: the seconds per Jacobi iteration."""
    lines = [
        "## T6. The device's seconds per Jacobi iteration (prediction (d))",
        "",
        "Class 0's step from the last frame, the stop out of reach (tolerance 0), the cap "
        "at 10 and at 40 sweeps; each measurement the device's seconds of 20 steps "
        "launched with one wait, divided by 20; nine rounds, the four solvers in rotated "
        "order, after the device was held busy. Per iteration: the difference of the two "
        "caps' medians over the difference of their sweeps. Pooled: the medians over the "
        "three processes' rounds.",
        "",
        "| Grid | Process | Unfused step, cap 10 (us) | Unfused, cap 40 (us) | Fused, cap 10 (us) "
        "| Fused, cap 40 (us) | Unfused per iteration (us) | Fused per iteration (us) | "
        "Fused / unfused |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    holds = True
    for grid in GRIDS:
        pooled: dict[str, list[float]] = {}
        sweeps = None
        for n, rec in zip(TIMING_RUNS, records, strict=True):
            p = rec["grids"][grid]["per_iteration"]
            sweeps = p["sweeps"]
            for key, values in p["times"].items():
                pooled.setdefault(key, []).extend(values)
            lines.append(
                f"| {grid} | {n} | {us(statistics.median(p['times']['unfused/10']))} | "
                f"{us(statistics.median(p['times']['unfused/40']))} | "
                f"{us(statistics.median(p['times']['fused/10']))} | "
                f"{us(statistics.median(p['times']['fused/40']))} | "
                f"{us(p['unfused_per_iteration_s'])} | {us(p['fused_per_iteration_s'])} | "
                f"{p['fused_per_iteration_s'] / p['unfused_per_iteration_s']:.2f} |"
            )
        per = {}
        for form in FORMS:
            low = statistics.median(pooled[f"{form}/10"])
            high = statistics.median(pooled[f"{form}/40"])
            per[form] = (high - low) / (sweeps[f"{form}/40"] - sweeps[f"{form}/10"])
        holds = holds and per["fused"] < per["unfused"]
        lines.append(
            f"| {grid} | pooled | {us(statistics.median(pooled['unfused/10']))} | "
            f"{us(statistics.median(pooled['unfused/40']))} | "
            f"{us(statistics.median(pooled['fused/10']))} | "
            f"{us(statistics.median(pooled['fused/40']))} | {us(per['unfused'])} | "
            f"{us(per['fused'])} | {per['fused'] / per['unfused']:.2f} |"
        )
    return lines, holds


def t7(records: list[dict]) -> tuple[list[str], dict[str, float]]:
    """T7: the class step as the host sees it."""
    lines = [
        "## T7. The class step as the host sees it (prediction (e) on 320x120)",
        "",
        "Each class's step from the last frame under its last interval, the field resident "
        "on the device: the host's wall clock around the CPU core's step (its binding) and "
        "around the device's (the step launched, the wait, the record and status read), "
        "nine rounds of eleven steps each way, the ways' order rotated, after the device was "
        "held busy, in each of three processes. Medians pooled over the processes; the "
        "chunk is 32 steps in place with one wait, per step, beside.",
        "",
        "| Grid | Class | Sweeps | CPU core (us) | Device unfused (us) | Device fused (us) | "
        "CPU / fused | Chunk, fused, per step (us) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scores = {}
    for grid in GRIDS:
        pooled_all: dict[str, list[float]] = {"core": [], "unfused": [], "fused": []}
        n_classes = len(records[0]["grids"][grid]["steps"]["rows"])
        for k in range(n_classes):
            pooled: dict[str, list[float]] = {"core": [], "unfused": [], "fused": []}
            chunks = []
            sweeps = None
            for rec in records:
                row = rec["grids"][grid]["steps"]["rows"][k]
                sweeps = row["sweeps"]
                for way in pooled:
                    pooled[way].extend(row["times"][way])
                    pooled_all[way].extend(row["times"][way])
                chunks.append(row["chunk_per_step_s"]["fused"])
            med = {w: statistics.median(v) for w, v in pooled.items()}
            lines.append(
                f"| {grid} | {k} | {sweeps} | {us(med['core'])} | {us(med['unfused'])} | "
                f"{us(med['fused'])} | {med['core'] / med['fused']:.2f} | "
                f"{us(statistics.median(chunks))} |"
            )
        med = {w: statistics.median(v) for w, v in pooled_all.items()}
        scores[grid] = med["core"] / med["fused"]
        lines.append(
            f"| {grid} | all | | {us(med['core'])} | {us(med['unfused'])} | {us(med['fused'])} "
            f"| {scores[grid]:.2f} | |"
        )
    return lines, scores


def t8() -> list[str]:
    """T8: the CPU core's class step, main's build against the checkout's."""
    lines = [
        "## T8. The CPU core's class step: main's build and the checkout's",
        "",
        "The shared expressions moved 19 of the CPU core's 813 functions' object code (the "
        "QUICK and upwind runs, the conjugate gradients' residual, the vents' pass, "
        "`advective_flux`, `step`, `set_interval`, `book_deposition`, the constructor, and "
        "`march` through the record's new field). The vectorisation report under the "
        "core's flags, counted in loops; the class step on the 320x120 frame, 99 steps "
        "each class, and direction 0's and 1's limited QUICK flux of class 0, 500 calls each, "
        "by main's module and the checkout's (both CUDA off), alternated in six rounds of "
        "separate processes.",
        "",
    ]
    objects = read_json("objects.json")
    lines += [
        "| Object comparison | Value |",
        "|---|---:|",
        f"| functions compared | {objects['functions_compared']} |",
        f"| functions whose code differs | {objects['functions_differ']} |",
        f"| functions only in the checkout (the new accessors and check) | "
        f"{sum(len(v) for v in objects['only_head'].values())} |",
        f"| functions only in main | {sum(len(v) for v in objects['only_base'].values())} |",
        "",
        "| File | main: report lines | main: loops | checkout: report lines | checkout: loops |",
        "|---|---:|---:|---:|---:|",
    ]
    for f in ("scalar", "transport"):
        counts = []
        for which in ("base", "head"):
            text = (RESULTS / "vec" / f"{which}_{f}.txt").read_text(
                encoding="utf-8", errors="replace"
            )
            vec = [x for x in text.splitlines() if "loop vectorized" in x]
            loops = {
                re.match(r"([^:]+:\d+):\d+", x.split("/")[-1]).group(1) for x in vec
            }
            counts += [len(vec), len(loops)]
        lines.append(f"| `{f}.cpp` | " + " | ".join(str(c) for c in counts) + " |")
    lines += [
        "",
        "| Class | Sweeps | main, runs 1 to 6 (ms) | checkout, runs 1 to 6 (ms) | "
        "Checkout / main (medians) |",
        "|---:|---:|---|---|---:|",
    ]
    base = [read_json(f"cpu/base_{n}.json") for n in CPU_RUNS]
    head = [read_json(f"cpu/head_{n}.json") for n in CPU_RUNS]
    for k in range(len(base[0]["rows"])):
        b = [r["rows"][k]["median_s"] for r in base]
        h = [r["rows"][k]["median_s"] for r in head]
        lines.append(
            f"| {k} | {base[0]['rows'][k]['sweeps']} | "
            + ", ".join(ms(x) for x in b)
            + " | "
            + ", ".join(ms(x) for x in h)
            + f" | {statistics.median(h) / statistics.median(b):.3f} |"
        )
    lines += [
        "",
        "| Flux, direction | main, runs 1 to 6 (us) | checkout, runs 1 to 6 (us) | "
        "Checkout / main (medians) |",
        "|---:|---|---|---:|",
    ]
    for d in (0, 1):
        b = [r["flux"][d]["median_s"] for r in base]
        h = [r["flux"][d]["median_s"] for r in head]
        lines.append(
            f"| {d} | "
            + ", ".join(us(x) for x in b)
            + " | "
            + ", ".join(us(x) for x in h)
            + f" | {statistics.median(h) / statistics.median(b):.3f} |"
        )
    same = {r["fields_sha256"] for r in base + head}
    lines += [
        "",
        f"The fields every run returns: {len(same)} distinct digest"
        + ("" if len(same) == 1 else "s")
        + " over the twelve runs (the steps' fields and the fluxes).",
    ]
    return lines


def t9() -> list[str]:
    """T9: the planted defects."""
    plants = read_json("plants.json")
    lines = [
        "## T9. The planted defects",
        "",
        "Each an exact-text edit of `core/cuda/src/transport.cu` in a copy of the tree "
        "(`docs/reports/probe101/plants101.py`), built under -Werror and the "
        "`DeviceTransport.*` tests run; the first seven are the prompt's.",
        "",
        "| Plant | What | Caught | By |",
        "|---|---|---|---|",
    ]
    for p in plants["plants"]:
        by = (
            p["build_error"]
            if p["by"] == "the build"
            else ", ".join(name.replace("DeviceTransport.", "") for name in p["failed"])
        )
        lines.append(
            f"| `{p['name']}` | {p['what']} | {'yes' if p['caught'] else 'NO'} | {by} |"
        )
    return lines


def t10(records: list[dict]) -> list[str]:
    """T10: the machine's state during the timings."""
    lines = [
        "## T10. The machine during the timings",
        "",
        "| Process | Started | Finished | Windows before | Windows after |",
        "|---|---|---|---|---|",
    ]
    for rec in records:
        before = "; ".join(rec["windows_before"])
        after = "; ".join(rec["windows_after"])
        lines.append(
            f"| {rec['run']} | {rec['started']} | {rec['finished']} | {before} | {after} |"
        )
    lines.append("")
    lines.append(f"Device: {records[0]['device']['name']}.")
    return lines


def generate() -> str:
    """The tables' text."""
    records = timing_records()
    l1, passed = t1()
    l2, b = t2()
    l3, c = t3()
    l4 = t4(records)
    l5, _ = t5()
    l6, d_time = t6(records)
    l7, e = t7(records)
    nodes_fewer = all(
        records[0]["grids"][g]["steps"]["nodes"]["fused"]["per_iteration"]
        < records[0]["grids"][g]["steps"]["nodes"]["unfused"]["per_iteration"]
        and records[0]["grids"][g]["steps"]["nodes"]["fused"]["per_iteration_tested"]
        < records[0]["grids"][g]["steps"]["nodes"]["unfused"]["per_iteration_tested"]
        for g in GRIDS
    )
    a = passed["ctest_device"] and passed["parity_device"]
    d = nodes_fewer and d_time
    e_holds = e["320x120"] >= 5.0
    verdict = {True: "HOLDS", False: "FAILS"}
    t0 = [
        "## T0. The predictions scored",
        "",
        "| Prediction | Verdict | Read from |",
        "|---|---|---|",
        f"| (a) every block equals the CPU core's on every planted input | {verdict[a]} | "
        "T1: the `DeviceTransport.*` CTests and the parity module all pass |",
        f"| (b) all 200 captured steps equal the CPU core's | {verdict[b]} | T2 |",
        f"| (c) every step of every chain equals the CPU core's | {verdict[c]} | T3 |",
        f"| (d) fewer nodes and less time per iteration, fused | {verdict[d]} | T4, T6 |",
        f"| (e) on 320x120 the fused step at least five times faster | {verdict[e_holds]} "
        f"| T7: CPU core / device fused = {e['320x120']:.2f} |",
    ]
    parts = [
        "# Prompt 101's tables",
        "",
        "Generated by `docs/reports/probe101/tables101.py` from `results/builder101/`; "
        "`--check` regenerates and compares. Do not edit by hand.",
        "",
        *t0,
        "",
        *l1,
        "",
        *l2,
        "",
        *l3,
        "",
        *l4,
        "",
        *l5,
        "",
        *l6,
        "",
        *l7,
        "",
        *t8(),
        "",
        *t9(),
        "",
        *t10(records),
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    """Write the tables, or check them."""
    wrong = check_commits()
    if wrong:
        print("tables101: records at another commit:", "; ".join(wrong))
        return 1
    text = generate()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8")
        if current != text:
            print("tables101: tables101.md differs from the records")
            return 1
        print("tables101: tables101.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print("tables101: wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
