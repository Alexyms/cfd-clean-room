"""Prompt 99's tables, generated from the records in ``results/builder99/``.

    python docs/reports/probe99/tables99.py           # write tables99.md
    python docs/reports/probe99/tables99.py --check   # refuse a stale table or stale records

The records: ``compare.json`` (``probe99.py compare``), the runs' records under
``runs/``, ``plants_windows.json`` and ``plants_linux.json`` (``plants99.py``),
the suites' JUnit files (``windows.xml``, ``linux.xml``) and CTest's
(``ctest.xml``), and prompt 97b's flips files for the effects of one flipped
stop. ``--check`` regenerates the text and compares it with ``tables99.md``, and
refuses a record of a commit whose files the record was computed by differ from
HEAD's: the probe's and the plants' records by ``COMPUTED_BY``, which must all
name one commit, and the suites' (``suites.commit``, made on the code before the
probe's scripts were committed) by ``SUITES_COMPUTED_BY``, the sources and tests
alone. The rule is checked where git is found (on Windows; under WSL it is
reported as not checked).
"""

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- follows sys.path.insert

RESULTS = ROOT / "results" / "builder99"
RUNS = RESULTS / "runs"
OUT = HERE / "tables99.md"
B97 = ROOT / "results" / "builder97" / "sweeps"
# What the records were computed by: a record of a commit whose files here differ
# from HEAD's is stale.
SUITES_COMPUTED_BY = (
    "src",
    "scripts",
    "core",
    "configs",
    "tests",
    "validation",
    "pyproject.toml",
)
COMPUTED_BY = (
    *SUITES_COMPUTED_BY,
    "docs/reports/probe99/probe99.py",
    "docs/reports/probe99/plants99.py",
)
SCENARIOS = ("clean80", "door80", "dust80", "breach80", "seal80")
SIDES = ("reference", "core", "cuda")
RESTART = "dust80_c1000"


def load(name: str) -> dict:
    """A JSON record of results/builder99/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def e(x: float | None, digits: int = 2) -> str:
    """A number in the tables' exponent form; a dash for none."""
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    return f"{x:.{digits}e}" if x != 0 else "0"


def n(x: int) -> str:
    """An integer with thousands' commas."""
    return f"{x:,}"


def table(head: list[str], rows: list[list[object]]) -> list[str]:
    """A Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def yes(flag: bool) -> str:
    """yes or NO."""
    return "yes" if flag else "NO"


# ---------------------------------------------------------------------------
# The scoring, by the rules committed with the predictions


def score(compare: dict) -> dict[str, tuple[bool, str]]:
    """Each prediction's verdict and the reading it rests on."""
    a = compare["a"]
    records_ok = all(
        sorted(r["only new"]) == sorted(SWEEP_DATASETS) for r in a["records"]
    )
    records_ok = records_ok and all(
        not r["only old"]
        and not r["differing datasets"]
        and not r["differing attributes"]
        for r in a["records"]
    )
    counts_ok = all(b["sweeps"]["equal"] for b in a["backends"])
    b_ok = all(
        r["differing datasets"] == ["config/yaml"]
        and sorted(r["differing attributes"])
        == ["config@device_stages", "config@restart_sha256", "config@sha256"]
        and not r["only new"]
        and not r["only old"]
        and r["configuration"] == ["solver.backend: 'cuda' / 'core'"]
        and r["stages"] == [[], None]
        for r in compare["b"]
    )
    flips = compare["c"]["comparison"]["flips"]
    c_ok = flips is not None and tuple(flips["differ"]) == tuple(compare["c"]["t15"])
    d_ok = all(r["sweeps"]["equal"] for r in compare["d"])
    total = sum(flips["differ"]) if flips else None
    return {
        "a": (
            records_ok and counts_ok,
            f"{len(a['records'])} runs against prompt 96's records: every dataset and "
            f"attribute equal, only the new group added: {yes(records_ok)}; the two "
            f"backends' counts equal on all five scenarios: {yes(counts_ok)} (T2, T3)",
        ),
        "b": (
            b_ok,
            "five cuda runs against the core's: only /config's text (solver.backend), "
            f"its two hashes and its stage list differ: {yes(b_ok)} (T4)",
        ),
        "c": (
            c_ok,
            f"{total if total is None else n(total)} differing class-steps, per class "
            f"{flips['differ'] if flips else None} against T15's "
            f"{compare['c']['t15']} (T5)",
        ),
        "d": (
            d_ok,
            "the restarted run's counts equal the uninterrupted run's on "
            + ", ".join(
                f"{r['side']} {yes(r['sweeps']['equal'])}" for r in compare["d"]
            )
            + " (T8)",
        ),
    }


SWEEP_DATASETS = (
    "transport/sweeps/capped",
    "transport/sweeps/steps",
    "transport/sweeps/sweeps",
)


def t0(compare: dict) -> list[str]:
    """The predictions, scored."""
    scored = score(compare)
    text = {
        "a": "Under reference and core every dataset the run file held before is prompt "
        "96's record bit for bit, and the two backends' sweep counts are equal",
        "b": "Every cuda run is the core run bit for bit but for the backend's name and "
        "the list of stages",
        "c": "The comparator counts 6,068 differing class-steps on the 320x120 pair, the "
        "same per class as prompt 97b",
        "d": "A restarted run's sweep counts are the uninterrupted run's bit for bit",
    }
    rows = [
        [f"({k})", text[k], "HOLDS" if ok else "FAILS", why]
        for k, (ok, why) in scored.items()
    ]
    return [
        "### T0. The predictions, scored by the rules committed with them",
        "",
        *table(["", "prediction", "verdict", "reading"], rows),
    ]


def t1() -> list[str]:
    """Every run of the probe."""
    rows = []
    folders = [*SIDES, *(f"restart_{s}" for s in SIDES), "product"]
    for folder in folders:
        for record in sorted((RUNS / folder).glob("*.json")):
            r = json.loads(record.read_text(encoding="utf-8"))
            rows.append(
                [
                    folder,
                    record.stem,
                    r["exit"],
                    f"{r['wall_seconds']:.1f}",
                    r.get("checkpoint_step", "-"),
                    r["commit"][:12],
                    r["NPY_DISABLE_CPU_FEATURES"],
                ]
            )
    return [
        "### T1. The probe's runs: each through `scripts/run_scenario.py` under WSL2, "
        "one BLAS thread; a restart's record names the checkpoint it continued from",
        "",
        *table(
            [
                "folder",
                "run",
                "exit",
                "wall seconds",
                "restarted from step",
                "commit",
                "NPY_DISABLE_CPU_FEATURES",
            ],
            rows,
        ),
    ]


def t2(compare: dict) -> list[str]:
    """Prediction (a): each run against prompt 96's record."""
    rows = []
    for r in compare["a"]["records"]:
        rows.append(
            [
                r["side"],
                r["name"],
                n(r["datasets"]),
                ", ".join(x.split("/")[-1] for x in r["only new"] if "/" in x) or "-",
                len(r["only old"]),
                len(r["differing datasets"]),
                len(r["differing attributes"]),
                ", ".join(
                    sorted(
                        {a.split("@")[1] for a in r["measured attributes differing"]}
                    )
                )
                or "-",
            ]
        )
    return [
        "### T2. Prediction (a): each run against prompt 96's record of it "
        "(`results/builder96/runs/`, at 5b53c7a), dataset by dataset and attribute "
        "by attribute; the attributes a run measures are left out and named",
        "",
        *table(
            [
                "side",
                "run",
                "datasets",
                "only in the new file (under `/transport/sweeps/`)",
                "only in the record",
                "datasets that differ",
                "attributes that differ",
                "measured attributes left out (they differ)",
            ],
            rows,
        ),
    ]


def t3(compare: dict) -> list[str]:
    """Prediction (a): the two backends' sweep counts."""
    rows = []
    for r in compare["a"]["backends"]:
        s = r["sweeps"]
        flips = r["flips"]
        rows.append(
            [
                r["name"],
                n(s["steps"]),
                s["classes"],
                s["dtype"],
                n(s["sweeps"]),
                f"{s['smallest']} to {s['largest']}",
                s["capped"],
                yes(s["equal"]),
                flips["differ"] if flips else "unknown",
                r["verdict"],
                yes(r["first tier"]),
            ]
        )
    return [
        "### T3. Prediction (a): the reference's sweep counts against the core's on "
        "each 80x30 scenario, and the comparator's reading of the pair",
        "",
        *table(
            [
                "scenario",
                "steps",
                "classes",
                "dtype",
                "sweeps, every class-step",
                "per class-step",
                "capped",
                "counts and flags equal bit for bit",
                "differing steps per class",
                "verdict",
                "first tier",
            ],
            rows,
        ),
    ]


def t4(compare: dict) -> list[str]:
    """Prediction (b): each cuda run against the core's."""
    rows = []
    for r in compare["b"]:
        rows.append(
            [
                r["name"],
                n(r["datasets"]),
                ", ".join(r["differing datasets"]) or "-",
                ", ".join(a.replace("@", " ") for a in r["differing attributes"])
                or "-",
                "; ".join(r["configuration"]) or "-",
                f"{r['stages'][0]} / {r['stages'][1]}",
                len(r["only new"]) + len(r["only old"]),
            ]
        )
    return [
        "### T4. Prediction (b): each 80x30 run under `cuda` against the same run under "
        "`core`, dataset by dataset (measured attributes left out, as in T2)",
        "",
        *table(
            [
                "scenario",
                "datasets",
                "datasets that differ",
                "attributes that differ",
                "configuration keys that differ (cuda / core)",
                "stages on the device (cuda / core)",
                "datasets in one file only",
            ],
            rows,
        ),
    ]


def t5(compare: dict) -> list[str]:
    """Prediction (c): the 320x120 pair's flips per class."""
    c = compare["c"]
    flips = c["comparison"]["flips"]
    rows = []
    for k in range(len(flips["differ"])):
        rows.append(
            [
                k,
                n(flips["steps"]),
                n(flips["differ"][k]),
                n(c["t15"][k]),
                yes(flips["differ"][k] == c["t15"][k]),
                f"{n(flips['more'][k])} / {n(flips['fewer'][k])}",
                flips["largest"][k],
                f"{flips['capped_ref'][k]} / {flips['capped_other'][k]}",
            ]
        )
    total = sum(flips["differ"])
    rows.append(
        ["all", "", n(total), n(sum(c["t15"])), yes(total == sum(c["t15"])), "", "", ""]
    )
    return [
        "### T5. Prediction (c): the comparator's count of differing class-steps on the "
        "320x120 dust release under `core`, as it is against `diffusion_tol` times 0.99, "
        "per class, against prompt 97b's instrument (T15 of `tables97.md`)",
        "",
        *table(
            [
                "class",
                "steps",
                "differing steps",
                "T15",
                "equal",
                "variant more / fewer",
                "largest difference",
                "capped, base / variant",
            ],
            rows,
        ),
        "",
        "The configurations differ in: " + "; ".join(c["configuration"]) + ".",
    ]


def t6(compare: dict) -> list[str]:
    """Beside (c): the core's counts against the instrument's, step by step."""
    rows = []
    for which, r in compare["c"]["instrument"].items():
        rows.append(
            [
                which,
                r["instrument"],
                n(r["steps"]),
                yes(r["same steps"]),
                r["steps whose count differs, per class"],
                yes(r["equal"]),
            ]
        )
    return [
        "### T6. Beside (c): the core's per-step counts on the 320x120 pair against "
        "prompt 97b's instrument's of the reference's runs, step by step and class",
        "",
        *table(
            [
                "run",
                "instrument's record",
                "steps",
                "the same steps",
                "steps whose count differs, per class",
                "equal at every step",
            ],
            rows,
        ),
    ]


def t7(compare: dict) -> list[str]:
    """Beside (c): the 320x120 pair's class fields as the comparator reads them now."""
    items = compare["c"]["comparison"]["items"]
    rows = []
    for item in items:
        if item["criterion"] != "field" or item["name"].startswith(
            compare_runs.FLOW_FIELDS
        ):
            continue
        d = item["detail"]
        per = d.get("per class") or []
        rows.append(
            [
                item["name"],
                e(d["difference"]),
                e(d["spread"]),
                e(d["limit"]),
                d["tier"],
                "-"
                if d["explained by the stops"] is None
                else yes(d["explained by the stops"]),
                "; ".join(
                    f"{r['class']}: {e(r['difference'])} <= {r['differing steps']} x "
                    f"{e(d.get('one flip'))} = {e(r['bound'])}"
                    for r in per
                )
                or "-",
                "pass" if item["passed"] else "FAIL",
            ]
        )
    verdict = compare["c"]["comparison"]["verdict"]
    return [
        "### T7. Beside (c): the 320x120 pair's class fields and sensor channels as the "
        "comparator reads them with the counts (the probe's spread, the limits of record, "
        "320x120's one-flip effect); the flow fields are bitwise",
        "",
        *table(
            [
                "field",
                "difference",
                "spread",
                "limit",
                "tier",
                "explained by the flips",
                "per class above the spread: difference, flips x one flip = bound",
                "item",
            ],
            rows,
        ),
        "",
        f"The pair's verdict: {verdict}.",
    ]


def t8(compare: dict) -> list[str]:
    """Prediction (d): each side's restarted run against its uninterrupted run."""
    rows = []
    for r in compare["d"]:
        s = r["sweeps"]
        rows.append(
            [
                r["side"],
                r["stopped after"],
                r["checkpoint"],
                n(s["steps"]),
                yes(s["equal"]),
                yes(all(r["bitwise"].values())),
                r["verdict"],
            ]
        )
    return [
        "### T8. Prediction (d): the dust release on 80x30 checkpointing every 1,000 "
        "steps, stopped after step 1,500 and restarted, against the uninterrupted run",
        "",
        *table(
            [
                "side",
                "stopped after step",
                "restarted from step",
                "steps counted",
                "sweep counts and flags equal bit for bit",
                "every record bitwise",
                "verdict",
            ],
            rows,
        ),
    ]


def t9() -> list[str]:
    """The planted defects."""
    rows = []
    summaries = []
    for platform in ("windows", "linux"):
        path = RESULTS / f"plants_{platform}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        for p in record["plants"]:
            rows.append(
                [
                    platform,
                    p["name"],
                    p["what"],
                    f"`{p['file']}`",
                    "caught" if p["caught"] else "SURVIVES",
                    p["summary"],
                ]
            )
        u = record["unchanged_tree"]
        summaries.append(f"{platform}: {u['summary']} (exit {u['returncode']})")
    return [
        "### T9. The planted defects, each in a copy of the commit's tree, and the tests "
        "that catch it (`plants99.py`); the first seven are the prompt's list",
        "",
        *table(["platform", "plant", "defect", "file", "result", "pytest"], rows),
        "",
        "The same tests on the unchanged tree: " + "; ".join(summaries) + ".",
    ]


def _junit(path: Path) -> list[object]:
    """tests, failures, errors, skipped of a JUnit file; a dash for one it does not name."""
    root = ElementTree.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    assert suite is not None
    return [suite.get(k) or "-" for k in ("tests", "failures", "errors", "skipped")]


def _skips(path: Path) -> list[list[object]]:
    """Per test module, the skipped tests of a JUnit file and the reasons they give.

    A module skipped whole at collection is a case named for it; any other skip
    is a case of the module its class belongs to.
    """
    root = ElementTree.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    assert suite is not None
    reasons: dict[str, list[str]] = {}
    for case in suite.iter("testcase"):
        skipped = case.find("skipped")
        if skipped is None:
            continue
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        module = (classname or name).split(".")
        module = ".".join(module[:2]) if module[0] == "tests" else name
        reasons.setdefault(module, []).append((skipped.get("message") or "")[:70])
    return [
        [module, len(found), "; ".join(sorted(set(found)))]
        for module, found in sorted(reasons.items())
    ]


def t10() -> list[str]:
    """The suites, and where each one's skipped tests are."""
    rows = []
    skips = []
    for name, label in (
        ("windows.xml", "pytest, Windows (no core)"),
        ("linux.xml", "pytest, WSL2, CFD_CORE_REQUIRED=1, CFD_REQUIRE_CUDA=1"),
        ("ctest.xml", "CTest, CFD_CORE_CUDA=ON, CFD_REQUIRE_CUDA=1"),
    ):
        path = RESULTS / name
        if path.exists():
            rows.append([label, *_junit(path)])
            if name != "ctest.xml":
                skips += [[label, *row] for row in _skips(path)]
    return [
        f"### T10. The suites, at {suites_commit()[:12]} (the code and its tests; "
        "nothing they read changed after it)",
        "",
        *table(["suite", "tests", "failures", "errors", "skipped"], rows),
        "",
        "The skipped tests by module and the reason each gives:",
        "",
        *table(["suite", "module", "skipped", "reason"], skips),
    ]


def t11() -> list[str]:
    """The effects of one flipped stop the comparator carries, with their measurements."""
    rows = []
    for (room, nx, ny), effects in compare_runs.ONE_FLIP.items():
        flips = json.loads((B97 / f"dust_{nx}x{ny}.base.flips.json").read_text("utf-8"))
        keys = {
            compare_runs.CONCENTRATION: "relative",
            compare_runs.POINTWISE: "pointwise",
            compare_runs.LEFTOVER: "leftover_change_over_supply",
        }
        for band, key in keys.items():
            measured = max(
                max(abs(f["more"][key]), abs(f["fewer"][key])) for f in flips
            )
            rows.append(
                [
                    room,
                    f"{nx}x{ny}",
                    band,
                    len(flips),
                    f"{measured:.5e}",
                    e(effects[band]),
                    yes(measured <= effects[band]),
                ]
            )
    return [
        "### T11. `compare_runs.ONE_FLIP`: one flipped stop's largest effect per room and "
        "grid, the larger of one sweep more and one fewer over every flip of prompt 97b's "
        "base runs (`results/builder97/sweeps/dust_<grid>.base.flips.json`), and the "
        "constant carried; the room is the product room's fingerprint",
        "",
        *table(
            [
                "room",
                "grid",
                "field",
                "flips replayed",
                "largest measured",
                "constant",
                "at or above",
            ],
            rows,
        ),
    ]


def generate() -> str:
    """The whole text."""
    compare = load("compare.json")
    parts = [
        "# Prompt 99's tables (generated by `tables99.py` from `results/builder99/`; "
        "do not edit)",
        "",
        f"Records of commit {compare['commit'][:12]}.",
        "",
    ]
    for block in (
        t0(compare),
        t1(),
        t2(compare),
        t3(compare),
        t4(compare),
        t5(compare),
        t6(compare),
        t7(compare),
        t8(compare),
        t9(),
        t10(),
        t11(),
    ):
        parts += [*block, ""]
    return "\n".join(parts)


def commits() -> set[str]:
    """Every commit the probe's and the plants' records name."""
    out = {load("compare.json")["commit"]}
    for record in RUNS.rglob("*.json"):
        out.add(json.loads(record.read_text(encoding="utf-8"))["commit"])
    for platform in ("windows", "linux"):
        path = RESULTS / f"plants_{platform}.json"
        if path.exists():
            out.add(load(path.name)["commit"])
    return out


def suites_commit() -> str:
    """The commit the suites ran on."""
    return (RESULTS / "suites.commit").read_text(encoding="utf-8").strip()


def check() -> int:
    """0 when the table is current and every record is of a current commit."""
    problems = []
    if OUT.read_text(encoding="utf-8").replace("\r\n", "\n") != generate():
        problems.append("tables99.md is not what the records generate")
    named = commits()
    if len(named) != 1:
        problems.append(
            f"the probe's records name {len(named)} commits: {sorted(named)}"
        )
    pairs = [(c, COMPUTED_BY) for c in named] + [(suites_commit(), SUITES_COMPUTED_BY)]
    try:
        for commit, computed_by in pairs:
            done = subprocess.run(
                ["git", "diff", "--quiet", commit, "HEAD", "--", *computed_by],
                cwd=ROOT,
                check=False,
            )
            if done.returncode != 0:
                problems.append(
                    f"a file the records of {commit[:12]} were computed by differs "
                    "from HEAD's"
                )
        rule = "checked"
    except FileNotFoundError:
        rule = "not checked here (no git)"
    print(
        "\n".join(problems)
        if problems
        else f"tables99.md is current; commit rule {rule}"
    )
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        return check()
    OUT.write_text(generate(), encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
