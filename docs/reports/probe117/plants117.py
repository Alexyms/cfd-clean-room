"""Prompt 117's plants: each defect applied to a scratch copy of HEAD, its tests run.

    python docs/reports/probe117/plants117.py --scratch DIR --group preamble \
        --out docs/reports/probe117/records/plants_preamble.json

``DIR`` is an empty folder outside the checkout. The script archives HEAD into
one tree per plant (and one clean tree per group of test files), changes one
line of one file in a tree, runs the plant's test files there, and records
which tests failed. The checkout is never touched, so a plant cannot be left
behind in it. A plant names the tests it must fail ("must fail"); the record
says whether the new tests that failed are exactly those, and lists every
other test that failed beside them.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKERS = 3  # at most three pytest processes at a time

CONFIG = "src/config.py"
MESH = "src/mesh.py"
TOOL = "scripts/sysml_tool.py"
CONFIG_TESTS = "tests/test_config.py"
MESH_TESTS = "tests/test_mesh.py"
TOOL_TESTS = "tests/test_sysml_tool.py"

UNKNOWN = "tests/test_config.py::TestUnknownKeysInEverySection::test_an_unknown_key_is_refused_naming_it"
SCENARIO_UNKNOWN = (
    "tests/test_config.py::TestUnknownKeysInEverySection::"
    "test_a_scenarios_own_unknown_section_is_refused_once_merged"
)
RECIRCULATION = (
    "tests/test_config.py::TestVents::"
    "test_a_discharge_returns_its_intakes_flow_to_one_part_in_a_billion"
)
CLOSED_BOX = (
    "tests/test_config.py::TestBalanceWithComponentInlets::"
    "test_a_closed_box_balances_to_one_part_in_a_billion"
)
EDGE = (
    "tests/test_mesh.py::TestCellClassification::"
    "test_a_centre_within_one_part_in_a_billion_of_its_width_is_inside"
)
EVENTS = (
    "tests/test_config.py::TestScenarioEvents::"
    "test_two_times_within_one_part_in_a_billion_of_t_end_are_one_instant"
)
PORT_ARM = (
    "tests/test_sysml_tool.py::TestFoundationRules::"
    "test_an_interface_from_a_port_its_provider_lacks_fails"
)
RECEIVER_ARM = (
    "tests/test_sysml_tool.py::TestFoundationRules::"
    "test_a_link_whose_receiver_is_off_the_tool_fails"
)
ROUND_TRIP = "tests/test_io_manager.py::TestConvergenceRecord::test_what_is_written_is_what_is_read"
SHORT = (
    "tests/test_io_manager.py::TestConvergenceRecord::"
    "test_a_record_one_iteration_short_is_refused_writing_and_reading"
)
ON_RECORD = "tests/test_time_integration.py::TestConvergenceOnRecord"
RECORD_IS_OWN = f"{ON_RECORD}::test_the_record_read_back_is_the_solvers_own"
READINGS = f"{ON_RECORD}::test_the_readings_are_the_values_the_rule_stopped_on"
CORE_RECORD = (
    "tests/test_time_integration.py::TestConvergenceOnRecordOnTheCore::"
    "test_the_cpu_cores_record_is_its_own"
)
V04_TESTS = ["tests/test_io_manager.py::TestConvergenceRecord", ON_RECORD]
# The tests this prompt adds or names for a plant: a failure among them is
# scored against "must fail"; any other failure is listed beside it.
WATCHED = (
    UNKNOWN,
    SCENARIO_UNKNOWN,
    RECIRCULATION,
    CLOSED_BOX,
    EDGE,
    EVENTS,
    PORT_ARM,
    RECEIVER_ARM,
    ROUND_TRIP,
    SHORT,
    RECORD_IS_OWN,
    READINGS,
    CORE_RECORD,
)


def cases(test: str, *ids: str) -> list[str]:
    """The nodes of a parametrised test's cases."""
    return [f"{test}[{case}]" for case in ids]


RECIRCULATION_OUTSIDE = cases(
    RECIRCULATION, "outside-intake-above", "outside-intake-below"
)
RECIRCULATION_INSIDE = cases(
    RECIRCULATION, "inside-intake-above", "inside-intake-below"
)
CLOSED_OUTSIDE = cases(CLOSED_BOX, "outside-outflow-above", "outside-outflow-below")
CLOSED_INSIDE = cases(CLOSED_BOX, "inside-outflow-above", "inside-outflow-below")
EDGES = ("x_start", "x_end", "y_start", "y_end")
EDGE_OUTSIDE = cases(EDGE, *(f"outside-{e}" for e in EDGES))
EDGE_INSIDE = cases(EDGE, *(f"inside-{e}" for e in EDGES))

CONSTANT_BALANCE = "\nBALANCE_TOLERANCE = 1.0e-9\n"
RECIRCULATION_LINE = (
    "        if abs(returned - drawn) > BALANCE_TOLERANCE * max(returned, drawn):\n"
)
CLOSED_BOX_LINE = "            if abs(inflow - outflow) > BALANCE_TOLERANCE * max(abs(inflow), outflow):\n"
CONSTANT_EVENTS = "\nEVENT_TIME_RTOL = 1.0e-9\n"
EVENT_PROPERTY = "        return EVENT_TIME_RTOL * self.t_end\n"
EVENT_OVERLAP = "                if overlap > EVENT_TIME_RTOL * self.t_end:\n"
CONSTANT_EDGE = "\nOBSTACLE_EDGE_TOLERANCE: float = 1e-9\n"


def unknown_plant(pid: str, section: str, old: str, line: int, must: list[str]) -> dict:
    """A plant that takes one section's refusal of an unknown key out."""
    return {
        "id": pid,
        "item": "a",
        "file": CONFIG,
        "line": line,
        "what": f"the {section} section's refusal of an unknown key taken out",
        "old": old,
        "new": old.replace("self._reject_unknown_keys(", "(lambda *_: None)("),
        "tests": [CONFIG_TESTS],
        "must_fail": must,
    }


def replaced(pid, item, file, line, what, old, new, tests, must) -> dict:
    """A plant that replaces one line's text."""
    return {
        "id": pid,
        "item": item,
        "file": file,
        "line": line,
        "what": what,
        "old": old,
        "new": new,
        "tests": tests,
        "must_fail": must,
    }


PREAMBLE = [
    replaced(
        "A1",
        "a",
        CONFIG,
        1437,
        "the root's refusal of an unknown section taken out",
        "            if key not in _ROOT_KEYS:\n",
        "            if False:\n",
        [CONFIG_TESTS],
        [*cases(UNKNOWN, "root"), SCENARIO_UNKNOWN],
    ),
    unknown_plant(
        "A2",
        "domain",
        '        self._reject_unknown_keys(domain, _DOMAIN_KEYS, "domain")\n',
        1447,
        cases(UNKNOWN, "domain"),
    ),
    unknown_plant(
        "A3",
        "fluid",
        '        self._reject_unknown_keys(fluid, _FLUID_KEYS, "fluid")\n',
        1475,
        cases(UNKNOWN, "fluid"),
    ),
    unknown_plant(
        "A4",
        "particles",
        '        self._reject_unknown_keys(particles, _PARTICLE_KEYS, "particles")\n',
        1486,
        cases(UNKNOWN, "particles"),
    ),
    unknown_plant(
        "A5",
        "HEPA reference",
        '        self._reject_unknown_keys(hepa_raw, _HEPA_KEYS, "particles.hepa_reference")\n',
        1506,
        cases(UNKNOWN, "hepa_reference"),
    ),
    unknown_plant(
        "A6",
        "obstacle",
        "            self._reject_unknown_keys(obs, _OBSTACLE_KEYS, ctx)\n",
        1888,
        cases(UNKNOWN, "obstacle"),
    ),
    unknown_plant(
        "A7",
        "sensor",
        "            self._reject_unknown_keys(sensor, _SENSOR_KEYS, ctx)\n",
        1939,
        cases(UNKNOWN, "sensor"),
    ),
    replaced(
        "B1",
        "b",
        CONFIG,
        905,
        "BALANCE_TOLERANCE loosened to 2.0e-9",
        CONSTANT_BALANCE,
        "\nBALANCE_TOLERANCE = 2.0e-9\n",
        [CONFIG_TESTS],
        [*RECIRCULATION_OUTSIDE, *CLOSED_OUTSIDE],
    ),
    replaced(
        "B2",
        "b",
        CONFIG,
        905,
        "BALANCE_TOLERANCE tightened to 5.0e-10",
        CONSTANT_BALANCE,
        "\nBALANCE_TOLERANCE = 5.0e-10\n",
        [CONFIG_TESTS],
        [*RECIRCULATION_INSIDE, *CLOSED_INSIDE],
    ),
    replaced(
        "B3",
        "b",
        CONFIG,
        2321,
        "the recirculation check alone reads 2.0e-9",
        RECIRCULATION_LINE,
        RECIRCULATION_LINE.replace("BALANCE_TOLERANCE", "2.0e-9"),
        [CONFIG_TESTS],
        RECIRCULATION_OUTSIDE,
    ),
    replaced(
        "B4",
        "b",
        CONFIG,
        2321,
        "the recirculation check alone reads 5.0e-10",
        RECIRCULATION_LINE,
        RECIRCULATION_LINE.replace("BALANCE_TOLERANCE", "5.0e-10"),
        [CONFIG_TESTS],
        RECIRCULATION_INSIDE,
    ),
    replaced(
        "B5",
        "b",
        CONFIG,
        2449,
        "the closed-box check alone reads 2.0e-9 (116b's test)",
        CLOSED_BOX_LINE,
        CLOSED_BOX_LINE.replace("BALANCE_TOLERANCE", "2.0e-9"),
        [CONFIG_TESTS],
        CLOSED_OUTSIDE,
    ),
    replaced(
        "B6",
        "b",
        CONFIG,
        2449,
        "the closed-box check alone reads 5.0e-10 (116b's test)",
        CLOSED_BOX_LINE,
        CLOSED_BOX_LINE.replace("BALANCE_TOLERANCE", "5.0e-10"),
        [CONFIG_TESTS],
        CLOSED_INSIDE,
    ),
    replaced(
        "B7",
        "b",
        MESH,
        90,
        "OBSTACLE_EDGE_TOLERANCE loosened to 2e-9",
        CONSTANT_EDGE,
        "\nOBSTACLE_EDGE_TOLERANCE: float = 2e-9\n",
        [MESH_TESTS],
        EDGE_OUTSIDE,
    ),
    replaced(
        "B8",
        "b",
        MESH,
        90,
        "OBSTACLE_EDGE_TOLERANCE tightened to 5e-10",
        CONSTANT_EDGE,
        "\nOBSTACLE_EDGE_TOLERANCE: float = 5e-10\n",
        [MESH_TESTS],
        EDGE_INSIDE,
    ),
    replaced(
        "B9",
        "b",
        CONFIG,
        1206,
        "EVENT_TIME_RTOL loosened to 2.0e-9",
        CONSTANT_EVENTS,
        "\nEVENT_TIME_RTOL = 2.0e-9\n",
        [CONFIG_TESTS],
        cases(EVENTS, "outside"),
    ),
    replaced(
        "B10",
        "b",
        CONFIG,
        1206,
        "EVENT_TIME_RTOL tightened to 5.0e-10",
        CONSTANT_EVENTS,
        "\nEVENT_TIME_RTOL = 5.0e-10\n",
        [CONFIG_TESTS],
        cases(EVENTS, "inside"),
    ),
    replaced(
        "B11",
        "b",
        CONFIG,
        669,
        "time_tolerance alone reads 2.0e-9 (times and active)",
        EVENT_PROPERTY,
        EVENT_PROPERTY.replace("EVENT_TIME_RTOL", "2.0e-9"),
        [CONFIG_TESTS],
        cases(EVENTS, "outside"),
    ),
    replaced(
        "B12",
        "b",
        CONFIG,
        669,
        "time_tolerance alone reads 5.0e-10 (times and active)",
        EVENT_PROPERTY,
        EVENT_PROPERTY.replace("EVENT_TIME_RTOL", "5.0e-10"),
        [CONFIG_TESTS],
        cases(EVENTS, "inside"),
    ),
    replaced(
        "B13",
        "b",
        CONFIG,
        2570,
        "the overlap check alone reads 2.0e-9",
        EVENT_OVERLAP,
        EVENT_OVERLAP.replace("EVENT_TIME_RTOL", "2.0e-9"),
        [CONFIG_TESTS],
        cases(EVENTS, "outside"),
    ),
    replaced(
        "B14",
        "b",
        CONFIG,
        2570,
        "the overlap check alone reads 5.0e-10",
        EVENT_OVERLAP,
        EVENT_OVERLAP.replace("EVENT_TIME_RTOL", "5.0e-10"),
        [CONFIG_TESTS],
        cases(EVENTS, "inside"),
    ),
    replaced(
        "D1",
        "d",
        TOOL,
        1937,
        "the unknown-port arm of check_interfaces_carry_items turned off (test 116's P3)",
        "        if port is None or not flows.get(port.definition):\n",
        "        if port is not None and not flows.get(port.definition):\n",
        [TOOL_TESTS],
        [PORT_ARM],
    ),
    replaced(
        "D2",
        "d",
        TOOL,
        2254,
        "the link check reads the provider end only (test 116's P6)",
        "        for end in (link.receiver, link.provider):\n",
        "        for end in (link.provider,):\n",
        [TOOL_TESTS],
        [RECEIVER_ARM],
    ),
]

WRITE_LINE = (
    "        values = np.asarray(getattr(convergence, name), dtype=np.float64)\n"
)
SHORT_WRITE = (
    "        values = np.asarray(getattr(convergence, name), dtype=np.float64)"
    '[: -1 if name == "residual_history" else None]\n'
)
CHECK_LINE = "    if len(convergence.residual_history) != state.outer:\n"
V04 = [
    replaced(
        "V1",
        "REQ-V04",
        "src/io_manager.py",
        2460,
        "the writer stores the residual series one iteration short",
        WRITE_LINE,
        SHORT_WRITE,
        V04_TESTS,
        [*cases(ROUND_TRIP, "False", "True"), RECORD_IS_OWN, READINGS],
    ),
    {
        **replaced(
            "V2",
            "REQ-V04",
            "src/io_manager.py",
            2460,
            "the series one iteration short, and both length checks taken out",
            WRITE_LINE,
            SHORT_WRITE,
            V04_TESTS,
            [*cases(ROUND_TRIP, "False", "True"), SHORT, RECORD_IS_OWN],
        ),
        "extra": [(CHECK_LINE, "    if False:\n")],
    },
    replaced(
        "V3",
        "REQ-V04",
        "src/solver_staggered.py",
        1101,
        "the reference's readings take the estimate of the iteration before the stop",
        "                rule.estimate_history[-1]\n",
        "                rule.estimate_history[-2]\n",
        V04_TESTS,
        [READINGS],
    ),
    replaced(
        "V4",
        "REQ-V04",
        "src/time_integration.py",
        1011,
        "the march writes the state with no convergence record",
        "            convergence=solver.convergence,\n",
        "            convergence=None,\n",
        V04_TESTS,
        [RECORD_IS_OWN, READINGS],
    ),
]

GROUPS = {"preamble": PREAMBLE, "v04": V04}


def make_tree(destination: Path) -> None:
    """Archive HEAD into ``destination``."""
    destination.mkdir(parents=True)
    archive = destination.parent / f"{destination.name}.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "--no-optional-locks", "archive", "HEAD"],
            cwd=ROOT,
            stdout=handle,
            check=True,
        )
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")
    archive.unlink()


def node_of(case: ET.Element) -> str:
    """A JUnit test case as ``tests/file.py::Class::name``."""
    parts = (case.get("classname") or "").split(".")
    cut = next(
        (i + 1 for i, part in enumerate(parts) if part.startswith("test_")), len(parts)
    )
    node = "/".join(parts[:cut]) + ".py"
    for owner in parts[cut:]:
        node += f"::{owner}"
    return f"{node}::{case.get('name')}"


def run_tests(tree: Path, label: str, files: list[str]) -> dict:
    """Run ``files`` in ``tree`` and return what failed."""
    junit = tree.parent / f"{label}.xml"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *files,
            "-q",
            "--tb=no",
            "-p",
            "no:cacheprovider",
            "-W",
            "ignore",
            f"--junitxml={junit}",
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
    )
    failed, total, messages = [], 0, {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        total += 1
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if bad is not None:
            node = node_of(case)
            failed.append(node)
            messages[node] = (bad.get("message") or "").splitlines()[0][:200]
    watched = sorted(f for f in failed if f.split("[")[0] in WATCHED)
    return {
        "exit": process.returncode,
        "tests": total,
        "failed_watched": watched,
        "first_message": messages[watched[0]] if watched else "",
        "others_failed": sorted(f for f in failed if f.split("[")[0] not in WATCHED),
    }


def one(job: tuple[dict, Path]) -> dict:
    """Apply a plant (none for a clean run) to its tree, run its tests, record."""
    plant, tree = job
    record = dict(plant)
    if plant.get("old"):
        target = tree / plant["file"]
        text = target.read_text(encoding="utf-8")
        assert text.count(plant["old"]) == 1, plant["id"]
        head = text[: text.index(plant["old"])]
        first = head.count("\n") + 1 + (1 if plant["old"].startswith("\n") else 0)
        assert first == plant["line"], (plant["id"], first)
        text = text.replace(plant["old"], plant["new"])
        for old, new in plant.get("extra", []):
            assert text.count(old) == 1, (plant["id"], old)
            text = text.replace(old, new)
        target.write_text(text, encoding="utf-8", newline="\n")
    record.pop("old", None)
    record.pop("new", None)
    record["extra"] = [new for _, new in record.pop("extra", [])]
    record.update(run_tests(tree, record["id"], plant["tests"]))
    record["met"] = record["failed_watched"] == sorted(record["must_fail"])
    return record


def main() -> int:
    """Make the trees, run the plants three at a time, write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.scratch.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    plants = GROUPS[arguments.group]
    files = sorted({f for p in plants for f in p["tests"]})
    clean = [
        {
            "id": f"clean-{Path(f).stem}",
            "item": "-",
            "file": "-",
            "line": "-",
            "what": "no plant",
            "tests": [f],
            "must_fail": [],
        }
        for f in files
    ]
    jobs = [(p, arguments.scratch / p["id"]) for p in clean + plants]
    for _, tree in jobs:
        make_tree(tree)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(one, jobs))
    document = {"commit": head, "group": arguments.group, "runs": results}
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "watched failed",
            len(row["failed_watched"]),
            "met",
            row["met"],
            "others",
            len(row["others_failed"]),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
