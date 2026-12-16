"""Prompt 114's 80x30 trial batch of the adapted room, the page's data until the product exists.

Usage, from the repository root with the project's interpreter (the CPU's
reference backend; no device):

    python docs/reports/probe114/trial114.py run       # the flow, the spots, the batch file
    python docs/reports/probe114/trial114.py data      # both rooms' page data

``run`` writes the trial's batch configuration beside this file
(``trial_adapted_80x30.yaml``: the adapted room's batch on 80x30 under the
reference backend, a 0.5 m lattice and its two extra spots, runs to 30 s with
a 5 s hold, the release 1 s after a run's start for 2 s), solves the flow on
80x30, runs every spot and writes the batch file to
``results/builder114/trial/records.h5``. The trial is not the product's answer:
80x30's cells are four times wider, and 30 s is a third of one air change.

``data`` writes the page's data for both rooms into
``site/decision_tools/data/``: the purpose-built room from the product
records (``results/decision/release_records.h5``), the adapted room from this
trial, under a page configuration that names the trial's batch for the
adapted room (``trial_page.yaml``, beside this file). Each file's SHA-256 is
written beside it.
"""

import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- follows sys.path.insert

from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert

CONFIGS = ROOT / "configs"
SPEC = HERE / "trial_adapted_80x30.yaml"
SCENARIO = HERE / "trial_adapted_scenario.yaml"
PAGE = HERE / "trial_page.yaml"
WORK = ROOT / "results" / "builder114" / "trial"
RECORDS = WORK / "records.h5"
PRODUCT = ROOT / "results" / "decision" / "release_records.h5"
COARSE = {"nx": 80, "ny": 30}
# ADR-011 G's imbalance tolerance on 80x30, as the tests state it.
COARSE_MASS_IMBALANCE_TOL = 1.0e-4 * 1.2 * (0.1 * 0.1) / 60.0


def write_specs() -> None:
    scenario = yaml.safe_load(
        (CONFIGS / "scenario_equipment_dust_adapted.yaml").read_text(encoding="utf-8")
    )
    scenario["scenario"]["base"] = "../../../configs/clean_room_adapted.yaml"
    (event,) = scenario["scenario"]["events"]
    event["start"], event["duration"] = 1.0, 2.0
    SCENARIO.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
    document = yaml.safe_load(
        (CONFIGS / "decision" / "release_batch_adapted.yaml").read_text(
            encoding="utf-8"
        )
    )
    batch = document["batch"]
    batch["base"] = "../../../configs/clean_room_adapted.yaml"
    batch["scenario"] = SCENARIO.name
    batch["backend"] = "reference"
    batch["spacing"] = 0.5
    batch["run"].update(
        {
            "first_end": 30.0,
            "extension": 30.0,
            "cap": 30.0,
            "hold": 5.0,
            "output_interval": 5,
        }
    )
    batch["overrides"] = {
        "domain": dict(COARSE),
        "solver": {"mass_imbalance_tol": COARSE_MASS_IMBALANCE_TOL},
    }
    SPEC.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    page = yaml.safe_load(
        (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
    )
    for room in page["page"]["rooms"]:
        if room["name"] == "adapted":
            room["batch"] = SPEC.name
        else:
            room["batch"] = "../../../configs/decision/" + room["batch"]
    PAGE.write_text(yaml.safe_dump(page, sort_keys=False), encoding="utf-8")


def run() -> int:
    write_specs()
    spec = rb.load_spec(SPEC)
    done = rb.setup(spec)
    WORK.mkdir(parents=True, exist_ok=True)
    flow_yaml = WORK / "flow.yaml"
    flow_yaml.write_text(
        yaml.safe_dump(rb.spot_scenario(spec, done.spots, 0, spec.first_end)),
        encoding="utf-8",
    )
    flow = WORK / "flow.h5"
    started = time.perf_counter()
    if not flow.is_file():
        status = rb.script_runner(
            [str(flow_yaml), "--out", str(flow), "--quiet"], WORK / "flow.log"
        )
        if status != 0:
            print("the trial's flow did not finish:", status)
            return 1
    print(f"{len(done.spots.names)} spots", flush=True)
    space = rb.Workspace(WORK / "batch")
    rb.run_batch(done, flow, space, after_record=lambda name: print(name, flush=True))
    rb.write_batch(done, space, RECORDS, "trial114")
    print(f"wrote {RECORDS} in {time.perf_counter() - started:.0f} s")
    return 0


def data() -> int:
    spec = page_data.load_page_spec(PAGE)
    out = ROOT / "site" / "decision_tools" / "data"
    for room, records in (("purpose_built", PRODUCT), ("adapted", RECORDS)):
        meta, blob = page_data.build(records, spec, room)
        content = page_data.render(meta, blob)
        digest = page_data.write(out, content, room)
        print(f"{room}: {len(content) / 1e6:.2f} MB, sha256 {digest}")
    return 0


def main(argv: list[str]) -> int:
    stages = {"run": run, "data": data}
    if len(argv) != 1 or argv[0] not in stages:
        print(__doc__)
        return 2
    return stages[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
