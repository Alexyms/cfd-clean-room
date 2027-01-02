"""The bench's changes: their rooms, their flows and the quick estimate of each (prompt 128).

    python docs/reports/probe128/bench.py solve CHANGE ...      # the flows, by the compiled core
    python docs/reports/probe128/bench.py estimate CHANGE ...   # the estimates, on the processor
    python docs/reports/probe128/bench.py room                  # writes room_raised_20.yaml

``changes.yaml`` states the changes. The flows are solved as
``scripts/room_states.py`` solves a state's, under the same rule for a flow that
meets the iteration cap, but by the compiled core: its flow states are the
device's to the last bit (``docs/reports/probe108/tables108.md``), and the
device is not needed for them.

The key a run file keeps a flow under reads the openings and not the obstacles
(``scenarios.flow_fingerprint``), so a room with its bench moved has the key of
the room as designed. A change's flow is therefore read from its own run file
alone, never looked for among the kept ones.

The releases are the room as designed's, less those whose box a moved bench
covers, then the lattice's spots that the change frees. An added vent takes no
spot away, although the batch's rule would leave out a box beside it.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import room_states as rs  # noqa: E402 -- follows sys.path

from src import quick_estimate as qe  # noqa: E402 -- follows sys.path
from src import release_batch as rb  # noqa: E402 -- follows sys.path
from src.config import SimConfig  # noqa: E402 -- follows sys.path
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows sys.path

HERE = Path(__file__).resolve().parent
CHANGES = HERE / "changes.yaml"
OUT = ROOT / "results" / "bench_fix"
STATES126 = HERE.parent / "probe126" / "states.json"
BENCH = "hood_bench"
VENT = "floor_vent_behind_bench"
TESTED = "raised_20"
ROOM = HERE / f"room_{TESTED}.yaml"
# The two releases on the raised bench's top, for the batch's two at y 0.9 m.
ON_TOP = ((6.5, 1.1), (7.4, 1.1))
LAYOUTS = ("chosen", "normal")
BACKEND = "core"


@dataclass(frozen=True)
class Change:
    """One change to the room as designed.

    Parameters
    ----------
    name, words : str
        Its key in ``changes.yaml`` and its name in plain words.
    bench : dict of str to float
        The bench's edges that move, metres.
    vent : dict of str to float
        The span of the floor vent added, metres; empty for none.
    """

    name: str
    words: str
    bench: dict[str, float]
    vent: dict[str, float]


def load_changes(path: Path = CHANGES) -> dict[str, Change]:
    """The changes by name, in the file's order.

    Raises
    ------
    ValueError
        If an entry does not change exactly one of the bench and the vent.
    """
    read = yaml.safe_load(path.read_text(encoding="utf-8"))["changes"]
    found = {}
    for name, entry in read.items():
        change = Change(
            name, entry["words"], entry.get("bench", {}), entry.get("vent", {})
        )
        if bool(change.bench) == bool(change.vent):
            raise ValueError(f"{name}: one of the bench and a vent changes")
        found[name] = change
    return found


def room_document(change: Change, spec: qe.StatesSpec) -> dict:
    """The changed room, a configuration file's mapping.

    Raises
    ------
    ValueError
        If the bench is given an edge it does not have.
    """
    document = copy.deepcopy(yaml.safe_load(spec.base.read_text(encoding="utf-8")))
    (bench,) = [o for o in document["obstacles"] if o["name"] == BENCH]
    if unknown := set(change.bench) - set(bench):
        raise ValueError(f"{change.name}: the bench has no {sorted(unknown)}")
    bench.update(change.bench)
    if change.vent:
        document["boundaries"][VENT] = {
            "type": "fixed_flow_outlet",
            "location": "bottom",
            **change.vent,
        }
    return document


def write_room(change: Change, spec: qe.StatesSpec, path: Path) -> None:
    """The changed room as a file, its first lines saying where it came from."""
    head = (
        f"# {spec.base.name} with one change: {change.words}.\n"
        "# Written by docs/reports/probe128/bench.py from changes.yaml; the room's\n"
        "# own file holds the comments and the sources of every other value.\n"
    )
    text = yaml.safe_dump(room_document(change, spec), sort_keys=False)
    path.write_text(head + text, encoding="utf-8", newline="\n")


@dataclass(frozen=True, eq=False)
class Releases:
    """A changed room's releases.

    Parameters
    ----------
    boxes : np.ndarray
        [spots, 4] float64, metres (x0, x1, y0, y1).
    designed : np.ndarray
        [spots] int, each one's index among the room as designed's spots; -1 for
        a spot that room does not have.
    covered : np.ndarray
        The designed room's spots the moved bench covers, by index.
    """

    boxes: np.ndarray
    designed: np.ndarray
    covered: np.ndarray


def covered_spots(boxes: np.ndarray, mesh: Mesh) -> np.ndarray:
    """Which boxes meet a solid cell of a room, [spots] bool."""
    return np.array(
        [(mesh.cell_type[rb.footprint(mesh, tuple(b))] == SOLID).any() for b in boxes]
    )


def releases(change: Change, setup: rb.BatchSetup, config: SimConfig) -> Releases:
    """The releases of a changed room: the designed room's that stand, then the freed ones."""
    mesh = Mesh(config)
    boxes = setup.spots.boxes
    covered = covered_spots(boxes, mesh)
    extra = ON_TOP if change.name == TESTED else ()
    own = rb.release_spots(
        dataclasses.replace(setup.spec, extra_spots=extra), config, mesh
    ).boxes
    have = {tuple(np.round(b, 6)) for b in boxes}
    new = [b for b in own if tuple(np.round(b, 6)) not in have]
    stand = np.flatnonzero(~covered)
    return Releases(
        boxes=np.concatenate([boxes[stand], np.reshape(new, (-1, 4))]),
        designed=np.concatenate([stand, np.full(len(new), -1)]),
        covered=np.flatnonzero(covered),
    )


def layouts() -> dict[str, list[list[float]]]:
    """Prompt 126's planned and normal layouts of four, positions in metres."""
    read = json.loads(STATES126.read_text(encoding="utf-8"))["layouts"]["4"]
    return {name: read[name]["positions"] for name in LAYOUTS}


def layout_cells(mesh: Mesh) -> np.ndarray:
    """[sensors, 2] int, the cell (j, i) of each layout's sensors, one layout after the other.

    Raises
    ------
    ValueError
        If a sensor's cell is solid: the layout could not stand in this room.
    """
    cells = []
    for x, y in [p for layout in layouts().values() for p in layout]:
        i = int(np.searchsorted(mesh.x, x, side="right")) - 1
        j = int(np.searchsorted(mesh.y, y, side="right")) - 1
        if mesh.cell_type[j, i] == SOLID:
            raise ValueError(f"the sensor at ({x}, {y}) is inside a machine")
        cells.append((j, i))
    return np.array(cells)


def solve(changes: Iterable[Change], spec: qe.StatesSpec, out: Path) -> int:
    """Solve each change's flow; 1 when one did not stop by the rule.

    A flow at the iteration cap goes on only as ``spec.continued`` says.

    Raises
    ------
    RuntimeError
        If a run ended without a flow and not at its cap.
    """
    batch = rb.load_spec(spec.batch)
    spots = rb.setup(batch).spots
    worst = rb.EXIT_DONE
    for change in changes:
        room, own = out / f"{change.name}.yaml", out / f"{change.name}.h5"
        write_room(change, spec, room)
        config = SimConfig.from_dict(room_document(change, spec))
        scenario = rb.spot_scenario(batch, spots, 0, rs.MARCH)
        scenario["scenario"]["base"] = str(room.resolve())
        scenario["solver"]["backend"] = BACKEND
        (event,) = scenario["scenario"]["events"]
        event["start"], event["duration"] = 0.0, rs.MARCH
        path = out / f"{change.name}_scenario.yaml"
        path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
        log = out / f"{change.name}.log"
        start = time.perf_counter()
        status = rb.script_runner([str(path), "--out", str(own)], log)
        if rs.flow_file(config, own, ()) is None:
            reached = rs.capped_solve(own, config)
            if reached is None:
                raise RuntimeError(f"{change.name} ended without a flow: see {log}")
            fall = qe.residual_fall(reached.residual_history, spec.continued.over)
            print(f"{change.name}: at the cap, residual down {fall:.1f} times")
            if fall >= spec.continued.fall:
                scenario["solver"]["max_simple_iter"] = spec.continued.to
                path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
                status = rb.script_runner([str(path), "--restart", str(own)], log)
        settled = rs.flow_file(config, own, ()) is not None
        took = time.perf_counter() - start
        print(
            f"{change.name}: exit {status}, settled {settled}, {took:.0f} s", flush=True
        )
        worst = worst if settled else rs.EXIT_NOT_CONVERGED
    return worst


def estimate(
    changes: Iterable[Change], spec: qe.StatesSpec, out: Path, threads: int
) -> None:
    """Estimate every release of each changed room, and write ``estimate_<change>.h5``."""
    setup = rb.setup(rb.load_spec(spec.batch))
    plan = qe.release_plan(setup)
    for change in changes:
        config = SimConfig.from_dict(room_document(change, spec))
        run = out / f"{change.name}.h5"
        flow = qe.settled_flow(run, config)
        made = releases(change, setup, config)
        start = time.perf_counter()
        found = qe.march(
            qe.DustTransport(flow, spec.estimate.central_share),
            dataclasses.replace(plan, boxes=made.boxes),
            layout_cells(flow.mesh),
            spec.estimate,
            threads=threads,
        )
        with h5py.File(run, "r") as handle:
            (held,) = handle["flow"].values()
            attrs = {
                "outer": int(held.attrs["outer"]),
                "stop_reason": str(held.attrs["stop_reason"]),
            }
        with h5py.File(out / f"estimate_{change.name}.h5", "w") as handle:
            handle.attrs.update(
                change=change.name,
                batch_sha256=setup.spec.sha256,
                room=json.dumps(room_document(change, spec)),
                **attrs,
                **vars(spec.estimate),
            )
            handle["boxes"], handle["designed"] = made.boxes, made.designed
            handle["covered"] = made.covered
            handle["detected"], handle["clean"] = found.detected, found.clean
        never, late = np.isinf(found.clean), found.clean > 120.0
        print(
            f"{change.name}: {len(made.boxes)} spots, {never.sum()} never clean, "
            f"{late.sum()} over 120 s, {time.perf_counter() - start:.0f} s",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    """The command line; the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("solve", "estimate", "room"))
    parser.add_argument("change", nargs="*", help="by name; all when none is given")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    spec = qe.load_states(rs.STATES)
    known = load_changes()
    if unknown := [n for n in args.change if n not in known]:
        parser.error(f"no such change: {', '.join(unknown)}")
    changes = [known[n] for n in args.change or known]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "room":
        write_room(known[TESTED], spec, ROOM)
        return 0
    if args.what == "solve":
        return solve(changes, spec, args.out)
    estimate(changes, spec, args.out, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
