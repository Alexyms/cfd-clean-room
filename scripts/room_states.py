#!/usr/bin/env python
"""Solve the flow of each stated room state, and estimate every release in it (REQ-D09).

Run from the repository root with the project's interpreter:

    python scripts/room_states.py solve --group planned     # the flows, on the device
    python scripts/room_states.py estimate --group planned  # the estimates, on the processor
    python scripts/room_states.py estimate --gate           # the gate's two other rooms

The states are ``configs/decision/room_states.yaml``'s. ``solve`` writes each
state's configuration and runs ``scripts/run_scenario.py`` on it for the shortest
march, since the flow is all that is wanted of the run; that script takes the
device's lock and resumes after the device's error 719. A state whose flow one of
the kept run files already holds (``--kept``) is not solved again. A flow that
its stopping rule did not stop is written to ``unsettled.json`` and the next state
is solved: the state is one the tool gives no answer for.

``estimate`` reads each state's flow, refuses one its stopping rule did not stop,
and writes ``estimate_<state>.h5`` into the same folder: what every recorded point
detects of every release and each release's clean time (``src/quick_estimate.py``).
``--gate`` estimates the room after two failures, and the designed room on a grid
of half the cells each way, the planted defect the gate must catch.

The exit status is 0, or 1 when a state has no settled flow, or the runner's own
where it refused a run or the device was lost.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import quick_estimate as qe  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import (  # noqa: E402 -- follows sys.path.insert
    FlowStateRefusedError,
)
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.scenarios import flow_fingerprint  # noqa: E402 -- follows sys.path.insert

STATES = ROOT / "configs" / "decision" / "room_states.yaml"
OUT = ROOT / "results" / "room_states"
# The release batches' own flows: normal running is the room as designed, every
# machine vent off is the default room.
KEPT = (
    ROOT / "results" / "builder124" / "runs" / "dust_vents.h5",
    ROOT / "results" / "builder121" / "runs" / "dust_320x120.h5",
)
# The room after two failures, the third the gate reads.
FAILED = "failed"
FAILED_BATCH = ROOT / "configs" / "decision" / "release_batch_vents_failed.yaml"
FAILED_RUN = ROOT / "results" / "builder124" / "runs" / "dust_vents_failed.h5"
# The planted defect: the designed room's flow averaged onto cells twice as wide.
COARSE = "coarse"
FORMAT = "room_state_estimate/1"
# The flows that did not settle, and the line the runner says it with
# (time_integration.FlowNotConvergedError).
UNSETTLED_FILE = "unsettled.json"
NOT_SETTLED = re.compile(
    r"flow state (?P<flow>\w+) stopped by (?P<ended>\w+) after (?P<outer>\d+) outer"
)
# The runner's exit status for such a flow (scripts/run_scenario.py).
EXIT_NOT_CONVERGED = 1
# Seconds of march after the flow is solved: the run's product is its flow.
MARCH = 0.1


@dataclass(frozen=True)
class Record:
    """One estimate as it was written, with what it was made under.

    Parameters
    ----------
    estimate : quick_estimate.Estimate
        On every point the release batch of the room as designed records.
    fingerprint : str
        The flow's.
    outer : int
        The flow's outer iterations.
    flow_seconds, matrix_seconds, march_seconds : float
        Wall times: the flow's solve, and the estimate's two parts.
    threads : int
        How many shared the estimate's solves.
    """

    estimate: qe.Estimate
    fingerprint: str
    outer: int
    flow_seconds: float
    matrix_seconds: float
    march_seconds: float
    threads: int


def state_config(spec: qe.StatesSpec, state: qe.RoomState) -> SimConfig:
    """The state's configuration, with the batch's overrides."""
    return SimConfig.from_dict(state_document(spec, state))


def state_document(spec: qe.StatesSpec, state: qe.RoomState) -> dict:
    """The state's configuration as a mapping, for a file or for ``SimConfig``."""
    base = yaml.safe_load(spec.base.read_text(encoding="utf-8"))
    batch = rb.load_spec(spec.batch)
    document = qe.state_mapping(base, state)
    for key, value in batch.overrides.items():
        document[key] = {**document.get(key, {}), **copy.deepcopy(value)}
    return document


def flow_file(config: SimConfig, own: Path, kept: Iterable[Path] = KEPT) -> Path | None:
    """The run file that holds the state's flow: its own, or a kept one; None for neither."""
    fingerprint = flow_fingerprint(config)
    for path in (own, *kept):
        if path.is_file():
            with h5py.File(path, "r") as handle:
                if fingerprint in handle.get("flow", {}):
                    return path
    return None


def read_unsettled(out: Path) -> dict[str, dict]:
    """The states whose flow did not settle, by name: how each ended, after how many iterations."""
    path = out / UNSETTLED_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def note_unsettled(out: Path, name: str, log: Path) -> None:
    """Add a state to the unsettled ones, from the runner's last word on its flow.

    Raises
    ------
    RuntimeError
        If the log does not say that the flow did not settle.
    """
    said = NOT_SETTLED.findall(log.read_text(encoding="utf-8"))
    if not said:
        raise RuntimeError(f"{name} ended without a flow, and {log} does not say why")
    _, ended, outer = said[-1]
    found = read_unsettled(out) | {name: {"ended": ended, "outer": int(outer)}}
    (out / UNSETTLED_FILE).write_text(
        json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def solve(
    spec: qe.StatesSpec,
    states: Iterable[qe.RoomState],
    out: Path,
    kept: Iterable[Path] = KEPT,
) -> int:
    """Solve each state's flow; the exit status."""
    kept = tuple(kept)
    out.mkdir(parents=True, exist_ok=True)
    batch = rb.load_spec(spec.batch)
    setup = rb.setup(batch)
    worst = rb.EXIT_DONE
    for state in states:
        config = state_config(spec, state)
        own = out / f"{state.name}.h5"
        held = flow_file(config, own, kept)
        if held is not None:
            print(f"{state.name}: held in {held}", flush=True)
            continue
        room = out / f"{state.name}.yaml"
        room.write_text(
            yaml.safe_dump(state_document(spec, state), sort_keys=False),
            encoding="utf-8",
        )
        scenario = rb.spot_scenario(batch, setup.spots, 0, MARCH)
        scenario["scenario"]["base"] = str(room.resolve())
        # The release only has to fit the march; nothing is read of it.
        (event,) = scenario["scenario"]["events"]
        event["start"], event["duration"] = 0.0, MARCH
        path = out / f"{state.name}_scenario.yaml"
        path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
        start = time.perf_counter()
        log = out / f"{state.name}.log"
        status = rb.script_runner([str(path), "--out", str(own)], log)
        took = time.perf_counter() - start
        print(f"{state.name}: exit {status} after {took:.1f} s", flush=True)
        if status not in (rb.EXIT_DONE, EXIT_NOT_CONVERGED):
            return status
        if flow_file(config, own, ()) is None:
            note_unsettled(out, state.name, log)
        worst = max(worst, status)
    return worst


def coarsened(flow: qe.SettledFlow, document: dict) -> qe.SettledFlow:
    """A flow averaged onto cells twice as wide and twice as high, with its room.

    The face velocities keep each face's flow and the eddy viscosity is the four
    cells' mean, so what differs is the grid the dust is carried on.
    """
    document = copy.deepcopy(document)
    for key in ("nx", "ny"):
        document["domain"][key] //= 2
    config = SimConfig.from_dict(document)
    u = (flow.u[0::2, ::2] + flow.u[1::2, ::2]) / 2.0
    v = (flow.v[::2, 0::2] + flow.v[::2, 1::2]) / 2.0
    nu_t = (flow.nu_t[0::2] + flow.nu_t[1::2]) / 2.0
    nu_t = (nu_t[:, 0::2] + nu_t[:, 1::2]) / 2.0
    return qe.SettledFlow(config, Mesh(config), u, v, nu_t)


def estimate(
    flow: qe.SettledFlow,
    run: Path,
    spec: qe.StatesSpec,
    setup: rb.BatchSetup,
    places: np.ndarray,
    threads: int,
    path: Path,
) -> Record:
    """Estimate every release in one room and write the record.

    Parameters
    ----------
    flow : quick_estimate.SettledFlow
    run : Path
        The run file the flow was read from, for its outer count and wall time.
    spec : quick_estimate.StatesSpec
    setup : release_batch.BatchSetup
        The designed room's batch: the releases.
    places : np.ndarray
        [points, 2] int, the cells read on the flow's mesh.
    threads : int
    path : Path
        The record's file.
    """
    start = time.perf_counter()
    transport = qe.DustTransport(flow, spec.estimate.central_share)
    built = time.perf_counter()
    made = qe.march(
        transport, qe.release_plan(setup), places, spec.estimate, threads=threads
    )
    done = time.perf_counter()
    fingerprint = flow_fingerprint(flow.config)
    with h5py.File(run, "r") as handle:
        attrs = dict(handle["flow"][fingerprint].attrs)
    partial = path.with_name(path.name + rb.PARTIAL_SUFFIX)
    with h5py.File(partial, "w") as handle:
        handle.attrs.update(
            format=FORMAT,
            batch_sha256=setup.spec.sha256,
            fingerprint=fingerprint,
            outer=int(attrs["outer"]),
            flow_seconds=float(attrs["wall_seconds"]),
            matrix_seconds=built - start,
            march_seconds=done - built,
            threads=threads,
            **vars(spec.estimate),
        )
        handle.create_dataset("detected", data=made.detected, compression="gzip")
        handle["clean"] = made.clean
    partial.replace(path)
    return read(path, spec)


def read(path: Path, spec: qe.StatesSpec) -> Record:
    """Read an estimate's record, refusing one made under other numbers.

    Raises
    ------
    ValueError
        If the file is no estimate, or was made under another batch or march.
    """
    with h5py.File(path, "r") as handle:
        attrs = dict(handle.attrs)
        if attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not an estimate of a room state")
        expected = {
            "batch_sha256": rb.load_spec(spec.batch).sha256,
            **vars(spec.estimate),
        }
        for name, value in expected.items():
            if attrs[name] != value:
                raise ValueError(
                    f"{path} was made under another {name}; estimate it again"
                )
        made = qe.Estimate(
            detected=handle["detected"][()].astype(bool), clean=handle["clean"][()]
        )
    return Record(
        estimate=made,
        fingerprint=str(attrs["fingerprint"]),
        outer=int(attrs["outer"]),
        flow_seconds=float(attrs["flow_seconds"]),
        matrix_seconds=float(attrs["matrix_seconds"]),
        march_seconds=float(attrs["march_seconds"]),
        threads=int(attrs["threads"]),
    )


def record_path(out: Path, name: str) -> Path:
    """Where a state's estimate is written."""
    return out / f"estimate_{name}.h5"


def estimate_states(
    spec: qe.StatesSpec, states: Iterable[qe.RoomState], out: Path, threads: int
) -> int:
    """Estimate each state that has a settled flow; the exit status."""
    setup = rb.setup(rb.load_spec(spec.batch))
    status = rb.EXIT_DONE
    for state in states:
        config = state_config(spec, state)
        run = flow_file(config, out / f"{state.name}.h5")
        try:
            if run is None:
                raise KeyError(f"no run file holds the flow of {state.name}")
            flow = qe.settled_flow(run, config)
        except (KeyError, FlowStateRefusedError) as refusal:
            print(f"{state.name}: no answer: {refusal}", flush=True)
            status = EXIT_NOT_CONVERGED
            continue
        path = record_path(out, state.name)
        made = estimate(flow, run, spec, setup, setup.points.cells, threads, path)
        print(
            f"{state.name}: {made.matrix_seconds + made.march_seconds:.1f} s, {path}",
            flush=True,
        )
    return status


def estimate_gate(
    spec: qe.StatesSpec, out: Path, threads: int, only: str | None
) -> int:
    """Estimate the failed room and the planted coarse grid; the exit status."""
    setup = rb.setup(rb.load_spec(spec.batch))
    cells = setup.points.cells
    if only in (None, FAILED):
        config = rb.room_config(rb.load_spec(FAILED_BATCH))
        flow = qe.settled_flow(FAILED_RUN, config)
        path = record_path(out, FAILED)
        estimate(flow, FAILED_RUN, spec, setup, cells, threads, path)
        print(f"{FAILED}: {path}", flush=True)
    if only in (None, COARSE):
        (normal,) = [s for s in spec.states if s.name == spec.normal]
        run = flow_file(setup.config, out / f"{normal.name}.h5")
        if run is None:
            raise KeyError("no run file holds the designed room's flow")
        flow = qe.settled_flow(run, setup.config)
        coarse = coarsened(flow, state_document(spec, normal))
        path = record_path(out, COARSE)
        estimate(coarse, run, spec, setup, cells // 2, threads, path)
        print(f"{COARSE}: {path}", flush=True)
    return rb.EXIT_DONE


def main(argv: list[str] | None = None) -> int:
    """The command line; the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("solve", "estimate"))
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--group", nargs="+", choices=qe.GROUPS, default=[])
    which.add_argument("--state", nargs="+", default=[], help="states by name")
    which.add_argument(
        "--gate",
        nargs="?",
        const="both",
        choices=("both", FAILED, COARSE),
        help="estimate the gate's other rooms",
    )
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--kept", type=Path, nargs="*", default=KEPT, help="run files of solved flows"
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    spec = qe.load_states(args.states)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.gate:
        if args.what == "solve":
            parser.error("the gate's flows are the release batches' own")
        only = None if args.gate == "both" else args.gate
        return estimate_gate(spec, args.out, args.threads, only)
    known = {s.name: s for s in spec.states}
    unknown = [n for n in args.state if n not in known]
    if unknown:
        parser.error(f"no such state: {', '.join(unknown)}")
    chosen = [known[n] for n in args.state] or [
        s for s in spec.states if s.group in args.group
    ]
    if args.what == "solve":
        return solve(spec, chosen, args.out, args.kept)
    return estimate_states(spec, chosen, args.out, args.threads)


if __name__ == "__main__":
    raise SystemExit(main())
