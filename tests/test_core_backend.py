"""The backend switch end to end (prompt 96, ADR-017 E): a scenario run under ``core``.

``solver.backend: core`` has ``time_integration.run`` build ``time_integration.CoreRun``
and every steady solve a ``CoreSolver``. Here a short dust release on 80x30 runs
from rest under each backend: the core's run against the reference's by ADR-017
H's comparator (``scripts/compare_runs.py``); its restart from a checkpoint in the
march against the uninterrupted core run, bit for bit; the monitor on the core's
readings against the monitor on the fields, bit for bit; and the refusals of a
restart on the other backend. A sensor is added at the release's cell, so that
alerts open and close in the run's twelve seconds.

The sweep counts in the run file (prompt 99, ADR-018 I): the core's counts are
the reference's bit for bit on the same run, and a restart's are the uninterrupted
run's. ``solver.backend: cuda`` with no stage on the device (ADR-018 J): its run
is the core's bit for bit in every dataset but the backend's name and the list of
stages; those tests are marked ``cuda``, skip where ``_cfdcore`` finds no device
and fail instead under ``CFD_REQUIRE_CUDA=1``.

Skipped with the other parity modules where ``_cfdcore`` cannot be imported (the
Windows suite), and an error instead with ``CFD_CORE_REQUIRED=1``.
"""

import contextlib
import copy
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import src.time_integration as time_integration
from src import core_backend
from src.boundary_staggered import StaggeredBoundary
from src.config import SimConfig
from src.io_manager import MarchCheckpoint, RunFile
from src.mesh import Mesh
from src.monitor import AlertMonitor
from src.time_integration import Provenance, run
from validation.cases import with_backend
from validation.transport_cases import conservation_keys

if os.environ.get("CFD_CORE_REQUIRED") == "1":
    import _cfdcore  # noqa: F401 -- the import is the requirement
else:
    pytest.importorskip(
        "_cfdcore",
        reason=(
            "the compiled core is not built: "
            "pip install --no-build-isolation ./core under WSL2 (ADR-017 A)"
        ),
    )

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- scripts/ is not a package; path set above

pytestmark = [pytest.mark.parity, pytest.mark.integration]

CONFIGS = ROOT / "configs"
PROVENANCE = Provenance("test", "2026-11-26T00:00:00", "test-machine", 0)
# The march's checkpoint cadence, and the step after which the run is stopped.
CADENCE, STOP_AFTER = 200, 450


def _raw(backend: str) -> dict:
    """The short dust release on 80x30 on BACKEND, a sensor at the release's cell."""
    raw = yaml.safe_load(
        (CONFIGS / "scenario_equipment_dust.yaml").read_text(encoding="utf-8")
    )
    base = yaml.safe_load(
        (CONFIGS / "clean_room_default.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["mass_imbalance_tol"] = (
        conservation_keys()["conservation_limit"] * 1.2 * (0.1 * 0.1) / 60.0
    )
    raw["solver"]["t_end"] = 12.0
    raw["solver"]["checkpoint_interval"] = CADENCE
    raw["solver"]["backend"] = backend
    raw["scenario"]["events"][0]["start"] = 2.0
    raw["scenario"]["events"][0]["duration"] = 4.0
    raw["sensors"] = [*base["sensors"], {"name": "at_release", "x": 3.85, "y": 2.05}]
    return raw


class _StopError(RuntimeError):
    """The crash a restart continues from."""


# Per run, how many steps the monitor took from the fields, from one step's
# readings, and from a chunk's readings (prompt 107).
UPDATES: dict[str, dict[str, int]] = {}


@contextlib.contextmanager
def _counting(name: str) -> Iterator[None]:
    """Count the steps of the monitor's three updates over the calls made inside."""
    counts = UPDATES.setdefault(
        name, {"update": 0, "update_from_readings": 0, "update_from_chunk": 0}
    )
    with pytest.MonkeyPatch.context() as patch:
        for method in counts:
            inner = getattr(AlertMonitor, method)

            def counted(self, *args, _inner=inner, _method=method, **keys):
                rows = len(args[0]) if _method == "update_from_chunk" else 1
                counts[_method] += rows
                return _inner(self, *args, **keys)

            patch.setattr(AlertMonitor, method, counted)
        yield


def _stop_after_checkpoint(patch: pytest.MonkeyPatch, count: int) -> list[int]:
    """Make the run raise ``_StopError`` once it has written COUNT march checkpoints.

    Stopping from the file's write and not from ``on_step`` leaves the march
    stepping in batches, to the next frame or checkpoint, as a run does. Returns
    the steps each checkpoint was written at.
    """
    written: list[int] = []
    inner = RunFile.checkpoint

    def checkpoint(self, step, *args, **keys):
        inner(self, step, *args, **keys)
        written.append(step)
        if len(written) == count:
            raise _StopError

    patch.setattr(RunFile, "checkpoint", checkpoint)
    return written


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The reference's run, the core's, the core's with the monitor on the fields,
    and the core's stopped after STOP_AFTER steps and restarted."""
    out = tmp_path_factory.mktemp("backend")
    paths = {
        name: out / f"{name}.h5" for name in ("ref", "core", "fields", "cut", "batched")
    }
    with _counting("ref"):
        run(SimConfig.from_dict(_raw("reference")), paths["ref"], provenance=PROVENANCE)
    core = SimConfig.from_dict(_raw("core"))
    with _counting("core"):
        run(core, paths["core"], provenance=PROVENANCE)
    with pytest.MonkeyPatch.context() as patch, _counting("fields"):
        patch.setattr(time_integration.CoreRun, "monitor_reads_fields", True)
        run(core, paths["fields"], provenance=PROVENANCE)

    def stop(step: object) -> None:
        if step.step == STOP_AFTER:
            raise _StopError

    with pytest.raises(_StopError):
        run(core, paths["cut"], provenance=PROVENANCE, on_step=stop)
    restarted = run(core, restart=paths["cut"])
    assert restarted.restarted_from == CADENCE * (STOP_AFTER // CADENCE)
    # And a run interrupted with no on_step, so the march steps in batches.
    core_calls: list[int] = []
    inner = core_backend.CoreMarch._stop_of

    def counted(core_, result, rows):
        core_calls.append(rows)
        return inner(core_, result, rows)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core_backend.CoreMarch, "_stop_of", staticmethod(counted))
        written = _stop_after_checkpoint(patch, 2)
        with pytest.raises(_StopError):
            run(core, paths["batched"], provenance=PROVENANCE)
    assert written == [CADENCE, 2 * CADENCE]
    # Four batches reach step 400 (a call to the next frame or checkpoint), not 400.
    assert sum(core_calls) == 2 * CADENCE and len(core_calls) <= 8
    again = run(core, restart=paths["batched"])
    assert again.restarted_from == 2 * CADENCE
    return paths


def test_the_key_builds_the_cores_run_and_solver(tmp_path: Path) -> None:
    """Under ``core``: ``CoreRun`` and ``CoreSolver``, whatever reference is named.

    Defect caught: the factory building the reference under ``core``.
    """
    config = SimConfig.from_dict(_raw("core"))
    state = time_integration._run_state(config, RunFile(tmp_path / "c.h5"), None)
    assert type(state) is time_integration.CoreRun
    assert not time_integration.CoreRun.monitor_reads_fields
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    solver = core_backend.steady_solver(mesh, config, boundary)
    assert type(solver) is core_backend.CoreSolver
    named = core_backend.steady_solver(
        mesh, config, boundary, reference=time_integration.StaggeredSolver
    )
    assert type(named) is core_backend.CoreSolver
    with pytest.raises(NotImplementedError, match="ADR-017 F"):
        solver.solve_transient()


def test_the_core_run_makes_the_references_decisions(runs: dict[str, Path]) -> None:
    """The core's run against the reference's: ADR-017 H's PASS, stops equal.

    Alerts open at the release's sensor, so the alert items compare something.
    """
    comparison = compare_runs.compare(runs["ref"], runs["core"])
    assert comparison.verdict == "PASS", compare_runs.report(comparison)
    stops = [item for item in comparison.items if item.criterion == "stop"]
    assert stops and all(item.detail["apart"] == 0 for item in stops)
    alerts = RunFile(runs["ref"]).read_alerts()
    assert len(alerts.step_on) > 0
    assert RunFile(runs["core"]).read_config().mapping["solver"]["backend"] == "core"


def test_a_restart_under_core_is_the_uninterrupted_run_bit_for_bit(
    runs: dict[str, Path],
) -> None:
    """Stopped after a step in the march, restarted from its checkpoint: bitwise."""
    comparison = compare_runs.compare(runs["core"], runs["cut"])
    assert all(comparison.bitwise.values()), comparison.bitwise
    assert comparison.verdict == "PASS"


def test_the_monitor_on_the_readings_is_the_monitor_on_the_fields(
    runs: dict[str, Path],
) -> None:
    """The two updates on the same run: alerts, latencies and sensor table bitwise.

    Defects caught: the readings taken a step late, or a channel from another
    class, which move an alert or a reading.
    """
    comparison = compare_runs.compare(runs["fields"], runs["core"])
    for name in ("alerts", "latencies", "sensors"):
        assert comparison.bitwise[name], name
    assert all(comparison.bitwise.values()), comparison.bitwise


def test_a_run_file_of_one_backend_is_refused_for_a_restart_on_the_other(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    """A core run restarted under the reference, and a reference run under the core."""
    for source, backend in (("core", "reference"), ("ref", "core")):
        cut = tmp_path / f"{source}.h5"
        cut.write_bytes(runs[source].read_bytes())
        checkpoint = runs[source].with_name(runs[source].stem + ".checkpoint.h5")
        if checkpoint.exists():
            cut.with_name(cut.stem + ".checkpoint.h5").write_bytes(
                checkpoint.read_bytes()
            )
        raw = copy.deepcopy(_raw(backend))
        raw["solver"]["t_end"] = 14.0
        with pytest.raises(ValueError, match=r"solver\.backend differs"):
            run(SimConfig.from_dict(raw), restart=cut)


def test_a_with_backend_copy_runs_on_the_core_and_its_file_names_it(
    tmp_path: Path,
) -> None:
    """A case copied by ``with_backend`` runs on the core and records that it did.

    The march and every flow solve run on the core, the run file's stored
    configuration names the backend, and a restart on the reference, whose
    configuration does not, is refused (test 96 S3).

    Defect caught: the key set on the copy's attribute and not in its mapping,
    which ran on the core but wrote a file that a restart on the reference
    accepted.
    """
    raw = _raw("reference")
    del raw["solver"]["backend"]
    reference = SimConfig.from_dict(raw)
    core = with_backend(reference, "core")
    seen: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        for owner, name in (
            (time_integration.CoreRun, "march"),
            (core_backend.CoreSolver, "solve_steady"),
        ):
            inner = getattr(owner, name)

            def spy(self, *args, _inner=inner, _tag=f"{owner.__name__}.{name}", **kw):
                seen.append(_tag)
                return _inner(self, *args, **kw)

            patch.setattr(owner, name, spy)
        path = tmp_path / "named.h5"
        run(core, path, provenance=PROVENANCE)
    assert "CoreRun.march" in seen and "CoreSolver.solve_steady" in seen
    assert RunFile(path).read_config().mapping["solver"]["backend"] == "core"
    longer = copy.deepcopy(raw)
    longer["solver"]["t_end"] = 14.0
    with pytest.raises(ValueError, match=r"solver\.backend differs"):
        run(SimConfig.from_dict(longer), restart=path)


def test_the_monitor_is_updated_from_the_readings_or_from_the_fields_as_asked(
    runs: dict[str, Path],
) -> None:
    """``monitor_reads_fields`` puts the monitor on the fields; by default it is not.

    The reference updates from the fields every step; the core's batched march
    updates from the readings a chunk at a time (prompt 107), every step once, and
    from the fields once, at step 0; with ``monitor_reads_fields`` set it updates
    from the fields every step and never from the readings. The runs' files are
    equal (``test_the_monitor_on_the_readings_is_the_monitor_on_the_fields``), so
    only this tells the routes apart.

    Defects caught: the flag set and the monitor still on the readings (test 96
    S2), which would compare the readings with themselves; a chunk's step taken
    twice or not at all.
    """
    steps = int(RunFile(runs["core"]).read_sensor_readings().steps[-1])
    assert UPDATES["ref"] == {
        "update": steps + 1,
        "update_from_readings": 0,
        "update_from_chunk": 0,
    }
    assert UPDATES["core"] == {
        "update": 1,
        "update_from_readings": 0,
        "update_from_chunk": steps,
    }
    assert UPDATES["fields"] == {
        "update": steps + 1,
        "update_from_readings": 0,
        "update_from_chunk": 0,
    }


def test_a_restart_from_a_checkpoint_of_the_batched_march_is_the_whole_run(
    runs: dict[str, Path],
) -> None:
    """A batched march stopped after its second checkpoint, restarted: the core run.

    ``test_a_restart_under_core_is_the_uninterrupted_run_bit_for_bit`` stops from
    ``on_step``, which puts the march at one step a call; this one stops from the
    checkpoint's write, in a march of batches (test 96 S7).
    """
    comparison = compare_runs.compare(runs["core"], runs["batched"])
    assert all(comparison.bitwise.values()), comparison.bitwise
    assert comparison.verdict == "PASS"


def test_a_harness_row_on_the_core_has_the_references_verdict() -> None:
    """``run_case`` on each backend: the row names its backend, the outcome is equal.

    VAL-002 on 40x40 under the multigrid-preconditioned method, once on the
    reference and once on the core: the same outer iterations, the same stop and the
    error to the benchmark's digits. The core's row is the one the harness records
    under ``--backend core`` (test 96 S1, review 96 S6).

    Defect caught: the harness building the reference's solver whatever backend it
    is asked for, and recording the other.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import benchmark

    rows = {
        backend: benchmark.run_case("val002_40x40", "staggered-mgcg", 10, 1, backend)
        for backend in ("reference", "core")
    }
    assert [rows[b]["params"]["backend"] for b in rows] == ["reference", "core"]
    reference, core = rows["reference"], rows["core"]
    assert core["work"]["outer_iterations"] == reference["work"]["outer_iterations"]
    assert core["accuracy"]["value"] == pytest.approx(
        reference["accuracy"]["value"], rel=1e-9
    )
    assert core["time"]["wall_seconds"] < reference["time"]["wall_seconds"]


# ---- The sweep counts (prompt 99) ------------------------------------------------


def _same_counts(a: Path, b: Path) -> None:
    """Two run files' sweep counts and cap flags, bit for bit, both written."""
    x, y = RunFile(a).read_sweep_counts(), RunFile(b).read_sweep_counts()
    assert x is not None and y is not None
    assert x.steps.tobytes() == y.steps.tobytes()
    assert x.sweeps.dtype == y.sweeps.dtype == np.int32
    assert x.sweeps.tobytes() == y.sweeps.tobytes()
    assert x.capped.tobytes() == y.capped.tobytes()


def test_the_cores_sweep_counts_are_the_references(runs: dict[str, Path]) -> None:
    """Both backends write the counts, and on the same run they are equal at every step.

    The core's from what ``march(n)`` returns, the reference's from its solver
    after each class step (ADR-018 I). The counts vary, so equal counts are not
    two empty records.

    Defects caught: the core's converged flags written as the cap flags; the
    core's counts of a batch written under the batch's last step.
    """
    _same_counts(runs["ref"], runs["core"])
    counts = RunFile(runs["core"]).read_sweep_counts()
    assert counts is not None
    assert counts.steps.tolist() == list(range(1, int(counts.steps[-1]) + 1))
    assert len(set(counts.sweeps.ravel().tolist())) > 1
    comparison = compare_runs.compare(runs["ref"], runs["core"])
    assert comparison.flips is not None and comparison.flips.total == 0


def test_a_core_restart_carries_the_sweep_counts(runs: dict[str, Path]) -> None:
    """Stopped and restarted, one step a call or in batches: the counts are the whole run's."""
    for name in ("cut", "batched"):
        _same_counts(runs["core"], runs[name])


# A cap of CAP sweeps stops many of the release's solves at it; 0.5 of the supply
# puts REQ-T05's limit out of reach, so the capped solves are read and the run is
# not refused (a cap of 1 refuses it: test_time_integration's breach test).
CAP = 3


@pytest.fixture(scope="module")
def capped_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The release on each backend with ``transport.max_diffusion_iter`` CAP."""
    out = tmp_path_factory.mktemp("capped")
    paths = {}
    for name, backend in (("ref", "reference"), ("core", "core")):
        raw = _raw(backend)
        raw["transport"]["max_diffusion_iter"] = CAP
        raw["transport"]["conservation_limit"] = 0.5
        paths[name] = out / f"{name}.h5"
        run(SimConfig.from_dict(raw), paths[name], provenance=PROVENANCE)
    return paths


def test_a_capped_solve_is_flagged_on_both_backends(
    capped_runs: dict[str, Path],
) -> None:
    """Solves that stop at the cap are flagged, on the reference and the core alike.

    Each file's flags are read on their own (the equality of the two would hold
    for two files that never set the flag), then compared bit for bit. A solve
    that converges at its CAPth sweep holds the count of the cap without the
    flag: the flag is the solve's report, not the count.

    Defects caught: the flag never set, on either backend; written as the
    solve's convergence; read from the count reaching the cap (review 99 B1).
    """
    for name in ("ref", "core"):
        counts = RunFile(capped_runs[name]).read_sweep_counts()
        assert counts is not None, name
        assert counts.capped.any(), name
        assert (counts.sweeps[counts.capped] == CAP).all(), name
        assert (counts.sweeps <= CAP).all(), name
        assert ((counts.sweeps == CAP) & ~counts.capped).any(), name
    _same_counts(capped_runs["ref"], capped_runs["core"])
    comparison = compare_runs.compare(capped_runs["ref"], capped_runs["core"])
    assert comparison.flips is not None and comparison.flips.total == 0
    assert comparison.flips.capped_ref == comparison.flips.capped_other
    assert sum(comparison.flips.capped_ref) > 0


# ---- solver.backend: cuda (prompt 99, ADR-018 J) -----------------------------------


def _need_device() -> None:
    """Skip where ``_cfdcore`` finds no device; fail instead under CFD_REQUIRE_CUDA=1."""
    import _cfdcore

    query = getattr(_cfdcore, "cuda_device", None)
    device = query() if query is not None else {"built": False, "available": False}
    if device["built"] and device["available"]:
        return
    why = (
        "_cfdcore was built without CFD_CORE_CUDA"
        if not device["built"]
        else f"no CUDA device: {device.get('reason', '')}"
    )
    if os.environ.get("CFD_REQUIRE_CUDA") == "1":
        pytest.fail(f"CFD_REQUIRE_CUDA=1 and {why}")
    pytest.skip(why)


# The attributes a run measures and does not compute: a flow state's timings.
TIMINGS = ("wall_seconds",)


def _records(path: Path) -> tuple[dict[str, bytes], dict[str, dict]]:
    """Every dataset's dtype, shape and bytes, and every group's attributes, by path.

    A flow state's ``wall_seconds`` and its ``stage_seconds`` group's attributes
    are left out: they are what the run measured, not what it computed.
    """
    datasets: dict[str, bytes] = {}
    attrs: dict[str, dict] = {}

    def visit(name: str, node: object) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            datasets[name] = repr((node.dtype.str, node.shape)).encode() + (
                value if isinstance(value, bytes) else np.asarray(value).tobytes()
            )
        keep = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in node.attrs.items()
            if k not in TIMINGS and not name.endswith("stage_seconds")
        }
        attrs[name] = keep

    with h5py.File(path, "r") as handle:
        attrs["/"] = dict(handle.attrs)
        handle.visititems(visit)
    return datasets, attrs


@pytest.fixture(scope="module")
def cuda_runs(runs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The short dust release under cuda, whole and stopped and restarted."""
    _need_device()
    out = tmp_path_factory.mktemp("cuda")
    config = SimConfig.from_dict(_raw("cuda"))
    whole = run(config, out / "cuda.h5", provenance=PROVENANCE)

    def stop(step: object) -> None:
        if step.step == STOP_AFTER:
            raise _StopError

    with pytest.raises(_StopError):
        run(config, out / "cut.h5", provenance=PROVENANCE, on_step=stop)
    again = run(config, restart=out / "cut.h5")
    assert again.restarted_from == CADENCE * (STOP_AFTER // CADENCE)
    return {"whole": whole.path, "cut": out / "cut.h5", "core": runs["core"]}


@pytest.mark.cuda
def test_a_cuda_run_is_the_core_run_but_for_its_backend_and_stages(
    cuda_runs: dict,
) -> None:
    """Every dataset and attribute equal but /config's text, its hashes and its stages.

    The text differs in ``solver.backend`` alone; the cuda file names its stages
    on the device, the march (prompt 102) and the flow solve (prompt 105), and
    the core's names none (ADR-018 J). Every other dataset, the sweep counts
    among them, is the core's bit for bit: the march and the flow solve on the
    device are the CPU core's.

    Defects caught: a cuda run built on another path than the core's, or whose
    march differs from the core's by a bit; the stages not recorded.
    """
    cuda, core = _records(cuda_runs["whole"]), _records(cuda_runs["core"])
    assert set(cuda[0]) == set(core[0]) and set(cuda[1]) == set(core[1])
    differ = [name for name in core[0] if cuda[0][name] != core[0][name]]
    assert differ == ["config/yaml"]
    text = {
        side: RunFile(path).read_config().mapping
        for side, path in (("cuda", cuda_runs["whole"]), ("core", cuda_runs["core"]))
    }
    assert text["cuda"]["solver"].pop("backend") == "cuda"
    assert text["core"]["solver"].pop("backend") == "core"
    assert text["cuda"] == text["core"]
    attrs_differ = {
        name: sorted(
            k
            for k in set(cuda[1][name]) | set(core[1][name])
            if cuda[1][name].get(k) != core[1][name].get(k)
        )
        for name in core[1]
    }
    attrs_differ = {k: v for k, v in attrs_differ.items() if v}
    assert attrs_differ == {"config": ["device_stages", "restart_sha256", "sha256"]}
    assert RunFile(cuda_runs["whole"]).read_config().device_stages == (
        "march",
        "flow",
    )
    assert RunFile(cuda_runs["core"]).read_config().device_stages is None


def _door_raw(backend: str) -> dict:
    """The door leak on 80x30 on BACKEND, short: closed, open, then closed again.

    The door opens at 2 s for 2 s and the run ends at 6 s, so its three intervals
    march on two flow states, the first one again after the door closes.
    """
    raw = yaml.safe_load(
        (CONFIGS / "scenario_door_leak.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["mass_imbalance_tol"] = (
        conservation_keys()["conservation_limit"] * 1.2 * (0.1 * 0.1) / 60.0
    )
    raw["solver"]["t_end"] = 6.0
    raw["solver"]["backend"] = backend
    raw["scenario"]["events"][0]["start"] = 2.0
    raw["scenario"]["events"][0]["duration"] = 2.0
    return raw


@pytest.fixture(scope="module")
def door_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The short door leak under core and under cuda, with the flows each interval took."""
    _need_device()
    out = tmp_path_factory.mktemp("door")
    paths: dict[str, Path] = {}
    taken: list[tuple[float, int]] = []
    original = core_backend.set_interval

    def watched(core: object, *args: object) -> None:
        # (boundary, faces, eddy_viscosity, sources, plan, first, flow): the
        # interval's start and the solve handed over for it.
        if len(args) > 6 and args[6] is not None:
            taken.append((args[4].t_start, id(args[6])))
        original(core, *args)

    for backend in ("core", "cuda"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(core_backend, "set_interval", watched)
            paths[backend] = run(
                SimConfig.from_dict(_door_raw(backend)),
                out / f"{backend}.h5",
                provenance=PROVENANCE,
            ).path
    return {**paths, "taken": taken}


@pytest.mark.cuda
def test_a_cuda_run_with_two_flow_states_is_the_core_run(door_runs: dict) -> None:
    """Each interval marches on its own flow state's solve on the device (test 105 B1).

    The door leak's three intervals take two flow states, the closed door's again
    after the door closes; the cuda run hands each interval the device's solve of
    its own state, and the run file is the core run's bit for bit but for its
    configuration's text, its hashes and its stages. Defects caught: every interval
    handed the first state's solve, or the last state's (the march's own checks
    read the host's arrays, which are right, so only the class fields show it).
    """
    cuda, core = _records(door_runs["cuda"]), _records(door_runs["core"])
    assert set(cuda[0]) == set(core[0])
    differ = [name for name in core[0] if cuda[0][name] != core[0][name]]
    assert differ == ["config/yaml"]
    assert len(RunFile(door_runs["core"]).flow_fingerprints()) == 2
    # Three intervals handed over on the device, from two solves, the first
    # solve's again for the third.
    by_start = dict(door_runs["taken"])
    assert len(by_start) == 3
    first, second, third = (by_start[t] for t in sorted(by_start))
    assert first == third != second


@pytest.mark.cuda
def test_a_cuda_restart_carries_its_counts_and_refuses_the_core(
    cuda_runs: dict, tmp_path: Path
) -> None:
    """The restarted cuda run's counts are the whole run's; a restart on core is refused."""
    _same_counts(cuda_runs["whole"], cuda_runs["cut"])
    comparison = compare_runs.compare(cuda_runs["whole"], cuda_runs["cut"])
    assert all(comparison.bitwise.values()), comparison.bitwise
    cut = tmp_path / "again.h5"
    cut.write_bytes(cuda_runs["cut"].read_bytes())
    raw = _raw("core")
    raw["solver"]["t_end"] = 14.0
    with pytest.raises(ValueError, match=r"solver\.backend differs"):
        run(SimConfig.from_dict(raw), restart=cut)


@pytest.mark.cuda
def test_the_cuda_key_builds_the_cores_parts_where_the_device_is_found() -> None:
    """Under cuda the solver is the core's and the march the device's (prompt 102)."""
    _need_device()
    from src.config import check_core_module

    check_core_module("cuda")
    config = SimConfig.from_dict(_raw("cuda"))
    mesh = Mesh(config)
    solver = core_backend.steady_solver(mesh, config, StaggeredBoundary(mesh, config))
    assert type(solver) is core_backend.CoreSolver
    assert (
        core_backend.device_stages(config)
        == core_backend.DEVICE_STAGES
        == ("march", "flow")
    )
    import _cfdcore

    for backend, kind in (("cuda", _cfdcore.DeviceMarch2), ("core", _cfdcore.March2)):
        keyed = SimConfig.from_dict(_raw(backend))
        march = core_backend.core_march(keyed, Mesh(keyed), [(1, 1)], [0.0], None)
        assert type(march) is kind, backend


# ---------------------------------------------------------------------------
# The batched march's last step and hold, and its log (prompt 107b; test 107
# B2 and S4). The march takes a chunk of steps a call; the run's last step and
# the hold are where its frame, its checkpoint and its rows are written, and a
# row-by-row march (``on_step`` given) is the path they are compared with.


def _row_by_row(step: object) -> None:
    """An ``on_step`` that does nothing: the march steps a row at a time."""


class _Lines(logging.Handler):
    """The alert lines a run logs, in order."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if text.startswith("alert:"):
            self.lines.append(text)


def _run_logging(
    config: SimConfig, path: Path, on_step: Callable[[object], None] | None
) -> list[str]:
    """Run CONFIG to PATH and return the alert lines it logged."""
    handler = _Lines()
    logger = logging.getLogger(time_integration.__name__)
    kept = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        run(config, path, provenance=PROVENANCE, on_step=on_step)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(kept)
    return handler.lines


@pytest.fixture(scope="module")
def last_step_runs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The short dust release under ``core`` batched and by row, with the lines each logged."""
    out = tmp_path_factory.mktemp("last_step")
    config = SimConfig.from_dict(_raw("core"))
    lines = {
        name: _run_logging(config, out / f"{name}.h5", on_step)
        for name, on_step in (("batched", None), ("rows", _row_by_row))
    }
    return {"batched": out / "batched.h5", "rows": out / "rows.h5", "lines": lines}


def _the_last_step_checkpoint(path: Path) -> MarchCheckpoint:
    """The checkpoint a run left, for a run whose last step is off its cadence."""
    last = int(RunFile(path).read_sensor_readings().steps[-1])
    checkpoint = RunFile(path).read_checkpoint()
    assert checkpoint.step == last and last % CADENCE != 0
    return checkpoint


def test_the_batched_march_checkpoints_the_runs_last_step_off_its_cadence(
    last_step_runs: dict,
) -> None:
    """The checkpoint at the last step is the row-by-row march's, in every array.

    The run's last step is not a multiple of the cadence, so a checkpoint there is
    the end's alone: step, time, class fields, budgets, the trackers' and the
    monitor's carried state and the plan's start, each equal by bytes. Defect
    caught: no checkpoint at the last step off the cadence, which leaves the
    one at the cadence before it (the plant ``c_checkpoint_not_at_last``).
    """
    batched = _the_last_step_checkpoint(last_step_runs["batched"])
    rows = _the_last_step_checkpoint(last_step_runs["rows"])
    assert (batched.step, batched.t, batched.plan_start) == (
        rows.step,
        rows.t,
        rows.plan_start,
    )
    assert batched.fingerprint == rows.fingerprint
    assert batched.budgets == rows.budgets
    assert batched.fields.keys() == rows.fields.keys()
    for k, field in rows.fields.items():
        assert batched.fields[k].tobytes() == field.tobytes(), k
    assert batched.recovery.keys() == rows.recovery.keys()
    for name, array in rows.recovery.items():
        assert batched.recovery[name].tobytes() == array.tobytes(), name
    differences = compare_runs.file_differences(
        last_step_runs["batched"], last_step_runs["rows"]
    )
    assert differences.equal and not differences.allowed, differences


def test_the_batched_march_logs_the_alerts_it_opens_as_the_row_path_does(
    last_step_runs: dict,
) -> None:
    """The alert lines of the batched run are the row-by-row run's, in order.

    The sensor at the release's cell opens alerts after the first step, which
    the product scenarios do not (their alerts open at step 0), so the lines
    here carry steps above 0. Defect caught: the chunk's opened alerts not
    logged (the plant ``c_alerts_not_logged``), or logged in another order.
    """
    lines = last_step_runs["lines"]
    assert lines["batched"] == lines["rows"]
    steps = [int(line.rsplit("(step ", 1)[1].rstrip(")")) for line in lines["rows"]]
    assert steps and max(steps) > 1


# The clean-out's hold, in seconds, and the checkpoint cadence of its runs. The
# hold ends the march at step 1,944 on 80x30, off the output interval of 100 and
# the cadence of 700, so that the frame and the checkpoint at the hold are the
# end's alone.
HOLD, HOLD_CADENCE = 5.0, 700


def _hold_raw(backend: str) -> dict:
    """The clean-out on 80x30 with ``scenario.hold_time`` on BACKEND."""
    raw = yaml.safe_load(
        (CONFIGS / "scenario_clean_out.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["scenario"]["hold_time"] = HOLD
    raw["solver"]["checkpoint_interval"] = HOLD_CADENCE
    raw["solver"]["backend"] = backend
    return raw


def _held_runs(out: Path, backend: str) -> tuple[Path, Path, SimConfig]:
    """The held clean-out batched and by row on BACKEND: the two files and the config."""
    config = SimConfig.from_dict(_hold_raw(backend))
    batched, rows = out / f"{backend}_batched.h5", out / f"{backend}_rows.h5"
    run(config, batched, provenance=PROVENANCE)
    run(config, rows, provenance=PROVENANCE, on_step=_row_by_row)
    return batched, rows, config


def _the_hold_is_written(path: Path, config: SimConfig) -> None:
    """The run held at HOLD, and wrote its frame, rows and checkpoint at that step."""
    stored = RunFile(path)
    record = stored.read_recovery()
    assert record.held and record.hold_time == HOLD
    step = int(stored.read_frames().steps[-1])
    assert step % config.output_interval != 0 and step % HOLD_CADENCE != 0
    assert stored.read_checkpoint().step == step
    assert int(stored.read_sensor_readings().steps[-1]) == step
    assert int(stored.read_sweep_counts().steps[-1]) == step


def _same_held_runs(batched: Path, rows: Path, config: SimConfig) -> None:
    """Both files hold at the same step, and the batched file is the row-by-row one."""
    _the_hold_is_written(batched, config)
    _the_hold_is_written(rows, config)
    assert RunFile(batched).read_checkpoint().step == (
        RunFile(rows).read_checkpoint().step
    )
    differences = compare_runs.file_differences(batched, rows)
    assert differences.equal and not differences.allowed, differences


def test_a_core_run_that_holds_writes_the_hold_as_the_row_path_does(
    tmp_path: Path,
) -> None:
    """The clean-out's hold, off the output interval: the frame, rows and checkpoint at it.

    The march stops at the hold, the device's own decision, in a call that
    ends there; that call's last step is the run's last whatever the interval
    and the cadence say. The files of the batched march and of the row-by-row
    march are equal by bytes and both hold their frame, their sensor and sweep
    rows and their checkpoint at the hold's step. Defect caught: a chunk that
    ends at the hold not written as the end of the run, which leaves the frame
    and the checkpoint at the step before (the plant ``c_frame_not_at_hold``).
    """
    _same_held_runs(*_held_runs(tmp_path, "core"))


@pytest.mark.cuda
def test_a_cuda_run_that_holds_writes_the_hold_as_the_row_path_does(
    tmp_path: Path,
) -> None:
    """The same under ``cuda``, where the chunk's writes run on the writer's thread."""
    _need_device()
    _same_held_runs(*_held_runs(tmp_path, "cuda"))


def test_a_budget_rows_unset_initial_and_current_are_none() -> None:
    """A NaN ``initial`` or ``current`` in a march's budget row reads as None.

    The core holds a term not yet set as NaN; the reference's budget holds None.
    Defect caught: the NaN handed on as a number, which a budget's sums would
    carry into every later step (review 108 B1, a branch coverage left).
    """
    import _cfdcore

    names = list(_cfdcore.budget_terms)
    row = np.arange(2.0 * len(names), dtype=np.float64).reshape(2, len(names))
    row[0, names.index("initial")] = np.nan
    row[1, names.index("current")] = np.nan
    first, second = core_backend.budgets_of_row(row)
    assert first.initial is None and second.current is None
    assert first.current == row[0, names.index("current")]
    assert second.initial == row[1, names.index("initial")]
