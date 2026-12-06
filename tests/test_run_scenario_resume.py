"""The scenario runner's resume rules, without a device (prompt 107b; review 107 S4 and S5).

``scripts/run_scenario.py`` runs a ``cuda`` scenario in a child process and, when
the child dies of the device's error 719, starts a fresh one that continues from
the run file's last checkpoint. The rules that decide it need no device: which
error is resumed, how many times, a second death at one place, a death in a run
given ``--flows-from``, a death before the run file holds its configuration, and
the record written to the run file. Here the child is a stand-in that makes the
files a dying child would leave and exits as it would, so that CI runs them;
``tests/test_device_safeguards.py`` runs the same rules on the device, with the
real child, where one is found.
"""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from src import core_backend, device_lock
from src.io_manager import RunFile
from tests.test_device_safeguards import _cuda_scenario
from tests.test_io_manager import FINGERPRINT, _budget, _steady

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_scenario  # noqa: E402 -- scripts/ is not a package; path set above

REAL_RUN = subprocess.run
# The resume record's message of a death, as the child writes it.
MESSAGE = "device_error: march returned 719 (unspecified launch failure)"

pytestmark = pytest.mark.unit


@pytest.fixture
def lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A lock file of the test's own, for this process and its children."""
    path = tmp_path / "device.lock"
    monkeypatch.setenv(device_lock.LOCK_PATH_ENV, str(path))
    monkeypatch.delenv(device_lock.INHERITED_FD_ENV, raising=False)
    monkeypatch.delenv(run_scenario.FAULT_ENV, raising=False)
    return path


class _Call:
    """What the runner's command for a child says."""

    def __init__(self, command: list[str]) -> None:
        def after(flag: str) -> Path | None:
            return Path(command[command.index(flag) + 1]) if flag in command else None

        self.out = after("--out")
        self.restart = after("--restart")
        self.flows_from = after("--flows-from")
        self.death_record = after("--death-record")
        assert self.death_record is not None
        # The run file the child writes or continues.
        self.file = self.out if self.out is not None else self.restart
        assert self.file is not None


Deed = Callable[[_Call], int]


class _Children:
    """The runner's children, replaced: attempt N does the Nth deed and exits as it says."""

    def __init__(self, *deeds: Deed) -> None:
        self.deeds = deeds
        self.calls: list[_Call] = []

    def __call__(
        self, command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess:
        if "--child" not in command:
            return REAL_RUN(command, **kwargs)  # type: ignore[call-overload]
        if len(self.calls) == len(self.deeds):
            pytest.fail(
                f"the runner started child {len(self.calls) + 1}; the script ends "
                f"after {len(self.deeds)}"
            )
        call = _Call(command)
        self.calls.append(call)
        return subprocess.CompletedProcess(
            command, self.deeds[len(self.calls) - 1](call)
        )


def _holds_config(path: Path) -> bool:
    return run_scenario.holds_config(path)


def _write_config(path: Path) -> None:
    RunFile(path).write_config(
        {"case": "resume"}, commit="test", started="t", machine="m", concurrent=0
    )


def _dies(
    place: str,
    *,
    config: bool = True,
    march: int | None = None,
    steady: bool = False,
    flow_stored: bool = False,
    error: int = core_backend.DEVICE_LOST_ERROR,
) -> Deed:
    """A child that leaves what a death at PLACE leaves, writes its record and exits 3.

    CONFIG: the run file holds its configuration (else a stale file does not,
    and a stale checkpoint file lies beside it). MARCH: a march checkpoint at
    that step. STEADY: a steady checkpoint of a flow state, which the file
    does not hold unless FLOW_STORED (the solve ended and stored it).
    """

    def deed(call: _Call) -> int:
        stored = RunFile(call.file)
        if config:
            if not _holds_config(call.file):
                _write_config(call.file)
            if march is not None:
                stored.checkpoint(
                    march,
                    0.5 * march,
                    {0: np.zeros((3, 4))},
                    [_budget(1)],
                    FINGERPRINT,
                )
            if steady:
                stored.write_steady_checkpoint(_steady(False), FINGERPRINT)
            if flow_stored:
                stored.write_flow_state(
                    FINGERPRINT,
                    _steady(False).state,
                    wall_seconds=1.0,
                    stage_seconds={},
                    rule_readings={},
                )
        else:
            with h5py.File(call.file, "w") as stale:
                stale.create_group("transport")
            stored.checkpoint_path.write_bytes(b"stale checkpoint")
        assert call.death_record is not None
        call.death_record.write_text(
            json.dumps({"error": error, "place": place, "message": MESSAGE}) + "\n",
            encoding="utf-8",
        )
        return run_scenario.EXIT_DEVICE_LOST

    return deed


def _finishes(*, fresh: bool = False) -> Deed:
    """A child that ends the run (exit 0); FRESH: it finds no file of an earlier attempt."""

    def deed(call: _Call) -> int:
        if fresh:
            assert not call.file.exists()
            assert not RunFile(call.file).checkpoint_path.exists()
        if not _holds_config(call.file):
            _write_config(call.file)
        return run_scenario.EXIT_DONE

    return deed


def _exits(code: int) -> Deed:
    """A child that exits with CODE and writes no death record."""

    def deed(call: _Call) -> int:
        return code

    return deed


@pytest.fixture
def runner(
    lock_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Callable[..., tuple[int, _Children, str]]:
    """Run a cuda scenario through the runner with the given children; its exit, calls, stderr."""

    def start(
        *deeds: Deed, flows_from: Path | None = None, restart: bool = False
    ) -> tuple[int, _Children, str]:
        children = _Children(*deeds)
        monkeypatch.setattr(run_scenario.subprocess, "run", children)
        arguments = [str(_cuda_scenario(tmp_path)), "--quiet"]
        arguments += ["--restart" if restart else "--out", str(tmp_path / "run.h5")]
        if flows_from is not None:
            arguments += ["--flows-from", str(flows_from)]
        code = run_scenario.main(arguments)
        return code, children, capsys.readouterr().err

    return start


def _records(tmp_path: Path) -> list[dict]:
    return RunFile(tmp_path / "run.h5").read_device_resumes()


def test_a_death_is_resumed_from_the_marchs_checkpoint_and_recorded(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """One death in the march: the next child continues the file, and the run records it.

    Defects caught: the resume started as a new run (``--out``), not from the
    file; the resume's place, step or source not recorded.
    """
    code, children, err = runner(_dies("march step 150", march=150), _finishes())
    assert code == run_scenario.EXIT_DONE
    first, second = children.calls
    assert first.out == tmp_path / "run.h5" and first.restart is None
    assert second.restart == tmp_path / "run.h5" and second.out is None
    assert "resume 1 of 2 from the march's checkpoint at step 150" in err
    assert _records(tmp_path) == [
        {
            "resume": 1,
            "error": core_backend.DEVICE_LOST_ERROR,
            "place": "march step 150",
            "message": MESSAGE,
            "from": "the march's checkpoint at step 150",
            "from_step": 150,
        }
    ]


def test_a_third_death_ends_the_run_after_two_resumes(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """Deaths at three places: two resumes, then the run ends with status 3.

    Defect caught: a third resume (the limit read as three).
    """
    code, children, err = runner(
        _dies("march step 150", march=150),
        _dies("march step 200", march=200),
        _dies("march step 250", march=250),
    )
    assert code == run_scenario.EXIT_DEVICE_LOST
    assert len(children.calls) == 3
    assert "death 3, past the 2 resumes a run makes; the run ends" in err
    assert [r["place"] for r in _records(tmp_path)] == [
        "march step 150",
        "march step 200",
    ]


def test_a_second_death_at_one_place_ends_the_run(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """Two deaths at one step: one resume, then the run ends, the fault likely ours.

    Defect caught: a second death at one place resumed again.
    """
    code, children, err = runner(
        _dies("march step 150", march=150), _dies("march step 150", march=150)
    )
    assert code == run_scenario.EXIT_DEVICE_LOST
    assert len(children.calls) == 2
    assert "a second death at march step 150; the run ends" in err
    assert len(_records(tmp_path)) == 1


def test_a_death_in_the_flow_solve_resumes_from_its_steady_checkpoint(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """A death in a flow solve: the restart continues the solve from its checkpoint.

    The place is the flow solve's outer iteration; the file holds a steady
    checkpoint of a flow state it does not hold, which a restart continues
    (``time_integration._Run.flow_states``). Defect caught: a death in the
    flow solve resumed from the march's start, or placed as a march's.
    """
    code, children, err = runner(_dies("flow outer 2", steady=True), _finishes())
    assert code == run_scenario.EXIT_DONE
    assert children.calls[1].restart == tmp_path / "run.h5"
    assert "resume 1 of 2 from the steady checkpoint of 0123456789ab at outer 2" in err
    records = _records(tmp_path)
    assert len(records) == 1, records
    (record,) = records
    assert record["place"] == "flow outer 2"
    assert record["from"] == "the steady checkpoint of 0123456789ab at outer 2"
    assert record["from_step"] is None


def test_a_death_with_no_checkpoint_resumes_from_the_marchs_start(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """A death before any checkpoint: the restart marches from step 0 on the stored flows."""
    code, _, _ = runner(_dies("march step 1"), _finishes())
    assert code == run_scenario.EXIT_DONE
    records = _records(tmp_path)
    assert len(records) == 1, records
    (record,) = records
    assert record["from"] == "the march's start, on the flow states the file holds"
    assert record["from_step"] == 0


def test_a_death_before_the_file_holds_its_configuration_starts_the_run_again(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """The file and its checkpoint left by the death are removed, the run starts as new.

    The second child is started with ``--out`` and finds neither file. The
    record cannot be written while the file has no configuration, so it is
    written after the child that made one ends. Defects caught: the stale file
    kept (a restart of a file with no configuration), the run not started again,
    the record not written once the file holds a configuration.
    """
    code, children, err = runner(
        _dies("march step 1", config=False), _finishes(fresh=True)
    )
    assert code == run_scenario.EXIT_DONE
    second = children.calls[1]
    assert second.out == tmp_path / "run.h5" and second.restart is None
    assert "from the start, the run file holding no configuration" in err
    records = _records(tmp_path)
    assert len(records) == 1, records
    (record,) = records
    assert record["from"] == "the start, the run file holding no configuration"
    assert record["from_step"] is None


def test_a_death_in_a_run_given_flows_from_ends_it(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """A restart does not read the kept file, so the run is not resumed.

    Defect caught: a run given ``--flows-from`` resumed without the kept flow
    states.
    """
    code, children, err = runner(
        _dies("march step 150", march=150), flows_from=tmp_path / "kept.h5"
    )
    assert code == run_scenario.EXIT_DEVICE_LOST
    assert len(children.calls) == 1
    assert "a run given --flows-from is not resumed; the run ends" in err
    assert _records(tmp_path) == []


def test_any_other_end_of_the_child_is_the_runs_end(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """A child that does not end by 719 ends the run with its own status, unresumed.

    Exit 1 (a flow that did not converge), and exit 3 with no death record (a
    child that was not killed by the device's error): neither is resumed.
    """
    for code in (run_scenario.EXIT_NOT_CONVERGED, run_scenario.EXIT_DEVICE_LOST):
        got, children, err = runner(_exits(code))
        assert got == code and len(children.calls) == 1
        assert "resume" not in err and not (tmp_path / "run.h5").exists()


def test_two_deaths_that_met_no_place_count_as_one_place(
    runner: Callable[..., tuple[int, _Children, str]],
) -> None:
    """A death with no place (``unknown``) repeated is a second death at one place.

    The rule errs towards stopping: an error that no ``mark_place`` marked is
    not told apart from the one before it.
    """
    code, children, err = runner(
        _dies("unknown", march=100), _dies("unknown", march=100)
    )
    assert code == run_scenario.EXIT_DEVICE_LOST and len(children.calls) == 2
    assert "a second death at unknown; the run ends" in err


def test_a_death_in_the_march_after_a_flow_solve_resumes_from_the_marchs_start(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """The steady checkpoint of a stored flow state is not where the restart begins.

    In a run with a checkpoint cadence the first flow solve leaves its steady
    checkpoint in the checkpoint file, and the march after it, which has written
    no checkpoint yet, dies. The restart reads the stored flow state and marches
    from step 0, and the record says so (test 107 S3). Defect caught: the record
    naming the stale steady checkpoint the restart does not use.
    """
    code, _, err = runner(
        _dies("march step 1", steady=True, flow_stored=True), _finishes()
    )
    assert code == run_scenario.EXIT_DONE
    assert f"from {run_scenario.MARCH_START}" in err
    records = _records(tmp_path)
    assert len(records) == 1, records
    (record,) = records
    assert (record["from"], record["from_step"]) == (run_scenario.MARCH_START, 0)


def test_a_later_restart_adds_to_the_resumes_the_file_records(
    runner: Callable[..., tuple[int, _Children, str]], tmp_path: Path
) -> None:
    """A restart of a file that records a resume, dying again, keeps the first and adds one.

    The limit of two resumes is per invocation (the log says ``resume 1 of 2``),
    the record's numbers run on through the file. Defect caught: the earlier
    record overwritten by the later invocation's (test 107 review S7).
    """
    path = tmp_path / "run.h5"
    _write_config(path)
    earlier = {
        "resume": 1,
        "error": core_backend.DEVICE_LOST_ERROR,
        "place": "march step 900",
        "message": MESSAGE,
        "from": "the march's checkpoint at step 800",
        "from_step": 800,
    }
    RunFile(path).write_device_resumes([earlier])
    code, children, err = runner(
        _dies("march step 150", march=150), _finishes(), restart=True
    )
    assert code == run_scenario.EXIT_DONE
    assert children.calls[0].restart == path and children.calls[0].out is None
    assert "resume 1 of 2 from the march's checkpoint at step 150" in err
    records = _records(tmp_path)
    assert len(records) == 2, records
    first, second = records
    assert first == earlier
    assert (second["resume"], second["place"], second["from_step"]) == (
        2,
        "march step 150",
        150,
    )


class TestResumePoint:
    """``resume_point``: where a restart of a run file begins, as the restart reads the file."""

    @pytest.fixture
    def stored(self, tmp_path: Path) -> RunFile:
        file = RunFile(tmp_path / "point.h5")
        _write_config(file.path)
        return file

    def _store_flow(self, stored: RunFile) -> None:
        stored.write_flow_state(
            FINGERPRINT,
            _steady(False).state,
            wall_seconds=1.0,
            stage_seconds={},
            rule_readings={},
        )

    def test_the_marchs_checkpoint_comes_first(self, stored: RunFile) -> None:
        """A march checkpoint is where a restart continues, whatever else the file holds."""
        stored.write_steady_checkpoint(_steady(False), FINGERPRINT)
        stored.checkpoint(300, 1.5, {0: np.zeros((3, 4))}, [_budget(1)], FINGERPRINT)
        assert run_scenario.resume_point(stored.path) == (
            "the march's checkpoint at step 300",
            300,
        )

    def test_a_steady_checkpoint_of_a_state_not_stored_is_continued(
        self, stored: RunFile
    ) -> None:
        """A solve that died is continued from its checkpoint (the step None)."""
        stored.write_steady_checkpoint(_steady(False), FINGERPRINT)
        assert run_scenario.resume_point(stored.path) == (
            "the steady checkpoint of 0123456789ab at outer 2",
            None,
        )

    def test_a_steady_checkpoint_of_a_stored_state_is_not_continued(
        self, stored: RunFile
    ) -> None:
        """The solve it belongs to ended and stored its state: the march starts again."""
        stored.write_steady_checkpoint(_steady(False), FINGERPRINT)
        self._store_flow(stored)
        assert run_scenario.resume_point(stored.path) == (run_scenario.MARCH_START, 0)

    def test_a_file_with_no_checkpoint_marches_from_its_start(
        self, stored: RunFile
    ) -> None:
        """With no checkpoint of either kind the march starts again on the stored states."""
        assert run_scenario.resume_point(stored.path) == (run_scenario.MARCH_START, 0)
        self._store_flow(stored)
        assert run_scenario.resume_point(stored.path) == (run_scenario.MARCH_START, 0)


class _DeviceError(RuntimeError):
    """A stand-in for the core's ``DeviceError``: the number and, when set, the place."""

    def __init__(self, number: int, place: str | None = None) -> None:
        super().__init__(f"device_error: returned {number}")
        self.error = number
        if place is not None:
            setattr(self, core_backend.PLACE_ATTR, place)


def _the_childs_run_fails(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Make ``run_scenario.run`` raise ERROR, the device's errors read by their number."""

    def fail(*args: object, **keys: object) -> None:
        raise error

    monkeypatch.setattr(run_scenario, "run", fail)
    monkeypatch.setattr(
        core_backend, "device_error_number", lambda e: getattr(e, "error", None)
    )


def test_the_child_records_a_719_and_exits_with_the_runners_status(
    lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 719 out of the run: its number, place and message are written, the exit is 3."""
    _the_childs_run_fails(monkeypatch, _DeviceError(719, "march step 150"))
    record = tmp_path / "death.json"
    code = run_scenario.main(
        [
            str(_cuda_scenario(tmp_path)),
            "--out",
            str(tmp_path / "run.h5"),
            "--child",
            "--death-record",
            str(record),
            "--quiet",
        ]
    )
    assert code == run_scenario.EXIT_DEVICE_LOST
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "error": 719,
        "place": "march step 150",
        "message": "device_error: returned 719",
    }
    assert not device_lock.held_here()


def test_a_719_with_no_place_is_recorded_as_unknown(
    lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error that met no ``mark_place`` has the place ``unknown``, which repeats as one."""
    _the_childs_run_fails(monkeypatch, _DeviceError(719))
    record = tmp_path / "death.json"
    args = [str(_cuda_scenario(tmp_path)), "--out", str(tmp_path / "run.h5")]
    run_scenario.main([*args, "--child", "--death-record", str(record), "--quiet"])
    assert json.loads(record.read_text(encoding="utf-8"))["place"] == "unknown"


def test_another_device_error_is_not_recorded_or_resumed(
    lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An illegal address (700) is raised out of the child, with no death record.

    Defect caught: any device error treated as the context's death and resumed.
    """
    _the_childs_run_fails(monkeypatch, _DeviceError(700, "march step 150"))
    record = tmp_path / "death.json"
    with pytest.raises(_DeviceError):
        run_scenario.main(
            [
                str(_cuda_scenario(tmp_path)),
                "--out",
                str(tmp_path / "run.h5"),
                "--child",
                "--death-record",
                str(record),
                "--quiet",
            ]
        )
    assert not record.exists()
    assert not device_lock.held_here()


def test_the_fault_switch_sets_one_fault_per_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CFD_TEST_DEVICE_FAULT`` is read per attempt: a step, an error, or nothing."""
    set_to: list[tuple[int, int]] = []
    monkeypatch.setattr(
        core_backend, "inject_device_fault", lambda s, e: set_to.append((s, e))
    )
    monkeypatch.setenv(run_scenario.FAULT_ENV, "150,,270:700")
    for attempt in range(4):
        monkeypatch.setenv(run_scenario.ATTEMPT_ENV, str(attempt))
        run_scenario.inject_from_switch()
    assert set_to == [(150, 719), (270, 700)]
    monkeypatch.delenv(run_scenario.FAULT_ENV)
    run_scenario.inject_from_switch()
    assert len(set_to) == 2


def test_the_test_only_fault_refuses_what_is_not_a_step_and_an_error() -> None:
    """``inject_device_fault``: a positive int step and an int error, bools and floats refused."""
    try:
        for step in (0, -3, True, 1.5, "7", None):
            with pytest.raises(ValueError, match="step must be a positive int"):
                core_backend.inject_device_fault(step)  # type: ignore[arg-type]
        for error in (True, 719.0, "719", None):
            with pytest.raises(ValueError, match="error must be an int"):
                core_backend.inject_device_fault(5, error)  # type: ignore[arg-type]
        assert core_backend._FAULT == []
        core_backend.inject_device_fault(5, 700)
        assert core_backend._FAULT == [(5, 700)]
    finally:
        core_backend._FAULT.clear()


def test_the_resume_record_needs_a_configuration_to_be_written_to(
    tmp_path: Path,
) -> None:
    """A run file with no ``/config`` refuses to read or write the record."""
    stale = RunFile(tmp_path / "stale.h5")
    with h5py.File(stale.path, "w") as handle:
        handle.create_group("transport")
    with pytest.raises(KeyError, match="holds no /config"):
        stale.write_device_resumes([{"resume": 1}])
    with pytest.raises(KeyError, match="holds no /config"):
        stale.read_device_resumes()
