"""The shared device's safeguards (prompt 107; Alex, 2026-12-05): the lock and the resume.

A ``cuda`` run takes an exclusive file lock before it opens the device
(``src/device_lock.py``); the scenario runner and the validation harness take
it, and a second run waits for it. The lock is the operating system's lock on an
open file, released when its holder ends, however it ends. These tests use a
lock file of their own (``CFD_DEVICE_LOCK``), so that they never wait for a run
of record nor hold one up; the suites themselves take no lock (CLAUDE.md's rule
covers them).

The runner runs a ``cuda`` scenario in a child process and, when the child dies
with the device's error 719, resumes it from the last checkpoint, at most twice;
a second death at one place, or a third death, ends the run, and no other error
is resumed. The deaths are injected by the runner's test-only switch
(``CFD_TEST_DEVICE_FAULT``); those tests need the device, are marked ``cuda``,
skip where it is not found and fail instead under ``CFD_REQUIRE_CUDA=1``.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from src import core_backend, device_lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark  # noqa: E402 -- scripts/ is not a package; path set above
import compare_runs  # noqa: E402 -- scripts/ is not a package; path set above
import run_scenario  # noqa: E402 -- scripts/ is not a package; path set above

CONFIGS = ROOT / "configs"
# A process that takes the lock, says so, and holds it until a file appears (or
# for good, where none is named).
HOLDER = """
import sys, time
from pathlib import Path
sys.path.insert(0, {root!r})
from src.device_lock import DeviceLock
lock = DeviceLock(say=lambda text: print(text, flush=True))
lock.acquire()
print("held", time.time(), flush=True)
release = Path(sys.argv[1]) if len(sys.argv) > 1 else None
while release is None or not release.exists():
    time.sleep(0.05)
lock.release()
print("released", time.time(), flush=True)
"""


@pytest.fixture
def lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A lock file of the test's own, for this process and its children."""
    path = tmp_path / "device.lock"
    monkeypatch.setenv(device_lock.LOCK_PATH_ENV, str(path))
    monkeypatch.delenv(device_lock.INHERITED_FD_ENV, raising=False)
    return path


def _holder(*args: str) -> subprocess.Popen:
    """A process running HOLDER, its output piped."""
    return subprocess.Popen(
        [sys.executable, "-u", "-c", HOLDER.format(root=str(ROOT)), *args],
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )


def _line(proc: subprocess.Popen, starts: str) -> str:
    """The next line of PROC's output that starts with STARTS (it must come)."""
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith(starts):
            return line
    raise AssertionError(f"no line starting {starts!r}")


@pytest.mark.unit
class TestTheLock:
    """``DeviceLock``: one holder at a time, the rest waiting and saying so."""

    def test_a_second_process_waits_for_the_lock_then_runs(
        self, lock_file: Path, tmp_path: Path
    ) -> None:
        """The second holder waits, says so, and takes the lock when the first lets go.

        Defect caught: a lock that does not exclude (the second takes it at once),
        or a wait that is not said.
        """
        release = tmp_path / "release_first"
        first = _holder(str(release))
        _line(first, "held")
        second = _holder(str(tmp_path / "release_second"))
        assert "waiting for the device" in _line(second, "device lock:")
        time.sleep(1.5)
        assert second.poll() is None
        release.touch()
        released = float(_line(first, "released").split()[1])
        assert "taken after waiting" in _line(second, "device lock:")
        held = float(_line(second, "held").split()[1])
        assert held >= released
        (tmp_path / "release_second").touch()
        assert first.wait(30) == 0 and second.wait(30) == 0

    def test_a_lock_is_freed_when_its_holder_is_killed(
        self, lock_file: Path, tmp_path: Path
    ) -> None:
        """A holder killed while holding the lock leaves it free: the next takes it.

        Defect caught: a lock that outlives its process (a file's presence, say),
        which a run killed by the device would leave held for good.
        """
        first = _holder()
        _line(first, "held")
        first.kill()
        first.wait(30)
        lock = device_lock.DeviceLock(path=lock_file, say=lambda _: None)
        started = time.monotonic()
        lock.acquire()
        assert lock.held and time.monotonic() - started < 5.0
        lock.release()
        assert not lock.held

    def test_a_lock_handed_to_a_child_is_held_through_its_file(
        self, lock_file: Path
    ) -> None:
        """The runner's child holds the lock through the inherited file and takes none.

        Defect caught: a child that takes a lock of its own, which waits for its
        parent's for good.
        """
        if sys.platform == "win32":
            pytest.skip("the runner's child inherits the lock's file on Linux only")
        lock = device_lock.DeviceLock(say=lambda _: None)
        lock.acquire()
        script = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r});"
            "from src import device_lock;"
            "print(device_lock.hold_for_device() is None, device_lock.held_here())"
        )
        env = {**os.environ, device_lock.INHERITED_FD_ENV: str(lock.fileno())}
        done = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            pass_fds=(lock.fileno(),),
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        assert done.stdout.split() == ["True", "True"]
        lock.release()


def _cuda_scenario(tmp_path: Path, cadence: int | None = None) -> Path:
    """The 80x30 door leak, short, under cuda, with a checkpoint every CADENCE steps."""
    raw = yaml.safe_load(
        (CONFIGS / "scenario_door_leak.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["t_end"] = 6.0
    raw["solver"]["backend"] = "cuda"
    if cadence is not None:
        raw["solver"]["checkpoint_interval"] = cadence
    raw["scenario"]["events"][0]["start"] = 2.0
    raw["scenario"]["events"][0]["duration"] = 2.0
    path = tmp_path / f"door_cuda_{cadence}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.unit
class TestTheOrder:
    """The lock is taken before the device is opened, by the runner and the harness."""

    def test_the_runners_child_takes_the_lock_before_the_device(
        self, lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first thing of a run that opens the device finds the lock held.

        ``core_backend.require_core`` is where a run first reaches the device (the
        device's query, ADR-018 J); here it records whether the lock is held, and
        stops the run. Defect caught: the lock taken after the device is opened.
        """
        seen: list[bool] = []

        def query(config: object) -> None:
            seen.append(device_lock.held_here())
            raise ValueError("stopped at the device's query")

        monkeypatch.setattr(core_backend, "require_core", query)
        code = run_scenario.main(
            [
                str(_cuda_scenario(tmp_path)),
                "--out",
                str(tmp_path / "run.h5"),
                "--child",
                "--quiet",
            ]
        )
        assert code == run_scenario.EXIT_REFUSED
        assert seen == [True]
        assert not device_lock.held_here()

    def test_the_runner_holds_the_lock_and_hands_it_to_its_child(
        self, lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cuda run's runner takes the lock, then starts the child with its file.

        The child is replaced by a stand-in that records what it was handed.
        Defect caught: a child started before the lock is taken, or not handed it.
        """
        handed: list[tuple] = []

        def child(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            env = kwargs["env"]
            assert isinstance(env, dict)
            handed.append(
                (
                    device_lock.held_here(),
                    env.get(device_lock.INHERITED_FD_ENV),
                    kwargs.get("pass_fds"),
                    "--child" in command,
                )
            )
            return subprocess.CompletedProcess(command, 0)

        monkeypatch.setattr(run_scenario.subprocess, "run", child)
        code = run_scenario.main(
            [str(_cuda_scenario(tmp_path)), "--out", str(tmp_path / "run.h5")]
        )
        assert code == run_scenario.EXIT_DONE
        ((held, fd, fds, is_child),) = handed
        assert held and is_child and fds == (int(fd),)
        assert not device_lock.held_here()

    def test_the_harness_takes_the_lock_before_its_cases(
        self, lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``scripts/benchmark.py --backend cuda`` holds the lock through its cases.

        Defect caught: the cases run (and the device opened) before the lock, or
        the lock kept after the harness ends.
        """
        seen: list[bool] = []
        monkeypatch.setattr(
            benchmark, "_run_cases", lambda args: seen.append(device_lock.held_here())
        )
        for backend, held in (("cuda", True), ("core", False)):
            assert (
                benchmark.main(
                    [
                        "--backend",
                        backend,
                        "--cases",
                        "val002_20x20",
                        "--results",
                        str(tmp_path / "rows.jsonl"),
                    ]
                )
                == 0
            )
            assert seen.pop() is held
            assert not device_lock.held_here()


# ---- The resume after the device's error 719 (needs the device) ----------------


def _need_device() -> None:
    """Skip where ``_cfdcore`` finds no device; fail instead under CFD_REQUIRE_CUDA=1."""
    try:
        import _cfdcore
    except ImportError:
        _cfdcore = None
    query = getattr(_cfdcore, "cuda_device", None)
    device = query() if query is not None else {"built": False, "available": False}
    if device["built"] and device["available"]:
        return
    why = "no CUDA device, or _cfdcore built without CFD_CORE_CUDA"
    if os.environ.get("CFD_REQUIRE_CUDA") == "1":
        pytest.fail(f"CFD_REQUIRE_CUDA=1 and {why}")
    pytest.skip(why)


# The checkpoints' cadence of the resumed runs, in steps, and the steps the
# faults are injected at: each inside the march (the short door leak's 346
# steps, the door open from step 114), in the call that starts at the place
# named beside it, after a checkpoint that is not the run's first.
CADENCE = 50
FAULT, LATER, LATEST = 170, 220, 270  # march steps 150, 200 and 250


def _runner(
    scenario: Path, out: Path, lock_file: Path, fault: str | None = None
) -> subprocess.CompletedProcess:
    """``scripts/run_scenario.py`` in its own process, the fault switch set to FAULT."""
    env = {**os.environ, device_lock.LOCK_PATH_ENV: str(lock_file)}
    env.pop(device_lock.INHERITED_FD_ENV, None)
    env.pop(run_scenario.FAULT_ENV, None)
    if fault is not None:
        env[run_scenario.FAULT_ENV] = fault
    return subprocess.run(
        [
            sys.executable,
            "-u",
            str(ROOT / "scripts" / "run_scenario.py"),
            str(scenario),
            "--out",
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The short door leak under cuda with checkpoints, through the runner, undisturbed."""
    _need_device()
    out = tmp_path_factory.mktemp("whole")
    scenario = _cuda_scenario(out, CADENCE)
    done = _runner(scenario, out / "whole.h5", out / "device.lock")
    assert done.returncode == 0, done.stderr
    return scenario, out / "whole.h5"


@pytest.mark.cuda
class TestTheResume:
    """A cuda run resumed after the device's error 719, injected by the test-only switch."""

    def test_a_run_resumed_after_719_is_the_uninterrupted_run(
        self, uninterrupted: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """One death: resumed from the last checkpoint, the file the whole run's but the record.

        The fault is injected in the march's call that would take step FAULT, which
        starts at step 150 (the place) after the checkpoint at 150. Defects caught:
        a resume from the checkpoint before the last (100, or the start), a resume
        record left out of the comparator's allowed list, the record not written,
        a resumed run that differs from the whole one by a bit.
        """
        scenario, whole = uninterrupted
        out = tmp_path / "resumed.h5"
        done = _runner(scenario, out, tmp_path / "device.lock", f"{FAULT}")
        assert done.returncode == 0, done.stderr
        assert "resume 1 of 2 from the march's checkpoint at step 150" in done.stderr
        assert "restarted from step 150" in done.stdout
        (record,) = core_backend_resumes(out)
        assert (record["error"], record["place"], record["from_step"]) == (
            core_backend.DEVICE_LOST_ERROR,
            "march step 150",
            150,
        )
        differences = compare_runs.file_differences(whole, out)
        assert differences.equal, differences
        assert differences.allowed == ("config@device_resumes",)

    def test_a_death_at_every_attempt_ends_the_run_after_two_resumes(
        self, uninterrupted: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """Three deaths at three places: two resumes, then the run ends with the error.

        Defect caught: a third resume, or more.
        """
        scenario, _ = uninterrupted
        out = tmp_path / "three.h5"
        done = _runner(
            scenario, out, tmp_path / "device.lock", f"{FAULT},{LATER},{LATEST}"
        )
        assert done.returncode == run_scenario.EXIT_DEVICE_LOST, done.stderr
        assert "past the 2 resumes a run makes; the run ends" in done.stderr
        assert [r["place"] for r in core_backend_resumes(out)] == [
            "march step 150",
            "march step 200",
        ]

    def test_a_second_death_at_one_place_ends_the_run(
        self, uninterrupted: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """Two deaths at one step: one resume, then the run ends, the fault likely ours.

        Defect caught: a second death at one step resumed again.
        """
        scenario, _ = uninterrupted
        out = tmp_path / "twice.h5"
        done = _runner(scenario, out, tmp_path / "device.lock", f"{FAULT},{FAULT}")
        assert done.returncode == run_scenario.EXIT_DEVICE_LOST, done.stderr
        assert "a second death at march step 150; the run ends" in done.stderr
        assert len(core_backend_resumes(out)) == 1

    def test_another_error_is_not_resumed(
        self, uninterrupted: tuple[Path, Path], tmp_path: Path
    ) -> None:
        """An illegal address (700) ends the run at once, with no resume and no record."""
        scenario, _ = uninterrupted
        out = tmp_path / "other.h5"
        done = _runner(scenario, out, tmp_path / "device.lock", f"{FAULT}:700")
        assert done.returncode not in (0, run_scenario.EXIT_DEVICE_LOST)
        assert "returned 700" in done.stderr and "resume" not in done.stderr
        assert core_backend_resumes(out) == []


def core_backend_resumes(path: Path) -> list[dict]:
    """The resume record of a run file, through ``RunFile.read_device_resumes``."""
    from src.io_manager import RunFile

    return RunFile(path).read_device_resumes()


@pytest.mark.unit
def test_the_resume_record_round_trips_and_is_refused_where_not_json(
    tmp_path: Path,
) -> None:
    """``write_device_resumes`` keeps JSON objects, removes the record when empty."""
    from src.io_manager import DEVICE_RESUMES_ATTR, RunFile

    stored = RunFile(tmp_path / "run.h5")
    stored.write_config({"a": 1}, commit="c", started="s", machine="m", concurrent=0)
    assert stored.read_device_resumes() == []
    records = [{"resume": 1, "place": "march step 200", "from_step": 200}]
    stored.write_device_resumes(records)
    assert stored.read_device_resumes() == records
    with pytest.raises(TypeError):
        stored.write_device_resumes([{"bad": object()}])
    with pytest.raises(TypeError):
        stored.write_device_resumes("text")  # type: ignore[arg-type]
    stored.write_device_resumes([])
    assert stored.read_device_resumes() == []
    import h5py

    with h5py.File(stored.path, "r") as handle:
        assert DEVICE_RESUMES_ATTR not in handle["config"].attrs
    assert json.loads(json.dumps(records)) == records
