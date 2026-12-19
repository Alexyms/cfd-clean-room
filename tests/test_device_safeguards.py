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
skip where it is not found and fail instead under ``CFD_REQUIRE_CUDA=1``. The
same rules are tested without a device, against a stand-in child, in
``tests/test_run_scenario_resume.py``, which CI runs. The waits of the lock's
tests are bounded (WAIT_SECONDS), so that a lock that outlives its holder or a
wait that is not said fails the test and does not hang it.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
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
# How long a test waits for a process's line, or for a lock to be taken, before
# it fails. A lock that outlives its holder or a wait that is not said fails
# inside it and does not hang the suite.
WAIT_SECONDS = 15.0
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
# A process that takes the lock, says how long it waited, and lets go.
TAKER = """
import sys
sys.path.insert(0, {root!r})
from src.device_lock import DeviceLock
lock = DeviceLock(say=lambda text: print(text, flush=True))
print("taken after", lock.acquire(), flush=True)
lock.release()
"""


@pytest.fixture
def lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A lock file of the test's own, for this process and its children."""
    path = tmp_path / "device.lock"
    monkeypatch.setenv(device_lock.LOCK_PATH_ENV, str(path))
    monkeypatch.delenv(device_lock.INHERITED_FD_ENV, raising=False)
    return path


class _Process:
    """A process whose output lines arrive on a queue, so that a wait for one is bounded."""

    def __init__(self, script: str, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", script.format(root=str(ROOT)), *args],
            stdout=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def line(self, starts: str, timeout: float = WAIT_SECONDS) -> str:
        """The next line that starts with STARTS; a failure where none comes in TIMEOUT s."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(deadline - time.monotonic(), 0.0))
            except queue.Empty:
                pytest.fail(f"no line starting {starts!r} within {timeout} s")
            if line is None:
                pytest.fail(f"the process ended with no line starting {starts!r}")
            if line.startswith(starts):
                return line


@pytest.fixture
def spawn() -> Iterator[Callable[..., _Process]]:
    """Start a process of this module's scripts; every one is killed when the test ends."""
    made: list[_Process] = []

    def start(script: str, *args: str) -> _Process:
        made.append(_Process(script, *args))
        return made[-1]

    yield start
    for process in made:
        process.proc.kill()
        process.proc.wait(30)


@pytest.mark.unit
class TestTheLock:
    """``DeviceLock``: one holder at a time, the rest waiting and saying so."""

    def test_a_second_process_waits_for_the_lock_then_runs(
        self, lock_file: Path, tmp_path: Path, spawn: Callable[..., _Process]
    ) -> None:
        """The second holder waits, says so, and takes the lock when the first lets go.

        Defects caught: a lock that does not exclude (the second takes it at once),
        a lock that two hold at once (shared), or a wait that is not said. The
        waits for the lines are bounded, so a wait that is not said fails here
        and does not hang.
        """
        release = tmp_path / "release_first"
        first = spawn(HOLDER, str(release))
        first.line("held")
        second = spawn(HOLDER, str(tmp_path / "release_second"))
        assert "waiting for the device" in second.line("device lock:")
        time.sleep(1.5)
        assert second.proc.poll() is None
        release.touch()
        released = float(first.line("released").split()[1])
        assert "taken after waiting" in second.line("device lock:")
        held = float(second.line("held").split()[1])
        assert held >= released
        (tmp_path / "release_second").touch()
        assert first.proc.wait(30) == 0 and second.proc.wait(30) == 0

    def test_a_lock_is_freed_when_its_holder_is_killed(
        self, lock_file: Path, spawn: Callable[..., _Process]
    ) -> None:
        """A holder killed while holding the lock leaves it free: the next takes it.

        Defect caught: a lock that outlives its process (a file's presence, say),
        which a run killed by the device would leave held for good. The taker
        is a process of its own that is given WAIT_SECONDS, so that such a lock
        fails the test and does not hang it.
        """
        first = spawn(HOLDER)
        first.line("held")
        first.proc.kill()
        first.proc.wait(30)
        try:
            done = subprocess.run(
                [sys.executable, "-c", TAKER.format(root=str(ROOT))],
                capture_output=True,
                text=True,
                timeout=WAIT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"the lock was not taken within {WAIT_SECONDS} s of its holder's death"
            )
        assert done.returncode == 0, done.stderr
        waited = float(done.stdout.split("taken after")[1].split()[0])
        assert waited < 5.0
        lock = device_lock.DeviceLock(path=lock_file, say=lambda _: None)
        lock.acquire()
        assert lock.held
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
            # The reason names the platform, so the model tool reads the skip as
            # not run here rather than as a failure of VC-S06-1 (prompt 119).
            pytest.skip(
                "platform: the runner's child inherits the lock's file on Linux only"
            )
        lock = device_lock.DeviceLock(say=lambda _: None)
        lock.acquire()
        script = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r});"
            "from src import device_lock;"
            "print(device_lock.hold_for_device() is None, device_lock.held_here())"
        )
        env = {**os.environ, device_lock.INHERITED_FD_ENV: str(lock.fileno())}
        try:
            done = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                pass_fds=(lock.fileno(),),
                capture_output=True,
                text=True,
                timeout=WAIT_SECONDS,
                check=True,
            )
        except subprocess.TimeoutExpired:
            pytest.fail("the child waited for the lock its parent hands it")
        finally:
            lock.release()
        assert done.stdout.split() == ["True", "True"]

    def test_an_unheld_lock_has_no_file_to_hand_on(self, lock_file: Path) -> None:
        """``fileno`` of a lock not held is refused, held it is the lock's open file."""
        lock = device_lock.DeviceLock(say=lambda _: None)
        with pytest.raises(RuntimeError, match="not held"):
            lock.fileno()
        lock.acquire()
        assert os.fstat(lock.fileno()).st_ino == os.stat(lock_file).st_ino
        lock.release()
        with pytest.raises(RuntimeError, match="not held"):
            lock.fileno()

    def test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released(
        self, lock_file: Path
    ) -> None:
        """``acquire`` of a lock held returns at once; ``release`` of one not held does nothing.

        Defects caught: a second acquire that opens the file again and waits
        for itself, a release that closes a file it does not hold (review 108
        B1, lines coverage left).
        """
        said: list[str] = []
        lock = device_lock.DeviceLock(say=said.append)
        lock.release()
        lock.acquire()
        handle = lock.fileno()
        assert lock.acquire() == 0.0
        assert lock.fileno() == handle and len(said) == 1
        lock.release()
        lock.release()
        assert not device_lock.held_here()

    def test_a_holder_whose_file_cannot_be_read_is_unknown(
        self, tmp_path: Path
    ) -> None:
        """What the waiting message names where the lock's file says nothing or is unreadable."""
        empty = tmp_path / "empty.lock"
        empty.write_text("", encoding="utf-8")
        assert device_lock._holder(empty) == "holder unknown"
        assert device_lock._holder(tmp_path) == "holder unknown"
        named = tmp_path / "named.lock"
        named.write_text("pid 7 since now\n", encoding="utf-8")
        assert device_lock._holder(named) == "by pid 7 since now"


@pytest.mark.unit
class TestTheInheritedFile:
    """``inherited_fd``: a descriptor is taken for the lock only if it is the lock's file."""

    def _set(self, monkeypatch: pytest.MonkeyPatch, value: object) -> None:
        monkeypatch.setenv(device_lock.INHERITED_FD_ENV, str(value))

    def test_a_descriptor_of_another_file_is_refused(
        self,
        lock_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        spawn: Callable[..., _Process],
    ) -> None:
        """Any open file that nobody has locked would take the lock, so it must be the lock file.

        With another process holding the lock, an unrelated file and the null
        device (as a stdin or a log can be), each named as the inherited lock:
        refused, and this process holds no lock. Defect caught: a descriptor
        taken as the lock because it can be locked, which excludes nothing
        (test 107 S1).
        """
        spawn(HOLDER).line("held")
        for target in (tmp_path / "other.txt", Path(os.devnull)):
            descriptor = os.open(target, os.O_RDWR | os.O_CREAT)
            try:
                self._set(monkeypatch, descriptor)
                with pytest.raises(ValueError, match="is not the lock file"):
                    device_lock.inherited_fd()
                assert not device_lock.held_here()
            finally:
                os.close(descriptor)

    def test_a_descriptor_where_the_lock_file_is_gone_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No lock file at the lock's path: no descriptor can be it, and it is refused.

        Defect caught: the missing file's ``stat`` raised past the refusal
        (review 108 B1, lines coverage left).
        """
        monkeypatch.setenv(device_lock.LOCK_PATH_ENV, str(tmp_path / "gone.lock"))
        descriptor = os.open(tmp_path / "other.txt", os.O_RDWR | os.O_CREAT)
        try:
            self._set(monkeypatch, descriptor)
            with pytest.raises(ValueError, match="is not the lock file"):
                device_lock.inherited_fd()
        finally:
            os.close(descriptor)

    def test_a_descriptor_that_is_not_open_is_refused(
        self, lock_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A value that is no descriptor of this process: refused with its own message."""
        for value in ("not a number", "99999", "-1"):
            self._set(monkeypatch, value)
            with pytest.raises(ValueError, match="names no open file"):
                device_lock.inherited_fd()
            assert not device_lock.held_here()
        monkeypatch.delenv(device_lock.INHERITED_FD_ENV)
        assert device_lock.inherited_fd() is None

    def test_the_lock_files_descriptor_is_taken_where_nobody_else_holds_it(
        self, lock_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The lock's own file, opened by the parent and handed down, is the inherited lock."""
        lock = device_lock.DeviceLock(say=lambda _: None)
        lock.acquire()
        self._set(monkeypatch, lock.fileno())
        assert device_lock.inherited_fd() == lock.fileno()
        assert device_lock.held_here()
        lock.release()

    def test_the_lock_file_held_by_another_process_is_refused(
        self,
        lock_file: Path,
        monkeypatch: pytest.MonkeyPatch,
        spawn: Callable[..., _Process],
    ) -> None:
        """A descriptor of the lock's file that another process holds the lock on: refused.

        Defect caught: the lock file's descriptor taken as a lock this process
        holds when it does not (the ``flock`` of ``inherited_fd`` left out).
        """
        if sys.platform == "win32":
            # A platform skip, as above (prompt 119).
            pytest.skip(
                "platform: the inherited file is checked by flock, on Linux only"
            )
        spawn(HOLDER).line("held")
        descriptor = os.open(lock_file, os.O_RDWR)
        try:
            self._set(monkeypatch, descriptor)
            with pytest.raises(ValueError, match="not a lock this process holds"):
                device_lock.inherited_fd()
            assert not device_lock.held_here()
        finally:
            os.close(descriptor)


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

        def child(
            command: list[str], env: dict[str, str], fd: int, grace: float
        ) -> int:
            handed.append(
                (
                    device_lock.held_here(),
                    env.get(device_lock.INHERITED_FD_ENV),
                    (fd,),
                    "--child" in command,
                )
            )
            return run_scenario.EXIT_DONE

        monkeypatch.setattr(run_scenario, "run_child", child)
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
@pytest.mark.integration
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
@pytest.mark.parametrize("importable", [True, False], ids=["module", "no_module"])
def test_an_error_that_is_not_the_devices_has_no_number_and_no_place(
    importable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``device_error_number`` and ``mark_place`` on an ordinary error: None, no mark.

    With the module importable (where it has no DeviceError, or the error is not
    one) and with it not importable (Windows, or a refused build), the scenario
    runner reads no number and resumes nothing. Defects caught: an ordinary
    error taken for the device's 719, or a refused import raised past the
    runner (review 108 B1, lines coverage left).
    """
    if not importable:
        monkeypatch.setitem(sys.modules, "_cfdcore", None)
    error = ValueError("not the device's")
    assert core_backend.device_error_number(error) is None
    core_backend.mark_place(error, "march step 3")
    assert not hasattr(error, core_backend.PLACE_ATTR)


@pytest.mark.unit
def test_the_resume_record_round_trips_and_is_refused_where_not_json(
    tmp_path: Path,
) -> None:
    """``write_device_resumes`` keeps JSON objects, removes the record when empty."""
    from src.io_manager import DEVICE_RESUMES_ATTR, RunFile

    stored = RunFile(tmp_path / "run.h5")
    stored.write_config({"a": 1}, commit="c", started="s", machine="m", concurrent=0)
    assert stored.read_device_resumes() == []
    # An empty list on a file with no record leaves it with none.
    stored.write_device_resumes([])
    assert stored.read_device_resumes() == []
    records = [{"resume": 1, "place": "march step 200", "from_step": 200}]
    stored.write_device_resumes(records)
    assert stored.read_device_resumes() == records
    with pytest.raises(TypeError):
        stored.write_device_resumes([{"bad": object()}])
    with pytest.raises(TypeError):
        stored.write_device_resumes("text")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="a resume must be a mapping, got int"):
        stored.write_device_resumes([1])  # type: ignore[list-item]
    assert stored.read_device_resumes() == records
    stored.write_device_resumes([])
    assert stored.read_device_resumes() == []
    import h5py

    with h5py.File(stored.path, "r") as handle:
        assert DEVICE_RESUMES_ATTR not in handle["config"].attrs
    assert json.loads(json.dumps(records)) == records
