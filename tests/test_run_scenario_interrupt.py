"""The scenario runner's interrupt and its child's end with it (prompt 108; test 107 S5).

A ``cuda`` run's runner (``scripts/run_scenario.py``) runs the scenario in a
child process in a session of its own. An interrupt of the runner is passed to
the child, which ends at the end of its current core call as a one-process run
does, and the runner waits ``GRACE_SECONDS`` for it before it kills it (Alex,
2026-12-06). On Linux the child asks the kernel to end it when the runner dies,
so that a runner killed outright leaves no child holding the device's lock.

The rules need no device: here the runner is the real script and its child is
the real script's child path with the run replaced by a stand-in that says it
started and waits (honouring the interrupt or ignoring it), so that CI runs
them. They send signals and read ``prctl``'s effect, so they run on Linux only.
The interrupt of a real march, its run file and the restart to the
uninterrupted run's bytes need the device: those tests are marked ``cuda``, skip
where no device is found and fail instead under ``CFD_REQUIRE_CUDA=1``.
"""

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

from src import device_lock
from src.io_manager import RunFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- scripts/ is not a package; path set above
import run_scenario  # noqa: E402 -- scripts/ is not a package; path set above

from tests.test_device_safeguards import (  # noqa: E402 -- follows sys.path.insert
    _cuda_scenario,
    _need_device,
)

LINUX = sys.platform.startswith("linux")
# The reason names the platform, so the model tool reads the skip as not run
# here rather than as a failure of VC-S06-7 (prompt 119).
on_linux = pytest.mark.skipif(
    not LINUX, reason="platform: signals and prctl(PR_SET_PDEATHSIG) are Linux's"
)
# How long a test waits for a line or for a process to end before it fails, s.
WAIT_SECONDS = 30.0
# The time a child or the lock has to be gone after its runner is killed, s.
GONE_SECONDS = 1.0

# The runner: the real script with its child's command pointed at CHILD, whose
# path is the runner's first argument.
RUNNER = """
import sys
sys.path[:0] = [{root!r}, {scripts!r}]
import run_scenario
real = run_scenario.run_child
child_script = sys.argv[1]

def run_child(command, env, fd, grace):
    return real([command[0], "-u", child_script, *command[3:]], env, fd, grace)

run_scenario.run_child = run_child
print("runner", __import__("os").getpid(), flush=True)
sys.exit(run_scenario.main(sys.argv[2:]))
"""
# The child: the real script's child path, its run replaced by a stand-in that
# says it started and waits, ignoring the interrupt where STANDIN_IGNORES is set.
CHILD = """
import os, signal, sys, time
sys.path[:0] = [{root!r}, {scripts!r}]
import run_scenario

def run(*args, **kwargs):
    if os.environ.get("STANDIN_IGNORES"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    print("child", os.getpid(), flush=True)
    while True:
        time.sleep(0.05)

run_scenario.run = run
sys.exit(run_scenario.main(sys.argv[1:]))
"""


@pytest.fixture
def lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A lock file of the test's own, for this process and its children."""
    path = tmp_path / "device.lock"
    monkeypatch.setenv(device_lock.LOCK_PATH_ENV, str(path))
    for name in (
        device_lock.INHERITED_FD_ENV,
        run_scenario.FAULT_ENV,
        run_scenario.GRACE_ENV,
        run_scenario.PARENT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    return path


class _Runner:
    """The runner in its own process, its lines on a queue so that a wait is bounded."""

    def __init__(self, tmp_path: Path, env: dict[str, str]) -> None:
        scripts = str(ROOT / "scripts")
        child = tmp_path / "child.py"
        child.write_text(CHILD.format(root=str(ROOT), scripts=scripts))
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                RUNNER.format(root=str(ROOT), scripts=scripts),
                str(child),
                str(_cuda_scenario(tmp_path)),
                "--out",
                str(tmp_path / "run.h5"),
                "--quiet",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, **env},
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.seen: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        self.child = int(self.line("child").split()[1])

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def line(self, starts: str) -> str:
        """The next line that starts with STARTS; a failure where none comes in time."""
        deadline = time.monotonic() + WAIT_SECONDS
        while True:
            try:
                line = self.lines.get(timeout=max(deadline - time.monotonic(), 0.0))
            except queue.Empty:
                pytest.fail(f"no line starting {starts!r} within {WAIT_SECONDS} s")
            if line is None:
                pytest.fail(
                    f"the runner ended with no line starting {starts!r}: {self.seen}"
                )
            self.seen.append(line)
            if line.startswith(starts):
                return line

    def ended(self) -> int:
        """The runner's exit status, once it has ended; a failure if it has not in time."""
        try:
            return self.proc.wait(WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            pytest.fail(f"the runner did not end within {WAIT_SECONDS} s")

    def output(self) -> str:
        """Every line the runner and its child wrote, once both have ended."""
        while (line := self.lines.get(timeout=WAIT_SECONDS)) is not None:
            self.seen.append(line)
        return "".join(self.seen)


def _alive(pid: int) -> bool:
    """Whether process PID exists and is not a zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _lock_free(path: Path) -> bool:
    """Whether the lock at PATH can be taken now (and is let go again)."""
    with path.open("a+", encoding="utf-8") as handle:
        return device_lock._try_lock(handle)


def _within(seconds: float, condition: Callable[[], bool]) -> bool:
    """Whether CONDITION holds within SECONDS, tried every hundredth of a second."""
    deadline = time.monotonic() + seconds
    while True:
        if condition():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


@pytest.fixture
def runners(tmp_path: Path) -> Iterator[Callable[..., _Runner]]:
    """Start runners; every runner and child still alive is killed when the test ends."""
    made: list[_Runner] = []

    def start(**env: str) -> _Runner:
        made.append(_Runner(tmp_path, env))
        return made[-1]

    yield start
    for runner in made:
        runner.proc.kill()
        runner.proc.wait(WAIT_SECONDS)
        if _alive(runner.child):
            os.kill(runner.child, signal.SIGKILL)


@on_linux
@pytest.mark.integration
class TestTheInterrupt:
    """An interrupt of the runner passed on, and the grace period's kill."""

    def test_an_interrupt_is_passed_on_and_the_child_ends_at_once(
        self, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """The child that honours the interrupt ends long before the grace period.

        The terminal's interrupt reaches the runner alone (the child is in a
        session of its own), so the runner must pass it on. The runner ends by
        the interrupt, as a one-process run does, and leaves no process and the
        lock free. Defects caught: the interrupt not passed on (the child runs
        on to the grace period's kill), the child left running, the lock held.
        """
        runner = runners(**{run_scenario.GRACE_ENV: "20"})
        assert _lock_free(lock_file) is False
        started = time.monotonic()
        runner.proc.send_signal(signal.SIGINT)
        code = runner.ended()
        elapsed = time.monotonic() - started
        assert code == -signal.SIGINT
        assert elapsed < 10.0, f"the child took {elapsed:.1f} s to end"
        assert not _alive(runner.child)
        assert _lock_free(lock_file)
        output = runner.output()
        assert "interrupted: the child ends at its current core call" in output
        assert "it is killed" not in output

    def test_a_child_that_ignores_the_interrupt_is_killed_after_the_grace_period(
        self, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """A child still running GRACE seconds after the interrupt is killed, not before.

        Defects caught: no kill after the grace period (the runner waits for
        good), a kill before it (no grace), the grace period's switch not read.
        """
        grace = 2.0
        runner = runners(**{run_scenario.GRACE_ENV: f"{grace}", "STANDIN_IGNORES": "1"})
        # The child ignores the interrupt from the moment it says it started.
        started = time.monotonic()
        runner.proc.send_signal(signal.SIGINT)
        code = runner.ended()
        elapsed = time.monotonic() - started
        assert code == -signal.SIGINT
        assert grace <= elapsed < grace + 5.0, f"killed after {elapsed:.2f} s"
        assert not _alive(runner.child)
        assert _lock_free(lock_file)
        assert f"the child did not end within {grace:g} s; it is killed" in (
            runner.output()
        )

    def test_a_second_interrupt_kills_the_child_at_once(
        self, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """An interrupt during the grace period kills the child without waiting it out.

        Defect caught: a second interrupt that leaves the child running or the
        runner waiting the whole grace period.
        """
        runner = runners(**{run_scenario.GRACE_ENV: "20", "STANDIN_IGNORES": "1"})
        started = time.monotonic()
        runner.proc.send_signal(signal.SIGINT)
        runner.line("interrupted: the child ends")
        runner.proc.send_signal(signal.SIGINT)
        runner.ended()
        assert time.monotonic() - started < 10.0
        assert not _alive(runner.child)
        assert _lock_free(lock_file)
        assert "interrupted again: the child is killed" in runner.output()

    @pytest.mark.parametrize("gap", [0.02, 0.1, 0.2])
    def test_a_second_interrupt_within_a_quarter_second_kills_the_child_at_once(
        self, gap: float, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """Two interrupts GAP seconds apart: the child is killed, the grace not waited out.

        ``Popen.wait`` waits a quarter second after a KeyboardInterrupt, and a
        second interrupt inside it left the runner as the first's (review 108
        S1). Defect caught: a second interrupt inside the quarter second taken
        for the first, so that the runner waits the whole grace period.
        """
        runner = runners(**{run_scenario.GRACE_ENV: "20", "STANDIN_IGNORES": "1"})
        started = time.monotonic()
        runner.proc.send_signal(signal.SIGINT)
        time.sleep(gap)
        runner.proc.send_signal(signal.SIGINT)
        code = runner.ended()
        elapsed = time.monotonic() - started
        assert code == -signal.SIGINT
        assert elapsed < 5.0, f"the runner took {elapsed:.1f} s to end"
        assert not _alive(runner.child)
        assert _lock_free(lock_file)
        output = runner.output()
        assert "interrupted again: the child is killed" in output
        assert "did not end within" not in output

    def test_the_child_leads_a_session_of_its_own(
        self, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """The child's session is its own, not the runner's (review 108 S2).

        Without it a terminal's Ctrl-C reaches the child as well as the runner,
        which passes it on, so that the child is interrupted twice, the second
        time possibly inside its clean-up. Defect caught: the child started in
        the runner's session.
        """
        runner = runners()
        assert os.getsid(runner.child) == runner.child
        assert os.getsid(runner.child) != os.getsid(runner.proc.pid)


@on_linux
@pytest.mark.integration
class TestTheChildEndsWithItsParent:
    """``prctl(PR_SET_PDEATHSIG)`` in the runner's child."""

    def test_a_runner_killed_outright_leaves_no_child_and_frees_the_lock(
        self, lock_file: Path, runners: Callable[..., _Runner]
    ) -> None:
        """Within a second of the runner's kill its child is gone and the lock free.

        The child holds the lock through the file it inherited, so a child that
        outlives its runner holds the device for good. Defects caught: the
        request not made, made in the runner instead of the child, or with no
        signal that ends the child.
        """
        runner = runners()
        assert not _lock_free(lock_file)
        runner.proc.kill()
        runner.proc.wait(WAIT_SECONDS)
        assert _within(GONE_SECONDS, lambda: not _alive(runner.child)), (
            f"the child {runner.child} outlived its runner by {GONE_SECONDS} s"
        )
        assert _within(GONE_SECONDS, lambda: _lock_free(lock_file))

    def test_a_child_whose_runner_died_before_the_request_ends_at_once(
        self, tmp_path: Path
    ) -> None:
        """A parent other than the runner named: the child ends itself by SIGKILL.

        A runner that dies between starting its child and the child's request
        sends no signal; the child sees a parent that is not the runner's
        process. Defect caught: the check left out, so that such a child runs on.
        """
        script = (
            f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import run_scenario\n"
            "run_scenario.end_with_parent()\n"
            "print('alive', flush=True)\n"
        )
        # Process 1 is not this test's child's parent.
        done = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, run_scenario.PARENT_ENV: "1"},
            capture_output=True,
            text=True,
            timeout=WAIT_SECONDS,
            check=False,
        )
        assert done.returncode == -signal.SIGKILL
        assert "alive" not in done.stdout
        assert "ended before its child started" in done.stderr

    def test_a_child_of_a_living_runner_asks_and_runs_on(self) -> None:
        """With its runner alive the child makes the request and carries on.

        Read back by ``prctl(PR_GET_PDEATHSIG)``. Defects caught: no request,
        another signal, a check that ends a child whose runner lives.
        """
        script = (
            f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import ctypes, signal, run_scenario\n"
            "run_scenario.end_with_parent()\n"
            "libc = ctypes.CDLL(None)\n"
            "value = ctypes.c_int(-1)\n"
            "libc.prctl(2, ctypes.byref(value), 0, 0, 0)\n"
            "print('signal', value.value, int(signal.SIGKILL), flush=True)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, run_scenario.PARENT_ENV: str(os.getpid())},
            capture_output=True,
            text=True,
            timeout=WAIT_SECONDS,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        _, got, want = done.stdout.split()
        assert got == want


@pytest.mark.unit
def test_a_child_not_started_by_the_runner_makes_no_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--child`` run by hand or in a test process (no CFD_RUN_PARENT) asks nothing.

    Defect caught: the request made in any process that takes the child's path,
    a test process among them, which would then die with its own parent.
    """
    monkeypatch.delenv(run_scenario.PARENT_ENV, raising=False)
    called: list[object] = []
    monkeypatch.setattr(run_scenario.ctypes, "CDLL", lambda *a, **k: called.append(a))
    run_scenario.end_with_parent()
    assert called == []


@on_linux
@pytest.mark.unit
@pytest.mark.parametrize("text", ["soon", "", "0", "-3", "1.5"])
def test_a_parent_that_is_not_a_process_id_is_refused(
    text: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``CFD_RUN_PARENT`` that is no process id: refused by name, before ``prctl``.

    Defects caught: a bare traceback from ``int()`` (review 108 S7), and a
    zero or negative id taken, which ``getppid`` never returns, so that the
    child would end itself.
    """
    monkeypatch.setenv(run_scenario.PARENT_ENV, text)
    called: list[object] = []
    monkeypatch.setattr(run_scenario.ctypes, "CDLL", lambda *a, **k: called.append(a))
    with pytest.raises(ValueError, match=f"{run_scenario.PARENT_ENV}=.* is not a"):
        run_scenario.end_with_parent()
    assert called == []
    code = run_scenario.main(
        [str(tmp_path / "s.yaml"), "--out", str(tmp_path / "r.h5"), "--child"]
    )
    assert code == run_scenario.EXIT_REFUSED


@pytest.mark.unit
@pytest.mark.parametrize("text", ["-1", "nan", "inf", "soon"])
def test_a_grace_period_that_is_not_a_time_is_refused(
    text: str, lock_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test-only switch refused before the lock is taken; the run is not started.

    Defect caught: a negative, infinite or unreadable period read as one.
    """
    monkeypatch.setenv(run_scenario.GRACE_ENV, text)
    started: list[object] = []
    monkeypatch.setattr(run_scenario, "run_child", lambda *a: started.append(a) or 0)
    code = run_scenario.main(
        [str(_cuda_scenario(tmp_path)), "--out", str(tmp_path / "run.h5"), "--quiet"]
    )
    assert code == run_scenario.EXIT_REFUSED
    assert started == []
    assert not device_lock.held_here()


@pytest.mark.unit
def test_the_grace_period_is_thirty_seconds_unless_switched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GRACE_SECONDS is the default; the switch's value where set (zero allowed)."""
    monkeypatch.delenv(run_scenario.GRACE_ENV, raising=False)
    assert run_scenario.grace_seconds() == 30.0
    monkeypatch.setenv(run_scenario.GRACE_ENV, "0")
    assert run_scenario.grace_seconds() == 0.0
    monkeypatch.setenv(run_scenario.GRACE_ENV, "2.5")
    assert run_scenario.grace_seconds() == 2.5


# ---- A real march interrupted (needs the device) ----------------------------

# The door leak of the safeguards' tests, longer, so that the march is under way
# for seconds when the interrupt comes: T_END simulated seconds, a checkpoint
# every CADENCE steps.
T_END = 60.0
CADENCE = 500


def _long_scenario(folder: Path) -> Path:
    """The 80x30 door leak under cuda to T_END with a checkpoint every CADENCE steps."""
    path = _cuda_scenario(folder, CADENCE)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["solver"]["t_end"] = T_END
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


# How long the device test waits for the march's first checkpoint, s.
MARCH_WAIT_SECONDS = 600.0


def _march_checkpoint(out: Path) -> bool:
    """Whether the run at OUT has written a march checkpoint."""
    try:
        RunFile(out).read_checkpoint()
    except (KeyError, OSError):
        return False
    return True


def _script(scenario: Path, *args: str) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "run_scenario.py"),
        str(scenario),
        *args,
    ]


def _env(lock: Path) -> dict[str, str]:
    env = {**os.environ, device_lock.LOCK_PATH_ENV: str(lock)}
    for name in (
        device_lock.INHERITED_FD_ENV,
        run_scenario.FAULT_ENV,
        run_scenario.GRACE_ENV,
        run_scenario.PARENT_ENV,
    ):
        env.pop(name, None)
    return env


@pytest.fixture(scope="module")
def whole_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, int]:
    """The long door leak under cuda through the runner, undisturbed, and its steps."""
    _need_device()
    folder = tmp_path_factory.mktemp("whole")
    scenario = _long_scenario(folder)
    done = subprocess.run(
        _script(scenario, "--out", str(folder / "whole.h5")),
        env=_env(folder / "device.lock"),
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    steps = int(done.stdout.split("steps: ", 1)[1].split()[0])
    return scenario, folder / "whole.h5", steps


@on_linux
@pytest.mark.cuda
@pytest.mark.integration
def test_an_interrupt_mid_march_leaves_a_file_that_restarts_to_the_whole_run(
    whole_run: tuple[Path, Path, int], tmp_path: Path
) -> None:
    """Ctrl-C in the march: the child ends at its core call, the file restarts bit for bit.

    The interrupt is sent to the runner once the march has written its first
    checkpoint (read from the checkpoint file, which is replaced whole, so the
    read never meets a file half written), so that the test does not rest on
    the march's speed (review 108 S3). The run file holds its configuration and
    a march checkpoint short of the run's end; ``--restart`` continues it to a
    file equal to the uninterrupted run's but for nothing. Defects caught: the
    interrupt not passed on (the run goes to its end), a run file the
    interrupted child leaves unreadable or whose restart differs, a restart
    that is not the whole run. A child killed at once is not told apart here
    (its file restarts from the same checkpoint): the stand-in's tests above
    catch that.
    """
    scenario, whole, whole_steps = whole_run
    out = tmp_path / "interrupted.h5"
    lock = tmp_path / "device.lock"
    proc = subprocess.Popen(
        _script(scenario, "--out", str(out)),
        env=_env(lock),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    seen: list[str] = []
    reader = threading.Thread(target=lambda: seen.extend(proc.stdout), daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + MARCH_WAIT_SECONDS
        while not _march_checkpoint(out):
            if proc.poll() is not None:
                reader.join(WAIT_SECONDS)
                pytest.fail(f"the run ended before a checkpoint: {''.join(seen)}")
            if time.monotonic() > deadline:
                pytest.fail(f"no checkpoint within {MARCH_WAIT_SECONDS} s")
            time.sleep(0.05)
        proc.send_signal(signal.SIGINT)
        code = proc.wait(WAIT_SECONDS + run_scenario.GRACE_SECONDS)
        reader.join(WAIT_SECONDS)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    text = "".join(seen)
    assert code == -signal.SIGINT, text
    assert "it is killed" not in text
    assert "wall time:" not in text, "the run reached its end"
    stored = RunFile(out)
    stored.read_config()
    checkpoint = stored.read_checkpoint()
    assert 0 < checkpoint.step < whole_steps
    assert _lock_free(lock)
    again = subprocess.run(
        _script(scenario, "--restart", str(out)),
        env=_env(lock),
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert again.returncode == 0, again.stderr
    assert f"restarted from step {checkpoint.step}" in again.stdout
    differences = compare_runs.file_differences(whole, out)
    assert differences.equal, differences
    assert differences.allowed == ()
