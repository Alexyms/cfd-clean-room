"""The shared device's lock: one ``cuda`` run on the device at a time (prompt 107).

A ``cuda`` run takes an exclusive lock on a file in a fixed place under the
user's home (``LOCK_PATH``) before it opens the device, and a second run waits
for it and says so in its log. The lock is the operating system's lock on an
open file (``fcntl.flock`` on Linux, where the device runs; ``msvcrt.locking``
on Windows, where no device does), so it is released when the process that
holds it ends, however it ends; nothing serves it and nothing listens.

The scenario runner (``scripts/run_scenario.py``) and the validation harness
(``scripts/benchmark.py``) take it for a ``cuda`` run. The test suites do not:
CLAUDE.md's rule (a ``cuda`` run whose record matters runs alone on the device)
covers them, and a suite holding the lock would make a scenario run wait for
the whole suite.

The scenario runner holds the lock in its own process and hands the open file
to the child that runs the scenario (``inherited_fd``), so that the lock is held
across the resumes after the device's error 719 and still held by the child if
the runner is killed; the lock ends with the last process that holds the file
open.
"""

import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)

# The lock's file: one place for every checkout and every run of this user.
LOCK_PATH = Path.home() / ".cfd_clean_room" / "device.lock"
# Overrides LOCK_PATH for the tests' own locks, so that a test never waits for,
# or holds up, a run of record.
LOCK_PATH_ENV = "CFD_DEVICE_LOCK"
# The open file of a lock a parent process holds, inherited by its child: the
# child holds the lock through it and takes no other.
INHERITED_FD_ENV = "CFD_DEVICE_LOCK_FD"
# How often a waiting run tries the lock again, seconds.
POLL_SECONDS = 1.0
# The locks this process holds (``DeviceLock.acquire``), for ``held_here``.
_HELD: list["DeviceLock"] = []


def lock_path() -> Path:
    """The lock's file: ``CFD_DEVICE_LOCK`` where set, else ``LOCK_PATH``."""
    given = os.environ.get(LOCK_PATH_ENV)
    return Path(given) if given else LOCK_PATH


def _try_lock(handle: IO[str]) -> bool:
    """Take the lock on HANDLE's file without waiting; whether it was taken."""
    if sys.platform == "win32":
        import msvcrt

        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class DeviceLock:
    """The device's lock, taken by ``acquire`` and held until ``release`` or the process ends.

    Parameters
    ----------
    path : Path, optional
        The lock's file; ``lock_path()`` when None.
    say : Callable[[str], None], optional
        Where the waiting and taking are said; the module's logger at INFO when
        None.

    Notes
    -----
    The file holds the holder's process id and the time it took the lock, which
    a waiting run names in its log; the lock itself is the operating system's
    and does not read them.
    """

    def __init__(
        self, path: Path | None = None, say: Callable[[str], None] | None = None
    ) -> None:
        self.path = lock_path() if path is None else Path(path)
        self._say = say if say is not None else logger.info
        self._handle: IO[str] | None = None

    @property
    def held(self) -> bool:
        """Whether this object holds the lock."""
        return self._handle is not None

    def fileno(self) -> int:
        """The lock's open file, for a child to inherit (``inherited_fd``)."""
        if self._handle is None:
            raise RuntimeError("the device lock is not held")
        return self._handle.fileno()

    def acquire(self) -> float:
        """Take the lock, waiting while another process holds it.

        Returns
        -------
        float
            The seconds waited.
        """
        if self._handle is not None:
            return 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        started = time.monotonic()
        waiting = False
        while not _try_lock(handle):
            if not waiting:
                self._say(
                    f"device lock: {self.path} is held ({_holder(self.path)}); "
                    "waiting for the device"
                )
                waiting = True
            time.sleep(POLL_SECONDS)
        waited = time.monotonic() - started
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()} since {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        handle.flush()
        if waiting:
            self._say(f"device lock: taken after waiting {waited:.1f} s")
        else:
            self._say(f"device lock: taken ({self.path})")
        self._handle = handle
        _HELD.append(self)
        return waited

    def release(self) -> None:
        """Release the lock (closing its file); nothing when it is not held."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            _HELD.remove(self)


def held_here() -> bool:
    """Whether this process holds the device's lock, taken here or inherited.

    The scenario runner's and the harness's order (the lock, then the device) is
    tested through it: a test replaces the device's query with one that asks it.
    """
    if _HELD:
        return True
    try:
        return inherited_fd() is not None
    except ValueError:
        return False


def _holder(path: Path) -> str:
    """What the lock's file says of its holder, or that it says nothing."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return "holder unknown"
    return f"by {text}" if text else "holder unknown"


def inherited_fd() -> int | None:
    """The open file of a lock a parent holds, handed to this process, or None.

    Raises
    ------
    ValueError
        If ``CFD_DEVICE_LOCK_FD`` is set to something that is not an open
        descriptor of this process, is not the lock's file (``lock_path()``,
        by device and inode), or is that file where another process holds the
        lock.
    """
    text = os.environ.get(INHERITED_FD_ENV)
    if not text:
        return None
    try:
        fd = int(text)
        opened = os.fstat(fd)
    except (ValueError, OSError) as error:
        raise ValueError(
            f"{INHERITED_FD_ENV}={text!r} names no open file of this process"
        ) from error
    # Any open file can be flocked where nobody else holds it, so the lock's own
    # file is told by its identity: a descriptor of another file (a log, a
    # terminal) would otherwise be taken for the lock and exclude nothing.
    try:
        named = os.stat(lock_path())
    except OSError:
        named = None
    if named is None or (opened.st_dev, opened.st_ino) != (
        named.st_dev,
        named.st_ino,
    ):
        raise ValueError(
            f"{INHERITED_FD_ENV}={text!r} is not the lock file {lock_path()}"
        )
    if sys.platform != "win32":
        import fcntl

        try:
            # Taking it again through the same open file succeeds at once where
            # the lock is held through it, and fails where another process holds it.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                f"{INHERITED_FD_ENV}={text!r} is not a lock this process holds"
            ) from error
    return fd


def hold_for_device(say: Callable[[str], None] | None = None) -> DeviceLock | None:
    """The lock for a ``cuda`` run in this process, taken before the device is opened.

    Where the parent handed the lock down (``inherited_fd``) the run holds it
    through that file and None is returned; otherwise the lock is taken here,
    waiting while another run holds it, and returned held.

    Parameters
    ----------
    say : Callable[[str], None], optional
        Where the waiting is said (``DeviceLock``).

    Returns
    -------
    DeviceLock or None
        The lock taken here, or None where it is inherited.
    """
    if inherited_fd() is not None:
        return None
    lock = DeviceLock(say=say)
    lock.acquire()
    return lock
