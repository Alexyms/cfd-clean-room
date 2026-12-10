"""The host's work per chunk (prompt 107): the march's rows written as slabs, and the writer.

The compiled march's rows are taken a chunk at a time: the monitor's update over
the chunk is ``tests/test_monitor.py``'s ``TestUpdateFromChunk``; here the rows'
writes (``core_backend.CoreMarch.flush``) against the reference's
(``time_integration._Run.flush``), byte for byte, and the thread that writes a
device march's chunk while the device runs the next (``core_backend._Writer``).
A whole run's files are compared with the reference's and with the CPU core's in
``tests/test_core_backend.py``.
"""

import itertools
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from src import core_backend, time_integration
from src.config import SimConfig
from src.io_manager import RunFile
from src.mesh import Mesh
from src.monitor import AlertMonitor, channel_sums

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- scripts/ is not a package; path set above

CONFIGS = ROOT / "configs"


class _Rows:
    """What ``flush`` reads of a run: the run file, the monitor and the held rows."""

    def __init__(self, path: Path, monitor: AlertMonitor) -> None:
        self.run = RunFile(path)
        self.run.write_config(
            {"case": "flush"}, commit="test", started="t", machine="m", concurrent=0
        )
        self.monitor = monitor
        self.names = list(monitor.names)
        self.sweep_rows: list[tuple] = []
        self.records_sweeps = True

    def write_alert_table(self) -> None:
        """The table ``_Run.write_alert_table`` writes."""
        self.run.write_alerts(time_integration.alert_table(self.monitor))


def _series(monitor: AlertMonitor, steps: int) -> tuple[np.ndarray, ...]:
    """Steps, times, readings, channels, sweeps and capped flags, crossing thresholds."""
    rng = np.random.default_rng(107)
    readings = monitor.thresholds[None, :, None] * rng.uniform(0.0, 1.6, (steps, 5, 4))
    channels = np.empty_like(readings)
    for n in range(steps):
        sums = channel_sums({k: readings[n, k] for k in range(5)}, monitor.channels)
        channels[n] = np.array([sums[k] for k in range(5)])
    sweeps = rng.integers(1, 40, (steps, 5)).astype(np.int64)
    capped = rng.uniform(size=(steps, 5)) < 0.1
    numbers = np.arange(1, steps + 1, dtype=np.int64)
    return (
        numbers,
        0.05 * numbers.astype(np.float64),
        readings,
        channels,
        sweeps,
        capped,
    )


@pytest.mark.unit
def test_the_slabs_are_written_as_the_rows_are(tmp_path: Path) -> None:
    """The core's ``flush`` of slabs writes the reference's ``flush`` of rows, byte for byte.

    The same 230 steps held one by one (the reference's form) and as slabs of
    uneven size after a step held alone (the step-0 update's form), each flushed
    at the same steps into a file of its own, and the files compared byte for
    byte. Defects caught: a slab written one row short, its rows' order, a
    dtype other than the rows' (the steps' int64, the sweeps' and flags').
    """
    config = SimConfig(CONFIGS / "clean_room_default.yaml")
    mesh = Mesh(config)
    rows = _Rows(tmp_path / "rows.h5", AlertMonitor(config, mesh))
    slabs = _Rows(tmp_path / "slabs.h5", AlertMonitor(config, mesh))
    steps, times, readings, channels, sweeps, capped = _series(rows.monitor, 230)
    cuts = [0, 1, 37, 100, 101, 180, 230]
    for a, b in itertools.pairwise(cuts):
        held: list = []
        for n in range(a, b):
            rows.monitor.update_from_readings(
                int(steps[n]), float(times[n]), readings[n], channels[n]
            )
            held.append(
                (
                    int(steps[n]),
                    float(times[n]),
                    rows.monitor.readings,
                    rows.monitor.channel_readings,
                )
            )
            rows.sweep_rows.append((int(steps[n]), sweeps[n].copy(), capped[n]))
        time_integration._Run.flush(rows, held)  # type: ignore[arg-type]
        part = slice(a, b)
        slabs.monitor.update_from_chunk(
            steps[part], times[part], readings[part], channels[part]
        )
        if b - a == 1:
            held = [(int(steps[a]), float(times[a]), readings[a], channels[a])]
        else:
            held = [(steps[part], times[part], readings[part], channels[part])]
        slabs.sweep_rows.append((steps[part], sweeps[part], capped[part]))
        core_backend.CoreMarch.flush(slabs, held)  # type: ignore[arg-type]
    assert rows.run.read_sensor_readings().steps.shape == (230,)
    differences = compare_runs.file_differences(rows.run.path, slabs.run.path)
    assert differences.equal, differences
    assert not differences.allowed


@pytest.mark.unit
class TestWriter:
    """``core_backend._Writer``: a device march's writes, in order, on a thread."""

    def test_its_tasks_run_in_order_on_another_thread(self) -> None:
        """Every task runs once, in the order given, on the writer's thread."""
        writer = core_backend._Writer()
        done: list[tuple[int, str]] = []
        for k in range(20):
            writer.submit(lambda k=k: done.append((k, threading.current_thread().name)))
        writer.close()
        assert [k for k, _ in done] == list(range(20))
        assert {name for _, name in done} == {"march-writer"}

    def test_a_failed_task_stops_the_rest_and_is_raised_in_the_march(self) -> None:
        """After a failure no task runs; the error is raised at the next submit or close.

        Defect caught: a write after a failed one (a frame after a refused
        monitor update), or the failure lost.
        """
        writer = core_backend._Writer()
        done: list[int] = []
        gate = threading.Event()
        writer.submit(gate.wait)
        writer.submit(lambda: (_ for _ in ()).throw(ValueError("refused row")))
        writer.submit(lambda: done.append(1))
        gate.set()
        with pytest.raises(ValueError, match="refused row"):
            writer.close()
        assert done == []
        writer = core_backend._Writer()
        writer.submit(lambda: (_ for _ in ()).throw(ValueError("refused row")))
        with pytest.raises(ValueError, match="refused row"):
            while True:
                writer.submit(lambda: done.append(2))
        writer.close(raise_error=False)
        assert done == []

    def test_a_close_after_the_march_failed_waits_and_does_not_raise(self) -> None:
        """``close(raise_error=False)`` lets the queued writes end, the march's error first."""
        writer = core_backend._Writer()
        done: list[int] = []
        gate = threading.Event()
        writer.submit(gate.wait)
        writer.submit(lambda: done.append(1))
        gate.set()
        writer.close(raise_error=False)
        assert done == [1]


@pytest.mark.unit
def test_a_run_that_records_no_counts_writes_none_in_either_form(
    tmp_path: Path,
) -> None:
    """With ``records_sweeps`` False the counts are held, then dropped, in both forms.

    A restart of a file written before prompt 99 records no counts (they would
    read as the whole run's). The core's slabs and the reference's rows are
    flushed into files of their own: neither holds counts, both hold the
    readings, the held rows are cleared, and the files are equal by bytes.
    Defect caught: the core's flush writing the counts it was told not to
    record (review 108 B1, a branch coverage left).
    """
    config = SimConfig(CONFIGS / "clean_room_default.yaml")
    mesh = Mesh(config)
    rows = _Rows(tmp_path / "rows.h5", AlertMonitor(config, mesh))
    slabs = _Rows(tmp_path / "slabs.h5", AlertMonitor(config, mesh))
    rows.records_sweeps = slabs.records_sweeps = False
    steps, times, readings, channels, sweeps, capped = _series(rows.monitor, 12)
    held: list = []
    for n in range(12):
        rows.monitor.update_from_readings(
            int(steps[n]), float(times[n]), readings[n], channels[n]
        )
        held.append(
            (
                int(steps[n]),
                float(times[n]),
                rows.monitor.readings,
                rows.monitor.channel_readings,
            )
        )
        rows.sweep_rows.append((int(steps[n]), sweeps[n].copy(), capped[n]))
    time_integration._Run.flush(rows, held)  # type: ignore[arg-type]
    slabs.monitor.update_from_chunk(steps, times, readings, channels)
    slabs.sweep_rows.append((steps, sweeps, capped))
    core_backend.CoreMarch.flush(slabs, [(steps, times, readings, channels)])  # type: ignore[arg-type]
    for each in (rows, slabs):
        assert each.sweep_rows == []
        assert each.run.read_sweep_counts() is None
        assert each.run.read_sensor_readings().steps.shape == (12,)
    differences = compare_runs.file_differences(rows.run.path, slabs.run.path)
    assert differences.equal, differences
