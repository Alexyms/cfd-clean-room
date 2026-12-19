#!/usr/bin/env python
"""Run a scenario file under tier 1, or a transient file under tier 2, and summarise it.

Run from the repository root with the project's interpreter:

    python scripts/run_scenario.py configs/scenario_clean_out.yaml --out run.h5
    python scripts/run_scenario.py SCENARIO --out run.h5 --flows-from kept.h5
    python scripts/run_scenario.py SCENARIO --restart run.h5

A scenario file in; a run file (and its checkpoint file beside it) and a
short text summary out: the intervals, the flow states solved and reused,
the steps, the wall time, each class's budget closure, for a clean-out the
recovery outputs of ADR-014 C, the alerts the run opened (ADR-015 C), and
each sensor's latency per contaminating event, the monitor's beside the
arrival map's at the sensor's cell (REQ-A04, ADR-015 D).
A file with a transient section runs under tier 2 (ADR-014 G, step 6b) from
rest, and its summary is the steps,
the mean and largest outer count per step, the Strouhal number of the last
ten periods with the spectrum's cross-check, or why there is none, and the
drag coefficient. ``--flows-from`` names another run file
whose flow states this run may reuse (``time_integration.run``'s
``flows_from``); ``--restart`` continues the run a run file records, under
the same scenario file but for the keys a continuation may change
(``io_manager.RESTART_EXCLUDED_KEYS``).

The exit status is 0 when the run finished, 1 when a flow state did not
converge (a capped one leaves its steady checkpoint, so a restart under a
larger cap continues it), a tier-2 step reached its cap, or a class's
accumulated leftover reached REQ-T05's limit (ADR-016; the checkpoint is left
as the last one written), and 2 when the scenario, the run file or the
restart was refused. The loader and ``time_integration.run`` check what they
can before any flow is solved; a ValueError raised later in the run is
reported the same way.

A ``cuda`` run (prompt 107) takes the shared device's lock first
(``src/device_lock.py``: a file lock under the user's home, released by the
operating system however the process ends), waiting and saying so while
another run holds it, and runs the scenario in a child process that inherits
the lock. When the child ends with the device's error 719 (the context's death
on the shared device, CLAUDE.md), the runner starts a fresh child that resumes
from the run file's last checkpoint (``--restart``; restarts are bit for bit,
prompt 105): the march's checkpoint, else the steady one, else the march's
start on the flow states the file holds. At most MAX_RESUMES resumes a run: a
second death at the place of an earlier one (the march's step, or the flow
solve's outer iteration, the run had reached) or a death past the last resume
ends the run with exit status 3, since a fault that repeats at one place is
more likely ours than the driver's. A death in a run given ``--flows-from``
also ends it, since a restart does not read the kept file. Every resume is
written to the log and to the run file (``RunFile.write_device_resumes``,
``/config``'s ``device_resumes``). No other error is resumed. The test-only
switch ``CFD_TEST_DEVICE_FAULT`` (``step[:error]`` per attempt, comma
separated) makes the child's device march fail at a chosen step
(``core_backend.inject_device_fault``), so that the tests can show a resume.

An interrupt (Ctrl-C) of a ``cuda`` run reaches the runner alone, since the
child runs in a session of its own; the runner passes it to the child, which
ends at the end of its current core call as a one-process run does, leaving a
run file that ``--restart`` continues, and waits GRACE_SECONDS for it (Alex,
2026-12-06). A child still running then, or at a second interrupt at any time
after the first, is killed. The child's session is also why Ctrl-Z stops the
runner and not the child, which runs on and keeps the device's lock until the
runner is resumed or ended. On Linux the child asks the kernel to end it when
the runner dies (``prctl(PR_SET_PDEATHSIG)``), and ends at once where the
runner died before it asked, so that a runner killed outright leaves no child
holding the device's lock. The test-only switch ``CFD_RUN_GRACE_SECONDS`` sets
the grace period.
"""

import argparse
import ctypes
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import core_backend, device_lock  # noqa: E402 -- follows sys.path.insert
from src.config import CUDA_BACKEND, SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import (  # noqa: E402 -- follows sys.path.insert
    RecoveryRecord,
    RunFile,
)
from src.monitor import Alert  # noqa: E402 -- follows sys.path.insert
from src.solver_staggered import (  # noqa: E402 -- follows sys.path.insert
    TransientStepError,
)
from src.solver_transport import (  # noqa: E402 -- follows sys.path.insert
    ConservationBreachError,
    leftover_account,
)
from src.time_integration import (  # noqa: E402 -- follows sys.path.insert
    FlowNotConvergedError,
    Provenance,
    RunRecord,
    TransientRunRecord,
    run,
)

EXIT_DONE = 0
EXIT_NOT_CONVERGED = 1
# Said on the error stream when a run accepts an unconverged flow (prompt 120).
ACCEPT_WARNING = (
    "WARNING: --accept-unconverged-flow: this run marches on any flow state it "
    "reads whatever stopped its solve; every state its rule did not stop is "
    "recorded in the run file"
)
EXIT_REFUSED = 2
# The device's error 719 ended the run (a cuda run's child, or the runner when
# it does not resume).
EXIT_DEVICE_LOST = 3
# The resumes a cuda run may make after the device's error 719 (Alex, 2026-12-05).
MAX_RESUMES = 2
# The test-only switch: per attempt, comma separated, the step at which the
# child's device march fails, with the error's number after a colon (719 when
# absent); an empty entry injects nothing in that attempt.
FAULT_ENV = "CFD_TEST_DEVICE_FAULT"
# The child's attempt, counted from 0, set by the runner for the switch.
ATTEMPT_ENV = "CFD_RUN_ATTEMPT"
# Where a restart that finds no checkpoint to continue begins.
MARCH_START = "the march's start, on the flow states the file holds"
# How long the runner waits for its interrupted child to end at the end of its
# current core call before it kills it (Alex, 2026-12-06), seconds.
GRACE_SECONDS = 30.0
# The test-only switch that sets the grace period, seconds.
GRACE_ENV = "CFD_RUN_GRACE_SECONDS"
# How often the runner looks at its child and at its own interrupts while it
# waits, seconds: the delay before a second interrupt kills the child.
POLL_SECONDS = 0.05
# The runner's process id, set by the runner for its child, which checks that
# its parent is still that process once it has asked to end with it.
PARENT_ENV = "CFD_RUN_PARENT"
# prctl's option that has the kernel signal a process when its parent ends
# (<linux/prctl.h>).
PR_SET_PDEATHSIG = 1


def commit() -> str:
    """The short commit of the checkout this script runs from, or "unknown"."""
    try:
        found = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return found.stdout.strip() or "unknown"


def _time(value: float, missing: str) -> str:
    """Seconds to four decimals, or MISSING where the value is NaN."""
    if math.isnan(value):
        return missing
    if math.isinf(value):
        return "not recovered"
    return f"{value:.4f} s"


def recovery_lines(record: RecoveryRecord, sizes: Sequence[float]) -> list[str]:
    """The clean-out's outputs (ADR-014 C), one size to a block.

    Parameters
    ----------
    record : RecoveryRecord
        The run's recovery outputs.
    sizes : Sequence[float]
        The class diameters, metres, to name the classes.

    Returns
    -------
    list[str]
        The lines, without newlines. Per size, the recovery time and the
        local field's maximum of the channel at or above it (ADR-015 C) and
        the class's own 100:1 times. A 100:1 time the run ended before is
        given with the ratio's lower bound, ``t_final`` over the well-mixed
        time, since the mean was still above its level then.
    """
    end = record.t_final
    lines = [
        "recovery (ADR-014 C):",
        f"  air change rate N = {record.air_change_rate:.6g} 1/s, well-mixed "
        f"100:1 time ln(100)/N = {record.well_mixed_time:.4f} s",
        f"  stopped by the hold of {record.hold_time} s"
        if record.held
        else f"  ran to t = {end:.4f} s",
        "  room recovery time: "
        + _time(record.room_recovery_time, f"not recovered by {end:.4f} s"),
    ]
    bound = end / record.well_mixed_time
    for k, size in enumerate(sizes):
        lines.append(f"  class {k} ({size * 1e6:g} um):")
        lines.append(
            f"    channel at or above {size * 1e6:g} um, recovery time: "
            + _time(float(record.recovery_time[k]), f"not recovered by {end:.4f} s")
        )
        if not record.defined[k]:
            lines.append("    100:1 times: not defined (initial below 100 thresholds)")
        else:
            mean = float(record.mean_time[k])
            if math.isnan(mean):
                lines.append(
                    f"    free-area mean 100:1: not reached by {end:.4f} s "
                    f"(ratio to well-mixed above {bound:.4f})"
                )
            else:
                lines.append(
                    f"    free-area mean 100:1: {mean:.4f} s, ratio to well-mixed "
                    f"{float(record.ratio[k]):.4f}"
                )
            sensors = ", ".join(
                f"{name} {_time(float(t), 'not reached')}"
                for name, t in zip(
                    record.sensor_names, record.sensor_time[k], strict=True
                )
            )
            lines.append(f"    sensor 100:1: {sensors}")
        largest = float(record.local_recovery_max[k])
        lines.append(
            "    channel's local recovery field maximum: "
            + (
                "not recovered (a cell still above)"
                if math.isinf(largest)
                else f"{largest:.4f} s"
            )
        )
    return lines


def alert_lines(
    alerts: Sequence[Alert], sizes: Sequence[float], monitored: bool
) -> list[str]:
    """The alerts the run opened (ADR-015 C), one to a line.

    Parameters
    ----------
    alerts : Sequence[Alert]
        ``RunRecord.alerts``, closed ones first.
    sizes : Sequence[float]
        The class diameters, metres, to name the classes.
    monitored : bool
        Whether the run had sensors; without them there is no monitor.

    Returns
    -------
    list[str]
        The lines, without newlines: the count and how many are still open,
        then each alert's sensor, channel (named by its lower size edge),
        opening step and channel reading, closing step or "still open", and
        peak.
    """
    if not monitored:
        return ["alerts (ADR-015 C): no sensors"]
    if not alerts:
        return ["alerts (ADR-015 C): none (no sensor at or above its threshold)"]
    still = sum(alert.is_open for alert in alerts)
    lines = [f"alerts (ADR-015 C): {len(alerts)} opened, {still} still open at the end"]
    for alert in alerts:
        if alert.is_open:
            end = "still open"
        else:
            end = f"below at t = {alert.t_off:.4f} s (step {alert.step_off})"
        size = sizes[alert.size_class] * 1e6
        lines.append(
            f"  {alert.sensor}, channel {alert.size_class} (>= {size:g} um): at or above "
            f"from t = {alert.t_on:.4f} s (step {alert.step_on}), reading "
            f"{alert.reading_on:.4g}; {end}; peak {alert.peak:.4g} at "
            f"t = {alert.peak_t:.4f} s"
        )
    return lines


def _latency(value: float, end: float | None = None) -> str:
    """A latency to four decimals, or "never" (by the run's END, when given) for inf."""
    if math.isinf(value):
        return "never" if end is None else f"never by {end:.4f} s"
    return f"{value:.4f} s"


def latency_lines(
    record: RunRecord, sizes: Sequence[float], names: Sequence[str]
) -> list[str]:
    """Each sensor's latency per event and channel (REQ-A04, ADR-015 D).

    Parameters
    ----------
    record : RunRecord
        The run's record: its arrival maps' events and onsets, the
        monitor's ``latencies`` and the maps' at the sensors' cells.
    sizes : Sequence[float]
        The class diameters, metres, to name the classes.
    names : Sequence[str]
        The sensors' names, in the configuration's order.

    Returns
    -------
    list[str]
        The lines, without newlines: per event its onset, then per channel
        each sensor's latency from the onset, the monitor's then the map's,
        "never by" the run's end where a sensor is not reached. The two
        agree to the step; a sensor where they do not is marked DISAGREES.
    """
    if record.latencies is None or record.map_latencies is None:
        return ["latency (REQ-A04): no sensors"]
    arrival = record.arrival
    agree = bool(np.array_equal(record.latencies, record.map_latencies))
    lines = [
        "latency (REQ-A04, ADR-015 D): from each event's onset, the monitor's and the "
        "arrival map's at the sensor's cell, "
        + ("which agree" if agree else "which DISAGREE")
    ]
    end = record.t_final
    for e, (event, onset) in enumerate(
        zip(arrival.event_names, arrival.onsets, strict=True)
    ):
        lines.append(f"  event {event}, onset t = {float(onset):.4f} s:")
        for k, size in enumerate(sizes):
            parts = []
            for s, name in enumerate(names):
                monitor = float(record.latencies[e, k, s])
                mapped = float(record.map_latencies[e, k, s])
                part = f"{name} {_latency(monitor, end)}, map {_latency(mapped)}"
                if monitor != mapped:
                    part += " DISAGREES"
                parts.append(part)
            lines.append(f"    channel {k} (>= {size * 1e6:g} um): " + "; ".join(parts))
    return lines


def summary(record: RunRecord, config: SimConfig, scenario: Path) -> list[str]:
    """The run's summary lines.

    Parameters
    ----------
    record : RunRecord
        What ``time_integration.run`` returned.
    config : SimConfig
        The scenario's configuration.
    scenario : Path
        The scenario file.

    Returns
    -------
    list[str]
        The lines, without newlines.
    """
    lines = [f"scenario: {scenario}", f"run file: {record.path}"]
    if record.restarted_from is not None:
        lines.append(f"restarted from step {record.restarted_from}")
    lines.append(f"intervals: {len(record.intervals)}")
    for plan in record.intervals:
        events = ", ".join(plan.events) if plan.events else "none"
        lines.append(
            f"  [{plan.t_start:g}, {plan.t_end:g}) s: state {plan.fingerprint[:12]}, "
            f"{plan.steps} steps of {plan.dt:.6g} s, events {events}"
        )
    if record.resumed_plan is not None:
        plan = record.resumed_plan
        lines.append(
            f"  divided again from {plan.t_start:.6g} s: {plan.steps} steps of "
            f"{plan.dt:.6g} s"
        )
    solved = [f for f in record.flows if f.solved]
    read = [f for f in record.flows if not f.solved]
    repeated = len(record.intervals) - len({p.fingerprint for p in record.intervals})
    lines.append(
        f"flow states: {len(record.flows)} distinct, {len(solved)} solved, "
        f"{len(read)} read from a run file; intervals on a state already held: "
        f"{repeated}"
    )
    for flow in record.flows:
        warm = f" from {flow.warm_from[:12]}" if flow.warm_from else ""
        lines.append(
            f"  {flow.fingerprint[:12]}: {flow.origin}{warm}, {flow.outer} outer, "
            f"{flow.stop_reason}, {flow.wall_seconds:.1f} s"
        )
    stop = "the hold" if record.held else "t_end"
    lines.append(f"steps: {record.steps} to t = {record.t_final:.6g} s ({stop})")
    lines.append(f"wall time: {record.wall_seconds:.1f} s")
    lines.append(
        "budget closure (residual, relative to the particles supplied; the "
        "implicit solve's leftover, booked, ADR-016):"
    )
    # Prompt 120 (AUD-06): the leftover is physical and is stated apart from
    # the booking's closure, signed and as the running sum of its absolute
    # value over the stored frames.
    frames = RunFile(record.path).read_frame_budgets()
    for k, budget in enumerate(record.budgets):
        size = config.particle_sizes[k]
        if budget.current is None:
            lines.append(f"  class {k} ({size * 1e6:g} um): no step taken")
            continue
        try:
            relative = f"relative {budget.relative():.3e}"
        except ValueError:
            # A class no event and no inlet supplied has nothing to close
            # against (a single-size release leaves the others at zero).
            relative = "relative not defined (nothing supplied)"
        try:
            leftover = (
                f"leftover {budget.leftover:.6g}, relative "
                f"{budget.leftover_relative():.3e}"
            )
        except ValueError:
            leftover = (
                "leftover unknown"
                if budget.leftover is None
                else f"leftover {budget.leftover:.6g}, relative not defined"
            )
        lines.append(
            f"  class {k} ({size * 1e6:g} um): residual {budget.residual():.6g}, "
            f"{relative}; {leftover}"
        )
    lines.append(
        "the implicit solve's leftover, physical (relative to the particles "
        "supplied; signed, then the running sum of its absolute value over the "
        "stored frames, a lower bound on the steps' own, prompt 120):"
    )
    for k in range(len(record.budgets)):
        size = config.particle_sizes[k]
        try:
            account = leftover_account([frame[k] for frame in frames])
        except ValueError as reason:
            lines.append(f"  class {k} ({size * 1e6:g} um): not defined ({reason})")
            continue
        lines.append(
            f"  class {k} ({size * 1e6:g} um): signed {account.signed:.3e}, "
            f"absolute {account.absolute:.3e} over {account.frames} frames"
        )
    if record.recovery is not None:
        lines.extend(recovery_lines(record.recovery, config.particle_sizes))
    lines.extend(
        alert_lines(record.alerts, config.particle_sizes, bool(config.sensors))
    )
    lines.extend(
        latency_lines(
            record, config.particle_sizes, [sensor.name for sensor in config.sensors]
        )
    )
    return lines


def transient_summary(record: TransientRunRecord, scenario: Path) -> list[str]:
    """A tier-2 run's summary lines (ADR-014 G, step 6b).

    Parameters
    ----------
    record : TransientRunRecord
        What ``time_integration.run`` returned for a transient file.
    scenario : Path
        The file.

    Returns
    -------
    list[str]
        The lines, without newlines: the steps, the outer counts, St with
        its cross-check or the reason there is none, and C_D.
    """
    lines = [f"transient: {scenario}", f"run file: {record.path}"]
    if record.restarted_from is not None:
        lines.append(f"restarted from step {record.restarted_from}")
    lines.append(f"steps: {record.steps} to t = {record.t_final:.6g} s")
    lines.append(
        f"outer per step: mean {record.outer_mean:.2f}, largest {record.outer_max}"
    )
    reading = record.strouhal
    if reading is None:
        lines.append(f"St: not defined ({record.strouhal_refusal})")
    else:
        verdict = "agrees" if reading.agrees else "DISAGREES"
        lines.append(
            f"St: {reading.strouhal:.5f} over the last ten periods (period "
            f"{reading.period:.5f} s); spectrum {reading.spectral_strouhal:.5f} "
            f"+/- {reading.resolution:.5f}, {verdict}"
        )
    if record.drag_coefficient is not None:
        window = "over the St window" if reading is not None else "at the last step"
        lines.append(f"C_D: {record.drag_coefficient:.5f} ({window})")
    lines.append(f"wall time: {record.wall_seconds:.1f} s")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scenario, print the summary, return the exit status.

    Parameters
    ----------
    argv : Sequence[str], optional
        The arguments; ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        EXIT_DONE, EXIT_NOT_CONVERGED, EXIT_REFUSED or, for a cuda run the
        device's error 719 ended (``supervise``, or the child's own
        ``record_death``), EXIT_DEVICE_LOST.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", type=Path, help="the scenario file")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="a new run's run file")
    target.add_argument("--restart", type=Path, help="the run file to continue")
    parser.add_argument(
        "--flows-from", type=Path, help="a run file whose flow states to reuse"
    )
    parser.add_argument(
        "--accept-unconverged-flow",
        action="store_true",
        help=(
            "march on a flow state its stopping rule did not stop (prompt 120): "
            "said on the error stream and recorded in the run file"
        ),
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=0,
        help="processes running beside this one, for the run file's record",
    )
    parser.add_argument("--quiet", action="store_true", help="no progress logging")
    # The runner's own child of a cuda run, and where it records a death.
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--death-record", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        try:
            end_with_parent()
        except ValueError as err:
            print(f"error: {err}", file=sys.stderr)
            return EXIT_REFUSED
    if not args.quiet:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = SimConfig(args.scenario)
    except (ValueError, KeyError, FileNotFoundError, TypeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_REFUSED
    if args.accept_unconverged_flow and not args.child:
        print(ACCEPT_WARNING, file=sys.stderr)
    if config.backend == CUDA_BACKEND and not args.child:
        return supervise(args)
    lock = None
    try:
        if config.backend == CUDA_BACKEND:
            # Before anything opens the device (prompt 107); inherited from the
            # runner where it holds the lock.
            lock = device_lock.hold_for_device(say=say)
            inject_from_switch()
        record = run(
            config,
            args.out,
            restart=args.restart,
            flows_from=args.flows_from,
            provenance=Provenance.here(commit(), args.concurrent),
            accept_unconverged_flow=args.accept_unconverged_flow,
        )
    except (FlowNotConvergedError, TransientStepError, ConservationBreachError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_NOT_CONVERGED
    except (ValueError, KeyError, FileNotFoundError, TypeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as err:
        if (
            args.child
            and core_backend.device_error_number(err) == core_backend.DEVICE_LOST_ERROR
        ):
            return record_death(err, args.death_record)
        raise
    finally:
        if lock is not None:
            lock.release()
    if isinstance(record, TransientRunRecord):
        print("\n".join(transient_summary(record, args.scenario)))
    else:
        print("\n".join(summary(record, config, args.scenario)))
    accepted = RunFile(record.path).accepted_flows()
    if accepted:
        print(
            f"WARNING: {len(accepted)} flow state(s) marched on though their rule did "
            "not stop them (--accept-unconverged-flow), recorded in the run file: "
            + ", ".join(
                f"{a['fingerprint'][:12]} ({a['stop_reason']}, rule version "
                f"{a['rule_version']})"
                for a in accepted
            ),
            file=sys.stderr,
        )
    return EXIT_DONE


def say(text: str) -> None:
    """A line of the runner's own to stderr, flushed: the lock's waiting, a resume."""
    print(text, file=sys.stderr, flush=True)


def end_with_parent() -> None:
    """Have the kernel end this child when the runner dies, or end it now if it has.

    Linux only, and only in a child the runner started (``CFD_RUN_PARENT`` set):
    ``prctl(PR_SET_PDEATHSIG, SIGKILL)``, then a check that the parent is still
    the runner, since a runner that died before the request was made sends no
    signal. A child whose runner is gone kills itself as the signal would.

    Raises
    ------
    ValueError
        Where ``CFD_RUN_PARENT`` is not a process id.
    OSError
        Where the kernel refuses the request.
    """
    text = os.environ.get(PARENT_ENV)
    if text is None or not sys.platform.startswith("linux"):
        return
    try:
        parent = int(text)
    except ValueError:
        parent = 0
    if parent <= 0:
        raise ValueError(f"{PARENT_ENV}={text!r} is not a process id")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        number = ctypes.get_errno()
        raise OSError(number, f"prctl(PR_SET_PDEATHSIG): {os.strerror(number)}")
    if os.getppid() != parent:
        say(
            f"the runner (process {parent}) ended before its child started; the child ends"
        )
        os.kill(os.getpid(), signal.SIGKILL)


def grace_seconds() -> float:
    """The grace period an interrupted child is given: GRACE_SECONDS, or the test's switch.

    Returns
    -------
    float
        The period, s: ``CFD_RUN_GRACE_SECONDS`` where set, else GRACE_SECONDS.

    Raises
    ------
    ValueError
        Where ``CFD_RUN_GRACE_SECONDS`` is not a finite number at or above zero.
    """
    text = os.environ.get(GRACE_ENV)
    if text is None:
        return GRACE_SECONDS
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{GRACE_ENV}={text!r} is not a finite number of seconds >= 0")
    return value


class Interrupts:
    """The runner's interrupts while its child runs, counted by a SIGINT handler.

    In place of the KeyboardInterrupt that ``Popen.wait`` would see: that waits a
    quarter second after the first for a child it takes to share the terminal's
    interrupt, and a second interrupt inside the quarter second left it as the
    first's, so that the runner waited out the grace period (review 108 S1).
    Counted here, every interrupt is seen wherever the runner is when it comes.
    """

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        """Count one interrupt (the handler's signature)."""
        self.count += 1


def wait_for(
    child: subprocess.Popen, until: Callable[[], bool], timeout: float | None
) -> int | None:
    """Wait for CHILD to end, at most TIMEOUT seconds, or until UNTIL() holds.

    Parameters
    ----------
    child : subprocess.Popen
        The child.
    until : Callable[[], bool]
        Read every POLL_SECONDS; the wait ends when it holds.
    timeout : float or None
        The longest wait, s; None for no limit.

    Returns
    -------
    int or None
        The child's exit status, or None where it is still running.
    """
    end = None if timeout is None else time.monotonic() + timeout
    while not until():
        left = POLL_SECONDS
        if end is not None:
            left = min(left, end - time.monotonic())
            if left <= 0.0:
                break
        try:
            return child.wait(timeout=left)
        except subprocess.TimeoutExpired:
            pass
    return child.poll()


def run_child(command: list[str], env: dict[str, str], fd: int, grace: float) -> int:
    """Run the runner's child to its end and return its exit status.

    The child runs in a session of its own on POSIX, so that a terminal's
    interrupt reaches the runner alone. The runner's interrupts are counted
    (``Interrupts``) while the child runs; at the first the interrupt is passed
    on (``stop_child``) and KeyboardInterrupt raised once the child has ended.

    Parameters
    ----------
    command : list[str]
        The child's command.
    env : dict[str, str]
        Its environment.
    fd : int
        The device lock's descriptor, which the child inherits.
    grace : float
        Seconds an interrupted child is given to end, s.

    Returns
    -------
    int
        The child's exit status (negative: the signal that ended it).

    Raises
    ------
    KeyboardInterrupt
        Where the runner was interrupted, once its child has ended.
    """
    interrupts = Interrupts()
    previous = signal.signal(signal.SIGINT, interrupts)
    try:
        child = subprocess.Popen(
            command, env=env, pass_fds=(fd,), start_new_session=os.name == "posix"
        )
        code = wait_for(child, lambda: interrupts.count > 0, None)
        if interrupts.count == 0 and code is not None:
            return code
        stop_child(child, grace, interrupts)
    finally:
        signal.signal(signal.SIGINT, previous)
    raise KeyboardInterrupt


def stop_child(child: subprocess.Popen, grace: float, interrupts: Interrupts) -> None:
    """End an interrupted runner's child: the interrupt passed on, then a kill after GRACE.

    The child ends at the end of its current core call, as a one-process run
    does, where it honours the interrupt within GRACE seconds; otherwise, or at
    a second interrupt at any time after the first, it is killed. Off POSIX it
    is killed at once (the device runs under Linux only).

    Parameters
    ----------
    child : subprocess.Popen
        The runner's child.
    grace : float
        Seconds the child is given to end, s.
    interrupts : Interrupts
        The runner's interrupts, the first already counted.
    """
    if child.poll() is not None:
        return
    if os.name != "posix":
        child.kill()
        child.wait()
        return
    if interrupts.count < 2:
        say(
            f"interrupted: the child ends at its current core call (at most {grace:g} s)"
        )
        child.send_signal(signal.SIGINT)
        if wait_for(child, lambda: interrupts.count >= 2, grace) is not None:
            return
    if interrupts.count >= 2:
        say("interrupted again: the child is killed")
    else:
        say(f"the child did not end within {grace:g} s; it is killed")
    child.kill()
    child.wait()


def inject_from_switch() -> None:
    """Set the child's test-only fault from ``CFD_TEST_DEVICE_FAULT`` for its attempt."""
    text = os.environ.get(FAULT_ENV)
    if not text:
        return
    entries = text.split(",")
    attempt = int(os.environ.get(ATTEMPT_ENV, "0"))
    if attempt >= len(entries) or not entries[attempt].strip():
        return
    step, _, error = entries[attempt].strip().partition(":")
    core_backend.inject_device_fault(
        int(step), int(error) if error else core_backend.DEVICE_LOST_ERROR
    )
    say(f"{FAULT_ENV}: attempt {attempt} fails at step {int(step)} (test only)")


def record_death(err: BaseException, path: Path | None) -> int:
    """The child's death by the device's error 719, for the runner; EXIT_DEVICE_LOST.

    Writes the error's number, where the run stood (``core_backend.mark_place``,
    "unknown" where the error met none) and its message to PATH as JSON.
    """
    place = getattr(err, core_backend.PLACE_ATTR, "unknown")
    death = {
        "error": core_backend.device_error_number(err),
        "place": str(place),
        "message": str(err),
    }
    if path is not None:
        path.write_text(json.dumps(death) + "\n", encoding="utf-8")
    print(f"error: the device failed at {place}: {err}", file=sys.stderr)
    return EXIT_DEVICE_LOST


def child_arguments(args: argparse.Namespace, restart: Path | None) -> list[str]:
    """The child's arguments: the run's own, or its restart from RESTART."""
    out = [str(args.scenario)]
    if restart is not None:
        out += ["--restart", str(restart)]
    elif args.out is not None:
        out += ["--out", str(args.out)]
    else:
        out += ["--restart", str(args.restart)]
    if args.flows_from is not None and restart is None:
        out += ["--flows-from", str(args.flows_from)]
    out += ["--concurrent", str(args.concurrent)]
    if args.accept_unconverged_flow:
        out.append("--accept-unconverged-flow")
    if args.quiet:
        out.append("--quiet")
    return [*out, "--child"]


def resume_point(path: Path) -> tuple[str, int | None]:
    """Where a restart of the run file at PATH continues from, and the march's step.

    The march's checkpoint, else the steady checkpoint of a flow state the file
    does not yet hold (the step None: the restart continues that solve), else
    the march's start on the flow states the file holds (step 0). A steady
    checkpoint of a state the file holds is not one a restart continues from:
    the solve ended and stored it, and ``time_integration``'s ``flow_states``
    reads that state and marches from the start.
    """
    stored = RunFile(path)
    try:
        checkpoint = stored.read_checkpoint()
    except KeyError:
        checkpoint = None
    if checkpoint is not None:
        return f"the march's checkpoint at step {checkpoint.step}", int(checkpoint.step)
    try:
        key, steady = stored.read_steady_checkpoint()
    except KeyError:
        return MARCH_START, 0
    if key in stored.flow_fingerprints():
        return MARCH_START, 0
    return f"the steady checkpoint of {key[:12]} at outer {steady.state.outer}", None


def holds_config(path: Path) -> bool:
    """Whether the run file at PATH exists and holds its configuration."""
    if not path.exists():
        return False
    try:
        RunFile(path).read_config()
    except (KeyError, OSError):
        return False
    return True


def supervise(args: argparse.Namespace) -> int:
    """A cuda run: the device's lock, then the scenario in a child, resumed after 719.

    Returns
    -------
    int
        The last child's exit status, or EXIT_DEVICE_LOST when a death ended
        the run.
    """
    try:
        grace = grace_seconds()
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_REFUSED
    lock = device_lock.DeviceLock(say=say)
    lock.acquire()
    try:
        return _attempts(args, lock, grace)
    finally:
        lock.release()


def _attempts(
    args: argparse.Namespace, lock: device_lock.DeviceLock, grace: float
) -> int:
    """The children of one cuda run, the lock held, until one ends otherwise than by 719."""
    path = args.out if args.out is not None else args.restart
    deaths: list[dict] = []
    # A restart of a file that already records resumes (an earlier invocation
    # of this runner) adds to them; a new run starts none.
    resumes: list[dict] = (
        RunFile(path).read_device_resumes()
        if args.restart is not None and holds_config(path)
        else []
    )
    restart: Path | None = None
    with tempfile.TemporaryDirectory(prefix="cfd_run_") as scratch:
        while True:
            attempt = len(deaths)
            record = Path(scratch) / f"death_{attempt}.json"
            env = {
                **os.environ,
                device_lock.INHERITED_FD_ENV: str(lock.fileno()),
                ATTEMPT_ENV: str(attempt),
                PARENT_ENV: str(os.getpid()),
            }
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                *child_arguments(args, restart),
                "--death-record",
                str(record),
            ]
            code = run_child(command, env, lock.fileno(), grace)
            if resumes and holds_config(path):
                RunFile(path).write_device_resumes(resumes)
            if code != EXIT_DEVICE_LOST or not record.exists():
                return code
            death = json.loads(record.read_text(encoding="utf-8"))
            again = any(d["place"] == death["place"] for d in deaths)
            deaths.append(death)
            why = None
            if again:
                why = f"a second death at {death['place']}"
            elif len(deaths) > MAX_RESUMES:
                why = f"death {len(deaths)}, past the {MAX_RESUMES} resumes a run makes"
            elif args.flows_from is not None:
                why = "a run given --flows-from is not resumed"
            if why is not None:
                say(
                    f"device lost (error {death['error']}) at {death['place']}: {why}; the run ends"
                )
                return EXIT_DEVICE_LOST
            if holds_config(path):
                where, step = resume_point(path)
                restart = path
            else:
                # The child died before the run file held its configuration:
                # the run starts again as new.
                for stale in (path, RunFile(path).checkpoint_path):
                    stale.unlink(missing_ok=True)
                where, step = "the start, the run file holding no configuration", None
                restart = None if args.out is not None else path
            resumes.append(
                {
                    "resume": len(resumes) + 1,
                    "error": death["error"],
                    "place": death["place"],
                    "message": death["message"],
                    "from": where,
                    "from_step": step,
                }
            )
            say(
                f"device lost (error {death['error']}) at {death['place']}; resume "
                f"{len(deaths)} of {MAX_RESUMES} from {where}"
            )
            if holds_config(path):
                RunFile(path).write_device_resumes(resumes)


if __name__ == "__main__":
    sys.exit(main())
